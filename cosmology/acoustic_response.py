"""Linear stochastic acoustic response, fixed endpoints and sound speed.

All dimensionless integrals use c=H_*=1. Each row acts on the SAME (X,Y,L)
history as DESI. No ionization, drag-redshift shift or CMB fit is implied.
"""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from .observables import distances, start_epoch, RULER
from .state_space import solve


@dataclass(frozen=True)
class Epochs:
    z_star: float = 1090.
    z_drag: float = 1060.
    omega_b: float = .0224
    omega_gamma: float = 2.47e-5

    @property
    def loading(self):
        return 3*self.omega_b/(4*self.omega_gamma)

    def speed(self, a):
        return 1/np.sqrt(3*(1+self.loading*a))


@dataclass
class Acoustic:
    # First len(mean) rows are unscaled distance fluctuations d ln D_i.
    # Following rows are ln rs, ln rd, ln DM*, ln theta*, Delta N_perp.
    mean: np.ndarray
    lengths: np.ndarray
    raw: np.ndarray
    z: np.ndarray
    y_rms: np.ndarray
    kernel_weight: np.ndarray

    def covariance(self, sigma, moving=True):
        """Absolute BAO residuals, log horizons/distance/angle and BBN channel."""
        n = len(self.mean)
        transform = np.eye(len(self.raw))
        if moving:
            transform[:n, n+1] = -1.
        transform[:n] *= self.mean[:,None]
        s = sigma**2 * (transform @ self.raw @ transform.T)
        return (s+s.T)/2


def acoustic(bg, law, data, epochs=Epochs(), order=96, density=16, direct=False,
             ruler=RULER):
    """Integrate both sound horizons using c_s dL or direct Y quadrature.

    At fixed emission epoch a_e, r_e = integral_0^ae c_s da / sqrt(F).
    Then -2 r_e delta ln r_e = c_s(a_e)L(a_e) - integral L dc_s.
    This second expression uses the smoother cumulative response. The
    independent direct option uses the original Y integral at the same nodes.
    The BAO means retain the approved fiducial ruler unless supplied separately.
    """
    if not (epochs.z_star > epochs.z_drag > np.max(data.z)
            and epochs.omega_b >= 0 and epochs.omega_gamma > 0):
        raise ValueError("Check endpoint ordering and physical densities")
    mean, chi, mix = distances(bg,data.z,data.kind,ruler)
    em = -np.log1p(data.z)
    a_end = 1/(1+np.array([epochs.z_star,epochs.z_drag]))
    eq = bg.matter/bg.radiation-1
    z = np.array([.934,epochs.z_star,eq,3400.,10000.])
    nodes, w = roots_legendre(order)
    a = a_end[:,None]*((1+nodes)/2)
    w = a_end[:,None]*(w/2)
    kernel = w*epochs.speed(a)/np.sqrt(bg.F(a))
    horizons = kernel.sum(1)
    chi_star = quad(lambda x: 1/np.sqrt(bg.F(x)),a_end[0],1.,
                    epsabs=1.e-12,epsrel=1.e-12)[0]
    bbn = bg.radiation_epoch()
    times = np.unique(np.r_[bbn, np.log(a.ravel()), np.log(a_end), em,
                             -np.log1p(z), 0.])
    idx = lambda time: np.searchsorted(times,time)
    sol = solve(bg,law,times,density,start=start_epoch(bg,law))
    K = sol.joint()
    rows = np.zeros((len(data.z)+5,len(K)))
    i = np.arange(len(data.z))
    rows[i,3*idx(em)+1] = -.5*mix
    rows[i,3*idx(em)+2] = .5*(1-mix)/chi
    rows[i,-1] = -.5*(1-mix)/chi
    for j in range(2):
        row = rows[len(i)+j]
        if direct:
            row[3*idx(np.log(a[j]))+1] = kernel[j]
        else:
            row[3*idx(np.log(a_end[j]))+2] = epochs.speed(a_end[j])
            minus_dc = .5*epochs.loading*epochs.speed(a[j])/(1+epochs.loading*a[j])
            row[3*idx(np.log(a[j]))+2] = w[j]*minus_dc
        row /= -2*horizons[j]
    rows[-3,3*idx(np.log(a_end[0]))+2] = .5/chi_star
    rows[-3,-1] = -.5/chi_star
    rows[-2] = rows[-5]-rows[-3]
    b = 3*idx(bbn)
    rows[-1,b:b+2] = (43/7)*np.array([-K[b+1,b]/K[b,b],1.])
    raw = rows @ K @ rows.T
    # Fixed redshifts are diagnostics. Equality is evaluated separately.
    rms = np.sqrt(sol.covariance[idx(-np.log1p(z)),1,1])
    # Each entry gives the fraction of the background r_s kernel at redshift
    # >= z_i. It is not a probability that a random history is physical.
    weight = np.array([quad(lambda x: epochs.speed(x)/np.sqrt(bg.F(x)),
                            0., min(a_end[0],1/(1+zz)))[0] for zz in z])
    return Acoustic(mean,np.r_[horizons,chi_star],(raw+raw.T)/2,z,rms,
                    weight/horizons[0])
