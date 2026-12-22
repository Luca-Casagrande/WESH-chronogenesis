"""Linear distance responses on a prescribed flat reference (WESH 2.1 G.5).

Distances are in units of a common fixed sound horizon. A change of ruler
would add -delta ln r_d to all fractional rows, outside these forecasts.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import roots_legendre

from .activity import Activity
from .background import REFERENCE
from .state_space import solve

LIGHT_KMS = 299792.458
MPC_KM = 3.0856775814913673e19
RD = 147.  # Mpc, as in zeno/transfer.py
H_STAR = MPC_KM * REFERENCE.age / REFERENCE.age_seconds
RULER = H_STAR*RD  # km/s


def distances(bg, z, kind, ruler=RULER):
    """Mean D_i/r_d, dimensionless comoving distance and radial mixing weight."""
    z, kind = np.asarray(z), np.asarray(kind)
    if (z.shape != kind.shape or z.ndim != 1 or not np.all(z > 0) or ruler <= 0
            or not np.all(np.isin(kind, ["DV_over_rs", "DM_over_rs", "DH_over_rs"]))):
        raise ValueError("Invalid distance selection.")
    x, w = roots_legendre(48)
    chi = z/2 * ((1/np.sqrt(bg.E2(1/(1+z[:, None]*(1+x)/2)))) @ w)
    dh = 1/np.sqrt(bg.E2(1/(1+z)))
    iso = kind == "DV_over_rs"
    radial = kind == "DH_over_rs"
    value = np.where(iso, np.cbrt(z*chi**2*dh), np.where(radial, dh, chi))
    return value*LIGHT_KMS/ruler, chi, np.where(iso, 1/3, radial.astype(float))


def start_epoch(bg, law):
    """Keep the asymptotic Zeno match >=30 e-folds before equality."""
    if min(bg.matter, bg.radiation) <= 0:
        raise ValueError("The DESI forecast requires both matter and radiation.")
    last = np.log(bg.radiation/bg.matter)-30.
    if law == Activity.ZENO:
        return min(-40., last)
    cutoff = bg.radiation_epoch()-50.
    if cutoff > last:
        raise ValueError("Constant-activity boundary too close to equality.")
    return cutoff


@dataclass
class Response:
    mean: np.ndarray
    fractional: np.ndarray
    states: np.ndarray
    inherited: np.ndarray

    def operator(self, normalization=None):
        d = self.mean if normalization is None else np.asarray(normalization)
        return d[:, None]*self.fractional

    def signal(self, normalization=None, bbn=False):
        """Covariance for sigma=1. The inherited mode is already in BAO."""
        j = self.operator(normalization)
        s = j @ self.states @ j.T
        s = (s+s.T)/2
        if not bbn:
            return s
        # The BBN projection is part of the same state, not an independent draw.
        u = self.inherited
        cross = j @ (self.states @ u)
        return np.block([[s, cross[:, None]], [cross[None, :], np.array([[u @ self.states @ u]])]])


def response(bg, law, z, kind, ruler=RULER, density=16):
    """Return Jacobian and joint (X,Y,L) on the BBN, emission and observer knots."""
    d, chi, mix = distances(bg, z, kind, ruler)
    ne = -np.log1p(z)
    n = np.unique(np.r_[bg.radiation_epoch(), ne, 0.])
    if n[0] >= min(ne):
        raise ValueError("Require post-BBN distances.")
    idx = np.searchsorted(n, ne)
    sol = solve(bg, law, n, density, start=start_epoch(bg, law))
    cov = sol.joint()
    radial = np.zeros((len(z), len(cov)))
    radial[np.arange(len(z)), 3*idx+1] = 1.
    transverse = sol.xi_rows(np.arange(len(n)))[idx]/chi[:, None]
    fractional = -.5*(mix[:, None]*radial + (1.-mix[:, None])*transverse)
    # Y_perp = Y_B - Cov(Y_B,X_B)/Var(X_B) X_B, unit transfer to Delta N.
    b = np.zeros(len(cov))
    b[:2] = (43/7)*np.array([-cov[1, 0]/cov[0, 0], 1.])
    return Response(d, fractional, cov, b)


def compression(data, mean, ruler=RULER):
    """Jacobian of B in chronological pairs, fixed at the forecast reference.

    B = Delta(a^4 d_H^-2)/Delta(a^4), in units (H_* r_d/c)^2.
    Columns act on absolute DESI distance differences in file order.
    """
    idx = data.radial[::-1]
    a4 = (1+data.z[idx])**-4
    diff = np.diff(np.eye(len(idx)), axis=0)[::2]/np.diff(a4)[::2, None]
    op = np.zeros((len(diff), len(mean)))
    op[:, idx] = diff*(-2*a4/mean[idx]**3)*(LIGHT_KMS/ruler)**2
    return op


def luminosity_signal(bg, law, z, density=16):
    """Uncalibrated fractional D_L response in magnitude units, fixed redshift."""
    # D_L=(1+z) D_M. Both have the same fractional response at fixed z.
    r = response(bg, law, z, np.full(len(z), "DM_over_rs"), density=density)
    return r.signal(np.full(len(z), 5/np.log(10)))
