"""Conditional likelihood on one or several nonperturbative histories.

chi = (H100/c) D_M and invE = H100/H. Distances and both calibrated
sound horizons must use the same units. The path supplies Delta N_perp,
so no second BBN quadrature appears in this conditional likelihood.
The cosmological history is common to all probes. Noise, the absolute
magnitude prior, and the normalization follow the accepted joint fit.
"""
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cholesky, solve_triangular

from . import bbn, cmb_prior as cp
from .sprint2_grid import MB, MB_SD, inputs


def _factor(cov):
    L = cholesky(cov, lower=True)
    return L, -.5*len(L)*np.log(2*np.pi)-np.log(L.diagonal()).sum()


@lru_cache(maxsize=4)
def _sn(knots):
    """QR of the complete whitened design matrix. No mode selection."""
    n = np.asarray(knots)
    _, s = inputs()
    t = np.log1p(s.z)
    basis = CubicSpline(n, np.eye(len(n)), extrapolate=False)(-t)
    ob = s.mag-MB-25.-5*np.log10((1+s.zhel)*t*cp.C100)
    # A common normalized Gaussian prior on M_B adds a rank-one term.
    L, norm = _factor(s.cov+MB_SD**2)
    R = np.linalg.qr(solve_triangular(L, np.column_stack([ob,basis]), lower=True), mode='r')
    return ob, basis, L, R, norm


class Observations:
    """Residual columns: theta | densities, two densities, BAO, BBN, SN."""
    angle_index = 0

    def __init__(self, n, wb, wcb):
        n = np.array(n, dtype=float)
        d,s = inputs()
        if (n.ndim!=1 or len(n)<4 or not np.isfinite(n).all() or n[-1]!=0.
                or np.any(np.diff(n)<=0) or n[0]>-np.log1p(max(s.z))):
            raise ValueError('Need ascending log a knots covering Pantheon+ through zero')
        self.wb,self.wcb = float(wb),float(wcb)
        self.n = n
        self.d = d
        self.dm,self.dh = d.kind=='DM_over_rs',d.kind=='DH_over_rs'
        end = -np.log1p(d.z)
        self.idx = abs(n[None,:]-end[:,None]).argmin(axis=1)
        if np.max(abs(n[self.idx]-end))>1.e-12:
            raise ValueError('Include all seven BAO redshifts in the log a grid')
        self.ob,self.basis,self.L,self.R,norm = _sn(tuple(n))
        D,nd = _factor(d.cov)
        self.bao_white = solve_triangular(D,np.eye(len(D)),lower=True).T
        # Order the CMB coordinate with a path-dependent mean last in
        # Cholesky. Then exactly one residual carries the angle response.
        perm = [1,2,0]
        M,nm = _factor(cp.COV[np.ix_(perm,perm)])
        self.dens = solve_triangular(M[:2,:2], cp.MEAN[1:]-[wb,wcb], lower=True)
        self.angle_mean = cp.MEAN[0]-M[2,:2]@self.dens
        self.angle_sd = M[2,2]
        self.log_norm = norm+nd+nm+bbn._LOG_NORM

    def residual(self, chi, invE, chi_star, rs, rd, dn, direct=False):
        """One row per path, log L = log_norm - ||row||^2/2.

        Use only surviving paths. A nonpositive effective neutrino count
        gives zero likelihood. direct=True solves for all SN coordinates
        with the same cubic distance interpolation before whitening.
        """
        chi,invE = np.atleast_2d(chi,invE)
        m = len(chi)
        if chi.shape!=(m,len(self.n)) or invE.shape!=chi.shape:
            raise ValueError('Expected chi and invE on each supplied knot')
        chi_star,rs,rd,dn = (np.broadcast_to(z,(m,)) for z in (chi_star,rs,rd,dn))
        r = np.empty((m,18+(len(self.ob) if direct else len(self.R))))
        r[:,0] = (self.angle_mean-100.*rs/chi_star)/self.angle_sd
        r[:,1:3] = self.dens
        dm,dh = chi[:,self.idx],invE[:,self.idx]
        bao = np.where(self.dm,dm,np.where(self.dh,dh,np.cbrt(self.d.z*dm*dm*dh)))
        r[:,3:16] = (self.d.mean-bao/rd[:,None])@self.bao_white
        y,deut = bbn.abundances(self.wb,np.where(dn>-3.,3.+dn,3.))
        r[:,16:18] = (bbn.OBS-np.column_stack([y,deut]))/np.sqrt(bbn.VAR)
        r[~(dn>-3.),16] = np.inf
        # Interpolate 5 log10[chi/(−n)] after removing the known log z
        # singularity. At n=0 its argument has limit H100/H(today).
        regular = np.empty_like(chi,dtype=float)
        regular[:,:-1] = chi[:,:-1]/(-self.n[:-1])
        regular[:,-1] = invE[:,-1]
        q = -5.*np.log10(regular)
        if direct:
            full = self.ob+q@self.basis.T
            r[:,18:] = solve_triangular(self.L,full.T,lower=True).T
        else:
            r[:,18:] = self.R[:,0]+q@self.R[:,1:].T
        return r


def validate():
    """Zero-noise kernel limit against Sprint 2 plus conditional checks."""
    from scipy.special import roots_legendre
    from .likelihood_joint import Joint
    b,w = .02227,.1415
    hs = np.array([.640,.676,.709])
    d,s = inputs()
    rs,rd,zs,_ = cp.rulers(b,w)
    u,v = roots_legendre(64)
    def inv(t):
        a = np.exp(-t)
        h = hs[:,None]
        return a**2/np.sqrt(cp.rad(a)+w*a+(h**2-w-cp.rad(1.))*a**4)
    def dist(t):
        t = np.atleast_1d(t)
        x = t[:,None]*(1.+u)/2.
        return (np.exp(x)*inv(x.ravel()).reshape(len(hs),len(t),len(u)))@v*(t/2.)
    star = dist(np.log1p(zs)).ravel()
    target = Joint('LCDM')(np.column_stack([hs,np.full(3,b),np.full(3,w)]))
    print('SN count',len(s.z),'BAO count',len(d.z))
    for k in (64,128,256):
        n = np.unique(np.r_[-np.log1p(d.z),np.linspace(-1.25,0.,k+1)])
        obs = Observations(n,b,w)
        args = dist(-n),inv(-n),star,rs/cp.C100,rd/cp.C100,np.zeros(3)
        def ll(row):
            return obs.log_norm-.5*(row*row).sum(1)
        v1 = ll(obs.residual(*args))
        v2 = ll(obs.residual(*args,direct=True))
        err = max(abs(v1-target))
        print('intervals',k,'max |logL-accepted|',err,'max |QR-dense|',max(abs(v1-v2)))
        assert max(abs(v1-v2)) < 1.e-8
        delta = np.array([-.23,.16,.4])
        change = ll(obs.residual(*args[:-1],delta))-v1
        exact = bbn.loglike(b,delta,0.,0.)-bbn.loglike(b,0.,0.,0.)
        np.testing.assert_allclose(change,exact,atol=1.e-9,rtol=0.)
    assert err<1.e-5
    print('PASS conditional likelihood checks')


if __name__=='__main__':
    validate()
