"""Sprint 1. Local error contrasts and external calibration on prescribed cones.

N is the observational noise, S the signal covariance per sigma^2. The
local mean design M is ordered (Omega_m, q), q = ruler_ref / ruler.
No CMB or SN likelihood is used here.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, null_space
from scipy.special import log_ndtr, logsumexp

from .background import FlatFRW
from .forecasts import Profiler, QMIN, QMAX, _features
from .observables import distances


def design(data, bg, step=1.e-5):
    """Tangent of the mean at q=1, with a flat background and common ruler."""
    def m(offset):
        b = FlatFRW(bg.matter+offset, bg.radiation, bg.age_seconds)
        return distances(b, data.z, data.kind)[0]
    return np.column_stack(((m(step)-m(-step))/(2*step), m(0.)))


def anchor(M, s_m=.007, s_q=.005, rho=0.):
    """Covariance from an independent Gaussian error in the anchor centre."""
    if abs(rho) > 1 or min(s_m, s_q) < 0:
        raise ValueError("Invalid external covariance")
    a = M*np.array([s_m, s_q])
    return a @ np.array([[1., rho], [rho, 1.]]) @ a.T


def residual_precision(cov, M):
    """GLS residual precision on the full observation space."""
    inv = np.linalg.solve(cov, np.eye(len(cov)))
    im = inv @ M
    return inv-im @ np.linalg.solve(M.T @ im, im.T)


def det_contrast(cov, M):
    """Log determinant for integrating two linear mean coefficients.

    The constant -logdet(M.T M) gives the orthonormal-contrast convention.
    """
    def logdet(x):
        return 2*np.log(np.diag(np.linalg.cholesky(x))).sum()
    return logdet(cov)+logdet(M.T @ np.linalg.solve(cov, M))-logdet(M.T @ M)


def _spectrum(N, S):
    lam, V = eigh(S, N)
    if lam[0] < -1e-10*max(1., lam[-1]):
        raise ValueError("Signal is not positive semidefinite")
    return np.maximum(lam, 0), V


@dataclass
class VarianceFit:
    """Twice log-likelihood gain over zero, optimized on a declared grid.

    For restricted fits, K.T M = 0 and K.T K = I. The data term is the
    same as for unconstrained GLS profiling of the two linear coefficients.
    Only the determinant differs. When M=None there is no mean fit.
    """
    basis: np.ndarray
    gain: np.ndarray
    cost: np.ndarray

    @classmethod
    def create(cls, N, S, levels, M=None, restricted=True):
        levels = np.asarray(levels)
        if levels[0] != 0. or not np.all(np.diff(levels) > 0):
            raise ValueError("Start amplitude grid at zero and increase")
        K = np.eye(len(N)) if M is None else null_space(M.T)
        lam, V = _spectrum(K.T @ N @ K, K.T @ S @ K)
        v = lam[:, None]*levels**2
        full = v
        if M is not None and not restricted:
            full = _spectrum(N, S)[0][:, None]*levels**2
        return cls(K @ V, v/(1+v), np.log1p(full).sum(axis=0))

    def statistic(self, residual):
        out = np.empty(len(residual))
        for i in range(0, len(out), 2048):
            x = residual[i:i+2048]
            out[i:i+len(x)] = (((x @ self.basis)**2) @ self.gain-self.cost).max(1)
        return out


class IntegratedGeometry:
    """Independent nonlinear-mean check with flat proper priors in Omega_m,q.

    At fixed t=q*sigma the BAO covariance has no q dependence. Integrate q
    analytically on its finite interval and Omega_m by the trapezoid rule
    on a rectangular template bank. The alternative maximizes over t.
    This is distinct from REML on the tangent design.
    """
    def __init__(self, bank):
        om, t = np.unique(bank.om), np.unique(bank.amplitude)
        if (bank.bbn or t[0] != 0 or len(om) < 2 or
                not np.array_equal(bank.om, np.repeat(om, len(t))) or
                not np.array_equal(bank.amplitude, np.tile(t, len(om)))):
            raise ValueError("Expected a complete ordered BAO grid")
        self.fit = Profiler(bank)
        step = np.diff(om)
        w = (np.r_[0., step]+np.r_[step, 0.])/(2*np.ptp(om))
        self.base = (.5*(np.log(2*np.pi/self.fit.curve)-self.fit.logdet)
                     -np.log(QMAX-QMIN)+np.repeat(np.log(w), len(t)))
        self.n_om, self.n_t = len(om), len(t)

    def loglik(self, samples):
        f = self.fit
        center = samples @ f.slope
        r = np.sqrt(f.curve)
        # Flip right-tail intervals to the lower tail to avoid CDF cancellation.
        high = np.where(center < (QMIN+QMAX)/2, center-QMIN, QMAX-center)*r
        low = high-(QMAX-QMIN)*r
        a, b = log_ndtr(high), log_ndtr(low)
        log_mass = a+np.log(-np.expm1(b-a))
        cost = self.base + log_mass - .5*(_features(samples) @ f.quad)
        return logsumexp(cost.reshape(len(samples), self.n_om, self.n_t), axis=1)

    def statistic(self, samples):
        out = np.empty(len(samples))
        for i in range(0, len(samples), 768):
            ll = self.loglik(samples[i:i+768])
            out[i:i+len(ll)] = 2*(ll.max(axis=1)-ll[:, 0])
        return out
