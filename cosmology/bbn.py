"""Nonlinear abundance likelihood for the inherited radiation mode.

Yeh et al., ApJ 1008, 241 (2026), arXiv:2601.22239, Eqs. 1, 2, 5, 8,
9, 19, 20 and Table 1. WESH v2.1, Appendix G.4. Use the observed
(Yp, 10^5 D/H) directly. No additional baryon density measurement.

The published powers at central reaction rates approximate a nuclear
network near the measured abundances. For fixed-eta theory errors we
subtract the first-order CMB eta scatter in quadrature from the rounded
CMB-BBN widths. Independent, constant residual theory errors are an
approximation, not a reconstruction of the network likelihood.
"""
import numpy as np
from scipy.special import log_ndtr, roots_legendre

OBS = np.array([.2458, 2.513])
ERROR = np.array([.0013, .028])
THEORY = np.sqrt(np.array([.0002, .083])**2 -
                 (np.array([.2467*.039, 2.506*1.634])*.055/6.104)**2)
VAR = ERROR**2 + THEORY**2
_LOG_NORM = -np.log(2*np.pi)-.5*np.log(VAR).sum()
_PIVOT = 3.6529e-3 * 6.120  # Eq. 5 at T0 = 2.7255 K, before helium correction
_K = .007131
_NODES, _WEIGHTS = roots_legendre(64)


def abundances(wb, nnu):
    """Yp and 10^5 D/H given physical omega_b and positive N_nu, tau_n=878.3 s."""
    r = np.asarray(wb)/_PIVOT
    a = np.asarray(nnu)/3.
    y0 = .24672*r**.039*a**.163
    y = y0
    # Eq. 5 weakly couples eta10 to Yp. Fixed point contraction ~7e-5.
    for _ in range(4):
        y = y0*(1.-_K*(y-.245))**(-.039)
    return y, 2.493*(r/(1.-_K*(y-.245)))**(-1.634)*a**.405


def _abundance_log(wb, n):
    y,d = abundances(wb,n)
    return _LOG_NORM-.5*((y-OBS[0])**2/VAR[0]+(d-OBS[1])**2/VAR[1])


def _quadrature(wb, mu, sd, prior_sd, uniform=None):
    # Integrate in log N on the physical branch. Locate and scale around
    # the peak of p(N|distances) L_abundance(N) N. Ignoring the tiny Eq. 5
    # correction here only chooses the mesh. The integrand below retains it.
    base = 3.+mu
    s2 = sd**2
    n = np.maximum(.25, 3.+mu/(1+s2/.09**2))
    y0 = .24672*(wb/_PIVOT)**.039
    d0 = 2.493*(wb/_PIVOT)**(-1.634)
    for _ in range(36):
        y = y0*(n/3.)**.163
        d = d0*(n/3.)**.405
        gy,gd = .163*y/VAR[0],.405*d/VAR[1]
        g = gy*(y-OBS[0])+gd*(d-OBS[1])-1.
        h = (1.+gy*((2*.163-1)*y+(1-.163)*OBS[0])
              +gd*((2*.405-1)*d+(1-.405)*OBS[1]))
        den = n*n+s2*h
        step = (n*(n-base)+s2*g)/np.maximum(den, .1*n*n)
        if np.max(abs(step)) < 1.e-10:
            break
        n = n*np.clip(1.-step,.2,2.)
    else:
        raise ArithmeticError("BBN quadrature centre did not converge")
    if np.any(den <= 0):
        raise ArithmeticError("Invalid BBN quadrature curvature")
    radius = sd/np.sqrt(den)
    t = 12.*radius[:,None]*_NODES
    delta = n[:,None]*np.expm1(t)
    # Centering in log N avoids cancellation for s_perp << 1e-7.
    u = ((n-base)[:,None]+delta)/sd[:,None]
    ll = _abundance_log(wb[:,None],n[:,None]*np.exp(t))-.5*u*u+t
    m = np.max(ll,axis=1)
    weights = _WEIGHTS*np.exp(ll-m[:,None])
    mass = weights.sum(axis=1)
    # Conditional N given the Gaussian observations is integrated only
    # at N>0. The denominator is the unconditional physical prior mass.
    logp = (m+np.log(mass*12*n/np.sqrt(2*np.pi*den))
            -log_ndtr(3./prior_sd))
    if uniform is not None:
        # Draw on the very same quadrature rule as the abundance likelihood.
        cum = np.cumsum(weights, axis=1)
        ix = np.sum(cum < uniform[:,None]*mass[:,None], axis=1)
        return mu+(n-base)+delta[np.arange(len(ix)),np.minimum(ix,len(_NODES)-1)]
    shift = (weights*delta).sum(axis=1)/mass
    var = (weights*(delta-shift[:,None])**2).sum(axis=1)/mass
    return logp, mu+(n-base)+shift, var


def evaluate(wb, mu, sd, prior_sd):
    """Return log likelihood, mean and variance of Delta N after abundances.

    mu and sd describe Delta N conditional on all other data under the
    untruncated joint Gaussian. prior_sd describes the zero-mean marginal
    law before seeing any data. Inputs broadcast. The integration uses
    the nonlinear response for every positive width.
    """
    args = np.broadcast_arrays(*(np.asarray(x,float) for x in (wb,mu,sd,prior_sd)))
    shape = args[0].shape
    wb,mu,sd,prior_sd = (a.ravel() for a in args)
    if (any(not np.isfinite(a).all() for a in args) or np.any(wb<=0)
            or np.any(sd<0) or np.any(prior_sd<0)
            or np.any(sd>prior_sd*(1.+1.e-9))):
        raise ValueError("Invalid baryon density or latent radiation moments")
    out = np.empty((3,len(wb)))
    zero = sd == 0
    if np.any(zero):
        if np.any((mu<=-3) & zero):
            raise ValueError("Deterministic conditional value outside physical domain")
        pr = prior_sd[zero]
        mass = log_ndtr(np.divide(3.,pr,out=np.full_like(pr,np.inf),where=pr>0))
        out[0,zero] = _abundance_log(wb[zero],3.+mu[zero])-mass
        out[1,zero],out[2,zero] = mu[zero],0.
    idx = np.flatnonzero(~zero)
    for k in range(0,len(idx),2048):
        j = idx[k:k+2048]
        out[:,j] = _quadrature(wb[j],mu[j],sd[j],prior_sd[j])
    return tuple(a.reshape(shape) if shape else a.item() for a in out)


def loglike(wb, mu, sd, prior_sd):
    """Normalized abundance log likelihood, with 10^5 D/H units."""
    return evaluate(wb,mu,sd,prior_sd)[0]


def moments(wb, mu, sd, prior_sd):
    """Posterior mean and variance of the inherited Delta N mode."""
    return evaluate(wb,mu,sd,prior_sd)[1:]
