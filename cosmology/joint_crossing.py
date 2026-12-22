"""Joint WESH-Z sign probabilities for the stress and the two U increments.

From the repository root, with the Sprint 2 dependencies installed:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m cosmology.joint_crossing

Reuses the archived, weighted parameter sample. The grid calculation
reconstructs the small *joint* path covariance from the original transfer.
No draws of pointwise quantiles and no parameter refitting are involved.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import cholesky, solve_triangular, block_diag
from scipy.special import (ndtr, logsumexp, roots_hermitenorm, roots_legendre)

from . import bbn, cmb_prior as cp, crossing
from .history import Material, ZPATH, project, solve
from .sprint2_grid import (B, H, W, H0, H1, W0, W1, MB, MB_SD, Table,
                           amplitudes, inputs)
from .likelihood_joint import geometry, quadratic, unpack, _observations

MODEL = 'WESH-Z'
SAMPLE = Path(__file__).parent / 'results' / 'sprint2' / (MODEL + '.npz')
# Six targets in order Y(0), Y(.5), Y(.7), Y(1), X(0), X(.7).
KEEP = np.r_[0, 10, 14, 20, len(ZPATH), len(ZPATH) + 14]
Z = np.array([0., .5, .7, 1.])
A = 1. / (1. + Z)


def node(h, w, sigmas, baryons=B, order=32, density=16):
    """Eliminate all SN with the same Schur complement as sprint2_grid."""
    d, sn = inputs()
    k = len(sn.z)
    S, chi = project(Material(h, w), MODEL, d, sn, baryons, ZPATH,
                     order=order, density=density)
    obs = sn.cov + MB_SD**2
    resid = sn.mag-MB-25.-5*np.log10(chi*(1+sn.zhel)*cp.C100/h)
    m = 15*len(baryons)
    cols = k + np.r_[np.arange(m), m+KEEP]
    rhs = np.column_stack([resid, S[:k, cols]])
    small = S[np.ix_(cols, cols)]
    result = []
    for s in sigmas:
        L = cholesky(obs+s*s*S[:k, :k], lower=True, check_finite=False)
        z = solve_triangular(L, rhs, lower=True, check_finite=False)
        mean = z[:, 0] @ z[:, 1:]
        cv = small - s*s*(z[:, 1:].T @ z[:, 1:])
        block = []
        for i in range(len(baryons)):
            ix = np.arange(15*i, 15*(i+1))
            head = cv[np.ix_(ix, ix)]
            # Keep unpack()'s layout, replacing the unused SN likelihood by zero.
            block.append(np.r_[0., mean[ix], head[np.triu_indices(15)],
                              small[ix[-1], ix[-1]], mean[m:],
                              cv[m:, ix].ravel(), cv[m:, m:].ravel()])
        result.append(block)
    return np.array(result)


def build(root):
    np.testing.assert_allclose(ZPATH[KEEP[:4]], Z, atol=1e-15, rtol=0.)
    amp = amplitudes(MODEL)
    raw = np.array([[node(h, w, amp) for w in W] for h in H])
    np.savez(Path(root)/(MODEL+'.npz'), table=raw, H=H, W=W, B=B, amp=amp)
    return Table(root, MODEL)


def conditional(p, v):
    """Condition the seven remaining latent variables on BAO and Planck.

    Return moments of (six fields, d_perp) in units of sigma_Z after
    conditioning on the Gaussian data. BBN follows in a scalar integral.
    """
    pred, _ = geometry().predict(p)
    obs, noise = _observations()
    mu, K, _ = unpack(v)
    s = p[:, 3]
    mult = pred[:, :14]
    r = obs - pred
    r[:, :14] -= (s*s)[:, None]*mu[:, :14]*mult
    cov = np.broadcast_to(noise, (len(p), 16, 16)).copy()
    f = s[:, None]*mult
    cov[:, :14, :14] += K[:, :14, :14]*f[:, :, None]*f[:, None, :]
    _, L, q = quadratic(r, cov)
    cross = v[:, 143:233].reshape(len(p), 6, 15)
    target = np.empty((len(p), 7, 7))
    target[:, :6, :6] = v[:, 233:].reshape(len(p), 6, 6)
    target[:, 6, :6] = target[:, :6, 6] = cross[:, :, 14]
    target[:, 6, 6] = K[:, 14, 14]
    rhs = np.zeros((len(p), 16, 7))
    rhs[:, :14, :6] = f[:, :, None]*cross[:, :, :14].transpose(0, 2, 1)
    rhs[:, :14, 6] = f*K[:, :14, 14]
    G = np.linalg.solve(L, rhs).transpose(0, 2, 1)
    mean = s[:, None]*np.column_stack([v[:, 137:143], mu[:, 14]])
    mean += (G @ q[:, :, None])[:, :, 0]
    return mean, target - G @ G.transpose(0, 2, 1)


def operator(p):
    """Both coordinates positive in each event. Use U, not Y, for the windows."""
    h, w = p[:, 0:1], p[:, 2:3]
    e2 = ((cp.rad(A)+w*A)/A**4 + h*h-w-cp.rad(1.))/(h*h)
    op = np.zeros((len(p), 4, 6))
    op[:, 0, [2, 5]] = [-1., 1.]  # -D(0.7)
    op[:, 1, [0, 4]] = [1., -1.]  #  D(0)
    op[:, 2, 1] = op[:, 3, 1] = e2[:, 1]
    op[:, 2, 3] = -e2[:, 3]       # U(.5)-U(1)
    op[:, 3, 0] = -e2[:, 0]       # U(.5)-U(0)
    return op


def bvn(x, y, rho, order):
    """Bivariate standard-normal CDF via the correlation derivative.

    Integrate from zero correlation to rho with t = arcsin(rho).
    The sum/difference basis avoids cancellation in the exponent.
    """
    ab, wt = roots_legendre(order)
    half = .5*np.arcsin(rho)
    plus, minus = -.25*(x+y)**2, -.25*(x-y)**2
    out = np.zeros_like(x)
    for a, b in zip(ab, wt):
        r = np.sin((1.+a)*half)
        out += b*np.exp(plus/(1+r) + minus/(1-r))
    return ndtr(x)*ndtr(y) + half*out/(2*np.pi)


def probabilities(p, mean, cov, order=16):
    """Average two Gaussian orthant probabilities over the abundance update."""
    op = operator(p)
    m = (op @ mean[:, :6, None])[:, :, 0]
    K = op @ cov[:, :6, :6] @ op.transpose(0, 2, 1)
    # Condition on d_perp = sigma * (mean_d + sd_d * t), t ~ N(0,1).
    sd_d = np.sqrt(cov[:, 6, 6])
    g = (op @ cov[:, :6, 6:7])[:, :, 0]/sd_d[:, None]
    K -= g[:, :, None]*g[:, None, :]
    sd = np.sqrt(np.diagonal(K, axis1=1, axis2=2))
    t, wt = roots_hermitenorm(order)
    d = p[:, 3:4]*(mean[:, 6:7] + sd_d[:, None]*t)
    if np.max(abs(d)) >= .001:
        raise ArithmeticError('Check abundance quadrature scale')
    mass = np.log(wt) + bbn._abundance_log(p[:, 1:2], 3.+d)
    mass = np.exp(mass-logsumexp(mass, axis=1, keepdims=True))
    out = []
    for i, j in [(0, 1), (2, 3)]:
        rho = K[:, i, j]/(sd[:, i]*sd[:, j])
        x = (m[:, i, None] + g[:, i, None]*t)/sd[:, i, None]
        y = (m[:, j, None] + g[:, j, None]*t)/sd[:, j, None]
        prob = bvn(x, y, rho[:, None], order)
        out.append((prob*mass).sum(1))
    result = np.column_stack(out)
    if not np.all((result >= -1.e-12) & (result <= 1.+1.e-12)):
        raise ArithmeticError('Invalid orthant probability')
    return result


def prior(order):
    """Same uniform geometry prior as the fit. Signs are independent of
    positive amplitude and of omega_b at fixed total cb density.
    """
    x, w = roots_legendre(order)
    out = np.zeros(2)
    for i, h in enumerate(H0+(H1-H0)*(1+x)/2):
        for j, wm in enumerate(W0+(W1-W0)*(1+x)/2):
            sol = solve(Material(h, wm), MODEL, np.log(A[::-1]))
            stat = crossing.stress_signs(sol, 1, 3)
            wind = crossing.window_signs(sol, 0, 2, 3)
            out += w[i]*w[j]/4*np.array([stat, wind])
    return out


def evaluate(table):
    with np.load(SAMPLE) as f:
        p, w = f['points'], f['weights']
    np.testing.assert_allclose(w.sum(), 1., atol=1e-12, rtol=0.)
    print('Archived points, positive weights', len(w), (w>0).sum())
    probs, coarse = [], []
    for i in range(0, len(w), 512):
        q = p[i:i+512]
        m, c = conditional(q, table(q, history=True))
        probs.append(probabilities(q, m, c))
        coarse.append(probabilities(q, m, c, order=8))
    probs = np.vstack(probs)
    diff = abs(np.vstack(coarse)-probs)
    print('Maximum absolute change, 8 vs 16 integration nodes', diff.max(0))
    print('Posterior weighted absolute change', w @ diff)
    np.testing.assert_allclose(w @ diff, 0., atol=1e-8, rtol=0.)
    print('Posterior two signs, two U increments', w @ probs)
    return p, w, probs


def direct(q):
    """Single dense factorization for independent checks of the grid."""
    h, b, w, s = q
    obs, noise = _observations()
    pred, _ = geometry().predict(q[None, :])
    d, sn = inputs()
    k = len(sn.z)
    S, chi = project(Material(h, w), MODEL, d, sn, [b], path=Z,
                     order=48, density=24)
    latent = k+15+np.r_[0, 1, 2, 3, 4, 6, -1]
    C = block_diag(sn.cov + MB_SD**2, noise)
    f = s*np.r_[np.ones(k), pred[0, :14]]
    C[:-2, :-2] += S[:k+14, :k+14] * f[None, :] * f[:, None]
    m = MB+25.+5*np.log10(chi*(1+sn.zhel)*cp.C100/h)
    r = np.r_[sn.mag-m, obs-pred[0]]
    G = np.zeros((len(r), 7))
    G[:-2] = S[:k+14, latent]*f[:, None]
    z = solve_triangular(cholesky(C, lower=True),
                         np.column_stack([r, G]), lower=True)
    mean = z[:, 1:].T @ z[:, 0]
    cov = S[np.ix_(latent, latent)] - z[:, 1:].T @ z[:, 1:]
    return probabilities(q[None, :], mean[None, :], cov[None, :, :], 24)[0]


def check(p, weights, probs):
    # sampling.py concatenates independent randomized Sobol replicates.
    # Their exact relative masses follow from the archived log evidences.
    with np.load(SAMPLE) as f:
        rz = f['logz_reps']
    mass = np.exp(rz-logsumexp(rz))
    ends = np.cumsum(mass)
    c = np.cumsum(weights)
    stop = np.argmin(abs(c[:, None]-ends), axis=0)
    np.testing.assert_allclose(c[stop], ends, atol=1e-11, rtol=0.)
    start = np.r_[0, stop[:-1]+1]
    numer = np.add.reduceat(weights[:, None]*probs, start, axis=0)
    leave_out = (numer.sum(0)-numer)/(1.-mass[:, None])
    se = leave_out.std(0)*np.sqrt(len(mass)-1)
    print('Jackknife standard error across', len(mass), 'Sobol replicates', se)
    # Check twelve points spread uniformly in weighted amplitude rank.
    idx = np.argsort(p[:, 3])
    selected = idx[np.searchsorted(np.cumsum(weights[idx]), (np.arange(12)+.5)/12)]
    exact = np.array([direct(q) for q in p[selected]])
    error = abs(exact - probs[selected])
    print('Maximum absolute error vs 1606-row Cholesky at 12 points', error.max(0))
    np.testing.assert_allclose(exact, probs[selected], atol=2.e-4, rtol=0.)


def main():
    from .activity import Activity
    from .background import REFERENCE
    from .state_space import solve as solve_ref
    print('Columns: D(.7)<0 and D(0)>0 | U(.5)>U(1) and U(.5)>U(0)')
    ref = solve_ref(REFERENCE, Activity.ZENO, np.log(A[::-1]), density=16)
    print('Fixed reference prior', np.array([crossing.stress_signs(ref, 1, 3),
                                              crossing.window_signs(ref, 0, 2, 3)]))
    coarse, base = prior(4), prior(8)
    np.testing.assert_allclose(base, coarse, rtol=0., atol=1.e-7)
    print('Uniform geometry prior', base)
    print('Absolute change, 4 vs 8 nodes per axis', abs(base-coarse))
    with TemporaryDirectory() as root:
        table = build(root)
        p, w, probs = evaluate(table)
    check(p, w, probs)
    post = w @ probs
    print('Posterior/prior odds ratios', (post/(1.-post))/(base/(1.-base)))
    print('PASS joint sign probabilities')


if __name__ == '__main__':
    main()
