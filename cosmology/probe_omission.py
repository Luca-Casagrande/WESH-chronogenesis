"""Fixed-amplitude geometry integrals on principal subsets of the data.

From the repository root, using the existing Sprint 2 WESH-Z transfer grid:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m cosmology.probe_omission dense_grid

Retain the same normalized box prior and common history on each subset.
Every log ratio compares *the same data* at sigma_Z=0.002 and zero.
No external fit or new amplitude prior enters the calculation.
"""
import argparse
from types import SimpleNamespace

import numpy as np
from scipy.linalg import block_diag, cholesky, solve_triangular
from scipy.special import log_ndtr, logsumexp, roots_hermitenorm, roots_legendre

from . import bbn, cmb_prior as cp
from .history import Material, project
from .likelihood_joint import Joint, geometry, quadratic, unpack
from .mcmc_fit import peak, priors
from .sprint2_grid import H, W, B, inputs, MB, MB_SD


AMPLITUDE = .002
CASES = ('all', 'no_BBN', 'no_SN', 'no_BAO', 'no_Planck', 'no_theta')
LO, HI, CENTER, SCALE = priors('LCDM')


def indices(case):
    # The final two rows are the Planck densities, with zero signal.
    omit = {'no_BAO': np.arange(13), 'no_Planck': np.arange(13, 16),
            'no_theta': [13]}
    return np.delete(np.arange(16), omit.get(case, []))


def no_sn_table():
    """Unconditional BAO, acoustic and abundance block, before observing SN."""
    d, _ = inputs()
    empty = SimpleNamespace(z=np.empty(0))
    table = np.zeros((len(H), len(W), len(B), 137))
    for i, h in enumerate(H):
        for j, w in enumerate(W):
            cov, _ = project(Material(h, w), 'WESH-Z', d, empty, B, path=[])
            for k, row in enumerate(table[i, j]):
                block = cov[15*k:15*(k+1), 15*k:15*(k+1)]
                row[16:136] = block[np.triu_indices(15)]
                row[136] = block[-1, -1]
    return table


class Subset:
    def __init__(self, grid):
        ref = Joint('WESH-Z', grid)
        self.obs, self.noise = ref.obs, ref.noise
        self.axes = ref.table.weights
        # Apply the Sprint 2 amplitude interpolation once for this slice.
        coeff = ref.table.spline(np.arcsinh(AMPLITUDE/ref.table.scale))
        table = ref.table.fast.reshape(*ref.table.shape[:-1], 137)
        self.with_sn = np.einsum('k,ijklm->ijlm', coeff, table).reshape(-1, 137)
        self.without_sn = no_sn_table().reshape(-1, 137)

    def evaluate(self, p, case, sigma):
        pred, sn = geometry().predict(p)
        if case == 'no_SN':
            sn = np.zeros(len(p))
        ix = indices(case)
        resid = (self.obs-pred)[:, ix]
        noise = self.noise[np.ix_(ix, ix)]
        if sigma == 0:
            ll = sn + quadratic(resid, noise)[0]
            if case != 'no_BBN':
                ll += bbn.loglike(p[:, 1], 0., 0., 0.)
            return ll

        assert sigma == AMPLITUDE
        a, b, c = (f(p[:, i]) for i, f in zip((0, 2, 1), self.axes))
        basis = np.einsum('ni,nj,nk->nijk', a, b, c).reshape(len(p), -1)
        v = basis @ (self.without_sn if case == 'no_SN' else self.with_sn)
        mean, K, base = unpack(v)
        # Restriction commutes with conditioning on the retained SN block.
        active = ix[ix < 14]
        k = len(active)
        t = pred[:, active]
        a2 = sigma**2
        resid[:, :k] -= a2*t*mean[:, active]
        cov = np.broadcast_to(noise, (len(p), len(ix), len(ix))).copy()
        cov[:, :k, :k] += a2*t[:, :, None]*K[:, active[:, None], active]*t[:, None, :]
        ll, L, y = quadratic(resid, cov)
        cross = np.zeros_like(y)
        cross[:, :k] = K[:, 14, active]*t
        beta = np.linalg.solve(L, cross[..., None])[..., 0]
        mu = a2*(mean[:, 14] + (beta*y).sum(1))
        var = K[:, 14, 14] - a2*(beta*beta).sum(1)
        if np.any((var <= 0.) | (var > base*(1+1.e-5))):
            raise ArithmeticError('Conditional abundance variance')
        sd, prior = sigma*np.sqrt(np.minimum(var, base)), sigma*np.sqrt(base)
        if case == 'no_BBN':
            # Integrate only the inherited-mode physical domain.
            lb = log_ndtr((3.+mu)/sd) - log_ndtr(3./prior)
        else:
            lb = bbn.loglike(p[:, 1], mu, sd, prior)
        return ll + sn + v[:, 0] + lb


def integral(target, case):
    """Gauss-Hermite as in sensitivity.fixed, with a bounded matter rule
    when omitting the acoustic block leaves omega_cb weakly constrained.
    The local Hessian changes coordinates only, not the integrand.
    """
    _, mode = peak(target, 'LCDM', [CENTER])
    step = SCALE*.015
    d = np.diag(step)
    r = np.r_[d, -d]
    v = target((mode+r[:, None]+r[None, :]).reshape(-1, 3)).reshape(6, 6)
    Hloc = -(v[:3, :3]-v[:3, 3:]-v[3:, :3]+v[3:, 3:])/4/np.outer(step, step)
    # First axis is omega_cb, so replacing its rule leaves the others intact.
    perm = [2, 0, 1]
    A = np.linalg.cholesky(np.linalg.inv(Hloc[np.ix_(perm, perm)]))
    vals = []
    for n in (10, 16, 22):
        t, w = roots_hermitenorm(n)
        logw = np.log(w)+t*t/2
        t0, lw0 = t, logw
        if case == 'no_Planck':
            u, g = roots_legendre(n+6)
            half = (HI[2]-LO[2])/2
            t0 = (LO[2]+half*(1+u)-mode[2])/A[0, 0]
            lw0 = np.log(g*half/A[0, 0])
        coords = np.array(np.meshgrid(t0, t, t, indexing='ij')).reshape(3, -1).T
        x = mode + (coords @ A.T)[:, np.argsort(perm)]
        ok = ((x >= LO) & (x <= HI)).all(1)
        lw = (lw0[:, None, None]+logw[None, :, None]+logw[None, None, :]).ravel()
        lw += np.log(A.diagonal()/(HI-LO)).sum()
        pieces = np.array_split(x[ok], int(np.ceil(ok.sum()/512)))
        vals.append(logsumexp(lw[ok]+np.concatenate([target(q) for q in pieces])))
    return np.asarray(vals)


def dense_check(model):
    """Check all restrictions against independent full Cholesky solves."""
    d, sn = inputs()
    h, b, w = CENTER
    mean, _ = geometry().predict(CENTER[None])
    K, chi = project(Material(h, w), 'WESH-Z', d, sn, [b], path=[], order=48, density=24)
    m = MB+25+5*np.log10(chi*(1+sn.zhel)*cp.C100/h)
    n = len(m)
    S = np.r_[np.ones(n), mean[0, :14], 1.]
    K *= S[:, None]*S[None, :]
    N = block_diag(sn.cov+MB_SD**2, model.noise)
    data = np.r_[sn.mag-m, model.obs-mean[0]]
    diffs = []
    for sigma in (0., AMPLITUDE):
        C = N.copy()
        C[:-2, :-2] += sigma**2*K[:-1, :-1]
        rhs = sigma**2*np.r_[K[-1, :-1], 0., 0.]
        sd0 = sigma*np.sqrt(K[-1, -1])
        for case in CASES:
            ix = n+indices(case)
            if case != 'no_SN':
                ix = np.r_[np.arange(n), ix]
            L = cholesky(C[np.ix_(ix, ix)], lower=True)
            z, u = solve_triangular(L, np.stack((data[ix], rhs[ix]), axis=1), lower=True).T
            ll = -.5*(z@z+len(ix)*np.log(2*np.pi))-np.log(L.diagonal()).sum()
            sd = np.sqrt(sd0**2-u@u)
            if case != 'no_BBN':
                ll += bbn.loglike(b, z@u, sd, sd0)
            elif sigma:
                ll += log_ndtr((3.+z@u)/sd)-log_ndtr(3./sd0)
            diffs.append(abs(ll-model.evaluate(CENTER[None], case, sigma)[0]))
    print('Max abs logL error vs dense Cholesky at', CENTER, max(diffs), flush=True)
    assert max(diffs) < .002


def run(grid):
    model = Subset(grid)
    dense_check(model)
    print('Fixed sigma_Z', AMPLITUDE, 'versus zero. Same uniform geometry prior for each ratio.')
    print('Case, logL_marg(0), logL_marg(sigma), delta at orders 10,16,22, full-minus-subset at 22')
    for case in CASES:
        ref, test = [integral(lambda p: model.evaluate(p, case, s), case)
                     for s in (0., AMPLITUDE)]
        delta = test-ref
        if case == 'all':
            full = delta[-1]
            assert abs(full-1.7320144) < 1.e-5
        print(case, *(f'{z:.9f}' for z in [ref[-1], test[-1], *delta, full-delta[-1]]), flush=True)
        assert max(abs(ref[-1]-ref[-2]), abs(test[-1]-test[-2])) < .001
    print('PASS geometry quadrature and principal-subset checks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid')
    run(parser.parse_args().grid)
