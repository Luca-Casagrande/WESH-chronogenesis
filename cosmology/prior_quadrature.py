"""Amplitude-prior sensitivity of the WESH-Z evidence against LCDM.

From the repository root, using the Sprint 2 environment:
    python -B -m cosmology.sprint2_grid /tmp/grid WESH-Z  # if needed
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m cosmology.prior_quadrature /tmp/grid

The evidence calculation uses no posterior weights. The archived importance
sample enters only the separate comparison at the end.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

import numpy as np
from scipy.special import roots_legendre
from .sensitivity import fixed
from .sprint2_grid import LIMITS


CAPS = np.array([.001, .002, .003, .004])
FLOOR = .0001
ARCHIVE = Path(__file__).parent / 'results' / 'sprint2'


def rule(n):
    """Composite Gauss-Legendre on sigma. Integrate both prior measures."""
    t, w = roots_legendre(n)
    # Split the first decade to resolve the 1/sigma density near the floor.
    edges = np.r_[0., FLOOR, .0003, CAPS]
    a, b = edges[:-1, None], edges[1:, None]
    s = (b+a)/2 + t*(b-a)/2
    ds = w*(b-a)/2
    s, ds = s.ravel(), ds.ravel()
    linear = [(s < cap)*ds/cap for cap in CAPS]
    logarithmic = (s > FLOOR)*ds/(s*np.log(CAPS[-1]/FLOOR))
    weights = np.vstack([*linear, logarithmic])
    np.testing.assert_allclose(weights.sum(1), 1., atol=2.e-10, rtol=0)
    return s, weights


def archived():
    """Importance-reweighted estimates. Cuts introduce sampling noise."""
    with np.load(ARCHIVE/'LCDM.npz') as lcdm, np.load(ARCHIVE/'WESH-Z.npz') as z:
        amp, wt = z['points'][:, 3], z['weights']
        normalization = np.exp(z['logz']-lcdm['logz'])
        err = normalization*np.hypot(z['logz_se'], lcdm['logz_se'])
    b = [wt[amp <= cap].sum()*CAPS[-1]/cap for cap in CAPS]
    select = amp >= FLOOR
    b.append((wt[select]/amp[select]).sum()*CAPS[-1]/np.log(CAPS[-1]/FLOOR))
    return normalization*np.array(b), err


def report(label, values):
    print(label, ' '.join(f'{v:.8f}' for v in values), flush=True)


def run(grid, jobs):
    if CAPS[-1] != LIMITS['WESH-Z'][0]:
        raise ValueError('Different maximum amplitude in the archived fit')
    # Both terms are integrated at the same Hermite order, including LCDM.
    base = np.array(fixed(('LCDM', 0., grid))[-2:])
    zero = np.array(fixed(('WESH-Z', 0., grid))[-2:])
    np.testing.assert_allclose(zero, base, atol=1.e-7, rtol=0)
    report('LCDM logZ, geometry orders 10 and 16:', base)
    print('B(WESH-Z/LCDM) using the common geometry priors and all four probes')
    print('Columns: uniform(0,cap) for cap =', *CAPS, 'then log-uniform', FLOOR, CAPS[-1])
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for n in (10, 18):
            amp, weight = rule(n)
            tasks = [('WESH-Z', s, grid) for s in amp]
            vals = np.array([v[-2:] for v in pool.map(fixed, tasks)])
            ratios = weight @ np.exp(vals-base)
            for i, geom in enumerate((10, 16)):
                report(f'Legendre {n}, Hermite {geom}:', ratios[:, i])
            results.append(ratios)
    coarse, fine = results
    estimate = fine[:, 1]
    report('Change under amplitude refinement:', estimate-coarse[:, 1])
    report('Change under geometry refinement:', estimate-fine[:, 0])
    np.testing.assert_allclose(estimate, coarse[:, 1], atol=5.e-5, rtol=0)
    np.testing.assert_allclose(estimate, fine[:, 0], atol=5.e-5, rtol=0)
    sampled, err = archived()
    report('Archived importance sample (reweighted):', sampled)
    print(f'Archived standard error for the original uniform cap 0.004: {err:.8f}')
    # Only the full prior has the original replicate-based standard error.
    if abs(estimate[3]-sampled[3]) > 5*err:
        raise ArithmeticError('Prior integral disagrees with the original evidence')
    print('PASS zero-amplitude equivalence, normalized priors, double refinement and full-prior evidence')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid', type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    run(args.grid, args.jobs)
