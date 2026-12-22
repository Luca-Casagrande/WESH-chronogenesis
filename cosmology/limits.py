"""Paper II, sections 4.2, 6.2 and 7.2. Run python -B -m cosmology.limits."""
import csv
import json
from math import exp, sqrt
from pathlib import Path

import numpy as np
from scipy.constants import hbar, elementary_charge

from .activity import Activity, PLANCK_TIME_S, mixing_mev
from .background import REFERENCE
from .datasets import load_desi
from .forecasts import contrast_power, simple
from .observables import compression, response

RESULTS = Path(__file__).parent / 'results'


def limits(density):
    data = load_desi()
    c, z = (response(REFERENCE, law, data.z, data.kind, density=density)
            for law in (Activity.CONSTANT, Activity.ZENO))
    J = compression(data, z.mean)
    k, = data.radial[data.z[data.radial] == .934]
    C, Z = c.signal(), z.signal()*.002**2
    C *= Z[k, k]/C[k, k]
    # At zero measurement error both distributions still have full rank.
    for S, ratio in [(C, 1.), (Z, .665232763389)]:
        np.linalg.cholesky(S)
        K = J @ S @ J.T
        np.testing.assert_allclose(K[0, 2]/K[1, 2], ratio, atol=1e-8, rtol=0.)
    powers = []
    for noise in (1., 0.):
        a, b = C+noise*data.cov, Z+noise*data.cov
        r, s = J @ a @ J.T, J @ b @ J.T
        f2 = simple(a, b).power[0]
        f3 = simple(r, s).power[0]
        q = contrast_power(r, s)[0]
        if not 0 <= q <= f3 <= f2 <= 1:
            raise ArithmeticError('Ordering of the three tests')
        powers.append([f2, f3, q])
        print(density, noise, *(f'{x:.9f}' for x in powers[-1]))
    rows = np.array(powers)
    assert np.all(rows[1, :2] >= rows[0, :2])
    return rows


def histories():
    with (RESULTS/'sprint3/main.csv').open() as f:
        rows = list(csv.DictReader(f))
    ref, = (r for r in rows if r['node'] == '0.600_11')
    top = max(rows, key=lambda r: float(r['max_cond_logL']))
    np.testing.assert_allclose([float(ref[key]) for key in ('wb','wcb','kappa')],
                               [.02223, .14208, 6e-22], atol=0., rtol=1e-12)
    threshold = json.loads((RESULTS/'sprint2/LCDM.json').read_text())['logmax']
    # Under the original history law at fixed parameters, E[L] = L_hist.
    # This evaluates the RHS of Markov's inequality with an estimated mean.
    for r in (ref, top):
        print('node, kappa, best sampled logL, q0', r['node'], r['kappa'],
              r['max_cond_logL'], r['best_q0'])
    print('Reference logL_hist, jackknife SE, LCDM maximum', ref['logL'],
          ref['se_jack'], threshold)
    print('Estimated Markov upper bound at reference node',
          exp(float(ref['logL'])-threshold))


def scale():
    j = json.loads((RESULTS/'sprint2/WESH-Z.json').read_text())
    median = j['posterior']['sigma']['quantiles'][j['quantile_levels'].index(.5)]
    tau = REFERENCE.age_seconds
    energy = 1e3*hbar/(elementary_charge*sqrt(PLANCK_TIME_S*tau))
    ratio = mixing_mev(median, tau, r=1.5, weight=1.)/energy
    np.testing.assert_allclose(ratio, median*sqrt(3.5/1.5), rtol=1.e-13)
    print('Reference age (s), E_* (meV), median hbar omega_0/E_*', tau, energy, ratio)


if __name__ == '__main__':
    print('Fixed geometry, sigma_Z = 0.002, matched late rms, size = 0.05')
    print('Steps per log a, noise covariance multiplier, F2, F3, Q')
    np.testing.assert_allclose(limits(16), limits(32), rtol=0., atol=1.e-7)
    histories()
    scale()
    print('PASS power convergence, history bound and scale conversion')
