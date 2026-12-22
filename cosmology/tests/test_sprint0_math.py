"""Reproduce the 13 Sprint 0 checks from the repository root.

    python -B cosmology/tests/test_sprint0_math.py

All numerical regression targets are confined to the checks. The only data
input is the chronological redshift column from the release v2.1.0 CSV.
"""
from itertools import combinations
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.special import roots_legendre

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cosmology.activity import Activity, exact_block, mixing_mev
from cosmology.background import DUST, RADIATION, REFERENCE
from cosmology.cones_ode import direct_cones
from cosmology.crossing import stress_signs, window_signs, w_de
from cosmology.state_space import radial_covariance, solve

C, Z = Activity.CONSTANT, Activity.ZENO
DENSITIES = (16, 32, 64)
RADIAL = ROOT / "zeno" / "desi_dr2_radial.csv"


def correlation(matrix):
    scale = np.sqrt(np.diag(matrix))
    return matrix / np.outer(scale, scale)


def rank_checks(sol, idx, sigma):
    """Test both laws on ten epochs with five distinct, ordered intervals.

    Nonsingular diagonal scaling preserves ranks. Test all nine temporal
    cuts and every ordered quadruple. The common structure is independent
    of the discriminating ratio tested separately on the DESI endpoints.
    """
    joint = sol.joint(idx, sigma)
    X, Y = joint[::3, ::3], joint[1::3, 1::3]
    zeta = X*np.outer(3*sol.e2[idx], 3*sol.e2[idx])
    report = []
    valid = True
    for name, matrix, bound, width in (
            ("zeta", zeta, 1, 1), ("Y", Y, 2, 1), ("S", joint, 3, 3)):
        K = correlation(matrix)
        np.linalg.cholesky(K)
        full = np.linalg.matrix_rank(K)
        cuts = [np.linalg.matrix_rank(K[:j, j:]) for j in range(width, len(K), width)]
        valid &= full == len(K) and max(cuts) <= bound
        report.append(f"{name}={full}/{len(K)} off={max(cuts)}")

    # Independent shell identity for X, including each diagonal.
    volumes = sol.volume[idx]
    shell = np.minimum.outer(sol.weighted[idx], sol.weighted[idx])
    xscale = 8*np.pi*sigma/(3*sol.e2[idx]*volumes)
    np.testing.assert_allclose(X, shell*np.outer(xscale, xscale), rtol=2e-9, atol=0)
    B = radial_covariance(sol, idx, sigma)

    def max_minor(matrix):
        return max(abs(np.linalg.det(matrix[np.ix_(q[:2], q[2:])]))
                   for q in combinations(range(len(matrix)), 4))

    return bool(valid), " ".join(report), max_minor(B), max_minor(correlation(B))


def evaluate(density):
    # Pure backgrounds test the scale-free solutions including the initial tail.
    rad = solve(RADIATION, Z, [RADIATION.radiation_epoch(), 0.], density)
    dust = solve(DUST, Z, [0.], density)
    P = rad.covariance[0, 0, 0]
    c = rad.covariance[0, 0, 1]
    R = rad.covariance[0, 1, 1]
    # Check the tail separately by integrating over t = a'/a_B.
    # c/P = 4 integral t^5 dt, R/P = 8 integral t(1-t^4) dt.
    x, w = roots_legendre(density)
    t = (1+x)/2
    np.testing.assert_allclose([c/P, R/P], [2*w @ t**5, 4*w @ (t*(1-t**4))],
                               atol=0, rtol=1e-10)
    for bg, sol in ((RADIATION, rad), (DUST, dust)):
        direct = direct_cones(bg, [1.], Z, order=density)
        np.testing.assert_allclose([sol.volume[-1], sol.weighted[-1]],
                                   direct[:, 0], rtol=1e-11, atol=0)

    z = np.loadtxt(RADIAL, delimiter=",", skiprows=1, usecols=1)
    if z.shape != (6,) or not np.all(np.diff(z) < 0):
        raise ValueError("Expected six chronological radial redshifts.")
    endpoints = -np.log1p(z)
    probe = np.linspace(-np.log1p(1e4), 0., 10*density+1)
    ordered = np.linspace(-1.6, 0., 10)
    events = -np.log1p([1., .7, .5, 0.])
    # Additional Gaussian nodes for an integral check of L(0)-L(n).
    left = endpoints[3]
    qn, qw = x*(-left/2)+left/2, w*(-left/2)
    n = np.unique(np.concatenate([probe, ordered, events, endpoints, qn]))
    obs = np.searchsorted(n, endpoints)
    sample = np.searchsorted(n, probe)
    cut = np.searchsorted(n, ordered)
    evt = np.searchsorted(n, events)
    line = np.searchsorted(n, np.r_[left, qn, 0.])
    background = REFERENCE
    transfer = {}
    diagnostics = {}
    for law, sigma in ((C, 5.345e-4), (Z, .002)):
        sol = solve(background, law, n, density)
        transfer[law] = sol
        np.testing.assert_allclose(sol.age[-1], background.age, rtol=1e-11, atol=0)
        direct = direct_cones(background, np.exp(probe), law, order=24+density//2)
        ode = np.array([sol.volume[sample], sol.weighted[sample]])
        diff = abs(ode-direct)
        abs_err = diff.max(axis=1)
        rel_err = (diff/direct).max(axis=1)
        rank = rank_checks(sol, cut, sigma)
        # Compare Cov(Y(left), Xi(left)) with direct quadrature of
        # Cov(Y(left),Y(v))/(a E) over the line of sight.
        S = sol.joint(line)
        projected = sol.xi_rows(line)[0] @ S[:, 1]
        weights = qw/(np.exp(qn)*np.sqrt(sol.e2[line[1:-1]]))
        integrated = weights @ S[1, 1::3][1:-1]
        np.testing.assert_allclose(projected, integrated, rtol=2e-9, atol=0)
        diagnostics[law] = (abs_err, rel_err, rank, abs(projected/integrated-1))
    u, v = transfer[C], transfer[Z]

    def response_ratio(sol):
        b = radial_covariance(sol, obs)
        return b[0, 2]/b[1, 2]

    def rms(sol, i):
        return np.sqrt(sol.covariance[i, 1, 1])

    # The activity implementation includes the finite-time four-ODE block.
    # Check alignment, its quadratic onset, and the zero-mixing limit.
    r, eps, dt = 1.5, .05, 1e-5
    block = exact_block([0., dt], r, eps)
    np.testing.assert_array_equal(block[0], [1., 0., 0., 0., 0.])
    np.testing.assert_allclose(block[1, 4]/dt**2, 8*r*eps**2, rtol=2e-5, atol=0)
    np.testing.assert_array_equal(exact_block([0., 1.], r, 0.)[:, 4], [0., 0.])
    np.testing.assert_allclose(w_de(1., 1., 1.), -1.)
    return {
        "gamma": rad.e2[-1]**2 * rad.volume[-1],
        "rad age": rad.weighted[-1]/rad.volume[-1],
        "dust age": dust.weighted[-1]/dust.volume[-1],
        "R/P": R/P, "Rperp/P": (R-c*c/P)/P,
        "gain C": rms(u, obs[3]), "gain Z": rms(v, obs[3]),
        "rms dust": .020*rms(dust, -1), "rms ref": .020*rms(v, -1),
        "ratio C": response_ratio(u), "ratio Z": response_ratio(v),
        "D signs": stress_signs(v, evt[1], evt[3]),
        "U windows": window_signs(v, evt[0], evt[2], evt[3]),
        "meV .002": mixing_mev(.002, background.age_seconds),
        "meV .020": mixing_mev(.020, background.age_seconds),
        "checks": diagnostics, "samples": len(probe),
    }


def reference_energy(sigma):
    """Independent SI expression with frozen constants, without display rounding."""
    planck, charge = 6.62607015e-34, 1.602176634e-19
    r, weight, time, age = 1.5, 1., 5.391247e-44, 4.35e17
    return (planck*1000/(2*np.pi*charge) * sigma
            * np.sqrt((2+r)/(r*weight**2*time*age)))


# Targets are used only after all numerical predictions have been produced.
# For #11 and #12 the published blueprint gives rounded orientation values.
# Check both convergence and agreement with those values.
TARGETS = {
    1: [("gamma", np.pi/210, "rel", 1e-10)],
    2: [("rad age", 1/3, "abs", 1e-10)],
    3: [("dust age", 33/91, "abs", 1e-8)],
    4: [("R/P", 8/3, "rel", 1e-8), ("Rperp/P", 20/9, "rel", 1e-8)],
    6: [("gain C", 72.2983, "rel", 5e-4)],
    7: [("gain Z", 19.3228, "rel", 5e-4)],
    8: [("rms dust", .707087, "rel", 1e-4), ("rms ref", .31947, "rel", 1e-4)],
    9: [("ratio C", 1., "abs", 1e-5), ("ratio Z", .66523, "abs", 1e-5)],
    11: [("D signs", .22198, "abs", 1e-5)],
    12: [("U windows", .16096, "abs", 1e-5)],
    13: [("meV .002", reference_energy(.002), "rel", 1e-6),
         ("meV .020", reference_energy(.020), "rel", 1e-6)],
}


def test_sprint0_math():
    print("WESH Paper II | Sprint 0 | prescribed flat backgrounds")
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    print("N = fixed DOP853 steps per e-fold plus exact observation knots.")
    print("C = constant; Z = linear in proper age. Absolute and relative errors are unsigned.")
    print("05: maximum pointwise errors, V and W vs nested quadrature on [0,10000].")
    print("10: global ranks, max off-block ranks (limits 1/2/3), raw and normalized")
    print("    |det| < 1e-13 (relative error undefined at zero), Xi relative error.")
    runs = []
    for density in DENSITIES:
        print(f"Integrating N={density}", flush=True)
        runs.append(evaluate(density))
    failures = []
    for number in range(1, 14):
        passed = True
        print(f"\n[{number:02d}]")
        if number in (5, 10):
            for density, row in zip(DENSITIES, runs):
                for law, name in ((C, "C"), (Z, "Z")):
                    abs_err, rel_err, rank, xi = row["checks"][law]
                    if number == 5:
                        for col, field in enumerate(("V", "W")):
                            print(f"N={density} {row['samples']} nodes {name} {field} "
                                  f"abs={abs_err[col]:.4e} rel={rel_err[col]:.4e} < 1e-9")
                        passed &= bool(np.all(rel_err < 1e-9))
                    else:
                        ok, ranks, minor, normalized = rank
                        print(f"N={density} {name} {ranks} det={minor:.3e} "
                              f"normalized={normalized:.3e} Xi={xi:.3e}")
                        passed &= ok and minor < 1e-13 and normalized < 1e-13
        else:
            for label, target, criterion, tol in TARGETS[number]:
                print(f"{label} target={target:.14g} {criterion} < {tol:g}")
                values = np.array([row[label] for row in runs])
                for density, value in zip(DENSITIES, values):
                    err = abs(value-target)
                    rel = err/abs(target)
                    print(f"N={density} {value:.14g} abs={err:.4e} rel={rel:.4e}")
                    passed &= (err if criterion == "abs" else rel) < tol
                delta = abs(np.diff(values))
                print("successive |delta|", *(f"{v:.4e}" for v in delta))
                if number in (11, 12):
                    passed &= bool(np.all(delta < 1e-5))
        print("PASS" if passed else "FAIL")
        if not passed:
            failures.append(number)
    print(f"\nInternal numerical checks: {13-len(failures)}/13 passed")
    if failures:
        raise AssertionError(f"Failed groups: {failures}")


if __name__ == "__main__":
    test_sprint0_math()
