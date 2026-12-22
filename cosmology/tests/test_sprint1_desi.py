"""Run from the root with python -B cosmology/tests/test_sprint1_desi.py."""
from hashlib import sha256
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
import scipy
from scipy.linalg import block_diag, null_space
from scipy.special import ndtr
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cosmology.activity import Activity
from cosmology.background import FlatFRW, REFERENCE
from cosmology.datasets import load_desi, DATA_DIR, SHA256
from cosmology.forecasts import (ALPHA, BBN_CAP, BBN_ERROR, Profiler, bbn_domain,
                                 calibrated_cut, contrast_power, make_bank,
                                 mc_check, quadratic_sf, simple, spectrum, tie_probability)
from cosmology.observables import (H_STAR, RD, RULER, compression, distances,
                                   luminosity_signal, response)

C, Z = Activity.CONSTANT, Activity.ZENO
SZ, SC = .002, .0005345
CURVE = np.array([0., .000025, .00005, .0001, .00025, .0005, .001, .0015,
                  .002, .0025, .003, .0035, .004])
FINE = np.linspace(.18, .42, 49).round(8)
T = np.array([0., .000125, .00025, .0005, .00075, .001, .0015, .002,
              .0025, .003, .004, .005, .006, .008, .012])
TC_BBN = np.linspace(0, .000034, 12)


def rng(tag):
    # Independent deterministic streams by task, not selected realizations.
    return np.random.Generator(np.random.Philox(int.from_bytes(
        sha256(("WESH Sprint 1 / "+tag).encode()).digest()[:16], "big")))


def templates_at(data, om, density=16):
    bg = FlatFRW(matter=float(om))
    pair = {}
    for law in (C, Z):
        r = response(bg, law, data.z, data.kind, density=density)
        pair[law] = (np.r_[r.mean, 0.], r.signal(bbn=True))
    return pair


def banks(data, templates, ratio, refined=False):
    """Joint null/alternative grids. Use finer cells for a paired mesh check."""
    def mesh(t):
        return np.sort(np.r_[t, (t[1:]+t[:-1])/2]) if refined else t
    mean = templates[.3][C][0][:-1]
    op = compression(data, mean)
    n = data.cov
    return {f: {l: make_bank(templates, l, noise, mesh(
                T if l == Z else TC_BBN if f == "F4" else ratio*T),
                bbn=(f == "F4"), project=mat) for l in (C, Z)}
            for f, noise, mat in (("F2", n, None), ("F3", op @ n @ op.T, op),
                                  ("F4", block_diag(n, BBN_ERROR**2), None))}


def direct_profile(bank, x):
    """Slow, independent NLL on a short bank, including the BBN cross term."""
    from scipy.optimize import minimize_scalar
    from cosmology.forecasts import QMAX, QMIN

    scores = []
    for t, mu, S in zip(bank.amplitude, bank.mean, bank.signal):
        def nll(q):
            mult = np.full(len(mu), t)
            if bank.bbn:
                mult[-1] /= q
            cov = bank.noise + S*np.outer(mult, mult)
            dx = x-q*mu
            return np.linalg.slogdet(cov)[1]+dx @ np.linalg.solve(cov, dx)
        left = max(QMIN, t*np.sqrt(S[-1, -1])/BBN_CAP) if bank.bbn else QMIN
        fit = minimize_scalar(nll, bounds=(left, QMAX), method="bounded",
                              options={"xatol": 1e-11})
        scores.append(min(fit.fun, nll(left), nll(QMAX)))
    return min(scores)


def model_draws(bank, theta, draws, tag):
    """Generate at the indicated true Omega_m, ruler ratio q and physical sigma."""
    om, q, sigma = theta
    k = np.flatnonzero(bank.om == om)[0]
    scale = np.full(len(bank.noise), q*sigma)
    if bank.bbn:
        scale[-1] = sigma
    cov = bank.noise + bank.signal[k]*np.outer(scale, scale)
    return q*bank.mean[k]+rng(tag).standard_normal((draws, len(scale))) @ np.linalg.cholesky(cov).T


def profile_scores(samples, fits):
    alt, zero = fits[Z].minimum(samples)
    null, _ = fits[C].minimum(samples)
    score = null-alt
    score[abs(score) < 1e-9] = 0.  # shared boundary ties
    return np.column_stack((score, np.where(zero-alt > 1e-9, zero-alt, 0.)))


def composite(protocol, bank, refined, ratio, draws=32768):
    """Conditional parametric Monte Carlo. Both families refit every mock.

    Critical values use the largest order statistic over a reported null
    design. No claim of uniform size over the continuum of true nuisances.
    """
    print(f"\n{protocol} composite | calibration per null {draws} | per Z {draws}", flush=True)
    fit = {l: Profiler(bank[l]) for l in (C, Z)}
    fine = {l: Profiler(refined[l]) for l in (C, Z)}
    amp = [.00001, .00002, .000029] if protocol == "F4" else [ratio*a for a in (.001,.002,.004)]
    design = [(.3, 1., s) for s in [0., *amp]]
    design += [(om, q, s) for om, q in ((.26, .97), (.34, 1.03)) for s in [0., amp[1]]]
    cuts, detection, checks, base = [], [], [], []
    for i, theta in enumerate(design):
        x = model_draws(bank[C], theta, draws, f"{protocol} null {theta}")
        scores = profile_scores(x, fit)
        cuts.append(calibrated_cut(scores[:, 0]))
        if theta[2] == 0:
            detection.append(calibrated_cut(scores[:, 1]))
            base.append(scores[:, 1])
        checks.append(scores[:, 0])
        print("null (Om,q,sC) %.3f %.3f %.8g cuts %.7g %.7g" % (*theta, *cuts[-1]))
    critical = np.array([np.max(cuts, axis=0), np.max(detection, axis=0)])
    print("largest cuts (5%,3s)", protocol, critical[0])
    if protocol == "F2":
        print("largest cuts (5%,3s) F1", critical[1])
    ties = np.array([tie_probability(samples, cut) for samples, cut in
                     zip((checks, base), critical)])
    def reject(score, j):
        return (score[:, None] > critical[j]) + ties[j]*(score[:, None] == critical[j])

    for j in range(2 if protocol == "F2" else 1):
        pool = checks if j == 0 else base
        size = np.max([reject(s, j).mean(0) for s in pool], axis=0)
        if np.any(size > ALPHA+1e-10):
            raise ArithmeticError("Calibration size exceeded.")
        print("tie rejection weights", protocol if j == 0 else "F1", ties[j],
              "max size", size)
    # Independent validation, including a nuisance value between calibration points.
    for theta in [(.30, 1., 0.), (.28, 1.015, .5*(amp[0]+amp[1]))]:
        x = model_draws(bank[C], theta, draws, f"{protocol} validation {theta}")
        sc = profile_scores(x, fit)
        print("holdout", tuple(map(float,theta)), "size", reject(sc[:, 0], 0).mean(axis=0))
        if protocol == "F2" and theta[2] == 0:
            print("F1 holdout size", reject(sc[:, 1], 1).mean(axis=0))
    print("sigmaZ    P05       P3s       SE05      SE3s",
          "    F1_P05   F1_P3s   F1_SE05   F1_SE3s" if protocol == "F2" else "")
    for sz in CURVE:
        x = model_draws(bank[Z], (.3, 1., sz), draws, f"{protocol} power {sz}")
        scores = profile_scores(x, fit)
        values = []
        for j in range(2 if protocol == "F2" else 1):
            p = reject(scores[:, j], j).mean(axis=0)
            values.extend([*p, *np.sqrt(p*(1-p)/draws)])
        print(f"{sz:.6f}", *(f"{v:.7f}" for v in values))
        if sz == SZ:
            local_cut = cuts[2]
            local_ties = tie_probability([checks[2]], local_cut)
            local_power = ((scores[:, :1] > local_cut) +
                           local_ties*(scores[:, :1] == local_cut)).mean(0)
            print("  reference-null-only calibration: sC", float(amp[1]),
                  "powers", local_power)
            trial = profile_scores(x[:2048], fine)
            p0 = scores[:2048]
            for j in range(2 if protocol == "F2" else 1):
                change = abs(trial[:, j]-p0[:, j])
                switches = ((trial[:, j, None] > critical[j]) !=
                            (p0[:, j, None] > critical[j])).mean(axis=0)
                print("  mesh check", protocol if j == 0 else "F1",
                      "median,p95 |delta LRT|", np.quantile(change, [.5,.95]),
                      "fixed-cut flips", switches)
    print("Composite complete", protocol, flush=True)


def profile_suite(data, template_grid, ratio):
    from dataclasses import replace
    grids = [banks(data, {o:template_grid[o] for o in FINE[::2]}, ratio),
             banks(data, template_grid, ratio, refined=True)]
    print("Composite design conditional on fixed radiation, fixed r_d, unit tau0 convention.")
    print("Omega_m grid [.18,.42] step .01. q=RULER/(H_* r_d) in [.85,1.15].")
    print("Profile t=q*sigma. Z grid", T, "C grid=Z grid times", ratio)
    print("F4 C grid", TC_BBN, "with s_perp <= ", BBN_CAP)
    print("Mesh check halves intervals in Om and t. Both models include zero.")
    print("Power includes analytic averaging of randomized boundary ties.")
    print("Binomial SE excludes uncertainty of estimated cuts. A zero count has resolution 1/N.")
    print("Finite-design calibration, no Wilks approximation.")
    for name in ("F2", "F3", "F4"):
        bank, refined = [g[name] for g in grids]
        for l in (C, Z):
            b = bank[l]
            idx = np.linspace(0, len(b.om)-1, 13).astype(int)
            small = replace(b, om=b.om[idx], amplitude=b.amplitude[idx],
                            mean=b.mean[idx], signal=b.signal[idx])
            x = model_draws(b, (.3, 1., .00002 if l == C else SZ), 4, name+l.name)
            np.testing.assert_allclose(Profiler(small).minimum(x)[0],
                                       [direct_profile(small, sample) for sample in x],
                                       rtol=0, atol=1e-7)
        print(name, "D_shape = min DB on nuisance bank, t refined on best matter slice; columns sZ DB Omega q sigmaC")
        iz = np.flatnonzero(bank[Z].om == .3)[0]
        for sz in CURVE[1:]:
            alt = bank[Z].noise+sz**2*bank[Z].signal[iz]
            best = bank[C].shape(bank[Z].mean[iz], alt)
            if not np.isfinite(best).all() or best[0] < 0:
                raise ArithmeticError("Invalid D_shape.")
            print(f"{sz:.6f}", *(f"{v:.9g}" for v in best))
        composite(name, bank, refined, ratio)


def run_profiles(data):
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat
    print("Integrating both activities on 49 matter backgrounds...", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        grid = dict(zip(FINE, pool.map(templates_at, repeat(data), FINE)))
    p = grid[.30]
    k = data.radial[np.flatnonzero(data.z[data.radial] == .934)[0]]
    ratio = np.sqrt(p[Z][1][k, k]/p[C][1][k, k])
    profile_suite(data, grid, ratio)


def input_checks(data):
    print("WESH Paper II | Sprint 1 | DESI DR2 forecast, no data fit")
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    for name in SHA256:
        print(name, sha256((DATA_DIR/name).read_bytes()).hexdigest())
    # Both files must fail closed even on a change invisible to loadtxt.
    with tempfile.TemporaryDirectory() as tmp:
        for bad in SHA256:
            for name in SHA256:
                raw = (DATA_DIR/name).read_bytes()
                (Path(tmp)/name).write_bytes(raw+(b" " if name == bad else b""))
            try:
                load_desi(tmp)
            except ValueError as exc:
                if "SHA-256" not in str(exc):
                    raise
            else:
                raise AssertionError("Corrupt input accepted.")
    if data.radial[-1] >= data.transverse[-1]:
        raise AssertionError("Ly-alpha ordering changed.")
    print("File order", " ".join(f"{z:g}/{k[:2]}" for z, k in zip(data.z, data.kind)))
    print("H_*", H_STAR, "km/s/Mpc; r_d", RD, "Mpc; fixed ruler", RULER, "km/s")
    for df in (1, 2, 6, 13):
        for x in [df, chi2.isf(ALPHA[1], df)]:
            np.testing.assert_allclose(quadratic_sf(x, np.ones(df)), chi2.sf(x, df),
                                       atol=1e-9, rtol=0)
    # P(G1^2 > 3 G2^2) = 1/3 by uniform angle.
    np.testing.assert_allclose(quadratic_sf(0., [1., -3.]), 1/3, atol=1e-10, rtol=0)
    print("PASS input hashes, corruption rejection, label order, Imhof reference laws")


def operator_checks(data, r):
    # Independent first variations from a smooth trial Y=1+z.
    # Integrate the perturbed distance itself, including the isotropic cube root.
    from scipy.integrate import quad
    bg = REFERENCE
    h = 2.e-6
    factor = 299792.458/RULER
    n = np.unique(np.r_[bg.radiation_epoch(), -np.log1p(data.z), 0.])
    s = np.zeros(3*len(n))
    s[1::3] = np.exp(-n)
    # A common offset in cumulative L cancels exactly.
    def e(z):
        return np.sqrt(bg.E2(1/(1+z)))
    for i, t in enumerate(n[1:], 1):
        s[3*i+2] = -quad(lambda x: (1+x)/e(x), 0, np.expm1(-t))[0]

    def distance(delta, z, kind):
        def dh(x):
            return factor/(e(x)*np.sqrt(1+delta*(1+x)))
        dm = quad(dh, 0, z)[0]
        return {"DM_over_rs": dm, "DH_over_rs": dh(z),
                "DV_over_rs": np.cbrt(z*dm**2*dh(z))}[kind]

    fd = np.array([(distance(h,z,k)-distance(-h,z,k))/(2*h)
                   for z,k in zip(data.z, data.kind)])
    predicted = r.operator() @ s
    np.testing.assert_allclose(predicted, fd, rtol=2e-9, atol=0)
    np.testing.assert_allclose(r.operator()[:, 2::3].sum(1), 0., atol=1e-13)
    # B Jacobian tested separately at the same fixed reference.
    idx = data.radial[::-1]
    a4 = (1+data.z[idx])**-4
    def slopes(delta):
        dh = (r.mean+delta*fd)[idx]
        return np.diff(a4/dh**2)[::2]/np.diff(a4)[::2]*factor**2
    bfd = (slopes(h)-slopes(-h))/(2*h)
    J = compression(data, r.mean)
    np.testing.assert_allclose(J@fd, bfd, rtol=2e-9, atol=0)
    print("PASS 13 Jacobian rows and B compression, max relative FD errors",
          max(abs(predicted/fd-1)), max(abs((J@fd)/bfd-1)))


def sensitivity(data, c, z):
    """Separate the change of Jacobian from the change of noise input."""
    rad = data.radial
    select = np.eye(13)[rad]
    J = compression(data, c.mean)
    tab = np.loadtxt(ROOT/"zeno"/"desi_dr2_radial.csv", delimiter=",", skiprows=1,
                     usecols=(1, 2, 3))[::-1]
    np.testing.assert_array_equal(tab[:, 0], data.z[rad])
    print("Reconciliation with rounded WESH amplitudes, C=.0005345 Z=.002")
    print("source DB6 DB3 loss(%) power6(%) power3(%)")
    for name, norm in (("release", c.mean), ("observed", data.mean),
                       ("TableIV", None), ("H68.37_sensitivity", c.mean*H_STAR/68.37)):
        if norm is None:
            # Rounded means AND rounded errors, same redshift order.
            noise = np.diag((tab[:, 2]/tab[:, 1])**2)
        else:
            noise = select @ data.cov @ select.T/np.outer(norm[rad], norm[rad])
        # Fractional units. The same chronological projection acts on
        # corresponding fractional distance residuals in all four cases.
        P = J[:, rad]*c.mean[rad]
        a, b = [noise+scale**2*(select @ r.signal(np.ones(13)) @ select.T)
                for scale, r in ((SC, c), (SZ, z))]
        six, three = simple(a, b), simple(P @ a @ P.T, P @ b @ P.T)
        print(name, f"{six.db:.10f} {three.db:.10f} {100*(1-three.db/six.db):.6f}",
              f"{100*six.power[0]:.6f} {100*three.power[0]:.6f}")
        if name == "release":
            np.testing.assert_allclose(1-three.db/six.db, .9678, atol=.0001, rtol=0)
            print("  deviations from blueprint DB6, DB3, power6, power3 (fractions)",
                  np.array([six.db-.030823, three.db-.000992,
                            six.power[0]-.1139, three.power[0]-.0644]))
        if name == "TableIV":
            np.testing.assert_allclose(six.db, .030566, atol=5e-7, rtol=0)
    print("68.37 is a sensitivity example only. The main reference uses age-derived H_*.")
    print("Two-mode share uses the two largest individual DB contributions.")
    for name, norm in (("reference", c.mean), ("observed", data.mean)):
        A, B = [r.signal(norm)*s**2 for r, s in ((c, SC), (z, SZ))]
        lam, modes, terms = spectrum(data.cov+A, data.cov+B)
        best = np.argsort(terms)[::-1]
        print(name, "DB13", terms.sum(), "share", terms[best[:2]].sum()/terms.sum())
        print("  eigenvalues in descending DB order", lam[best])
        print("  DB fractions", terms[best]/terms.sum())
        if name == "reference":
            print("  first two contrasts in file order, unit variance under C")
            print(modes[:, best[:2]].T)
        else:
            if terms[best[:2]].sum()/terms.sum() <= .927:
                raise AssertionError("Observed-normalization concentration regression.")
        np.testing.assert_allclose(modes.T @ (data.cov+B) @ modes, np.diag(lam), atol=2e-12)

    def corr(cov):
        i, j = data.radial, data.transverse
        return cov[i, j]/np.sqrt(cov[i, i]*cov[j, j])

    a, b = SC**2*c.signal(), SZ**2*z.signal()
    for name, matrix in (("noise", data.cov), ("C", a), ("Z", b)):
        print("DM,DH correlations", name, corr(matrix))
    if not np.all((corr(data.cov) < 0) & (corr(a) > 0) & (corr(b) > 0)):
        raise AssertionError("Unexpected sign of within-bin correlations.")
    print("13D geometry diagnostics, rounded scales: name DB accuracy P05 P3s")
    step = 1.e-5
    dm = [distances(FlatFRW(matter=.3+s), data.z, data.kind)[0] for s in (-step, step)]
    directions = np.column_stack((-c.mean, (dm[1]-dm[0])/(2*step)))
    for tag, noise, P in (("published", data.cov, np.eye(13)),
                          ("diag_noise", np.diag(np.diag(data.cov)), np.eye(13)),
                          ("remove_scale", data.cov, null_space(directions[:, :1].T)),
                          ("remove_both", data.cov, null_space(directions.T))):
        for name, base in (("F1", noise), ("F2", noise+a)):
            t = simple(P.T @ base @ P, P.T @ (noise+b) @ P)
            print(tag, name, t.db, t.accuracy, *t.power)
    print("Projection removes local mean directions only. See composite tests for refits.")


def report_pair(name, a, b, draws=131072):
    """The log reports probabilities as fractions and KL in both directions."""
    t = simple(a, b)
    print(name, *(f"{v:.9g}" for v in (t.db, t.kl10, t.kl01, t.accuracy, *t.power)))
    if not np.array_equal(a,b) and draws:
        sim = mc_check(a,b,t,draws,rng("independent "+name))
        theory = np.r_[t.accuracy, ALPHA, t.power]
        se = np.sqrt(theory*(1-theory)/draws)
        if np.any(abs(sim-theory) > 6*se+6/draws):
            raise ArithmeticError(f"Monte Carlo cross-check failed for {name}: {sim-theory}")
        print("  MC", *(f"{v:.7f}" for v in sim))
    return t


def fixed_suite(data, c, z, ratio):
    mean = z.mean
    op = compression(data, mean)
    rad = np.eye(13)[data.radial]
    noise = block_diag(data.cov, BBN_ERROR**2)
    a, b = c.signal(bbn=True), z.signal(bbn=True)
    for s, target in ((a, 1.), (b, .66523)):
        cov = op @ s[:-1,:-1] @ op.T
        signal_ratio = cov[0,2]/cov[1,2]
        np.testing.assert_allclose(signal_ratio, target, atol=1e-5, rtol=0)
        print("signal ratio from propagated B", signal_ratio)
    # Independent G.5 limits. The smooth reference includes tiny matter at B.
    p = 4480*np.pi/3
    expected = 43/7*np.sqrt([397*p, (20/27)*p/REFERENCE.age_seconds])
    np.testing.assert_allclose(np.sqrt([a[-1,-1], b[-1,-1]]),expected,rtol=2e-6,atol=0.)
    # Conserved inherited mode checked independently on the radial rows.
    for s in (a, b):
        profile = (7/43)*REFERENCE.radiation/REFERENCE.F(1/(1+data.z[data.radial]))
        np.testing.assert_allclose(s[data.radial,-1]/s[-1,-1],
                                   -.5*mean[data.radial]*profile, rtol=3e-6, atol=0.)
    print("Fixed geometry, exact equality of rms Y at z=.934. sigma_C/sigma_Z =", ratio)
    print("Simple tests, equal priors for accuracy. alpha =", ALPHA)
    print("Label sigmaZ DB KL(Z||null) KL(null||Z) accuracy P05 P3s")
    print("MC rows: accuracy size05 size3s P05 P3s. 131072 per law per nonzero pair.")
    print("F4 includes BBN-BAO covariance. STRESS is outside the curvature screen.")
    print("Q is a separate lower-tail R=1 moment test.")
    for sz in CURVE:
        sc = ratio*sz
        A, B = noise+sc**2*a, noise+sz**2*b
        ca, zb = A[:-1,:-1], B[:-1,:-1]
        ra, rb = rad @ ca @ rad.T, rad @ zb @ rad.T
        ba, bb = op @ ca @ op.T, op @ zb @ op.T
        p1 = report_pair(f"F1_13 {sz:.6f}", data.cov, zb)
        p2 = report_pair(f"F2_13 {sz:.6f}", ca, zb)
        p6 = report_pair(f"F2_6 {sz:.6f}", ra, rb)
        p3 = report_pair(f"F3_3 {sz:.6f}", ba, bb)
        qpower = contrast_power(ba, bb)
        print("  Q powers", *qpower)
        if (p6.db > p2.db+1e-11 or p3.db > p6.db+1e-11 or
                np.any(qpower > p3.power+1.e-7) or np.any(p3.power > p6.power+1.e-7)
                or np.any(p6.power > p2.power+1.e-7)):
            raise ArithmeticError("Data-processing or Neyman-Pearson bound violated.")
        width = sc*np.sqrt(a[-1,-1])
        wz = sz*np.sqrt(b[-1,-1])
        curvature, bad = bbn_domain(width)
        status = "screened" if max(curvature,bbn_domain(wz)[0]) < 1 else "STRESS"
        print(f"  BBN sC={width:.8g} sZ={wz:.8g} max_curvature/errors={curvature:.6g}",
              f"Pr(Nnu<=0|C)={bad:.6g}")
        report_pair(f"F4_{status} {sz:.6f}", A, B)
        if sz == SZ:
            if status != "STRESS":
                raise AssertionError("BBN extrapolation not identified.")
            print("  Powers here are conditional on any stated normalization.")
            print("  F4 alternative with C capped at s_perp=.25, unequal late signals")
            report_pair(f"F4_capped {sz:.6f}", noise+a*BBN_CAP**2/a[-1,-1], B)
            if not np.all(p1.power > p2.power):
                raise AssertionError("Unexpected reference-power ordering.")


def dense_distances(ratio):
    print("Exploratory D_L magnitude grids z=.02 to 2.26, independent equal errors.")
    print("Fixed background, remove one common intercept; no observed supernovae.")
    print("n scatter DB KL10 KL01 accuracy P05 P3s")
    for n in (12, 25, 50, 100):
        z = np.linspace(.02, 2.26, n)
        P = null_space(np.ones((1,n)))
        a, b = [sigma**2*luminosity_signal(REFERENCE, law, z) for sigma, law in
                ((ratio*SZ,C),(SZ,Z))]
        for scatter in (.10, .02, .005):
            N = np.eye(n)*scatter**2
            report_pair(f"{n} {scatter}", P.T @ (N+a) @ P, P.T @ (N+b) @ P, draws=0)


def run_simple(data):
    input_checks(data)
    c, z = [response(REFERENCE, law, data.z, data.kind) for law in (C, Z)]
    for law, r in ((C, c), (Z, z)):
        fine = response(REFERENCE, law, data.z, data.kind, density=32)
        np.testing.assert_allclose(r.signal(), fine.signal(), atol=0, rtol=5e-9)
    operator_checks(data, z)
    k = data.radial[np.flatnonzero(data.z[data.radial] == .934)[0]]
    ratio = np.sqrt(z.signal()[k,k]/c.signal()[k,k])
    sensitivity(data, c, z)
    fixed_suite(data, c, z, ratio)
    dense_distances(ratio)
    print("PASS fixed-geometry forecasts and independent simulation checks", flush=True)


def test_sprint1_desi():
    data = load_desi()
    run_simple(data)
    run_profiles(data)
    print("PASS Sprint 1 computations. Blueprint comparisons and BBN flags above.")


if __name__ == "__main__":
    test_sprint1_desi()
