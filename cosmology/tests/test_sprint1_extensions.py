"""Reproduce the three independent Sprint 1 cross-checks from the repo root."""
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.linalg import null_space
from scipy.special import ndtr, log_ndtr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cosmology.desi_contrasts import (IntegratedGeometry, VarianceFit, anchor,
                                     design, det_contrast, residual_precision)
from cosmology.forecasts import (ALPHA, Profiler, QMAX, QMIN, calibrated_cut,
                                 make_bank, mc_check, simple, tie_probability)
from cosmology.tests.test_sprint1_desi import (C, Z, SC, SZ, FINE, T, REFERENCE,
                                             load_desi, model_draws, rng, templates_at)


def close(x, y, tol=5.e-9, atol=1.e-12):
    np.testing.assert_allclose(x, y, rtol=tol, atol=atol)


def summarize(name, nulls, holdout, alt):
    """Independent calibration and validation, with explicit boundary ties."""
    cuts = np.max([calibrated_cut(s) for s in nulls], axis=0)
    weights = tie_probability(nulls, cuts)

    def rejected(s):
        return (s[:, None] > cuts) + weights*(s[:, None] == cuts)

    power = rejected(alt).mean(0)
    size = rejected(holdout).mean(0)
    worst = np.max([rejected(s).mean(0) for s in nulls], axis=0)
    if np.any(worst > ALPHA+1.e-10):
        raise AssertionError("Calibration on null points failed")
    print(name, "cuts", cuts, "tie weights", weights)
    print("  holdout size", size, "power", power,
          "conditional SE", np.sqrt(power*(1-power)/len(alt)))
    return power


def local_tests(M, N, c, z):
    K = null_space(M.T)
    p = residual_precision(N, M)
    close(p, K @ np.linalg.inv(K.T @ N @ K) @ K.T, atol=5e-11)
    slope = np.trace(np.linalg.solve(N, z))/np.trace(p @ z)
    gain = np.linalg.slogdet(N+z)[1]-np.linalg.slogdet(N)[1]
    restricted = det_contrast(N+z, M)-det_contrast(N, M)
    close(restricted, np.linalg.slogdet(K.T @ (N+z) @ K)[1]
          -np.linalg.slogdet(K.T @ N @ K)[1])
    print("ML/REML derivative ratio at variance 0", slope)
    print("logdet increments at benchmark, ML REML ratio", gain, restricted, gain/restricted)
    assert 24 < slope < 26 and 5 < gain/restricted < 6
    print("Fixed amplitude, simple tests. F1, F2 powers (5%, one-sided 3 sigma)")
    for rho in [None, -.8, 0., .8]:
        R = N if rho is None else N+anchor(M, rho=rho)
        a = simple(R, R+z)
        b = simple(R+c, R+z)
        print("  known geometry" if rho is None else f"  Gaussian anchor rho={rho:g}",
              a.power, b.power)
        if rho == 0:
            for tag, base, test in [('F1',R,a), ('F2',R+c,b)]:
                check = mc_check(base,R+z,test,131072,rng('anchor '+tag))
                print("  MC", tag, "size, power", check[1:])
                close(check[1:], np.r_[ALPHA,test.power], 0, .006)
    limit = simple(K.T @ N @ K, K.T @ (N+z) @ K)
    print("  after projection F1 F2", limit.power,
          simple(K.T @ (N+c) @ K, K.T @ (N+z) @ K).power)
    # A full-covariance GLS score at fixed t must equal the contrast calculation.
    u = rng('identity').normal(size=(12,len(N)))
    for restricted_fit in [True, False]:
        fit = VarianceFit.create(N,z,[0.,1.],M,restricted_fit)
        residual = residual_precision(N,M)-residual_precision(N+z,M)
        direct = np.einsum('ij,ij->i',u @ residual,u)-(restricted if restricted_fit else gain)
        close(fit.statistic(u), np.maximum(0.,direct),atol=2.e-10)

    n = 262144
    print("Local fits. Independent n per mock population", n)
    print("Both amplitude ratios in [0,8], 121 log-spaced positive nodes plus zero.")
    print("F2 calibration under matched C or a finite null envelope (0,0.5,1,2).")
    # Use common Gaussian draws across methods, separate draws for each population.
    local = [("ML linear",N,N,M,False), ("REML linear",N,N,M,True)]
    A = anchor(M)
    local += [("anchor centred",N,N+A,None,True),("anchor repeated",N+A,N+A,None,True)]
    for name, simulated, scoring, nuisance, reml in local:
        def fits(count):
            levels = np.r_[0.,np.geomspace(.008,8.,count)]
            return [VarianceFit.create(scoring,s,levels,nuisance,reml) for s in (c,z)]

        fc, fz = fits(121)
        def draws(tag, extra):
            return rng('paired '+tag).standard_normal((n,len(N))) @ np.linalg.cholesky(simulated+extra).T

        def scores(x):
            zval = fz.statistic(x)
            diff = zval-fc.statistic(x)
            return zval, diff

        null0 = scores(draws("cal zero",0))
        nullc = scores(draws("cal C",c))[1]
        hold0 = fz.statistic(draws("val zero",0))
        holdc = scores(draws("val C",c))[1]
        x = draws("val Z",z)
        alt = scores(x)
        print(name, "zero fraction under F1 null", np.mean(null0[0] == 0.))
        p1 = summarize(name+" F1",[null0[0]],hold0,alt[0])
        summarize(name+" F2 matched",[nullc],holdc,alt[1])
        extra = [scores(draws("cal C "+str(s),c*s**2))[1] for s in [.5,2.]]
        if name != "anchor centred":
            summarize(name+" F2 envelope",[null0[1],nullc,*extra],holdc,alt[1])
        refined = fits(241)
        delta = [np.max(abs(a.statistic(x[:4096])-b.statistic(x[:4096])))
                 for a,b in zip([fc,fz],refined)]
        print("  mesh max |delta score| C,Z", *delta)
        if name in ("REML linear","anchor repeated"):
            # A calibrated optimized test cannot beat the corresponding simple NP bound
            # beyond Monte Carlo fluctuations at the fixed alternative.
            best = limit if nuisance is not None else simple(scoring,scoring+z)
            if np.any(p1 > best.power+.009):
                raise AssertionError("Check calibration of free variance test")


def exact_geometry(data, grid):
    """Evaluate profile and integrated scores on identical Sprint 1 catalogs."""
    n = 32768
    bank = make_bank(grid,Z,data.cov,T)
    small = make_bank({k:grid[k] for k in FINE[::2]},Z,data.cov,T)
    fit = Profiler(small)
    integ = IntegratedGeometry(bank)
    print("Full matter dependence, q integrated at fixed t=q*sigma, Om grid step .005.")
    print("Reference profile uses the original .01 grid and the original streams.")
    print("Per population", n)
    def sample(theta, tag):
        return model_draws(bank,theta,n,tag)

    # Independent quadrature over q for the entire matter grid at one t.
    check = sample((.3,1.,0.),"direct quad")[0]
    j = np.flatnonzero(T == SZ)[0]
    values = []
    for m,s in zip(bank.mean[j::len(T)],bank.signal[j::len(T)]):
        cov = data.cov + SZ**2*s
        prec = np.linalg.inv(cov)
        def pdf(q):
            dx = check-q*m
            return np.exp(-.5*(dx @ prec @ dx))
        values.append(quad(pdf,QMIN,QMAX,epsabs=1.e-17,epsrel=1.e-10)[0]
                      /np.sqrt(np.linalg.det(cov))/(QMAX-QMIN))
    target = np.log(np.trapezoid(values,FINE)/np.ptp(FINE))
    close(integ.loglik(check[None,:])[0,j],target,0,1e-8)
    print("PASS direct prior integration in q")
    def score(x):
        val,zero = fit.minimum(x)
        return np.maximum(0., np.where(zero-val>1.e-9,zero-val,0.)), integ.statistic(x)
    cal = []
    for theta in [(.3,1.,0.),(.26,.97,0.),(.34,1.03,0.)]:
        cal.append(score(sample(theta,f"F2 null {theta}")))
        print("null",theta,"zero fractions profile and integrated",
              *[np.mean(s == 0) for s in cal[-1]])
    x = sample((.3,1.,SZ),f"F2 power {np.float64(SZ)}")
    alt = score(x)
    hold = score(sample((.3,1.,0.),'F2 validation (0.3, 1.0, 0.0)'))
    for i,name in enumerate(["original","integrated"]):
        power = summarize(name+" F1",[s[i] for s in cal],hold[i],alt[i])
        if i == 0:
            close(power,[.0826644,.0274963],0,.0001)
    coarser = IntegratedGeometry(small).statistic(x[:2048])
    print("integrated .01 vs .005 |delta score| median p95 max",
          np.quantile(abs(coarser-alt[1][:len(coarser)]),[.5,.95,1.]))


def test_sprint1_geometry():
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat
    print("WESH Paper II, Sprint 1 | geometry and acoustic response")
    print("Python",platform.python_version(),"NumPy",np.__version__,"SciPy",scipy.__version__)
    data = load_desi()
    M = design(data,REFERENCE)
    close(M,design(data,REFERENCE,5.e-6))
    with ProcessPoolExecutor(max_workers=3) as pool:
        grid = dict(zip(FINE,pool.map(templates_at,repeat(data),FINE)))
    k = data.radial[np.flatnonzero(data.z[data.radial]==.934)[0]]
    ref = grid[.30]
    z = SZ**2*ref[Z][1][:-1,:-1]
    c = ref[C][1][:-1,:-1]
    c = c*(z[k,k]/c[k,k])
    local_tests(M,data.cov,c,z)
    exact_geometry(data,grid)
    print("PASS geometry, ML, REML, integrated scale and anchor checks")


def scaled_error(a,b):
    return np.max(abs(a-b)/np.sqrt(np.outer(np.diag(b),np.diag(b))))


def test_sprint1_acoustic():
    from cosmology.acoustic_response import acoustic, Epochs
    from cosmology.observables import H_STAR, LIGHT_KMS
    d = load_desi()
    M = design(d,REFERENCE)
    K = null_space(M.T)
    print("Fixed endpoints and baryon loading",Epochs())
    print("Y = delta(H^2)/H_ref^2. First-order geometry only.")
    print("BAO means retain r_d=147 Mpc. Fractional response normalized by each integral.")
    baseline = templates_at(d,.30)
    ref = {l:acoustic(REFERENCE,l,d,order=128) for l in (C,Z)}
    match = SZ*ref[Z].y_rms[0]/ref[C].y_rms[0]
    print("sigma_C rounded, matched",SC,match,"sigma_Z",SZ)
    print("geometric rs*,rd,DM* (Mpc)",ref[Z].lengths*LIGHT_KMS/H_STAR)
    print("z rms_C rms_Z ratio_matched ratio_rounded")
    for red,cy,zy in zip(ref[C].z,ref[C].y_rms,ref[Z].y_rms):
        print(f"{red:.8f} {match*cy:.11g} {SZ*zy:.11g} {match*cy/(SZ*zy):.10g} {SC*cy/(SZ*zy):.10g}")
    close((SC*ref[C].y_rms/(SZ*ref[Z].y_rms))[[1,3]], [487.5,2185.5],1.e-4)
    print("The third row is exact equality on REFERENCE. 3400 is a comparison point.")
    for law, sigma in [(C,match),(Z,SZ)]:
        a = ref[law]
        raw = a.raw
        err = []
        for order,method in ((64,False),(128,True),(256,True)):
            b = acoustic(REFERENCE,law,d,order=order,direct=method)
            err.append(scaled_error(b.raw,raw))
        print(law.name,"scaled errors L64 vs L128, direct Y128 and Y256 vs L128",*err)
        if err[0]>2.e-8 or err[2]>2.e-6 or err[2]>=err[1]:
            raise AssertionError("Inconsistent acoustic quadratures")
        # Repeat via direct integral of background propagation, independent of L.
        e = Epochs()
        for z,r in zip((e.z_star,e.z_drag),a.lengths[:2]):
            check = quad(lambda x:e.speed(x)/np.sqrt(REFERENCE.F(x)),0.,1/(1+z),
                         epsabs=1.e-13)[0]
            close(r,check)
        fixed = a.covariance(sigma,moving=False)
        moving = a.covariance(sigma,moving=True)
        items = np.r_[np.arange(len(d.z)),len(raw)-1]
        # Check the inherited BAO-BBN block of the approved implementation.
        old = baseline[law][1]*sigma**2
        if scaled_error(fixed[np.ix_(items,items)],old) > 2.e-9:
            raise AssertionError("BAO/BBN baseline changed")
        rms = np.sqrt(raw.diagonal())*sigma
        cor = raw*sigma**2/np.outer(rms,rms)
        if np.linalg.eigvalsh(cor).min() < -1e-10:
            raise AssertionError("Non-PSD joint response")
        print(law.name,"rms ln rs,rd,DM*,theta* and Delta N_perp",rms[-5:])
        print("  corr(rs,DM*) corr(rs,rd)",cor[-5,-3],cor[-5,-4])
        print("  corr(BAO,theta*) with moving ruler in DESI order",
              moving[:-5,-2]/np.sqrt(moving.diagonal()[:-5]*moving[-2,-2]))
        close(moving[-2,-2],moving[-5,-5]+moving[-3,-3]-2*moving[-5,-3])
        # Each BAO distance acquires precisely the same fractional shift.
        # Projecting out the scale nulls that contribution AND both cross terms.
        A, B = fixed[:-5,:-5], moving[:-5,:-5]
        projected = scaled_error(K.T @ B @ K,K.T @ A @ K)
        close(K.T @ a.mean,0.,0.,1.e-12)
        if projected > 3.e-9:
            raise AssertionError("Common ruler survived scale removal")
        print("  relative projected covariance change, moving vs fixed",projected)
        # Geometric BAO times angular acoustic scale has only rs/rd left.
        row = np.zeros(len(raw))
        row[-5:-3] = [1.,-1.]
        residual = sigma*np.sqrt(row @ raw @ row)
        print("  rms ln(rs/rd), reduction vs rms ln rd",residual,rms[-4]/residual)
        for i in range(len(d.z)):
            combo = np.zeros(len(raw))
            combo[i],combo[-2] = 1/a.mean[i],1.
            expected = row.copy()
            expected[i],expected[-3] = 1.,-1.
            close(combo @ moving @ combo,sigma**2*(expected @ raw @ expected))
        # Stress criterion local in z. No likelihood truncation here.
        s = sigma*a.y_rms
        print("  z, rms Y, Gaussian Pr(1+Y<=0), log10 Pr, fraction of rs kernel at z'>=z")
        for i in [1,3,4]:
            print(" ",a.z[i],s[i],ndtr(-1/s[i]),log_ndtr(-1/s[i])/np.log(10),a.kernel_weight[i])
        if np.any(3*s[1:]>=1):
            print("  STRESS: local Gaussian expansion fails the three-width check.")
        else:
            print("  Three-width check passed at sampled epochs.")
        if law == Z:
            print("  F1 fixed geometry simple powers, fixed and moving ruler",
                  simple(d.cov,d.cov+A).power,simple(d.cov,d.cov+B).power)
            # How much of the *predicted stochastic angle variance* is already
            # recoverable from noisy BAO? Compare two sets of predictors on
            # the very same fixed background. No realized sky is conditioned on.
            Cbao = d.cov+B
            cov_at = moving[:-5,-2]
            var = moving[-2,-2]
            explained = []
            for label, G in [("all", np.eye(len(B))), ("contrasts", K)]:
                V = G.T @ Cbao @ G
                v = G.T @ cov_at
                r2 = v @ np.linalg.solve(V,v)/var
                explained.append(r2)
                print("  Z",label,"BAO R^2 for stochastic angle",r2,
                      "residual rms ln theta*",np.sqrt(var*(1-r2)))
            if not 0 <= explained[1] <= explained[0] <= 1:
                raise AssertionError("Invalid conditional variance")
            # Cross-check the scalar Schur complement by direct draws.
            joint = np.block([[Cbao,cov_at[:,None]],[cov_at[None,:],np.array([[var]])]])
            draws = rng("angle validation").normal(size=(131072,len(joint))) @ np.linalg.cholesky(joint).T
            for G,r2 in zip([np.eye(len(B)),K],explained):
                beta = G @ np.linalg.solve(G.T @ Cbao @ G,G.T @ cov_at)
                check = np.var(draws[:,-1]-draws[:,:-1] @ beta)
                close(check,var*(1-r2),.025,0.)
                print("  MC residual variance / analytic",check/(var*(1-r2)))
    print("PASS acoustic quadrature, shared covariance and ruler identities")


if __name__ == "__main__":
    test_sprint1_geometry()
    test_sprint1_acoustic()
    print("PASS Sprint 1 extensions | forecasts only")
