"""Perturbative gate for the adapted shell integrator. Run from repository root
with python -B -m cosmology.tests.test_sprint3_coupled.
"""
import numpy as np
from scipy.special import ndtri

from cosmology import cmb_prior as cp, state_space
from cosmology.activity import Activity
from cosmology.coupled_zero_lambda import Grid
from cosmology.history import Material
from cosmology.observables import MPC_KM

WB = .02223
REF = Material(.676, .14208)
AGE = REF.age*MPC_KM/(100*REF.h)
BBN = REF.radiation_epoch()
N = np.array([BBN-np.log(10.), BBN, -np.log1p(cp.rulers(WB, REF.wcb)[2]),
              -np.log1p(2.33), -np.log1p(.934), 0.])
COUNT = 12288
RATES = (1.e-26, 1.e-28)  # s^-1


def _grid(refine=1, vac=REF.vac):
    return Grid(wb=WB, wcb=REF.wcb, vac=vac, extra=N, refine=refine)


def _paths(grid, z, kappa):
    out = grid.run(z, kappa, track=N)
    if not np.all(out.alive) or not np.isfinite(out.state).all():
        raise AssertionError('Lost histories in perturbative control')
    # L is integrated with G = H_ref/H100. Sprint 0 uses E = G/h_*.
    a = out.state*np.array([1., 1., REF.h])
    return a.reshape(len(z), -1)/np.sqrt(kappa*AGE)


def test_deterministic():
    """Both signs of acceleration and two different reference ages at kappa=0."""
    for vac in (0., REF.vac):
        ref = Material(np.sqrt(vac+REF.wcb+cp.rad(1.)), REF.wcb)
        grid = _grid(vac=vac)
        p = grid.run(np.vstack([np.ones(grid.dim), -np.ones(grid.dim)]), 0., track=N)
        assert np.all(p.alive)
        np.testing.assert_array_equal(p.state, np.zeros_like(p.state))
        np.testing.assert_allclose(p.h0, 100*ref.h, rtol=2.e-12)
        np.testing.assert_allclose(p.q0, -1.-ref.log_slope(1.), rtol=2.e-12)
        ref_age = ref.age*MPC_KM/(100*ref.h)
        err = np.max(abs(p.age/ref_age-1.))
        print('kappa=0, vac,H0,q0,relative age error', vac, p.h0[0], p.q0[0], err)
        assert err < 2.e-6


def _tangent(grid):
    """Directional first variation on every independent innovation.

    A pair +/-e_j at small kappa yields one column of the linear transfer per
    unit sigma. Summing outer products removes the sampling error in the
    mesh check. The separate random test uses the full nonlinear histories.
    """
    tangents = []
    for i in range(0, grid.dim, 128):
        b = min(128, grid.dim-i)
        e = np.zeros((b, grid.dim))
        e[np.arange(b), i+np.arange(b)] = 1.
        plus,minus = np.split(_paths(grid,np.vstack([e,-e]),1.e-29), 2)
        tangents.append(.5*(plus-minus))
    d = np.vstack(tangents)
    return d.T@d


def test_mesh_origin():
    theory = state_space.solve(REF,Activity.ZENO,N,32).joint()
    scale = np.sqrt(np.outer(theory.diagonal(),theory.diagonal()))
    err = []
    for refine in (1,2,4):
        grid = _grid(refine)
        cov = _tangent(grid)
        err.append(np.max(abs(cov-theory)/scale))
        print('tangent refine, dimension, max |delta Cij|/(sd_i sd_j), relative Frobenius',
              refine,grid.dim,err[-1],np.linalg.norm(cov-theory)/np.linalg.norm(theory))
    assert err[2]<err[1]<err[0] and err[2]<1.e-4
    # In pure radiation V=(pi/210) H^-4, W=A V/3, and tau proportional
    # to a^2. The normalized variance Y is linear in tau, unlike Var(U).
    vx = 64*np.pi**2/(27*(np.pi/210))
    checks = []
    for j in (0,3):
        t = np.exp(2*(N[j//3]-BBN))
        xx,xy,yy = cov[j,j],cov[j,j+1],cov[j+1,j+1]
        checks.append([xx*AGE/t,xy/xx,yy/xx,(yy-xy**2/xx)/xx])
        print('radiation t(s), Var X/A, Cov(X,Y)/Var X, Var Y/Var X, Var perp/Var X',
              t,*checks[-1])
    np.testing.assert_allclose(checks, np.tile([vx,2/3,8/3,20/9],(2,1)),rtol=2.e-4)
    np.testing.assert_allclose(cov[4,4]/cov[1,1],np.exp(2*(N[1]-N[0])),rtol=2.e-4)


def test_monte_carlo():
    """Check all pairs including separated epochs against the Sprint 0 solver."""
    grid = _grid()
    c = state_space.solve(REF,Activity.ZENO,N,32).joint()
    se = np.sqrt((c**2+np.outer(c.diagonal(),c.diagonal()))/(COUNT-1))
    upper = np.triu_indices(len(c))
    # Approximate simultaneous 99.9% screen, Gaussian-limit Wishart
    # entrywise errors with Bonferroni across both rates and all pairs.
    threshold = ndtri(1.-.001/(2*len(upper[0])*len(RATES)))
    print('positive vac, h*, age(s), log(a) nodes',REF.vac,REF.h,AGE,N)
    print('draws per kappa, entries per rate, max |z| threshold', COUNT,len(upper[0]),threshold)
    for kappa,seed in zip(RATES,np.random.SeedSequence(3197073).spawn(len(RATES))):
        rng = np.random.default_rng(seed)
        a = np.vstack([_paths(grid,rng.standard_normal((min(COUNT-i,256),grid.dim)),kappa)
                       for i in range(0,COUNT,256)])
        diff = np.cov(a,rowvar=False)-c
        z = (diff/se)[upper]
        print('kappa, sigma, relative Frobenius, RMS z, max |z|',
              kappa,np.sqrt(kappa*AGE),np.linalg.norm(diff)/np.linalg.norm(c),
              np.sqrt(np.mean(z**2)),np.max(abs(z)))
        np.testing.assert_array_less(abs(z),threshold)


if __name__ == '__main__':
    test_deterministic()
    test_mesh_origin()
    test_monte_carlo()
    print('PASS deterministic, radiation, mesh and joint covariance controls')
