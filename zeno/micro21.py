"""Reproduce the WESH two-site rate and its time dependence.

Python 3.12, NumPy 2.3.5, SciPy 1.17.0. No external files required.
Run python micro21.py. The only output file is micro21.json.

All dynamical rates below are per unit u = tau / tau_T. Each vertex
has unit rate. The bilocal rate divided by their sum is j. To obtain
the dimensionless local variance density A, multiply j by w**2.
All rate comparisons use full-law means at common proper time.

The parameter choices for the numerical test are distinct from the
cosmological hierarchy. At very small epsilon one uses analytic bounds
instead of integrating over 10**60 clock units.
"""

from pathlib import Path
import json
import platform
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.special import lambertw

# Computational basis. Each column of B is one of Phi+, Phi-, Psi+, Psi-.
I2 = np.eye(2)
I4 = np.eye(4)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
XX = np.kron(X, I2) + np.kron(I2, X)
ZZ = np.kron(Z, Z)
JX = (I4 + np.kron(Z, I2)) / 2
JY = (I4 + np.kron(I2, Z)) / 2
JE = JX - JY
B = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.],
              [0., 0., 1., -1.], [1., -1., 0., 0.]]) / np.sqrt(2.)

def gate(q, p, s, eta):
    D = (q + p - s) / 4
    a = (p + s) / 4
    R = np.hypot(D, eta)
    return (abs(q/4-p/2) + abs(q/4+s/2) + abs(a+R) + abs(a-R))/2

def transient(h):
    """Stable F(h) = 1 - (1 - exp(-h))/h with F(0)=0."""
    h = np.asarray(h, float)
    F = np.zeros_like(h)
    large = h >= .001
    F[large] = 1 + np.expm1(-h[large])/h[large]
    a = h[~large]
    F[~large] = a*(.5 + a*(-1/6 + a*(1/24 + a*(-1/120+a/720))))
    return F

def integrate_rhs(rhs, y0, u):
    sol = solve_ivp(rhs, (0., u[-1]), y0, method='DOP853',
                    t_eval=u, max_step=.12, rtol=2e-12, atol=2e-15)
    assert sol.success, sol.message
    return sol.y

def block_rhs(r, eps):
    """Integrate depletion D=1-q directly and accumulate mean pair count."""
    def rhs(_, state):
        D, p, s, eta, _ = state
        q = 1-D
        C = gate(q, p, s, eta)
        return [16*eps*eta, -4*p-8*eps*eta, -4*(1+2*r*C)*s+8*eps*eta,
                2*eps*(q+p-s)-2*(1+r*C)*eta, 2*r*C*D]
    return rhs

def four(u, r, eps):
    D,p,s,eta,count = integrate_rhs(block_rhs(r, eps), np.zeros(5), u)
    return D,p,s,eta,count

def check_double_commutator_and_global_peak():
    """Numerical checks of the even mixer and the peak bounds in Sec. 5.5."""
    P = 1.7
    Pi3_sq = np.diag([P**2, 0., P**2])
    J3 = np.array([[2., -1., -1.], [-1., 2., -1.], [-1., -1., 2.]])/3
    e_s = np.array([-1., 2., -1.])/np.sqrt(6.)
    e_0 = np.ones(3)/np.sqrt(3.)
    W = np.column_stack((e_s, e_0))
    comm = J3 @ Pi3_sq - Pi3_sq @ J3
    projected = W.T @ (J3 @ comm - comm @ J3) @ W
    expected = -(np.sqrt(2.)*P**2/3)*X
    dispersion = (P**2/3)*np.array([[1., -np.sqrt(2.)], [-np.sqrt(2.), 2.]])
    tol = 16*np.finfo(float).eps
    np.testing.assert_allclose(W.T @ J3 @ W, np.diag([1., 0.]), rtol=0, atol=tol)
    np.testing.assert_allclose(W.T @ Pi3_sq @ W, dispersion, rtol=0, atol=tol*P**2)
    np.testing.assert_allclose(projected, expected, rtol=0, atol=tol*P**2)

    r = 1.5
    def trajectory(eps, end, size):
        sol = solve_ivp(block_rhs(r, eps), (0., end), np.zeros(5),
                        method='DOP853', t_eval=np.linspace(0., end, size),
                        dense_output=True, max_step=.12, rtol=1e-12, atol=1e-14)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    def activity(state):
        D, p, s, eta, _ = state
        return gate(1-D, p, s, eta)*D   # A/(r w^2) = C(1-q)

    # This example is outside the Zeno hypothesis. No peak bound is applied.
    outside = trajectory(2., np.pi/16, 50)
    value = float(activity(outside.y[:, -1]))
    np.testing.assert_allclose(value, .28966128, rtol=0, atol=5e-9)
    assert value > .25

    def peak(eps):
        assert 0 < eps <= 1/8
        sol = trajectory(eps, 40., 4000)
        D, p, s, eta, _ = sol.y
        q = 1-D
        C = gate(q, p, s, eta)
        fac = 1+16*eps**2
        slack = 5e-11
        assert np.all(q > 0) and np.all(np.diff(q) <= slack)
        for x, upper in ((-p, 8*eps**2*q), (s, 8*eps**2*q), (eta, 2*eps*q)):
            assert np.all((x >= -slack) & (x <= upper+slack))
        assert np.all((q/2-slack <= C) & (C <= fac*q/2+slack))
        grid = C*D
        k = int(np.argmax(grid))
        assert 0 < k < len(grid)-1
        result = minimize_scalar(lambda t: -activity(sol.sol(t)), method='bounded',
                                 bounds=(sol.t[k-1], sol.t[k+1]),
                                 options={'xatol': 1e-12})
        if not result.success:
            raise RuntimeError(result.message)
        a = float(-result.fun)
        q_peak = float(1-sol.sol(result.x)[0])
        position_bound = 2*eps/np.sqrt(fac)
        assert a >= grid[k]-slack
        assert 1/8-slack <= a <= fac/8+slack
        assert abs(q_peak-.5) <= position_bound+slack
        # By the analytic monotonicity and gate bounds, once q <= 1/2
        # all later activity is bounded by the envelope at the endpoint.
        assert q[-1] < .5
        tail_bound = fac*q[-1]*(1-q[-1])/2
        assert tail_bound+slack < a
        return dict(epsilon=eps, horizon=sol.t[-1], sample_points=len(grid),
                    u_peak=result.x, activity_peak=a, activity_bounds=[1/8, fac/8],
                    q_at_peak=q_peak, abs_q_minus_half=abs(q_peak-.5),
                    position_bound=position_bound, q_end=q[-1],
                    tail_upper_bound=tail_bound)

    return dict(P=P, double_commutator_max_abs_error=np.max(abs(projected-expected)),
                r=r, outside_zeno=dict(epsilon=2., u=np.pi/16, activity=value),
                zeno_peaks=[peak(.1), peak(1/8)])

def matrix(u, r, eps):
    """Independent 4x4 calculation using the Hamiltonian and three jumps."""
    H = 2*eps*XX
    def dissipator(J, rho):
        A = J@rho-rho@J
        return (A@J-J@A)/2
    def rhs(_, f):
        rho = f.reshape(4,4)
        C = .5*np.abs(np.linalg.eigvalsh(rho - .25*I4)).sum()
        out = -1j*(H@rho-rho@H) + 4*(dissipator(JX,rho)+dissipator(JY,rho)
                                            +r*C*dissipator(JE,rho))
        return out.ravel()
    initial = ((I4+ZZ)/4).astype(complex)
    rho = integrate_rhs(rhs, initial.ravel(), u).T.reshape(-1,4,4)
    assert np.abs(rho-rho.conj().transpose(0,2,1)).max() < 1e-12
    assert np.linalg.eigvalsh(rho).min() > -1e-11
    trace = lambda m: np.trace(m, axis1=1,axis2=2).real
    assert np.abs(trace(rho)-1).max() < 1e-12
    C = .5*np.abs(np.linalg.eigvalsh(rho-.25*I4)).sum(axis=1)
    j = 2*r*C*trace(JE@JE@rho)
    b = B.T@rho@B
    return np.array([trace(ZZ@rho), (b[:,0,0]-b[:,1,1]).real,
                     (b[:,2,2]-b[:,3,3]).real, b[:,0,2].imag, C, j])

def check(r, eps, horizon, compare_matrix=False):
    """The inequalities are proved analytically. Sampling tests transcription."""
    u = np.unique(np.r_[0., np.geomspace(.0001, .1, 80),
                        np.linspace(0.,horizon,601),4.])
    D,p,s,eta,count = four(u,r,eps)
    q = 1-D
    C = gate(q,p,s,eta)
    j = r*C*D
    lam = eps**2
    T = 16*lam*u
    B0 = 1 + r/2
    qZ = (2/r)*lambertw(.5*r*np.exp(r/2-T)).real if r else np.exp(-T)
    abs_bound = 8*lam*(-np.expm1(-2*u))+32*lam*(1-qZ)
    assert np.all(np.abs(q-qZ) <= abs_bound + 5e-11)
    assert np.all((q/2 - 5e-12 <= C) & (C <= .5 + 5e-12))
    d = T*transient(2*B0*u)/B0
    hi = .5*r*d
    lo = hi * np.maximum(0.,1-d) * np.maximum(0.,1-d-4*lam/B0)
    assert np.all((lo-5e-12 <= j) & (j <= hi+5e-12))
    assert np.all((D>=-1e-12)&(D<=d+5e-12))
    k = np.searchsorted(u,4.)
    out = dict(epsilon=eps,r=r,horizon=horizon,sample_points=len(u),
               max_abs_q_minus_Lambert=float(np.max(np.abs(q-qZ))),
               q_u4=q[k], C_u4=C[k], lambda_xy_per_u_u4=2*j[k],
               j_u4=j[k], j_lower_u4=lo[k], j_upper_u4=hi[k],
               expected_pair_count_to_4=count[k], q_Lambert_u4=qZ[k],
               sampled_inequalities_pass=True)
    if compare_matrix:
        A = matrix(u,r,eps)
        errors = np.max(np.abs(A - np.array([q,p,s,eta,C,j])),axis=1)
        assert np.max(errors) < 1e-10
        out['max_abs_matrix_errors'] = dict(zip(['q','p','s','eta','C','j'],errors))
    if r:
        # Quadratic onset, j ~ 8 r epsilon^2 u^2. The O(u) relative
        # correction is finite at fixed r, even when epsilon is tiny.
        out['onset_ratio_to_quadratic_at_1e-4'] = j[1]/(8*r*lam*u[1]**2)
    return out

def particles(seed=2026, n=40000, step=.01, steps=400, r=1.5, eps=.05):
    """The dossier's finite-step Bernoulli / Euler diagnostic.
    The empirical negative-branch coherence is projected to zero in its
    gate, as in the submitted calculation. Pair counts are also recorded.
    """
    rng = np.random.default_rng(seed)
    signs = rng.choice([1,-1],size=n)
    theta = np.zeros(n)
    pairs = 0
    total_expected = 0.
    def moments():
        c,s = np.cos(theta),np.sin(theta)
        pos = signs==1
        q = np.mean(c**2-s**2)
        p = np.sum(pos*c**2)/n-np.sum((~pos)*c**2)/n
        t = np.sum(pos*s**2)/n-np.sum((~pos)*s**2)/n
        eta = -np.sum(pos*c*s)/n
        return c,s,pos,q,gate(q,p,t,eta)
    for _ in range(steps):
        c,s,pos,q,C = moments()
        ce = 4*r*C
        rate = 2+ce*(s**2)
        assert np.max(rate)*step <= 1
        total_expected += np.mean(rate-2)*step
        fires = rng.random(n)<rate*step
        dtheta = -.5*ce*s*c-4*eps*pos
        theta[~fires] += dtheta[~fires]*step
        idx = np.flatnonzero(fires)
        choice = rng.random(len(idx))*rate[idx]
        signs[idx]*=-1
        theta[idx[(choice>=1)&(choice<2)]]*=-1
        theta[idx[choice>=2]]=np.pi/2
        pairs += int(np.sum(choice>=2))
    _,_,_,q,C = moments()
    return dict(seed=seed,n=n,step=step,steps=steps,q_end=q,j_end=r*C*(1-q),
                observed_pair_count_per_block=pairs/n,
                integrated_empirical_intensity=total_expected)

def hierarchy(r=1.5, w=1., sigma_linear=.020, t0_s=4.35e17,
              clock_s=5.391247e-44):
    """Illustrative conversion using a chosen age and clock. No fitted inputs."""
    kappa = sigma_linear**2/t0_s
    Gamma = kappa*(2+r)/(r*w*w)
    B0 = 1+r/2
    lam = Gamma*clock_s/16
    def relative_loss(t):
        # Rigorous upper bound on 1 - A/(kappa*t) for these choices.
        return 2*Gamma*t/B0 + 4*lam/B0 + clock_s/(2*B0*t)
    return dict(r=r,w=w,tauT_s=clock_s,today_s=t0_s,sigma_linear=sigma_linear,
                kappa_per_s=kappa,Gamma_per_s=Gamma,epsilon=np.sqrt(lam),
                loss_ceiling_1s=relative_loss(1.),
                loss_ceiling_today=relative_loss(t0_s),
                j_linear_today=kappa*t0_s/w**2,
                lambda_xy_linear_today_per_s=2*kappa*t0_s/(clock_s*w**2))

if __name__ == '__main__':
    report = dict(versions=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__),
                  primary=check(1.5,.05,60.,True),
                  additional=[check(*args,compare_matrix=True) for args in
                              [(0.,.05,60.),(.25,.1,15.),(4.,.025,90.),
                               (1.5,np.sqrt(1/32),6.)]],
                  particles=particles(), hierarchy=hierarchy(),
                  mixer_and_peak=check_double_commutator_and_global_peak())
    print(json.dumps(report,indent=2,allow_nan=False))
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2,
                              allow_nan=False)+'\n', encoding='utf-8')
