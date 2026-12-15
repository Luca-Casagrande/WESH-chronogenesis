"""Sample the homogeneous WESH source and conserved response jointly.

Python 3.12. Uses transfer.py and its supplied radial table. Pass redshifts
in chronological (strictly descending) order. The dynamics are Gaussian
on the prescribed geometry. The source amplitude is set by sigma_Z alone
for A = kappa_Z * tau. No realization selection or parameter fit.

The state is X=zeta/(3 H_ref^2), Y=U/(3 H_ref^2). Each new shell supplies
two correlated innovations: its contribution to the source at the end of
the step, and its integrated effect on Y during the step. The pair is
independent of all earlier shells. A single random number per time step
would generally miss part of the variance of Y.
"""
import numpy as np
from scipy.integrate import quad
from transfer import Transfer, S, SIG, Z


def factors(redshifts, sigma_Z, model=None):
    """Return one drift matrix and one innovation factor per output time."""
    m = Transfer() if model is None else model
    if m.profile != "linear":
        raise ValueError("This sampler uses the linear rate law.")
    z = np.asarray(redshifts, dtype=float)
    if (z.ndim != 1 or len(z) == 0 or not np.isfinite(z).all() or
            (z < 0).any() or (np.diff(z) >= 0).any() or
            not np.isfinite(sigma_Z) or sigma_Z < 0):
        raise ValueError("Require strictly decreasing z >= 0 and finite sigma_Z >= 0.")
    ns = -np.log1p(z)
    if ns[0] < m.n0:
        raise ValueError("Start the transfer calculation earlier.")

    def a4E2(n):
        return S(np.exp(n), m.om, m.orad)

    def E2V(n):
        return a4E2(n)*np.exp(-4*n)*m.at(n)["V"]

    steps = []
    for i, n in enumerate(ns):
        p = m.at(n)
        cov = np.array([[p["P"],p["c"]],[p["c"],p["v"]]])
        drift = np.zeros((2,2))
        innovation = cov
        if i:
            v = ns[i-1]
            # X propagates as 1/(E^2 V), and (a^4 E^2 Y)'=4 a^4 E^2 X.
            drift[0,0] = E2V(v)/E2V(n)
            drift[1,1] = a4E2(v)/a4E2(n)
            drift[1,0] = 4*E2V(v)/a4E2(n)*quad(
                lambda b: np.exp(4*b)/m.at(b)["V"],v,n,
                epsabs=0.,epsrel=2.e-11)[0]
            innovation = cov - drift @ previous @ drift.T
        innovation = (innovation+innovation.T)/2
        # Avoid numerical cancellation for nearly coincident output times.
        if np.linalg.eigvalsh(innovation)[0] <= 0:
            raise ArithmeticError("Ill-conditioned step. Increase the output spacing.")
        steps.append((drift, np.linalg.cholesky(innovation)*(sigma_Z/SIG)))
        previous = cov
    return steps


def sample(redshifts=Z, sigma_Z=0.002, size=1, seed=2026, model=None):
    """Return two arrays X,Y, shape (size, len(redshifts))."""
    steps = factors(redshifts, sigma_Z, model)
    rng = np.random.default_rng(seed)
    arr = np.empty((size, len(steps), 2))
    state = np.zeros((size,2))
    for k, (drift, factor) in enumerate(steps):
        state = state @ drift.T + rng.normal(size=(size,2)) @ factor.T
        arr[:,k,:] = state
    return arr[:,:,0], arr[:,:,1]


if __name__ == "__main__":
    m = Transfer()
    s = 0.002
    # Compare the full implied Y covariance, independently of Monte Carlo noise.
    for z in [Z, np.r_[1090., Z, 0.]]:
        D = np.zeros((2,2*len(z)))
        rows = []
        for i, (drift, chol) in enumerate(factors(z, s, m)):
            D = drift @ D
            D[:,2*i:2*i+2] = chol
            rows.append(D[1].copy())
        cov = np.array(rows) @ np.array(rows).T
        expected = m.covY(-np.log1p(z))*(s/SIG)**2
        np.testing.assert_allclose(cov, expected, rtol=2e-8, atol=1e-16)
        print("Maximum relative covariance error",np.max(abs(cov/expected-1)))
    x,y = sample(Z, s, 40000, 2026, m)
    print("z", Z)
    print("Sampled radial fractional standard deviations", y.std(axis=0)/2)
    print("Analytic values",np.sqrt(np.diag(m.covY(-np.log1p(Z))))*s/(2*SIG))

