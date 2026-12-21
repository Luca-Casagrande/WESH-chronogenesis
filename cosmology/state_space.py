"""Forward Gaussian transfer on prescribed cones, in units H_* = c = 1.

S = (X,Y,L) with L' = Y/(a E). All covariances use unit sigma unless
specified. A single time step advances both the equal-time covariance
and the transition matrix. No backward stochastic integration is used.
"""
from dataclasses import dataclass
from math import ceil, exp, pi, sqrt

import numpy as np
from scipy.integrate import DOP853
from scipy.linalg import solve_continuous_lyapunov

from . import cones_ode as cones
from .activity import Activity

# Covariance of (X, Y, a E L)/sqrt(A), packed in upper triangle order.
TRI = np.triu_indices(3)
IDENTITY = (1., 0., 1., 0., 0.)  # lower triangular Phi, last diagonal 1


def _initial(p, power):
    y = cones.asymptotic(p, power)
    g, h, b2 = cones.fields(y, -p)
    if power:
        # Analytic tail from -infinity. The scaled process is stationary.
        drift = np.array([[-g, 0, 0], [4, -h, 0], [0, 1, 1-p]])
        drift -= np.eye(3)*(power*p/2)
        cov = solve_continuous_lyapunov(drift, np.diag([-b2, 0., 0.]))
    else:
        # Existing cone at the finite response boundary. Y=L=0 up to it.
        cov = np.diag([(16*pi/3)*y[8]/y[4]**2, 0., 0.])
    return np.r_[y, cov[TRI], IDENTITY]


def _rhs(n, y, bg, power):
    a = exp(n)
    ell = bg.log_slope(a)
    g, h, b2 = cones.fields(y, ell)
    m = power/y[0]
    k = 1+ell  # log derivative of a E
    xx, xy, xl, yy, yl, ll = y[9:15]
    # C' = M C + C M^T + Q for the normalized covariance.
    deriv = (b2-(2*g+m)*xx, 4*xx-(g+h+m)*xy, xy+(k-g-m)*xl,
             8*xy-(2*h+m)*yy, 4*xl+yy+(k-h-m)*yl, 2*yl+(2*k-m)*ll)
    # Phi acts on the physical X,Y,L with no normalization by A or a E.
    x, yx, yy0, _, _ = y[15:]
    kernel = a/sqrt(bg.F(a))
    flow = (-g*x, 4*x-h*yx, -h*yy0, kernel*yx, kernel*yy0)
    return (*cones.rates(y, ell, power), *deriv, *flow)


def _step(n, y, step, bg, power, stages):
    """Eighth-order DOP853 tableau with fixed mesh, no adaptive error controller."""
    for i, c in enumerate(DOP853.C):
        yi = y if i == 0 else y + step*(DOP853.A[i, :i] @ stages[:i])
        stages[i] = _rhs(n+c*step, yi, bg, power)
    return y + step*(DOP853.B @ stages)


@dataclass
class Solution:
    n: np.ndarray
    e2: np.ndarray
    age: np.ndarray
    volume: np.ndarray
    weighted: np.ndarray
    covariance: np.ndarray
    transition: np.ndarray

    def joint(self, indices=None, sigma=1.):
        """Covariance in epoch-major order. Select only the epochs needed.

        Across each temporal cut future noise is independent of past states.
        The off-diagonal ranks 1 (source), 2 (response), 3 (joint) hold
        for both laws. The relative row weights distinguish the activities.
        """
        idx = np.arange(len(self.n)) if indices is None else np.asarray(indices)
        if (idx.ndim != 1 or len(idx) == 0 or idx[0] < 0 or idx[-1] >= len(self.n)
                or np.any(np.diff(idx) <= 0)):
            raise ValueError("Require strictly increasing indices in range.")
        count = len(idx)
        out = np.empty((3*count, 3*count))
        for j, pos in enumerate(idx):
            k = 3*j
            out[k:k+3, k:k+3] = self.covariance[pos]
            if j:
                phi = np.eye(3)
                for matrix in self.transition[idx[j-1]+1:pos+1]:
                    phi = matrix @ phi
                out[k:k+3, :k] = phi @ out[k-3:k, :k]
                out[:k, k:k+3] = out[k:k+3, :k].T
        return sigma**2*out

    def xi_rows(self, indices):
        """Linear rows mapping S at selected epochs to L(0)-L(n)."""
        if self.n[indices[-1]] != 0.:
            raise ValueError("The selection must end today.")
        rows = np.zeros((len(indices), 3*len(indices)))
        rows[:, 2::3] = -np.eye(len(indices))
        rows[:, -1] += 1.
        return rows


def solve(background, law, epochs, density, start=None):
    """Sample at strictly increasing epochs in ln a. density = steps per e-fold.

    Use a uniform base mesh with exact additional knots at requested epochs.
    For constant activity the default response starts 50 e-folds before
    the one-second radiation match. For linear activity -40 is a matching
    point to the analytic tail, not a cutoff in the event integral.
    """
    epochs = np.asarray(epochs, float)
    if start is None:
        start = (background.radiation_epoch()-50 if law == Activity.CONSTANT
                 else -40.)
    if (epochs.ndim != 1 or not epochs.size or not np.isfinite(epochs).all()
            or np.any(np.diff(epochs) <= 0) or epochs[0] < start or epochs[-1] > 0):
        raise ValueError("Invalid epochs or response boundary.")
    if not isinstance(density, int) or density < 8:
        raise ValueError("Use an integer mesh density >= 8.")
    power = law.value
    p = 2. if background.radiation else 1.5
    y = _initial(p, power)
    stages = np.empty((len(DOP853.C), len(y)))
    base = np.arange(ceil(start*density), 1)/density
    grid = np.union1d(base[base > start], epochs)
    raw = np.empty((len(epochs), len(y)))
    n, j = start, 0
    for end in grid:
        if end > n:
            y = _step(n, y, end-n, background, power, stages)
        n = end
        if n == epochs[j]:
            raw[j] = y
            y[15:] = IDENTITY
            j += 1
            if j == len(epochs):
                break
    if j != len(epochs) or not np.isfinite(raw).all():
        raise ArithmeticError("Invalid transfer integration.")
    a = np.exp(epochs)
    e2 = background.E2(a)
    age = raw[:, 0]/np.sqrt(e2)
    amplitude = law.at(age/background.age)
    volume, weighted = cones.volumes(raw, e2, amplitude)
    sig = np.ones((len(a), 3))
    sig[:, 2] = 1/(a*np.sqrt(e2))
    cov = np.empty((len(epochs), 3, 3))
    cov[:, TRI[0], TRI[1]] = cov[:, TRI[1], TRI[0]] = raw[:, 9:15]
    cov *= amplitude[:, None, None]*sig[:, :, None]*sig[:, None, :]
    phi = np.zeros_like(cov)
    phi[:, [0, 1, 1, 2, 2], [0, 0, 1, 0, 1]] = raw[:, 15:]
    phi[:, 2, 2] = 1.
    return Solution(epochs, e2, age, volume, weighted, cov, phi)


def radial_covariance(solution, indices, sigma=1.):
    """Signal of chronological B pairs in units of (H_* r_d / c)^2 per B.

    Differencing a^4 E^2 Y removes the free radiation mode. This uses
    the propagated Y covariance, independently of the cone-average ratio.
    """
    idx = np.asarray(indices)
    if len(idx) % 2:
        raise ValueError("A pair of endpoints is required per interval.")
    a4 = np.exp(4*solution.n[idx])
    rows = np.diff(np.eye(len(idx)), axis=0)[::2]/np.diff(a4)[::2, None]
    rows *= a4*solution.e2[idx]
    ky = solution.joint(idx, sigma)[1::3, 1::3]
    return rows @ ky @ rows.T
