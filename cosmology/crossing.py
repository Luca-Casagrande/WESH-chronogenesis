"""Unconditional sign events in the centred Gaussian model on fixed cones."""
import numpy as np


def w_de(source, response, mean_lambda):
    """Effective equation of state on the positive-density branch."""
    density = mean_lambda + np.asarray(response)
    if np.any(density <= 0):
        raise ValueError("Require positive total dark energy density.")
    return -1 + 4*(np.asarray(response)-source)/(3*density)


def _opposite(cov):
    """P(first negative, second positive), equal by symmetry to its reverse."""
    if np.any(np.diag(cov) <= 0):
        raise ValueError("Degenerate sign statistic.")
    rho = cov[0, 1]/np.sqrt(cov[0, 0]*cov[1, 1])
    if not np.isfinite(rho) or abs(rho) > 1+1e-12:
        raise ArithmeticError("Invalid correlation.")
    return np.arccos(np.clip(rho, -1., 1.))/(2*np.pi)


def stress_signs(solution, i, j):
    """D_i < 0, D_j > 0. The sign of U-zeta equals the sign of Y-X."""
    rows = np.kron(np.eye(2), [-1., 1., 0.])
    return _opposite(rows @ solution.joint([i, j]) @ rows.T)


def window_signs(solution, i, j, k):
    """Increasing then decreasing U. These are signs of finite increments,
    not a count of zero crossings. Translating to mean 1+w assumes positive
    total density on each window. No such conditioning is imposed here.
    """
    idx = [i, j, k]
    # U/H_*^2 = 3 E^2 Y. Form differences only after restoring E^2.
    rows = np.diff(np.eye(3), axis=0)*(3*solution.e2[idx])
    return _opposite(rows @ solution.joint(idx)[1::3, 1::3] @ rows.T)
