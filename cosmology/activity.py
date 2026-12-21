"""WESH 2.1, Sec. 5.5 and App. F.1. Dimensionless variance per cell."""
from enum import Enum
from math import sqrt

import numpy as np
from scipy.constants import hbar, elementary_charge
from scipy.integrate import solve_ivp

PLANCK_TIME_S = 5.391247e-44  # frozen CODATA value as in release v2.1.0


class Activity(Enum):
    """Power of proper age. The transfer solver uses unit sigma."""
    CONSTANT = 0
    ZENO = 1

    def at(self, age_fraction, sigma=1.0):
        return sigma**2 * np.asarray(age_fraction)**self.value


def mixing_mev(sigma_z, age_seconds, r=1.5, weight=1., tau_t=PLANCK_TIME_S):
    """Conditional hbar omega_0 in meV for the linear law, from kappa_Z."""
    if not (sigma_z >= 0 and r > 0 and weight != 0 and tau_t > 0 and age_seconds > 0):
        raise ValueError("Invalid mixing parameters.")
    kappa = sigma_z**2 / age_seconds
    omega = sqrt((2+r)*kappa/(r*weight**2*tau_t))
    return 1e3*hbar*omega/elementary_charge


def gate(q, p, s, eta):
    centre = (p+s)/4
    radius = np.hypot((q+p-s)/4, eta)
    return (abs(q/4-p/2) + abs(q/4+s/2) +
            abs(centre+radius) + abs(centre-radius))/2


def exact_block(u, r, epsilon, weight=1.0):
    """Aligned four-ODE solution at increasing u=tau/tau_T, starting at u=0.

    Evolve depletion directly to avoid subtracting q from 1 at early times.
    Return columns (q, delta_P, delta_Pstar, eta, activity). Use for finite
    microscopic times. The cone solver separately tests the linear regime.
    """
    u = np.asarray(u, dtype=float)
    if (u.ndim != 1 or len(u) == 0 or not np.isfinite(u).all()
            or u[0] < 0 or np.any(np.diff(u) <= 0) or r < 0):
        raise ValueError("Require nonnegative r and increasing nonnegative times.")

    def rhs(_, y):
        depletion, p, s, eta = y
        q = 1-depletion
        rc = r*gate(q, p, s, eta)
        m = 8*epsilon*eta
        return [2*m, -4*p-m, -4*(1+2*rc)*s+m,
                2*epsilon*(q+p-s)-2*(1+rc)*eta]

    if u[-1] == 0:
        return np.array([[1., 0., 0., 0., 0.]])
    out = solve_ivp(rhs, (0., u[-1]), np.zeros(4), t_eval=u, method="DOP853",
                    rtol=2e-12, atol=2e-15, max_step=.1)
    if not out.success:
        raise RuntimeError(out.message)
    d, p, s, eta = out.y
    activity = r*weight**2*gate(1-d, p, s, eta)*d
    return np.column_stack((1-d, p, s, eta, activity))
