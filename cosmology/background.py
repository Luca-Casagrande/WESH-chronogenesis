"""Prescribed flat FRW background. H_* = c = 1 except for ages in seconds."""
from dataclasses import dataclass
from functools import cached_property
from math import log, sqrt

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class FlatFRW:
    matter: float = 0.30
    radiation: float = 8.97e-5
    age_seconds: float = 4.35e17

    def __post_init__(self):
        if not (0 <= self.matter <= 1 and 0 <= self.radiation <= 1
                and 0 < self.matter + self.radiation <= 1
                and 0 < self.age_seconds < np.inf):
            raise ValueError("Require a finite age and nonnegative flat densities.")

    @property
    def vacuum(self):
        return 1.0 - self.matter - self.radiation

    def F(self, a):
        """Stable a^4 E^2."""
        return self.radiation + self.matter*a + self.vacuum*a**4

    def E2(self, a):
        return self.F(a)/a**4

    def log_slope(self, a):
        """d ln E / d ln a."""
        return -(4*self.radiation + 3*self.matter*a)/(2*self.F(a))

    @cached_property
    def age(self):
        """Present age H_* tau_0. The independent variable is the scale factor."""
        return quad(lambda a: a/sqrt(self.F(a)), 0, 1,
                    epsabs=2e-14, epsrel=2e-14)[0]

    def radiation_epoch(self, seconds=1.0):
        """Ideal radiation match used for the finite response boundary in G.5."""
        if self.radiation <= 0 or seconds <= 0:
            raise ValueError("Radiation and age must be positive.")
        return 0.5*log(2*sqrt(self.radiation)*self.age*seconds/self.age_seconds)


REFERENCE = FlatFRW()
RADIATION = FlatFRW(matter=0., radiation=1.)
DUST = FlatFRW(matter=1., radiation=0.)
