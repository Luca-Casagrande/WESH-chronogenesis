"""Eight local cone moments and a separate nested quadrature of their integrals.

Use n=ln a, t=H_* tau, d eta = dt/a. For k=0,...,3 let
I_k = integral a_e^3 (eta-eta_e)^k dt_e, and J_k insert A(t_e).
Scale both by a^(k-3) E^(k+1), dividing J_k also by A(t).
This keeps the moments finite in the radiation tail. Slot zero is t E.
"""
from math import pi, sqrt

import numpy as np
from scipy.special import roots_legendre


def asymptotic(p, power):
    """Power-law origin E proportional to a^(-p). Stationary scaled moments."""
    y = np.empty(9)
    y[0] = 1/p
    for start, extra in ((1, 0), (5, power)):
        for k in range(4):
            source = 1. if k == 0 else k*y[start+k-1]
            y[start+k] = source/(3-k+(k+1+extra)*p)
    return y


def rates(y, ell, power):
    """Local equations from I_0 dot = a^3, I_k dot = k I_(k-1)/a and J analogues."""
    t, i0, i1, i2, i3, j0, j1, j2, j3 = y[:9]
    m = power/t  # d ln A / dn
    c0, c1, c2, c3 = ell-3, 2*ell-2, 3*ell-1, 4*ell
    return (1 + ell*t,
            1 + c0*i0, i0 + c1*i1, 2*i1 + c2*i2, 3*i2 + c3*i3,
            1 + (c0-m)*j0, j0 + (c1-m)*j1, 2*j1 + (c2-m)*j2, 3*j2 + (c3-m)*j3)


def fields(y, ell):
    """g, h and b^2/A in the drift and noise of X,Y. W' uses J_2."""
    i2, i3, j2 = y[3], y[4], y[7]
    return 3*i2/i3 + 2*ell, 4 + 2*ell, 16*pi*j2/i3**2


def volumes(moment, e2, activity):
    """Return V and W in H_*^(-4) from an array of moment rows."""
    scale = (4*pi/3)/e2**2
    return scale*moment[..., 4], scale*moment[..., 8]*activity


def direct_cones(background, a, law, order=40):
    """Independent Gauss integration of V and W. No moment or state ODE.

    Integrate over u=a/(sqrt(R+M a)+sqrt(R)) so a=2 sqrt(R) u+M u^2.
    The inner integrals give the emitter age and its distance to the cone
    vertex. The outer integral uses dV = (4 pi/3) a_e^4 radius^3 d eta_e.
    """
    a = np.atleast_1d(np.asarray(a, float))
    if a.ndim != 1 or np.any((a <= 0) | (a > 1)):
        raise ValueError("Supply scale factors in (0,1].")
    rad, mat = background.radiation, background.matter
    root = sqrt(rad)
    nodes, weights = roots_legendre(order)
    nodes, weights = (1+nodes)/2, weights/2

    def scale(u):
        return u*(2*root + mat*u)

    def jac(u):
        return 2*(root+mat*u)/np.sqrt(background.F(scale(u)))

    result = np.empty((2, len(a)))
    for i in range(0, len(a), 64):
        part = a[i:i+64, None]
        top = part/(np.sqrt(rad+mat*part)+root)
        em = top*nodes
        early = em[..., None]*nodes
        late = em[..., None]+(top-em)[..., None]*nodes
        age = em*((scale(early)*jac(early)) @ weights)
        radius = (top-em)*(jac(late) @ weights)
        dv = (4*pi/3)*top*weights*jac(em)*scale(em)**4*radius**3
        result[0, i:i+64] = dv.sum(axis=1)
        result[1, i:i+64] = (dv*law.at(age/background.age)).sum(axis=1)
    return result
