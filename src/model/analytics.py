"""Analytical powder-average line shapes for the JAC draft.

The functions in this module follow the Fourier-transform convention used in
``main.tex``.  The returned cross sections include the magnetic prefactor
``8*pi**3/V * b_H**2 * M_s**2`` and the support-volume factors, but no
instrumental normalization.
"""

from __future__ import annotations

import numpy as np


def _asarray(x):
    return np.asarray(x, dtype=float)


def gaussian_J(v):
    """Return J(v) = J_0(v) + J_2(v) with a stable small-v limit."""
    v = _asarray(v)
    out = np.empty_like(v, dtype=float)
    small = np.abs(v) < 1.0e-4

    v2 = v[small] ** 2
    out[small] = (
        4.0 / 3.0
        + 2.0 * v2 / 15.0
        + v2**2 / 210.0
        + v2**3 / 11340.0
    )

    vv = v[~small]
    out[~small] = (
        2.0 * np.sinh(vv) / vv
        - 2.0 * np.cosh(vv) / vv**2
        + 2.0 * np.sinh(vv) / vv**3
    )
    return out


def gaussian_lineshape(u, u0):
    """Dimensionless Gaussian line shape F_g(u, u0)."""
    u, u0 = np.broadcast_arrays(_asarray(u), _asarray(u0))
    return np.exp(-(u**2 + u0**2)) * gaussian_J(2.0 * u * u0)


def sphere_form_factor(x):
    """Dimensionless spherical top-hat form factor s(x)=3*j1(x)/x."""
    x = _asarray(x)
    out = np.empty_like(x, dtype=float)
    small = np.abs(x) < 1.0e-4

    x2 = x[small] ** 2
    out[small] = 1.0 - x2 / 10.0 + x2**2 / 280.0 - x2**3 / 15120.0

    xx = x[~small]
    out[~small] = 3.0 * (np.sin(xx) - xx * np.cos(xx)) / xx**3
    return out


def sphere_Kn(u, u0, n, quadrature_order=256):
    """Dimensionless spherical kernel K_n(u, u0) for n=0 or n=2."""
    if n not in (0, 2):
        raise ValueError("sphere_Kn is defined for n=0 or n=2")

    u, u0 = np.broadcast_arrays(_asarray(u), _asarray(u0))
    mu, weights = np.polynomial.legendre.leggauss(quadrature_order)

    mu = mu.reshape((1,) * u.ndim + (-1,))
    weights = weights.reshape((1,) * u.ndim + (-1,))
    uu = np.expand_dims(u, axis=-1)
    uu0 = np.expand_dims(u0, axis=-1)

    x_minus = np.sqrt(np.maximum(uu**2 + uu0**2 - 2.0 * uu * uu0 * mu, 0.0))
    x_plus = np.sqrt(np.maximum(uu**2 + uu0**2 + 2.0 * uu * uu0 * mu, 0.0))
    integrand = mu**n * 0.5 * (
        sphere_form_factor(x_minus) ** 2 + sphere_form_factor(x_plus) ** 2
    )
    return 0.5 * np.sum(weights * integrand, axis=-1)


def sphere_lineshape(u, u0, quadrature_order=256):
    """Dimensionless spherical line shape F_s(u, u0)=K_0(u,u0)+K_2(u,u0)."""
    return sphere_Kn(u, u0, 0, quadrature_order) + sphere_Kn(
        u, u0, 2, quadrature_order
    )


def prefactor(volume, b_H=2.91e8, M_s=1.0):
    """Common magnetic SANS prefactor 8*pi^3/V * b_H^2 * M_s^2."""
    return 8.0 * np.pi**3 * b_H**2 * M_s**2 / volume


def gaussian_cross_sections(q, theta, sigma, k0, volume, b_H=2.91e8, M_s=1.0):
    """Analytical Gaussian powder averages for M, parallel SF, and perpendicular SF."""
    radial = sigma**6 * gaussian_lineshape(_asarray(q) * sigma, k0 * sigma)
    scale = prefactor(volume, b_H=b_H, M_s=M_s) * radial
    theta = _asarray(theta)
    return {
        "M": 0.5 * scale,
        "sf_parallel": 0.25 * scale,
        "sf_perpendicular": 0.125 * scale * (3.0 + np.cos(2.0 * theta)),
    }


def sphere_cross_sections(
    q,
    theta,
    radius,
    k0,
    volume,
    b_H=2.91e8,
    M_s=1.0,
    quadrature_order=256,
):
    """Analytical sphere-embedded powder averages for M and spin-flip channels."""
    sphere_volume = 4.0 * np.pi * radius**3 / 3.0
    radial = (
        sphere_volume**2
        / (2.0 * np.pi) ** 3
        * sphere_lineshape(_asarray(q) * radius, k0 * radius, quadrature_order)
    )
    scale = prefactor(volume, b_H=b_H, M_s=M_s) * radial
    theta = _asarray(theta)
    return {
        "M": 0.5 * scale,
        "sf_parallel": 0.25 * scale,
        "sf_perpendicular": 0.125 * scale * (3.0 + np.cos(2.0 * theta)),
    }
