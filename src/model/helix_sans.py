"""Utilities for spin-flip SANS from a finite helical magnetic state."""

from __future__ import annotations

import numpy as np


def _as_vector(v: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"Expected a 3-vector, got shape {arr.shape}.")
    return arr


def unit_vector(v: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """Return v normalized to unit length."""
    arr = _as_vector(v)
    norm = np.linalg.norm(arr)
    if norm == 0:
        raise ValueError("Cannot normalize the zero vector.")
    return arr / norm


def helix_basis_from_u0(
    k_vec: np.ndarray | list[float] | tuple[float, ...],
    u0: np.ndarray | list[float] | tuple[float, ...],
    chi: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct orthonormal helix basis vectors u_s and u_c.

    The circular helix is

        m(r) = u_s sin(k.r) + u_c cos(k.r).

    Starting from an arbitrary vector u0 that is not parallel to k, this
    function projects u0 into the plane perpendicular to k and normalizes it
    to obtain u_c. The vector u_s is then chosen as

        u_s = chi * khat x u_c,

    where chi = +/- 1 fixes the handedness.
    """
    khat = unit_vector(k_vec)
    u0_arr = unit_vector(u0)
    v = u0_arr - np.dot(u0_arr, khat) * khat
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-14:
        raise ValueError("u0 must not be parallel to k_vec.")
    u_c = v / v_norm
    u_s = float(chi) * np.cross(khat, u_c)
    return u_s, u_c


def sinc(x: np.ndarray) -> np.ndarray:
    """Return sin(x) / x with the correct limiting value at x = 0."""
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    mask = np.abs(x) > 1e-14
    out[mask] = np.sin(x[mask]) / x[mask]
    return out


def cube_form_factor(
    q_vec: np.ndarray,
    half_width: float,
    center: np.ndarray | list[float] | tuple[float, ...] | None = None,
    convention: str = "symmetric",
) -> np.ndarray:
    """Fourier transform of a cube indicator over [-a,a]^3.

    Parameters
    ----------
    q_vec:
        Array with final dimension 3.
    half_width:
        The half-width a of the cube.
    center:
        Optional cube center. If provided, the form factor is multiplied by
        exp(-i q.center).
    convention:
        "symmetric" includes the factor (2*pi)^(-3/2). "plain" omits it.
    """
    q = np.asarray(q_vec, dtype=float)
    if q.shape[-1] != 3:
        raise ValueError("q_vec must have final dimension 3.")

    prefactor = (2.0 * half_width) ** 3
    if convention == "symmetric":
        prefactor /= (2.0 * np.pi) ** 1.5
    elif convention != "plain":
        raise ValueError("convention must be 'symmetric' or 'plain'.")

    ff = prefactor * np.prod(sinc(q * half_width), axis=-1)
    if center is not None:
        c = _as_vector(center)
        ff = ff * np.exp(-1j * np.sum(q * c, axis=-1))
    return ff


def helix_magnetization_ft_cube(
    q_vec: np.ndarray,
    k_vec: np.ndarray | list[float] | tuple[float, ...],
    u_s: np.ndarray | list[float] | tuple[float, ...],
    u_c: np.ndarray | list[float] | tuple[float, ...],
    half_width: float,
    ms: float = 1.0,
    center: np.ndarray | list[float] | tuple[float, ...] | None = None,
    convention: str = "symmetric",
) -> np.ndarray:
    """Fourier transform of m = u_s sin(k.r) + u_c cos(k.r) in a cube."""
    q = np.asarray(q_vec, dtype=float)
    if q.shape[-1] != 3:
        raise ValueError("q_vec must have final dimension 3.")

    k = _as_vector(k_vec)
    us = _as_vector(u_s)
    uc = _as_vector(u_c)

    f_minus = cube_form_factor(q - k, half_width, center=center, convention=convention)
    f_plus = cube_form_factor(q + k, half_width, center=center, convention=convention)

    result = (
        0.5 * uc * (f_minus[..., None] + f_plus[..., None])
        + (us / (2.0j)) * (f_minus[..., None] - f_plus[..., None])
    )
    return ms * result


def gaussian_form_factor(
    q_vec: np.ndarray,
    sigma: float,
    center: np.ndarray | list[float] | tuple[float, ...] | None = None,
    convention: str = "symmetric",
) -> np.ndarray:
    """Fourier transform of exp(-|r|^2 / (2 sigma^2)).

    For the symmetric convention used in the notes, the transform is

        sigma^3 exp(-sigma^2 |q|^2 / 2).

    With convention="plain", the result is multiplied by (2*pi)^(3/2).
    """
    q = np.asarray(q_vec, dtype=float)
    if q.shape[-1] != 3:
        raise ValueError("q_vec must have final dimension 3.")

    prefactor = sigma**3
    if convention == "plain":
        prefactor *= (2.0 * np.pi) ** 1.5
    elif convention != "symmetric":
        raise ValueError("convention must be 'symmetric' or 'plain'.")

    q2 = np.sum(q**2, axis=-1)
    ff = prefactor * np.exp(-0.5 * sigma**2 * q2)
    if center is not None:
        c = _as_vector(center)
        ff = ff * np.exp(-1j * np.sum(q * c, axis=-1))
    return ff


def helix_magnetization_ft_gaussian(
    q_vec: np.ndarray,
    k_vec: np.ndarray | list[float] | tuple[float, ...],
    u_s: np.ndarray | list[float] | tuple[float, ...],
    u_c: np.ndarray | list[float] | tuple[float, ...],
    sigma: float,
    ms: float = 1.0,
    center: np.ndarray | list[float] | tuple[float, ...] | None = None,
    convention: str = "symmetric",
) -> np.ndarray:
    """Fourier transform of a Gaussian-embedded circular helix."""
    q = np.asarray(q_vec, dtype=float)
    if q.shape[-1] != 3:
        raise ValueError("q_vec must have final dimension 3.")

    k = _as_vector(k_vec)
    us = _as_vector(u_s)
    uc = _as_vector(u_c)

    f_minus = gaussian_form_factor(q - k, sigma, center=center, convention=convention)
    f_plus = gaussian_form_factor(q + k, sigma, center=center, convention=convention)

    result = (
        0.5 * uc * (f_minus[..., None] + f_plus[..., None])
        + (us / (2.0j)) * (f_minus[..., None] - f_plus[..., None])
    )
    return ms * result


def spin_flip_sans_perp_sum(
    q_vec: np.ndarray,
    magnetization_ft,
    guide_axis: np.ndarray | list[float] | tuple[float, ...] = (0.0, 0.0, 1.0),
    scale: float = 1.0,
) -> np.ndarray:
    """Spin-flip SANS sum in perpendicular geometry for beam along x.

    The detector plane is assumed to be the yz-plane. The angle theta is
    measured between q_perp and the guide-field direction. The implemented
    expression is the spin-flip sum without the chiral +/- channel term:

        |Mx|^2 + |My|^2 cos^4(theta)
        + |Mz|^2 sin^2(theta) cos^2(theta)
        - 2 Re(My Mz*) sin(theta) cos^3(theta).

    The `magnetization_ft` argument must be callable as magnetization_ft(q_vec)
    and return an array with final dimension 3.
    """
    q = np.asarray(q_vec, dtype=float)
    if q.shape[-1] != 3:
        raise ValueError("q_vec must have final dimension 3.")

    guide = unit_vector(guide_axis)
    if not np.allclose(guide, np.array([0.0, 0.0, 1.0])):
        raise NotImplementedError("This helper currently assumes guide_axis = e_z.")

    m = np.asarray(magnetization_ft(q), dtype=complex)
    if m.shape[-1] != 3:
        raise ValueError("magnetization_ft(q_vec) must have final dimension 3.")

    qy = q[..., 1]
    qz = q[..., 2]
    q_perp = np.sqrt(qy**2 + qz**2)

    sin_theta = np.zeros_like(q_perp)
    cos_theta = np.zeros_like(q_perp)
    mask = q_perp > 1e-14
    sin_theta[mask] = qy[mask] / q_perp[mask]
    cos_theta[mask] = qz[mask] / q_perp[mask]

    mx = m[..., 0]
    my = m[..., 1]
    mz = m[..., 2]

    intensity = (
        np.abs(mx) ** 2
        + np.abs(my) ** 2 * cos_theta**4
        + np.abs(mz) ** 2 * sin_theta**2 * cos_theta**2
        - 2.0
        * np.real(my * np.conjugate(mz))
        * sin_theta
        * cos_theta**3
    )
    return scale * np.real(intensity)


def halpern_johnson_vector(
    q_vec: np.ndarray,
    magnetization_ft,
) -> np.ndarray:
    """Return the magnetic interaction vector Q = qhat x (M x qhat)."""
    q = np.asarray(q_vec, dtype=float)
    if q.shape[-1] != 3:
        raise ValueError("q_vec must have final dimension 3.")

    m = np.asarray(magnetization_ft(q), dtype=complex)
    if m.shape[-1] != 3:
        raise ValueError("magnetization_ft(q_vec) must have final dimension 3.")

    q_norm = np.linalg.norm(q, axis=-1)
    q_hat = np.zeros_like(q)
    mask = q_norm > 1e-14
    q_hat[mask] = q[mask] / q_norm[mask, None]

    longitudinal = np.sum(q_hat * m, axis=-1)
    return m - longitudinal[..., None] * q_hat


def spin_flip_sans_polarization_sum(
    q_vec: np.ndarray,
    magnetization_ft,
    polarization_axis: np.ndarray | list[float] | tuple[float, ...],
    scale: float = 1.0,
) -> np.ndarray:
    """Polarization-independent spin-flip SANS in NuMagSANS notation.

    In the notation of the NuMagSANS article, the magnetic interaction
    vector is Q = qhat x (M x qhat). The polarization-independent spin-flip
    contribution is

        I_sf = |Q|^2 - |P . Q|^2,

    where P is the neutron polarization / guide-field direction. For the
    usual perpendicular geometry P=e_z this reproduces Eq. (20); for the
    parallel geometry P=e_x it reproduces Eq. (22).
    """
    p = unit_vector(polarization_axis)
    q_interaction = halpern_johnson_vector(q_vec, magnetization_ft)
    q2 = np.sum(np.abs(q_interaction) ** 2, axis=-1)
    projected = np.sum(p * q_interaction, axis=-1)
    intensity = q2 - np.abs(projected) ** 2
    return scale * np.real(intensity)


def unpolarized_magnetic_sans(
    q_vec: np.ndarray,
    magnetization_ft,
    scale: float = 1.0,
) -> np.ndarray:
    """Unpolarized magnetic SANS cross section.

    The magnetic scattering only sees the magnetization component
    perpendicular to the scattering vector:

        I(q) = |M(q)|^2 - |qhat . M(q)|^2.

    The `magnetization_ft` argument must be callable as magnetization_ft(q_vec)
    and return an array with final dimension 3.
    """
    q = np.asarray(q_vec, dtype=float)
    if q.shape[-1] != 3:
        raise ValueError("q_vec must have final dimension 3.")

    m = np.asarray(magnetization_ft(q), dtype=complex)
    if m.shape[-1] != 3:
        raise ValueError("magnetization_ft(q_vec) must have final dimension 3.")

    q_norm = np.linalg.norm(q, axis=-1)
    q_hat = np.zeros_like(q)
    mask = q_norm > 1e-14
    q_hat[mask] = q[mask] / q_norm[mask, None]

    m2 = np.sum(np.abs(m) ** 2, axis=-1)
    longitudinal = np.sum(q_hat * m, axis=-1)
    intensity = m2 - np.abs(longitudinal) ** 2
    return scale * np.real(intensity)


def q_yz_plane(
    qy_values: np.ndarray,
    qz_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create q vectors for the detector plane q = (0, q_y, q_z)."""
    qz_grid, qy_grid = np.meshgrid(qz_values, qy_values)
    q_vec = np.zeros(qy_grid.shape + (3,), dtype=float)
    q_vec[..., 1] = qy_grid
    q_vec[..., 2] = qz_grid
    return q_vec, qy_grid, qz_grid
