"""Shared numerical engine for the Figure 2 and Figure 4 powder averages.

The sampling follows the Euler convention used in the JAC draft,

    R(alpha, beta, gamma) = Rz(alpha) Ry(beta) Rz(gamma),

with k_hat = R e_z, u_c = R e_y, and u_s = chi R e_x.  Gaussian and
spherical embeddings are compared with their analytical powder averages
on the full detector grid, while the cube is monitored through a
stepwise differential convergence metric on the same two-dimensional
cross sections.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from scipy.stats import qmc
except ModuleNotFoundError:
    qmc = None


from .analytics import gaussian_cross_sections, sphere_cross_sections, sphere_form_factor   
from .helix_sans import (   
    helix_magnetization_ft_cube,
    helix_magnetization_ft_gaussian,
    q_yz_plane,
    spin_flip_sans_polarization_sum,
)


CHANNELS = ("perp", "parallel", "unpolarized")
CHANNEL_KEYS = {
    "perp": "sf_perpendicular",
    "parallel": "sf_parallel",
    "unpolarized": "M",
}
TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def parse_args(*, description: str, default_output: Path, argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--theta-count", type=int, default=181)
    parser.add_argument("--radial-count", type=int, default=96)
    parser.add_argument("--map-count", type=int, default=301)
    parser.add_argument("--q-max", type=float, default=0.15)
    parser.add_argument("--sphere-quadrature", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--LD", type=float, default=70.0)
    parser.add_argument("--sigma-over-LD", type=float, default=None)
    parser.add_argument("--sphere-radius-over-LD", type=float, default=0.75)
    parser.add_argument("--cube-half-width-over-LD", type=float, default=None)
    parser.add_argument("--annulus-half-width-over-sigma", type=float, default=1.25)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
    )
    return parser.parse_args(argv)


def _van_der_corput(indices: np.ndarray, base: int) -> np.ndarray:
    values = np.zeros_like(indices, dtype=float)
    denominator = float(base)
    work = indices.copy()
    while np.any(work > 0):
        values += (work % base) / denominator
        work //= base
        denominator *= base
    return values


def halton_sequence(num: int, dim: int, start_index: int = 1) -> np.ndarray:
    """Small dependency-free Halton sequence used when scipy is unavailable."""
    if dim > 3:
        raise ValueError("This lightweight Halton fallback only supports dim <= 3.")
    bases = (2, 3, 5)
    indices = np.arange(start_index, start_index + num, dtype=np.int64)
    return np.column_stack([_van_der_corput(indices, base) for base in bases[:dim]])


def euler_samples(num: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return alpha, beta, gamma samples for a uniform SO(3) powder average."""
    if qmc is not None:
        power = int(np.ceil(np.log2(num)))
        uvw = qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(power)[:num]
    else:
        uvw = halton_sequence(num, dim=3, start_index=seed + 1)
    alpha = 2.0 * np.pi * uvw[:, 0]
    cos_beta = 2.0 * uvw[:, 1] - 1.0
    beta = np.arccos(np.clip(cos_beta, -1.0, 1.0))
    gamma = 2.0 * np.pi * uvw[:, 2]
    return alpha, beta, gamma


def euler_basis(alpha: float, beta: float, gamma: float, chi: float = -1.0):
    """Return k_hat, u_s, u_c from Rz(alpha) Ry(beta) Rz(gamma)."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)

    rz_alpha = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry_beta = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rz_gamma = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    rotation = rz_alpha @ ry_beta @ rz_gamma

    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    return rotation @ ez, chi * (rotation @ ex), rotation @ ey


def polar_annulus_q(theta_values: np.ndarray, q_values: np.ndarray) -> np.ndarray:
    q_grid, theta_grid = np.meshgrid(q_values, theta_values)
    q_vec = np.zeros(theta_grid.shape + (3,), dtype=float)
    q_vec[..., 1] = q_grid * np.sin(theta_grid)
    q_vec[..., 2] = q_grid * np.cos(theta_grid)
    return q_vec


def sphere_form_factor_dimensional(q_vec: np.ndarray, radius: float) -> np.ndarray:
    q_abs = np.linalg.norm(q_vec, axis=-1)
    sphere_volume = 4.0 * np.pi * radius**3 / 3.0
    return sphere_volume / (2.0 * np.pi) ** 1.5 * sphere_form_factor(q_abs * radius)


def helix_magnetization_ft_sphere(
    q_vec: np.ndarray,
    k_vec: np.ndarray,
    u_s: np.ndarray,
    u_c: np.ndarray,
    radius: float,
) -> np.ndarray:
    f_minus = sphere_form_factor_dimensional(q_vec - k_vec, radius)
    f_plus = sphere_form_factor_dimensional(q_vec + k_vec, radius)
    return (
        0.5 * u_c * (f_minus[..., None] + f_plus[..., None])
        + (u_s / (2.0j)) * (f_minus[..., None] - f_plus[..., None])
    )


def interaction_vector(q_vec: np.ndarray, magnetization_ft: np.ndarray) -> np.ndarray:
    q_norm = np.linalg.norm(q_vec, axis=-1)
    q_hat = np.zeros_like(q_vec)
    mask = q_norm > 1.0e-14
    q_hat[mask] = q_vec[mask] / q_norm[mask, None]
    longitudinal = np.sum(q_hat * magnetization_ft, axis=-1)
    return magnetization_ft - longitudinal[..., None] * q_hat


def channel_intensities(q_vec: np.ndarray, magnetization_ft: np.ndarray) -> dict[str, np.ndarray]:
    q_interaction = interaction_vector(q_vec, magnetization_ft)
    unpolarized = np.sum(np.abs(q_interaction) ** 2, axis=-1)
    return {
        "perp": np.real(unpolarized - np.abs(q_interaction[..., 2]) ** 2),
        "parallel": np.real(unpolarized - np.abs(q_interaction[..., 0]) ** 2),
        "unpolarized": np.real(unpolarized),
    }


def radial_average(values: np.ndarray, q_values: np.ndarray) -> np.ndarray:
    return TRAPZ(values, q_values, axis=1)


def relative_rms(values: np.ndarray, reference: np.ndarray) -> float:
    numerator = np.sqrt(np.mean((values - reference) ** 2))
    denominator = np.sqrt(np.mean(reference**2))
    return numerator / denominator if denominator > 0.0 else np.nan


def relative_rms_polar_q_weighted(
    values: np.ndarray,
    reference: np.ndarray,
    q_values: np.ndarray,
) -> float:
    q_weight = q_values[None, :]
    numerator = np.mean(TRAPZ((values - reference) ** 2 * q_weight, q_values, axis=1))
    denominator = np.mean(TRAPZ(reference**2 * q_weight, q_values, axis=1))
    return np.sqrt(numerator / denominator) if denominator > 0.0 else np.nan


def analytical_curves(
    theta_values: np.ndarray,
    q_values: np.ndarray,
    sigma: float,
    sphere_radius: float,
    k0: float,
    sphere_quadrature: int,
) -> dict[str, dict[str, np.ndarray]]:
    q_grid, theta_grid = np.meshgrid(q_values, theta_values)
    # Choose V=8*pi^3 and b_H=M_s=1 so the common SANS prefactor is one.
    unit_prefactor_volume = 8.0 * np.pi**3
    gaussian = gaussian_cross_sections(
        q_grid,
        theta_grid,
        sigma=sigma,
        k0=k0,
        volume=unit_prefactor_volume,
        b_H=1.0,
        M_s=1.0,
    )
    sphere = sphere_cross_sections(
        q_grid,
        theta_grid,
        radius=sphere_radius,
        k0=k0,
        volume=unit_prefactor_volume,
        b_H=1.0,
        M_s=1.0,
        quadrature_order=sphere_quadrature,
    )
    return {
        "gaussian": {
            channel: radial_average(gaussian[CHANNEL_KEYS[channel]], q_values)
            for channel in CHANNELS
        },
        "sphere": {
            channel: radial_average(sphere[CHANNEL_KEYS[channel]], q_values)
            for channel in CHANNELS
        },
    }


def analytical_maps(
    q_vec_map: np.ndarray,
    sigma: float,
    sphere_radius: float,
    k0: float,
    sphere_quadrature: int,
) -> dict[str, dict[str, np.ndarray]]:
    q_abs = np.linalg.norm(q_vec_map, axis=-1)
    theta = np.arctan2(q_vec_map[..., 1], q_vec_map[..., 2])
    # Choose V=8*pi^3 and b_H=M_s=1 so the common SANS prefactor is one.
    unit_prefactor_volume = 8.0 * np.pi**3
    gaussian = gaussian_cross_sections(
        q_abs,
        theta,
        sigma=sigma,
        k0=k0,
        volume=unit_prefactor_volume,
        b_H=1.0,
        M_s=1.0,
    )
    sphere = sphere_cross_sections(
        q_abs,
        theta,
        radius=sphere_radius,
        k0=k0,
        volume=unit_prefactor_volume,
        b_H=1.0,
        M_s=1.0,
        quadrature_order=sphere_quadrature,
    )
    return {
        "gaussian": {
            channel: gaussian[CHANNEL_KEYS[channel]]
            for channel in CHANNELS
        },
        "sphere": {
            channel: sphere[CHANNEL_KEYS[channel]]
            for channel in CHANNELS
        },
    }


def generate_data(args: argparse.Namespace) -> None:

    LD = args.LD
    k0 = 2.0 * np.pi / LD
    sphere_radius = args.sphere_radius_over_LD * LD
    sphere_volume = 4.0 * np.pi * sphere_radius**3 / 3.0
    sigma = (
        args.sigma_over_LD * LD
        if args.sigma_over_LD is not None
        else (sphere_volume / (2.0 * np.pi) ** 1.5) ** (1.0 / 3.0)
    )
    cube_half_width = (
        args.cube_half_width_over_LD * LD
        if args.cube_half_width_over_LD is not None
        else 0.5 * sphere_volume ** (1.0 / 3.0)
    )
    q1 = k0 - args.annulus_half_width_over_sigma / sigma
    q2 = k0 + args.annulus_half_width_over_sigma / sigma

    theta_values = np.linspace(-np.pi, np.pi, args.theta_count)
    q_values = np.linspace(q1, q2, args.radial_count)
    q_vec = polar_annulus_q(theta_values, q_values)
    q_error_values = np.linspace(0.0, args.q_max, args.radial_count)
    q_vec_error = polar_annulus_q(theta_values, q_error_values)
    qy_values = np.linspace(-args.q_max, args.q_max, args.map_count)
    qz_values = np.linspace(-args.q_max, args.q_max, args.map_count)
    q_vec_map, _, _ = q_yz_plane(qy_values, qz_values)
    map_disk = np.linalg.norm(q_vec_map, axis=-1) <= args.q_max + 1.0e-12
    alpha, beta, gamma = euler_samples(args.max_samples, args.seed)
    if args.gamma_mode == "fixed":
        gamma = np.full_like(gamma, args.gamma_value)

    references = analytical_curves(
        theta_values,
        q_values,
        sigma=sigma,
        sphere_radius=sphere_radius,
        k0=k0,
        sphere_quadrature=args.sphere_quadrature,
    )
    map_references = analytical_maps(
        q_vec_map,
        sigma=sigma,
        sphere_radius=sphere_radius,
        k0=k0,
        sphere_quadrature=args.sphere_quadrature,
    )
    error_references = analytical_maps(
        q_vec_error,
        sigma=sigma,
        sphere_radius=sphere_radius,
        k0=k0,
        sphere_quadrature=args.sphere_quadrature,
    )

    embeddings = ("gaussian", "sphere", "cube")
    running = {
        embedding: {channel: np.zeros(q_vec.shape[:-1], dtype=float) for channel in CHANNELS}
        for embedding in embeddings
    }
    map_running = {
        embedding: {channel: np.zeros(q_vec_map.shape[:-1], dtype=float) for channel in CHANNELS}
        for embedding in embeddings
    }
    error_running = {
        embedding: {channel: np.zeros(q_vec_error.shape[:-1], dtype=float) for channel in CHANNELS}
        for embedding in embeddings
    }
    previous_cube_errors = {channel: None for channel in CHANNELS}
    sample_counts = []
    gaussian_errors = []
    sphere_errors = []
    cube_step_errors = []
    final_curves = None

    for index, angles in enumerate(zip(alpha, beta, gamma), start=1):
        k_hat, u_s, u_c = euler_basis(*angles)
        k_vec = k0 * k_hat

        magnetization = {
            "gaussian": helix_magnetization_ft_gaussian(
                q_vec,
                k_vec=k_vec,
                u_s=u_s,
                u_c=u_c,
                sigma=sigma,
            ),
            "sphere": helix_magnetization_ft_sphere(
                q_vec,
                k_vec=k_vec,
                u_s=u_s,
                u_c=u_c,
                radius=sphere_radius,
            ),
            "cube": helix_magnetization_ft_cube(
                q_vec,
                k_vec=k_vec,
                u_s=u_s,
                u_c=u_c,
                half_width=cube_half_width,
            ),
        }
        magnetization_map = {
            "gaussian": helix_magnetization_ft_gaussian(
                q_vec_map,
                k_vec=k_vec,
                u_s=u_s,
                u_c=u_c,
                sigma=sigma,
            ),
            "sphere": helix_magnetization_ft_sphere(
                q_vec_map,
                k_vec=k_vec,
                u_s=u_s,
                u_c=u_c,
                radius=sphere_radius,
            ),
            "cube": helix_magnetization_ft_cube(
                q_vec_map,
                k_vec=k_vec,
                u_s=u_s,
                u_c=u_c,
                half_width=cube_half_width,
            ),
        }
        magnetization_error = {
            "gaussian": helix_magnetization_ft_gaussian(
                q_vec_error,
                k_vec=k_vec,
                u_s=u_s,
                u_c=u_c,
                sigma=sigma,
            ),
            "sphere": helix_magnetization_ft_sphere(
                q_vec_error,
                k_vec=k_vec,
                u_s=u_s,
                u_c=u_c,
                radius=sphere_radius,
            ),
            "cube": helix_magnetization_ft_cube(
                q_vec_error,
                k_vec=k_vec,
                u_s=u_s,
                u_c=u_c,
                half_width=cube_half_width,
            ),
        }

        for embedding in embeddings:
            intensities = channel_intensities(q_vec, magnetization[embedding])
            map_intensities = channel_intensities(q_vec_map, magnetization_map[embedding])
            error_intensities = channel_intensities(q_vec_error, magnetization_error[embedding])
            for channel in CHANNELS:
                running[embedding][channel] += intensities[channel]
                map_running[embedding][channel] += map_intensities[channel]
                error_running[embedding][channel] += error_intensities[channel]

        if index % args.batch_size != 0 and index != args.max_samples:
            continue

        curves = {
            embedding: {
                channel: radial_average(running[embedding][channel] / index, q_values)
                for channel in CHANNELS
            }
            for embedding in embeddings
        }
        maps = {
            embedding: {
                channel: map_running[embedding][channel] / index
                for channel in CHANNELS
            }
            for embedding in embeddings
        }
        error_maps = {
            embedding: {
                channel: error_running[embedding][channel] / index
                for channel in CHANNELS
            }
            for embedding in embeddings
        }
        sample_counts.append(index)
        gaussian_errors.append(
            [
                relative_rms_polar_q_weighted(
                    error_maps["gaussian"][channel],
                    error_references["gaussian"][channel],
                    q_error_values,
                )
                for channel in CHANNELS
            ]
        )
        sphere_errors.append(
            [
                relative_rms_polar_q_weighted(
                    error_maps["sphere"][channel],
                    error_references["sphere"][channel],
                    q_error_values,
                )
                for channel in CHANNELS
            ]
        )

        cube_row = []
        for channel in CHANNELS:
            previous = previous_cube_errors[channel]
            cube_row.append(
                np.nan
                if previous is None
                else relative_rms_polar_q_weighted(
                    error_maps["cube"][channel],
                    previous,
                    q_error_values,
                )
            )
            previous_cube_errors[channel] = error_maps["cube"][channel].copy()
        cube_step_errors.append(cube_row)
        final_curves = curves

        print(
            f"N={index}: "
            f"gaussian perp={gaussian_errors[-1][0]:.3e}, "
            f"sphere perp={sphere_errors[-1][0]:.3e}, "
            f"cube step perp={cube_step_errors[-1][0]:.3e}",
            flush=True,
        )

    if final_curves is None:
        raise RuntimeError("No convergence records were generated.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "sample_counts": np.asarray(sample_counts, dtype=int),
        "channels": np.asarray(CHANNELS),
        "theta_values": theta_values,
        "q_values": q_values,
        "q_error_values": q_error_values,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "gaussian_errors": np.asarray(gaussian_errors, dtype=float),
        "sphere_errors": np.asarray(sphere_errors, dtype=float),
        "cube_step_errors": np.asarray(cube_step_errors, dtype=float),
        "LD": LD,
        "k0": k0,
        "sigma": sigma,
        "sphere_radius": sphere_radius,
        "cube_half_width": cube_half_width,
        "sphere_volume": sphere_volume,
        "gaussian_volume": (2.0 * np.pi) ** 1.5 * sigma**3,
        "cube_volume": (2.0 * cube_half_width) ** 3,
        "batch_size": args.batch_size,
        "max_samples": args.max_samples,
        "q1": q1,
        "q2": q2,
        "gamma_mode": args.gamma_mode,
        "gamma_value": args.gamma_value,
        "error_quantity": "polar_q_weighted_rms",
    }
    for embedding in ("gaussian", "sphere"):
        for channel in CHANNELS:
            save_dict[f"{embedding}_{channel}_reference"] = references[embedding][channel]
            reference_map = map_references[embedding][channel].copy()
            reference_map[~map_disk] = np.nan
            save_dict[f"{embedding}_{channel}_map_reference"] = reference_map
    for embedding in embeddings:
        for channel in CHANNELS:
            save_dict[f"{embedding}_{channel}_final"] = final_curves[embedding][channel]
            final_map = map_running[embedding][channel] / args.max_samples
            final_map = final_map.copy()
            final_map[~map_disk] = np.nan
            save_dict[f"{embedding}_{channel}_map"] = final_map
    save_dict["qy_values"] = qy_values
    save_dict["qz_values"] = qz_values
    save_dict["q_max"] = args.q_max

    np.savez(args.output, **save_dict)
    print(f"wrote {args.output}", flush=True)




def cube_size_sweep(
    *,
    LD: float = 70.0,
    sample_counts=(100, 5000),
    half_widths_over_LD=(0.75, 1.5, 2.5, 3.5),
    q_max: float = 0.15,
    map_count: int = 301,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    """Compute the fixed-cube size/sample sweep without plotting or writing files."""
    if LD <= 0 or q_max <= 0 or map_count < 2:
        raise ValueError("LD and q_max must be positive; map_count must be at least 2")
    if not sample_counts or any(count <= 0 for count in sample_counts):
        raise ValueError("sample_counts must contain positive integers")
    if any(width <= 0 for width in half_widths_over_LD):
        raise ValueError("cube half-widths must be positive")
    k0 = 2.0 * np.pi / LD
    half_widths = [width * LD for width in half_widths_over_LD]
    qy_values = np.linspace(-q_max, q_max, map_count)
    qz_values = np.linspace(-q_max, q_max, map_count)
    q_vec, _, _ = q_yz_plane(qy_values, qz_values)
    max_samples = max(sample_counts)
    alpha_values, beta_values, gamma_values = euler_samples(max_samples, seed)

    averages = {}
    for num_samples in sample_counts:
        averages[num_samples] = []

        for half_width in half_widths:
            average = np.zeros(q_vec.shape[:-1], dtype=float)

            for index, (alpha, beta, gamma) in enumerate(
                zip(
                    alpha_values[:num_samples],
                    beta_values[:num_samples],
                    gamma_values[:num_samples],
                ),
                start=1,
            ):
                k_hat, u_s, u_c = euler_basis(alpha, beta, gamma, chi=1.0)
                k_vec = k0 * k_hat

                def magnetization_ft(q):
                    return helix_magnetization_ft_cube(
                        q,
                        k_vec=k_vec,
                        u_s=u_s,
                        u_c=u_c,
                        half_width=half_width,
                    )

                average += spin_flip_sans_polarization_sum(
                    q_vec,
                    magnetization_ft,
                    polarization_axis=(0.0, 0.0, 1.0),
                )

                if index % 500 == 0:
                    print(
                        f"N={num_samples}, a/LD={half_width / LD:.2f}: "
                        f"processed {index}/{num_samples}"
                    )

            average /= num_samples
            averages[num_samples].append(average)
            print(
                f"N={num_samples}, a/LD={half_width / LD:.2f}, "
                f"max={average.max():.6g}"
            )

    save_dict = {
        "LD": LD,
        "k0": k0,
        "sample_counts": np.asarray(sample_counts),
        "half_widths": np.asarray(half_widths),
        "qy_values": qy_values,
        "qz_values": qz_values,
    }
    for num_samples in sample_counts:
        for column, average in enumerate(averages[num_samples]):
            save_dict[f"average_N{num_samples}_a{column}"] = average
    return save_dict
