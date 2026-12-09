"""Export the data plotted in Figs. 2 and 4 as single-column CSV files."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "fig2_fig4_csv_data"

DATASETS = (
    (
        "figure2_full_SO3_average",
        DATA_DIR / "fig2_data.npz",
        DATA_DIR / "fig2.png",
        "figure2.png",
    ),
    (
        "figure4_fixed_gamma0",
        DATA_DIR / "fig4_data.npz",
        DATA_DIR / "fig4.png",
        "figure4.png",
    ),
)

EMBEDDINGS = ("gaussian", "sphere", "cube")
CHANNELS = (
    ("perp", "sf_perpendicular"),
    ("parallel", "sf_parallel"),
    ("unpolarized", "unpolarized"),
)
ERROR_KEYS = {
    "gaussian": "gaussian_errors",
    "sphere": "sphere_errors",
    "cube": "cube_step_errors",
}


def normalized(values: np.ndarray) -> np.ndarray:
    """Apply the same independent maximum normalization as fig2.py."""
    maximum = np.nanmax(values)
    return values / maximum if maximum > 0.0 else values.copy()


def save_column(
    path: Path,
    values: np.ndarray,
    header: str,
    fmt: str = "%.16e",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(values).reshape(-1)
    np.savetxt(path, array, delimiter=",", header=header, comments="", fmt=fmt)


def export_dataset(folder_name: str, source_path: Path, preview_path: Path, preview_name: str) -> None:
    target = OUTPUT_DIR / folder_name
    with np.load(source_path) as data:
        save_column(
            target / "coordinates" / "q_y_axis_nm_inverse.csv",
            data["qy_values"],
            "q_y_nm_inverse",
        )
        save_column(
            target / "coordinates" / "q_z_axis_nm_inverse.csv",
            data["qz_values"],
            "q_z_nm_inverse",
        )
        save_column(
            target / "coordinates" / "theta_radian.csv",
            data["theta_values"],
            "theta_radian",
        )
        save_column(
            target / "coordinates" / "orientation_count_N.csv",
            data["sample_counts"],
            "orientation_count_N",
            fmt="%d",
        )

        qy_grid, qz_grid = np.meshgrid(data["qy_values"], data["qz_values"], indexing="ij")
        disk_mask = np.hypot(qy_grid, qz_grid) <= float(data["q_max"]) + 1.0e-12
        save_column(
            target / "coordinates" / "map_inside_disk_mask.csv",
            disk_mask.astype(int),
            "inside_q_max_disk",
            fmt="%d",
        )

        channel_names = [str(channel) for channel in data["channels"]]
        for embedding in EMBEDDINGS:
            for source_channel, file_channel in CHANNELS:
                map_values = normalized(data[f"{embedding}_{source_channel}_map"])
                save_column(
                    target / "maps" / f"{embedding}_{file_channel}_normalized.csv",
                    map_values.ravel(order="C"),
                    "normalized_cross_section",
                )

                angular_values = normalized(data[f"{embedding}_{source_channel}_final"])
                save_column(
                    target
                    / "angular_profiles"
                    / f"{embedding}_{file_channel}_normalized.csv",
                    angular_values,
                    "normalized_I_theta",
                )

                channel_index = channel_names.index(source_channel)
                error_values = data[ERROR_KEYS[embedding]][:, channel_index]
                save_column(
                    target
                    / "convergence"
                    / f"{embedding}_{file_channel}_relative_rms.csv",
                    error_values,
                    "relative_rms_error",
                )

        for source_channel, file_channel in CHANNELS:
            reference = normalized(data[f"gaussian_{source_channel}_reference"])
            save_column(
                target
                / "angular_profiles"
                / f"analytical_{file_channel}_normalized.csv",
                reference,
                "normalized_I_theta",
            )

    if preview_path.exists():
        shutil.copy2(preview_path, target / preview_name)


def write_checksums() -> None:
    lines = []
    for path in sorted(OUTPUT_DIR.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        relative_path = path.relative_to(OUTPUT_DIR).as_posix()
        lines.append(f"{digest}  {relative_path}\n")
    (OUTPUT_DIR / "SHA256SUMS.txt").write_text("".join(lines), encoding="ascii")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        export_dataset(*dataset)
    write_checksums()
    print(f"wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
