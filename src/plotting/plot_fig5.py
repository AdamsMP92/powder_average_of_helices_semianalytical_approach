"""Plot Figure 5 from stored data; never starts a scattering calculation."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "data" / "fig5_data.npz"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "fig5.png"


def scaled_layout(panel_scale: float):
    base_width, base_height = 7.2, 4.15
    base_left, base_right = 0.075, 0.985
    base_bottom, base_top = 0.115, 0.81
    base_wspace, base_hspace = 0.10, 0.18

    left_margin = base_left * base_width
    right_margin = (1.0 - base_right) * base_width
    bottom_margin = base_bottom * base_height
    top_margin = (1.0 - base_top) * base_height
    plot_width = (base_right - base_left) * base_width
    plot_height = (base_top - base_bottom) * base_height

    base_axis_width = plot_width / (4.0 + 3.0 * base_wspace)
    base_axis_height = plot_height / (2.0 + base_hspace)
    column_gap = base_wspace * base_axis_width
    row_gap = base_hspace * base_axis_height

    scaled_plot_width = panel_scale * plot_width
    scaled_plot_height = panel_scale * plot_height
    axis_width = (scaled_plot_width - 3.0 * column_gap) / 4.0
    axis_height = (scaled_plot_height - row_gap) / 2.0
    if axis_width <= 0.0 or axis_height <= 0.0:
        raise ValueError("--panel-scale is too small for the fixed panel gaps")

    figure_width = left_margin + scaled_plot_width + right_margin
    figure_height = bottom_margin + scaled_plot_height + top_margin
    subplot_bounds = {
        "left": left_margin / figure_width,
        "right": 1.0 - right_margin / figure_width,
        "bottom": bottom_margin / figure_height,
        "top": (bottom_margin + scaled_plot_height) / figure_height,
        "wspace": column_gap / axis_width,
        "hspace": row_gap / axis_height,
    }

    base_colorbar_width = 0.54 * base_width
    base_colorbar_height = 0.022 * base_height
    base_colorbar_y = 0.895 * base_height
    base_subplot_top = base_top * base_height
    colorbar_gap = base_colorbar_y - base_subplot_top
    colorbar_width = panel_scale * base_colorbar_width
    colorbar_x = 0.5 * (figure_width - colorbar_width)
    colorbar_y = bottom_margin + scaled_plot_height + colorbar_gap
    colorbar_rect = (
        colorbar_x / figure_width,
        colorbar_y / figure_height,
        colorbar_width / figure_width,
        base_colorbar_height / figure_height,
    )
    return (figure_width, figure_height), subplot_bounds, colorbar_rect


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--panel-scale", type=float, default=0.75)
    parser.add_argument("--dpi", type=int, default=900)
    args = parser.parse_args(argv)
    if args.panel_scale <= 0 or args.dpi <= 0:
        parser.error("--panel-scale and --dpi must be positive")
    if not args.data.is_file():
        parser.error(f"Data file not found: {args.data}. Run pixi run data-fig5 first.")
    with np.load(args.data) as stored:
        LD = float(stored["LD"])
        sample_counts = stored["sample_counts"].tolist()
        half_widths = stored["half_widths"].tolist()
        qy_values = stored["qy_values"]
        qz_values = stored["qz_values"]
        averages = {int(count): [stored[f"average_N{int(count)}_a{column}"]
                                for column in range(len(half_widths))]
                    for count in sample_counts}
    if len(sample_counts) != 2 or len(half_widths) != 4:
        parser.error("Figure 5 expects two sample counts and four cube sizes")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "Times New Roman", "Times"],
            "mathtext.fontset": "cm",
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )

    figure_size, subplot_bounds, colorbar_rect = scaled_layout(args.panel_scale)
    fig, axes = plt.subplots(
        len(sample_counts),
        len(half_widths),
        figsize=figure_size,
        sharex=True,
        sharey=True,
    )
    panel_labels = list("abcdefgh")

    for row, num_samples in enumerate(sample_counts):
        for column, (half_width, average) in enumerate(
            zip(half_widths, averages[num_samples])
        ):
            ax = axes[row, column]
            image = ax.imshow(
                average / average.max(),
                origin="lower",
                extent=[qz_values[0], qz_values[-1], qy_values[0], qy_values[-1]],
                aspect="equal",
                cmap="cividis",
                vmin=0.0,
                vmax=1.0,
            )
            if row == 0:
                ax.set_title(rf"$a={half_width / LD:.2f}L_D$", pad=5.0)
            if row == len(sample_counts) - 1:
                ax.set_xlabel(r"$q_z$ (nm$^{-1}$)")
            if column == 0:
                ax.set_ylabel(
                    rf"$N={num_samples}$" + "\n" + r"$q_y$ (nm$^{-1}$)"
                )
            ax.set_xticks([-0.1, 0.0, 0.1])
            ax.set_yticks([-0.1, 0.0, 0.1])
            ax.tick_params(direction="out", top=False, right=False)
            ax.text(
                0.02,
                0.97,
                rf"($\mathit{{{panel_labels[row * len(half_widths) + column]}}}$)",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color="white",
            )

    colorbar_ax = fig.add_axes(colorbar_rect)
    fig.colorbar(
        image,
        cax=colorbar_ax,
        orientation="horizontal",
        label=r"$(d\Sigma_{\mathrm{sf}}^{\perp}/d\Omega)/\mathrm{max}[d\Sigma_{\mathrm{sf}}^{\perp}/d\Omega]$",
    )
    colorbar_ax.xaxis.set_ticks_position("top")
    colorbar_ax.xaxis.set_label_position("top")
    colorbar_ax.tick_params(direction="out", labelsize=7, pad=1.0)
    fig.subplots_adjust(
        left=subplot_bounds["left"],
        right=subplot_bounds["right"],
        bottom=subplot_bounds["bottom"],
        top=subplot_bounds["top"],
        wspace=subplot_bounds["wspace"],
        hspace=subplot_bounds["hspace"],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi)
    plt.close(fig)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
