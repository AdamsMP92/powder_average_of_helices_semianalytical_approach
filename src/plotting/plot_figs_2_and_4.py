"""Plot Figure 2 or Figure 4 from stored powder-average data using paperfig."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import paperfig as pf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_FILE = DATA_DIR / "fig2_data.npz"
DEFAULT_OUT_PNG = DATA_DIR / "fig2.png"

EMBEDDINGS = [
    ("gaussian", "Gaussian"),
    ("sphere", "Sphere"),
    ("cube", "Cube"),
]
CHANNELS = [
    ("perp", r"SF $\perp$"),
    ("parallel", r"SF $\parallel$"),
    ("unpolarized", "Unpolarized"),
]
CHANNEL_COLORS = {
    "perp": "tab:red",
    "parallel": "tab:blue",
    "unpolarized": "black",
}
CONVERGENCE_CHANNEL_LABELS = {
    "perp": r"SF $\perp$",
    "parallel": r"SF $\parallel$",
    "unpolarized": "Unp.",
}
EMBEDDING_COLORS = {
    "gaussian": "tab:blue",
    "sphere": "tab:green",
    "cube": "tab:red",
}
CONVERGENCE_KEYS = {
    "gaussian": "gaussian_errors",
    "sphere": "sphere_errors",
    "cube": "cube_step_errors",
}
LEGEND_FONTSIZE = 10.0


def normalized(values: np.ndarray) -> np.ndarray:
    vmax = np.nanmax(values)
    return values / vmax if vmax > 0.0 else values


def style_map_axis(ax, row: int, col: int) -> None:
    if row != 2:
        ax.set_xticklabels([])
        ax.set_xlabel("")
    if col != 0:
        ax.set_yticklabels([])
        ax.set_ylabel("")
    ax.tick_params(direction="out", top=False, right=False)


def style_convergence_axis(ax, row: int) -> None:
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1e-1)
    ax.grid(True, which="both", alpha=0.24, linewidth=0.45)
    if row != 2:
        ax.set_xticklabels([])
        ax.set_xlabel("")
    ax.tick_params(direction="out", top=False, right=False)


def style_theta_axis(ax, col: int) -> None:
    ax.set_xlim(-np.pi, np.pi)
    ax.set_xticks([-np.pi, -np.pi / 2.0, 0.0, np.pi / 2.0, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    ax.set_xlabel(r"$\theta$")
    if col == 0:
        ax.set_ylabel(r"$I(\theta)/\mathrm{max}[I(\theta)]$")
    else:
        ax.set_yticklabels([])
        ax.set_ylabel("")
    ax.grid(True, alpha=0.24, linewidth=0.45)
    ax.tick_params(direction="out", top=False, right=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PNG)
    parser.add_argument("--title", default=None)
    parser.add_argument(
        "--dpi",
        type=int,
        default=900,
        help="Raster output resolution in dots per inch.",
    )
    parser.add_argument(
        "--panel-scale",
        type=float,
        default=0.80,
        help=(
            "Scale factor for the plot panels and colorbar length. Font sizes, "
            "line widths, margins, gaps, and label offsets remain unchanged."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.panel_scale <= 0.0:
        raise ValueError("--panel-scale must be positive")
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")

    data = np.load(args.data)
    sample_counts = data["sample_counts"]
    channel_names = [str(channel) for channel in data["channels"]]
    qy_values = data["qy_values"]
    qz_values = data["qz_values"]
    k0 = float(data["k0"])
    q1 = float(data["q1"])
    q2 = float(data["q2"])
    q_max = float(data["q_max"])
    max_samples = int(data["max_samples"])
    theta_values = data["theta_values"]
    title = args.title
    if title is None and "gamma_mode" in data:
        gamma_mode = str(data["gamma_mode"])
        if gamma_mode == "fixed":
            title = rf"Fixed transverse angle, $\gamma={float(data['gamma_value']):.1f}$"

    map_size = 4.10 * args.panel_scale
    left = 2.20
    theta_bottom = 1.30
    map_bottom = theta_bottom + map_size + 1.55
    col_gap = 0.60
    row_gap = 0.62
    conv_gap = 1.70

    row_y = [
        map_bottom + 2.0 * (map_size + row_gap),
        map_bottom + map_size + row_gap,
        map_bottom,
    ]
    col_x = [left + i * (map_size + col_gap) for i in range(3)]
    conv_x = col_x[-1] + map_size + conv_gap
    top_maps = row_y[0] + map_size
    colorbar_y = top_maps + 1.30
    fig_width = conv_x + map_size + 0.80
    fig_height = colorbar_y + 0.24 + 0.81
    fig = pf.create_paper_figure(
        width_cm=fig_width,
        height_cm=fig_height,
        use_latex=True,
    )
    panel_labels = list("abcdefghijklmno")

    for row, (embedding, embedding_label) in enumerate(EMBEDDINGS):
        for col, (channel, channel_label) in enumerate(CHANNELS):
            ylabel = (
                f"{embedding_label}\n" + r"$q_y$ (nm$^{-1}$)"
                if col == 0
                else ""
            )
            xlabel = r"$q_z$ (nm$^{-1}$)" if row == 2 else ""
            title = channel_label if row == 0 else None
            ax, _ = pf.plot2D_pcolormesh_panel_core(
                fig,
                qz_values,
                qy_values,
                normalized(data[f"{embedding}_{channel}_map"]),
                pos_cm=(col_x[col], row_y[row]),
                size_cm=(map_size, map_size),
                cmap="cividis",
                xlabel=xlabel,
                ylabel=ylabel,
                title=title,
                vmin=0.0,
                vmax=1.0,
                xlim=(-q_max, q_max),
                ylim=(-q_max, q_max),
                xticks=[-0.1, 0.0, 0.1],
                yticks=[-0.1, 0.0, 0.1],
                xticklabels=(None if row == 2 else []),
                yticklabels=(None if col == 0 else []),
                aspect="equal",
                grid=False,
                shading="auto",
            )
            if title is not None:
                ax.set_title(title, pad=5.0)
            ax.add_patch(
                plt.Circle((0.0, 0.0), k0, fill=False, color="w", linewidth=0.55)
            )
            ax.add_patch(
                plt.Circle(
                    (0.0, 0.0),
                    q1,
                    fill=False,
                    color="white",
                    linestyle="--",
                    linewidth=0.45,
                )
            )
            ax.add_patch(
                plt.Circle(
                    (0.0, 0.0),
                    q2,
                    fill=False,
                    color="white",
                    linestyle="--",
                    linewidth=0.45,
                )
            )
            style_map_axis(ax, row, col)
            label_index = row * (len(CHANNELS) + 1) + col
            pf.add_label_cm(
                fig,
                rf"(\textit{{{panel_labels[label_index]}}})",
                col_x[col] - 0.48,
                row_y[row] + map_size + 0.02,
                weight="normal",
            )

    for row, (embedding, embedding_label) in enumerate(EMBEDDINGS):
        errors = data[CONVERGENCE_KEYS[embedding]]
        datasets = []
        for channel, channel_label in CHANNELS:
            channel_index = channel_names.index(channel)
            y = errors[:, channel_index]
            valid = np.isfinite(y) & (y > 0.0)
            datasets.append(
                {
                    "x": sample_counts[valid],
                    "y": y[valid],
                    "plottype": "line",
                    "color": CHANNEL_COLORS[channel],
                    "marker": "",
                    "linewidth": 0.85,
                    "label": CONVERGENCE_CHANNEL_LABELS[channel],
                }
            )
        ax = pf.plotGeneral1D_panel_core(
            fig,
            datasets,
            pos_cm=(conv_x, row_y[row]),
            size_cm=(map_size, map_size),
            xlabel=(r"number of orientations $N$" if row == 2 else ""),
            ylabel=r"2D rel. RMS error",
            title=(
                r"$\Delta_{N,N-100}$"
                if embedding == "cube"
                else r"$\Delta_{N,\mathrm{exact}}$"
            ),
            xlim=(0.0, max_samples),
            xticks=[0, 2000, 4000],
        )
        ax.set_title(
            r"$\Delta_{N,N-100}$"
            if embedding == "cube"
            else r"$\Delta_{N,\mathrm{exact}}$",
            pad=5.0,
        )
        style_convergence_axis(ax, row)
        legend = ax.get_legend()
        if legend is not None:
            if row == len(EMBEDDINGS) - 1:
                legend.remove()
                ax.legend(
                    loc="upper right",
                    frameon=False,
                    fontsize=LEGEND_FONTSIZE,
                    handlelength=1.8,
                    handletextpad=0.45,
                    borderaxespad=0.30,
                    labelspacing=0.35,
                )
            else:
                legend.remove()
        label_index = row * (len(CHANNELS) + 1) + len(CHANNELS)
        pf.add_label_cm(
            fig,
            rf"(\textit{{{panel_labels[label_index]}}})",
            conv_x - 1.42,
            row_y[row] + map_size + 0.02,
            weight="normal",
        )
    for col, (channel, channel_label) in enumerate(CHANNELS):
        datasets = []
        for embedding, embedding_label in EMBEDDINGS:
            datasets.append(
                {
                    "x": theta_values,
                    "y": normalized(data[f"{embedding}_{channel}_final"]),
                    "plottype": "line",
                    "color": EMBEDDING_COLORS[embedding],
                    "marker": "",
                    "linewidth": 0.85,
                    "label": embedding_label,
                }
            )
        reference = normalized(data[f"gaussian_{channel}_reference"])
        datasets.append(
            {
                "x": theta_values,
                "y": reference,
                "plottype": "line",
                "color": "black",
                "linestyle": "--",
                "marker": "",
                "linewidth": 0.75,
                "label": "Ana. Ref.",
            }
        )
        ax = pf.plotGeneral1D_panel_core(
            fig,
            datasets,
            pos_cm=(col_x[col], theta_bottom),
            size_cm=(map_size, map_size),
            xlabel=r"$\theta$",
            ylabel=(r"$I(\theta)/\mathrm{max}[I(\theta)]$" if col == 0 else ""),
            xlim=(-np.pi, np.pi),
            ylim=(0.48, 1.02),
            xticks=[-np.pi, -np.pi / 2.0, 0.0, np.pi / 2.0, np.pi],
            yticks=[0.5, 0.75, 1.0],
            xticklabels=[r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"],
        )
        style_theta_axis(ax, col)
        legend = ax.get_legend()
        if legend is not None:
            if col == len(CHANNELS) - 1:
                legend.remove()
                ax.legend(
                    loc="lower right",
                    frameon=False,
                    fontsize=LEGEND_FONTSIZE,
                    handlelength=1.8,
                    handletextpad=0.45,
                    borderaxespad=0.30,
                    labelspacing=0.35,
                )
            else:
                legend.remove()
        pf.add_label_cm(
            fig,
            rf"(\textit{{{panel_labels[12 + col]}}})",
            col_x[col] - 0.48,
            theta_bottom + map_size + 0.18,
            weight="normal",
        )

    colorbar = pf.add_colorbar_cm(
        fig,
        pos_cm=(left + 1.20, colorbar_y),
        size_cm=(10.8 * args.panel_scale, 0.24),
        vmin=0.0,
        vmax=1.0,
        cmap="cividis",
        clabel=r"$(d\Sigma/d\Omega)/\mathrm{max}[d\Sigma/d\Omega]$",
        ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        orientation="horizontal",
    )
    colorbar.ax.xaxis.set_label_position("top")
    colorbar.ax.xaxis.labelpad = 5.0

    if title:
        pf.add_label_cm(fig, title, conv_x, fig_height - 0.65, fontsize=7.5)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi)
    plt.close(fig)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
