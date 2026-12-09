"""Generate Figure 5 data for the fixed-cube size/orientation-count sweep."""

import argparse
from pathlib import Path

import numpy as np

from src.model.powder_average import cube_size_sweep


DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "fig5_data.npz"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--LD", type=float, default=70.0)
    parser.add_argument("--sample-counts", type=int, nargs=2, default=[100, 5000])
    parser.add_argument("--half-widths-over-LD", type=float, nargs=4,
                        default=[0.75, 1.5, 2.5, 3.5])
    parser.add_argument("--map-count", type=int, default=301)
    parser.add_argument("--q-max", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    if args.output.exists():
        print(f"Data already exist: {args.output}; no calculation started.")
        return
    data = cube_size_sweep(LD=args.LD, sample_counts=args.sample_counts,
                           half_widths_over_LD=args.half_widths_over_LD,
                           q_max=args.q_max, map_count=args.map_count, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
