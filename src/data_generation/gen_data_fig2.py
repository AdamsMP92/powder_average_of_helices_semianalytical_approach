"""Generate Figure 2 data: full sampling of all three Euler angles.

The default output is data/fig2_data.npz. Numerical and model parameters
can be overridden through the options shown by --help.
"""

from pathlib import Path

from src.model.powder_average import generate_data, parse_args


DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "fig2_data.npz"


def main(argv=None) -> None:
    args = parse_args(description=__doc__, default_output=DEFAULT_OUTPUT, argv=argv)
    args.gamma_mode = "sampled"
    args.gamma_value = 0.0
    generate_data(args)


if __name__ == "__main__":
    main()
