"""Generate Figure 4 data: sampling alpha and beta with the transverse angle fixed at gamma=0.

The default output is data/fig4_data.npz. Numerical and model parameters
can be overridden through the options shown by --help.
"""

from pathlib import Path

from src.model.powder_average import generate_data, parse_args


DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "fig4_data.npz"


def main(argv=None) -> None:
    args = parse_args(description=__doc__, default_output=DEFAULT_OUTPUT, argv=argv)
    args.gamma_mode = "fixed"
    args.gamma_value = 0.0
    generate_data(args)


if __name__ == "__main__":
    main()
