# Semianalytical helix-SANS data generation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25014320.svg)](https://doi.org/10.5281/zenodo.25014320)

Code for the semianalytical results in *Powder-averaged spin-flip SANS from
helical magnetic structures*: Figures 2, 4, and 5. This folder contains the
source code, environment definition, and generated NPZ data, PNG figures,
and CSV exports in `data.zip`. The separate NuMagSANS calculations for the longitudinal
helix landscapes (Figures 3 and 6) are not part of this package.

## Folder layout

```text
powder_average_of_helices_semianalytical_approach/
    src/
        model/             Analytical formulas, Fourier amplitudes and orientation averages
        data_generation/   Generate or export numerical data
        plotting/          Read stored data and render figures
    data.zip               Archived NPZ files, PNGs, and CSV exports
    pixi.toml
    pixi.lock
    README.md
```

Run the entry points through the Pixi tasks below, or with
`pixi run python -m src.data_generation.gen_data_fig2` from the project folder.
Default input and output paths point to the top-level `data/` folder.
Explicit relative command-line paths are relative to the caller's working
directory; Pixi tasks run from the project folder.

## Included data

Extract the archive from the repository root:

```sh
unzip data.zip
```

This restores `data/`, containing the three NPZ datasets, three 900-dpi PNG
figures, and the Figure 2/4 CSV export with previews and checksums.
The extracted `data/` directory is ignored by Git.

## Environment and execution

To regenerate the data and figures from source, run the following commands
from this folder, with Pixi installed:

```sh
pixi install --locked
pixi run data-fig2
pixi run data-fig4
pixi run data-fig5
pixi run fig2
pixi run fig4
pixi run fig5
pixi run export-csv
```

The data-generation entry points are:

| Figure | Pixi command | Python entry point | Output |
| --- | --- | --- | --- |
| 2: full three-angle average | `pixi run data-fig2` | `src/data_generation/gen_data_fig2.py` | `data/fig2_data.npz` |
| 4: transverse angle fixed at gamma=0 | `pixi run data-fig4` | `src/data_generation/gen_data_fig4.py` | `data/fig4_data.npz` |
| 5: fixed-cube size/sample sweep | `pixi run data-fig5` | `src/data_generation/gen_data_fig5.py` | `data/fig5_data.npz` |

Use `pixi run python -m src.data_generation.gen_data_fig4 --help` to see
its numerical options. The scripts use the manuscript parameters by default.
`pixi run data` runs all three generation tasks sequentially. Run one generation
task at a time; OpenBLAS and OpenMP are limited to one thread. The lock file
targets macOS Apple Silicon (`osx-arm64`).

Rendering Figures 2 and 4 requires LaTeX and `dvipng`; Figure 5 uses Matplotlib
mathtext. The plotting tasks use a panel scale of 0.75 and save PNGs at 900 dpi.

## Scripts and outputs

| Script/module | Purpose | Output |
| --- | --- | --- |
| `src/model/analytics.py` | Gaussian J and F, spherical K0/K2 and F, prefactors and analytical channel cross sections | Imported reference functions |
| `src/model/helix_sans.py` | Fourier amplitudes, projection and magnetic cross sections | Imported model functions |
| `src/model/powder_average.py` | Numerical orientation averaging, reference comparisons and fixed-cube size/sample sweep | Shared calculation functions |
| `src/plotting/plot_figs_2_and_4.py` | Plot stored Figure 2 or Figure 4 arrays | `data/fig2.png`, `data/fig4.png` |
| `src/plotting/plot_fig5.py` | Plot stored Figure 5 arrays; never calculates missing data | `data/fig5.png` |
| `src/data_generation/export_fig2_fig4_csv.py` | Export Figure 2 and Figure 4 arrays | `data/fig2_fig4_csv_data/` |

Generation for Figures 2 and 4 replaces existing output files. Figure 5
generation skips an existing output file; use a different `--output` path to
calculate another sweep. Plotting requires the stored NPZ files. The CSV
exporter includes available PNG previews and writes checksums.

## Final numerical settings

Figures 2 and 4 use the same scrambled Sobol sequence (seed 7), with
`R(alpha,beta,gamma) = Rz(alpha) Ry(beta) Rz(gamma)`. Figure 2 samples all
three Euler angles; Figure 4 fixes `gamma=0`. Both use 5000 orientations,
convergence batches of 100, a 301 x 301 Cartesian detector grid over
`[-0.15,0.15] nm^-1`, 181 angular points, 96 radial points, and spherical
quadrature order 256. The physical parameters are:

- Helical period `L_D = 70 nm`, `k0 = 2*pi/L_D`.
- Sphere radius `R = 0.75 L_D = 52.5 nm`.
- Equal effective volumes: `4*pi*R^3/3 = (2*pi)^(3/2)*sigma^3 = (2*a)^3`.
- Gaussian width `sigma = 33.76231667151481 nm`.
- Cube half-width `a = 42.31478879293232 nm`.
- Angular-profile interval `q1 = 0.05273626437233557 nm^-1` to
  `q2 = 0.12678331583279545 nm^-1`, obtained from `k0 +/- 1.25/sigma`.

Figure 5 uses `L_D = 70 nm`, cube half-widths
`a/L_D = [0.75,1.5,2.5,3.5]`, sample counts `[100,5000]`, seed 7, and the same
301 x 301 detector grid. For the cube in all three figures, the envelope
remains fixed and only the helix frame is rotated.

The NPZ files contain the actual computed intensity maps, angular profiles,
reference arrays, convergence metrics and stored parameters. In the CSV export,
maps are flattened in C order (ascending q_y rows, ascending q_z columns), maps and
angular profiles are normalized independently by their maxima, and values
outside the detector disk are NaN. The first cube convergence value is also
NaN because there is no preceding batch.

## paperfig

Pixi installs `paperfig` from <https://github.com/AdamsMP92/paperfig>.
The resolved commit and dependency versions are recorded in `pixi.lock`.
