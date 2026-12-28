# Bandwidth optimization of explicit multi-moment schemes

Reference implementation for the MethodsX article "Step-by-step bandwidth
optimization of explicit multi-moment schemes" (A. Hokpunna, in preparation).

## Quick start

    pip install -r requirements.txt
    python design_stencil.py --m 2 --n 2 --order 2 --eps 0.01

## Files

| File | Purpose |
|---|---|
| `mmband/stencils.py` | order conditions, exact elimination, standard MMEX stencils |
| `mmband/lp.py` | linear program with checked dual residual |
| `mmband/extrema.py` | exact stationary equation, root isolation, validation |
| `mmband/optimizer.py` | fixed-band program (Algorithm 1), bisection and second pass (Algorithm 2) |
| `mmband/solver.py` | periodic 1D convection-diffusion solver, RK4 |
| `design_stencil.py` | design one stencil |
| `reproduce_tables.py` | design all 48 stencils again and compare with the published ones |
| `verify_tables.py` | check the published stencils without the optimizer |
| `gaussian_test.py` | moving, spreading Gaussian |
| `cost_comparison.py` | operations needed to reach a target error in the Gaussian test |
| `additional_checks.py` | rejected bands, sensitivity to the initial points, group velocity, decay rate |
| `make_figures.py` | figures of the article (Figure 2, made with pgfplots, is included as a file) |
| `data/coefficients.csv` | exact fractions of all 48 stencils |
| `data/additional_checks.csv`, `cost_comparison.csv`, ... | stored results of the scripts above |
| `tests/` | `python -m unittest discover -s tests -t .` |

`reproduce_tables.py`, `verify_tables.py`, `gaussian_test.py` and `additional_checks.py`
take about one minute each on four cores. These scripts and `cost_comparison.py`
overwrite the stored results in `data/`; `make_figures.py` overwrites `figures/`.
Copy the folders first if you want to compare. Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and
mpmath 1.4.

## Coefficient file

One row per coefficient: support `m`, `n`, order, tolerance `eps`, accepted band
`band_pi` (kh/pi), name, exact fraction, 15-digit decimal. Use the fractions:
rounded decimals do not satisfy the order conditions exactly.

## Licence

[PolyForm Noncommercial License 1.0.0](LICENSE.md): free for research, teaching and
other noncommercial use. For commercial use, please contact the author.
