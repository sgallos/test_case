# mfdb

Multitaper Frequency-Domain Bootstrap (MFDB) for spectral coherence.

A bivariate extension of the univariate MFDB procedure of Kim, Ba, and Brown
(2018, *IEEE Signal Process. Lett.*, [doi:10.1109/lsp.2018.2876606][doi]) for
constructing bootstrap confidence intervals on magnitude-squared coherence
between two stationary signals. Pure-NumPy implementation with an optional
JAX backend; companion code for a short methods paper in [paper/](paper/).

[doi]: https://doi.org/10.1109/lsp.2018.2876606

## Install

The project is managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                  # core + dev (numpy, scipy, matplotlib, pytest, ruff, ty)
uv sync --all-extras     # also install the optional JAX backend
```

`pyproject.toml` pins `requires-python = ">=3.11"`; the project is developed and
tested against Python 3.12.

## Quickstart

A three-rhythm bivariate example: factor the Kim-Ba-Brown AR(6) into three
AR(2) rhythms and drive each with band-specific bivariate noise. The
coherence is weak at the lowest frequency (`rho=0.30`), zero at the middle
(independent rhythms), and strong at the highest (`rho=0.95`).

```python
import numpy as np
from mfdb import mfdb_coherence
from mfdb.simulation import (
    generate_three_rhythm_bivariate,
    three_rhythm_coherence,
    factor_ar_polynomial,
    KIM_BA_BROWN_AR6_COEFFICIENTS,
)

fs = 1.0
band_correlations = (0.30, 0.0, 0.95)
x, y = generate_three_rhythm_bivariate(
    n_time=4096, fs=fs, band_correlations=band_correlations, rng=42
)
result = mfdb_coherence(x, y, fs=fs, n_iterations=500, rng=42)
truth = three_rhythm_coherence(
    KIM_BA_BROWN_AR6_COEFFICIENTS, result.frequencies,
    np.asarray(band_correlations), fs=fs,
)

bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
peak_freqs = bands[:, 1] / (2.0 * np.pi)
for f0, rho in zip(peak_freqs, band_correlations):
    i = int(np.argmin(np.abs(result.frequencies - f0)))
    print(
        f"f={f0:.3f}: truth={truth[i]:.3f} (rho^2={rho**2:.3f}) "
        f"MFDB={result.point_estimate[i]:.3f} "
        f"95% CI=[{result.ci_lower[i]:.3f}, {result.ci_upper[i]:.3f}]"
    )
```

For a single-peak common-oscillator alternative, see
`mfdb.simulation.generate_common_oscillator_signals`.

## Public API

```python
from mfdb import (
    MFDBResult,                    # frozen dataclass: frequencies, point_estimate, CIs
    mfdb_coherence,                # bivariate magnitude-squared coherence + CI
    mfdb_spectrum,                 # univariate spectrum + CI
    multitaper_eigenspectra,       # tapered Fourier transforms via DPSS
    cross_spectral_matrix,         # CSM from eigenspectra
    matrix_fractional_power,       # Hermitian matrix root via eigendecomposition
    whiten_eigenspectra,           # apply S^{-1/2}
    standardize_residuals,         # zero-mean unit-variance pooling
    bootstrap_eigenspectra,        # resample + recolour
    jackknife_spectrum,            # multitaper jackknife on log-spectrum (baseline)
)
from mfdb import jax_backend       # optional JAX mirror, requires `mfdb[jax]`
from mfdb import simulation        # AR(p), VAR(1), and theoretical spectra
from mfdb import plotting          # IEEE-style matplotlib helpers
```

## Repository layout

```text
src/mfdb/        Library source
tests/           pytest suite
scripts/         Figure-generation scripts
paper/           IEEEtran two-column LaTeX manuscript and supplement
context/         Source paper PDF and derivation notes
```

## Reproduce the paper

```bash
uv sync --all-extras
uv run python scripts/generate_all_figures.py    # ~15 min; coverage scripts dominate
uv run python scripts/run_coherence_benchmark.py # writes paper/results/coherence_benchmark.{csv,md}
cd paper && make pdf supplement                  # requires latexmk
```

## Tests and tooling

```bash
uv run pytest                         # all tests
uv run pytest -m "not slow"           # skip the long sweeps
uv run ty check src                   # static type check
uvx ruff@latest check src tests scripts
uvx ruff@latest format --check src tests scripts
```

## License

MIT. See [LICENSE](LICENSE).

## Citation

If you use this code in published work, please cite the source paper:

```bibtex
@article{kim2018mfdb,
  author  = {Kim, Seong-Eun and Ba, Demba and Brown, Emery N.},
  title   = {A Multitaper Frequency-Domain Bootstrap Method},
  journal = {IEEE Signal Processing Letters},
  volume  = {25},
  number  = {12},
  pages   = {1805--1809},
  year    = {2018},
  doi     = {10.1109/lsp.2018.2876606}
}
```
