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

A common-oscillator example with a clean coherence peak at a chosen
frequency, ground truth in closed form:

```python
from mfdb import mfdb_coherence
from mfdb.simulation import (
    generate_common_oscillator_signals,
    common_oscillator_coherence,
)

fs = 200.0     # sampling rate (Hz)
f0 = 30.0      # peak coherence frequency (Hz)

x, y = generate_common_oscillator_signals(
    n_time=4096, fs=fs, frequency=f0, rng=42
)
result = mfdb_coherence(x, y, fs=fs, n_iterations=500, rng=42)
truth = common_oscillator_coherence(result.frequencies, fs=fs, frequency=f0)

i = result.frequencies.searchsorted(f0)
print(f"truth at f0:    {truth[i]:.3f}")
print(f"MFDB estimate:  {result.point_estimate[i]:.3f}")
print(f"95% MFDB CI:    [{result.ci_lower[i]:.3f}, {result.ci_upper[i]:.3f}]")
```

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
uv run python scripts/generate_all_figures.py    # ~5 min for the coverage sweep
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
