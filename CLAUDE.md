# Repository conventions for Claude Code

## What this repo is

A short methods-paper repo for the **bivariate Multitaper Frequency-Domain
Bootstrap** for spectral coherence — a generalization of Kim, Ba & Brown
(2018) to two simultaneously recorded signals. The Python implementation
lives in [src/mfdb/](src/mfdb/); the manuscript is in
[paper/main.tex](paper/main.tex). The mathematical derivation is in
[context/derivation.md](context/derivation.md); the source paper is in
[context/nihms-1061653.pdf](context/nihms-1061653.pdf).

## Environment

- **uv** managed (Python 3.12 pinned via `.python-version`).
- Sync with `uv sync --all-extras` (installs the optional `jax` extra and the
  `dev` group: pytest, ruff, ty, pre-commit).
- Always invoke tools through `uv run …` so the project venv is used.

## Code conventions

- **Naming**: PEP 8. Verb-first function names (`compute_`, `estimate_`, …).
  Math-style indices (`m`, `j`) are reserved for inner-loop quantities that
  mirror equations in the paper.
- **Types**: every public function annotated; `numpy.typing.NDArray[np.…]`
  for NumPy arrays, `jax.Array` for JAX. Dataclasses are `frozen` and
  `slots`.
- **Docstrings**: NumPy style with `Parameters / Returns / Raises / Notes /
  References` sections; document array shapes in the description.
- **No global mutable state.** `pathlib.Path` over `os.path`. `logging` over
  `print` in library code (scripts may print).
- **Random**: `np.random.Generator` only (never legacy `np.random.seed`).
  JAX side uses `jax.random.PRNGKey`.

## Commands

```bash
uv sync --all-extras                     # set up environment
uv run pytest                            # run tests
uv run pytest -m "not slow"              # quick subset (skips coverage sweeps)
uv run ty check src                      # type check
uvx ruff@latest check src tests scripts  # lint
uvx ruff@latest format src tests scripts # format
uv run python scripts/generate_all_figures.py   # regenerate paper figures
make -C paper pdf supplement             # build PDF (needs latexmk)
```

## Layout

- [src/mfdb/core.py](src/mfdb/core.py) — NumPy implementation (eigencoefficients,
  CSM, fractional power, whitening, bootstrap, high-level `mfdb_spectrum` /
  `mfdb_coherence`).
- [src/mfdb/jackknife.py](src/mfdb/jackknife.py) — multitaper jackknife
  baseline (Thomson & Chave 1991, log-spectrum form).
- [src/mfdb/jax_backend.py](src/mfdb/jax_backend.py) — JAX mirror; gated on
  `mfdb[jax]`.
- [src/mfdb/simulation.py](src/mfdb/simulation.py) — AR(p) and VAR(1)
  generators plus analytic spectra and coherence.
- [src/mfdb/plotting.py](src/mfdb/plotting.py) — IEEE-style matplotlib
  helpers; Okabe-Ito palette.
- [tests/](tests/) — `test_core.py`, `test_simulation.py`, `test_jackknife.py`,
  `test_jax_parity.py`. JAX parity enables `jax_enable_x64`.
- [scripts/generate_figure01.py](scripts/generate_figure01.py) — main paper
  Fig. 1 (VAR(1) coherence with coverage inset).
- [scripts/generate_figureS1.py](scripts/generate_figureS1.py) — supplement
  S1 (AR(6) replication of source-paper Fig. 1, with jackknife comparison).
- [scripts/generate_figureS2.py](scripts/generate_figureS2.py) — supplement
  S2 (coverage heatmap over `(n_time, NW)`).

## Conventions specific to this repo

- The CSM convention is the standard one:
  $S_{ij}(f) = (1/M) \sum_m J_m^i(f)\, J_m^j(f)^{*}$. Note this differs from
  the conjugate-flip in [context/derivation.md](context/derivation.md);
  coherence is invariant either way, but the canonical form is used here.
- Eigencoefficients always have shape `(n_signals, n_tapers, n_frequencies)` even
  for univariate inputs (the leading axis is `1`).
- Bootstrap eigencoefficients have shape
  `(n_iterations, n_frequencies, n_tapers, n_signals)`.
- Figure scripts are self-contained: deterministic seed at top, `apply_paper_style()`,
  output to `paper/figures/figureNN.{pdf,png}`.
- `int_eigenvalue_floor = 1e-12` is the eigenvalue clamp for matrix root
  stability; do not change without rerunning the coverage sweep.

## What not to change without discussion

- The CSM math convention (see above).
- The default `time_half_bandwidth = 4.0` (matches source paper).
- The naming of `MFDBResult` fields (used by figure scripts and tests).

## Open follow-ups

- Real-data application figure (Fig. 2 of the paper) — dataset to be selected.
- Empirical coverage in the simulation studies is mildly anti-conservative at
  low time-half-bandwidth (~0.86 at NW=3, ~0.92 at NW=8). Worth investigating
  whether the under-coverage stems from the residual standardization step or
  from a bias in the matrix-square-root whitening.

## Authors and metadata

Authors: **Eric L. Denovellis** (UCSF / HHMI / Kavli Institute,
ORCID 0000-0003-4606-087X) and **Emily P. Stephen** (Boston University,
ORCID 0000-0003-1978-9622). See [CITATION.cff](CITATION.cff) for the
full machine-readable citation metadata.
