<!-- markdownlint-disable MD024 -->
# Changelog

All notable changes to this project will be documented in this file. Format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Phase-corrected bootstrap CI** for magnitude-squared coherence: projects each
  bootstrap cross-spectrum onto the direction of the point estimate before computing
  a signed coherence, eliminating the positive bias at near-null coherence.
  Enabled via `mfdb_coherence(..., phase_correction=True)` (default `False` to
  preserve existing behaviour).
- **`mfdb_coherency`** (`CoherencyResult`) — bootstrap CI on the complex coherency
  (preserving phase), with a circular `phase_confidence_band` helper.
- **`mfdb_cross_spectrum`** (`CrossSpectrumResult`) — bootstrap confidence ellipse
  on the complex cross-spectrum `S_xy(f)` via `cross_spectrum_confidence_ellipse`.
- **`jackknife_coherence`** — delete-one-taper jackknife CI for magnitude-squared
  coherence (Fisher-z transform on the coherence magnitude; requires ≥ 3 tapers).
- **`fisher_z_coherence`** — asymptotic closed-form Fisher-z CI; no resampling,
  useful as a fast baseline.
- **`coherence_null_threshold`** and **`fisher_z_coherence_interval`** in the new
  `mfdb.coherence_baselines` module — classical reference formulas for benchmarking.
- Figure 1 redesigned: three "before correction" and three "after correction"
  bootstrap coherence distribution panels flank the complex cross-spectrum row;
  zoom insets show near-zero null-band behaviour. Figure data is cached to
  `paper/data/figure01_data.npz` so design iteration does not require rerunning
  the coverage simulation.
- Generic `MFDBResult` dataclass shared between NumPy and JAX backends.
- **Three-rhythm bivariate simulation** (`generate_three_rhythm_bivariate`,
  `three_rhythm_marginal_spectrum`, `three_rhythm_coherence`,
  `factor_ar_polynomial`, `tune_band_variances`) that factors the
  Kim-Ba-Brown AR(6) polynomial into three AR(2) rhythms and drives each
  with bivariate Gaussian innovations of band-specific cross-correlation,
  giving frequency-dependent coherence (weak / independent / strong
  across the three peaks). Per-band variances are tuned by non-negative
  least squares so the marginal spectrum matches the AR(6) spectrum at
  each peak within ~2%. Used in Fig. 1 and Fig. S2; verified via the new
  Fig. S3.
- Common-oscillator simulation (`generate_common_oscillator_signals`,
  `common_oscillator_coherence`) retained alongside the three-rhythm sim
  for users who want a single-frequency coherence peak.
- Multitaper jackknife baseline (`mfdb.jackknife.jackknife_spectrum`) for
  comparison against MFDB CIs in the AR(6) replication.
- Zero-power guards in `_coherence_from_csm` (denominator floor + clip to
  `[0, 1]`) for both NumPy and JAX implementations.
- Input validation for `alpha` and `n_iterations` in `mfdb_spectrum`,
  `mfdb_coherence`, and `jackknife_spectrum`.
- Tests covering CSM Hermitian/PSD properties, fractional-power
  round-trip, whitened-residual identity covariance, JAX-NumPy parity,
  jackknife width-vs-taper-count monotonicity, and the new three-rhythm
  factorisation, variance tuning, analytic-vs-empirical match for both
  spectrum and coherence at the AR(2) peaks.

### Changed

- Fig. 1 (main paper) now uses the three-rhythm bivariate simulation in
  place of the common-oscillator simulation. Fig. S2 (coverage sweep)
  similarly. Common-oscillator code stays in the package but is no
  longer used in the paper.

## [0.1.0] - 2026-05-09

### Added

- Initial release with NumPy MFDB pipeline (`multitaper_eigenspectra`,
  `cross_spectral_matrix`, `matrix_fractional_power`, `whiten_eigenspectra`,
  `standardize_residuals`, `bootstrap_eigenspectra`) plus high-level
  `mfdb_spectrum` and `mfdb_coherence`.
- Optional JAX backend (`mfdb.jax_backend`).
- Synthetic data generators: AR(p), VAR(1), and theoretical spectra for both.
- IEEE-style plotting helpers and an Okabe-Ito palette.
- Figure-generation scripts for the paper and supplement.
- IEEEtran two-column LaTeX manuscript scaffold.
- CI: ruff lint+format, ty type checking, pytest matrix on Python 3.11/3.12.
