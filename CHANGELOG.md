<!-- markdownlint-disable MD024 -->
# Changelog

All notable changes to this project will be documented in this file. Format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Generic `MFDBResult` dataclass shared between NumPy and JAX backends.
- Common-oscillator simulation (`generate_common_oscillator_signals`,
  `common_oscillator_coherence`) with a clean analytic coherence peak at a
  user-chosen frequency. Recommended figure parameters use a moderate AR(2)
  pole radius (`r = 0.85`) and a low private-noise standard deviation
  (`sigma_eps = 0.5`); peaks sharper than that produce multitaper leakage
  that biases the bootstrap CIs.
- Multitaper jackknife baseline (`mfdb.jackknife.jackknife_spectrum`) for
  comparison against MFDB CIs in the AR(6) replication.
- Zero-power guards in `_coherence_from_csm` (denominator floor + clip to
  `[0, 1]`) for both NumPy and JAX implementations.
- Tests covering CSM Hermitian/PSD properties, fractional-power round-trip,
  whitened-residual identity covariance, JAX-NumPy parity, jackknife
  width-vs-taper-count monotonicity, and shape-vs-truth verification on the
  VAR(1) and common-oscillator analytic spectra.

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
