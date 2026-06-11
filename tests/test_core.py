"""Tests for the NumPy MFDB core module."""

from __future__ import annotations

import numpy as np
import pytest

from mfdb.core import (
    MFDBResult,
    bootstrap_eigencoefficients,
    cross_spectral_matrix,
    matrix_fractional_power,
    mfdb_coherence,
    mfdb_spectrum,
    multitaper_eigencoefficients,
    standardize_residuals,
    whiten_eigencoefficients,
)


class TestMultitaperEigenspectra:
    def test_shape_1d_input(self, ar6_signal: np.ndarray) -> None:
        freqs, eigencoeffs = multitaper_eigencoefficients(ar6_signal, fs=1.0)
        assert freqs.shape == (513,)
        assert eigencoeffs.shape == (1, 7, 513)

    def test_shape_2d_input(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        signals = np.stack([x, y], axis=0)
        _, eigencoeffs = multitaper_eigencoefficients(signals, fs=1.0)
        assert eigencoeffs.shape == (2, 7, 1025)

    def test_default_n_tapers(self, ar6_signal: np.ndarray) -> None:
        _, eigencoeffs = multitaper_eigencoefficients(ar6_signal, fs=1.0, time_half_bandwidth=4.0)
        assert eigencoeffs.shape[1] == 7  # 2*4 - 1

    def test_custom_n_tapers(self, ar6_signal: np.ndarray) -> None:
        _, eigencoeffs = multitaper_eigencoefficients(ar6_signal, fs=1.0, n_tapers=4)
        assert eigencoeffs.shape[1] == 4

    def test_rejects_3d_input(self) -> None:
        with pytest.raises(ValueError, match="must be 1-D or 2-D"):
            multitaper_eigencoefficients(np.zeros((2, 3, 4)), fs=1.0)

    def test_rejects_too_many_tapers(self, ar6_signal: np.ndarray) -> None:
        with pytest.raises(ValueError, match="strictly less than"):
            multitaper_eigencoefficients(ar6_signal, fs=1.0, time_half_bandwidth=4.0, n_tapers=8)

    def test_frequency_grid_matches_rfft(self, ar6_signal: np.ndarray) -> None:
        freqs, _ = multitaper_eigencoefficients(ar6_signal, fs=200.0)
        np.testing.assert_allclose(freqs, np.fft.rfftfreq(1024, d=1 / 200.0))


class TestCrossSpectralMatrix:
    def test_hermitian(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        _, eigencoeffs = multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
        csm = cross_spectral_matrix(eigencoeffs)
        np.testing.assert_allclose(csm, np.conj(np.swapaxes(csm, -1, -2)), atol=1e-10)

    def test_diagonal_is_real_nonnegative(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        _, eigencoeffs = multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
        csm = cross_spectral_matrix(eigencoeffs)
        diag = np.diagonal(csm, axis1=-2, axis2=-1)
        assert np.all(np.imag(diag) == 0) or np.allclose(np.imag(diag), 0, atol=1e-12)
        assert np.all(np.real(diag) >= 0)

    def test_positive_semidefinite(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        _, eigencoeffs = multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
        csm = cross_spectral_matrix(eigencoeffs)
        eigvals = np.linalg.eigvalsh(csm)
        # Allow a small negative tolerance from numerical roundoff.
        assert eigvals.min() > -1e-10


class TestMatrixFractionalPower:
    def test_sqrt_squared_equals_input(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        _, eigencoeffs = multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
        csm = cross_spectral_matrix(eigencoeffs)
        sqrt = matrix_fractional_power(csm, 0.5)
        np.testing.assert_allclose(sqrt @ sqrt, csm, atol=1e-8)

    def test_inv_sqrt_whitens(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        _, eigencoeffs = multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
        csm = cross_spectral_matrix(eigencoeffs)
        inv_sqrt = matrix_fractional_power(csm, -0.5)
        identity = inv_sqrt @ csm @ inv_sqrt
        # Use deviation form so broadcasting (n_freq, 2, 2) vs (2, 2) works.
        np.testing.assert_allclose(identity - np.eye(2), 0, atol=1e-8)

    def test_singular_input_does_not_blow_up(self) -> None:
        # A singular Hermitian matrix; eigenvalue floor should keep result finite.
        sing = np.array([[[1.0, 1.0], [1.0, 1.0]]], dtype=complex)
        result = matrix_fractional_power(sing, -0.5)
        assert np.all(np.isfinite(result))


class TestWhitenAndStandardize:
    def test_whiten_residuals_have_identity_pooled_covariance(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        _, eigencoeffs = multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
        csm = cross_spectral_matrix(eigencoeffs)
        inv_sqrt = matrix_fractional_power(csm, -0.5)
        residuals = whiten_eigencoefficients(eigencoeffs, inv_sqrt)
        n_tapers = residuals.shape[1]
        # Per-frequency residual covariance: should equal I exactly (algebraic
        # identity, since residuals = S^{-1/2} J and CSM = (1/M) sum J J^H).
        outer = np.einsum("ftn,ftm->fnm", residuals, np.conj(residuals)) / n_tapers
        np.testing.assert_allclose(outer - np.eye(2), 0, atol=1e-8)

    def test_standardize_pooled_mean_zero_unit_std(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        _, eigencoeffs = multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
        csm = cross_spectral_matrix(eigencoeffs)
        inv_sqrt = matrix_fractional_power(csm, -0.5)
        residuals = whiten_eigencoefficients(eigencoeffs, inv_sqrt)
        std_res = standardize_residuals(residuals)
        # Pooled mean and (complex) std should be exactly 0 and 1 by
        # construction: standardize_residuals divides by np.std(residuals, ...)
        # which is the complex standard deviation sqrt(mean(|z - mean|^2)).
        np.testing.assert_allclose(std_res.mean(axis=(0, 1)), 0, atol=1e-10)
        np.testing.assert_allclose(np.std(std_res, axis=(0, 1)), 1, atol=1e-10)


class TestBootstrapEigenspectra:
    def test_shape(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        _, eigencoeffs = multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
        csm = cross_spectral_matrix(eigencoeffs)
        inv_sqrt = matrix_fractional_power(csm, -0.5)
        sqrt = matrix_fractional_power(csm, 0.5)
        residuals = whiten_eigencoefficients(eigencoeffs, inv_sqrt)
        std_res = standardize_residuals(residuals)
        rng = np.random.default_rng(0)
        boot = bootstrap_eigencoefficients(rng, std_res, sqrt, n_iterations=50)
        assert boot.shape == (50, eigencoeffs.shape[2], eigencoeffs.shape[1], 2)

    def test_seed_determinism(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        _, eigencoeffs = multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
        csm = cross_spectral_matrix(eigencoeffs)
        inv_sqrt = matrix_fractional_power(csm, -0.5)
        sqrt = matrix_fractional_power(csm, 0.5)
        residuals = whiten_eigencoefficients(eigencoeffs, inv_sqrt)
        std_res = standardize_residuals(residuals)
        boot1 = bootstrap_eigencoefficients(np.random.default_rng(0), std_res, sqrt, 25)
        boot2 = bootstrap_eigencoefficients(np.random.default_rng(0), std_res, sqrt, 25)
        np.testing.assert_array_equal(boot1, boot2)


class TestHighLevel:
    def test_mfdb_spectrum_returns_valid_result(self, ar6_signal: np.ndarray) -> None:
        result = mfdb_spectrum(ar6_signal, fs=1.0, n_iterations=200, rng=42)
        assert isinstance(result, MFDBResult)
        assert result.frequencies.shape == result.point_estimate.shape
        assert (result.point_estimate > 0).all()
        assert (result.ci_lower <= result.ci_upper).all()
        assert result.alpha == 0.05

    def test_mfdb_coherence_returns_valid_result(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_coherence(x, y, fs=1.0, n_iterations=200, rng=42)
        assert ((result.point_estimate >= 0.0) & (result.point_estimate <= 1.0)).all()
        assert (result.ci_lower <= result.ci_upper).all()

    def test_mfdb_coherence_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="identical shape"):
            mfdb_coherence(np.zeros(100), np.zeros(200), fs=1.0)

    def test_seed_reproducibility(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        r1 = mfdb_coherence(x, y, fs=1.0, n_iterations=50, rng=99)
        r2 = mfdb_coherence(x, y, fs=1.0, n_iterations=50, rng=99)
        np.testing.assert_array_equal(r1.point_estimate, r2.point_estimate)
        np.testing.assert_array_equal(r1.ci_lower, r2.ci_lower)
        np.testing.assert_array_equal(r1.ci_upper, r2.ci_upper)

    def test_return_samples(self, ar6_signal: np.ndarray) -> None:
        result = mfdb_spectrum(ar6_signal, fs=1.0, n_iterations=100, rng=42, return_samples=True)
        assert result.bootstrap_samples is not None
        assert result.bootstrap_samples.shape == (100, result.frequencies.shape[0])

    def test_mfdb_spectrum_rejects_invalid_n_iterations(self, ar6_signal: np.ndarray) -> None:
        with pytest.raises(ValueError, match="n_iterations must be >= 1"):
            mfdb_spectrum(ar6_signal, fs=1.0, n_iterations=0, rng=42)

    def test_mfdb_coherence_rejects_invalid_alpha(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        with pytest.raises(ValueError, match="alpha must be in"):
            mfdb_coherence(x, y, fs=1.0, alpha=1.5, rng=42)

    def test_phase_correction_same_point_estimate(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        naive = mfdb_coherence(x, y, fs=1.0, n_iterations=100, rng=7, phase_correction=False)
        corrected = mfdb_coherence(x, y, fs=1.0, n_iterations=100, rng=7, phase_correction=True)
        np.testing.assert_array_equal(naive.point_estimate, corrected.point_estimate)

    def test_phase_correction_ci_lower_nonnegative(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_coherence(x, y, fs=1.0, n_iterations=100, rng=7, phase_correction=True)
        assert (result.ci_lower >= 0.0).all()

    def test_phase_correction_ci_lower_zero_at_null(self) -> None:
        """At near-null coherence the corrected CI lower bound should be zero."""
        rng = np.random.default_rng(42)
        x = rng.standard_normal(2048)
        y = rng.standard_normal(2048)  # independent -> true coherence = 0 everywhere
        result = mfdb_coherence(x, y, fs=1.0, n_iterations=200, rng=42, phase_correction=True)
        # The median lower bound should be 0 (most frequencies have no coherence).
        assert np.median(result.ci_lower) == 0.0

    def test_phase_correction_false_ci_lower_nonzero_at_null(self) -> None:
        """Without correction, ci_lower > 0 even when true coherence = 0."""
        rng = np.random.default_rng(42)
        x = rng.standard_normal(2048)
        y = rng.standard_normal(2048)
        result = mfdb_coherence(x, y, fs=1.0, n_iterations=200, rng=42, phase_correction=False)
        assert np.median(result.ci_lower) > 0.0

    def test_phase_correction_ci_ordered(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_coherence(x, y, fs=1.0, n_iterations=100, rng=7, phase_correction=True)
        assert (result.ci_lower <= result.ci_upper).all()

    def test_phase_correction_narrower_at_null(self) -> None:
        """Corrected CI lower bound ≤ naive at all frequencies (correction only shrinks)."""
        rng = np.random.default_rng(42)
        x = rng.standard_normal(2048)
        y = rng.standard_normal(2048)
        naive = mfdb_coherence(x, y, fs=1.0, n_iterations=200, rng=0, phase_correction=False)
        corrected = mfdb_coherence(x, y, fs=1.0, n_iterations=200, rng=0, phase_correction=True)
        assert (corrected.ci_lower <= naive.ci_lower).all()
