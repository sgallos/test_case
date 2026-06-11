"""Tests for the complex-coherency API, cross-spectrum bootstrap, and circular phase confidence band."""

from __future__ import annotations

import numpy as np
import pytest

from mfdb.core import (
    CoherencyResult,
    mfdb_coherence,
    mfdb_coherency,
    mfdb_cross_spectrum,
    phase_confidence_band,
)

_DEFAULT_KWARGS = {"fs": 1.0, "n_iterations": 200, "rng": 42}


class TestMfdbCoherency:
    def test_returns_complex_point_estimate(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_coherency(x, y, **_DEFAULT_KWARGS)
        assert result.coherency.dtype.kind == "c"
        assert result.coherency.shape == result.frequencies.shape
        assert result.frequencies.ndim == 1

    def test_magnitude_squared_matches_mfdb_coherence(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        coh_complex = mfdb_coherency(x, y, **_DEFAULT_KWARGS)
        coh_real = mfdb_coherence(x, y, **_DEFAULT_KWARGS)
        np.testing.assert_allclose(
            np.abs(coh_complex.coherency) ** 2,
            coh_real.point_estimate,
            atol=1e-10,
        )

    def test_point_estimate_independent_of_rng(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        a = mfdb_coherency(x, y, fs=1.0, n_iterations=200, rng=1).coherency
        b = mfdb_coherency(x, y, fs=1.0, n_iterations=200, rng=2).coherency
        np.testing.assert_array_equal(a, b)

    def test_bootstrap_sample_shape(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        result = mfdb_coherency(x, y, return_samples=True, **_DEFAULT_KWARGS)
        assert result.bootstrap_samples is not None
        n_freq = result.frequencies.shape[0]
        assert result.bootstrap_samples.shape == (200, n_freq)
        assert result.bootstrap_samples.dtype.kind == "c"

    def test_bootstrap_samples_dropped_by_default(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_coherency(x, y, **_DEFAULT_KWARGS)
        assert result.bootstrap_samples is None

    def test_seed_reproducibility(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        a = mfdb_coherency(x, y, fs=1.0, n_iterations=200, rng=42, return_samples=True)
        b = mfdb_coherency(x, y, fs=1.0, n_iterations=200, rng=42, return_samples=True)
        np.testing.assert_array_equal(a.coherency, b.coherency)
        np.testing.assert_array_equal(a.bootstrap_samples, b.bootstrap_samples)

    def test_shape_mismatch_raises(self) -> None:
        x = np.zeros(128)
        y = np.zeros(64)
        with pytest.raises(ValueError, match="identical shape"):
            mfdb_coherency(x, y, fs=1.0)

    def test_invalid_alpha_raises(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        with pytest.raises(ValueError, match="alpha"):
            mfdb_coherency(x, y, fs=1.0, alpha=1.5)

    def test_invalid_n_iterations_raises(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        with pytest.raises(ValueError, match="n_iterations"):
            mfdb_coherency(x, y, fs=1.0, n_iterations=0)


class TestSignConvention:
    def test_zero_lag_gives_zero_phase(
        self, phase_lag_signals_zero: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = phase_lag_signals_zero
        result = mfdb_coherency(x, y, fs=1000.0, n_iterations=200, rng=0)
        peak_idx = int(np.argmin(np.abs(result.frequencies - 20.0)))
        phase_at_peak = float(np.angle(result.coherency[peak_idx]))
        assert abs(phase_at_peak) < 0.1

    def test_known_lag_gives_expected_phase(
        self, phase_lag_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = phase_lag_signals
        fs = 1000.0
        peak_freq = 20.0
        lag_samples = 5
        result = mfdb_coherency(x, y, fs=fs, n_iterations=200, rng=0)
        peak_idx = int(np.argmin(np.abs(result.frequencies - peak_freq)))
        phase_at_peak = float(np.angle(result.coherency[peak_idx]))
        analytic = 2.0 * np.pi * peak_freq * lag_samples / fs
        assert abs(phase_at_peak - analytic) < 0.1
        # Sign is positive: y lags x.
        assert phase_at_peak > 0.0


class TestPhaseConfidenceBand:
    def test_requires_bootstrap_samples(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        result = mfdb_coherency(x, y, return_samples=False, **_DEFAULT_KWARGS)
        with pytest.raises(ValueError, match="bootstrap_samples"):
            phase_confidence_band(result)

    def test_returns_three_arrays(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        result = mfdb_coherency(x, y, return_samples=True, **_DEFAULT_KWARGS)
        phase_hat, lower, upper = phase_confidence_band(result)
        n_freq = result.frequencies.shape[0]
        for arr in (phase_hat, lower, upper):
            assert arr.shape == (n_freq,)
            assert np.all(arr > -np.pi - 1e-12)
            assert np.all(arr <= np.pi + 1e-12)

    def test_handles_wraparound_near_pi(self) -> None:
        rng = np.random.default_rng(0)
        true_phase = np.pi - 0.1
        coherency = np.array([0.9 * np.exp(1j * true_phase)])
        # Tight cluster of phases near pi - 0.1; tail crosses +pi and wraps.
        phases = true_phase + 0.1 * rng.standard_normal(1000)
        phases = np.angle(np.exp(1j * phases))
        samples = np.exp(1j * phases)[:, np.newaxis]
        fake = CoherencyResult(
            frequencies=np.array([1.0]),
            coherency=coherency,
            bootstrap_samples=samples,
            alpha=0.05,
        )
        phase_hat, lower, upper = phase_confidence_band(fake)

        centered = np.angle(np.exp(1j * (phases - phase_hat[0])))
        expected_lower, expected_upper = np.percentile(centered, [2.5, 97.5])
        lower_delta = float(np.angle(np.exp(1j * (lower[0] - phase_hat[0]))))
        upper_delta = float(np.angle(np.exp(1j * (upper[0] - phase_hat[0]))))

        assert lower_delta < 0.0 < upper_delta
        np.testing.assert_allclose(lower_delta, expected_lower)
        np.testing.assert_allclose(upper_delta, expected_upper)

    def test_min_magnitude_returns_nan_for_low_coherence(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_coherency(x, y, return_samples=True, **_DEFAULT_KWARGS)
        # Pick a magnitude high enough that some bins fall below it.
        threshold = 0.5
        phase_hat, lower, upper = phase_confidence_band(result, phase_band_min_magnitude=threshold)
        too_low = np.abs(result.coherency) < threshold
        assert np.any(too_low), "fixture should produce some sub-threshold bins"
        assert np.all(np.isnan(lower[too_low]))
        assert np.all(np.isnan(upper[too_low]))
        assert np.all(np.isfinite(phase_hat))  # phase_hat unaffected
        assert np.all(np.isfinite(lower[~too_low]))
        assert np.all(np.isfinite(upper[~too_low]))

    def test_alpha_inherits_from_result(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        result = mfdb_coherency(
            x, y, fs=1.0, n_iterations=200, rng=42, alpha=0.1, return_samples=True
        )
        a = phase_confidence_band(result)
        b = phase_confidence_band(result, alpha=0.1)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2], b[2])

    def test_invalid_min_magnitude_raises(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_coherency(x, y, return_samples=True, **_DEFAULT_KWARGS)
        with pytest.raises(ValueError, match="phase_band_min_magnitude"):
            phase_confidence_band(result, phase_band_min_magnitude=-0.1)

    def test_invalid_alpha_override_raises(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_coherency(x, y, return_samples=True, **_DEFAULT_KWARGS)
        with pytest.raises(ValueError, match="alpha"):
            phase_confidence_band(result, alpha=1.5)

    def test_phase_band_result_shape_validation(self) -> None:
        # All four cases below construct a frozen CoherencyResult by hand
        # with deliberately inconsistent shapes, and assert that
        # phase_confidence_band raises ValueError instead of broadcasting.
        good_freq = np.array([0.0, 1.0])
        good_coh = np.array([0.5 + 0j, 0.4 + 0j])
        good_samples = np.zeros((10, 2), dtype=complex)

        # Non-1D coherency
        bad_2d_coh = CoherencyResult(
            frequencies=good_freq,
            coherency=good_coh.reshape(2, 1),
            bootstrap_samples=good_samples,
            alpha=0.05,
        )
        with pytest.raises(ValueError, match="coherency must be 1-D"):
            phase_confidence_band(bad_2d_coh)

        # Frequency / coherency shape mismatch
        bad_freq_shape = CoherencyResult(
            frequencies=np.array([0.0, 1.0, 2.0]),
            coherency=good_coh,
            bootstrap_samples=good_samples,
            alpha=0.05,
        )
        with pytest.raises(ValueError, match="frequencies and coherency"):
            phase_confidence_band(bad_freq_shape)

        # Non-2D bootstrap samples
        bad_samples_ndim = CoherencyResult(
            frequencies=good_freq,
            coherency=good_coh,
            bootstrap_samples=np.zeros((10, 2, 1), dtype=complex),
            alpha=0.05,
        )
        with pytest.raises(ValueError, match="bootstrap_samples must be 2-D"):
            phase_confidence_band(bad_samples_ndim)

        # Sample frequency dimension mismatch
        bad_samples_freq = CoherencyResult(
            frequencies=good_freq,
            coherency=good_coh,
            bootstrap_samples=np.zeros((10, 3), dtype=complex),
            alpha=0.05,
        )
        with pytest.raises(ValueError, match="second dimension"):
            phase_confidence_band(bad_samples_freq)


class TestMfdbCrossSpectrum:
    def test_returns_complex_point_estimate(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_cross_spectrum(x, y, **_DEFAULT_KWARGS)
        assert result.cross_spectrum.dtype.kind == "c"
        assert result.cross_spectrum.shape == result.frequencies.shape
        assert result.frequencies.ndim == 1

    def test_bootstrap_sample_shape(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        result = mfdb_cross_spectrum(x, y, return_samples=True, **_DEFAULT_KWARGS)
        assert result.bootstrap_samples is not None
        n_freq = result.frequencies.shape[0]
        assert result.bootstrap_samples.shape == (200, n_freq)
        assert result.bootstrap_samples.dtype.kind == "c"

    def test_bootstrap_samples_dropped_by_default(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        result = mfdb_cross_spectrum(x, y, **_DEFAULT_KWARGS)
        assert result.bootstrap_samples is None

    def test_seed_reproducibility(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        a = mfdb_cross_spectrum(x, y, return_samples=True, **_DEFAULT_KWARGS)
        b = mfdb_cross_spectrum(x, y, return_samples=True, **_DEFAULT_KWARGS)
        np.testing.assert_array_equal(a.cross_spectrum, b.cross_spectrum)
        np.testing.assert_array_equal(a.bootstrap_samples, b.bootstrap_samples)

    def test_phase_matches_coherency(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        # S_xy and C_xy differ only by a real positive divisor, so their phases must agree.
        x, y = var1_signals
        xs = mfdb_cross_spectrum(x, y, **_DEFAULT_KWARGS)
        coh = mfdb_coherency(x, y, **_DEFAULT_KWARGS)
        np.testing.assert_allclose(
            np.angle(xs.cross_spectrum),
            np.angle(coh.coherency),
            atol=1e-10,
        )

    def test_bootstrap_phase_matches_coherency(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        kwargs = {"fs": 1.0, "n_iterations": 200, "rng": 42, "return_samples": True}
        xs = mfdb_cross_spectrum(x, y, **kwargs)
        coh = mfdb_coherency(x, y, **kwargs)
        np.testing.assert_allclose(
            np.angle(xs.bootstrap_samples),
            np.angle(coh.bootstrap_samples),
            atol=1e-10,
        )

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="identical shape"):
            mfdb_cross_spectrum(np.zeros(128), np.zeros(64), fs=1.0)

    def test_invalid_alpha_raises(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        with pytest.raises(ValueError, match="alpha"):
            mfdb_cross_spectrum(x, y, fs=1.0, alpha=1.5)

    def test_invalid_n_iterations_raises(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        with pytest.raises(ValueError, match="n_iterations"):
            mfdb_cross_spectrum(x, y, fs=1.0, n_iterations=0)
