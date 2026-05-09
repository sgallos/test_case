"""Tests for the synthetic-data and theoretical-spectrum module."""

from __future__ import annotations

import numpy as np
import pytest

from mfdb.simulation import (
    DERIVATION_VAR1_MATRIX,
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    ar_spectrum,
    common_oscillator_coherence,
    generate_ar_process,
    generate_common_oscillator_signals,
    generate_var1_process,
    var1_coherence,
    var1_spectral_density,
)


class TestGenerateAR:
    def test_shape(self) -> None:
        x = generate_ar_process(KIM_BA_BROWN_AR6_COEFFICIENTS, n_time=512, rng=0)
        assert x.shape == (512,)
        assert np.isfinite(x).all()

    def test_seed_determinism(self) -> None:
        x1 = generate_ar_process(KIM_BA_BROWN_AR6_COEFFICIENTS, n_time=128, rng=7)
        x2 = generate_ar_process(KIM_BA_BROWN_AR6_COEFFICIENTS, n_time=128, rng=7)
        np.testing.assert_array_equal(x1, x2)

    def test_burnin_changes_output(self) -> None:
        x_no = generate_ar_process(KIM_BA_BROWN_AR6_COEFFICIENTS, n_time=128, rng=7)
        x_with = generate_ar_process(KIM_BA_BROWN_AR6_COEFFICIENTS, n_time=128, rng=7, burnin=200)
        assert not np.allclose(x_no, x_with)

    def test_invalid_n_time(self) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            generate_ar_process(KIM_BA_BROWN_AR6_COEFFICIENTS, n_time=0)


class TestGenerateVAR1:
    def test_shape(self) -> None:
        sig = generate_var1_process(DERIVATION_VAR1_MATRIX, n_time=256, rng=0)
        assert sig.shape == (2, 256)
        assert np.isfinite(sig).all()

    def test_unpacking(self) -> None:
        x, y = generate_var1_process(DERIVATION_VAR1_MATRIX, n_time=256, rng=0)
        assert x.shape == (256,)
        assert y.shape == (256,)

    def test_seed_determinism(self) -> None:
        a = generate_var1_process(DERIVATION_VAR1_MATRIX, n_time=128, rng=11)
        b = generate_var1_process(DERIVATION_VAR1_MATRIX, n_time=128, rng=11)
        np.testing.assert_array_equal(a, b)

    def test_rejects_non_square(self) -> None:
        with pytest.raises(ValueError, match="square"):
            generate_var1_process(np.zeros((2, 3)), n_time=10)

    def test_rejects_mismatched_cov(self) -> None:
        with pytest.raises(ValueError, match="innovation_cov"):
            generate_var1_process(
                DERIVATION_VAR1_MATRIX,
                n_time=10,
                innovation_cov=np.eye(3),
            )


class TestTheoreticalSpectra:
    def test_ar_spectrum_positive(self) -> None:
        freqs = np.linspace(0.0, 0.5, 256, endpoint=False)
        spec = ar_spectrum(KIM_BA_BROWN_AR6_COEFFICIENTS, freqs, fs=1.0)
        assert spec.shape == freqs.shape
        assert (spec > 0).all()

    def test_var1_spectral_density_hermitian(self) -> None:
        freqs = np.linspace(0.0, 0.5, 64, endpoint=False)
        csm = var1_spectral_density(DERIVATION_VAR1_MATRIX, freqs, fs=1.0)
        assert csm.shape == (64, 2, 2)
        np.testing.assert_allclose(csm - np.conj(np.swapaxes(csm, -1, -2)), 0, atol=1e-12)

    def test_var1_coherence_in_unit_interval(self) -> None:
        freqs = np.linspace(0.0, 0.5, 256, endpoint=False)
        coh = var1_coherence(DERIVATION_VAR1_MATRIX, freqs, fs=1.0)
        assert ((coh >= 0.0) & (coh <= 1.0)).all()

    def test_var1_coherence_rejects_non_2x2(self) -> None:
        with pytest.raises(ValueError, match="2x2"):
            var1_coherence(np.eye(3), np.array([0.1]), fs=1.0)

    def test_empirical_var_spectrum_matches_theory(self) -> None:
        """Long realization's multitaper spectrum should match analytic VAR1 spectrum."""
        from mfdb.core import cross_spectral_matrix, multitaper_eigenspectra

        n_time = 16384
        sig = generate_var1_process(DERIVATION_VAR1_MATRIX, n_time=n_time, rng=0, burnin=500)
        freqs, eigs = multitaper_eigenspectra(sig, fs=1.0, time_half_bandwidth=8.0)
        csm_emp = cross_spectral_matrix(eigs)
        emp_xx = np.real(csm_emp[:, 0, 0])
        emp_yy = np.real(csm_emp[:, 1, 1])
        truth = var1_spectral_density(DERIVATION_VAR1_MATRIX, freqs, fs=1.0)
        truth_xx = np.real(truth[:, 0, 0])
        truth_yy = np.real(truth[:, 1, 1])
        # Average over a coarse band to reduce variance; check relative match.
        assert np.corrcoef(emp_xx, truth_xx)[0, 1] > 0.9
        assert np.corrcoef(emp_yy, truth_yy)[0, 1] > 0.9
        # Scale check on coarsened bands -- catches normalization bugs that
        # correlation alone misses. Trim so the reshape is exact.
        n_bands = 16
        usable = (emp_xx.size // n_bands) * n_bands
        emp_band = emp_xx[:usable].reshape(n_bands, -1).mean(axis=1)
        truth_band = truth_xx[:usable].reshape(n_bands, -1).mean(axis=1)
        np.testing.assert_allclose(emp_band / truth_band, 1.0, rtol=0.25)


class TestCommonOscillator:
    def test_shape_and_unpacking(self) -> None:
        x, y = generate_common_oscillator_signals(n_time=512, fs=200.0, frequency=30.0, rng=0)
        assert x.shape == (512,)
        assert y.shape == (512,)

    def test_seed_determinism(self) -> None:
        a = generate_common_oscillator_signals(n_time=256, fs=200.0, frequency=30.0, rng=42)
        b = generate_common_oscillator_signals(n_time=256, fs=200.0, frequency=30.0, rng=42)
        np.testing.assert_array_equal(a, b)

    def test_rejects_frequency_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="frequency must be in"):
            generate_common_oscillator_signals(n_time=64, fs=100.0, frequency=60.0)
        with pytest.raises(ValueError, match="frequency must be in"):
            generate_common_oscillator_signals(n_time=64, fs=100.0, frequency=0.0)

    def test_rejects_invalid_pole_radius(self) -> None:
        with pytest.raises(ValueError, match="ar_pole_radius"):
            generate_common_oscillator_signals(
                n_time=64, fs=100.0, frequency=10.0, ar_pole_radius=1.5
            )

    def test_analytic_coherence_in_unit_interval(self) -> None:
        freqs = np.linspace(0.0, 100.0, 256, endpoint=False)
        coh = common_oscillator_coherence(freqs, fs=200.0, frequency=30.0)
        assert ((coh >= 0.0) & (coh <= 1.0)).all()

    def test_analytic_coherence_peaks_near_f0(self) -> None:
        fs = 200.0
        f0 = 30.0
        freqs = np.linspace(0.0, fs / 2.0, 1024, endpoint=False)
        coh = common_oscillator_coherence(
            freqs, fs=fs, frequency=f0, ar_pole_radius=0.95, private_noise_std=2.0
        )
        peak_freq = freqs[np.argmax(coh)]
        assert abs(peak_freq - f0) < 1.0  # within 1 Hz at this resolution
        # Peak should be high; floor far away should be low.
        assert coh.max() > 0.9
        far_idx = np.argmin(np.abs(freqs - 90.0))
        assert coh[far_idx] < 0.1
