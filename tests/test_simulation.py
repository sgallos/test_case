"""Tests for the synthetic-data and theoretical-spectrum module."""

from __future__ import annotations

import numpy as np
import pytest

from mfdb.simulation import (
    DERIVATION_VAR1_MATRIX,
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    ar_spectrum,
    common_oscillator_coherence,
    factor_ar_polynomial,
    generate_ar_process,
    generate_common_oscillator_signals,
    generate_three_rhythm_bivariate,
    generate_var1_process,
    three_rhythm_coherence,
    three_rhythm_marginal_spectrum,
    tune_band_variances,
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
        from mfdb.core import cross_spectral_matrix, multitaper_eigencoefficients

        n_time = 16384
        sig = generate_var1_process(DERIVATION_VAR1_MATRIX, n_time=n_time, rng=0, burnin=500)
        freqs, eigencoeffs = multitaper_eigencoefficients(sig, fs=1.0, time_half_bandwidth=8.0)
        csm_emp = cross_spectral_matrix(eigencoeffs)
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


class TestThreeRhythm:
    def test_factor_ar_polynomial_shape_and_stability(self) -> None:
        bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
        assert bands.shape == (3, 2)
        radii = bands[:, 0]
        assert (radii < 1.0).all()
        # AR(6) has all imaginary roots -- no purely real poles
        assert (radii > 0.0).all()
        angles = bands[:, 1]
        # Sorted ascending
        assert np.all(np.diff(angles) > 0)

    def test_factor_rejects_odd_order(self) -> None:
        with pytest.raises(ValueError, match="even"):
            factor_ar_polynomial(np.array([0.5, 0.3, 0.1]))

    def test_factor_rejects_unstable(self) -> None:
        # AR(2) with poles outside unit circle.
        with pytest.raises(ValueError, match="not stable"):
            factor_ar_polynomial(np.array([2.0, -1.5]))

    def test_tuned_variances_nonnegative(self) -> None:
        sigmas2 = tune_band_variances(KIM_BA_BROWN_AR6_COEFFICIENTS)
        assert sigmas2.shape == (3,)
        assert (sigmas2 > 0).all()

    def test_tuned_spectrum_matches_at_peaks(self) -> None:
        """Sum-of-AR(2) spectrum should match AR(6) at each peak frequency."""
        bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
        peak_freqs = bands[:, 1] / (2.0 * np.pi)  # cyc/sample at fs=1
        freqs = np.linspace(0.0, 0.5, 4096, endpoint=False)
        sigmas2 = tune_band_variances(KIM_BA_BROWN_AR6_COEFFICIENTS)
        s_three = three_rhythm_marginal_spectrum(
            KIM_BA_BROWN_AR6_COEFFICIENTS, freqs, fs=1.0, band_variances=sigmas2
        )
        s_ar6 = ar_spectrum(KIM_BA_BROWN_AR6_COEFFICIENTS, freqs, fs=1.0)
        for f0 in peak_freqs:
            i = int(np.argmin(np.abs(freqs - f0)))
            ratio = s_three[i] / s_ar6[i]
            assert 0.9 < ratio < 1.1, f"peak match at f={f0:.3f}: ratio={ratio:.3f}"

    def test_three_rhythm_coherence_at_peaks(self) -> None:
        """Theoretical coherence at each peak should be approximately rho_i^2."""
        bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
        peak_freqs = bands[:, 1] / (2.0 * np.pi)
        rhos = np.array([0.3, 0.0, 0.95])
        freqs = np.linspace(0.0, 0.5, 4096, endpoint=False)
        coh = three_rhythm_coherence(KIM_BA_BROWN_AR6_COEFFICIENTS, freqs, rhos, fs=1.0)
        for rho_i, f0 in zip(rhos, peak_freqs, strict=True):
            i = int(np.argmin(np.abs(freqs - f0)))
            np.testing.assert_allclose(coh[i], rho_i**2, atol=0.02)

    def test_three_rhythm_coherence_in_unit_interval(self) -> None:
        freqs = np.linspace(0.0, 0.5, 256, endpoint=False)
        coh = three_rhythm_coherence(
            KIM_BA_BROWN_AR6_COEFFICIENTS, freqs, np.array([0.3, 0.0, 0.95]), fs=1.0
        )
        assert ((coh >= 0.0) & (coh <= 1.0)).all()

    def test_three_rhythm_coherence_rejects_bad_rho(self) -> None:
        freqs = np.linspace(0.0, 0.5, 32, endpoint=False)
        with pytest.raises(ValueError, match="\\[-1, 1\\]"):
            three_rhythm_coherence(
                KIM_BA_BROWN_AR6_COEFFICIENTS, freqs, np.array([1.5, 0.0, 0.0]), fs=1.0
            )

    def test_generate_three_rhythm_shape_and_unpacking(self) -> None:
        x, y = generate_three_rhythm_bivariate(n_time=512, fs=1.0, rng=0)
        assert x.shape == (512,)
        assert y.shape == (512,)
        assert np.isfinite(x).all()
        assert np.isfinite(y).all()

    def test_generate_three_rhythm_seed_determinism(self) -> None:
        a = generate_three_rhythm_bivariate(n_time=256, fs=1.0, rng=42)
        b = generate_three_rhythm_bivariate(n_time=256, fs=1.0, rng=42)
        np.testing.assert_array_equal(a, b)

    def test_generate_three_rhythm_rejects_bad_correlations(self) -> None:
        with pytest.raises(ValueError, match="\\[-1, 1\\]"):
            generate_three_rhythm_bivariate(
                n_time=64, fs=1.0, band_correlations=(0.5, 0.0, 1.5), rng=0
            )

    def test_generate_three_rhythm_rejects_bad_n_time(self) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            generate_three_rhythm_bivariate(n_time=0, fs=1.0)

    def test_generate_three_rhythm_rejects_bad_band_variances_shape(self) -> None:
        with pytest.raises(ValueError, match=r"band_variances must have shape \(3,\)"):
            generate_three_rhythm_bivariate(
                n_time=64, fs=1.0, band_variances=np.array([1.0, 1.0]), rng=0
            )
        with pytest.raises(ValueError, match=r"band_variances must have shape \(3,\)"):
            generate_three_rhythm_bivariate(
                n_time=64, fs=1.0, band_variances=np.array([1.0, 1.0, 1.0, 1.0]), rng=0
            )

    def test_three_rhythm_coherence_rejects_bad_band_variances_shape(self) -> None:
        freqs = np.linspace(0.0, 0.5, 32, endpoint=False)
        with pytest.raises(ValueError, match=r"band_variances must have shape \(3,\)"):
            three_rhythm_coherence(
                KIM_BA_BROWN_AR6_COEFFICIENTS,
                freqs,
                np.array([0.3, 0.0, 0.95]),
                fs=1.0,
                band_variances=np.array([1.0, 1.0]),
            )

    @pytest.mark.parametrize(
        ("bad_variances", "match"),
        [
            (np.array([1.0, -1.0, 1.0]), "non-negative"),
            (np.array([1.0, np.nan, 1.0]), "finite"),
            (np.array([1.0, np.inf, 1.0]), "finite"),
        ],
    )
    def test_three_rhythm_coherence_rejects_invalid_band_variances(
        self, bad_variances: np.ndarray, match: str
    ) -> None:
        freqs = np.linspace(0.0, 0.5, 32, endpoint=False)
        with pytest.raises(ValueError, match=match):
            three_rhythm_coherence(
                KIM_BA_BROWN_AR6_COEFFICIENTS,
                freqs,
                np.array([0.3, 0.0, 0.95]),
                fs=1.0,
                band_variances=bad_variances,
            )

    @pytest.mark.parametrize(
        ("bad_variances", "match"),
        [
            (np.array([1.0, -1.0, 1.0]), "non-negative"),
            (np.array([1.0, np.nan, 1.0]), "finite"),
            (np.array([1.0, np.inf, 1.0]), "finite"),
        ],
    )
    def test_generate_three_rhythm_rejects_invalid_band_variances(
        self, bad_variances: np.ndarray, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            generate_three_rhythm_bivariate(n_time=64, fs=1.0, band_variances=bad_variances, rng=0)

    def test_three_rhythm_marginal_spectrum_rejects_invalid_band_variances(self) -> None:
        freqs = np.linspace(0.0, 0.5, 32, endpoint=False)
        with pytest.raises(ValueError, match="non-negative"):
            three_rhythm_marginal_spectrum(
                KIM_BA_BROWN_AR6_COEFFICIENTS,
                freqs,
                fs=1.0,
                band_variances=np.array([1.0, -1.0, 1.0]),
            )

    @pytest.mark.slow
    def test_empirical_marginal_matches_theory(self) -> None:
        """Long realization's multitaper PSD should track three-rhythm theory."""
        from mfdb.core import cross_spectral_matrix, multitaper_eigencoefficients

        x, y = generate_three_rhythm_bivariate(
            n_time=32768, fs=1.0, band_correlations=(0.3, 0.0, 0.95), rng=0
        )
        freqs, eigencoeffs = multitaper_eigencoefficients(
            np.stack([x, y]), fs=1.0, time_half_bandwidth=8.0
        )
        csm = cross_spectral_matrix(eigencoeffs)
        emp_xx = np.real(csm[:, 0, 0])
        truth_three = three_rhythm_marginal_spectrum(KIM_BA_BROWN_AR6_COEFFICIENTS, freqs, fs=1.0)
        # Correlation across the active band (AR(6) > 1% of peak).
        s_ar6 = ar_spectrum(KIM_BA_BROWN_AR6_COEFFICIENTS, freqs, fs=1.0)
        mask = s_ar6 > 0.01 * s_ar6.max()
        corr = np.corrcoef(emp_xx[mask], truth_three[mask])[0, 1]
        assert corr > 0.9

    @pytest.mark.slow
    def test_empirical_coherence_at_peaks_matches_rho_squared(self) -> None:
        from mfdb.core import cross_spectral_matrix, multitaper_eigencoefficients

        rhos = np.array([0.3, 0.0, 0.95])
        x, y = generate_three_rhythm_bivariate(
            n_time=32768, fs=1.0, band_correlations=tuple(rhos), rng=0
        )
        freqs, eigencoeffs = multitaper_eigencoefficients(
            np.stack([x, y]), fs=1.0, time_half_bandwidth=8.0
        )
        csm = cross_spectral_matrix(eigencoeffs)
        s_xx = np.real(csm[:, 0, 0])
        s_yy = np.real(csm[:, 1, 1])
        s_xy = csm[:, 0, 1]
        coh_emp = np.abs(s_xy) ** 2 / (s_xx * s_yy)

        bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
        peak_freqs = bands[:, 1] / (2.0 * np.pi)
        for rho_i, f0 in zip(rhos, peak_freqs, strict=True):
            i = int(np.argmin(np.abs(freqs - f0)))
            np.testing.assert_allclose(coh_emp[i], rho_i**2, atol=0.1)
