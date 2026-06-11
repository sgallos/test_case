"""Tests for the multitaper-jackknife baseline."""

from __future__ import annotations

import numpy as np
import pytest

from mfdb.core import mfdb_coherence
from mfdb.jackknife import fisher_z_coherence, jackknife_coherence, jackknife_spectrum


def test_jackknife_shapes(ar6_signal: np.ndarray) -> None:
    res = jackknife_spectrum(ar6_signal, fs=1.0)
    assert res.frequencies.shape == res.point_estimate.shape
    assert res.frequencies.shape == res.ci_lower.shape == res.ci_upper.shape


def test_jackknife_ci_positive_and_ordered(ar6_signal: np.ndarray) -> None:
    res = jackknife_spectrum(ar6_signal, fs=1.0)
    assert (res.ci_lower > 0).all()
    assert (res.ci_lower <= res.ci_upper).all()


def test_jackknife_point_in_ci(ar6_signal: np.ndarray) -> None:
    res = jackknife_spectrum(ar6_signal, fs=1.0)
    assert (res.ci_lower <= res.point_estimate).all()
    assert (res.point_estimate <= res.ci_upper).all()


def test_jackknife_alpha_widens_ci(ar6_signal: np.ndarray) -> None:
    narrow = jackknife_spectrum(ar6_signal, fs=1.0, alpha=0.5)  # 50% CI
    wide = jackknife_spectrum(ar6_signal, fs=1.0, alpha=0.05)  # 95% CI
    # 95% CI should be at least as wide as 50% CI everywhere.
    assert (wide.ci_upper - wide.ci_lower >= narrow.ci_upper - narrow.ci_lower).all()


def test_jackknife_rejects_single_taper(ar6_signal: np.ndarray) -> None:
    with pytest.raises(ValueError, match="at least 2 tapers"):
        jackknife_spectrum(ar6_signal, fs=1.0, n_tapers=1)


def test_jackknife_rejects_invalid_alpha(ar6_signal: np.ndarray) -> None:
    with pytest.raises(ValueError, match="alpha must be in"):
        jackknife_spectrum(ar6_signal, fs=1.0, alpha=1.5)


def test_jackknife_no_bootstrap_samples(ar6_signal: np.ndarray) -> None:
    res = jackknife_spectrum(ar6_signal, fs=1.0)
    assert res.bootstrap_samples is None


def test_jackknife_width_decreases_with_more_tapers(ar6_signal: np.ndarray) -> None:
    """More tapers should yield narrower jackknife CIs (lower variance estimate).

    Compares the median log-CI-width across frequencies. Median is robust to
    spectral peaks where the AR(6) variance is naturally higher.
    """
    narrow_n = jackknife_spectrum(ar6_signal, fs=1.0, time_half_bandwidth=4.0, n_tapers=7)
    wide_n = jackknife_spectrum(ar6_signal, fs=1.0, time_half_bandwidth=4.0, n_tapers=2)
    log_width_narrow = np.log(narrow_n.ci_upper) - np.log(narrow_n.ci_lower)
    log_width_wide = np.log(wide_n.ci_upper) - np.log(wide_n.ci_lower)
    assert np.median(log_width_narrow) < np.median(log_width_wide)


class TestJackknifeCoherence:
    def test_shape_and_unit_interval(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        res = jackknife_coherence(x, y, fs=1.0)
        assert res.frequencies.shape == res.point_estimate.shape
        assert res.frequencies.shape == res.ci_lower.shape == res.ci_upper.shape
        assert (res.point_estimate >= 0.0).all()
        assert (res.point_estimate <= 1.0).all()
        assert (res.ci_lower >= 0.0).all()
        assert (res.ci_upper <= 1.0).all()

    def test_interval_contains_point_estimate(
        self, var1_signals: tuple[np.ndarray, np.ndarray]
    ) -> None:
        x, y = var1_signals
        res = jackknife_coherence(x, y, fs=1.0)
        assert (res.ci_lower <= res.point_estimate).all()
        assert (res.point_estimate <= res.ci_upper).all()

    def test_zero_coherence_lower_bound_pinned_to_zero(self) -> None:
        # When y is identically zero, the multitaper coherence is exactly 0.
        # The Fisher floor inside arctanh would otherwise inflate the lower
        # bound above 0; the final min(ci_lower, point_estimate) clamp must
        # keep ci_lower at 0 so lower <= point holds with no slack.
        rng = np.random.default_rng(0)
        x = rng.standard_normal(1024)
        y = np.zeros_like(x)
        res = jackknife_coherence(x, y, fs=1.0)
        assert (res.point_estimate == 0.0).all()
        assert (res.ci_lower == 0.0).all()
        assert (res.ci_lower <= res.point_estimate).all()

    def test_matches_mfdb_point_estimate(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        jk = jackknife_coherence(x, y, fs=1.0)
        # The MFDB and jackknife point estimates are both the multitaper
        # squared coherence with the same eigenvalue floor; they must match
        # to floating-point tolerance regardless of bootstrap settings.
        mfdb = mfdb_coherence(x, y, fs=1.0, n_iterations=1, rng=0)
        np.testing.assert_allclose(jk.point_estimate, mfdb.point_estimate, atol=1e-10)
        np.testing.assert_array_equal(jk.frequencies, mfdb.frequencies)

    def test_alpha_widens_ci(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        narrow = jackknife_coherence(x, y, fs=1.0, alpha=0.5)
        wide = jackknife_coherence(x, y, fs=1.0, alpha=0.05)
        # Median CI width is wider at the tighter alpha. (Per-bin comparison
        # can hit the [0, 1] clip and tie at 0 or 1.)
        assert np.median(wide.ci_upper - wide.ci_lower) > np.median(
            narrow.ci_upper - narrow.ci_lower
        )

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="identical shape"):
            jackknife_coherence(np.zeros(100), np.zeros(200), fs=1.0)

    def test_too_few_tapers_raises(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        with pytest.raises(ValueError, match="at least 3 tapers"):
            jackknife_coherence(x, y, fs=1.0, n_tapers=2)

    def test_invalid_alpha_raises(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        with pytest.raises(ValueError, match="alpha must be in"):
            jackknife_coherence(x, y, fs=1.0, alpha=1.5)

    def test_no_bootstrap_samples(self, var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
        x, y = var1_signals
        res = jackknife_coherence(x, y, fs=1.0)
        assert res.bootstrap_samples is None


# ---------------------------------------------------------------------------
# fisher_z_coherence
# ---------------------------------------------------------------------------


def test_fisher_z_shapes(var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = var1_signals
    res = fisher_z_coherence(x, y, fs=1.0)
    assert res.frequencies.shape == res.point_estimate.shape
    assert res.frequencies.shape == res.ci_lower.shape == res.ci_upper.shape


def test_fisher_z_values_in_unit_interval(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    res = fisher_z_coherence(x, y, fs=1.0)
    assert (res.point_estimate >= 0.0).all()
    assert (res.point_estimate <= 1.0).all()
    assert (res.ci_lower >= 0.0).all()
    assert (res.ci_upper <= 1.0).all()


def test_fisher_z_ci_ordered(var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = var1_signals
    res = fisher_z_coherence(x, y, fs=1.0)
    assert (res.ci_lower <= res.ci_upper).all()


def test_fisher_z_point_in_ci(var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = var1_signals
    res = fisher_z_coherence(x, y, fs=1.0)
    assert (res.ci_lower <= res.point_estimate).all()
    assert (res.point_estimate <= res.ci_upper).all()


def test_fisher_z_alpha_widens_ci(var1_signals: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = var1_signals
    narrow = fisher_z_coherence(x, y, fs=1.0, alpha=0.5)
    wide = fisher_z_coherence(x, y, fs=1.0, alpha=0.05)
    assert (wide.ci_upper - wide.ci_lower >= narrow.ci_upper - narrow.ci_lower).all()


def test_fisher_z_shape_mismatch_raises(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    with pytest.raises(ValueError, match="identical shape"):
        fisher_z_coherence(x, y[:-1], fs=1.0)


def test_fisher_z_invalid_alpha_raises(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    with pytest.raises(ValueError, match="alpha must be in"):
        fisher_z_coherence(x, y, fs=1.0, alpha=-0.1)


def test_fisher_z_no_bootstrap_samples(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    res = fisher_z_coherence(x, y, fs=1.0)
    assert res.bootstrap_samples is None


def test_fisher_z_agrees_with_jackknife_point_estimate(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    """Both methods share the same multitaper estimator for coherence."""
    x, y = var1_signals
    jk = jackknife_coherence(x, y, fs=1.0)
    fz = fisher_z_coherence(x, y, fs=1.0)
    np.testing.assert_allclose(jk.point_estimate, fz.point_estimate, rtol=1e-10)
