"""Tests for the multitaper-jackknife baseline."""

from __future__ import annotations

import numpy as np
import pytest

from mfdb.jackknife import jackknife_spectrum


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
