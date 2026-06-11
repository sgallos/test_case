"""Multitaper jackknife confidence intervals.

Implements the delete-one-taper jackknife of Thomson & Chave (1991) [1]_ in two
forms:

- :func:`jackknife_spectrum` -- jackknife on the log-spectrum, used as the
  reference baseline against the MFDB bootstrap CIs of
  :func:`mfdb.core.mfdb_spectrum` (Fig. 1 of Kim, Ba & Brown 2018 [2]_).
- :func:`jackknife_coherence` -- jackknife on Fisher-transformed magnitude of
  the bivariate coherency, used as a baseline against the bivariate MFDB CIs
  of :func:`mfdb.core.mfdb_coherence`.

References
----------
.. [1] Thomson, D. J., & Chave, A. D. (1991). Jackknifed error estimates for
       spectra, coherences, and transfer functions. In *Advances in Spectrum
       Analysis and Array Processing* (Vol. 1, pp. 58-113).
.. [2] Kim, S.-E., Ba, D., & Brown, E. N. (2018). A Multitaper Frequency-Domain
       Bootstrap Method. *IEEE Signal Processing Letters*, 25(12), 1805-1809.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, t

from .core import MFDBResult, _coherence_from_csm, multitaper_eigencoefficients

__all__ = ["fisher_z_coherence", "jackknife_coherence", "jackknife_spectrum"]

_SPECTRUM_FLOOR: float = 1e-30
"""Floor applied before taking the logarithm to guard against zero power."""
_COHERENCE_CEIL: float = 1.0 - 1e-10
"""Ceiling applied to coherence before arctanh to guard against atanh(1) = inf."""


def jackknife_spectrum(
    signal: NDArray[np.floating],
    *,
    fs: float,
    alpha: float = 0.05,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
) -> MFDBResult:
    r"""Estimate a univariate spectrum with jackknife CIs on the log-spectrum.

    The procedure follows Thomson & Chave (1991): for each leave-one-taper-out
    spectrum estimate :math:`\hat{S}^{(-m)}(f)`, the log-spectrum has
    approximately constant variance, so the jackknife is applied to
    :math:`\log \hat{S}` and the CI bounds are exponentiated. Confidence
    bounds use the Student :math:`t` distribution with :math:`M - 1` degrees
    of freedom, where :math:`M` is the number of tapers.

    Parameters
    ----------
    signal : NDArray[np.floating]
        Real-valued time series. Shape ``(n_time,)``.
    fs : float
        Sampling rate in Hz.
    alpha : float, optional
        Significance level. Default ``0.05`` (95% CI).
    time_half_bandwidth : float, optional
        Time-half-bandwidth product. Default ``4.0``.
    n_tapers : int, optional
        Number of DPSS tapers; defaults to ``int(2 * time_half_bandwidth) - 1``.

    Returns
    -------
    MFDBResult
        Spectrum point estimate (multitaper average :math:`\hat{S}`) and
        jackknife confidence interval at each frequency. The
        ``bootstrap_samples`` field is unused (set to ``None``).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in the open interval (0, 1), got {alpha}.")

    frequencies, eigencoeffs = multitaper_eigencoefficients(
        signal,
        fs=fs,
        time_half_bandwidth=time_half_bandwidth,
        n_tapers=n_tapers,
    )
    # eigencoeffs shape: (1, n_tapers, n_frequencies); drop signal axis.
    eigs = eigencoeffs[0]
    n_tapers_used, _ = eigs.shape

    if n_tapers_used < 2:
        raise ValueError(f"Jackknife requires at least 2 tapers, got {n_tapers_used}.")

    power_per_taper = np.abs(eigs) ** 2  # (n_tapers, n_frequencies)
    # Apply the floor up-front so the returned point estimate, log-spectrum,
    # and CI bounds all reference the same numerical quantity. Without this,
    # `ci_lower >= _SPECTRUM_FLOOR > point_estimate` could occur when the raw
    # power is below the floor.
    point_estimate = np.maximum(np.mean(power_per_taper, axis=0), _SPECTRUM_FLOOR)

    # Leave-one-out averages: subtract each row in turn.
    total = np.sum(power_per_taper, axis=0, keepdims=True)
    leave_one_out = (total - power_per_taper) / (n_tapers_used - 1)
    log_leave_one_out = np.log(np.maximum(leave_one_out, _SPECTRUM_FLOOR))
    log_jackknife_mean = np.mean(log_leave_one_out, axis=0)

    # Jackknife variance on log-scale (Tukey 1958 form).
    deviations = log_leave_one_out - log_jackknife_mean
    log_variance = ((n_tapers_used - 1) / n_tapers_used) * np.sum(deviations**2, axis=0)
    log_se = np.sqrt(log_variance)

    t_quantile = float(t.ppf(1.0 - alpha / 2.0, df=n_tapers_used - 1))
    log_point = np.log(point_estimate)
    ci_lower = np.exp(log_point - t_quantile * log_se)
    ci_upper = np.exp(log_point + t_quantile * log_se)

    return MFDBResult(
        frequencies=frequencies,
        point_estimate=point_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        bootstrap_samples=None,
    )


_FISHER_FLOOR: float = 1e-12
"""Floor / ceiling applied before ``arctanh`` so :math:`|C| \\to 1` is finite."""


def jackknife_coherence(
    signal_x: NDArray[np.floating],
    signal_y: NDArray[np.floating],
    *,
    fs: float,
    alpha: float = 0.05,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
) -> MFDBResult:
    r"""Estimate magnitude-squared coherence with delete-one-taper jackknife CIs.

    Implements the multitaper jackknife of Thomson & Chave (1991) on the
    Fisher-transformed coherence magnitude
    :math:`z = \operatorname{atanh}(|\hat{\gamma}_{xy}|)`, where
    :math:`|\hat{\gamma}_{xy}| = \sqrt{\hat C_{xy}}`. Bounds on :math:`z` are
    transformed back to magnitude-squared coherence by :math:`\tanh(z)^2`.

    Parameters
    ----------
    signal_x, signal_y : NDArray[np.floating]
        Aligned real-valued time series of identical length. Shape
        ``(n_time,)``.
    fs : float
        Sampling rate in Hz.
    alpha : float, optional
        Two-sided significance level. Default ``0.05`` (95 % CI).
    time_half_bandwidth : float, optional
        Time-half-bandwidth product. Default ``4.0``.
    n_tapers : int, optional
        Number of DPSS tapers; defaults to
        ``int(2 * time_half_bandwidth) - 1``. Must be ``>= 3``: with two
        tapers each leave-one-out estimate has a single eigencoefficient
        per channel and coherence collapses to ``1``.

    Returns
    -------
    MFDBResult
        Magnitude-squared coherence point estimate (the standard
        multitaper estimate) and Fisher-transformed jackknife confidence
        interval at every frequency. ``bootstrap_samples`` is ``None``.

    Raises
    ------
    ValueError
        If the signals do not have identical shape, ``alpha`` is not in
        ``(0, 1)``, or fewer than three tapers are available.

    Notes
    -----
    - Returned intervals are pointwise, not simultaneous.
    - The Fisher transform is applied to the coherence magnitude
      :math:`|\hat{\gamma}_{xy}|`; the returned quantity is
      magnitude-squared coherence to match :func:`mfdb.core.mfdb_coherence`.
    - Near coherence ``0`` or ``1``, clipping inside ``arctanh`` is
      numerical stabilization, not a modeling assumption.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in the open interval (0, 1), got {alpha}.")
    if signal_x.shape != signal_y.shape:
        raise ValueError(
            "signal_x and signal_y must have identical shape, got "
            f"{signal_x.shape} and {signal_y.shape}."
        )
    resolved_n_tapers = n_tapers if n_tapers is not None else int(2 * time_half_bandwidth) - 1
    if resolved_n_tapers < 3:
        raise ValueError(
            f"Coherence jackknife requires at least 3 tapers, got {resolved_n_tapers}; "
            "leave-one-out coherence with two tapers is degenerate."
        )

    signals = np.stack([signal_x, signal_y], axis=0)
    frequencies, eigencoeffs = multitaper_eigencoefficients(
        signals,
        fs=fs,
        time_half_bandwidth=time_half_bandwidth,
        n_tapers=n_tapers,
    )
    # eigencoeffs shape: (2, M, F) -> (M, F, 2) so the trailing 2-vector
    # multiplies into the per-taper (2, 2) outer product cleanly.
    j = np.transpose(eigencoeffs, (1, 2, 0))
    n_tapers_used = j.shape[0]

    per_taper_csm = j[..., :, np.newaxis] * np.conj(j[..., np.newaxis, :])  # (M, F, 2, 2)
    total_csm = np.sum(per_taper_csm, axis=0)  # (F, 2, 2)
    point_csm = total_csm / n_tapers_used
    loo_csm = (total_csm[np.newaxis, ...] - per_taper_csm) / (n_tapers_used - 1)

    point_estimate = _coherence_from_csm(point_csm)
    loo_coherence = _coherence_from_csm(loo_csm)

    z_point = np.arctanh(np.sqrt(np.clip(point_estimate, _FISHER_FLOOR, 1.0 - _FISHER_FLOOR)))
    z_loo = np.arctanh(np.sqrt(np.clip(loo_coherence, _FISHER_FLOOR, 1.0 - _FISHER_FLOOR)))
    z_bar = np.mean(z_loo, axis=0)
    z_variance = ((n_tapers_used - 1) / n_tapers_used) * np.sum((z_loo - z_bar) ** 2, axis=0)
    z_se = np.sqrt(z_variance)

    t_quantile = float(t.ppf(1.0 - alpha / 2.0, df=n_tapers_used - 1))
    # Magnitudes are nonnegative; clamp the lower z-bound at 0 before tanh.
    z_lower = np.maximum(0.0, z_point - t_quantile * z_se)
    z_upper = z_point + t_quantile * z_se
    ci_lower = np.clip(np.tanh(z_lower) ** 2, 0.0, 1.0)
    ci_upper = np.clip(np.tanh(z_upper) ** 2, 0.0, 1.0)
    # The Fisher floor pulls z_point toward zero at |C|^2 ~ 0 and away from
    # +infinity at |C|^2 ~ 1, while the returned point estimate is unfloored.
    # Both edges can land on the wrong side of the unfloored point after
    # squaring tanh, so clamp on each side to pin lower <= point <= upper.
    ci_lower = np.minimum(ci_lower, point_estimate)
    ci_upper = np.maximum(ci_upper, point_estimate)

    return MFDBResult(
        frequencies=frequencies,
        point_estimate=point_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        bootstrap_samples=None,
    )


def fisher_z_coherence(
    signal_x: NDArray[np.floating],
    signal_y: NDArray[np.floating],
    *,
    fs: float,
    alpha: float = 0.05,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
) -> MFDBResult:
    r"""Estimate magnitude-squared coherence with asymptotic Fisher-z CIs.

    Under the circular Gaussian assumption, :math:`\operatorname{atanh}(|C|)
    \approx \mathcal{N}\!\left(\operatorname{atanh}(|C_0|),\,
    \tfrac{1}{2M-2}\right)` (Thomson & Chave 1991), giving a closed-form
    CI that requires no resampling.

    Parameters
    ----------
    signal_x, signal_y : NDArray[np.floating]
        Aligned real-valued time series of identical length. Shape ``(n_time,)``.
    fs : float
        Sampling rate in Hz.
    alpha : float, optional
        Significance level. Default ``0.05`` (95% CI).
    time_half_bandwidth : float, optional
        Time-half-bandwidth product. Default ``4.0``.
    n_tapers : int, optional
        Number of DPSS tapers; defaults to ``int(2 * time_half_bandwidth) - 1``.

    Returns
    -------
    MFDBResult
        Coherence point estimate and Fisher-z CI. ``bootstrap_samples`` is
        ``None``.

    Raises
    ------
    ValueError
        If the signals differ in shape, ``alpha`` is out of range, or fewer
        than 2 tapers are available.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if signal_x.shape != signal_y.shape:
        raise ValueError(
            "signal_x and signal_y must have identical shape, got "
            f"{signal_x.shape} and {signal_y.shape}."
        )

    signals = np.stack([signal_x, signal_y], axis=0)
    frequencies, eigencoeffs = multitaper_eigencoefficients(
        signals, fs=fs, time_half_bandwidth=time_half_bandwidth, n_tapers=n_tapers
    )
    jx = eigencoeffs[0]
    jy = eigencoeffs[1]
    n_tapers_used = jx.shape[0]

    if n_tapers_used < 2:
        raise ValueError(f"Fisher-z CI requires at least 2 tapers, got {n_tapers_used}.")

    s_xx_sum = np.sum(np.abs(jx) ** 2, axis=0)
    s_yy_sum = np.sum(np.abs(jy) ** 2, axis=0)
    s_xy_sum = np.sum(jx * np.conj(jy), axis=0)
    point_estimate = np.clip(
        np.abs(s_xy_sum) ** 2 / np.maximum(s_xx_sum * s_yy_sum, _SPECTRUM_FLOOR), 0.0, 1.0
    )

    z_point = np.arctanh(np.sqrt(np.minimum(point_estimate, _COHERENCE_CEIL)))
    z_se = 1.0 / np.sqrt(2.0 * n_tapers_used - 2.0)
    z_quantile = float(norm.ppf(1.0 - alpha / 2.0))

    ci_lower = np.clip(np.tanh(z_point - z_quantile * z_se), 0.0, 1.0) ** 2
    ci_upper = np.clip(np.tanh(z_point + z_quantile * z_se), 0.0, 1.0) ** 2

    return MFDBResult(
        frequencies=frequencies,
        point_estimate=point_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        bootstrap_samples=None,
    )
