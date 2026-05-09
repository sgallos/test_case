"""Multitaper jackknife confidence intervals on the log-spectrum.

Implements the delete-one-taper jackknife of Thomson & Chave (1991) [1]_,
applied to the log of the multitaper spectrum to stabilize variance under the
chi-squared sampling distribution of individual eigencoefficients. Provided here
as a reference baseline against which the MFDB-bootstrap CIs of
:func:`mfdb.core.mfdb_spectrum` are compared in Fig. 1 of Kim, Ba & Brown
(2018) [2]_.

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
from scipy.stats import t

from .core import MFDBResult, multitaper_eigencoefficients

__all__ = ["jackknife_spectrum"]

_SPECTRUM_FLOOR: float = 1e-30
"""Floor applied before taking the logarithm to guard against zero power."""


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
