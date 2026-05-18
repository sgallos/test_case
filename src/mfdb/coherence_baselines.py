r"""Classical baselines for magnitude-squared coherence inference.

Provides closed-form approximations to the null distribution and a
variance-stabilizing confidence interval that the multitaper coherence
literature has used for decades. These serve as a *baseline* against
which the bivariate MFDB bootstrap CI of :func:`mfdb.core.mfdb_coherence`
is compared in :mod:`scripts.run_coherence_benchmark`.

Two helpers are exposed:

- :func:`coherence_null_threshold` -- the canonical Carter (1987) threshold
  :math:`1 - \alpha^{1/(M-1)}` for the magnitude-squared coherence
  estimator with :math:`M` independent eigencoefficients.
- :func:`fisher_z_coherence_interval` -- a variance-stabilized
  approximate :math:`(1-\alpha)` confidence band on
  :math:`|\hat C|^2` using the Fisher :math:`z`-transform
  :math:`z(|\hat C|) = \tanh^{-1}|\hat C|`.

The helpers are intentionally minimal: the goal is to expose well-known
formulas, not to ship a full classical-coherence inference toolbox.

References
----------
.. [1] Hannan, E. J. (1970). *Multiple Time Series.*
.. [2] Carter, G. C. (1987). Coherence and time delay estimation.
       *Proceedings of the IEEE*, 75(2), 236-255.
.. [3] Bortel, R., & Sovka, P. (2007). Approximation of statistical
       distribution of magnitude squared coherence estimated with
       segment overlapping. *Signal Processing*, 87(5), 1100-1117.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

__all__ = [
    "coherence_null_threshold",
    "fisher_z_coherence_interval",
]


def coherence_null_threshold(alpha: float, n_tapers: int) -> float:
    r"""Critical magnitude-squared coherence under the multitaper null.

    For ``M`` independent multitaper eigencoefficients and zero true
    coherence, the magnitude-squared coherence estimator follows a Beta
    distribution whose ``1 - alpha`` quantile is

    .. math::

        \hat C^2_{\text{crit}}(\alpha, M) = 1 - \alpha^{1 / (M - 1)}.

    A coherence estimate above this threshold rejects the null at
    significance level ``alpha`` *per frequency bin* (no multiple-
    comparisons correction).

    Parameters
    ----------
    alpha : float
        Significance level in ``(0, 1)``.
    n_tapers : int
        Number of independent multitaper eigencoefficients ``M``.
        Must be ``>= 2``.

    Returns
    -------
    float
        Critical squared-coherence in ``(0, 1)``.

    Raises
    ------
    ValueError
        If ``alpha`` is not in ``(0, 1)`` or ``n_tapers < 2``.

    References
    ----------
    .. [1] Hannan, E. J. (1970). *Multiple Time Series.*
    .. [2] Bortel, R., & Sovka, P. (2007). Approximation of statistical
           distribution of magnitude squared coherence estimated with
           segment overlapping. *Signal Processing*, 87(5), 1100-1117.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in the open interval (0, 1), got {alpha}.")
    if n_tapers < 2:
        raise ValueError(f"n_tapers must be >= 2, got {n_tapers}.")
    return 1.0 - alpha ** (1.0 / (n_tapers - 1))


def fisher_z_coherence_interval(
    coherence: NDArray[np.floating],
    n_tapers: int,
    alpha: float = 0.05,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    r"""Approximate Fisher-:math:`z` interval on magnitude-squared coherence.

    Applies the variance-stabilizing transform
    :math:`z(|\hat C|) = \tanh^{-1} \sqrt{|\hat C|^2}` with approximate
    standard error :math:`\sigma_z = 1 / \sqrt{2(M - 1)}`, then inverts
    back to :math:`|\hat C|^2`. The transform is exact for Gaussian
    correlation coefficients and approximate for multitaper coherence;
    it tends to be conservative near :math:`|\hat C|^2 \approx 0` and
    anti-conservative near :math:`|\hat C|^2 \approx 1`.

    Parameters
    ----------
    coherence : NDArray[np.floating]
        Magnitude-squared coherence point estimate, values in
        :math:`[0, 1]`. Shape ``(n_frequencies,)`` or any broadcastable
        shape.
    n_tapers : int
        Number of independent multitaper eigencoefficients
        :math:`M \ge 2`.
    alpha : float, optional
        Two-sided significance level in ``(0, 1)``. Default ``0.05``
        (95 % interval).

    Returns
    -------
    lower, upper : NDArray[np.floating]
        Approximate ``(1 - alpha)``-coverage Fisher-:math:`z` bounds on
        :math:`|\hat C|^2`, clipped to ``[0, 1]``. Same shape as
        ``coherence``.

    Raises
    ------
    ValueError
        If ``alpha`` is not in ``(0, 1)``, ``n_tapers < 2``, or any
        element of ``coherence`` lies outside ``[0, 1]``.

    Notes
    -----
    Provided as a secondary baseline for benchmarking. The primary null
    threshold is :func:`coherence_null_threshold`.

    References
    ----------
    .. [1] Carter, G. C. (1987). Coherence and time delay estimation.
           *Proceedings of the IEEE*, 75(2), 236-255.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in the open interval (0, 1), got {alpha}.")
    if n_tapers < 2:
        raise ValueError(f"n_tapers must be >= 2, got {n_tapers}.")

    coh = np.asarray(coherence, dtype=float)
    if not np.all(np.isfinite(coh)):
        raise ValueError("coherence values must be finite; got NaN or +/- inf.")
    if np.any(coh < 0.0) or np.any(coh > 1.0):
        raise ValueError(
            "coherence values must lie in [0, 1]; got "
            f"min={float(coh.min())}, max={float(coh.max())}."
        )

    # Pull |C| away from 1 so np.arctanh stays finite at perfect coherence.
    magnitude = np.sqrt(np.minimum(coh, 1.0 - 1e-12))
    z = np.arctanh(magnitude)
    se = 1.0 / np.sqrt(2.0 * (n_tapers - 1))
    z_q = float(norm.ppf(1.0 - alpha / 2.0))

    # Magnitudes are nonnegative; clamp the lower z-bound at 0 before tanh so a
    # negative tanh value doesn't square back into a spurious positive lower
    # bound that exceeds the point estimate at small |C|.
    z_lower = np.maximum(0.0, z - z_q * se)
    z_upper = z + z_q * se
    lower = np.clip(np.tanh(z_lower) ** 2, 0.0, 1.0)
    upper = np.clip(np.tanh(z_upper) ** 2, 0.0, 1.0)
    return lower, upper
