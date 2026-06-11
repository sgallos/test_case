"""Multitaper Frequency-Domain Bootstrap (MFDB) for spectral analysis.

This module implements the MFDB procedure of Kim, Ba & Brown (2018) [1]_ and
its bivariate extension to spectral coherence developed in this work. All
routines are pure NumPy; an optional JAX mirror lives in
:mod:`mfdb.jax_backend`.

The procedure has three stages:

1. **Multitaper eigencoefficients** -- tapered Fourier transforms via DPSS sequences.
2. **Whitened residuals** -- the cross-spectral matrix is estimated, raised to
   its inverse square root, and applied to the eigencoefficients; pooled residuals
   are then standardized.
3. **Bootstrap resampling** -- residuals are resampled with replacement and
   recoloured by the matrix square root of the original cross-spectral matrix,
   from which the spectrum or coherence is recomputed on each replicate.

References
----------
.. [1] Kim, S.-E., Ba, D., & Brown, E. N. (2018). A Multitaper Frequency-Domain
       Bootstrap Method. *IEEE Signal Processing Letters*, 25(12), 1805-1809.
       :doi:`10.1109/lsp.2018.2876606`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy.signal.windows import dpss

from ._random_utils import as_generator as _as_generator

ArrayT = TypeVar("ArrayT", bound=Any)
"""Array element type for :class:`MFDBResult`.

Bound to :class:`Any` so the dataclass admits both
:class:`numpy.ndarray` (default backend) and :class:`jax.Array` (optional
JAX backend) without forcing a runtime dependency on JAX.
"""

__all__ = [
    "CoherencyResult",
    "CrossSpectrumResult",
    "MFDBResult",
    "bootstrap_eigencoefficients",
    "cross_spectral_matrix",
    "cross_spectrum_confidence_ellipse",
    "matrix_fractional_power",
    "mfdb_coherence",
    "mfdb_coherency",
    "mfdb_cross_spectrum",
    "mfdb_spectrum",
    "multitaper_eigencoefficients",
    "phase_confidence_band",
    "standardize_residuals",
    "whiten_eigencoefficients",
]


_EIGENVALUE_FLOOR: float = 1e-12
"""Floor applied to eigenvalues during fractional-power eigendecomposition.

Guards against division by zero when the cross-spectral matrix is rank
deficient (e.g. perfectly coherent signals).
"""


@dataclass(frozen=True, slots=True)
class MFDBResult(Generic[ArrayT]):
    """Point estimate and bootstrap confidence interval over frequency.

    Generic over the array type ``ArrayT`` so the same dataclass holds
    :class:`numpy.ndarray` outputs from :mod:`mfdb.core` and
    :class:`jax.Array` outputs from :mod:`mfdb.jax_backend`.

    Parameters
    ----------
    frequencies : ArrayT
        Frequencies at which the estimate is evaluated. Shape ``(n_frequencies,)``.
    point_estimate : ArrayT
        Point estimate (spectrum or magnitude-squared coherence). Shape
        ``(n_frequencies,)``.
    ci_lower : ArrayT
        Lower bound of the bootstrap confidence interval. Shape
        ``(n_frequencies,)``.
    ci_upper : ArrayT
        Upper bound of the bootstrap confidence interval. Shape
        ``(n_frequencies,)``.
    alpha : float
        Significance level used to compute the bounds (e.g. ``0.05`` for 95% CI).
    bootstrap_samples : ArrayT or None
        Stacked bootstrap replicates. Shape ``(n_iterations, n_frequencies)``.
        ``None`` if not retained.
    """

    frequencies: ArrayT
    point_estimate: ArrayT
    ci_lower: ArrayT
    ci_upper: ArrayT
    alpha: float
    bootstrap_samples: ArrayT | None = None


@dataclass(frozen=True, slots=True)
class CrossSpectrumResult(Generic[ArrayT]):
    r"""Complex cross-spectrum point estimate and bootstrap distribution.

    Parameters
    ----------
    frequencies : ArrayT
        Frequencies at which the cross-spectrum is evaluated. Shape
        ``(n_frequencies,)``.
    cross_spectrum : ArrayT
        Complex cross-spectrum point estimate
        :math:`\hat{S}_{xy}(f)`. Shape ``(n_frequencies,)``.
    bootstrap_samples : ArrayT or None
        Complex bootstrap replicates. Shape
        ``(n_iterations, n_frequencies)``. ``None`` if not retained.
    alpha : float
        Significance level carried for downstream confidence-region helpers.
    """

    frequencies: ArrayT
    cross_spectrum: ArrayT
    bootstrap_samples: ArrayT | None
    alpha: float


@dataclass(frozen=True, slots=True)
class CoherencyResult(Generic[ArrayT]):
    r"""Complex coherency point estimate and bootstrap distribution.

    Distinct from :class:`MFDBResult` because the central quantity is
    complex; magnitude-squared coherence and phase are derived.

    Parameters
    ----------
    frequencies : ArrayT
        Frequencies at which coherency is evaluated. Shape
        ``(n_frequencies,)``.
    coherency : ArrayT
        Complex coherency point estimate
        :math:`C_{xy}(f) = S_{xy}(f) / \sqrt{S_{xx}(f) S_{yy}(f)}`. Shape
        ``(n_frequencies,)``, ``complex128`` (NumPy) or ``complex64`` /
        ``complex128`` (JAX, depending on ``x64`` config).
    bootstrap_samples : ArrayT or None
        Complex bootstrap replicates. Shape
        ``(n_iterations, n_frequencies)``. ``None`` if not retained.
    alpha : float
        Significance level used downstream by phase-band helpers; carried
        for symmetry with :class:`MFDBResult`.
    """

    frequencies: ArrayT
    coherency: ArrayT
    bootstrap_samples: ArrayT | None
    alpha: float


# ---------------------------------------------------------------------------
# Stage 1 -- multitaper eigencoefficients
# ---------------------------------------------------------------------------


def multitaper_eigencoefficients(
    signals: NDArray[np.floating],
    *,
    fs: float,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.complexfloating]]:
    r"""Compute multitaper eigencoefficients of one or more aligned real signals.

    Each signal is multiplied by ``n_tapers`` orthonormal DPSS (Slepian) tapers
    [1]_ and Fourier transformed via :func:`numpy.fft.rfft`. Returned
    eigencoefficients correspond to the non-negative frequencies only.

    Parameters
    ----------
    signals : NDArray[np.floating]
        Real-valued time-domain signals. Shape ``(n_time,)`` for a single
        signal, or ``(n_signals, n_time)`` for multiple aligned signals.
    fs : float
        Sampling rate in Hz.
    time_half_bandwidth : float, optional
        Time-half-bandwidth product :math:`NW`. Default ``4.0``.
    n_tapers : int, optional
        Number of DPSS tapers to apply. Must satisfy
        :math:`n\_tapers < 2 NW`. Defaults to
        :math:`\lfloor 2 NW \rfloor - 1`.

    Returns
    -------
    frequencies : NDArray[np.floating]
        Non-negative frequencies in Hz. Shape ``(n_frequencies,)`` with
        ``n_frequencies = n_time // 2 + 1``.
    eigencoefficients : NDArray[np.complexfloating]
        Tapered Fourier transforms. Shape ``(n_signals, n_tapers,
        n_frequencies)``. A leading singleton signal axis is always present,
        even for 1-D inputs.

    Raises
    ------
    ValueError
        If ``signals`` is not 1-D or 2-D, or if ``n_tapers`` is out of range.

    References
    ----------
    .. [1] Slepian, D. (1978). Prolate spheroidal wave functions, Fourier
           analysis, and uncertainty -- V: The discrete case. *Bell System
           Technical Journal*, 57(5), 1371-1430.
    """
    if signals.ndim == 1:
        signals = signals[np.newaxis, :]
    elif signals.ndim != 2:
        raise ValueError(
            f"signals must be 1-D or 2-D, got {signals.ndim}-D array of shape {signals.shape}."
        )

    n_time = signals.shape[1]

    if n_tapers is None:
        n_tapers = int(2 * time_half_bandwidth) - 1
    if n_tapers < 1:
        raise ValueError(f"n_tapers must be >= 1, got {n_tapers}.")
    if n_tapers >= 2 * time_half_bandwidth:
        raise ValueError(
            f"n_tapers ({n_tapers}) must be strictly less than "
            f"2 * time_half_bandwidth ({2 * time_half_bandwidth}) for unbiased "
            "multitaper estimation."
        )

    tapers = dpss(n_time, time_half_bandwidth, n_tapers)  # (n_tapers, n_time)

    # (n_signals, 1, n_time) * (1, n_tapers, n_time) -> (n_signals, n_tapers, n_time)
    tapered = signals[:, np.newaxis, :] * tapers[np.newaxis, :, :]
    eigencoeffs = np.fft.rfft(tapered, axis=-1)
    frequencies = np.fft.rfftfreq(n_time, d=1.0 / fs)
    return frequencies, eigencoeffs


# ---------------------------------------------------------------------------
# Stage 2 -- cross-spectral matrix and whitening
# ---------------------------------------------------------------------------


def cross_spectral_matrix(
    eigencoeffs: NDArray[np.complexfloating],
) -> NDArray[np.complexfloating]:
    r"""Estimate the cross-spectral matrix from multitaper eigencoefficients.

    Parameters
    ----------
    eigencoeffs : NDArray[np.complexfloating]
        Tapered Fourier transforms. Shape ``(n_signals, n_tapers, n_frequencies)``.

    Returns
    -------
    NDArray[np.complexfloating]
        Hermitian cross-spectral matrices. Shape ``(n_frequencies, n_signals,
        n_signals)``. Entry :math:`(i, j)` at frequency :math:`f_k` is

        .. math::

            \hat{S}_{ij}(f_k) = \frac{1}{M}
                \sum_{m=1}^{M} J_{m}^{i}(f_k)\, J_{m}^{j}(f_k)^{*} .
    """
    n_tapers = eigencoeffs.shape[1]
    # Transpose to (n_frequencies, n_signals, n_tapers) so the contraction
    # axis (tapers) is innermost for matmul.
    j = np.transpose(eigencoeffs, (2, 0, 1))
    j_h = np.conj(np.swapaxes(j, -1, -2))  # (n_frequencies, n_tapers, n_signals)
    return (j @ j_h) / n_tapers


def matrix_fractional_power(
    matrices: NDArray[np.complexfloating],
    power: float,
    *,
    eigenvalue_floor: float = _EIGENVALUE_FLOOR,
) -> NDArray[np.complexfloating]:
    r"""Raise a stack of Hermitian matrices to a real fractional power.

    Computed via the Hermitian eigendecomposition. Eigenvalues are floored at
    ``eigenvalue_floor`` before exponentiation to guard against division by
    zero in the inverse-square-root case.

    Parameters
    ----------
    matrices : NDArray[np.complexfloating]
        Hermitian matrices. Shape ``(..., n, n)``.
    power : float
        Exponent (e.g. ``0.5`` for matrix square root, ``-0.5`` for inverse
        square root).
    eigenvalue_floor : float, optional
        Lower clamp applied to eigenvalues. Default ``1e-12``.

    Returns
    -------
    NDArray[np.complexfloating]
        :math:`M^{power}`. Same shape as ``matrices``.

    Notes
    -----
    For Hermitian :math:`M = U \Lambda U^{H}`,

    .. math::

        M^{p} = U \Lambda^{p} U^{H} ,

    which is itself Hermitian and well-defined for arbitrary real :math:`p`
    provided all eigenvalues are positive.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrices)
    eigenvalues = np.maximum(eigenvalues, eigenvalue_floor)

    n = matrices.shape[-1]
    # Build a batched diagonal matrix of eigenvalue**power
    diag_power = (eigenvalues**power)[..., np.newaxis] * np.eye(n)

    eigenvectors_h = np.conj(np.swapaxes(eigenvectors, -1, -2))
    return eigenvectors @ diag_power @ eigenvectors_h


def whiten_eigencoefficients(
    eigencoeffs: NDArray[np.complexfloating],
    csm_inv_sqrt: NDArray[np.complexfloating],
) -> NDArray[np.complexfloating]:
    r"""Whiten eigencoefficients by the inverse-square-root cross-spectral matrix.

    Parameters
    ----------
    eigencoeffs : NDArray[np.complexfloating]
        Tapered Fourier transforms. Shape ``(n_signals, n_tapers, n_frequencies)``.
    csm_inv_sqrt : NDArray[np.complexfloating]
        Inverse matrix square root of the cross-spectral matrix. Shape
        ``(n_frequencies, n_signals, n_signals)``.

    Returns
    -------
    NDArray[np.complexfloating]
        Whitened residuals
        :math:`\boldsymbol{\epsilon}_{m}(f_j) = \hat{\mathbf{S}}(f_j)^{-1/2}\,
        \mathbf{J}_{m}(f_j)`. Shape ``(n_frequencies, n_tapers, n_signals)``.
    """
    j = np.transpose(eigencoeffs, (2, 1, 0))  # (n_frequencies, n_tapers, n_signals)
    j_vecs = j[..., np.newaxis]  # (n_frequencies, n_tapers, n_signals, 1)
    csm_expanded = csm_inv_sqrt[:, np.newaxis, :, :]  # broadcast over tapers
    residuals = csm_expanded @ j_vecs
    return np.squeeze(residuals, axis=-1)


def standardize_residuals(
    residuals: NDArray[np.complexfloating],
    *,
    epsilon: float = _EIGENVALUE_FLOOR,
) -> NDArray[np.complexfloating]:
    r"""Pool whitened residuals across frequencies and tapers, then standardize.

    Parameters
    ----------
    residuals : NDArray[np.complexfloating]
        Whitened residuals. Shape ``(n_frequencies, n_tapers, n_signals)``.
    epsilon : float, optional
        Constant added to the standard deviation for numerical stability.
        Default ``1e-12``.

    Returns
    -------
    NDArray[np.complexfloating]
        Standardized residuals with pooled mean :math:`\approx 0` and pooled
        standard deviation :math:`\approx 1` along each signal channel. Same
        shape as input.

    Notes
    -----
    The standard deviation here is the *complex* std reported by
    :func:`numpy.std` on a complex array, defined as
    :math:`\sqrt{\mathbb{E}|z - \bar{z}|^2}`. For a circular complex-normal
    residual with unit complex variance, the real and imaginary parts each
    have standard deviation :math:`1/\sqrt{2}` and the magnitudes follow a
    Rayleigh distribution.
    """
    mean = np.mean(residuals, axis=(0, 1), keepdims=True)
    std = np.std(residuals, axis=(0, 1), keepdims=True)
    return (residuals - mean) / (std + epsilon)


# ---------------------------------------------------------------------------
# Stage 3 -- bootstrap resampling
# ---------------------------------------------------------------------------


def bootstrap_eigencoefficients(
    rng: np.random.Generator,
    standardized_residuals: NDArray[np.complexfloating],
    csm_sqrt: NDArray[np.complexfloating],
    n_iterations: int,
) -> NDArray[np.complexfloating]:
    r"""Resample standardized residuals and recolour to bootstrap eigencoefficients.

    Residuals are sampled with replacement from the pooled empirical
    distribution across (frequency, taper) ordinates. Each draw retains the
    full ``n_signals``-vector to preserve any residual cross-channel structure.
    Resampled residuals are multiplied by ``csm_sqrt`` to restore the original
    cross-spectral structure on each replicate.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator instance.
    standardized_residuals : NDArray[np.complexfloating]
        Pooled standardized residuals. Shape
        ``(n_frequencies, n_tapers, n_signals)``.
    csm_sqrt : NDArray[np.complexfloating]
        Matrix square root of the original cross-spectral matrix. Shape
        ``(n_frequencies, n_signals, n_signals)``.
    n_iterations : int
        Number of bootstrap replicates.

    Returns
    -------
    NDArray[np.complexfloating]
        Bootstrap eigencoefficients. Shape
        ``(n_iterations, n_frequencies, n_tapers, n_signals)``.
    """
    _validate_n_iterations(n_iterations)
    n_frequencies, n_tapers, n_signals = standardized_residuals.shape

    # ES 2026/5/18: I believe the Kim Ba Brown 2018 paper doesn't pool tapers, and resamples across the real and imaginary parts of the frequencies
    # Pooling real and imaginary parts together: assumes circular complex normality of residuals (Kim does it, we don't)
    # Pooling across frequencies: assumes independence across frequencies (both methods do it)
    # Pooling across tapers: assumes exchangeability of tapers (we do it, Kim doesn't)
    # Pooling across signals: assumes exchangeability of signal channels (neither method does it, but we could since we've whitened the FCs and mixed across frequencies anyway)
    # I think the worst assumption here is the independence across frequencies (dependent due to spectral leakage from direct spectral estimation), but it's the foundation of the MFDB.
    flat = standardized_residuals.reshape(-1, n_signals)  # pooled across (freq, taper)
    sampled_idx = rng.integers(
        low=0,
        high=flat.shape[0],
        size=(n_iterations, n_frequencies, n_tapers),
    )
    resampled = flat[sampled_idx]  # (n_iterations, n_frequencies, n_tapers, n_signals)

    resampled_vecs = resampled[..., np.newaxis]  # last axis is column-vector
    csm_expanded = csm_sqrt[np.newaxis, :, np.newaxis, :, :]
    j_boot = csm_expanded @ resampled_vecs
    return np.squeeze(j_boot, axis=-1)


def _bootstrap_csm(
    bootstrap_eigencoeffs: NDArray[np.complexfloating],
) -> NDArray[np.complexfloating]:
    """Compute cross-spectral matrices from bootstrap eigencoefficients.

    Parameters
    ----------
    bootstrap_eigencoeffs : NDArray[np.complexfloating]
        Shape ``(..., n_tapers, n_signals)``.

    Returns
    -------
    NDArray[np.complexfloating]
        Shape ``(..., n_signals, n_signals)``.
    """
    n_tapers = bootstrap_eigencoeffs.shape[-2]
    j = np.swapaxes(bootstrap_eigencoeffs, -1, -2)  # (..., n_signals, n_tapers)
    return (j @ np.conj(bootstrap_eigencoeffs)) / n_tapers


# ---------------------------------------------------------------------------
# High-level entry points
# ---------------------------------------------------------------------------


def mfdb_spectrum(
    signal: NDArray[np.floating],
    *,
    fs: float,
    n_iterations: int = 1000,
    alpha: float = 0.05,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
    rng: np.random.Generator | int | None = None,
    return_samples: bool = False,
) -> MFDBResult:
    r"""Estimate a univariate spectrum with frequency-domain bootstrap CIs.

    Parameters
    ----------
    signal : NDArray[np.floating]
        Real-valued time series. Shape ``(n_time,)``.
    fs : float
        Sampling rate in Hz.
    n_iterations : int, optional
        Number of bootstrap replicates. Default 1000.
    alpha : float, optional
        Significance level. Default ``0.05`` (95% CI).
    time_half_bandwidth : float, optional
        Time-half-bandwidth product. Default ``4.0``.
    n_tapers : int, optional
        Number of DPSS tapers; defaults to ``int(2 * time_half_bandwidth) - 1``.
    rng : numpy.random.Generator, int, or None, optional
        Random source. ``int`` is interpreted as a seed.
    return_samples : bool, optional
        If True, the returned :class:`MFDBResult` includes the full bootstrap
        sample matrix. Default False.

    Returns
    -------
    MFDBResult
        Spectrum point estimate and bootstrap confidence interval at each
        frequency.
    """
    _validate_n_iterations(n_iterations)
    _validate_alpha(alpha)
    generator = _as_generator(rng)
    frequencies, eigencoeffs = multitaper_eigencoefficients(
        signal,
        fs=fs,
        time_half_bandwidth=time_half_bandwidth,
        n_tapers=n_tapers,
    )

    csm = cross_spectral_matrix(eigencoeffs)  # (n_frequencies, 1, 1)
    csm_inv_sqrt = matrix_fractional_power(csm, power=-0.5)
    csm_sqrt = matrix_fractional_power(csm, power=0.5)

    point_estimate = np.real(csm[:, 0, 0])

    residuals = whiten_eigencoefficients(eigencoeffs, csm_inv_sqrt)
    std_residuals = standardize_residuals(residuals)

    bootstrap_eigencoeffs = bootstrap_eigencoefficients(
        generator, std_residuals, csm_sqrt, n_iterations
    )
    csm_boot = _bootstrap_csm(bootstrap_eigencoeffs)
    samples = np.real(csm_boot[..., 0, 0])  # (n_iterations, n_frequencies)

    return _summarize(frequencies, point_estimate, samples, alpha, return_samples)


def mfdb_coherence(
    signal_x: NDArray[np.floating],
    signal_y: NDArray[np.floating],
    *,
    fs: float,
    n_iterations: int = 1000,
    alpha: float = 0.05,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
    rng: np.random.Generator | int | None = None,
    return_samples: bool = False,
    phase_correction: bool = True,
) -> MFDBResult:
    r"""Estimate magnitude-squared coherence with bivariate MFDB CIs.

    The bivariate extension of MFDB whitens by the inverse square root of the
    full :math:`2 \times 2` cross-spectral matrix, preserving the cross-
    correlation structure between ``signal_x`` and ``signal_y`` during
    resampling.

    Parameters
    ----------
    signal_x, signal_y : NDArray[np.floating]
        Aligned real-valued time series of identical length. Shape ``(n_time,)``.
    fs : float
        Sampling rate in Hz.
    n_iterations : int, optional
        Number of bootstrap replicates. Default 1000.
    alpha : float, optional
        Significance level. Default ``0.05``.
    time_half_bandwidth : float, optional
        Time-half-bandwidth product. Default ``4.0``.
    n_tapers : int, optional
        Number of DPSS tapers; defaults to ``int(2 * time_half_bandwidth) - 1``.
    rng : numpy.random.Generator, int, or None, optional
        Random source. ``int`` is interpreted as a seed.
    return_samples : bool, optional
        If True, retain the bootstrap magnitude-squared coherence distribution
        in the result. Default False.
    phase_correction : bool, optional
        If True (default), project each bootstrap coherency sample onto the
        direction of the point estimate before squaring. This maps samples
        that are on the opposite side of the complex plane to a signed value
        that is clipped to zero, analogous to the clip-before-square fix
        applied in Fisher-z and jackknife CIs. Eliminates the positive bias
        in :attr:`~MFDBResult.ci_lower` at near-null coherence. Set to False
        to recover the naive magnitude-squared quantile CI.

    Returns
    -------
    MFDBResult
        Coherence point estimate (in :math:`[0, 1]`) and bootstrap confidence
        interval at each frequency.

    Raises
    ------
    ValueError
        If the two signals do not have identical shape.

    Notes
    -----
    With ``phase_correction=True`` the CI is derived from the signed
    square-root-of-coherence

    .. math::

        q^{*(b)}(f) =
            \frac{\operatorname{Re}\!\left[
                \hat{S}^{*(b)}_{XY}(f)\,
                \dfrac{\overline{\hat{S}_{XY}(f)}}{|\hat{S}_{XY}(f)|}
            \right]}{\sqrt{\hat{S}^{*(b)}_{XX}(f)\,\hat{S}^{*(b)}_{YY}(f)}}

    Each bootstrap cross-spectrum is projected onto the unit direction of
    the point-estimate cross-spectrum and then normalised by the bootstrap
    auto-spectral product.  This is equivalent to projecting the bootstrap
    coherency onto the direction of the point-estimate coherency, since
    :math:`\hat{S}_{XY}/|\hat{S}_{XY}| = \hat{\gamma}/|\hat{\gamma}|`.
    The CI bounds are
    :math:`\operatorname{clip}(q^{*(\alpha/2)}, 0, 1)^2` and
    :math:`\operatorname{clip}(q^{*(1-\alpha/2)}, 0, 1)^2`.
    The point estimate is :math:`|\hat{\gamma}_{XY}|^2` in both cases.
    """
    _validate_alpha(alpha)
    frequencies, csm, csm_boot = _bivariate_mfdb_bootstrap(
        signal_x,
        signal_y,
        fs=fs,
        n_iterations=n_iterations,
        time_half_bandwidth=time_half_bandwidth,
        n_tapers=n_tapers,
        rng=rng,
    )
    point_estimate = _coherence_from_csm(csm)
    samples = _coherence_from_csm(csm_boot)
    if phase_correction:
        ci_lower, ci_upper = _coherence_ci_signed(csm, csm_boot, alpha)
        return MFDBResult(
            frequencies=frequencies,
            point_estimate=point_estimate,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            bootstrap_samples=samples if return_samples else None,
        )
    return _summarize(frequencies, point_estimate, samples, alpha, return_samples)


def mfdb_coherency(
    signal_x: NDArray[np.floating],
    signal_y: NDArray[np.floating],
    *,
    fs: float,
    n_iterations: int = 1000,
    alpha: float = 0.05,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
    rng: np.random.Generator | int | None = None,
    return_samples: bool = False,
) -> CoherencyResult:
    r"""Estimate complex coherency :math:`C_{xy}(f)` with bivariate MFDB samples.

    Returns the complex coherency point estimate and (optionally) the full
    complex bootstrap distribution. From the bootstrap samples a user can
    derive magnitude :math:`|C_{xy}|`, magnitude-squared coherence
    :math:`|C_{xy}|^2` (whose point estimate agrees with
    :func:`mfdb_coherence` to floating-point precision), and phase
    :math:`\arg C_{xy}`. See :func:`phase_confidence_band` for a circular
    phase interval that wraps correctly across :math:`\pm\pi`.

    Parameters
    ----------
    signal_x, signal_y : NDArray[np.floating]
        Aligned real-valued time series of identical length. Shape ``(n_time,)``.
    fs : float
        Sampling rate in Hz.
    n_iterations : int, optional
        Number of bootstrap replicates. Default 1000.
    alpha : float, optional
        Significance level. Default ``0.05``.
    time_half_bandwidth : float, optional
        Time-half-bandwidth product. Default ``4.0``.
    n_tapers : int, optional
        Number of DPSS tapers; defaults to ``int(2 * time_half_bandwidth) - 1``.
    rng : numpy.random.Generator, int, or None, optional
        Random source. ``int`` is interpreted as a seed.
    return_samples : bool, optional
        If True, retain the full complex bootstrap distribution in the result.

    Returns
    -------
    CoherencyResult
        Complex coherency point estimate and (optionally) bootstrap
        replicates of shape ``(n_iterations, n_frequencies)``.

    Raises
    ------
    ValueError
        If the two signals do not have identical shape.

    Notes
    -----
    Sign convention: with :func:`numpy.fft.rfft`'s
    :math:`\exp(-i 2\pi f n / N)` kernel, ``arg(C_xy(f)) > 0`` indicates
    that channel ``y`` lags channel ``x`` at frequency ``f`` (equivalently,
    ``x`` leads ``y``). For a delayed-copy pair :math:`y[n] = x[n - L]` at
    sampling rate :math:`f_s`, the analytic phase is
    :math:`\arg C_{xy}(f) = +2\pi f L / f_s`.
    """
    _validate_alpha(alpha)
    frequencies, csm, csm_boot = _bivariate_mfdb_bootstrap(
        signal_x,
        signal_y,
        fs=fs,
        n_iterations=n_iterations,
        time_half_bandwidth=time_half_bandwidth,
        n_tapers=n_tapers,
        rng=rng,
    )
    return _summarize_coherency(
        frequencies,
        _coherency_from_csm(csm),
        _coherency_from_csm(csm_boot),
        alpha,
        return_samples,
    )


def mfdb_cross_spectrum(
    signal_x: NDArray[np.floating],
    signal_y: NDArray[np.floating],
    *,
    fs: float,
    n_iterations: int = 1000,
    alpha: float = 0.05,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
    rng: np.random.Generator | int | None = None,
    return_samples: bool = False,
) -> CrossSpectrumResult:
    r"""Estimate the complex cross-spectrum :math:`S_{xy}(f)` with bivariate MFDB samples.

    Returns the cross-spectrum point estimate and (optionally) the full
    complex bootstrap distribution. Unlike :func:`mfdb_coherency`, the
    result is not normalised by the auto-spectra, so it carries units of
    power and can be used to build confidence regions in the complex plane
    directly.

    Parameters
    ----------
    signal_x, signal_y : NDArray[np.floating]
        Aligned real-valued time series of identical length. Shape ``(n_time,)``.
    fs : float
        Sampling rate in Hz.
    n_iterations : int, optional
        Number of bootstrap replicates. Default 1000.
    alpha : float, optional
        Significance level carried on the result for downstream helpers.
        Default ``0.05``.
    time_half_bandwidth : float, optional
        Time-half-bandwidth product. Default ``4.0``.
    n_tapers : int, optional
        Number of DPSS tapers; defaults to ``int(2 * time_half_bandwidth) - 1``.
    rng : numpy.random.Generator, int, or None, optional
        Random source. ``int`` is interpreted as a seed.
    return_samples : bool, optional
        If True, retain the full complex bootstrap distribution in the result.

    Returns
    -------
    CrossSpectrumResult
        Complex cross-spectrum point estimate and (optionally) bootstrap
        replicates of shape ``(n_iterations, n_frequencies)``.

    Raises
    ------
    ValueError
        If the two signals do not have identical shape.
    """
    _validate_alpha(alpha)
    frequencies, csm, csm_boot = _bivariate_mfdb_bootstrap(
        signal_x,
        signal_y,
        fs=fs,
        n_iterations=n_iterations,
        time_half_bandwidth=time_half_bandwidth,
        n_tapers=n_tapers,
        rng=rng,
    )
    return CrossSpectrumResult(
        frequencies=frequencies,
        cross_spectrum=csm[..., 0, 1],
        bootstrap_samples=csm_boot[..., 0, 1] if return_samples else None,
        alpha=alpha,
    )


def cross_spectrum_confidence_ellipse(
    result: CrossSpectrumResult,
    freq_idx: int,
    *,
    alpha: float | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating], float]:
    r"""Semiparametric confidence ellipse for the cross-spectrum at one frequency.

    The ellipse is centred at the point estimate and sized so that the
    empirical :math:`(1 - \alpha)` fraction of bootstrap replicates lie within
    it. Its shape comes from the sample covariance of the bootstrap (Re, Im)
    pairs; its size from the empirical Mahalanobis critical value at the
    requested level. This is distribution-free in the size while still
    capturing the elliptical structure of the bootstrap cloud.

    Parameters
    ----------
    result : CrossSpectrumResult
        Output of :func:`mfdb_cross_spectrum` with ``return_samples=True``.
    freq_idx : int
        Index into ``result.frequencies`` selecting the frequency of interest.
    alpha : float, optional
        Significance level. Defaults to ``result.alpha``.

    Returns
    -------
    center : NDArray[np.floating]
        Point estimate as ``(Re, Im)``. Shape ``(2,)``.
    cov : NDArray[np.floating]
        Bootstrap sample covariance of ``(Re, Im)``. Shape ``(2, 2)``.
    radius : float
        Empirical Mahalanobis critical value at level :math:`1 - \alpha`.
        The ellipse boundary satisfies
        :math:`(x - c)^{\top} \Sigma^{-1} (x - c) = r^2`.

    Raises
    ------
    ValueError
        If ``result.bootstrap_samples`` is ``None``, ``alpha`` is invalid,
        or ``freq_idx`` is out of range.
    """
    if result.bootstrap_samples is None:
        raise ValueError(
            "cross_spectrum_confidence_ellipse requires bootstrap_samples; call "
            "mfdb_cross_spectrum with return_samples=True."
        )
    if alpha is None:
        alpha = result.alpha
    _validate_alpha(alpha)
    n_freq = result.frequencies.shape[0]
    if not (0 <= freq_idx < n_freq):
        raise ValueError(f"freq_idx must be in [0, {n_freq}), got {freq_idx}.")

    point = result.cross_spectrum[freq_idx]
    center = np.array([np.real(point), np.imag(point)])

    samples = result.bootstrap_samples[:, freq_idx]
    ri = np.stack([np.real(samples), np.imag(samples)], axis=1)  # (n_iter, 2)
    cov = np.cov(ri, rowvar=False)

    cov_inv = np.linalg.inv(cov + np.eye(2) * _EIGENVALUE_FLOOR)
    delta = ri - center[np.newaxis, :]
    mahal_sq = np.sum((delta @ cov_inv) * delta, axis=1)
    radius = float(np.sqrt(np.percentile(mahal_sq, 100.0 * (1.0 - alpha))))

    return center, cov, radius


def phase_confidence_band(
    result: CoherencyResult,
    *,
    alpha: float | None = None,
    phase_band_min_magnitude: float = 0.0,
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    r"""Pointwise circular confidence band on the bootstrap phase.

    Parameters
    ----------
    result : CoherencyResult
        Output of :func:`mfdb_coherency` with ``return_samples=True``.
    alpha : float, optional
        Significance level. Defaults to ``result.alpha``.
    phase_band_min_magnitude : float, optional
        If positive, frequencies whose ``|coherency| < phase_band_min_magnitude``
        get NaN bounds (``phase_hat`` is still returned). Default ``0.0``.

    Returns
    -------
    phase_hat, lower, upper : tuple of NDArray[np.floating]
        Each of shape ``(n_frequencies,)``; all in ``(-\pi, \pi]``.

    Raises
    ------
    ValueError
        If ``result.bootstrap_samples`` is ``None``, ``alpha`` is invalid,
        ``phase_band_min_magnitude`` is negative, or the result arrays have
        inconsistent shapes.

    Notes
    -----
    For each frequency the band is computed by:

    1. ``phase_hat = np.angle(result.coherency)``.
    2. Centering each replicate phase around ``phase_hat`` via
       ``delta = np.angle(np.exp(1j * (phase_samples - phase_hat)))`` to map
       deviations into ``(-\pi, \pi]`` *relative to* the point estimate.
    3. Taking the standard ``(\alpha/2, 1 - \alpha/2)`` percentiles of
       ``delta``.
    4. Adding the percentile deviations back to ``phase_hat`` and re-wrapping.

    The centering step is required: a naive percentile of
    :func:`numpy.angle` of the bootstrap samples produces nonsensical
    intervals when the true phase is near :math:`\pm\pi`.
    """
    if result.bootstrap_samples is None:
        raise ValueError(
            "phase_confidence_band requires bootstrap_samples; call "
            "mfdb_coherency with return_samples=True."
        )
    if alpha is None:
        alpha = result.alpha
    _validate_alpha(alpha)
    if phase_band_min_magnitude < 0.0:
        raise ValueError(f"phase_band_min_magnitude must be >= 0, got {phase_band_min_magnitude}.")

    coherency = np.asarray(result.coherency)
    samples = np.asarray(result.bootstrap_samples)
    frequencies = np.asarray(result.frequencies)
    if coherency.ndim != 1:
        raise ValueError(f"coherency must be 1-D, got shape {coherency.shape}.")
    if frequencies.shape != coherency.shape:
        raise ValueError(
            "frequencies and coherency must have matching shape, got "
            f"{frequencies.shape} and {coherency.shape}."
        )
    if samples.ndim != 2:
        raise ValueError(f"bootstrap_samples must be 2-D, got shape {samples.shape}.")
    if samples.shape[1] != coherency.shape[0]:
        raise ValueError(
            "bootstrap_samples second dimension must match coherency length, got "
            f"{samples.shape[1]} and {coherency.shape[0]}."
        )

    phase_hat = np.angle(coherency)
    phase_samples = np.angle(samples)

    delta = np.angle(np.exp(1j * (phase_samples - phase_hat[np.newaxis, :])))
    lower_delta = np.percentile(delta, 100.0 * (alpha / 2.0), axis=0)
    upper_delta = np.percentile(delta, 100.0 * (1.0 - alpha / 2.0), axis=0)

    lower = np.angle(np.exp(1j * (phase_hat + lower_delta)))
    upper = np.angle(np.exp(1j * (phase_hat + upper_delta)))

    if phase_band_min_magnitude > 0.0:
        too_low = np.abs(coherency) < phase_band_min_magnitude
        lower = np.where(too_low, np.nan, lower)
        upper = np.where(too_low, np.nan, upper)

    return phase_hat, lower, upper


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _bivariate_mfdb_bootstrap(
    signal_x: NDArray[np.floating],
    signal_y: NDArray[np.floating],
    *,
    fs: float,
    n_iterations: int,
    time_half_bandwidth: float,
    n_tapers: int | None,
    rng: np.random.Generator | int | None,
) -> tuple[NDArray[np.floating], NDArray[np.complexfloating], NDArray[np.complexfloating]]:
    """Run the shared bivariate MFDB pipeline and return bootstrap CSMs.

    Returns
    -------
    frequencies : NDArray[np.floating]
        Shape ``(n_frequencies,)``.
    csm : NDArray[np.complexfloating]
        Cross-spectral matrix from observed data. Shape ``(n_frequencies, 2, 2)``.
    csm_boot : NDArray[np.complexfloating]
        Bootstrap cross-spectral matrices. Shape ``(n_iterations, n_frequencies, 2, 2)``.

    Raises
    ------
    ValueError
        If the two signals do not have identical shape or ``n_iterations < 1``.
    """
    _validate_n_iterations(n_iterations)
    if signal_x.shape != signal_y.shape:
        raise ValueError(
            "signal_x and signal_y must have identical shape, got "
            f"{signal_x.shape} and {signal_y.shape}."
        )
    generator = _as_generator(rng)
    signals = np.stack([signal_x, signal_y], axis=0)
    frequencies, eigencoeffs = multitaper_eigencoefficients(
        signals,
        fs=fs,
        time_half_bandwidth=time_half_bandwidth,
        n_tapers=n_tapers,
    )
    csm = cross_spectral_matrix(eigencoeffs)
    csm_inv_sqrt = matrix_fractional_power(csm, power=-0.5)
    csm_sqrt = matrix_fractional_power(csm, power=0.5)
    residuals = whiten_eigencoefficients(eigencoeffs, csm_inv_sqrt)
    std_residuals = standardize_residuals(residuals)
    bootstrap_eigencoeffs = bootstrap_eigencoefficients(
        generator, std_residuals, csm_sqrt, n_iterations
    )
    return frequencies, csm, _bootstrap_csm(bootstrap_eigencoeffs)


def _coherence_ci_signed(
    csm: NDArray[np.complexfloating],
    csm_boot: NDArray[np.complexfloating],
    alpha: float,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    r"""Phase-corrected coherence CI via signed projection of the cross-spectrum.

    Projects each bootstrap cross-spectrum sample onto the unit direction of
    the point-estimate cross-spectrum, then normalises by the bootstrap
    auto-spectral product to obtain a signed square-root-of-coherence quantity
    :math:`q^{*(b)}`.  Clipping :math:`q^{*(b)}` to :math:`[0,1]` before
    squaring maps samples on the wrong side of the complex plane to zero,
    eliminating the positive bias in the CI lower bound at near-null coherence.

    Equivalent to projecting the bootstrap *coherency* onto the direction of
    the point-estimate coherency, since
    :math:`\hat{S}_{XY}/|\hat{S}_{XY}| = \hat{\gamma}/|\hat{\gamma}|`
    (the auto-spectrum factors cancel in the unit vector).

    Parameters
    ----------
    csm : NDArray[np.complexfloating]
        Point-estimate cross-spectral matrix. Shape ``(n_frequencies, 2, 2)``.
    csm_boot : NDArray[np.complexfloating]
        Bootstrap cross-spectral matrices. Shape
        ``(n_iterations, n_frequencies, 2, 2)``.
    alpha : float
        Two-sided significance level.

    Returns
    -------
    ci_lower, ci_upper : NDArray[np.floating]
        Each shape ``(n_frequencies,)``, values in ``[0, 1]``.
    """
    s_xy_hat = csm[..., 0, 1]  # (n_freq,)
    hat_unit = s_xy_hat / np.maximum(np.abs(s_xy_hat), _EIGENVALUE_FLOOR)
    # Signed projected cross-spectrum: Re[S_xy*(b) * conj(ê)]
    p_boot = np.real(csm_boot[..., 0, 1] * np.conj(hat_unit))  # (n_iter, n_freq)
    # Divide by bootstrap auto-spectral sqrt to get signed sqrt(coherence)
    auto_denom = np.sqrt(
        np.maximum(
            np.real(csm_boot[..., 0, 0]) * np.real(csm_boot[..., 1, 1]),
            _EIGENVALUE_FLOOR,
        )
    )
    q_boot = p_boot / auto_denom  # (n_iter, n_freq)
    ci_lower = np.clip(np.percentile(q_boot, 100.0 * alpha / 2.0, axis=0), 0.0, 1.0) ** 2
    ci_upper = np.clip(np.percentile(q_boot, 100.0 * (1.0 - alpha / 2.0), axis=0), 0.0, 1.0) ** 2
    return ci_lower, ci_upper


def _validate_n_iterations(n_iterations: int) -> None:
    """Validate the requested number of bootstrap replicates."""
    if n_iterations < 1:
        raise ValueError(f"n_iterations must be >= 1, got {n_iterations}.")


def _validate_alpha(alpha: float) -> None:
    """Validate a two-sided confidence-interval significance level."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in the open interval (0, 1), got {alpha}.")


def _coherence_from_csm(csm: NDArray[np.complexfloating]) -> NDArray[np.floating]:
    r"""Compute magnitude-squared coherence from a stack of 2x2 CSMs.

    ``csm`` may have any leading batch dimensions; the last two axes are
    interpreted as the :math:`2 \times 2` matrix. The denominator is floored
    by ``_EIGENVALUE_FLOOR`` to guard against division by zero at frequencies
    where one auto-spectrum vanishes, and the result is clipped to
    :math:`[0, 1]` to suppress floating-point excursions slightly above unity
    that can occur for nearly-singular cross-spectral matrices.
    """
    s_xx = np.real(csm[..., 0, 0])
    s_yy = np.real(csm[..., 1, 1])
    s_xy = csm[..., 0, 1]
    denom = np.maximum(s_xx * s_yy, _EIGENVALUE_FLOOR)
    return np.clip((np.abs(s_xy) ** 2) / denom, 0.0, 1.0)


def _coherency_from_csm(
    csm: NDArray[np.complexfloating],
) -> NDArray[np.complexfloating]:
    r"""Compute complex coherency from a stack of 2x2 cross-spectral matrices.

    ``csm`` may have any leading batch dimensions; the last two axes are
    interpreted as the :math:`2 \times 2` matrix. The auto-spectrum product
    is floored by ``_EIGENVALUE_FLOOR`` before the square root to guard
    against division by zero where one auto-spectrum vanishes; no magnitude
    clipping is applied (the result is complex, with magnitude in
    :math:`[0, 1]` up to floating roundoff).

    Returns
    -------
    NDArray[np.complexfloating]
        Complex coherency. Shape ``csm.shape[:-2]``.
    """
    s_xx = np.real(csm[..., 0, 0])
    s_yy = np.real(csm[..., 1, 1])
    s_xy = csm[..., 0, 1]
    denom = np.sqrt(np.maximum(s_xx * s_yy, _EIGENVALUE_FLOOR))
    return s_xy / denom


def _summarize(
    frequencies: NDArray[np.floating],
    point_estimate: NDArray[np.floating],
    bootstrap_samples: NDArray[np.floating],
    alpha: float,
    return_samples: bool,
) -> MFDBResult:
    """Assemble an :class:`MFDBResult` from bootstrap output."""
    lower_q = 100.0 * (alpha / 2.0)
    upper_q = 100.0 * (1.0 - alpha / 2.0)
    ci_lower = np.percentile(bootstrap_samples, lower_q, axis=0)
    ci_upper = np.percentile(bootstrap_samples, upper_q, axis=0)
    return MFDBResult(
        frequencies=frequencies,
        point_estimate=point_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        bootstrap_samples=bootstrap_samples if return_samples else None,
    )


def _summarize_coherency(
    frequencies: NDArray[np.floating],
    coherency: NDArray[np.complexfloating],
    bootstrap_samples: NDArray[np.complexfloating],
    alpha: float,
    return_samples: bool,
) -> CoherencyResult:
    """Assemble a :class:`CoherencyResult` from bootstrap output."""
    return CoherencyResult(
        frequencies=frequencies,
        coherency=coherency,
        bootstrap_samples=bootstrap_samples if return_samples else None,
        alpha=alpha,
    )
