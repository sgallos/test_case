"""JAX backend for the MFDB procedure.

Optional. Available when the ``jax`` extra is installed
(``uv sync --extra jax`` or ``pip install mfdb[jax]``). The API mirrors
:mod:`mfdb.core` but takes :class:`jax.Array` PRNG keys instead of NumPy
:class:`numpy.random.Generator` instances. The functions are pure and
amenable to :func:`jax.jit`, :func:`jax.vmap`, and :func:`jax.grad`, with the
exception of :func:`multitaper_eigencoefficients`, which calls into SciPy to
compute the DPSS tapers (host-side, one-shot).

Notes
-----
The matrix square roots used here go via :func:`jax.numpy.linalg.eigh`. For
small Hermitian matrices on CPU this is well-conditioned and fast; on GPU/TPU
it remains the canonical approach for ``2 x 2`` cross-spectral matrices.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from scipy.signal.windows import dpss

from .core import MFDBResult

__all__ = [
    "MFDBResult",
    "bootstrap_eigencoefficients",
    "cross_spectral_matrix",
    "matrix_fractional_power",
    "mfdb_coherence",
    "mfdb_spectrum",
    "multitaper_eigencoefficients",
    "standardize_residuals",
    "whiten_eigencoefficients",
]


_EIGENVALUE_FLOOR: float = 1e-12


# ---------------------------------------------------------------------------
# Stage 1 -- multitaper eigencoefficients
# ---------------------------------------------------------------------------


def multitaper_eigencoefficients(
    signals: jax.Array,
    *,
    fs: float,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute multitaper eigencoefficients of one or more aligned real signals.

    Mirror of :func:`mfdb.core.multitaper_eigencoefficients`. The DPSS tapers are
    computed once on the host (via :func:`scipy.signal.windows.dpss`) and
    transferred to the JAX device.

    Parameters
    ----------
    signals : jax.Array
        Real signals. Shape ``(n_time,)`` or ``(n_signals, n_time)``.
    fs : float
        Sampling rate in Hz.
    time_half_bandwidth : float, optional
        Time-half-bandwidth product. Default ``4.0``.
    n_tapers : int, optional
        Number of DPSS tapers; defaults to ``int(2 * NW) - 1``.

    Returns
    -------
    frequencies : jax.Array
        Shape ``(n_frequencies,)`` with ``n_frequencies = n_time // 2 + 1``.
    eigencoefficients : jax.Array
        Shape ``(n_signals, n_tapers, n_frequencies)``.
    """
    if signals.ndim == 1:
        signals = signals[jnp.newaxis, :]
    elif signals.ndim != 2:
        raise ValueError(
            f"signals must be 1-D or 2-D, got {signals.ndim}-D array of shape {signals.shape}."
        )

    n_time = int(signals.shape[1])

    if n_tapers is None:
        n_tapers = int(2 * time_half_bandwidth) - 1
    if n_tapers < 1:
        raise ValueError(f"n_tapers must be >= 1, got {n_tapers}.")
    if n_tapers >= 2 * time_half_bandwidth:
        raise ValueError(
            f"n_tapers ({n_tapers}) must be strictly less than "
            f"2 * time_half_bandwidth ({2 * time_half_bandwidth})."
        )

    tapers = jnp.asarray(dpss(n_time, time_half_bandwidth, n_tapers))
    tapered = signals[:, jnp.newaxis, :] * tapers[jnp.newaxis, :, :]
    eigencoeffs = jnp.fft.rfft(tapered, axis=-1)
    frequencies = jnp.fft.rfftfreq(n_time, d=1.0 / fs)
    return frequencies, eigencoeffs


# ---------------------------------------------------------------------------
# Stage 2 -- cross-spectral matrix and whitening
# ---------------------------------------------------------------------------


def cross_spectral_matrix(eigencoeffs: jax.Array) -> jax.Array:
    """JAX mirror of :func:`mfdb.core.cross_spectral_matrix`."""
    n_tapers = eigencoeffs.shape[1]
    j = jnp.transpose(eigencoeffs, (2, 0, 1))
    j_h = jnp.conj(jnp.swapaxes(j, -1, -2))
    return (j @ j_h) / n_tapers


def matrix_fractional_power(
    matrices: jax.Array,
    power: float,
    *,
    eigenvalue_floor: float = _EIGENVALUE_FLOOR,
) -> jax.Array:
    """JAX mirror of :func:`mfdb.core.matrix_fractional_power`."""
    eigenvalues, eigenvectors = jnp.linalg.eigh(matrices)
    eigenvalues = jnp.maximum(eigenvalues, eigenvalue_floor)
    n = matrices.shape[-1]
    diag_power = (eigenvalues**power)[..., jnp.newaxis] * jnp.eye(n)
    eigenvectors_h = jnp.conj(jnp.swapaxes(eigenvectors, -1, -2))
    return eigenvectors @ diag_power @ eigenvectors_h


def whiten_eigencoefficients(eigencoeffs: jax.Array, csm_inv_sqrt: jax.Array) -> jax.Array:
    """JAX mirror of :func:`mfdb.core.whiten_eigencoefficients`."""
    j = jnp.transpose(eigencoeffs, (2, 1, 0))
    j_vecs = j[..., jnp.newaxis]
    csm_expanded = csm_inv_sqrt[:, jnp.newaxis, :, :]
    residuals = csm_expanded @ j_vecs
    return jnp.squeeze(residuals, axis=-1)


def standardize_residuals(residuals: jax.Array, *, epsilon: float = _EIGENVALUE_FLOOR) -> jax.Array:
    """JAX mirror of :func:`mfdb.core.standardize_residuals`."""
    mean = jnp.mean(residuals, axis=(0, 1), keepdims=True)
    std = jnp.std(residuals, axis=(0, 1), keepdims=True)
    return (residuals - mean) / (std + epsilon)


# ---------------------------------------------------------------------------
# Stage 3 -- bootstrap resampling
# ---------------------------------------------------------------------------


def bootstrap_eigencoefficients(
    key: jax.Array,
    standardized_residuals: jax.Array,
    csm_sqrt: jax.Array,
    n_iterations: int,
) -> jax.Array:
    """JAX mirror of :func:`mfdb.core.bootstrap_eigencoefficients`."""
    _validate_n_iterations(n_iterations)
    n_frequencies, n_tapers, n_signals = standardized_residuals.shape
    flat = standardized_residuals.reshape(-1, n_signals)
    sampled_idx = jax.random.randint(
        key,
        shape=(n_iterations, n_frequencies, n_tapers),
        minval=0,
        maxval=flat.shape[0],
    )
    resampled = flat[sampled_idx]
    resampled_vecs = resampled[..., jnp.newaxis]
    csm_expanded = csm_sqrt[jnp.newaxis, :, jnp.newaxis, :, :]
    j_boot = csm_expanded @ resampled_vecs
    return jnp.squeeze(j_boot, axis=-1)


def _bootstrap_csm(bootstrap_eigencoeffs: jax.Array) -> jax.Array:
    """JAX equivalent of :func:`mfdb.core._bootstrap_csm`."""
    n_tapers = bootstrap_eigencoeffs.shape[-2]
    j = jnp.swapaxes(bootstrap_eigencoeffs, -1, -2)
    return (j @ jnp.conj(bootstrap_eigencoeffs)) / n_tapers


def _coherence_from_csm(csm: jax.Array) -> jax.Array:
    """JAX equivalent of :func:`mfdb.core._coherence_from_csm`.

    Includes the same denominator floor and ``[0, 1]`` clip as the NumPy
    implementation so JAX outputs match within float64 precision.
    """
    s_xx = jnp.real(csm[..., 0, 0])
    s_yy = jnp.real(csm[..., 1, 1])
    s_xy = csm[..., 0, 1]
    denom = jnp.maximum(s_xx * s_yy, _EIGENVALUE_FLOOR)
    return jnp.clip((jnp.abs(s_xy) ** 2) / denom, 0.0, 1.0)


# ---------------------------------------------------------------------------
# High-level entry points
# ---------------------------------------------------------------------------


def mfdb_spectrum(
    signal: jax.Array,
    *,
    fs: float,
    key: jax.Array,
    n_iterations: int = 1000,
    alpha: float = 0.05,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
    return_samples: bool = False,
) -> MFDBResult:
    """JAX mirror of :func:`mfdb.core.mfdb_spectrum`."""
    _validate_n_iterations(n_iterations)
    _validate_alpha(alpha)
    frequencies, eigencoeffs = multitaper_eigencoefficients(
        signal,
        fs=fs,
        time_half_bandwidth=time_half_bandwidth,
        n_tapers=n_tapers,
    )
    csm = cross_spectral_matrix(eigencoeffs)
    csm_inv_sqrt = matrix_fractional_power(csm, power=-0.5)
    csm_sqrt = matrix_fractional_power(csm, power=0.5)
    point_estimate = jnp.real(csm[:, 0, 0])
    residuals = whiten_eigencoefficients(eigencoeffs, csm_inv_sqrt)
    std_residuals = standardize_residuals(residuals)
    bootstrap_eigencoeffs = bootstrap_eigencoefficients(key, std_residuals, csm_sqrt, n_iterations)
    csm_boot = _bootstrap_csm(bootstrap_eigencoeffs)
    samples = jnp.real(csm_boot[..., 0, 0])
    return _summarize(frequencies, point_estimate, samples, alpha, return_samples)


def mfdb_coherence(
    signal_x: jax.Array,
    signal_y: jax.Array,
    *,
    fs: float,
    key: jax.Array,
    n_iterations: int = 1000,
    alpha: float = 0.05,
    time_half_bandwidth: float = 4.0,
    n_tapers: int | None = None,
    return_samples: bool = False,
) -> MFDBResult:
    """JAX mirror of :func:`mfdb.core.mfdb_coherence`."""
    _validate_n_iterations(n_iterations)
    _validate_alpha(alpha)
    if signal_x.shape != signal_y.shape:
        raise ValueError(
            "signal_x and signal_y must have identical shape, got "
            f"{signal_x.shape} and {signal_y.shape}."
        )
    signals = jnp.stack([signal_x, signal_y], axis=0)
    frequencies, eigencoeffs = multitaper_eigencoefficients(
        signals,
        fs=fs,
        time_half_bandwidth=time_half_bandwidth,
        n_tapers=n_tapers,
    )
    csm = cross_spectral_matrix(eigencoeffs)
    csm_inv_sqrt = matrix_fractional_power(csm, power=-0.5)
    csm_sqrt = matrix_fractional_power(csm, power=0.5)
    point_estimate = _coherence_from_csm(csm)
    residuals = whiten_eigencoefficients(eigencoeffs, csm_inv_sqrt)
    std_residuals = standardize_residuals(residuals)
    bootstrap_eigencoeffs = bootstrap_eigencoefficients(key, std_residuals, csm_sqrt, n_iterations)
    csm_boot = _bootstrap_csm(bootstrap_eigencoeffs)
    samples = _coherence_from_csm(csm_boot)
    return _summarize(frequencies, point_estimate, samples, alpha, return_samples)


def _validate_n_iterations(n_iterations: int) -> None:
    """Validate the requested number of bootstrap replicates."""
    if n_iterations < 1:
        raise ValueError(f"n_iterations must be >= 1, got {n_iterations}.")


def _validate_alpha(alpha: float) -> None:
    """Validate a two-sided confidence-interval significance level."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in the open interval (0, 1), got {alpha}.")


def _summarize(
    frequencies: jax.Array,
    point_estimate: jax.Array,
    bootstrap_samples: jax.Array,
    alpha: float,
    return_samples: bool,
) -> MFDBResult:
    """Assemble an :class:`MFDBResult` from bootstrap output."""
    lower_q = 100.0 * (alpha / 2.0)
    upper_q = 100.0 * (1.0 - alpha / 2.0)
    ci_lower = jnp.percentile(bootstrap_samples, lower_q, axis=0)
    ci_upper = jnp.percentile(bootstrap_samples, upper_q, axis=0)
    return MFDBResult(
        frequencies=frequencies,
        point_estimate=point_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        bootstrap_samples=bootstrap_samples if return_samples else None,
    )
