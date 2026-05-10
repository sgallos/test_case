"""Synthetic data generators and theoretical spectra for evaluating MFDB.

Two stochastic processes are provided:

- :func:`generate_ar_process` -- a univariate autoregressive process. The
  coefficient set used by Kim, Ba & Brown (2018) [1]_ for their Fig. 1
  simulation is exposed as :data:`KIM_BA_BROWN_AR6_COEFFICIENTS`.
- :func:`generate_var1_process` -- a bivariate vector autoregressive process
  used to validate the bivariate MFDB extension for spectral coherence. The
  coefficient matrix from the derivation document is exposed as
  :data:`DERIVATION_VAR1_MATRIX`.

The corresponding theoretical spectrum and coherence functions allow
simulation outputs to be compared against ground truth.

References
----------
.. [1] Kim, S.-E., Ba, D., & Brown, E. N. (2018). A Multitaper Frequency-Domain
       Bootstrap Method. *IEEE Signal Processing Letters*, 25(12), 1805-1809.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls

from ._random_utils import as_generator as _as_generator

__all__ = [
    "DERIVATION_VAR1_MATRIX",
    "KIM_BA_BROWN_AR6_COEFFICIENTS",
    "ar_spectrum",
    "common_oscillator_coherence",
    "factor_ar_polynomial",
    "generate_ar_process",
    "generate_common_oscillator_signals",
    "generate_phase_lag_signals",
    "generate_three_rhythm_bivariate",
    "generate_var1_process",
    "three_rhythm_coherence",
    "three_rhythm_marginal_spectrum",
    "tune_band_variances",
    "var1_coherence",
    "var1_spectral_density",
]


KIM_BA_BROWN_AR6_COEFFICIENTS: NDArray[np.floating] = np.array(
    [3.9515, -7.8885, 9.7340, -7.7435, 3.8078, -0.9472]
)
r"""AR(6) coefficients of Kim, Ba & Brown (2018), Eq. 12.

Drives the recursion

.. math::

    x_t = \sum_{k=1}^{6} \phi_k\, x_{t-k} + v_t,
    \quad v_t \sim \mathcal{N}(0, 1),

with :math:`(\phi_1, \ldots, \phi_6) =
(3.9515,\ -7.8885,\ 9.7340,\ -7.7435,\ 3.8078,\ -0.9472)`.
This process generates Fig. 1 of the source paper.
"""


DERIVATION_VAR1_MATRIX: NDArray[np.floating] = np.array([[0.5, 0.0], [0.8, 0.5]])
r"""VAR(1) coefficient matrix used to evaluate the bivariate MFDB extension.

.. math::

    \mathbf{A} = \begin{bmatrix} 0.5 & 0.0 \\ 0.8 & 0.5 \end{bmatrix},

representing a strong directional coupling :math:`X \to Y` with comparable
diagonal autoregressive dynamics for each channel.
"""


# ---------------------------------------------------------------------------
# Time-domain generators
# ---------------------------------------------------------------------------


def generate_ar_process(
    coefficients: NDArray[np.floating],
    n_time: int,
    *,
    innovation_std: float = 1.0,
    burnin: int = 0,
    rng: np.random.Generator | int | None = None,
) -> NDArray[np.floating]:
    r"""Generate samples from an AR(p) process driven by white Gaussian noise.

    The recursion is
    :math:`x_t = \sum_{k=1}^{p} \phi_k\, x_{t-k} + v_t`, with
    :math:`v_t \sim \mathcal{N}(0, \sigma^2)`.

    Parameters
    ----------
    coefficients : NDArray[np.floating]
        Autoregressive coefficients :math:`(\phi_1, \ldots, \phi_p)`. Shape ``(p,)``.
    n_time : int
        Number of samples to return (excluding any burn-in).
    innovation_std : float, optional
        Standard deviation :math:`\sigma` of the white-noise innovations.
        Default ``1.0``.
    burnin : int, optional
        Additional samples generated and discarded at the start of the series.
        Default ``0`` (faithful reproduction of the source-paper simulation).
    rng : numpy.random.Generator, int, or None, optional
        Random source. ``int`` is interpreted as a seed.

    Returns
    -------
    NDArray[np.floating]
        Sampled time series. Shape ``(n_time,)``.

    Raises
    ------
    ValueError
        If ``n_time < 1`` or ``burnin < 0``.
    """
    if n_time < 1:
        raise ValueError(f"n_time must be >= 1, got {n_time}.")
    if burnin < 0:
        raise ValueError(f"burnin must be >= 0, got {burnin}.")

    coefficients = np.asarray(coefficients, dtype=float)
    p = coefficients.shape[0]
    generator = _as_generator(rng)

    total = burnin + n_time
    out = np.zeros(total + p)
    noise = generator.standard_normal(total) * innovation_std
    for t in range(total):
        # x_t = sum_k phi_k * x_{t-k}; out[t : t + p] are x_{t-p}, ..., x_{t-1};
        # reversing aligns with phi_1, ..., phi_p.
        out[t + p] = coefficients @ out[t : t + p][::-1] + noise[t]
    return out[p + burnin :]


def generate_var1_process(
    coefficient_matrix: NDArray[np.floating],
    n_time: int,
    *,
    innovation_cov: NDArray[np.floating] | None = None,
    burnin: int = 0,
    rng: np.random.Generator | int | None = None,
) -> NDArray[np.floating]:
    r"""Generate samples from a VAR(1) process driven by Gaussian noise.

    The recursion is
    :math:`\mathbf{x}_t = \mathbf{A} \mathbf{x}_{t-1} + \boldsymbol{\epsilon}_t`,
    with :math:`\boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0},
    \boldsymbol{\Sigma})`.

    Parameters
    ----------
    coefficient_matrix : NDArray[np.floating]
        VAR(1) coefficient matrix :math:`\mathbf{A}`. Shape
        ``(n_signals, n_signals)``.
    n_time : int
        Number of samples to return (excluding any burn-in).
    innovation_cov : NDArray[np.floating] or None, optional
        Innovation covariance :math:`\boldsymbol{\Sigma}`. Defaults to the
        identity.
    burnin : int, optional
        Additional samples generated and discarded at the start. Default ``0``.
    rng : numpy.random.Generator, int, or None, optional
        Random source. ``int`` is interpreted as a seed.

    Returns
    -------
    NDArray[np.floating]
        Sampled signals. Shape ``(n_signals, n_time)``. May be unpacked along
        the leading axis: ``x, y = generate_var1_process(...)``.

    Raises
    ------
    ValueError
        If shapes are inconsistent or ``n_time < 1`` or ``burnin < 0``.
    """
    if n_time < 1:
        raise ValueError(f"n_time must be >= 1, got {n_time}.")
    if burnin < 0:
        raise ValueError(f"burnin must be >= 0, got {burnin}.")

    A = np.asarray(coefficient_matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"coefficient_matrix must be square 2-D, got shape {A.shape}.")
    n_signals = A.shape[0]

    if innovation_cov is None:
        cov = np.eye(n_signals)
    else:
        cov = np.asarray(innovation_cov, dtype=float)
        if cov.shape != (n_signals, n_signals):
            raise ValueError(
                f"innovation_cov shape {cov.shape} does not match ({n_signals}, {n_signals})."
            )

    generator = _as_generator(rng)
    total = burnin + n_time
    state = np.zeros(n_signals)
    out = np.empty((total, n_signals))
    noise = generator.multivariate_normal(np.zeros(n_signals), cov, size=total)
    for t in range(total):
        state = A @ state + noise[t]
        out[t] = state
    return out[burnin:].T  # (n_signals, n_time)


def generate_common_oscillator_signals(
    n_time: int,
    *,
    fs: float,
    frequency: float,
    ar_pole_radius: float = 0.95,
    common_innovation_std: float = 1.0,
    private_noise_std: float = 1.0,
    burnin: int = 200,
    rng: np.random.Generator | int | None = None,
) -> NDArray[np.floating]:
    r"""Generate a pair of signals sharing a common narrowband oscillation.

    The common driver :math:`u_t` is an AR(2) process with complex-conjugate
    poles at :math:`r e^{\pm i 2\pi f_0 / f_s}`,

    .. math::

        u_t = 2 r \cos(2\pi f_0 / f_s)\, u_{t-1} - r^2\, u_{t-2} + \eta_t,
        \quad \eta_t \sim \mathcal{N}(0, \sigma_{\eta}^2),

    which produces a narrowband peak at :math:`f_0` whose width is controlled
    by :math:`r \to 1`. Each observed signal adds independent broadband noise:
    :math:`x_t = u_t + \varepsilon^x_t`, :math:`y_t = u_t + \varepsilon^y_t`,
    with :math:`\varepsilon^x_t, \varepsilon^y_t \sim \mathcal{N}(0,
    \sigma_{\varepsilon}^2)` mutually independent and independent of
    :math:`u_t`. This produces a clean theoretical coherence
    :math:`C_{XY}(f) = (S_u(f) / (S_u(f) + \sigma_{\varepsilon}^2))^2`
    that peaks sharply at :math:`f_0` and decays toward zero away from
    the peak.

    Parameters
    ----------
    n_time : int
        Number of samples to return (excluding burn-in).
    fs : float
        Sampling rate in Hz.
    frequency : float
        Centre frequency :math:`f_0` of the shared oscillation in Hz. Must
        satisfy :math:`0 < f_0 < f_s / 2`.
    ar_pole_radius : float, optional
        Modulus :math:`r` of the AR(2) poles. Larger values give a narrower,
        higher peak. Default ``0.95``.
    common_innovation_std : float, optional
        Standard deviation :math:`\sigma_{\eta}` of the AR(2) driving noise.
        Default ``1.0``.
    private_noise_std : float, optional
        Standard deviation :math:`\sigma_{\varepsilon}` of the per-channel
        broadband noise. Default ``1.0``. Setting this lower yields higher
        coherence at the peak.
    burnin : int, optional
        Samples generated and discarded at the start of the AR(2) common
        driver. Default ``200``.
    rng : numpy.random.Generator, int, or None, optional
        Random source.

    Returns
    -------
    NDArray[np.floating]
        Sampled signals. Shape ``(2, n_time)``. May be unpacked along the
        leading axis: ``x, y = generate_common_oscillator_signals(...)``.

    Raises
    ------
    ValueError
        If ``frequency`` is outside the open interval ``(0, fs/2)`` or
        ``ar_pole_radius`` is not in ``(0, 1)``.
    """
    if not 0.0 < frequency < fs / 2.0:
        raise ValueError(f"frequency must be in (0, fs/2) = (0, {fs / 2.0}), got {frequency}.")
    if not 0.0 < ar_pole_radius < 1.0:
        raise ValueError(f"ar_pole_radius must be in (0, 1), got {ar_pole_radius}.")

    cos_term = float(np.cos(2.0 * np.pi * frequency / fs))
    ar_coefficients = np.array([2.0 * ar_pole_radius * cos_term, -(ar_pole_radius**2)])
    common = generate_ar_process(
        ar_coefficients,
        n_time=n_time,
        innovation_std=common_innovation_std,
        burnin=burnin,
        rng=rng,
    )

    # Spawn independent child generators so private noise streams are
    # decorrelated from the common driver's stream regardless of the input seed.
    rng_x, rng_y = _as_generator(rng).spawn(2)
    eps_x = rng_x.standard_normal(n_time) * private_noise_std
    eps_y = rng_y.standard_normal(n_time) * private_noise_std
    return np.stack([common + eps_x, common + eps_y], axis=0)


def common_oscillator_coherence(
    frequencies: NDArray[np.floating],
    *,
    fs: float,
    frequency: float,
    ar_pole_radius: float = 0.95,
    common_innovation_std: float = 1.0,
    private_noise_std: float = 1.0,
) -> NDArray[np.floating]:
    r"""Theoretical magnitude-squared coherence of the common-oscillator pair.

    For the model :math:`x_t = u_t + \varepsilon^x_t`,
    :math:`y_t = u_t + \varepsilon^y_t` with independent broadband noise of
    variance :math:`\sigma_{\varepsilon}^2`, the coherence is

    .. math::

        C_{XY}(f) = \left(\frac{S_u(f)}{S_u(f) + \sigma_{\varepsilon}^2}\right)^2 ,

    where :math:`S_u(f)` is the AR(2) spectrum of the common driver.

    Parameters
    ----------
    frequencies : NDArray[np.floating]
        Frequencies in Hz at which to evaluate. Shape ``(n_frequencies,)``.
    fs : float
        Sampling rate in Hz.
    frequency : float
        Centre frequency :math:`f_0` of the shared oscillation.
    ar_pole_radius : float, optional
        AR(2) pole modulus. Default ``0.95``.
    common_innovation_std : float, optional
        Driving-noise standard deviation. Default ``1.0``.
    private_noise_std : float, optional
        Per-channel broadband noise standard deviation. Default ``1.0``.

    Returns
    -------
    NDArray[np.floating]
        Theoretical coherence in :math:`[0, 1]`. Shape ``(n_frequencies,)``.
    """
    cos_term = float(np.cos(2.0 * np.pi * frequency / fs))
    ar_coefficients = np.array([2.0 * ar_pole_radius * cos_term, -(ar_pole_radius**2)])
    spectrum_u = ar_spectrum(
        ar_coefficients,
        np.asarray(frequencies, dtype=float),
        fs=fs,
        innovation_variance=common_innovation_std**2,
    )
    return (spectrum_u / (spectrum_u + private_noise_std**2)) ** 2


def generate_phase_lag_signals(
    n_time: int,
    *,
    fs: float,
    frequency: float,
    lag_samples: int,
    ar_pole_radius: float = 0.95,
    common_innovation_std: float = 1.0,
    private_noise_std: float = 0.5,
    burnin: int = 200,
    rng: np.random.Generator | int | None = None,
) -> NDArray[np.floating]:
    r"""Generate a known-phase-lag bivariate pair from a common oscillator.

    Identical to :func:`generate_common_oscillator_signals` except channel
    ``y`` receives the common driver delayed by ``lag_samples`` integer
    samples relative to channel ``x``. With :func:`numpy.fft.rfft`'s
    :math:`\exp(-i 2\pi f n / N)` convention and the cross-spectrum
    :math:`S_{xy}(f) = (1/M) \sum_m J^x_m(f) J^y_m(f)^{*}`, the analytic
    phase is

    .. math::

        \arg S_{xy}(f) = +\frac{2\pi f \cdot \text{lag\_samples}}{f_s},

    matching the sign convention used by :func:`mfdb.core.mfdb_coherency`.

    Parameters
    ----------
    n_time : int
        Number of samples per channel to return.
    fs : float
        Sampling rate in Hz.
    frequency : float
        Centre frequency :math:`f_0` of the shared oscillation in Hz.
    lag_samples : int
        Non-negative integer-sample delay applied to channel ``y``.
    ar_pole_radius : float, optional
        Modulus of the AR(2) common-driver poles. Default ``0.95``.
    common_innovation_std : float, optional
        Standard deviation of the AR(2) driving noise. Default ``1.0``.
    private_noise_std : float, optional
        Per-channel broadband noise standard deviation. Default ``0.5``,
        chosen lower than the :func:`generate_common_oscillator_signals`
        default so peak coherence is high enough for the phase to be
        sharply resolved.
    burnin : int, optional
        Common-driver burn-in samples. Default ``200``.
    rng : numpy.random.Generator, int, or None, optional
        Random source.

    Returns
    -------
    NDArray[np.floating]
        Sampled signals. Shape ``(2, n_time)``.

    Raises
    ------
    ValueError
        If ``lag_samples`` is negative or non-integer, or if any underlying
        :func:`generate_common_oscillator_signals` precondition fails.
    """
    if not isinstance(lag_samples, (int, np.integer)) or lag_samples < 0:
        raise ValueError(f"lag_samples must be a non-negative int, got {lag_samples}.")

    pre_lag = generate_common_oscillator_signals(
        n_time + int(lag_samples),
        fs=fs,
        frequency=frequency,
        ar_pole_radius=ar_pole_radius,
        common_innovation_std=common_innovation_std,
        private_noise_std=private_noise_std,
        burnin=burnin,
        rng=rng,
    )
    x = pre_lag[0, int(lag_samples) :]
    y = pre_lag[1, :n_time]
    return np.stack([x, y], axis=0)


# ---------------------------------------------------------------------------
# Theoretical spectra
# ---------------------------------------------------------------------------


def ar_spectrum(
    coefficients: NDArray[np.floating],
    frequencies: NDArray[np.floating],
    *,
    fs: float,
    innovation_variance: float = 1.0,
) -> NDArray[np.floating]:
    r"""Theoretical power spectrum of an AR(p) process.

    .. math::

        S(f) = \sigma^2 \Big/
        \Big| 1 - \sum_{k=1}^{p} \phi_k e^{-i 2\pi f k / f_s} \Big|^2.

    Parameters
    ----------
    coefficients : NDArray[np.floating]
        Autoregressive coefficients. Shape ``(p,)``.
    frequencies : NDArray[np.floating]
        Frequencies in Hz at which to evaluate. Shape ``(n_frequencies,)``.
    fs : float
        Sampling rate in Hz.
    innovation_variance : float, optional
        Variance :math:`\sigma^2` of the innovations. Default ``1.0``.

    Returns
    -------
    NDArray[np.floating]
        Theoretical power spectrum. Shape ``(n_frequencies,)``.
    """
    coeffs = np.asarray(coefficients, dtype=float)
    p = coeffs.shape[0]
    freqs = np.asarray(frequencies, dtype=float)
    lags = np.arange(1, p + 1)
    # exponent[i, k-1] = -2 pi i f_i k / fs
    exp_term = np.exp(-2j * np.pi * np.outer(freqs / fs, lags))
    transfer = 1.0 - exp_term @ coeffs
    return innovation_variance / np.abs(transfer) ** 2


def var1_spectral_density(
    coefficient_matrix: NDArray[np.floating],
    frequencies: NDArray[np.floating],
    *,
    fs: float,
    innovation_cov: NDArray[np.floating] | None = None,
) -> NDArray[np.complexfloating]:
    r"""Theoretical cross-spectral density matrix of a VAR(1) process.

    .. math::

        \mathbf{S}(f) = \mathbf{H}(f) \boldsymbol{\Sigma} \mathbf{H}(f)^{H},
        \quad
        \mathbf{H}(f) = \big(\mathbf{I} - \mathbf{A} e^{-i 2\pi f / f_s}\big)^{-1}.

    Parameters
    ----------
    coefficient_matrix : NDArray[np.floating]
        VAR(1) coefficient matrix. Shape ``(n_signals, n_signals)``.
    frequencies : NDArray[np.floating]
        Frequencies in Hz. Shape ``(n_frequencies,)``.
    fs : float
        Sampling rate in Hz.
    innovation_cov : NDArray[np.floating] or None, optional
        Innovation covariance. Defaults to identity.

    Returns
    -------
    NDArray[np.complexfloating]
        Cross-spectral density. Shape ``(n_frequencies, n_signals, n_signals)``.
    """
    A = np.asarray(coefficient_matrix, dtype=float)
    n_signals = A.shape[0]
    cov = np.eye(n_signals) if innovation_cov is None else np.asarray(innovation_cov, dtype=float)
    freqs = np.asarray(frequencies, dtype=float)

    eye = np.eye(n_signals)
    phase = np.exp(-2j * np.pi * freqs / fs)  # (n_frequencies,)
    inv_arg = eye[np.newaxis, :, :] - A[np.newaxis, :, :] * phase[:, np.newaxis, np.newaxis]
    transfer = np.linalg.inv(inv_arg)
    transfer_h = np.conj(np.swapaxes(transfer, -1, -2))
    return transfer @ cov @ transfer_h


def var1_coherence(
    coefficient_matrix: NDArray[np.floating],
    frequencies: NDArray[np.floating],
    *,
    fs: float,
    innovation_cov: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    r"""Theoretical magnitude-squared coherence of a bivariate VAR(1) process.

    Parameters
    ----------
    coefficient_matrix : NDArray[np.floating]
        Bivariate VAR(1) coefficient matrix. Shape ``(2, 2)``.
    frequencies : NDArray[np.floating]
        Frequencies in Hz. Shape ``(n_frequencies,)``.
    fs : float
        Sampling rate in Hz.
    innovation_cov : NDArray[np.floating] or None, optional
        Innovation covariance. Defaults to identity.

    Returns
    -------
    NDArray[np.floating]
        Theoretical coherence in :math:`[0, 1]`. Shape ``(n_frequencies,)``.

    Raises
    ------
    ValueError
        If ``coefficient_matrix`` is not 2x2.
    """
    A = np.asarray(coefficient_matrix, dtype=float)
    if A.shape != (2, 2):
        raise ValueError(f"VAR(1) coefficient matrix must be 2x2, got {A.shape}.")
    csm = var1_spectral_density(A, frequencies, fs=fs, innovation_cov=innovation_cov)
    s_xx = np.real(csm[..., 0, 0])
    s_yy = np.real(csm[..., 1, 1])
    s_xy = csm[..., 0, 1]
    return (np.abs(s_xy) ** 2) / (s_xx * s_yy)


# ---------------------------------------------------------------------------
# Three-rhythm bivariate process (factored from an AR(p) parent)
# ---------------------------------------------------------------------------


def factor_ar_polynomial(
    coefficients: NDArray[np.floating],
) -> NDArray[np.floating]:
    r"""Factor an AR(p) polynomial into AR(2) pole pairs.

    The AR(p) characteristic polynomial in the AR pole space is
    :math:`A(z) = z^p - \sum_{k=1}^p \phi_k z^{p-k}`. For real coefficients
    its roots come in real values and complex-conjugate pairs. Stable AR
    processes have all roots strictly inside the unit disk. This helper
    returns one representative per conjugate pair, sorted by angle so the
    result is a deterministic (lowest, ..., highest) frequency ordering.

    Parameters
    ----------
    coefficients : NDArray[np.floating]
        Autoregressive coefficients :math:`(\phi_1, \ldots, \phi_p)` with
        even ``p``. Shape ``(p,)``.

    Returns
    -------
    NDArray[np.floating]
        Per-band ``(r, theta)`` array. Shape ``(p / 2, 2)``, with rows
        sorted by ``theta`` (ascending). For each band :math:`(r_i,
        \theta_i)` the corresponding AR(2) factor is
        :math:`1 - 2 r_i \cos\theta_i\, B + r_i^2 B^2`.

    Raises
    ------
    ValueError
        If ``p`` is odd, if the polynomial is unstable (any root has
        ``|z| >= 1``), or if any pole pair is real (``Im(z) == 0``).
    """
    coefficients = np.asarray(coefficients, dtype=float)
    p = coefficients.shape[0]
    if p % 2 != 0:
        raise ValueError(f"AR order must be even for AR(2) factorization, got p={p}.")

    poly = np.concatenate(([1.0], -coefficients))
    roots = np.roots(poly)

    if np.max(np.abs(roots)) >= 1.0:
        raise ValueError(
            f"AR polynomial is not stable; max |root| = {np.max(np.abs(roots)):.4f}. "
            "All AR poles must lie strictly inside the unit disk."
        )

    upper_half = roots[np.imag(roots) > 0.0]
    if upper_half.shape[0] != p // 2:
        raise ValueError(
            f"AR polynomial does not factor into {p // 2} complex-conjugate pairs "
            f"(found {upper_half.shape[0]} upper-half roots; AR(2) factorization "
            "requires every pole to be complex)."
        )

    upper_half = upper_half[np.argsort(np.angle(upper_half))]
    radii = np.abs(upper_half)
    angles = np.angle(upper_half)
    return np.column_stack([radii, angles])


def _validate_band_variances(
    band_variances: NDArray[np.floating],
    n_bands: int,
) -> NDArray[np.floating]:
    """Validate ``band_variances`` shape, finiteness, and non-negativity.

    Variances must be a finite, non-negative 1-D array of length
    ``n_bands``. Raises :class:`ValueError` otherwise.
    """
    band_variances = np.asarray(band_variances, dtype=float)
    if band_variances.shape != (n_bands,):
        raise ValueError(
            f"band_variances must have shape ({n_bands},), got {band_variances.shape}."
        )
    if not np.all(np.isfinite(band_variances)):
        raise ValueError(f"band_variances must be finite, got {band_variances}.")
    if np.any(band_variances < 0.0):
        raise ValueError(f"band_variances must be non-negative, got {band_variances}.")
    return band_variances


def _ar2_spectrum_per_band(
    bands: NDArray[np.floating],
    frequencies: NDArray[np.floating],
    *,
    fs: float,
) -> NDArray[np.floating]:
    """Return ``|A_i(e^{i 2pi f / fs})|^{-2}`` evaluated per band and frequency.

    Parameters
    ----------
    bands : NDArray[np.floating]
        ``(n_bands, 2)`` array of ``(r_i, theta_i)`` pole-pair parameters.
    frequencies : NDArray[np.floating]
        Frequencies in Hz. Shape ``(n_frequencies,)``.
    fs : float
        Sampling rate in Hz.

    Returns
    -------
    NDArray[np.floating]
        Band-wise inverse magnitude-squared. Shape ``(n_bands, n_frequencies)``.
    """
    omega = 2.0 * np.pi * np.asarray(frequencies, dtype=float) / fs
    z_inv = np.exp(-1j * omega)  # (n_frequencies,)
    z_inv2 = z_inv**2

    radii = bands[:, 0:1]  # (n_bands, 1)
    angles = bands[:, 1:2]
    cos_theta = np.cos(angles)

    # |A_i(omega)|^2 = |1 - 2 r_i cos(theta_i) z^{-1} + r_i^2 z^{-2}|^2
    a_of_omega = (
        1.0 - 2.0 * radii * cos_theta * z_inv[np.newaxis, :] + (radii**2) * z_inv2[np.newaxis, :]
    )
    return 1.0 / np.abs(a_of_omega) ** 2


def tune_band_variances(
    coefficients: NDArray[np.floating],
    *,
    fs: float = 1.0,
    innovation_variance: float = 1.0,
    n_freq: int = 4096,
) -> NDArray[np.floating]:
    r"""Find non-negative AR(2) variances whose sum-spectrum best fits AR(p).

    Solves the non-negative least-squares problem

    .. math::

        \min_{\sigma_i^2 \ge 0}
        \int_0^{f_s/2} \Bigl( \sum_i \tfrac{\sigma_i^2}{|A_i(f)|^2}
                              - \tfrac{\sigma_v^2}{|A(f)|^2} \Bigr)^{2} df,

    discretised on a uniform frequency grid with ``n_freq`` points.

    Parameters
    ----------
    coefficients : NDArray[np.floating]
        AR(p) coefficients with even ``p``.
    fs : float, optional
        Sampling rate. Default ``1.0``.
    innovation_variance : float, optional
        Parent AR(p) innovation variance :math:`\sigma_v^2`. Default ``1.0``.
    n_freq : int, optional
        Number of grid points used for the least-squares fit. Default ``4096``.

    Returns
    -------
    NDArray[np.floating]
        Per-band innovation variances :math:`(\sigma_1^2, \ldots, \sigma_{p/2}^2)`.
        Shape ``(p / 2,)``.

    Notes
    -----
    The exact AR(p) spectrum cannot be reproduced by a sum of independent
    AR(2) processes when the AR(p) factors share a single white innovation
    -- the constraint is over-determined as a function of frequency. This
    least-squares fit is the closest achievable approximation; the residual
    is small when the AR(2) peaks are well separated.
    """
    bands = factor_ar_polynomial(coefficients)
    frequencies = np.linspace(0.0, fs / 2.0, n_freq, endpoint=False)
    band_predictors = _ar2_spectrum_per_band(bands, frequencies, fs=fs)  # (n_bands, n_freq)

    # Target: AR(p) spectrum sigma_v^2 / |A(omega)|^2 evaluated on the same grid.
    omega = 2.0 * np.pi * frequencies / fs
    z_inv_powers = np.array([np.exp(-1j * k * omega) for k in range(coefficients.shape[0] + 1)])
    a_full_coeffs = np.concatenate(([1.0], -np.asarray(coefficients, dtype=float)))
    a_omega = a_full_coeffs @ z_inv_powers
    target_ar = innovation_variance / np.abs(a_omega) ** 2

    # Non-negative least-squares fit on a uniform-weight grid.
    a_matrix = band_predictors.T  # (n_freq, n_bands)
    sigmas_sq, _ = nnls(a_matrix, target_ar)
    if np.any(sigmas_sq <= 0):
        # Replace any exact zeros with a small positive floor so downstream
        # RNGs do not collapse to a degenerate per-band noise.
        sigmas_sq = np.maximum(sigmas_sq, 1e-6 * sigmas_sq.max())
    return sigmas_sq


def three_rhythm_marginal_spectrum(
    coefficients: NDArray[np.floating],
    frequencies: NDArray[np.floating],
    *,
    fs: float,
    band_variances: NDArray[np.floating] | None = None,
    innovation_variance: float = 1.0,
) -> NDArray[np.floating]:
    r"""Theoretical marginal spectrum of the three-rhythm bivariate process.

    Returns :math:`S(f) = \sum_i \sigma_i^2 / |A_i(f)|^2`, the spectrum of
    each channel of the bivariate process built by summing AR(2) rhythms
    with independent innovations.

    Parameters
    ----------
    coefficients : NDArray[np.floating]
        AR(p) parent coefficients (used to derive the AR(2) factors).
    frequencies : NDArray[np.floating]
        Evaluation frequencies in Hz. Shape ``(n_frequencies,)``.
    fs : float
        Sampling rate.
    band_variances : NDArray[np.floating] or None, optional
        Per-band innovation variances :math:`\sigma_i^2`. If ``None``, the
        variances are tuned by :func:`tune_band_variances`.
    innovation_variance : float, optional
        Innovation variance passed to the variance tuner if
        ``band_variances`` is ``None``.

    Returns
    -------
    NDArray[np.floating]
        Marginal spectrum. Shape ``(n_frequencies,)``.
    """
    bands = factor_ar_polynomial(coefficients)
    if band_variances is None:
        band_variances = tune_band_variances(
            coefficients, fs=fs, innovation_variance=innovation_variance
        )
    band_variances = _validate_band_variances(band_variances, bands.shape[0])
    band_predictors = _ar2_spectrum_per_band(bands, frequencies, fs=fs)
    return band_variances @ band_predictors


def three_rhythm_coherence(
    coefficients: NDArray[np.floating],
    frequencies: NDArray[np.floating],
    band_correlations: NDArray[np.floating],
    *,
    fs: float,
    band_variances: NDArray[np.floating] | None = None,
    innovation_variance: float = 1.0,
) -> NDArray[np.floating]:
    r"""Theoretical magnitude-squared coherence of the three-rhythm bivariate process.

    With per-band innovation correlations :math:`\rho_i` and variances
    :math:`\sigma_i^2`, the cross-spectrum is
    :math:`S_{xy}(f) = \sum_i \rho_i \sigma_i^2 / |A_i(f)|^2` and the
    marginal :math:`S_{xx}(f) = S_{yy}(f) = \sum_i \sigma_i^2 / |A_i(f)|^2`,
    so :math:`C_{xy}(f) = |S_{xy}(f)|^2 / (S_{xx}(f)\, S_{yy}(f))`.

    Near a well-separated AR(2) peak :math:`f_i`, one band dominates and
    :math:`C_{xy}(f_i) \approx \rho_i^2`.

    Parameters
    ----------
    coefficients : NDArray[np.floating]
        AR(p) parent coefficients.
    frequencies : NDArray[np.floating]
        Evaluation frequencies.
    band_correlations : NDArray[np.floating]
        Per-band innovation correlations :math:`\rho_i \in [-1, 1]`. Shape
        ``(n_bands,)``.
    fs : float
        Sampling rate.
    band_variances : NDArray[np.floating] or None, optional
        Per-band innovation variances. Tuned automatically if ``None``.
    innovation_variance : float, optional
        Parent innovation variance, used only when ``band_variances`` is
        ``None``.

    Returns
    -------
    NDArray[np.floating]
        Theoretical coherence in :math:`[0, 1]`. Shape ``(n_frequencies,)``.
    """
    bands = factor_ar_polynomial(coefficients)
    correlations = np.asarray(band_correlations, dtype=float)
    if correlations.shape != (bands.shape[0],):
        raise ValueError(
            f"band_correlations must have shape ({bands.shape[0]},), got {correlations.shape}."
        )
    if np.any(np.abs(correlations) > 1.0):
        raise ValueError("band_correlations must lie in [-1, 1].")

    if band_variances is None:
        band_variances = tune_band_variances(
            coefficients, fs=fs, innovation_variance=innovation_variance
        )
    band_variances = _validate_band_variances(band_variances, bands.shape[0])
    band_predictors = _ar2_spectrum_per_band(bands, frequencies, fs=fs)

    s_xx = band_variances @ band_predictors
    s_xy = (band_variances * correlations) @ band_predictors
    return s_xy**2 / (s_xx * s_xx)


def generate_three_rhythm_bivariate(
    n_time: int,
    *,
    fs: float,
    coefficients: NDArray[np.floating] = KIM_BA_BROWN_AR6_COEFFICIENTS,
    band_correlations: tuple[float, ...] | NDArray[np.floating] = (0.3, 0.0, 0.95),
    band_variances: NDArray[np.floating] | None = None,
    innovation_variance: float = 1.0,
    burnin: int = 500,
    rng: np.random.Generator | int | None = None,
) -> NDArray[np.floating]:
    r"""Bivariate process built as a sum of correlated AR(2) rhythms.

    Each rhythm is the AR(2) factor of a parent AR(p) polynomial driven
    by per-band bivariate Gaussian innovations:

    .. math::

        \begin{pmatrix} \varepsilon_{i,t}^x \\ \varepsilon_{i,t}^y \end{pmatrix}
        \sim \mathcal{N}\!\left( \mathbf{0},\,
            \sigma_i^2 \begin{bmatrix} 1 & \rho_i \\ \rho_i & 1 \end{bmatrix}
        \right) ,

    independent across bands and time. Each channel is filtered through
    :math:`1/A_i(B)` and the rhythms are summed:

    .. math::
        x_t = \sum_i \frac{1}{A_i(B)}\, \varepsilon_{i,t}^x , \qquad
        y_t = \sum_i \frac{1}{A_i(B)}\, \varepsilon_{i,t}^y .

    By construction, near the AR(2) peak :math:`f_i`, the marginal
    spectrum is dominated by band :math:`i` and the magnitude-squared
    coherence is approximately :math:`\rho_i^2`.

    Parameters
    ----------
    n_time : int
        Number of samples to return (excluding ``burnin``).
    fs : float
        Sampling rate.
    coefficients : NDArray[np.floating], optional
        AR(p) parent coefficients (even ``p``). Default
        :data:`KIM_BA_BROWN_AR6_COEFFICIENTS`, which factors into three
        AR(2) rhythms at normalized frequencies near 0.05, 0.15, and
        0.175 cyc/sample.
    band_correlations : sequence of float, optional
        Per-band innovation correlations :math:`\rho_i`. Default
        ``(0.3, 0.0, 0.95)``: weak / independent / strong, ordered from
        lowest- to highest-frequency rhythm.
    band_variances : NDArray[np.floating] or None, optional
        Per-band innovation variances. Tuned automatically by
        :func:`tune_band_variances` if ``None``.
    innovation_variance : float, optional
        Parent AR(p) innovation variance :math:`\sigma_v^2`. Used only
        when ``band_variances`` is ``None``. Default ``1.0``.
    burnin : int, optional
        Samples generated and discarded at the start of each band's
        AR(2) recursion. Default ``500`` (long enough for the high-r
        AR(6) factors to mix).
    rng : numpy.random.Generator, int, or None, optional
        Random source.

    Returns
    -------
    NDArray[np.floating]
        Bivariate signals stacked along the leading axis. Shape
        ``(2, n_time)``. May be unpacked via
        ``x, y = generate_three_rhythm_bivariate(...)``.

    Raises
    ------
    ValueError
        If shapes are inconsistent or correlations lie outside ``[-1, 1]``.
    """
    if n_time < 1:
        raise ValueError(f"n_time must be >= 1, got {n_time}.")
    if burnin < 0:
        raise ValueError(f"burnin must be >= 0, got {burnin}.")

    bands = factor_ar_polynomial(coefficients)
    n_bands = bands.shape[0]
    correlations = np.asarray(band_correlations, dtype=float)
    if correlations.shape != (n_bands,):
        raise ValueError(f"band_correlations must have length {n_bands}, got {correlations.shape}.")
    if np.any(np.abs(correlations) > 1.0):
        raise ValueError("band_correlations must lie in [-1, 1].")

    if band_variances is None:
        band_variances = tune_band_variances(
            coefficients, fs=fs, innovation_variance=innovation_variance
        )
    band_variances = _validate_band_variances(band_variances, n_bands)

    generator = _as_generator(rng)
    band_rngs = generator.spawn(n_bands)

    total = burnin + n_time
    out = np.zeros((2, n_time))

    for i in range(n_bands):
        r_i, theta_i = bands[i]
        # AR(2): x_t = phi1 x_{t-1} + phi2 x_{t-2} + e_t with
        # phi1 = 2 r cos(theta), phi2 = -r^2.
        phi1 = 2.0 * r_i * np.cos(theta_i)
        phi2 = -(r_i**2)
        sigma = float(np.sqrt(band_variances[i]))
        rho = float(correlations[i])
        cov = np.array([[1.0, rho], [rho, 1.0]])
        noise = sigma * band_rngs[i].multivariate_normal(np.zeros(2), cov, size=total)

        # Two independent AR(2) recursions sharing per-time correlated noise.
        x_state = np.zeros(2)
        y_state = np.zeros(2)
        x_band = np.empty(total)
        y_band = np.empty(total)
        for t in range(total):
            x_new = phi1 * x_state[1] + phi2 * x_state[0] + noise[t, 0]
            y_new = phi1 * y_state[1] + phi2 * y_state[0] + noise[t, 1]
            x_band[t] = x_new
            y_band[t] = y_new
            x_state[0] = x_state[1]
            x_state[1] = x_new
            y_state[0] = y_state[1]
            y_state[1] = y_new

        out[0] += x_band[burnin:]
        out[1] += y_band[burnin:]

    return out
