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

from ._random_utils import as_generator as _as_generator

__all__ = [
    "DERIVATION_VAR1_MATRIX",
    "KIM_BA_BROWN_AR6_COEFFICIENTS",
    "ar_spectrum",
    "common_oscillator_coherence",
    "generate_ar_process",
    "generate_common_oscillator_signals",
    "generate_var1_process",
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
