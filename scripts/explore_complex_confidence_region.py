r"""Explore complex-plane confidence regions for the cross-spectrum.

Shows the bootstrap distribution and three confidence ellipses for S_xy(f)
at the three AR(2) peak frequencies of the three-rhythm bivariate process:

- MFDB bootstrap (empirical Mahalanobis radius from 500 replicates)
- Jackknife (LOO cross-spectrum covariance, Hotelling's T^2 critical value)
- Analytic (asymptotic Gaussian formula, chi^2(2) critical value)

The true cross-spectrum is always real and positive at these peak
frequencies (rho_i and sigma_i^2 are real), except for the null band where
it is identically zero.

Output: ``paper/figures/explore_complex_confidence_region.{pdf,png}``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2
from scipy.stats import f as f_dist

from mfdb.core import (
    cross_spectral_matrix,
    cross_spectrum_confidence_ellipse,
    mfdb_cross_spectrum,
    multitaper_eigencoefficients,
)
from mfdb.plotting import OKABE_ITO, apply_paper_style
from mfdb.simulation import (
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    _ar2_spectrum_per_band,
    factor_ar_polynomial,
    generate_three_rhythm_bivariate,
    tune_band_variances,
)

SEED: int = 10  # same display realization as figure01
FS: float = 1.0
N_TIME: int = 8192
N_BOOTSTRAP: int = 500
TIME_HALF_BANDWIDTH: float = 6.0
BAND_CORRELATIONS: tuple[float, float, float] = (0.55, 0.0, 0.95)
ALPHA: float = 0.05

BAND_LABELS: list[str] = [
    r"Low band  ($\rho = 0.55$, $C \approx 0.30$)",
    r"Null band ($\rho = 0$, $C = 0$)",
    r"High band ($\rho = 0.95$, $C \approx 0.90$)",
]
SCATTER_ALPHA: float = 0.15
SCATTER_SIZE: float = 1.5
N_ELLIPSE_POINTS: int = 300


def _ellipse_boundary(
    center: np.ndarray, cov: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, y) coordinates of the ellipse boundary."""
    t = np.linspace(0.0, 2.0 * np.pi, N_ELLIPSE_POINTS)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    L = eigvecs @ np.diag(np.sqrt(eigvals))
    unit = np.stack([np.cos(t), np.sin(t)], axis=0)
    pts = center[:, np.newaxis] + radius * (L @ unit)
    return pts[0], pts[1]


def _draw_arrow(
    ax: plt.Axes,
    end: tuple[float, float],
    *,
    color: str,
    zorder: int = 5,
) -> None:
    """Draw a vector from the origin to ``end``."""
    ax.annotate(
        "",
        xy=end,
        xytext=(0.0, 0.0),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2, "mutation_scale": 7},
        zorder=zorder,
    )


def _jackknife_ellipse(
    jx: np.ndarray,
    jy: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Jackknife confidence ellipse for S_xy at one frequency.

    Pseudovalues of the cross-spectrum are the individual products
    J_x_m * J_y_m^{*}; their sample covariance / M estimates Cov(S_hat_xy).
    Critical value from Hotelling's T^2 with M-1 degrees of freedom.
    """
    n = jx.shape[0]
    products = jx * np.conj(jy)  # (n,)
    s_xy_hat = np.mean(products)
    center = np.array([np.real(s_xy_hat), np.imag(s_xy_hat)])

    ri = np.stack([np.real(products), np.imag(products)], axis=1)  # (n, 2)
    cov = np.cov(ri, rowvar=False) / n  # covariance of the mean

    # Hotelling's T^2 critical value: (2(n-1)/(n-2)) * F(2, n-2, 1-alpha)
    f_crit = float(f_dist.ppf(1.0 - alpha, dfn=2, dfd=n - 2))
    radius = float(np.sqrt(2.0 * (n - 1) / (n - 2) * f_crit))

    return center, cov, radius


def _analytic_ellipse(
    csm_f: np.ndarray,
    n_tapers: int,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Asymptotic Gaussian confidence ellipse for S_xy at one frequency.

    Under circular Gaussian eigencoefficients, Cov(Re S_hat_xy, Im S_hat_xy)
    has entries (S_xx S_yy +/- Re(S_xy^2)) / (2M) and Im(S_xy^2) / (2M).
    Critical value from the chi^2(2) asymptotic distribution.
    """
    s_xx = float(np.real(csm_f[0, 0]))
    s_yy = float(np.real(csm_f[1, 1]))
    s_xy = complex(csm_f[0, 1])
    center = np.array([np.real(s_xy), np.imag(s_xy)])

    s_xy_sq = s_xy**2
    denom = 2.0 * n_tapers
    cov = np.array(
        [
            [(s_xx * s_yy + np.real(s_xy_sq)) / denom, np.imag(s_xy_sq) / denom],
            [np.imag(s_xy_sq) / denom, (s_xx * s_yy - np.real(s_xy_sq)) / denom],
        ]
    )

    radius = float(np.sqrt(chi2.ppf(1.0 - alpha, df=2)))
    return center, cov, radius


def main() -> None:
    apply_paper_style()
    output_dir = Path(__file__).resolve().parent.parent / "paper" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
    peak_freqs = bands[:, 1] / (2.0 * np.pi)
    band_variances = tune_band_variances(KIM_BA_BROWN_AR6_COEFFICIENTS, fs=FS)
    correlations = np.asarray(BAND_CORRELATIONS)

    x, y = generate_three_rhythm_bivariate(
        n_time=N_TIME,
        fs=FS,
        coefficients=KIM_BA_BROWN_AR6_COEFFICIENTS,
        band_correlations=BAND_CORRELATIONS,
        band_variances=band_variances,
        rng=SEED,
    )

    # Bootstrap cross-spectrum.
    result = mfdb_cross_spectrum(
        x,
        y,
        fs=FS,
        n_iterations=N_BOOTSTRAP,
        alpha=ALPHA,
        time_half_bandwidth=TIME_HALF_BANDWIDTH,
        rng=SEED,
        return_samples=True,
    )

    # Eigencoefficients and CSM for jackknife and analytic ellipses.
    signals = np.stack([x, y], axis=0)
    _, eigencoeffs = multitaper_eigencoefficients(
        signals, fs=FS, time_half_bandwidth=TIME_HALF_BANDWIDTH
    )
    csm = cross_spectral_matrix(eigencoeffs)  # (n_freq, 2, 2)
    n_tapers = eigencoeffs.shape[1]

    # True cross-spectrum: S_xy(f) = sum_i rho_i sigma_i^2 / |A_i(f)|^2 (real, >= 0)
    band_predictors = _ar2_spectrum_per_band(bands, result.frequencies, fs=FS)
    s_xy_true = (band_variances * correlations) @ band_predictors

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    legend_proxies: list = []

    for ax_idx, (ax, label, f0) in enumerate(zip(axes, BAND_LABELS, peak_freqs, strict=True)):
        freq_idx = int(np.argmin(np.abs(result.frequencies - f0)))

        # --- MFDB bootstrap ellipse ---
        center_b, cov_b, radius_b = cross_spectrum_confidence_ellipse(result, freq_idx, alpha=ALPHA)
        ex_b, ey_b = _ellipse_boundary(center_b, cov_b, radius_b)

        # --- Jackknife ellipse ---
        jx = eigencoeffs[0, :, freq_idx]
        jy = eigencoeffs[1, :, freq_idx]
        center_j, cov_j, radius_j = _jackknife_ellipse(jx, jy, alpha=ALPHA)
        ex_j, ey_j = _ellipse_boundary(center_j, cov_j, radius_j)

        # --- Analytic ellipse ---
        center_a, cov_a, radius_a = _analytic_ellipse(csm[freq_idx], n_tapers, alpha=ALPHA)
        ex_a, ey_a = _ellipse_boundary(center_a, cov_a, radius_a)

        # --- Bootstrap scatter ---
        samples = result.bootstrap_samples[:, freq_idx]
        ax.scatter(
            np.real(samples),
            np.imag(samples),
            s=SCATTER_SIZE,
            color=OKABE_ITO["sky_blue"],
            alpha=SCATTER_ALPHA,
            linewidths=0,
        )

        # --- Ellipses ---
        ax.plot(ex_b, ey_b, color=OKABE_ITO["blue"], linewidth=1.0)
        ax.plot(ex_j, ey_j, color=OKABE_ITO["orange"], linewidth=1.0, linestyle="--")
        ax.plot(ex_a, ey_a, color=OKABE_ITO["bluish_green"], linewidth=1.0, linestyle=":")

        # --- Vectors from origin ---
        _draw_arrow(ax, (center_b[0], center_b[1]), color=OKABE_ITO["blue"], zorder=6)
        _draw_arrow(ax, (float(s_xy_true[freq_idx]), 0.0), color=OKABE_ITO["vermillion"], zorder=7)

        # --- Origin crosshairs ---
        ax.axhline(0.0, color=OKABE_ITO["black"], linewidth=0.4, linestyle="--", zorder=1)
        ax.axvline(0.0, color=OKABE_ITO["black"], linewidth=0.4, linestyle="--", zorder=1)

        ax.set_xlabel(r"Re $S_{xy}$")
        ax.set_ylabel(r"Im $S_{xy}$")
        ax.set_title(label, fontsize=7)

        # Symmetric square limits from the widest ellipse and vectors.
        all_re = np.concatenate(
            [
                np.real(samples),
                ex_b,
                ex_j,
                ex_a,
                [0.0, center_b[0], float(s_xy_true[freq_idx])],
            ]
        )
        all_im = np.concatenate(
            [
                np.imag(samples),
                ey_b,
                ey_j,
                ey_a,
                [0.0, center_b[1], 0.0],
            ]
        )
        lim = max(np.abs(all_re).max(), np.abs(all_im).max()) * 1.08
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")

        if ax_idx == 0:
            legend_proxies = [
                ax.scatter([], [], s=10, color=OKABE_ITO["sky_blue"], label="Bootstrap samples"),
                ax.plot([], [], color=OKABE_ITO["blue"], lw=1.0, label="MFDB 95% ellipse")[0],
                ax.plot(
                    [],
                    [],
                    color=OKABE_ITO["orange"],
                    lw=1.0,
                    ls="--",
                    label="Jackknife 95% ellipse",
                )[0],
                ax.plot(
                    [],
                    [],
                    color=OKABE_ITO["bluish_green"],
                    lw=1.0,
                    ls=":",
                    label="Analytic 95% ellipse",
                )[0],
                ax.plot(
                    [],
                    [],
                    color=OKABE_ITO["blue"],
                    lw=1.2,
                    marker=">",
                    ms=4,
                    label="Point estimate",
                )[0],
                ax.plot(
                    [],
                    [],
                    color=OKABE_ITO["vermillion"],
                    lw=1.2,
                    marker=">",
                    ms=4,
                    label=r"True $S_{xy}$",
                )[0],
            ]

    fig.legend(
        handles=legend_proxies,
        loc="lower center",
        ncol=3,
        fontsize=6,
        frameon=False,
        bbox_to_anchor=(0.5, -0.12),
    )

    fig.tight_layout()
    pdf_path = output_dir / "explore_complex_confidence_region.pdf"
    png_path = output_dir / "explore_complex_confidence_region.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
