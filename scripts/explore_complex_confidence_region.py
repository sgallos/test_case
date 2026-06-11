r"""Explore complex-plane confidence regions for the cross-spectrum.

Shows the bootstrap distribution and semiparametric confidence ellipse for
S_xy(f) at the three AR(2) peak frequencies of the three-rhythm bivariate
process, using the same simulation parameters as Figure 1.

The true cross-spectrum is always real and positive at these frequencies
(since the band correlations rho_i are real and the AR filter response
magnitudes cancel in S_xy).  The null band (rho=0) is the exception -- the
true value is exactly the origin.

Output: ``paper/figures/explore_complex_confidence_region.{pdf,png}``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfdb.core import cross_spectrum_confidence_ellipse, mfdb_cross_spectrum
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
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.2,
            mutation_scale=7,
        ),
        zorder=zorder,
    )


def main() -> None:
    apply_paper_style()
    output_dir = Path(__file__).resolve().parent.parent / "paper" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
    peak_freqs = bands[:, 1] / (2.0 * np.pi)  # cycles/sample
    band_variances = tune_band_variances(KIM_BA_BROWN_AR6_COEFFICIENTS, fs=FS)
    correlations = np.asarray(BAND_CORRELATIONS)

    # Generate signals and run cross-spectrum bootstrap.
    x, y = generate_three_rhythm_bivariate(
        n_time=N_TIME,
        fs=FS,
        coefficients=KIM_BA_BROWN_AR6_COEFFICIENTS,
        band_correlations=BAND_CORRELATIONS,
        band_variances=band_variances,
        rng=SEED,
    )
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

    # True cross-spectrum: S_xy(f) = sum_i rho_i sigma_i^2 / |A_i(f)|^2  (real, >= 0)
    band_predictors = _ar2_spectrum_per_band(bands, result.frequencies, fs=FS)
    s_xy_true = (band_variances * correlations) @ band_predictors  # (n_frequencies,), real

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))

    legend_proxies: list = []

    for ax_idx, (ax, label, f0) in enumerate(
        zip(axes, BAND_LABELS, peak_freqs, strict=True)
    ):
        freq_idx = int(np.argmin(np.abs(result.frequencies - f0)))
        center, cov, radius = cross_spectrum_confidence_ellipse(result, freq_idx, alpha=ALPHA)
        ex, ey = _ellipse_boundary(center, cov, radius)

        samples = result.bootstrap_samples[:, freq_idx]
        ax.scatter(
            np.real(samples),
            np.imag(samples),
            s=SCATTER_SIZE,
            color=OKABE_ITO["sky_blue"],
            alpha=SCATTER_ALPHA,
            linewidths=0,
        )
        ax.plot(
            ex,
            ey,
            color=OKABE_ITO["blue"],
            linewidth=1.0,
        )

        # Vectors from origin.
        _draw_arrow(ax, (center[0], center[1]), color=OKABE_ITO["blue"], zorder=6)
        _draw_arrow(
            ax,
            (float(s_xy_true[freq_idx]), 0.0),
            color=OKABE_ITO["vermillion"],
            zorder=7,
        )

        # Origin crosshairs.
        ax.axhline(0.0, color=OKABE_ITO["black"], linewidth=0.4, linestyle="--", zorder=1)
        ax.axvline(0.0, color=OKABE_ITO["black"], linewidth=0.4, linestyle="--", zorder=1)

        ax.set_xlabel(r"Re $S_{xy}$")
        ax.set_ylabel(r"Im $S_{xy}$")
        ax.set_title(label, fontsize=7)

        # Symmetric square limits fitted to the data in this panel.
        all_re = np.concatenate([np.real(samples), ex, [0.0, center[0], float(s_xy_true[freq_idx])]])
        all_im = np.concatenate([np.imag(samples), ey, [0.0, center[1], 0.0]])
        lim = max(np.abs(all_re).max(), np.abs(all_im).max()) * 1.08
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")

        f_hz = result.frequencies[freq_idx]
        print(
            f"f={f_hz:.4f}: |S_xy_true|={abs(s_xy_true[freq_idx]):.1f} "
            f"center=({center[0]:.1f}, {center[1]:.1f}) radius={radius:.4f}"
        )

        # Build legend proxies from first panel only.
        if ax_idx == 0:
            legend_proxies = [
                ax.scatter([], [], s=10, color=OKABE_ITO["sky_blue"], label="Bootstrap samples"),
                ax.plot([], [], color=OKABE_ITO["blue"], linewidth=1.0, label="95% ellipse")[0],
                ax.plot([], [], color=OKABE_ITO["blue"], linewidth=1.2,
                        marker=">", markersize=4, label="Point estimate")[0],
                ax.plot([], [], color=OKABE_ITO["vermillion"], linewidth=1.2,
                        marker=">", markersize=4, label=r"True $S_{xy}$")[0],
            ]

    fig.legend(
        handles=legend_proxies,
        loc="lower center",
        ncol=4,
        fontsize=6,
        frameon=False,
        bbox_to_anchor=(0.5, -0.05),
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
