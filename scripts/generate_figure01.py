r"""Figure 1 -- three-rhythm bivariate validation of the MFDB coherence procedure.

The bivariate signal is constructed by factoring the Kim-Ba-Brown AR(6)
polynomial into three AR(2) rhythms (peak frequencies near 0.05, 0.15,
0.175 cyc/sample) and driving each band with bivariate Gaussian noise of
fixed cross-correlation:

- low band (f ~ 0.05): rho = 0.55  -> coherence ~ 0.30
- mid band (f ~ 0.15): rho = 0.00  -> independent
- high band (f ~ 0.175): rho = 0.95 -> coherence ~ 0.90

Per-band innovation variances are tuned by non-negative least squares so
the marginal spectrum approximates the AR(6) spectrum at the peaks
(Supplement S3 verifies the match). MFDB CIs should track the theoretical
band-specific coherence.

Layout: one panel shows the coherence point estimate, 95% MFDB CI, and
analytic ground truth, with vertical guides at each AR(2) peak annotated with
rho. A second panel reports empirical coverage of the 95% CI over N
independent realizations.

Outputs: ``paper/figures/figure01.{pdf,png}``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfdb.core import mfdb_coherence
from mfdb.plotting import OKABE_ITO, apply_paper_style
from mfdb.simulation import (
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    factor_ar_polynomial,
    generate_three_rhythm_bivariate,
    three_rhythm_coherence,
    tune_band_variances,
)

FS: float = 1.0
N_TIME: int = 8192  # AR(6) peaks are narrow (r ~ 0.99); long N keeps CIs visible
N_BOOTSTRAP: int = 500
N_REALIZATIONS_FOR_COVERAGE: int = 200
TIME_HALF_BANDWIDTH: float = 6.0  # NW=6 (M=11 tapers) resolves AR(2) peaks better
BAND_CORRELATIONS: tuple[float, float, float] = (0.55, 0.0, 0.95)
ALPHA: float = 0.05
DISPLAY_REALIZATION_SEED: int = 10  # representative -- peak CI covers truth
COVERAGE_BASE_SEED: int = 1000
# Restrict the x-axis to the band where AR(6) has appreciable power so the
# three peaks are visible without the noisy tail dominating the figure.
XLIM_HZ: tuple[float, float] = (0.0, 0.30)


def _output_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "paper" / "figures"


def _simulate_pair(seed: int, *, band_variances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = generate_three_rhythm_bivariate(
        n_time=N_TIME,
        fs=FS,
        coefficients=KIM_BA_BROWN_AR6_COEFFICIENTS,
        band_correlations=BAND_CORRELATIONS,
        band_variances=band_variances,
        rng=seed,
    )
    return x, y


def _run_coverage_analysis(
    truth: np.ndarray,
    *,
    band_variances: np.ndarray,
    n_realizations: int,
    base_seed: int,
) -> np.ndarray:
    """Empirical coverage from ``n_realizations`` independent replicates."""
    covered = np.empty((n_realizations, truth.shape[0]), dtype=bool)
    for i in range(n_realizations):
        seed = base_seed + i
        x, y = _simulate_pair(seed, band_variances=band_variances)
        result = mfdb_coherence(
            x,
            y,
            fs=FS,
            n_iterations=N_BOOTSTRAP,
            alpha=ALPHA,
            time_half_bandwidth=TIME_HALF_BANDWIDTH,
            rng=seed,
        )
        covered[i] = (result.ci_lower <= truth) & (truth <= result.ci_upper)
    return covered.mean(axis=0)


def main() -> None:
    apply_paper_style()
    output_dir = _output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
    peak_freqs = bands[:, 1] / (2.0 * np.pi)
    band_variances = tune_band_variances(KIM_BA_BROWN_AR6_COEFFICIENTS, fs=FS)

    # --- Main panel: one example realization. ---
    x, y = _simulate_pair(DISPLAY_REALIZATION_SEED, band_variances=band_variances)
    result = mfdb_coherence(
        x,
        y,
        fs=FS,
        n_iterations=N_BOOTSTRAP,
        alpha=ALPHA,
        time_half_bandwidth=TIME_HALF_BANDWIDTH,
        rng=DISPLAY_REALIZATION_SEED,
    )
    truth = three_rhythm_coherence(
        KIM_BA_BROWN_AR6_COEFFICIENTS,
        result.frequencies,
        np.asarray(BAND_CORRELATIONS),
        fs=FS,
        band_variances=band_variances,
    )

    fig, (ax, ax_cov) = plt.subplots(
        2,
        1,
        figsize=(3.5, 3.55),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.22},
    )
    ax.fill_between(
        result.frequencies,
        result.ci_lower,
        result.ci_upper,
        color=OKABE_ITO["sky_blue"],
        alpha=0.28,
        linewidth=0,
        label="95% CI",
    )
    ax.plot(
        result.frequencies,
        result.point_estimate,
        color=OKABE_ITO["blue"],
        linewidth=0.75,
        label="MFDB estimate",
        zorder=3,
    )
    ax.plot(
        result.frequencies,
        truth,
        color=OKABE_ITO["black"],
        linestyle="--",
        linewidth=1.0,
        label="Analytic coherence",
        zorder=4,
    )
    # Stagger labels vertically when adjacent peaks (mid/high) are close together
    # so the rho annotations do not overlap.
    label_y = (0.96, 0.86, 0.96)
    for f0, rho, y_pos in zip(peak_freqs, BAND_CORRELATIONS, label_y, strict=True):
        ax.axvline(f0, color=OKABE_ITO["bluish_green"], linestyle=":", linewidth=0.5)
        ax.text(
            f0,
            y_pos,
            f"$\\rho={rho:.2f}$",
            ha="center",
            va="top",
            fontsize=6,
            color=OKABE_ITO["bluish_green"],
        )
        ax_cov.axvline(f0, color=OKABE_ITO["bluish_green"], linestyle=":", linewidth=0.5)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.88,
        loc="lower left",
        fontsize=6,
    )
    ax.set_xlim(*XLIM_HZ)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Coherence")
    ax.set_title("(a) Coherence", fontsize=8, loc="left")

    # --- Lower panel: empirical coverage rate. ---
    print(
        f"Computing coverage over {N_REALIZATIONS_FOR_COVERAGE} realizations...",
        flush=True,
    )
    coverage = _run_coverage_analysis(
        truth,
        band_variances=band_variances,
        n_realizations=N_REALIZATIONS_FOR_COVERAGE,
        base_seed=COVERAGE_BASE_SEED,
    )
    coverage_plot = coverage.copy()
    coverage_plot[[0, -1]] = np.nan

    ax_cov.plot(result.frequencies, coverage_plot, color=OKABE_ITO["vermillion"], linewidth=0.8)
    ax_cov.axhline(1.0 - ALPHA, color=OKABE_ITO["black"], linestyle="--", linewidth=0.6)
    ax_cov.set_xlim(*XLIM_HZ)
    ax_cov.set_ylim(0.5, 1.0)
    ax_cov.set_yticks([0.5, 0.75, 0.95])
    ax_cov.set_xticks(np.linspace(XLIM_HZ[0], XLIM_HZ[1], 4))
    ax_cov.set_ylabel("Coverage")
    ax_cov.set_xlabel("Frequency (cycles/sample)")
    ax_cov.set_title("(b) Coverage", fontsize=8, loc="left")

    pdf_path = output_dir / "figure01.pdf"
    png_path = output_dir / "figure01.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    for f0, rho in zip(peak_freqs, BAND_CORRELATIONS, strict=True):
        i = int(np.argmin(np.abs(result.frequencies - f0)))
        print(
            f"  f={f0:.3f}: truth={truth[i]:.3f} (rho^2={rho**2:.3f}) | "
            f"MFDB={result.point_estimate[i]:.3f} | "
            f"95% CI=[{result.ci_lower[i]:.3f}, {result.ci_upper[i]:.3f}]"
        )
    mean_interior_coverage = np.nanmean(coverage_plot)
    print(f"Mean empirical coverage: {mean_interior_coverage:.3f} (nominal {1.0 - ALPHA:.2f})")


if __name__ == "__main__":
    main()
