"""Figure S3 -- verification of the three-rhythm bivariate simulation.

The bivariate signal used in Fig. 1 is built by summing three
independently-driven AR(2) processes whose poles match the AR(2)
factorization of the Kim-Ba-Brown AR(6) (their Eq. 12). With per-band
innovation variances tuned by non-negative least squares, the marginal
spectrum approximates the AR(6) spectrum at the three resonance peaks
within ~2%; with per-band innovation correlations
``(0.3, 0.0, 0.95)``, the magnitude-squared coherence is
``(0.09, 0.00, 0.90)`` at the three peak frequencies.

This figure overlays:
- (a) the analytic AR(6) spectrum, the analytic three-rhythm sum-of-AR(2)
  spectrum, and the empirical multitaper spectrum estimate from a single
  long realization. **No normalisation** -- raw power values on a log
  axis.
- (b) the analytic three-rhythm coherence and the empirical multitaper
  coherence from the same realization. **No normalisation** -- raw
  values on a linear axis.

Output: ``paper/figures/figureS3.{pdf,png}``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfdb.core import cross_spectral_matrix, multitaper_eigencoefficients
from mfdb.plotting import OKABE_ITO, apply_paper_style
from mfdb.simulation import (
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    ar_spectrum,
    factor_ar_polynomial,
    generate_three_rhythm_bivariate,
    three_rhythm_coherence,
    three_rhythm_marginal_spectrum,
    tune_band_variances,
)

FS: float = 1.0
N_TIME: int = 32768
TIME_HALF_BANDWIDTH: float = 8.0
BAND_CORRELATIONS: tuple[float, float, float] = (0.3, 0.0, 0.95)
SEED: int = 0
XLIM_HZ: tuple[float, float] = (0.0, 0.30)


def _output_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "paper" / "figures"


def main() -> None:
    apply_paper_style()
    output_dir = _output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
    peak_freqs = bands[:, 1] / (2.0 * np.pi)
    band_variances = tune_band_variances(KIM_BA_BROWN_AR6_COEFFICIENTS, fs=FS)

    x, y = generate_three_rhythm_bivariate(
        n_time=N_TIME,
        fs=FS,
        coefficients=KIM_BA_BROWN_AR6_COEFFICIENTS,
        band_correlations=BAND_CORRELATIONS,
        band_variances=band_variances,
        rng=SEED,
    )

    frequencies, eigencoeffs = multitaper_eigencoefficients(
        np.stack([x, y]), fs=FS, time_half_bandwidth=TIME_HALF_BANDWIDTH
    )
    csm = cross_spectral_matrix(eigencoeffs)
    s_xx_emp = np.real(csm[:, 0, 0])
    s_yy_emp = np.real(csm[:, 1, 1])
    s_xy_emp = csm[:, 0, 1]
    coh_emp = np.abs(s_xy_emp) ** 2 / (s_xx_emp * s_yy_emp)

    s_ar6 = ar_spectrum(KIM_BA_BROWN_AR6_COEFFICIENTS, frequencies, fs=FS)
    s_three = three_rhythm_marginal_spectrum(
        KIM_BA_BROWN_AR6_COEFFICIENTS,
        frequencies,
        fs=FS,
        band_variances=band_variances,
    )
    coh_three = three_rhythm_coherence(
        KIM_BA_BROWN_AR6_COEFFICIENTS,
        frequencies,
        np.asarray(BAND_CORRELATIONS),
        fs=FS,
        band_variances=band_variances,
    )

    fig, (ax_psd, ax_coh) = plt.subplots(
        2,
        1,
        figsize=(3.5, 4.6),
        sharex=True,
        gridspec_kw={"hspace": 0.24},
    )

    # --- (a) PSD overlay --------------------------------------------------
    ax_psd.plot(
        frequencies,
        s_xx_emp,
        color=OKABE_ITO["blue"],
        linewidth=0.45,
        alpha=0.55,
        label="Multitaper $\\hat{S}_{XX}$",
    )
    ax_psd.plot(frequencies, s_ar6, color=OKABE_ITO["black"], label="AR(6) (analytic)")
    ax_psd.plot(
        frequencies,
        s_three,
        color=OKABE_ITO["orange"],
        linestyle="--",
        label="Three-rhythm (analytic)",
    )
    ax_psd.set_yscale("log")
    ax_psd.set_xlim(*XLIM_HZ)
    ax_psd.set_ylabel("Power")
    ax_psd.legend(frameon=False, loc="lower left", fontsize=6)
    for f0 in peak_freqs:
        ax_psd.axvline(f0, color=OKABE_ITO["bluish_green"], linestyle=":", linewidth=0.5)
    ax_psd.set_title("(a) Power spectrum", fontsize=8, loc="left")

    # Annotate the valley disagreement: between peaks, the multitaper estimate
    # floors at ~10^{-1} due to spectral leakage while the analytic AR(6)
    # spectrum drops several orders of magnitude. Note the limitation so
    # readers do not mistake the leakage floor for the analytic floor.
    ax_psd.annotate(
        "Multitaper floor\nreflects leakage",
        xy=(0.225, 1.0),
        xycoords=("data", "data"),
        xytext=(0.215, 1e-3),
        textcoords=("data", "data"),
        fontsize=5.5,
        color=OKABE_ITO["black"],
        ha="left",
        arrowprops={
            "arrowstyle": "-",
            "color": OKABE_ITO["black"],
            "lw": 0.4,
            "alpha": 0.6,
        },
    )

    # --- (b) coherence overlay --------------------------------------------
    # Lower the empirical-trace alpha so the analytic curve dominates the eye
    # in the noisy weak-coherence region (rho=0.30 at f~0.05).
    ax_coh.plot(
        frequencies,
        coh_emp,
        color=OKABE_ITO["blue"],
        linewidth=0.4,
        alpha=0.30,
        label="Multitaper $\\hat{C}_{XY}$",
    )
    ax_coh.plot(
        frequencies,
        coh_three,
        color=OKABE_ITO["black"],
        linewidth=1.1,
        label="Three-rhythm (analytic)",
    )
    ax_coh.set_xlim(*XLIM_HZ)
    ax_coh.set_ylim(0.0, 1.0)
    ax_coh.set_xticks(np.linspace(XLIM_HZ[0], XLIM_HZ[1], 4))
    ax_coh.set_xlabel("Frequency (cycles/sample)")
    ax_coh.set_ylabel("Coherence")
    # Place legend at vertical middle, left -- in the empty region where the
    # analytic coherence is near zero (f < 0.12) and the empirical trace is
    # already attenuated by alpha=0.30.
    ax_coh.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        loc="center left",
        fontsize=6,
    )
    label_y = (0.96, 0.86, 0.96)
    for f0, rho, y_pos in zip(peak_freqs, BAND_CORRELATIONS, label_y, strict=True):
        ax_coh.axvline(f0, color=OKABE_ITO["bluish_green"], linestyle=":", linewidth=0.5)
        ax_coh.text(
            f0,
            y_pos,
            f"$\\rho={rho:.2f}$",
            ha="center",
            va="top",
            fontsize=6,
            color=OKABE_ITO["bluish_green"],
        )
    ax_coh.set_title("(b) Coherence", fontsize=8, loc="left")

    pdf_path = output_dir / "figureS3.pdf"
    png_path = output_dir / "figureS3.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    # Diagnostics
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Tuned band variances: {band_variances}")
    for f0, rho in zip(peak_freqs, BAND_CORRELATIONS, strict=True):
        i = int(np.argmin(np.abs(frequencies - f0)))
        print(
            f"  f={f0:.3f} cyc/sample | AR(6)={s_ar6[i]:.2e} | "
            f"three-analytic={s_three[i]:.2e} | MT={s_xx_emp[i]:.2e} | "
            f"coh-analytic={coh_three[i]:.3f} (target {rho**2:.3f}) | "
            f"coh-MT={coh_emp[i]:.3f}"
        )


if __name__ == "__main__":
    main()
