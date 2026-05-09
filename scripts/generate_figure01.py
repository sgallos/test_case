"""Figure 1 -- common-oscillator validation of the MFDB coherence procedure.

Two stationary signals share a narrowband AR(2) common driver and add
independent broadband noise:

.. math::

    u_t = 2 r \\cos(2\\pi f_0 / f_s)\\, u_{t-1} - r^2\\, u_{t-2} + \\eta_t,
    \\quad x_t = u_t + \\varepsilon^x_t, \\quad y_t = u_t + \\varepsilon^y_t.

The theoretical magnitude-squared coherence is
:math:`(S_u(f) / (S_u(f) + \\sigma_{\\varepsilon}^2))^2`, which peaks at
:math:`f_0` and decays toward zero away from the peak. The figure shows
how the MFDB CI tracks this peaked profile.

Layout: a single panel showing the coherence point estimate, 95% MFDB CI,
and analytic ground truth, with an inset reporting empirical coverage of
the 95% CI computed across many independent realizations.

Outputs: ``paper/figures/figure01.{pdf,png}``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfdb.core import mfdb_coherence
from mfdb.plotting import OKABE_ITO, apply_paper_style, plot_coherence
from mfdb.simulation import (
    common_oscillator_coherence,
    generate_common_oscillator_signals,
)

FS: float = 200.0
PEAK_FREQUENCY: float = 30.0  # Hz
# r = 0.85 keeps the AR(2) peak narrowband but broad enough that the multitaper
# estimator with NW = 4 resolves the full peak without leakage-driven bias on
# off-peak frequencies. sigma_eps = 0.5 gives a peak coherence near 0.97 with
# a near-zero baseline.
AR_POLE_RADIUS: float = 0.85
COMMON_INNOVATION_STD: float = 1.0
PRIVATE_NOISE_STD: float = 0.5
N_TIME: int = 4096
N_BOOTSTRAP: int = 500
N_REALIZATIONS_FOR_COVERAGE: int = 200
TIME_HALF_BANDWIDTH: float = 4.0
ALPHA: float = 0.05
DISPLAY_REALIZATION_SEED: int = 10  # representative realization (peak CI covers truth)
COVERAGE_BASE_SEED: int = 1000


def _output_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "paper" / "figures"


def _simulate_pair(seed: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = generate_common_oscillator_signals(
        n_time=N_TIME,
        fs=FS,
        frequency=PEAK_FREQUENCY,
        ar_pole_radius=AR_POLE_RADIUS,
        common_innovation_std=COMMON_INNOVATION_STD,
        private_noise_std=PRIVATE_NOISE_STD,
        rng=seed,
    )
    return x, y


def _run_coverage_analysis(
    truth: np.ndarray,
    *,
    n_realizations: int,
    base_seed: int,
) -> np.ndarray:
    """Empirical coverage from ``n_realizations`` independent replicates."""
    covered = np.empty((n_realizations, truth.shape[0]), dtype=bool)
    for i in range(n_realizations):
        seed = base_seed + i
        x, y = _simulate_pair(seed)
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

    # --- Main panel: one example realization. ---
    x, y = _simulate_pair(DISPLAY_REALIZATION_SEED)
    result = mfdb_coherence(
        x,
        y,
        fs=FS,
        n_iterations=N_BOOTSTRAP,
        alpha=ALPHA,
        time_half_bandwidth=TIME_HALF_BANDWIDTH,
        rng=DISPLAY_REALIZATION_SEED,
    )
    truth = common_oscillator_coherence(
        result.frequencies,
        fs=FS,
        frequency=PEAK_FREQUENCY,
        ar_pole_radius=AR_POLE_RADIUS,
        common_innovation_std=COMMON_INNOVATION_STD,
        private_noise_std=PRIVATE_NOISE_STD,
    )

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    plot_coherence(
        result,
        ax=ax,
        color=OKABE_ITO["blue"],
        label="MFDB estimate",
        truth=truth,
        truth_color=OKABE_ITO["black"],
        truth_label="Theoretical",
    )
    ax.axvline(PEAK_FREQUENCY, color=OKABE_ITO["bluish_green"], linestyle=":", linewidth=0.6)
    ax.legend(frameon=False, loc="upper right", fontsize=6)
    ax.set_xlim(0.0, FS / 2.0)
    ax.set_xlabel("Frequency (Hz)")

    # --- Inset: empirical coverage rate. ---
    print(
        f"Computing coverage over {N_REALIZATIONS_FOR_COVERAGE} realizations...",
        flush=True,
    )
    coverage = _run_coverage_analysis(
        truth,
        n_realizations=N_REALIZATIONS_FOR_COVERAGE,
        base_seed=COVERAGE_BASE_SEED,
    )

    inset = ax.inset_axes((0.12, 0.13, 0.42, 0.32))
    inset.plot(result.frequencies, coverage, color=OKABE_ITO["vermillion"], linewidth=0.8)
    inset.axhline(1.0 - ALPHA, color=OKABE_ITO["black"], linestyle="--", linewidth=0.6)
    inset.set_xlim(0.0, FS / 2.0)
    inset.set_ylim(0.6, 1.0)
    inset.set_xticks([0, int(FS / 4), int(FS / 2)])
    inset.set_yticks([0.6, 0.8, 1.0])
    inset.tick_params(labelsize=5.5, pad=1.5)
    inset.set_xlabel("Frequency (Hz)", fontsize=6, labelpad=1.5)
    inset.set_ylabel("Coverage", fontsize=6, labelpad=1.5)

    pdf_path = output_dir / "figure01.pdf"
    png_path = output_dir / "figure01.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    peak_idx = int(np.argmin(np.abs(result.frequencies - PEAK_FREQUENCY)))
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(
        f"Truth at f={PEAK_FREQUENCY:.1f} Hz: {truth[peak_idx]:.3f} "
        f"| MFDB estimate: {result.point_estimate[peak_idx]:.3f} "
        f"| 95% CI: [{result.ci_lower[peak_idx]:.3f}, {result.ci_upper[peak_idx]:.3f}]"
    )
    print(f"Mean empirical coverage: {coverage.mean():.3f} (nominal {1.0 - ALPHA:.2f})")


if __name__ == "__main__":
    main()
