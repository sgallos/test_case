"""Figure S2 -- empirical coverage of MFDB CIs over a (n_time, NW) sweep.

Computes mean empirical coverage of the 95% MFDB CI for the common-oscillator
coherence (Fig. 1 model) across a grid of conditions. For each cell,
``N_REALIZATIONS`` independent realizations of length ``n_time`` are drawn;
the MFDB CI is computed using ``time_half_bandwidth = NW`` and the maximum
recommended number of tapers :math:`M = \\lfloor 2 NW \\rfloor - 1`. Coverage
is the fraction of CIs that contain the analytic coherence at each
frequency, averaged over the positive-frequency band.

Output: ``paper/figures/figureS2.{pdf,png}``.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfdb.core import mfdb_coherence
from mfdb.plotting import apply_paper_style
from mfdb.simulation import (
    common_oscillator_coherence,
    generate_common_oscillator_signals,
)

FS: float = 200.0
PEAK_FREQUENCY: float = 30.0
AR_POLE_RADIUS: float = 0.85
COMMON_INNOVATION_STD: float = 1.0
PRIVATE_NOISE_STD: float = 0.5

N_BOOTSTRAP: int = 300
N_REALIZATIONS: int = 100
ALPHA: float = 0.05

N_TIME_GRID: tuple[int, ...] = (512, 1024, 2048, 4096)
NW_GRID: tuple[float, ...] = (3.0, 4.0, 5.0, 8.0)
COVERAGE_BASE_SEED: int = 2000


def _output_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "paper" / "figures"


def _condition_coverage(n_time: int, nw: float, base_seed: int) -> float:
    """Mean empirical coverage at one (n_time, NW) condition."""
    truth: np.ndarray | None = None
    covered_total = 0.0
    for i in range(N_REALIZATIONS):
        seed = base_seed + i
        x, y = generate_common_oscillator_signals(
            n_time=n_time,
            fs=FS,
            frequency=PEAK_FREQUENCY,
            ar_pole_radius=AR_POLE_RADIUS,
            common_innovation_std=COMMON_INNOVATION_STD,
            private_noise_std=PRIVATE_NOISE_STD,
            rng=seed,
        )
        result = mfdb_coherence(
            x,
            y,
            fs=FS,
            n_iterations=N_BOOTSTRAP,
            alpha=ALPHA,
            time_half_bandwidth=nw,
            rng=seed,
        )
        if truth is None:
            truth = common_oscillator_coherence(
                result.frequencies,
                fs=FS,
                frequency=PEAK_FREQUENCY,
                ar_pole_radius=AR_POLE_RADIUS,
                common_innovation_std=COMMON_INNOVATION_STD,
                private_noise_std=PRIVATE_NOISE_STD,
            )
        covered = (result.ci_lower <= truth) & (truth <= result.ci_upper)
        covered_total += float(covered.mean())
    return covered_total / N_REALIZATIONS


def main() -> None:
    apply_paper_style()
    output_dir = _output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    grid = np.empty((len(NW_GRID), len(N_TIME_GRID)))
    seed = COVERAGE_BASE_SEED
    start = time.time()
    for i, nw in enumerate(NW_GRID):
        for j, n_time in enumerate(N_TIME_GRID):
            grid[i, j] = _condition_coverage(n_time=n_time, nw=nw, base_seed=seed)
            seed += N_REALIZATIONS
            print(
                f"  NW={nw:.1f} n_time={n_time:>5d}  "
                f"coverage={grid[i, j]:.3f}  ({time.time() - start:6.1f}s)"
            )

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    # Centre the colour scale on the nominal level (0.95) so under- and
    # over-coverage are visually distinct in opposite directions.
    nominal = 1.0 - ALPHA
    span = max(nominal - grid.min(), grid.max() - nominal, 0.05)
    vmin = max(0.0, nominal - span)
    vmax = min(1.0, nominal + span)
    im = ax.imshow(
        grid,
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        aspect="auto",
    )
    ax.set_xticks(range(len(N_TIME_GRID)))
    ax.set_xticklabels([str(n) for n in N_TIME_GRID])
    ax.set_yticks(range(len(NW_GRID)))
    ax.set_yticklabels([f"{nw:.0f}" for nw in NW_GRID])
    ax.set_xlabel("Sample length $N$")
    ax.set_ylabel("Time-half-bandwidth $NW$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Mean coverage", fontsize=7)
    cbar.ax.axhline(1.0 - ALPHA, color="black", linestyle="--", linewidth=0.6)

    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            colour = "white" if grid[i, j] < (vmin + vmax) / 2 else "black"
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=6, color=colour)

    pdf_path = output_dir / "figureS2.pdf"
    png_path = output_dir / "figureS2.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Total runtime: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
