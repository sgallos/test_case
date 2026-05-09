"""Figure S2 -- empirical coverage of MFDB CIs over a (n_time, NW) sweep.

Computes mean empirical coverage of the 95% MFDB CI for the three-rhythm
bivariate process used in the main text (Fig. 1) across a grid of
``(n_time, NW)`` conditions. For each cell, ``N_REALIZATIONS`` independent
realizations of length ``n_time`` are drawn; the MFDB CI is computed
using ``time_half_bandwidth = NW`` and the maximum recommended number of
tapers :math:`M = \\lfloor 2 NW \\rfloor - 1`. Coverage is the fraction
of CIs that contain the analytic coherence at each interior frequency
bin (DC and the Nyquist bin are excluded because they correspond to
real-only Fourier coefficients and the bivariate MFDB whitening is
ill-conditioned there).

Output: ``paper/figures/figureS2.{pdf,png}``.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from mfdb.core import mfdb_coherence
from mfdb.plotting import apply_paper_style
from mfdb.simulation import (
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    generate_three_rhythm_bivariate,
    three_rhythm_coherence,
    tune_band_variances,
)

FS: float = 1.0
BAND_CORRELATIONS: tuple[float, float, float] = (0.3, 0.0, 0.95)

N_BOOTSTRAP: int = 300
N_REALIZATIONS: int = 100
ALPHA: float = 0.05

N_TIME_GRID: tuple[int, ...] = (512, 1024, 2048, 4096)
NW_GRID: tuple[float, ...] = (3.0, 4.0, 5.0, 8.0)
COVERAGE_BASE_SEED: int = 2000


def _output_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "paper" / "figures"


def _condition_coverage(
    n_time: int,
    nw: float,
    base_seed: int,
    *,
    band_variances: np.ndarray,
) -> float:
    """Mean empirical coverage at one (n_time, NW) condition."""
    truth: np.ndarray | None = None
    covered_total = 0.0
    for i in range(N_REALIZATIONS):
        seed = base_seed + i
        x, y = generate_three_rhythm_bivariate(
            n_time=n_time,
            fs=FS,
            coefficients=KIM_BA_BROWN_AR6_COEFFICIENTS,
            band_correlations=BAND_CORRELATIONS,
            band_variances=band_variances,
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
            truth = three_rhythm_coherence(
                KIM_BA_BROWN_AR6_COEFFICIENTS,
                result.frequencies,
                np.asarray(BAND_CORRELATIONS),
                fs=FS,
                band_variances=band_variances,
            )
        covered = (result.ci_lower <= truth) & (truth <= result.ci_upper)
        # Drop DC and Nyquist bins (real-only Fourier coefficients) so
        # the average is over interior frequency bins only.
        covered_total += float(covered[1:-1].mean())
    return covered_total / N_REALIZATIONS


def main() -> None:
    apply_paper_style()
    output_dir = _output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    band_variances = tune_band_variances(KIM_BA_BROWN_AR6_COEFFICIENTS, fs=FS)

    grid = np.empty((len(NW_GRID), len(N_TIME_GRID)))
    seed = COVERAGE_BASE_SEED
    start = time.time()
    for i, nw in enumerate(NW_GRID):
        for j, n_time in enumerate(N_TIME_GRID):
            grid[i, j] = _condition_coverage(
                n_time=n_time, nw=nw, base_seed=seed, band_variances=band_variances
            )
            seed += N_REALIZATIONS
            print(
                f"  NW={nw:.1f} n_time={n_time:>5d}  "
                f"coverage={grid[i, j]:.3f}  ({time.time() - start:6.1f}s)",
                flush=True,
            )

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    # Centre the colour scale on the nominal level (0.95) so under- and
    # over-coverage are visually distinct in opposite directions.
    nominal = 1.0 - ALPHA
    span = max(nominal - grid.min(), grid.max() - nominal, 0.05)
    vmin = max(0.0, nominal - span)
    vmax = min(1.0, nominal + span)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=nominal, vmax=vmax)
    im = ax.imshow(
        grid,
        cmap="RdBu_r",
        norm=norm,
        origin="lower",
        aspect="auto",
    )
    ax.set_xticks(np.arange(-0.5, len(N_TIME_GRID), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(NW_GRID), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xticks(range(len(N_TIME_GRID)))
    ax.set_xticklabels([str(n) for n in N_TIME_GRID])
    ax.set_yticks(range(len(NW_GRID)))
    ax.set_yticklabels([f"{nw:.0f}" for nw in NW_GRID])
    ax.set_xlabel("Sample length $N$")
    ax.set_ylabel("Time-half-bandwidth $NW$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Mean coverage", fontsize=7)
    cbar.ax.axhline(1.0 - ALPHA, color="black", linestyle="--", linewidth=0.6)

    cmap = im.get_cmap()
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            rgba = cmap(norm(grid[i, j]))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            colour = "black" if luminance > 0.62 else "white"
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
