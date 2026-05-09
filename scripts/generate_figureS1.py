"""Figure S1 -- replication of source-paper Fig. 1 (AR(6) univariate spectrum).

Reproduces the simulation of Kim, Ba & Brown (2018, Eq. 12 / Sec. IV-A): the
multitaper spectrum estimate of a single AR(6) realization of length 1024
with ``NW = 4`` and ``M = 4`` tapers, overlaid with three confidence-interval
estimators:

- 95% MFDB CI (proposed bootstrap),
- 95% multitaper jackknife CI (Thomson & Chave 1991, log-spectrum form),
- theoretical AR(6) spectrum (analytic ground truth).

Output: ``paper/figures/figureS1.{pdf,png}``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from mfdb.core import mfdb_spectrum
from mfdb.jackknife import jackknife_spectrum
from mfdb.plotting import OKABE_ITO, apply_paper_style
from mfdb.simulation import (
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    ar_spectrum,
    generate_ar_process,
)

FS: float = 1.0
N_TIME: int = 1024
N_TAPERS: int = 4
TIME_HALF_BANDWIDTH: float = 4.0
N_BOOTSTRAP: int = 2000
ALPHA: float = 0.05
SEED: int = 42


def _output_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "paper" / "figures"


def main() -> None:
    apply_paper_style()
    output_dir = _output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    signal = generate_ar_process(KIM_BA_BROWN_AR6_COEFFICIENTS, n_time=N_TIME, rng=SEED)

    mfdb_result = mfdb_spectrum(
        signal,
        fs=FS,
        n_iterations=N_BOOTSTRAP,
        alpha=ALPHA,
        time_half_bandwidth=TIME_HALF_BANDWIDTH,
        n_tapers=N_TAPERS,
        rng=SEED,
    )
    jack_result = jackknife_spectrum(
        signal,
        fs=FS,
        alpha=ALPHA,
        time_half_bandwidth=TIME_HALF_BANDWIDTH,
        n_tapers=N_TAPERS,
    )
    truth = ar_spectrum(KIM_BA_BROWN_AR6_COEFFICIENTS, mfdb_result.frequencies, fs=FS)

    fig, ax = plt.subplots(figsize=(3.5, 2.6))

    ax.plot(
        mfdb_result.frequencies,
        truth,
        color=OKABE_ITO["bluish_green"],
        label="Theoretical",
        linewidth=1.0,
    )
    ax.plot(
        mfdb_result.frequencies,
        mfdb_result.point_estimate,
        color=OKABE_ITO["black"],
        label="Multitaper",
        linewidth=0.8,
    )
    ax.plot(
        mfdb_result.frequencies,
        mfdb_result.ci_lower,
        color=OKABE_ITO["blue"],
        linestyle="--",
        linewidth=0.7,
        label="MFDB 95% CI",
    )
    ax.plot(
        mfdb_result.frequencies,
        mfdb_result.ci_upper,
        color=OKABE_ITO["blue"],
        linestyle="--",
        linewidth=0.7,
    )
    ax.plot(
        jack_result.frequencies,
        jack_result.ci_lower,
        color=OKABE_ITO["vermillion"],
        linestyle=":",
        linewidth=0.7,
        label="Jackknife 95% CI",
    )
    ax.plot(
        jack_result.frequencies,
        jack_result.ci_upper,
        color=OKABE_ITO["vermillion"],
        linestyle=":",
        linewidth=0.7,
    )

    ax.set_yscale("log")
    ax.set_xlim(0.0, 0.5)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Normalized frequency (cycles/sample)")
    ax.set_ylabel("Power")
    ax.legend(frameon=False, loc="lower left", fontsize=6, ncols=1)

    pdf_path = output_dir / "figureS1.pdf"
    png_path = output_dir / "figureS1.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    width_mfdb = float((mfdb_result.ci_upper - mfdb_result.ci_lower).mean())
    width_jack = float((jack_result.ci_upper - jack_result.ci_lower).mean())
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Mean MFDB CI width: {width_mfdb:.3e}; jackknife CI width: {width_jack:.3e}")


if __name__ == "__main__":
    main()
