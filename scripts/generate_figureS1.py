"""Figure S1 -- replication of source-paper Fig. 1 (AR(6) univariate spectrum).

Reproduces the simulation of Kim, Ba & Brown (2018, Eq. 12 / Sec. IV-A): the
multitaper spectrum estimate of a single AR(6) realization of length 1024
with ``NW = 4`` and ``M = 4`` tapers, overlaid with analytic ground truth and
two confidence-interval estimators:

- 95% MFDB CI (proposed bootstrap),
- 95% multitaper jackknife CI (Thomson & Chave 1991, log-spectrum form),
- theoretical AR(6) spectrum.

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

    ax.fill_between(
        mfdb_result.frequencies,
        mfdb_result.ci_lower,
        mfdb_result.ci_upper,
        color=OKABE_ITO["sky_blue"],
        alpha=0.22,
        linewidth=0,
        label="MFDB 95% CI",
    )
    ax.fill_between(
        jack_result.frequencies,
        jack_result.ci_lower,
        jack_result.ci_upper,
        color=OKABE_ITO["orange"],
        alpha=0.16,
        linewidth=0,
        label="Jackknife 95% CI",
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
        truth,
        color=OKABE_ITO["bluish_green"],
        linestyle="--",
        label="Analytic spectrum",
        linewidth=1.0,
    )

    ax.set_yscale("log")
    ax.set_xlim(0.0, 0.5)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Normalized frequency (cycles/sample)")
    ax.set_ylabel("Power")
    ax.legend(frameon=False, loc="lower left", fontsize=6, ncols=1)

    # Inset zoomed at the highest-power peak (f ~ 0.05) so the relative width
    # of the MFDB and jackknife CIs is visible where the reader's eye lands.
    inset_xlim = (0.030, 0.075)
    in_window = (mfdb_result.frequencies >= inset_xlim[0]) & (
        mfdb_result.frequencies <= inset_xlim[1]
    )
    inset_ymin = max(
        float(min(mfdb_result.ci_lower[in_window].min(), jack_result.ci_lower[in_window].min())),
        1.0,
    )
    inset_ymax = float(
        max(mfdb_result.ci_upper[in_window].max(), jack_result.ci_upper[in_window].max())
    )

    inset = ax.inset_axes((0.59, 0.55, 0.36, 0.40))
    inset.fill_between(
        mfdb_result.frequencies,
        mfdb_result.ci_lower,
        mfdb_result.ci_upper,
        color=OKABE_ITO["sky_blue"],
        alpha=0.32,
        linewidth=0,
    )
    inset.fill_between(
        jack_result.frequencies,
        jack_result.ci_lower,
        jack_result.ci_upper,
        color=OKABE_ITO["orange"],
        alpha=0.22,
        linewidth=0,
    )
    inset.plot(
        mfdb_result.frequencies,
        mfdb_result.point_estimate,
        color=OKABE_ITO["black"],
        linewidth=0.7,
    )
    inset.plot(
        mfdb_result.frequencies,
        truth,
        color=OKABE_ITO["bluish_green"],
        linestyle="--",
        linewidth=0.9,
    )
    inset.set_yscale("log")
    inset.set_xlim(*inset_xlim)
    inset.set_ylim(inset_ymin * 0.7, inset_ymax * 1.5)
    inset.tick_params(labelsize=5.5, pad=1.5)
    inset.set_title("Peak at $f \\approx 0.05$", fontsize=6, pad=2)
    ax.indicate_inset_zoom(inset, edgecolor=OKABE_ITO["black"], alpha=0.4, linewidth=0.5)

    pdf_path = output_dir / "figureS1.pdf"
    png_path = output_dir / "figureS1.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    width_mfdb = float((mfdb_result.ci_upper - mfdb_result.ci_lower).mean())
    width_jack = float((jack_result.ci_upper - jack_result.ci_lower).mean())
    log_width_ratio = float(
        (
            (jack_result.ci_upper - jack_result.ci_lower)
            / (mfdb_result.ci_upper - mfdb_result.ci_lower)
        ).mean()
    )
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Mean MFDB CI width: {width_mfdb:.3e}; jackknife CI width: {width_jack:.3e}")
    print(f"Mean jackknife/MFDB CI-width ratio: {log_width_ratio:.2f}")


if __name__ == "__main__":
    main()
