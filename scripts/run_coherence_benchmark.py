"""Benchmark MFDB coherence CIs against classical coherence baselines.

Runs the bivariate three-rhythm process at a grid of ``(N, NW, rho)``
conditions and tallies, on three frequency masks ("low" / "null" /
"high"):

- MFDB pointwise coverage of the analytic coherence and median CI width;
- delete-one-taper jackknife coverage and median CI width;
- classical Carter null-threshold rejection rate;
- fraction of mask bins where the analytic coherence already exceeds
  the threshold (sanity check against confounding null and signal);
- approximate Fisher-:math:`z` interval coverage.

The script emits a tabular CSV (``paper/results/coherence_benchmark.csv``)
and a per-band markdown summary
(``paper/results/coherence_benchmark.md``). It is intentionally
conservative: numbers only, no superiority claims.

Pandas is **not** required; the script uses the stdlib ``csv`` module so
the dev-extra surface stays unchanged.

Smoke-grid (``N=1024, NW=4, rho in {0, 0.95}, 5 realizations,
100 bootstrap``) runs in seconds. Default grid (3 N x 3 NW x 4 rho,
100 realizations, 300 bootstrap) takes order ~20 minutes on a 2024
laptop; tune the constants at the top of ``main`` if needed.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mfdb.coherence_baselines import (
    coherence_null_threshold,
    fisher_z_coherence_interval,
)
from mfdb.core import mfdb_coherence
from mfdb.jackknife import jackknife_coherence
from mfdb.simulation import (
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    factor_ar_polynomial,
    generate_three_rhythm_bivariate,
    three_rhythm_coherence,
    tune_band_variances,
)

FS: float = 1.0
ALPHA: float = 0.05
BASE_SEED: int = 5000

FREQ_BANDS: dict[str, tuple[float, float]] = {
    # AR(6) factors of KIM_BA_BROWN_AR6_COEFFICIENTS sit at f ≈ 0.05, 0.15, 0.175.
    # "low" covers band 1 (rho_1 = 0.3, fixed).
    # "null" brackets band 2 at f ≈ 0.15 (rho_2 = 0.0 by construction), so the
    #   spectral component is non-trivial but the cross-spectral contribution
    #   from band 2 is exactly zero -- the harder false-positive sanity check.
    # "high" covers band 3 (rho_3 swept by the benchmark).
    "low": (0.04, 0.08),
    "null": (0.145, 0.155),
    "high": (0.16, 0.19),
}

CSV_COLUMNS: tuple[str, ...] = (
    "n_time",
    "nw",
    "rho",
    "band",
    "mfdb_coverage",
    "mfdb_width",
    "jackknife_coverage",
    "jackknife_width",
    "classical_rejection_rate",
    "truth_above_threshold",
    "fisherz_coverage",
    "n_tapers",
)


def _default_n_tapers(nw: float) -> int:
    """Default DPSS taper count derived from time-half-bandwidth."""
    return int(2 * nw) - 1


@dataclass(frozen=True, slots=True)
class CellResult:
    """Aggregate metrics for one ``(n_time, nw, rho, band)`` quadruple."""

    n_time: int
    nw: float
    rho: float
    band: str
    mfdb_coverage: float
    mfdb_width: float
    jackknife_coverage: float
    jackknife_width: float
    classical_rejection_rate: float
    truth_above_threshold: float
    fisherz_coverage: float

    @property
    def n_tapers(self) -> int:
        return _default_n_tapers(self.nw)

    def as_row(self) -> dict[str, str | int | float]:
        return {
            "n_time": self.n_time,
            "nw": self.nw,
            "rho": self.rho,
            "band": self.band,
            "mfdb_coverage": round(self.mfdb_coverage, 4),
            "mfdb_width": round(self.mfdb_width, 4),
            "jackknife_coverage": round(self.jackknife_coverage, 4),
            "jackknife_width": round(self.jackknife_width, 4),
            "classical_rejection_rate": round(self.classical_rejection_rate, 4),
            "truth_above_threshold": round(self.truth_above_threshold, 4),
            "fisherz_coverage": round(self.fisherz_coverage, 4),
            "n_tapers": self.n_tapers,
        }


def _band_masks(frequencies: np.ndarray) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {}
    for name, (lo, hi) in FREQ_BANDS.items():
        masks[name] = (frequencies >= lo) & (frequencies <= hi)
        if not masks[name].any():
            raise ValueError(
                f"Frequency band '{name}' = ({lo}, {hi}) selected zero bins out of "
                f"{frequencies.size} -- check FREQ_BANDS against the AR(6) factor centers."
            )
    return masks


def _run_cell(
    n_time: int,
    nw: float,
    rho: float,
    *,
    n_realizations: int,
    n_bootstrap: int,
    band_variances: np.ndarray,
    base_seed: int,
) -> list[CellResult]:
    """Sample `n_realizations` of one `(n_time, nw, rho)` cell and aggregate."""
    n_tapers = _default_n_tapers(nw)
    classical_threshold = coherence_null_threshold(ALPHA, n_tapers)
    band_correlations = (0.3, 0.0, rho)

    truth: np.ndarray | None = None
    masks: dict[str, np.ndarray] | None = None
    truth_above_threshold: dict[str, float] = {}

    accumulated: dict[str, dict[str, float]] = {
        name: {
            "mfdb_coverage": 0.0,
            "mfdb_width": 0.0,
            "jackknife_coverage": 0.0,
            "jackknife_width": 0.0,
            "classical_rejection_rate": 0.0,
            "fisherz_coverage": 0.0,
        }
        for name in FREQ_BANDS
    }

    for i in range(n_realizations):
        data_seed = base_seed + i
        bootstrap_seed = base_seed + n_realizations + i
        x, y = generate_three_rhythm_bivariate(
            n_time=n_time,
            fs=FS,
            coefficients=KIM_BA_BROWN_AR6_COEFFICIENTS,
            band_correlations=band_correlations,
            band_variances=band_variances,
            rng=data_seed,
        )
        result = mfdb_coherence(
            x,
            y,
            fs=FS,
            n_iterations=n_bootstrap,
            alpha=ALPHA,
            time_half_bandwidth=nw,
            n_tapers=n_tapers,
            rng=bootstrap_seed,
        )
        jk = jackknife_coherence(
            x,
            y,
            fs=FS,
            alpha=ALPHA,
            time_half_bandwidth=nw,
            n_tapers=n_tapers,
        )

        if truth is None or masks is None:
            truth = three_rhythm_coherence(
                KIM_BA_BROWN_AR6_COEFFICIENTS,
                np.asarray(result.frequencies),
                np.asarray(band_correlations),
                fs=FS,
                band_variances=band_variances,
            )
            masks = _band_masks(np.asarray(result.frequencies))
            for name, mask in masks.items():
                truth_above_threshold[name] = float((truth[mask] > classical_threshold).mean())

        fisherz_lower, fisherz_upper = fisher_z_coherence_interval(
            np.asarray(result.point_estimate), n_tapers=n_tapers, alpha=ALPHA
        )
        mfdb_lower = np.asarray(result.ci_lower)
        mfdb_upper = np.asarray(result.ci_upper)
        jk_lower = np.asarray(jk.ci_lower)
        jk_upper = np.asarray(jk.ci_upper)
        point = np.asarray(result.point_estimate)

        for name, mask in masks.items():
            mfdb_covered = (mfdb_lower[mask] <= truth[mask]) & (truth[mask] <= mfdb_upper[mask])
            jk_covered = (jk_lower[mask] <= truth[mask]) & (truth[mask] <= jk_upper[mask])
            mfdb_width = mfdb_upper[mask] - mfdb_lower[mask]
            jk_width = jk_upper[mask] - jk_lower[mask]
            rejected = point[mask] > classical_threshold
            fz_covered = (fisherz_lower[mask] <= truth[mask]) & (truth[mask] <= fisherz_upper[mask])
            accumulated[name]["mfdb_coverage"] += float(mfdb_covered.mean())
            accumulated[name]["mfdb_width"] += float(np.median(mfdb_width))
            accumulated[name]["jackknife_coverage"] += float(jk_covered.mean())
            accumulated[name]["jackknife_width"] += float(np.median(jk_width))
            accumulated[name]["classical_rejection_rate"] += float(rejected.mean())
            accumulated[name]["fisherz_coverage"] += float(fz_covered.mean())

    rows: list[CellResult] = []
    for name in FREQ_BANDS:
        bucket = accumulated[name]
        rows.append(
            CellResult(
                n_time=n_time,
                nw=nw,
                rho=rho,
                band=name,
                mfdb_coverage=bucket["mfdb_coverage"] / n_realizations,
                mfdb_width=bucket["mfdb_width"] / n_realizations,
                jackknife_coverage=bucket["jackknife_coverage"] / n_realizations,
                jackknife_width=bucket["jackknife_width"] / n_realizations,
                classical_rejection_rate=bucket["classical_rejection_rate"] / n_realizations,
                truth_above_threshold=truth_above_threshold[name],
                fisherz_coverage=bucket["fisherz_coverage"] / n_realizations,
            )
        )
    return rows


def run_benchmark(
    *,
    n_time_grid: Sequence[int],
    nw_grid: Sequence[float],
    rho_grid: Sequence[float],
    n_realizations: int,
    n_bootstrap: int,
    base_seed: int,
    output_dir: Path,
    verbose: bool = True,
) -> list[CellResult]:
    """Run the full Cartesian sweep and write CSV + markdown to ``output_dir``.

    Returns the list of :class:`CellResult` rows so callers (e.g. tests)
    can assert on the in-memory aggregates without re-parsing the CSV.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    band_variances = tune_band_variances(KIM_BA_BROWN_AR6_COEFFICIENTS, fs=FS)

    if verbose:
        bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
        band_freqs = bands[:, 1] / (2 * np.pi)
        print(f"AR(6) band centers (cyc/sample): {np.round(band_freqs, 4).tolist()}")
        print(f"FREQ_BANDS: {FREQ_BANDS}")

    rows: list[CellResult] = []
    cell_index = 0
    start = time.time()
    for n_time in n_time_grid:
        for nw in nw_grid:
            for rho in rho_grid:
                # Each cell consumes 2*n_realizations seeds (data + bootstrap),
                # so the per-cell stride must match to avoid overlap with the
                # next cell's data stream.
                seed = base_seed + cell_index * (2 * n_realizations)
                cell_index += 1
                cell_rows = _run_cell(
                    n_time=int(n_time),
                    nw=float(nw),
                    rho=float(rho),
                    n_realizations=n_realizations,
                    n_bootstrap=n_bootstrap,
                    band_variances=band_variances,
                    base_seed=seed,
                )
                rows.extend(cell_rows)
                if verbose:
                    print(
                        f"  N={n_time:>5d} NW={nw:.1f} rho={rho:.2f}  "
                        f"({time.time() - start:6.1f}s, {len(rows)} rows)",
                        flush=True,
                    )

    csv_path = output_dir / "coherence_benchmark.csv"
    md_path = output_dir / "coherence_benchmark.md"
    _write_csv(rows, csv_path)
    _write_markdown(rows, md_path)
    if verbose:
        print(f"Saved {csv_path}")
        print(f"Saved {md_path}")
        print(f"Total runtime: {time.time() - start:.1f}s")
        _print_headline(rows, n_realizations)
    return rows


def _write_csv(rows: Sequence[CellResult], path: Path) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.as_row())


def _print_headline(rows: Sequence[CellResult], n_realizations: int) -> None:
    """Emit a small descriptive table of representative cells.

    Picks the largest available `n_time` and `nw` and reports MFDB
    coverage, jackknife coverage, and classical rejection rate at every
    rho value. No comparative-superiority claims; numbers only.
    """
    if not rows:
        return
    largest_n_time = max(r.n_time for r in rows)
    largest_nw = max(r.nw for r in rows if r.n_time == largest_n_time)
    headline = [r for r in rows if r.n_time == largest_n_time and r.nw == largest_nw]
    print()
    print(
        f"Three-rhythm coherence benchmark, alpha = {ALPHA}, "
        f"n_realizations = {n_realizations}, n_time = {largest_n_time}, "
        f"NW = {largest_nw} (M = {headline[0].n_tapers})."
    )
    print(
        f"{'band':<7} {'rho':>6} {'MFDB cov':>10} {'JK cov':>10} "
        f"{'Classical rej':>14} {'Truth>thr':>12}"
    )
    for r in headline:
        print(
            f"{r.band:<7} {r.rho:>6.2f} {r.mfdb_coverage:>10.3f} "
            f"{r.jackknife_coverage:>10.3f} {r.classical_rejection_rate:>14.3f} "
            f"{r.truth_above_threshold:>12.3f}"
        )


def _markdown_row(r: CellResult) -> str:
    cells = (
        str(r.n_time),
        f"{r.nw:.1f}",
        f"{r.rho:.2f}",
        f"{r.mfdb_coverage:.3f}",
        f"{r.mfdb_width:.3f}",
        f"{r.jackknife_coverage:.3f}",
        f"{r.jackknife_width:.3f}",
        f"{r.classical_rejection_rate:.3f}",
        f"{r.truth_above_threshold:.3f}",
        f"{r.fisherz_coverage:.3f}",
        str(r.n_tapers),
    )
    return "| " + " | ".join(cells) + " |"


def _write_markdown(rows: Sequence[CellResult], path: Path) -> None:
    headers = (
        "n_time",
        "nw",
        "rho",
        "MFDB cov",
        "MFDB width",
        "JK cov",
        "JK width",
        "Classical rej",
        "Truth>thr",
        "Fisher-z cov",
        "M",
    )
    lines: list[str] = [
        "# Coherence benchmark",
        "",
        f"`alpha = {ALPHA}`. One section per frequency band.",
        "",
    ]
    for band in FREQ_BANDS:
        band_rows = [r for r in rows if r.band == band]
        lo, hi = FREQ_BANDS[band]
        lines.append(f"## band = {band!r} (frequencies in [{lo}, {hi}])")
        lines.append("")
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join("---" for _ in headers) + "|")
        lines.extend(_markdown_row(r) for r in band_rows)
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the coherence benchmark sweep.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use a small grid (1 N x 1 NW x 2 rho, 5 realizations, 100 bootstrap).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "paper" / "results",
        help="Directory to write coherence_benchmark.csv and coherence_benchmark.md into.",
    )
    args = parser.parse_args()

    if args.smoke:
        n_time_grid = (1024,)
        nw_grid = (4.0,)
        rho_grid = (0.0, 0.95)
        n_realizations = 5
        n_bootstrap = 100
    else:
        n_time_grid = (1024, 2048, 4096)
        nw_grid = (3.0, 4.0, 6.0)
        rho_grid = (0.0, 0.3, 0.6, 0.95)
        n_realizations = 100
        n_bootstrap = 300

    run_benchmark(
        n_time_grid=n_time_grid,
        nw_grid=nw_grid,
        rho_grid=rho_grid,
        n_realizations=n_realizations,
        n_bootstrap=n_bootstrap,
        base_seed=BASE_SEED,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
