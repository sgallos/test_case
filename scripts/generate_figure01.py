r"""Figure 1 -- three-rhythm bivariate validation with phase-corrected MFDB.

Layout (seven rows):

(a) Naive MFDB coherence CI (95% bootstrap CI on |gamma|^2) for one display
    realization, overlaid with jackknife baseline.
(b) Empirical coverage of the naive CI over 200 realizations.
(pre) Bootstrap coherence distributions *before* phase correction at the three
    AR(2) peak frequencies (one column per frequency).
(c) Bootstrap cross-spectrum distributions at the three AR(2) peak
    frequencies, showing confidence ellipses (MFDB, jackknife, analytic).
    The spread at the null band motivates the phase correction.
(post) Bootstrap coherence distributions *after* phase correction.
(d) Phase-corrected MFDB coherence CI, overlaid with jackknife baseline.
(e) Empirical coverage of the corrected CI over 200 realizations.

Data cache: ``paper/data/figure01_data.npz`` (delete to recompute).
Outputs: ``paper/figures/figure01.{pdf,png}``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2
from scipy.stats import f as f_dist

from mfdb.core import (
    _EIGENVALUE_FLOOR,  # type: ignore[attr-defined]
    _bivariate_mfdb_bootstrap,  # type: ignore[attr-defined]
    _coherence_ci_signed,  # type: ignore[attr-defined]
    _coherence_from_csm,  # type: ignore[attr-defined]
    multitaper_eigencoefficients,
)
from mfdb.jackknife import jackknife_coherence
from mfdb.plotting import OKABE_ITO, apply_paper_style
from mfdb.simulation import (
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    _ar2_spectrum_per_band,  # type: ignore[attr-defined]
    factor_ar_polynomial,
    generate_three_rhythm_bivariate,
    three_rhythm_coherence,
    tune_band_variances,
)

FS: float = 1.0
N_TIME: int = 8192
N_BOOTSTRAP: int = 500
N_REALIZATIONS_FOR_COVERAGE: int = 200
TIME_HALF_BANDWIDTH: float = 6.0
BAND_CORRELATIONS: tuple[float, float, float] = (0.55, 0.0, 0.95)
ALPHA: float = 0.05
DISPLAY_REALIZATION_SEED: int = 10
COVERAGE_BASE_SEED: int = 1000
XLIM_HZ: tuple[float, float] = (0.0, 0.30)
N_ELLIPSE_POINTS: int = 300
SCATTER_ALPHA: float = 0.15
SCATTER_SIZE: float = 1.5


def _output_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "paper" / "figures"


def _cache_path() -> Path:
    return Path(__file__).resolve().parent.parent / "paper" / "data" / "figure01_data.npz"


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


# ---------------------------------------------------------------------------
# Data computation and caching
# ---------------------------------------------------------------------------


def _run_coverage_analysis(
    truth: np.ndarray,
    *,
    band_variances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run coverage sweep; return mean coverage at each frequency for naive, corrected, JK."""
    bv_kwargs = {
        "fs": FS,
        "n_iterations": N_BOOTSTRAP,
        "time_half_bandwidth": TIME_HALF_BANDWIDTH,
        "n_tapers": None,
    }
    jk_kwargs = {"fs": FS, "alpha": ALPHA, "time_half_bandwidth": TIME_HALF_BANDWIDTH}

    n_freq = len(truth)
    print(f"Computing coverage over {N_REALIZATIONS_FOR_COVERAGE} realizations...", flush=True)
    covered_naive = np.empty((N_REALIZATIONS_FOR_COVERAGE, n_freq), dtype=bool)
    covered_corrected = np.empty((N_REALIZATIONS_FOR_COVERAGE, n_freq), dtype=bool)
    covered_jk = np.empty((N_REALIZATIONS_FOR_COVERAGE, n_freq), dtype=bool)

    for i in range(N_REALIZATIONS_FOR_COVERAGE):
        seed = COVERAGE_BASE_SEED + i
        xi, yi = _simulate_pair(seed, band_variances=band_variances)
        # Equivalent to mfdb_coherence(xi, yi, ...) but called once to share
        # csm_boot between the naive and corrected CIs.
        _, csm_i, csm_boot_i = _bivariate_mfdb_bootstrap(xi, yi, rng=seed, **bv_kwargs)

        # Naive CI: mfdb_coherence(..., phase_correction=False)
        coh_boot_i = _coherence_from_csm(csm_boot_i)
        ci_lo_i = np.percentile(coh_boot_i, 100.0 * ALPHA / 2.0, axis=0)
        ci_hi_i = np.percentile(coh_boot_i, 100.0 * (1.0 - ALPHA / 2.0), axis=0)

        # Corrected CI: mfdb_coherence(..., phase_correction=True)
        ci_lo_c, ci_hi_c = _coherence_ci_signed(csm_i, csm_boot_i, ALPHA)

        covered_naive[i] = (ci_lo_i <= truth) & (truth <= ci_hi_i)
        covered_corrected[i] = (ci_lo_c <= truth) & (truth <= ci_hi_c)

        # Jackknife CI: jackknife_coherence(xi, yi, ...)
        res_jk_i = jackknife_coherence(xi, yi, **jk_kwargs)
        covered_jk[i] = (res_jk_i.ci_lower <= truth) & (truth <= res_jk_i.ci_upper)

    return covered_naive.mean(axis=0), covered_corrected.mean(axis=0), covered_jk.mean(axis=0)


def _compute_data(
    *,
    bands: np.ndarray,
    peak_freqs: np.ndarray,
    band_variances: np.ndarray,
    correlations: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run all expensive computations for Figure 1 and return a flat dict of arrays."""
    bv_kwargs = {
        "fs": FS,
        "n_iterations": N_BOOTSTRAP,
        "time_half_bandwidth": TIME_HALF_BANDWIDTH,
        "n_tapers": None,
    }
    jk_kwargs = {"fs": FS, "alpha": ALPHA, "time_half_bandwidth": TIME_HALF_BANDWIDTH}

    # --- Display realization: single bootstrap run ---
    # Equivalent to mfdb_coherence(x, y, ...) but called once so csm_boot is
    # shared between the naive CI, corrected CI, and cross-spectrum panels.
    x, y = _simulate_pair(DISPLAY_REALIZATION_SEED, band_variances=band_variances)
    freqs, csm, csm_boot = _bivariate_mfdb_bootstrap(
        x, y, rng=DISPLAY_REALIZATION_SEED, **bv_kwargs
    )

    # Point estimate and naive CI: mfdb_coherence(..., phase_correction=False)
    point_est = _coherence_from_csm(csm)  # (n_freq,)
    coh_boot = _coherence_from_csm(csm_boot)  # (n_iter, n_freq)
    ci_lo_naive = np.percentile(coh_boot, 100.0 * ALPHA / 2.0, axis=0)
    ci_hi_naive = np.percentile(coh_boot, 100.0 * (1.0 - ALPHA / 2.0), axis=0)

    # Signed-projection (corrected) CI and distribution: mfdb_coherence(..., phase_correction=True)
    # q_boot is also needed for the distribution histograms, which mfdb_coherence does not expose.
    s_xy_hat = csm[:, 0, 1]
    hat_unit = s_xy_hat / np.maximum(np.abs(s_xy_hat), _EIGENVALUE_FLOOR)
    p_boot = np.real(csm_boot[:, :, 0, 1] * np.conj(hat_unit))  # (n_iter, n_freq)
    auto_denom = np.sqrt(
        np.maximum(
            np.real(csm_boot[:, :, 0, 0]) * np.real(csm_boot[:, :, 1, 1]),
            _EIGENVALUE_FLOOR,
        )
    )
    q_boot = p_boot / auto_denom  # signed sqrt coherence
    coh_boot_corr = np.clip(q_boot, 0.0, 1.0) ** 2  # (n_iter, n_freq)
    ci_lo_corr = np.clip(np.percentile(q_boot, 100.0 * ALPHA / 2.0, axis=0), 0.0, 1.0) ** 2
    ci_hi_corr = np.clip(np.percentile(q_boot, 100.0 * (1.0 - ALPHA / 2.0), axis=0), 0.0, 1.0) ** 2

    # Jackknife for display realization
    res_jk = jackknife_coherence(x, y, **jk_kwargs)

    # Analytic truth
    truth = three_rhythm_coherence(
        KIM_BA_BROWN_AR6_COEFFICIENTS, freqs, correlations, fs=FS, band_variances=band_variances
    )

    # Eigencoeffs for jackknife cross-spectrum ellipses
    signals = np.stack([x, y], axis=0)
    _, eigencoeffs = multitaper_eigencoefficients(
        signals, fs=FS, time_half_bandwidth=TIME_HALF_BANDWIDTH
    )
    n_tapers = eigencoeffs.shape[1]

    # True complex cross-spectrum
    band_predictors = _ar2_spectrum_per_band(bands, freqs, fs=FS)
    s_xy_true = (band_variances * correlations) @ band_predictors  # (n_freq,) complex

    # Peak frequency indices
    peak_freq_indices = np.array([int(np.argmin(np.abs(freqs - f))) for f in peak_freqs])

    # Slice to peak frequencies for panel data
    coh_boot_peaks = coh_boot[:, peak_freq_indices]  # (n_iter, 3)
    coh_boot_corr_peaks = coh_boot_corr[:, peak_freq_indices]  # (n_iter, 3)
    sxy_boot_peaks = csm_boot[:, peak_freq_indices, 0, 1]  # (n_iter, 3) complex
    csm_peaks = csm[peak_freq_indices]  # (3, 2, 2) complex
    eigencoeffs_peaks = eigencoeffs[:, :, peak_freq_indices]  # (2, n_tapers, 3)
    s_xy_true_peaks = s_xy_true[peak_freq_indices]  # (3,) complex

    # --- Coverage analysis ---
    cov_naive, cov_corrected, cov_jk = _run_coverage_analysis(truth, band_variances=band_variances)

    return {
        "freqs": freqs,
        "truth": truth,
        "point_est": point_est,
        "ci_lo_naive": ci_lo_naive,
        "ci_hi_naive": ci_hi_naive,
        "ci_lo_corr": ci_lo_corr,
        "ci_hi_corr": ci_hi_corr,
        "jk_lo": res_jk.ci_lower,
        "jk_hi": res_jk.ci_upper,
        "peak_freq_indices": peak_freq_indices,
        "coh_boot_peaks": coh_boot_peaks,
        "coh_boot_corr_peaks": coh_boot_corr_peaks,
        "sxy_boot_peaks": sxy_boot_peaks,
        "csm_peaks": csm_peaks,
        "eigencoeffs_peaks": eigencoeffs_peaks,
        "s_xy_true_peaks": s_xy_true_peaks,
        "n_tapers": np.array([n_tapers]),
        "cov_naive": cov_naive,
        "cov_corrected": cov_corrected,
        "cov_jk": cov_jk,
    }


def _load_or_compute(
    *,
    bands: np.ndarray,
    peak_freqs: np.ndarray,
    band_variances: np.ndarray,
    correlations: np.ndarray,
    force_recompute: bool = False,
) -> dict[str, np.ndarray]:
    cache = _cache_path()
    if cache.exists() and not force_recompute:
        print(f"Loading cached data from {cache}", flush=True)
        return dict(np.load(cache, allow_pickle=False))
    data = _compute_data(
        bands=bands,
        peak_freqs=peak_freqs,
        band_variances=band_variances,
        correlations=correlations,
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **data)
    print(f"Saved data cache to {cache}", flush=True)
    return data


# ---------------------------------------------------------------------------
# Cross-spectrum panel helpers
# ---------------------------------------------------------------------------


def _ellipse_boundary(
    center: np.ndarray, cov: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 2.0 * np.pi, N_ELLIPSE_POINTS)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    L = eigvecs @ np.diag(np.sqrt(eigvals))
    unit = np.stack([np.cos(t), np.sin(t)], axis=0)
    pts = center[:, np.newaxis] + radius * (L @ unit)
    return pts[0], pts[1]


def _draw_arrow(ax: plt.Axes, end: tuple[float, float], *, color: str, zorder: int = 5) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=(0.0, 0.0),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2, "mutation_scale": 7},
        zorder=zorder,
    )


def _mfdb_ellipse(
    sxy_samples: np.ndarray,  # (n_iter,) complex
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    ri = np.stack([np.real(sxy_samples), np.imag(sxy_samples)], axis=1)
    center = ri.mean(axis=0)
    cov = np.cov(ri, rowvar=False)
    radius = float(np.sqrt(chi2.ppf(1.0 - alpha, df=2)))
    return center, cov, radius


def _jackknife_ellipse(
    jx: np.ndarray, jy: np.ndarray, *, alpha: float
) -> tuple[np.ndarray, np.ndarray, float]:
    n = jx.shape[0]
    products = jx * np.conj(jy)
    s_xy_hat = np.mean(products)
    center = np.array([np.real(s_xy_hat), np.imag(s_xy_hat)])
    ri = np.stack([np.real(products), np.imag(products)], axis=1)
    cov = np.cov(ri, rowvar=False) / n
    f_crit = float(f_dist.ppf(1.0 - alpha, dfn=2, dfd=n - 2))
    radius = float(np.sqrt(2.0 * (n - 1) / (n - 2) * f_crit))
    return center, cov, radius


def _analytic_ellipse(
    csm_f: np.ndarray, n_tapers: int, *, alpha: float
) -> tuple[np.ndarray, np.ndarray, float]:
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


# ---------------------------------------------------------------------------
# Coherence and coverage panel helpers
# ---------------------------------------------------------------------------


def _plot_coherence_panel(
    ax: plt.Axes,
    freqs: np.ndarray,
    point_est: np.ndarray,
    ci_lo: np.ndarray,
    ci_hi: np.ndarray,
    jk_lo: np.ndarray,
    jk_hi: np.ndarray,
    truth: np.ndarray,
    *,
    label_prefix: str,
    show_legend: bool,
) -> None:
    ax.fill_between(
        freqs,
        ci_lo,
        ci_hi,
        color=OKABE_ITO["sky_blue"],
        alpha=0.28,
        linewidth=0,
        label=f"{label_prefix} MFDB 95% CI",
    )
    ax.plot(
        freqs,
        jk_lo,
        color=OKABE_ITO["orange"],
        linewidth=0.6,
        linestyle="--",
        label="Jackknife 95% CI",
    )
    ax.plot(freqs, jk_hi, color=OKABE_ITO["orange"], linewidth=0.6, linestyle="--")
    ax.plot(
        freqs,
        point_est,
        color=OKABE_ITO["blue"],
        linewidth=0.75,
        label="MFDB estimate",
        zorder=3,
    )
    ax.plot(
        freqs,
        truth,
        color=OKABE_ITO["black"],
        linestyle="--",
        linewidth=1.0,
        label="Analytic coherence",
        zorder=4,
    )
    ax.set_xlim(*XLIM_HZ)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Coherence")
    if show_legend:
        ax.legend(
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.88,
            loc="upper left",
            fontsize=6,
        )


def _plot_coverage_panel(
    ax: plt.Axes,
    freqs: np.ndarray,
    coverage_mfdb: np.ndarray,
    coverage_jk: np.ndarray,
    *,
    mfdb_label: str,
    show_legend: bool,
    show_xlabel: bool = True,
) -> None:
    def _mask(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[[0, -1]] = np.nan
        return out

    ax.plot(freqs, _mask(coverage_mfdb), color=OKABE_ITO["blue"], linewidth=0.8, label=mfdb_label)
    ax.plot(
        freqs,
        _mask(coverage_jk),
        color=OKABE_ITO["orange"],
        linewidth=0.8,
        linestyle="--",
        label="Jackknife",
    )
    ax.axhline(1.0 - ALPHA, color=OKABE_ITO["black"], linestyle="--", linewidth=0.6)
    ax.set_xlim(*XLIM_HZ)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 0.95])
    ax.set_xticks(np.linspace(XLIM_HZ[0], XLIM_HZ[1], 4))
    ax.set_ylabel("Coverage")
    if show_xlabel:
        ax.set_xlabel("Frequency (cycles/sample)")
    if show_legend:
        ax.legend(frameon=False, fontsize=6, loc="lower right")


# ---------------------------------------------------------------------------
# Distribution panel helper
# ---------------------------------------------------------------------------


def _plot_distribution_panel(
    ax: plt.Axes,
    coh_values: np.ndarray,
    ci_lo: float,
    ci_hi: float,
    point_est: float,
    truth_val: float,
    *,
    show_legend: bool = False,
) -> None:
    """Histogram of bootstrap coherence distribution with CI bounds as vertical lines."""
    ax.hist(
        coh_values,
        bins=50,
        range=(0.0, 1.0),
        density=True,
        color=OKABE_ITO["sky_blue"],
        alpha=0.60,
        linewidth=0,
        label="Bootstrap",
    )
    ax.axvline(
        ci_lo,
        color=OKABE_ITO["blue"],
        lw=1.0,
        linestyle="--",
        zorder=5,
        label="95% CI",
    )
    ax.axvline(ci_hi, color=OKABE_ITO["blue"], lw=1.0, linestyle="--", zorder=5)
    ax.axvline(
        point_est,
        color=OKABE_ITO["blue"],
        lw=0.9,
        zorder=4,
        label="Point est.",
    )
    ax.axvline(
        truth_val,
        color=OKABE_ITO["black"],
        lw=1.0,
        linestyle=":",
        zorder=6,
        label="Truth",
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_yticks([])
    ax.tick_params(labelsize=6)
    if show_legend:
        ax.legend(
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.88,
            fontsize=5,
            loc="upper right",
            handlelength=1.2,
        )


def _add_null_zoom_inset(
    ax: plt.Axes,
    coh_values: np.ndarray,
    ci_lo: float,
    ci_hi: float,
    point_est: float,
    truth_val: float,
    *,
    zoom_max: float = 0.06,
) -> None:
    """Add a zoomed inset near coherence = 0 for the null-band distribution panel."""
    inset = ax.inset_axes([0.42, 0.28, 0.55, 0.68])
    inset.hist(
        coh_values,
        bins=40,
        range=(0.0, zoom_max),
        density=True,
        color=OKABE_ITO["sky_blue"],
        alpha=0.60,
        linewidth=0,
    )
    for val, kw in [
        (ci_lo, {"color": OKABE_ITO["blue"], "lw": 1.0, "linestyle": "--"}),
        (ci_hi, {"color": OKABE_ITO["blue"], "lw": 1.0, "linestyle": "--"}),
        (point_est, {"color": OKABE_ITO["blue"], "lw": 0.9}),
        (truth_val, {"color": OKABE_ITO["black"], "lw": 1.0, "linestyle": ":"}),
    ]:
        if val <= zoom_max:
            inset.axvline(val, zorder=5, **kw)
    inset.set_xlim(-zoom_max * 0.08, zoom_max)
    inset.set_yticks([])
    inset.tick_params(labelsize=5)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(force_recompute: bool = False) -> None:
    apply_paper_style()
    output_dir = _output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    bands = factor_ar_polynomial(KIM_BA_BROWN_AR6_COEFFICIENTS)
    peak_freqs = bands[:, 1] / (2.0 * np.pi)
    band_variances = tune_band_variances(KIM_BA_BROWN_AR6_COEFFICIENTS, fs=FS)
    correlations = np.asarray(BAND_CORRELATIONS)

    d = _load_or_compute(
        bands=bands,
        peak_freqs=peak_freqs,
        band_variances=band_variances,
        correlations=correlations,
        force_recompute=force_recompute,
    )

    freqs = d["freqs"]
    truth = d["truth"]
    point_est = d["point_est"]
    ci_lo_naive = d["ci_lo_naive"]
    ci_hi_naive = d["ci_hi_naive"]
    ci_lo_corr = d["ci_lo_corr"]
    ci_hi_corr = d["ci_hi_corr"]
    jk_lo = d["jk_lo"]
    jk_hi = d["jk_hi"]
    peak_freq_indices = d["peak_freq_indices"].astype(int)
    coh_boot_peaks = d["coh_boot_peaks"]
    coh_boot_corr_peaks = d["coh_boot_corr_peaks"]
    sxy_boot_peaks = d["sxy_boot_peaks"]
    csm_peaks = d["csm_peaks"]
    eigencoeffs_peaks = d["eigencoeffs_peaks"]
    s_xy_true_peaks = d["s_xy_true_peaks"]
    n_tapers = int(d["n_tapers"][0])
    cov_naive = d["cov_naive"]
    cov_corrected = d["cov_corrected"]
    cov_jk = d["cov_jk"]

    # --- Figure layout ---
    band_labels = [
        r"Low  ($\rho{=}0.55$, $C{\approx}0.30$)",
        r"Null ($\rho{=}0$, $C{=}0$)",
        r"High ($\rho{=}0.95$, $C{\approx}0.90$)",
    ]

    mosaic = [
        ["a", "a", "a"],
        ["b", "b", "b"],
        ["pre0", "pre1", "pre2"],
        ["c0", "c1", "c2"],
        ["post0", "post1", "post2"],
        ["d", "d", "d"],
        ["e", "e", "e"],
    ]
    fig, axes = plt.subplot_mosaic(
        mosaic,
        figsize=(7.0, 9.0),
        height_ratios=[2.2, 1.0, 1.2, 2.8, 1.2, 2.2, 1.0],
        gridspec_kw={"hspace": 0.65, "wspace": 0.30},
    )

    # (a) Naive coherence
    _plot_coherence_panel(
        axes["a"],
        freqs,
        point_est,
        ci_lo_naive,
        ci_hi_naive,
        jk_lo,
        jk_hi,
        truth,
        label_prefix="Naive",
        show_legend=True,
    )
    axes["a"].set_title("(a) Naive coherence CI", fontsize=8, loc="left")

    # (b) Naive coverage
    _plot_coverage_panel(
        axes["b"],
        freqs,
        cov_naive,
        cov_jk,
        mfdb_label="Naive MFDB",
        show_legend=True,
        show_xlabel=False,
    )
    axes["b"].set_title("(b) Coverage — naive", fontsize=8, loc="left")

    # (pre) Bootstrap coherence distributions before correction
    for i in range(3):
        ax = axes[f"pre{i}"]
        freq_idx = peak_freq_indices[i]
        _plot_distribution_panel(
            ax,
            coh_boot_peaks[:, i],
            float(ci_lo_naive[freq_idx]),
            float(ci_hi_naive[freq_idx]),
            float(point_est[freq_idx]),
            float(truth[freq_idx]),
            show_legend=(i == 0),
        )
        ax.set_title(band_labels[i], fontsize=7)
    _add_null_zoom_inset(
        axes["pre1"],
        coh_boot_peaks[:, 1],
        float(ci_lo_naive[peak_freq_indices[1]]),
        float(ci_hi_naive[peak_freq_indices[1]]),
        float(point_est[peak_freq_indices[1]]),
        float(truth[peak_freq_indices[1]]),
    )
    axes["pre1"].set_xlabel("Coherence", fontsize=7)
    axes["pre0"].set_ylabel("Before\ncorrection", fontsize=7)

    # (c) Cross-spectrum panels
    ax_c = [axes["c0"], axes["c1"], axes["c2"]]
    for i, (ax, _label) in enumerate(zip(ax_c, band_labels, strict=True)):
        sxy_samples = sxy_boot_peaks[:, i]
        center_b, cov_b, radius_b = _mfdb_ellipse(sxy_samples, alpha=ALPHA)
        ex_b, ey_b = _ellipse_boundary(center_b, cov_b, radius_b)

        jx = eigencoeffs_peaks[0, :, i]
        jy = eigencoeffs_peaks[1, :, i]
        center_j, cov_j, radius_j = _jackknife_ellipse(jx, jy, alpha=ALPHA)
        ex_j, ey_j = _ellipse_boundary(center_j, cov_j, radius_j)

        center_a, cov_a, radius_a = _analytic_ellipse(csm_peaks[i], n_tapers, alpha=ALPHA)
        ex_a, ey_a = _ellipse_boundary(center_a, cov_a, radius_a)

        ax.scatter(
            np.real(sxy_samples),
            np.imag(sxy_samples),
            s=SCATTER_SIZE,
            color=OKABE_ITO["sky_blue"],
            alpha=SCATTER_ALPHA,
            linewidths=0,
        )
        ax.plot(
            ex_b, ey_b, color=OKABE_ITO["blue"], linewidth=1.0, label="MFDB" if i == 0 else None
        )
        ax.plot(
            ex_j,
            ey_j,
            color=OKABE_ITO["orange"],
            linewidth=1.0,
            linestyle="--",
            label="Jackknife" if i == 0 else None,
        )
        ax.plot(
            ex_a,
            ey_a,
            color=OKABE_ITO["black"],
            linewidth=1.0,
            linestyle=":",
            label="Analytic" if i == 0 else None,
        )

        _draw_arrow(ax, (center_b[0], center_b[1]), color=OKABE_ITO["blue"], zorder=6)
        ax.plot(
            float(np.real(s_xy_true_peaks[i])),
            0.0,
            marker="o",
            color=OKABE_ITO["black"],
            markersize=3,
            linewidth=0,
            zorder=7,
            label="True $S_{xy}$" if i == 0 else None,
        )

        ax.axhline(0.0, color=OKABE_ITO["black"], linewidth=0.4, linestyle="--", zorder=1)
        ax.axvline(0.0, color=OKABE_ITO["black"], linewidth=0.4, linestyle="--", zorder=1)
        ax.set_xlabel(r"Re $S_{xy}$", fontsize=7)
        if i == 0:
            ax.set_ylabel(r"Im $S_{xy}$", fontsize=7)
        ax.tick_params(labelsize=6)

        all_re = np.concatenate(
            [
                np.real(sxy_samples),
                ex_b,
                ex_j,
                ex_a,
                [0.0, center_b[0], float(np.real(s_xy_true_peaks[i]))],
            ]
        )
        all_im = np.concatenate([np.imag(sxy_samples), ey_b, ey_j, ey_a, [0.0, center_b[1], 0.0]])
        lim = max(np.abs(all_re).max(), np.abs(all_im).max()) * 1.08

        # Projection direction: the line bootstrap samples are projected onto for the corrected CI
        s_xy_peak = complex(csm_peaks[i, 0, 1])
        if np.abs(s_xy_peak) > _EIGENVALUE_FLOOR:
            hat = s_xy_peak / np.abs(s_xy_peak)
            dx, dy = float(np.real(hat)), float(np.imag(hat))
            ax.plot(
                [-lim * dx, lim * dx],
                [-lim * dy, lim * dy],
                color=OKABE_ITO["blue"],
                linewidth=0.5,
                linestyle="--",
                zorder=0,
            )

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")

    ax_c[0].legend(
        frameon=False,
        fontsize=5,
        loc="lower left",
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.2,
    )
    ax_c[0].set_title("(c) Bootstrap cross-spectrum $S_{xy}(f)$", fontsize=8, loc="left")

    # (post) Bootstrap coherence distributions after correction
    for i in range(3):
        ax = axes[f"post{i}"]
        freq_idx = peak_freq_indices[i]
        _plot_distribution_panel(
            ax,
            coh_boot_corr_peaks[:, i],
            float(ci_lo_corr[freq_idx]),
            float(ci_hi_corr[freq_idx]),
            float(point_est[freq_idx]),
            float(truth[freq_idx]),
        )
    _add_null_zoom_inset(
        axes["post1"],
        coh_boot_corr_peaks[:, 1],
        float(ci_lo_corr[peak_freq_indices[1]]),
        float(ci_hi_corr[peak_freq_indices[1]]),
        float(point_est[peak_freq_indices[1]]),
        float(truth[peak_freq_indices[1]]),
    )
    axes["post1"].set_xlabel("Coherence", fontsize=7)
    axes["post0"].set_ylabel("After\ncorrection", fontsize=7)

    # (d) Corrected coherence
    _plot_coherence_panel(
        axes["d"],
        freqs,
        point_est,
        ci_lo_corr,
        ci_hi_corr,
        jk_lo,
        jk_hi,
        truth,
        label_prefix="Corrected",
        show_legend=False,
    )
    axes["d"].set_title("(d) Corrected coherence CI", fontsize=8, loc="left")

    # (e) Corrected coverage
    _plot_coverage_panel(
        axes["e"],
        freqs,
        cov_corrected,
        cov_jk,
        mfdb_label="Corrected MFDB",
        show_legend=True,
    )
    axes["e"].set_title("(e) Coverage — corrected", fontsize=8, loc="left")

    pdf_path = output_dir / "figure01.pdf"
    png_path = output_dir / "figure01.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")

    for f0, i in zip(peak_freqs, peak_freq_indices, strict=True):
        print(
            f"  f={f0:.3f}: truth={truth[i]:.3f} | "
            f"Naive CI=[{ci_lo_naive[i]:.3f}, {ci_hi_naive[i]:.3f}] | "
            f"Corrected CI=[{ci_lo_corr[i]:.3f}, {ci_hi_corr[i]:.3f}] | "
            f"JK=[{jk_lo[i]:.3f}, {jk_hi[i]:.3f}]"
        )

    def _nanmean_interior(arr: np.ndarray) -> float:
        out = arr.copy().astype(float)
        out[[0, -1]] = np.nan
        return float(np.nanmean(out))

    print(
        f"Mean coverage: Naive={_nanmean_interior(cov_naive):.3f} | "
        f"Corrected={_nanmean_interior(cov_corrected):.3f} | "
        f"JK={_nanmean_interior(cov_jk):.3f} "
        f"(nominal {1.0 - ALPHA:.2f})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figure 1")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore cached data and rerun all simulations",
    )
    args = parser.parse_args()
    main(force_recompute=args.recompute)
