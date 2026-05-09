"""Matplotlib helpers for visualising :class:`~mfdb.core.MFDBResult` objects.

The helpers in this module render results in a publication-friendly style.
Figure-specific layouts live in the project's ``scripts/`` directory; this
module supplies only reusable primitives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from .core import MFDBResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = [
    "OKABE_ITO",
    "apply_paper_style",
    "plot_coherence",
    "plot_mfdb_result",
    "plot_spectrum",
]


OKABE_ITO: dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}
"""Okabe-Ito colour-blind-safe palette [1]_.

References
----------
.. [1] Okabe, M., & Ito, K. (2008). Color universal design (CUD): How to
       make figures and presentations that are friendly to colorblind people.
"""


def apply_paper_style() -> None:
    """Configure matplotlib defaults for IEEE two-column publication figures.

    Sets sans-serif fonts, point sizes appropriate for ~3.5-inch column width,
    and PDF/PS rasterisation suitable for ``IEEEtran``. Idempotent: safe to
    call multiple times.
    """
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.0,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_mfdb_result(
    result: MFDBResult,
    ax: Axes | None = None,
    *,
    color: str = OKABE_ITO["blue"],
    label: str | None = None,
    truth: NDArray[np.floating] | None = None,
    truth_color: str = OKABE_ITO["black"],
    truth_label: str | None = "Theoretical",
    log_y: bool = False,
    fill_alpha: float = 0.25,
) -> Axes:
    """Plot a point estimate with bootstrap confidence band.

    Parameters
    ----------
    result : MFDBResult
        Output of :func:`mfdb.core.mfdb_spectrum` or
        :func:`mfdb.core.mfdb_coherence`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. A new figure is created if ``None``.
    color : str, optional
        Line and fill colour for the point estimate.
    label : str, optional
        Legend label for the point-estimate line.
    truth : NDArray[np.floating], optional
        Ground-truth values evaluated at ``result.frequencies``. If provided,
        an additional line is drawn for comparison.
    truth_color : str, optional
        Colour of the ground-truth line.
    truth_label : str, optional
        Legend label for the ground-truth line.
    log_y : bool, optional
        If True, use a logarithmic y-axis (useful for spectra).
    fill_alpha : float, optional
        Opacity of the CI shaded band. Default ``0.25``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes object that was drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(3.5, 2.5))

    ci_pct = round(100.0 * (1.0 - result.alpha))
    ax.fill_between(
        result.frequencies,
        result.ci_lower,
        result.ci_upper,
        color=color,
        alpha=fill_alpha,
        linewidth=0,
        label=f"{ci_pct}% CI",
    )
    ax.plot(result.frequencies, result.point_estimate, color=color, label=label)

    if truth is not None:
        ax.plot(
            result.frequencies,
            truth,
            color=truth_color,
            linestyle="--",
            label=truth_label,
        )

    if log_y:
        ax.set_yscale("log")
    ax.set_xlim(result.frequencies[0], result.frequencies[-1])
    ax.set_xlabel("Frequency (Hz)")
    return ax


def plot_spectrum(
    result: MFDBResult,
    ax: Axes | None = None,
    *,
    color: str = OKABE_ITO["blue"],
    label: str | None = None,
    truth: NDArray[np.floating] | None = None,
    truth_color: str = OKABE_ITO["black"],
    truth_label: str | None = "Theoretical",
    fill_alpha: float = 0.25,
) -> Axes:
    """Plot a univariate spectrum estimate (log-y axis).

    Thin wrapper around :func:`plot_mfdb_result` for spectra; sets a
    logarithmic y-axis and a "Power" label.
    """
    ax = plot_mfdb_result(
        result,
        ax=ax,
        color=color,
        label=label,
        truth=truth,
        truth_color=truth_color,
        truth_label=truth_label,
        log_y=True,
        fill_alpha=fill_alpha,
    )
    ax.set_ylabel("Power")
    return ax


def plot_coherence(
    result: MFDBResult,
    ax: Axes | None = None,
    *,
    color: str = OKABE_ITO["blue"],
    label: str | None = None,
    truth: NDArray[np.floating] | None = None,
    truth_color: str = OKABE_ITO["black"],
    truth_label: str | None = "Theoretical",
    fill_alpha: float = 0.25,
) -> Axes:
    """Plot a magnitude-squared coherence estimate (linear y in :math:`[0, 1]`)."""
    ax = plot_mfdb_result(
        result,
        ax=ax,
        color=color,
        label=label,
        truth=truth,
        truth_color=truth_color,
        truth_label=truth_label,
        log_y=False,
        fill_alpha=fill_alpha,
    )
    ax.set_ylabel("Coherence")
    ax.set_ylim(0.0, 1.0)
    return ax
