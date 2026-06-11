"""Multitaper Frequency-Domain Bootstrap for spectral analysis.

This package implements the MFDB procedure of Kim, Ba & Brown (2018) and the
bivariate extension to spectral coherence developed in this work. The default
import surface exposes pure-NumPy routines from :mod:`mfdb.core`, plus the
jackknife baseline from :mod:`mfdb.jackknife`. Submodules
:mod:`mfdb.simulation`, :mod:`mfdb.plotting`, and :mod:`mfdb.jax_backend`
must be imported explicitly.

Examples
--------
>>> import numpy as np
>>> from mfdb import mfdb_coherence
>>> rng = np.random.default_rng(0)
>>> x = rng.standard_normal(1024)
>>> y = 0.6 * x + rng.standard_normal(1024)
>>> result = mfdb_coherence(x, y, fs=1.0, n_iterations=200, rng=42)
>>> result.frequencies.shape, result.point_estimate.shape
((513,), (513,))

For complex coherency (preserving phase), use :func:`mfdb_coherency`:

>>> from mfdb import mfdb_coherency
>>> coh = mfdb_coherency(x, y, fs=1.0, n_iterations=200, rng=42)
>>> coh.coherency.dtype.kind  # complex
'c'
"""

from importlib.metadata import PackageNotFoundError, version

from .coherence_baselines import (
    coherence_null_threshold,
    fisher_z_coherence_interval,
)
from .core import (
    CoherencyResult,
    CrossSpectrumResult,
    MFDBResult,
    bootstrap_eigencoefficients,
    cross_spectral_matrix,
    cross_spectrum_confidence_ellipse,
    matrix_fractional_power,
    mfdb_coherence,
    mfdb_coherency,
    mfdb_cross_spectrum,
    mfdb_spectrum,
    multitaper_eigencoefficients,
    phase_confidence_band,
    standardize_residuals,
    whiten_eigencoefficients,
)
from .jackknife import fisher_z_coherence, jackknife_coherence, jackknife_spectrum

try:
    __version__: str = version("mfdb")
except PackageNotFoundError:  # package not installed (e.g. running from source tree)
    __version__ = "0.0.0+unknown"

__all__ = [
    "CoherencyResult",
    "CrossSpectrumResult",
    "MFDBResult",
    "__version__",
    "bootstrap_eigencoefficients",
    "coherence_null_threshold",
    "cross_spectral_matrix",
    "cross_spectrum_confidence_ellipse",
    "fisher_z_coherence",
    "fisher_z_coherence_interval",
    "jackknife_coherence",
    "jackknife_spectrum",
    "matrix_fractional_power",
    "mfdb_coherence",
    "mfdb_coherency",
    "mfdb_cross_spectrum",
    "mfdb_spectrum",
    "multitaper_eigencoefficients",
    "phase_confidence_band",
    "standardize_residuals",
    "whiten_eigencoefficients",
]
