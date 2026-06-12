"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from mfdb.simulation import (
    DERIVATION_VAR1_MATRIX,
    KIM_BA_BROWN_AR6_COEFFICIENTS,
    generate_ar_process,
    generate_phase_lag_signals,
    generate_var1_process,
)


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic NumPy generator seeded for reproducibility."""
    return np.random.default_rng(42)


@pytest.fixture
def ar6_signal() -> np.ndarray:
    """1024-sample AR(6) realization using the Kim-Ba-Brown coefficients."""
    return generate_ar_process(KIM_BA_BROWN_AR6_COEFFICIENTS, n_time=1024, rng=42)


@pytest.fixture
def var1_signals() -> tuple[np.ndarray, np.ndarray]:
    """Bivariate VAR(1) realization (X, Y), 2048 samples each, seed=42."""
    sig = generate_var1_process(DERIVATION_VAR1_MATRIX, n_time=2048, rng=42)
    return sig[0], sig[1]


@pytest.fixture
def phase_lag_signals() -> tuple[np.ndarray, np.ndarray]:
    """Bivariate pair with a known integer-sample lag at fs=1000, f=20Hz, L=5."""
    sig = generate_phase_lag_signals(
        n_time=4096,
        fs=1000.0,
        frequency=20.0,
        lag_samples=5,
        rng=42,
    )
    return sig[0], sig[1]


@pytest.fixture
def phase_lag_signals_zero() -> tuple[np.ndarray, np.ndarray]:
    """Zero-lag variant of :func:`phase_lag_signals` for sign-convention checks."""
    sig = generate_phase_lag_signals(
        n_time=4096,
        fs=1000.0,
        frequency=20.0,
        lag_samples=0,
        rng=42,
    )
    return sig[0], sig[1]
