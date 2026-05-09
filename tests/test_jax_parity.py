"""Numerical parity between the NumPy core and the JAX backend.

Deterministic operations (eigencoefficients, CSM, fractional power, whitening,
standardization) must agree to floating-point tolerance. The bootstrap step
uses different RNG primitives across backends and is therefore checked only
for shape and statistical reasonableness.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
# Match the float64 default of NumPy so parity tests can use tight tolerances.
jax.config.update("jax_enable_x64", True)
jnp = pytest.importorskip("jax.numpy")

from mfdb import core as np_core  # noqa: E402
from mfdb import jax_backend as jax_core  # noqa: E402

pytestmark = pytest.mark.jax

_TOL = 1e-10


def _to_np(arr: jax.Array) -> np.ndarray:
    return np.asarray(arr)


def test_multitaper_eigencoefficients_parity(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    signals = np.stack([x, y])
    f_np, e_np = np_core.multitaper_eigencoefficients(signals, fs=1.0)
    f_jx, e_jx = jax_core.multitaper_eigencoefficients(jnp.asarray(signals), fs=1.0)
    np.testing.assert_allclose(_to_np(f_jx), f_np, atol=_TOL)
    np.testing.assert_allclose(_to_np(e_jx), e_np, atol=_TOL)


def test_cross_spectral_matrix_parity(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    _, eigencoeffs_np = np_core.multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
    eigencoeffs_jx = jnp.asarray(eigencoeffs_np)
    csm_np = np_core.cross_spectral_matrix(eigencoeffs_np)
    csm_jx = jax_core.cross_spectral_matrix(eigencoeffs_jx)
    np.testing.assert_allclose(_to_np(csm_jx), csm_np, atol=_TOL)


def test_matrix_fractional_power_parity(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    _, eigencoeffs = np_core.multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
    csm = np_core.cross_spectral_matrix(eigencoeffs)
    np_inv_sqrt = np_core.matrix_fractional_power(csm, -0.5)
    jx_inv_sqrt = jax_core.matrix_fractional_power(jnp.asarray(csm), -0.5)
    # Eigendecompositions can have sign ambiguities; compare via the well-defined
    # quantity inv_sqrt @ csm @ inv_sqrt which should equal I in both cases.
    np_id = np_inv_sqrt @ csm @ np_inv_sqrt
    jx_id = jx_inv_sqrt @ jnp.asarray(csm) @ jx_inv_sqrt
    np.testing.assert_allclose(_to_np(jx_id), np_id, atol=_TOL)


def test_whiten_and_standardize_parity(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    _, eigencoeffs = np_core.multitaper_eigencoefficients(np.stack([x, y]), fs=1.0)
    csm = np_core.cross_spectral_matrix(eigencoeffs)
    inv_sqrt = np_core.matrix_fractional_power(csm, -0.5)

    np_res = np_core.standardize_residuals(np_core.whiten_eigencoefficients(eigencoeffs, inv_sqrt))
    jx_res = jax_core.standardize_residuals(
        jax_core.whiten_eigencoefficients(jnp.asarray(eigencoeffs), jnp.asarray(inv_sqrt))
    )
    np.testing.assert_allclose(_to_np(jx_res), np_res, atol=_TOL)


def test_high_level_coherence_shape_and_range(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    key = jax.random.PRNGKey(0)
    res = jax_core.mfdb_coherence(jnp.asarray(x), jnp.asarray(y), fs=1.0, key=key, n_iterations=100)
    assert res.point_estimate.shape == res.frequencies.shape
    coh = _to_np(res.point_estimate)
    assert ((coh >= 0.0) & (coh <= 1.0)).all()
    lower = _to_np(res.ci_lower)
    upper = _to_np(res.ci_upper)
    assert (lower <= upper).all()


def test_high_level_coherence_rejects_invalid_alpha(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = var1_signals
    with pytest.raises(ValueError, match="alpha must be in"):
        jax_core.mfdb_coherence(
            jnp.asarray(x),
            jnp.asarray(y),
            fs=1.0,
            key=jax.random.PRNGKey(0),
            alpha=1.5,
        )


def test_high_level_spectrum_rejects_invalid_n_iterations(ar6_signal: np.ndarray) -> None:
    with pytest.raises(ValueError, match="n_iterations must be >= 1"):
        jax_core.mfdb_spectrum(
            jnp.asarray(ar6_signal),
            fs=1.0,
            key=jax.random.PRNGKey(0),
            n_iterations=0,
        )


def test_high_level_coherence_distribution_matches_numpy(
    var1_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    """Bootstrap distributions should match in mean/spread despite RNG differences."""
    x, y = var1_signals
    np_res = np_core.mfdb_coherence(x, y, fs=1.0, n_iterations=500, rng=0, return_samples=True)
    jx_res = jax_core.mfdb_coherence(
        jnp.asarray(x),
        jnp.asarray(y),
        fs=1.0,
        key=jax.random.PRNGKey(0),
        n_iterations=500,
        return_samples=True,
    )
    # Mean coherence over bootstrap should agree to ~5% of the mean value.
    np_samples = np.asarray(np_res.bootstrap_samples)
    jx_samples = _to_np(jx_res.bootstrap_samples)
    assert np_samples is not None
    assert jx_samples is not None
    # Compare mean across bootstrap iterations at every frequency.
    np_mean = np_samples.mean(axis=0)
    jx_mean = jx_samples.mean(axis=0)
    np.testing.assert_allclose(jx_mean, np_mean, atol=0.05)
