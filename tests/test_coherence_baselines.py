"""Tests for the classical coherence baselines."""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from itertools import pairwise
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from mfdb.coherence_baselines import (
    coherence_null_threshold,
    fisher_z_coherence_interval,
)


def _load_benchmark_module() -> ModuleType:
    """Load `scripts/run_coherence_benchmark.py` without polluting `sys.path`.

    The module is registered in ``sys.modules`` before ``exec_module`` runs so
    that ``@dataclass`` can resolve ``cls.__module__`` while the class body
    executes.
    """
    module_name = "run_coherence_benchmark"
    if module_name in sys.modules:
        return sys.modules[module_name]
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_coherence_benchmark.py"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load benchmark module from {script_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class TestCoherenceNullThreshold:
    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
    @pytest.mark.parametrize("n_tapers", [3, 7, 15])
    def test_in_unit_interval(self, alpha: float, n_tapers: int) -> None:
        threshold = coherence_null_threshold(alpha, n_tapers)
        assert 0.0 < threshold < 1.0

    def test_decreases_with_more_tapers(self) -> None:
        # At fixed alpha, more eigencoefficients tighten the null distribution.
        alpha = 0.05
        thresholds = [coherence_null_threshold(alpha, m) for m in (3, 7, 15, 31)]
        assert all(a > b for a, b in pairwise(thresholds))

    def test_increases_with_smaller_alpha(self) -> None:
        # Stricter alpha => higher critical coherence required to reject.
        n_tapers = 7
        thresholds = [coherence_null_threshold(a, n_tapers) for a in (0.10, 0.05, 0.01)]
        assert all(a < b for a, b in pairwise(thresholds))

    def test_known_value_matches_formula(self) -> None:
        # Hand-compute one row: alpha=0.05, M=7 -> 1 - 0.05**(1/6).
        expected = 1.0 - 0.05 ** (1.0 / 6.0)
        assert coherence_null_threshold(0.05, 7) == pytest.approx(expected)

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
    def test_invalid_alpha_raises(self, alpha: float) -> None:
        with pytest.raises(ValueError, match="alpha must be in"):
            coherence_null_threshold(alpha, 7)

    @pytest.mark.parametrize("n_tapers", [0, 1, -3])
    def test_invalid_n_tapers_raises(self, n_tapers: int) -> None:
        with pytest.raises(ValueError, match="n_tapers must be"):
            coherence_null_threshold(0.05, n_tapers)


class TestFisherZCoherenceInterval:
    def test_clipped_to_unit_interval(self) -> None:
        coh = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
        lower, upper = fisher_z_coherence_interval(coh, n_tapers=7, alpha=0.05)
        assert (lower >= 0.0).all()
        assert (upper <= 1.0).all()

    def test_lower_le_point_le_upper(self) -> None:
        coh = np.linspace(0.0, 1.0, 21)
        lower, upper = fisher_z_coherence_interval(coh, n_tapers=7, alpha=0.05)
        assert (lower <= coh + 1e-12).all()
        assert (coh - 1e-12 <= upper).all()
        assert (lower <= upper).all()

    def test_lower_zero_at_zero_coherence(self) -> None:
        # |C|=0 must give lower=0 (clamping z at 0 before tanh, so the
        # negative-z lobe doesn't square back into a positive lower bound).
        coh = np.array([0.0])
        lower, _ = fisher_z_coherence_interval(coh, n_tapers=7, alpha=0.05)
        assert lower[0] == 0.0

    def test_known_value(self) -> None:
        # coh=0.5, M=7, alpha=0.05. At |C|=sqrt(0.5), z=arctanh(sqrt(0.5))
        # is large enough that z - z_q*se > 0, so the lower-z clamp is inactive
        # and the bounds match the unclipped Fisher-z computation.
        coh = np.array([0.5])
        lower, upper = fisher_z_coherence_interval(coh, n_tapers=7, alpha=0.05)

        magnitude = math.sqrt(0.5)
        z = math.atanh(magnitude)
        se = 1.0 / math.sqrt(12.0)
        z_q = 1.959963984540054  # scipy.stats.norm.ppf(0.975)
        # z - z_q*se ~ 0.314 > 0, so no clamping kicks in here.
        expected_lower = math.tanh(z - z_q * se) ** 2
        expected_upper = math.tanh(z + z_q * se) ** 2

        np.testing.assert_allclose(lower[0], expected_lower, rtol=1e-6)
        np.testing.assert_allclose(upper[0], expected_upper, rtol=1e-6)

    def test_perfect_coherence_finite_bounds(self) -> None:
        # coh=1.0 must not produce NaN/inf via arctanh(1).
        coh = np.array([1.0])
        lower, upper = fisher_z_coherence_interval(coh, n_tapers=7)
        assert np.isfinite(lower).all()
        assert np.isfinite(upper).all()
        assert lower[0] <= 1.0
        assert upper[0] <= 1.0

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.5])
    def test_invalid_alpha_raises(self, alpha: float) -> None:
        with pytest.raises(ValueError, match="alpha must be in"):
            fisher_z_coherence_interval(np.array([0.5]), n_tapers=7, alpha=alpha)

    @pytest.mark.parametrize("n_tapers", [0, 1, -3])
    def test_invalid_n_tapers_raises(self, n_tapers: int) -> None:
        with pytest.raises(ValueError, match="n_tapers must be"):
            fisher_z_coherence_interval(np.array([0.5]), n_tapers=n_tapers)

    @pytest.mark.parametrize("bad", [-0.1, 1.5])
    def test_out_of_range_coherence_raises(self, bad: float) -> None:
        with pytest.raises(ValueError, match=r"coherence values must lie in \[0, 1\]"):
            fisher_z_coherence_interval(np.array([0.5, bad]), n_tapers=7)

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_coherence_raises(self, bad: float) -> None:
        with pytest.raises(ValueError, match="must be finite"):
            fisher_z_coherence_interval(np.array([0.5, bad]), n_tapers=7)


@pytest.mark.slow
class TestBenchmarkRunner:
    """Smoke test that the benchmark runner produces well-formed outputs."""

    def test_run_benchmark_smoke(self, tmp_path: Path) -> None:
        module = _load_benchmark_module()

        n_time_grid = (256,)
        nw_grid = (3.0,)
        rho_grid = (0.0, 0.5)
        n_realizations = 3
        n_bootstrap = 50

        rows = module.run_benchmark(
            n_time_grid=n_time_grid,
            nw_grid=nw_grid,
            rho_grid=rho_grid,
            n_realizations=n_realizations,
            n_bootstrap=n_bootstrap,
            base_seed=0,
            output_dir=tmp_path,
            verbose=False,
        )

        # 1 N x 1 NW x 2 rho x 3 bands = 6 rows.
        expected_rows = len(n_time_grid) * len(nw_grid) * len(rho_grid) * len(module.FREQ_BANDS)
        assert len(rows) == expected_rows

        # CSV exists with documented columns in order.
        csv_path = tmp_path / "coherence_benchmark.csv"
        assert csv_path.exists()
        with csv_path.open() as fh:
            reader = csv.reader(fh)
            header = next(reader)
            assert tuple(header) == module.CSV_COLUMNS
            csv_rows = list(reader)
        assert len(csv_rows) == expected_rows

        # Markdown exists and is non-empty.
        md_path = tmp_path / "coherence_benchmark.md"
        assert md_path.exists()
        assert md_path.read_text().strip() != ""

        # Coverage values are probabilities; widths are nonnegative.
        for row in rows:
            assert 0.0 <= row.mfdb_coverage <= 1.0
            assert 0.0 <= row.jackknife_coverage <= 1.0
            assert 0.0 <= row.fisherz_coverage <= 1.0
            assert 0.0 <= row.classical_rejection_rate <= 1.0
            assert 0.0 <= row.truth_above_threshold <= 1.0
            assert row.mfdb_width >= 0.0
            assert row.jackknife_width >= 0.0

        # With rho_3 = 0 and rho_2 = 0, the only nonzero cross-spectrum
        # contribution in the 'null' mask comes from band 1's tail (rho_1
        # = 0.3), which is well below the Carter threshold at the band-2
        # peak frequency. So the analytic coherence is small but not
        # literally zero; what the assertion below pins is that it stays
        # under the threshold across the mask.
        null_zero = [r for r in rows if r.band == "null" and r.rho == 0.0]
        assert null_zero, "expected at least one rho=0 null-band row"
        for row in null_zero:
            assert row.truth_above_threshold == 0.0
