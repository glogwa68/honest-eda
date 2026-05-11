from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Nullbic mock — installed before any honest_eda import in this session
# ---------------------------------------------------------------------------

def _build_nullbic_mock() -> types.ModuleType:
    """Return a fake nullbic module whose discover() inspects correlations."""

    mod = types.ModuleType("nullbic")

    class _Report:
        def __init__(self, *, formula, verdict, delta_bic_const, delta_bic_linear, z_vs_shuffled):
            self.formula = formula
            self.verdict = _Verdict(verdict)
            self.delta_bic_const = delta_bic_const
            self.delta_bic_linear = delta_bic_linear
            self.z_vs_shuffled = z_vs_shuffled

        def is_real_signal(self) -> bool:
            return self.verdict.name != "NOISE"

    class _Verdict:
        def __init__(self, name: str):
            self.name = name

    class Dataset:
        def __init__(self, df: pd.DataFrame, target: str):
            self._df = df
            self._target = target

        @classmethod
        def from_pandas(cls, df: pd.DataFrame, *, target: str) -> "Dataset":
            return cls(df, target)

    def discover(ds: Dataset, **kwargs) -> _Report:
        df = ds._df
        target = ds._target
        features = [c for c in df.columns if c != target]

        if not features:
            return _Report(
                formula="const",
                verdict="NOISE",
                delta_bic_const=5.0,
                delta_bic_linear=0.0,
                z_vs_shuffled=-1.0,
            )

        y = df[target].values.astype(float)
        max_corr = 0.0
        for feat in features:
            x = df[feat].values.astype(float)
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            c = abs(np.corrcoef(x, y)[0, 1])
            if c > max_corr:
                max_corr = c

        if max_corr > 0.99:
            formula = f"{target} ~ {features[0]}"
            return _Report(
                formula=formula,
                verdict="STRONG",
                delta_bic_const=-50.0,
                delta_bic_linear=-30.0,
                z_vs_shuffled=-20.0,
            )
        elif max_corr > 0.7:
            formula = f"{target} ~ {features[0]}"
            return _Report(
                formula=formula,
                verdict="STRONG",
                delta_bic_const=-15.0,
                delta_bic_linear=-12.0,
                z_vs_shuffled=-5.0,
            )
        else:
            return _Report(
                formula="const",
                verdict="NOISE",
                delta_bic_const=5.0,
                delta_bic_linear=0.0,
                z_vs_shuffled=-1.0,
            )

    mod.Dataset = Dataset
    mod.discover = discover
    return mod


if "nullbic" not in sys.modules:
    sys.modules["nullbic"] = _build_nullbic_mock()


# ---------------------------------------------------------------------------
# Data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def real_signal_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 200
    x = rng.uniform(0, 10, n)
    noise = rng.normal(0, 0.5, n)
    y = 2 * x + noise
    return pd.DataFrame({"x": x, "y": y})


@pytest.fixture(scope="session")
def noise_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 200
    x1 = rng.uniform(0, 1, n)
    x2 = rng.uniform(0, 1, n)
    y = rng.uniform(0, 1, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture(scope="session")
def leakage_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 200
    y = rng.uniform(0, 10, n)
    leak = y + rng.normal(0, 0.001, n)
    x_noise = rng.uniform(0, 1, n)
    return pd.DataFrame({"leak": leak, "x_noise": x_noise, "y": y})


# ---------------------------------------------------------------------------
# Helper fixture: explicit monkeypatch of nullbic (for tests that want it)
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_nullbic(monkeypatch: pytest.MonkeyPatch):
    mock = _build_nullbic_mock()
    monkeypatch.setitem(sys.modules, "nullbic", mock)
    import honest_eda.runner as runner_mod
    monkeypatch.setattr(runner_mod, "Dataset", mock.Dataset)
    monkeypatch.setattr(runner_mod, "discover", mock.discover)
    return mock
