from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field

import pandas as pd
from nullbic import Dataset, discover

logger = logging.getLogger(__name__)


@dataclass
class RelationResult:
    target: str
    features: list[str]
    formula: str
    verdict: str
    delta_bic_const: float
    delta_bic_linear: float
    z_vs_shuffled: float


@dataclass
class ProfileResult:
    n_columns: int
    n_relations: int
    target: str
    strong: list[RelationResult]
    weak: list[RelationResult]
    noise_count: int
    linear_only: list[str]
    leakage_suspects: list[RelationResult]


def _select_numeric(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include="number").columns.tolist()


def _verdict_str(report) -> str:
    try:
        return report.verdict.name
    except AttributeError:
        if not report.is_real_signal():
            return "NOISE"
        # distinguish STRONG vs WEAK via delta_bic_linear threshold
        return "STRONG" if report.delta_bic_linear < -10 else "WEAK"


def _run_one(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    n_generations: int,
    pop_size: int,
    max_depth: int,
    seed: int,
) -> RelationResult | None:
    random.seed(seed)
    try:
        ds = Dataset.from_pandas(df[features + [target]], target=target)
        rep = discover(ds, n_generations=n_generations, pop_size=pop_size, max_depth=max_depth)
        return RelationResult(
            target=target,
            features=features,
            formula=rep.formula,
            verdict=_verdict_str(rep),
            delta_bic_const=float(rep.delta_bic_const),
            delta_bic_linear=float(rep.delta_bic_linear),
            z_vs_shuffled=float(rep.z_vs_shuffled),
        )
    except Exception as exc:
        logger.warning("nullbic failed for features=%s target=%s: %s", features, target, exc)
        return None


def run_against_target(
    df: pd.DataFrame,
    target: str,
    *,
    n_generations: int = 40,
    pop_size: int = 200,
    max_depth: int = 4,
    max_features_per_run: int | None = None,
    seed: int = 0,
) -> ProfileResult:
    numeric_cols = [c for c in _select_numeric(df) if c != target]

    if max_features_per_run is not None:
        numeric_cols = numeric_cols[:max_features_per_run]

    results: list[RelationResult] = []

    for col in numeric_cols:
        res = _run_one(df, [col], target, n_generations, pop_size, max_depth, seed)
        if res is not None:
            results.append(res)

    if len(numeric_cols) > 1:
        all_res = _run_one(df, numeric_cols, target, n_generations, pop_size, max_depth, seed)
        if all_res is not None:
            results.append(all_res)

    strong = [r for r in results if r.verdict == "STRONG"]
    weak = [r for r in results if r.verdict == "WEAK"]
    noise_count = sum(1 for r in results if r.verdict == "NOISE")

    leakage_suspects = [r for r in results if r.z_vs_shuffled < -15]

    linear_only: list[str] = []
    for r in results:
        if len(r.features) == 1 and abs(r.delta_bic_linear) < 5 and r.delta_bic_const < -10:
            linear_only.append(r.features[0])

    return ProfileResult(
        n_columns=len(df.columns),
        n_relations=len(results),
        target=target,
        strong=strong,
        weak=weak,
        noise_count=noise_count,
        linear_only=linear_only,
        leakage_suspects=leakage_suspects,
    )
