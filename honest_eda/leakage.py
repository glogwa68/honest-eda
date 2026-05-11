from __future__ import annotations

from honest_eda.runner import RelationResult

LEAKAGE_Z_THRESHOLD = -15.0


def is_leakage_suspect(rel: RelationResult) -> bool:
    return rel.z_vs_shuffled < LEAKAGE_Z_THRESHOLD


def flag_leakage(results: list[RelationResult]) -> list[RelationResult]:
    return [r for r in results if is_leakage_suspect(r)]


def explain_leakage(rel: RelationResult) -> str:
    features = ", ".join(rel.features)
    return (
        f"Leakage suspect: feature(s) [{features}] achieve z={rel.z_vs_shuffled:.2f} "
        f"vs shuffled baseline (threshold: {LEAKAGE_Z_THRESHOLD}). "
        f"Verify [{features}] is not derived from '{rel.target}'."
    )
