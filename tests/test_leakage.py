from __future__ import annotations

import pytest

from honest_eda.leakage import (
    LEAKAGE_Z_THRESHOLD,
    explain_leakage,
    flag_leakage,
    is_leakage_suspect,
)
from honest_eda.runner import RelationResult


def _make_rel(z: float, verdict: str = "STRONG") -> RelationResult:
    return RelationResult(
        target="y",
        features=["x"],
        formula="y ~ x",
        verdict=verdict,
        delta_bic_const=-10.0,
        delta_bic_linear=-8.0,
        z_vs_shuffled=z,
    )


def test_is_leakage_suspect_extreme_z():
    assert is_leakage_suspect(_make_rel(-20.0)) is True


def test_is_leakage_suspect_mild_z():
    assert is_leakage_suspect(_make_rel(-5.0)) is False


def test_flag_leakage_filters_correctly():
    rels = [_make_rel(-20.0), _make_rel(-5.0), _make_rel(-1.0), _make_rel(-16.0)]
    flagged = flag_leakage(rels)
    assert len(flagged) == 2
    assert all(r.z_vs_shuffled < LEAKAGE_Z_THRESHOLD for r in flagged)


def test_explain_leakage_nonempty():
    rel = _make_rel(-20.0)
    explanation = explain_leakage(rel)
    assert isinstance(explanation, str)
    assert len(explanation) > 0
    assert "x" in explanation
    assert "y" in explanation
