from __future__ import annotations

from pathlib import Path

import pytest

from honest_eda.report import render_html, render_text_summary
from honest_eda.runner import ProfileResult, RelationResult


def _make_profile(target: str = "y", *, with_strong=True, with_leakage=False) -> ProfileResult:
    strong_rel = RelationResult(
        target=target,
        features=["x"],
        formula=f"{target} ~ x",
        verdict="STRONG",
        delta_bic_const=-15.0,
        delta_bic_linear=-12.0,
        z_vs_shuffled=-5.0,
    )
    leakage_rel = RelationResult(
        target=target,
        features=["leak"],
        formula=f"{target} ~ leak",
        verdict="STRONG",
        delta_bic_const=-50.0,
        delta_bic_linear=-30.0,
        z_vs_shuffled=-20.0,
    )
    weak_rel = RelationResult(
        target=target,
        features=["w"],
        formula=f"{target} ~ w",
        verdict="WEAK",
        delta_bic_const=-3.0,
        delta_bic_linear=-2.0,
        z_vs_shuffled=-2.5,
    )

    strong = [strong_rel] if with_strong else []
    leakage = [leakage_rel] if with_leakage else []
    all_rels = strong + leakage + [weak_rel]

    return ProfileResult(
        n_columns=4,
        n_relations=len(all_rels),
        target=target,
        strong=strong + leakage,
        weak=[weak_rel],
        noise_count=1,
        linear_only=[],
        leakage_suspects=leakage,
    )


def test_render_html_creates_file(tmp_path):
    result = _make_profile()
    out = tmp_path / "report.html"
    render_html(result, str(out))
    assert out.exists()
    assert out.stat().st_size > 0


def test_render_html_contains_target_name(tmp_path):
    result = _make_profile(target="price")
    out = tmp_path / "report.html"
    render_html(result, str(out))
    content = out.read_text(encoding="utf-8")
    assert "price" in content


def test_render_html_strong_section_present(tmp_path):
    result = _make_profile(with_strong=True)
    out = tmp_path / "report.html"
    render_html(result, str(out))
    content = out.read_text(encoding="utf-8")
    assert "STRONG" in content or "strong" in content.lower()


def test_render_html_leakage_section_present(tmp_path):
    result = _make_profile(with_leakage=True)
    out = tmp_path / "report.html"
    render_html(result, str(out))
    content = out.read_text(encoding="utf-8")
    assert "leak" in content.lower() or "-20" in content


def test_render_text_summary_counters():
    result = _make_profile(target="y", with_strong=True)
    summary = render_text_summary(result)
    assert "STRONG" in summary
    assert "1" in summary
    assert "y" in summary


def test_render_text_summary_noise_count():
    result = _make_profile()
    summary = render_text_summary(result)
    assert "NOISE" in summary or "noise" in summary.lower()
