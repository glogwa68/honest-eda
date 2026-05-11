from __future__ import annotations

import pandas as pd
import pytest

import honest_eda
from honest_eda.runner import ProfileResult


def test_profile_accepts_dataframe(real_signal_df, tmp_path, mock_nullbic, monkeypatch):
    out = str(tmp_path / "report.html")
    monkeypatch.setattr("honest_eda.report.render_html", lambda result, path, **kw: None)
    monkeypatch.setattr("honest_eda.profile._report_mod.render_html", lambda result, path, **kw: None)
    result = honest_eda.profile(real_signal_df, "y", out)
    assert isinstance(result, ProfileResult)


def test_profile_accepts_csv_path(real_signal_df, tmp_path, mock_nullbic, monkeypatch):
    csv_path = str(tmp_path / "data.csv")
    real_signal_df.to_csv(csv_path, index=False)
    out = str(tmp_path / "report.html")
    monkeypatch.setattr("honest_eda.profile._report_mod.render_html", lambda result, path, **kw: None)
    result = honest_eda.profile(csv_path, "y", out)
    assert isinstance(result, ProfileResult)


def test_profile_writes_html(real_signal_df, tmp_path, mock_nullbic, monkeypatch):
    out = str(tmp_path / "report.html")
    written = {}

    def fake_render(result, path, **kw):
        written["path"] = path
        with open(path, "w") as f:
            f.write("<html>stub</html>")

    monkeypatch.setattr("honest_eda.profile._report_mod.render_html", fake_render)
    honest_eda.profile(real_signal_df, "y", out)
    assert "path" in written
    assert written["path"] == out
    assert (tmp_path / "report.html").exists()


def test_check_true_when_signal(real_signal_df, mock_nullbic):
    result = honest_eda.check(real_signal_df, "y", min_strong=1)
    assert result is True


def test_check_false_when_noise(noise_df, mock_nullbic):
    result = honest_eda.check(noise_df, "y", min_strong=1)
    assert result is False
