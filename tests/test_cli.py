from __future__ import annotations

import pytest
from typer.testing import CliRunner

from honest_eda.cli import app

runner = CliRunner()


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "profile" in result.output or "check" in result.output


def test_profile_command_exit_0(real_signal_df, tmp_path, mock_nullbic, monkeypatch):
    csv_path = str(tmp_path / "data.csv")
    real_signal_df.to_csv(csv_path, index=False)
    out_path = str(tmp_path / "report.html")

    monkeypatch.setattr(
        "honest_eda.profile._report_mod.render_html",
        lambda result, path, **kw: open(path, "w").write("<html/>"),
    )

    result = runner.invoke(
        app,
        ["profile", csv_path, "--target", "y", "--output", out_path, "--gens", "5"],
    )
    assert result.exit_code == 0
    assert "Report written to:" in result.output


def test_check_exit_0_with_signal(real_signal_df, tmp_path, mock_nullbic):
    csv_path = str(tmp_path / "data.csv")
    real_signal_df.to_csv(csv_path, index=False)

    result = runner.invoke(
        app,
        ["check", csv_path, "--target", "y", "--gens", "5"],
    )
    assert result.exit_code == 0
    assert "PASS" in result.output


def test_check_exit_1_with_noise(noise_df, tmp_path, mock_nullbic):
    csv_path = str(tmp_path / "data.csv")
    noise_df.to_csv(csv_path, index=False)

    result = runner.invoke(
        app,
        ["check", csv_path, "--target", "y", "--gens", "5"],
    )
    assert result.exit_code == 1
    assert "FAIL" in result.output or "FAIL" in (result.stderr or "")
