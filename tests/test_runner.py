from __future__ import annotations

import pytest

from honest_eda.runner import ProfileResult, RelationResult, run_against_target


def test_real_signal_has_strong(real_signal_df, mock_nullbic):
    result = run_against_target(real_signal_df, "y")
    assert isinstance(result, ProfileResult)
    assert len(result.strong) >= 1


def test_noise_df_no_strong(noise_df, mock_nullbic):
    result = run_against_target(noise_df, "y")
    assert result.strong == []
    assert result.noise_count > 0


def test_leakage_df_suspects(leakage_df, mock_nullbic):
    result = run_against_target(leakage_df, "y")
    assert len(result.leakage_suspects) >= 1


def test_nullbic_crash_skipped(real_signal_df, monkeypatch, mock_nullbic):
    import honest_eda.runner as runner_mod

    call_count = 0
    original_run_one = runner_mod._run_one

    def failing_run_one(df, features, target, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return None
        return original_run_one(df, features, target, *args, **kwargs)

    monkeypatch.setattr(runner_mod, "_run_one", failing_run_one)
    result = run_against_target(real_signal_df, "y")
    assert isinstance(result, ProfileResult)


def test_n_columns_and_n_relations(real_signal_df, mock_nullbic):
    result = run_against_target(real_signal_df, "y")
    assert result.n_columns == len(real_signal_df.columns)
    assert result.n_relations >= 0
    total = len(result.strong) + len(result.weak) + result.noise_count
    assert total == result.n_relations
