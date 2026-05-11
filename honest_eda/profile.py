from __future__ import annotations

import pandas as pd

from honest_eda import report as _report_mod
from honest_eda.runner import ProfileResult, run_against_target


def profile(
    data: str | pd.DataFrame,
    target: str,
    output: str = "report.html",
    *,
    n_generations: int = 40,
    pop_size: int = 200,
    max_depth: int = 4,
    seed: int = 0,
    hide_noise: bool = True,
) -> ProfileResult:
    "Run nullbic-backed EDA and render an HTML report."
    if isinstance(data, str):
        data = pd.read_csv(data)
    result = run_against_target(
        data,
        target,
        n_generations=n_generations,
        pop_size=pop_size,
        max_depth=max_depth,
        seed=seed,
    )
    _report_mod.render_html(result, output, hide_noise=hide_noise)
    return result


def check(
    data: str | pd.DataFrame,
    target: str,
    *,
    min_strong: int = 1,
    **kwargs,
) -> bool:
    "CI gate: True if the profile finds at least min_strong STRONG relations."
    if isinstance(data, str):
        data = pd.read_csv(data)
    result = run_against_target(data, target, **kwargs)
    return len(result.strong) >= min_strong
