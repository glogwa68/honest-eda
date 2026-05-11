from __future__ import annotations

import sys

import typer

from honest_eda.profile import check as _check
from honest_eda.profile import profile as _profile
from honest_eda.report import render_text_summary

app = typer.Typer(no_args_is_help=True, help="EDA that admits when there's no signal.")


@app.command("profile")
def profile_cmd(
    data: str = typer.Argument(..., help="CSV path"),
    target: str = typer.Option(..., "--target", "-t", help="Target column name"),
    output: str = typer.Option("report.html", "--output", "-o", help="HTML output path"),
    gens: int = typer.Option(40, "--gens", help="nullbic n_generations"),
    pop: int = typer.Option(200, "--pop", help="nullbic pop_size"),
    depth: int = typer.Option(4, "--depth", help="nullbic max_depth"),
    seed: int = typer.Option(0, "--seed", help="Random seed"),
    show_noise: bool = typer.Option(False, "--show-noise", help="Include noise in HTML"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress stdout"),
) -> None:
    "Run EDA profile and write HTML report."
    result = _profile(
        data,
        target,
        output,
        n_generations=gens,
        pop_size=pop,
        max_depth=depth,
        seed=seed,
        hide_noise=not show_noise,
    )
    if not quiet:
        typer.echo(render_text_summary(result))
        typer.echo(f"Report written to: {output}")


@app.command("check")
def check_cmd(
    data: str = typer.Argument(..., help="CSV path"),
    target: str = typer.Option(..., "--target", "-t", help="Target column name"),
    min_strong: int = typer.Option(1, "--min-strong", help="Minimum STRONG relations required"),
    gens: int = typer.Option(40, "--gens"),
    pop: int = typer.Option(200, "--pop"),
    depth: int = typer.Option(4, "--depth"),
    seed: int = typer.Option(0, "--seed"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    "Exit 0 if enough STRONG signals found, exit 1 otherwise."
    ok = _check(data, target, min_strong=min_strong, n_generations=gens, pop_size=pop, max_depth=depth, seed=seed)
    if not quiet:
        if ok:
            typer.echo(f"PASS: found >= {min_strong} STRONG relation(s) for '{target}'.")
        else:
            typer.echo(f"FAIL: fewer than {min_strong} STRONG relation(s) for '{target}'.", err=True)
    sys.exit(0 if ok else 1)
