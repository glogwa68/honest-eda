"""Create a synthetic dataset with an obvious data leak and detect it with honest-eda."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from honest_eda import profile

_RED = "\033[91m"
_RESET = "\033[0m"


def _build_dataset(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 75, size=n).astype(float)
    income = rng.normal(45_000, 15_000, size=n)
    score = rng.uniform(300, 850, size=n)
    default = (
        (age < 30).astype(int)
        + (income < 35_000).astype(int)
        + (score < 500).astype(int)
        >= 2
    ).astype(int)
    secret_leak = default.astype(float) + rng.normal(0, 0.01, size=n)
    return pd.DataFrame(
        {"age": age, "income": income, "score": score, "default": default, "secret_leak": secret_leak}
    )


def main() -> None:
    df = _build_dataset()
    print(f"Synthetic dataset: {len(df)} rows, features: age, income, score, secret_leak → target: default")
    print("secret_leak = default + tiny_noise  (deliberate leak)\n")

    result = profile(df, target="default", output="leakage_report.html")

    print("HONEST EDA REPORT — Leakage Demo")
    print("─" * 35)
    print(f"Real signal (STRONG): {len(result.strong)}")
    print(f"Weak signal: {len(result.weak)}")
    print(f"Noise rejected: {result.noise_count} (hidden)")
    print(f"Leakage suspects: {len(result.leakage_suspects)}")

    if result.leakage_suspects:
        print()
        for suspect in result.leakage_suspects:
            feature = suspect.feature
            z = suspect.z_vs_shuffled
            print(f"{_RED}  LEAK DETECTED: `{feature}` (z = {z:.2f}){_RESET}")
        print()
        top = result.leakage_suspects[0]
        print(
            f"Bust detecte! La feature `{top.feature}` survit avec z = {top.z_vs_shuffled:.2f},"
            " probablement un data leak."
        )
    else:
        print("\nNo leakage suspects flagged (z threshold not reached).")

    print("\nReport written to: leakage_report.html")


if __name__ == "__main__":
    sys.exit(main())
