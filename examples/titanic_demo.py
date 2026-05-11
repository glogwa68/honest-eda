"""Run honest-eda on the Titanic dataset and print the falsification report."""
from __future__ import annotations

import io
import sys

import pandas as pd

from honest_eda import profile


def _load_titanic() -> pd.DataFrame:
    try:
        import seaborn as sns  # type: ignore[import]

        df = sns.load_dataset("titanic")
    except Exception:
        # Minimal inline fallback — 50 representative rows
        raw = (
            "survived,pclass,sex,age,sibsp,parch,fare,embarked\n"
            "0,3,male,22,1,0,7.25,S\n1,1,female,38,1,0,71.28,C\n"
            "1,3,female,26,0,0,7.93,S\n1,1,female,35,1,0,53.1,S\n"
            "0,3,male,35,0,0,8.05,S\n0,3,male,,0,0,8.46,Q\n"
            "0,1,male,54,0,0,51.86,S\n0,3,male,2,3,1,21.08,S\n"
            "1,3,female,27,0,2,11.13,S\n1,2,female,14,1,0,30.07,C\n"
            "1,3,female,4,1,1,16.7,S\n1,1,female,58,0,0,26.55,S\n"
            "0,3,male,20,0,0,8.05,S\n0,3,male,39,1,5,31.27,S\n"
            "0,3,female,14,0,0,7.85,S\n1,2,female,55,0,0,16.0,S\n"
            "0,3,male,2,4,1,29.13,Q\n1,2,male,,0,0,13.0,S\n"
            "0,3,female,31,1,0,18.0,S\n1,3,female,,0,0,7.23,C\n"
            "0,2,male,35,0,0,26.0,S\n1,2,male,34,0,0,13.0,S\n"
            "1,3,female,15,0,0,8.03,S\n1,1,male,28,0,0,35.5,S\n"
            "0,3,female,8,3,1,21.08,S\n1,3,female,38,1,5,31.39,S\n"
            "0,3,male,,0,0,7.23,C\n0,1,male,19,3,2,263.0,S\n"
            "1,3,female,,0,0,7.88,S\n0,3,male,,0,0,7.9,Q\n"
            "0,1,male,40,0,0,27.72,C\n1,1,female,,1,0,146.52,C\n"
            "1,3,female,,0,0,7.75,Q\n0,2,male,,0,0,13.0,S\n"
            "0,1,male,66,0,0,29.7,C\n0,3,male,28,1,0,15.5,Q\n"
            "1,1,female,42,1,0,52.0,S\n0,3,male,,0,0,7.55,S\n"
            "0,3,male,20,0,0,9.82,S\n1,2,female,45,0,0,13.5,S\n"
            "0,3,male,,0,0,7.57,S\n0,2,male,,0,0,10.5,S\n"
            "1,1,female,24,0,0,69.3,C\n0,3,male,29,0,0,8.05,S\n"
            "0,3,male,65,0,1,61.98,S\n0,3,male,29,0,0,8.05,S\n"
            "0,2,male,16,0,0,10.5,S\n0,3,male,45,0,0,8.05,S\n"
            "1,1,female,33,3,0,53.1,S\n0,3,male,28,0,0,22.52,S\n"
        )
        df = pd.read_csv(io.StringIO(raw))

    df = df[["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]].copy()
    df = df.dropna(subset=["age", "fare"])
    df["sex"] = df["sex"].map({"male": 0, "female": 1})
    df["embarked"] = df["embarked"].map({"S": 0, "C": 1, "Q": 2}).fillna(0).astype(int)
    return df.reset_index(drop=True)


def main() -> None:
    df = _load_titanic()
    print(f"Dataset loaded: {len(df)} rows, {df.shape[1]} columns")

    result = profile(df, target="survived", output="titanic_report.html")

    print("\nHONEST EDA REPORT — Titanic")
    print("─" * 34)
    print(f"Real signal (STRONG): {len(result.strong)}")
    for rel in result.strong:
        print(f"  - {rel}")
    print(f"Weak signal: {len(result.weak)}")
    print(f"Noise rejected: {result.noise_count} (hidden)")
    print(f"Leakage suspects: {len(result.leakage_suspects)}")
    print("\nReport written to: titanic_report.html")


if __name__ == "__main__":
    sys.exit(main())
