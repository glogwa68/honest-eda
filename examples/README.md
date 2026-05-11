# Examples

Two standalone scripts demonstrating honest-eda on real and synthetic data.

**titanic_demo.py** — Loads the Titanic dataset (via seaborn, with a CSV fallback), encodes
categorical columns, runs `profile()` against the `survived` target, and prints the falsification
report. Generates `titanic_report.html`.

**leakage_demo.py** — Builds a 500-row synthetic dataset with an intentional leak column
(`secret_leak = default + tiny_noise`), runs `profile()`, and prints flagged leakage suspects
in red. Generates `leakage_report.html`.

## Running

```bash
python examples/titanic_demo.py
python examples/leakage_demo.py
```
