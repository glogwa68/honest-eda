from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, BaseLoader

from honest_eda.leakage import LEAKAGE_Z_THRESHOLD
from honest_eda.runner import ProfileResult

_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>honest-eda — {{ result.target }}</title>
<style>
body{font-family:system-ui,sans-serif;margin:2rem;background:#fafafa;color:#111}
h1,h2{color:#1a1a2e}
table{border-collapse:collapse;width:100%;margin-bottom:1.5rem}
th,td{border:1px solid #ccc;padding:.4rem .8rem;text-align:left;font-size:.9em}
th{background:#1a1a2e;color:#fff}
tr.strong{background:#d4edda}tr.weak{background:#fff3cd}
.badge{border-radius:4px;padding:2px 6px;font-size:.8em;font-weight:700}
.b-STRONG{background:#198754;color:#fff}.b-WEAK{background:#ffc107;color:#000}
.b-NOISE{background:#dc3545;color:#fff}
.warn{color:#856404;background:#fff3cd;border:1px solid #ffc107;padding:.5rem;border-radius:4px}
</style>
</head>
<body>
<h1>honest-eda &mdash; target: <code>{{ result.target }}</code></h1>
<p>
  Generated: {{ generated_at }} &nbsp;|&nbsp;
  Columns: {{ result.n_columns }} &nbsp;|&nbsp;
  Relations tested: {{ result.n_relations }} &nbsp;|&nbsp;
  <strong>Strong: {{ result.strong | length }}</strong> &nbsp;|&nbsp;
  Weak: {{ result.weak | length }} &nbsp;|&nbsp;
  Noise: {{ result.noise_count }}
</p>

{% if result.leakage_suspects %}
<div class="warn">
  <strong>Leakage suspects</strong> (z &lt; {{ leakage_threshold }}):<br>
  {% for r in result.leakage_suspects %}
    &bull; {{ r.features | join(", ") }} &mdash; z={{ "%.2f" | format(r.z_vs_shuffled) }}<br>
  {% endfor %}
</div>
{% endif %}

{% if result.linear_only %}
<h2>Linear-only features</h2>
<p>{{ result.linear_only | join(", ") }}</p>
{% endif %}

<h2>Strong relations</h2>
{% if result.strong %}
<table>
<tr><th>Features</th><th>Formula</th><th>Verdict</th><th>&#916;BIC const</th><th>&#916;BIC linear</th><th>z vs shuffled</th></tr>
{% for r in result.strong %}
<tr class="strong">
  <td>{{ r.features | join(", ") }}</td>
  <td><code>{{ r.formula }}</code></td>
  <td><span class="badge b-{{ r.verdict }}">{{ r.verdict }}</span></td>
  <td>{{ "%.3f" | format(r.delta_bic_const) }}</td>
  <td>{{ "%.3f" | format(r.delta_bic_linear) }}</td>
  <td>{{ "%.3f" | format(r.z_vs_shuffled) }}</td>
</tr>
{% endfor %}
</table>
{% else %}<p><em>None found.</em></p>{% endif %}

<h2>Weak relations</h2>
{% if result.weak %}
<table>
<tr><th>Features</th><th>Formula</th><th>Verdict</th><th>&#916;BIC const</th><th>&#916;BIC linear</th><th>z vs shuffled</th></tr>
{% for r in result.weak %}
<tr class="weak">
  <td>{{ r.features | join(", ") }}</td>
  <td><code>{{ r.formula }}</code></td>
  <td><span class="badge b-{{ r.verdict }}">{{ r.verdict }}</span></td>
  <td>{{ "%.3f" | format(r.delta_bic_const) }}</td>
  <td>{{ "%.3f" | format(r.delta_bic_linear) }}</td>
  <td>{{ "%.3f" | format(r.z_vs_shuffled) }}</td>
</tr>
{% endfor %}
</table>
{% else %}<p><em>None found.</em></p>{% endif %}

{% if not hide_noise %}
<h2>Noise ({{ result.noise_count }} relation(s) rejected)</h2>
{% endif %}

</body>
</html>
"""


def render_html(
    result: ProfileResult,
    output_path: str | Path,
    *,
    hide_noise: bool = True,
) -> Path:
    "Render ProfileResult as a self-contained HTML file."
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    env = Environment(loader=BaseLoader(), autoescape=False)
    tmpl = env.from_string(_TEMPLATE)
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    html = tmpl.render(
        result=result,
        hide_noise=hide_noise,
        generated_at=generated_at,
        leakage_threshold=LEAKAGE_Z_THRESHOLD,
    )
    output_path.write_text(html, encoding="utf-8")
    return output_path


def render_text_summary(result: ProfileResult) -> str:
    "Return a plain-text summary of a ProfileResult."
    lines: list[str] = [
        "HONEST EDA REPORT",
        "─" * 17,
        f"Target: {result.target}",
        f"Columns scanned: {result.n_columns}",
        f"Relations tested: {result.n_relations}",
        "",
        f"REAL signal (STRONG): {len(result.strong)}",
    ]
    for r in result.strong:
        lines.append(f"  * {', '.join(r.features)} -> {result.target}  formula: {r.formula}")
    lines += ["", f"WEAK signal: {len(result.weak)}"]
    for r in result.weak:
        lines.append(f"  * {', '.join(r.features)} -> {result.target}  formula: {r.formula}")
    lines += [
        "",
        f"NOISE rejected: {result.noise_count}",
        "",
        f"Linear-only features: {', '.join(result.linear_only) or 'none'}",
        "",
        f"Leakage suspects: {len(result.leakage_suspects)}",
    ]
    for r in result.leakage_suspects:
        lines.append(f"  ! {', '.join(r.features)}  z={r.z_vs_shuffled:.2f}")
    return "\n".join(lines)
