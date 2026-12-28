"""An audit report as one self-contained HTML page: to read, share, print or attach.

Used by ``report.save("report.html")`` and, without charts, by Jupyter's rich display.
Every text that comes from a model, a question or a file is HTML-escaped.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

from llm_noise_bias_audit import __version__
from llm_noise_bias_audit.context_engine import VariationMode
from llm_noise_bias_audit.guidance import PRESET_QUESTIONS, explain_metric
from llm_noise_bias_audit.llm_runner import call_failed_mask
from llm_noise_bias_audit.schemas import SCHEMA_LABELS

if TYPE_CHECKING:
    from llm_noise_bias_audit.quick import AuditReport

_CSS = """
:root { --bg:#ffffff; --fg:#111418; --muted:#5a616b; --line:#d5dae1; --soft:#eef1f5;
        --accent:#1d4f91; --warn-bg:#fff3c4; --warn-fg:#553d00; --err-bg:#fbe9e7;
        --err-fg:#7a1c1c; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#121418; --fg:#f4f4f2; --muted:#a9b0ba; --line:#3a414b; --soft:#1f242b;
          --accent:#a3cbff; --warn-bg:#352b0c; --warn-fg:#ffe49a; --err-bg:#3d1a1a;
          --err-fg:#ffc9c4; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font:16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 960px; margin: 0 auto; padding: 32px 16px 48px; }
h1 { font-size: 1.7rem; margin: 0 0 4px; }
h2 { font-size: 1.2rem; margin: 32px 0 8px; border-bottom: 1px solid var(--line);
     padding-bottom: 4px; }
.sub { color: var(--muted); margin: 0 0 20px; }
dl.meta { display: grid; grid-template-columns: max-content 1fr; gap: 4px 16px; margin: 0; }
dl.meta dt { color: var(--muted); }
dl.meta dd { margin: 0; }
.short { background: var(--soft); border-left: 4px solid var(--accent); padding: 12px 16px;
         border-radius: 4px; }
.short p { margin: 4px 0; }
.box { padding: 12px 16px; border-radius: 4px; margin: 12px 0; }
.warn { background: var(--warn-bg); color: var(--warn-fg); }
.err { background: var(--err-bg); color: var(--err-fg); }
.box pre { white-space: pre-wrap; margin: 0; font-size: 0.9rem; }
table { border-collapse: collapse; width: 100%; font-size: 0.92rem; margin: 8px 0; }
th, td { border-bottom: 1px solid var(--line); padding: 6px 8px; text-align: left;
         vertical-align: top; }
th { background: var(--soft); }
.scroll { overflow-x: auto; }
.note { color: var(--muted); font-size: 0.88rem; }
footer { margin-top: 40px; color: var(--muted); font-size: 0.85rem; }
@media print { .chart { break-inside: avoid; } }
"""


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _table(df: pd.DataFrame) -> str:
    return ('<div class="scroll">' + df.to_html(index=False, escape=True, border=0,
                                                 float_format=lambda v: f"{v:.4g}",
                                                 na_rep="")
            + "</div>")


def report_body(report: AuditReport, charts: bool = True) -> str:
    """The report's content as an HTML fragment (no <html> wrapper)."""
    from llm_noise_bias_audit.quick import failure_lines

    r = report
    parts: list[str] = []
    meta: list[tuple[str, str]] = []
    if len(r.questions) == 1:
        meta.append(("Question", r.questions[0]))
    else:
        meta.append(("Questions", f"{len(r.questions)}: " + " | ".join(r.questions[:5])
                     + (" | ..." if len(r.questions) > 5 else "")))
    meta.append(("Answer format", SCHEMA_LABELS[r.answer_format.type]
                 + (" (detected automatically)" if r.format_detected else "")))
    if r.variation.mode != VariationMode.OCCASION:
        meta.append(("Changed between repetitions", r.variation.mode.value))
    meta.append(("Models", ", ".join(m.display_name for m in r.models)))
    failed = int(call_failed_mask(r.results).sum()) if len(r.results) else 0
    meta.append(("Answers", f"{len(r.results)} ({r.repetitions} per model and question), "
                 f"{r.parse_rate:.0%} in the requested format"
                 + (f", {failed} failed calls" if failed else "")))
    if "cost_usd" in r.results.columns:
        cost = pd.to_numeric(r.results["cost_usd"], errors="coerce")
        if cost.notna().any() and float(cost.sum()) > 0:
            meta.append(("Cost", f"about ${float(cost.sum()):.4f}"))
    meta.append(("Analysis", PRESET_QUESTIONS.get(r.preset.id, r.preset.name)))
    parts.append('<dl class="meta">' + "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>"
                                               for k, v in meta) + "</dl>")

    if failed:
        parts.append('<div class="box err"><pre>' + _e("\n".join(failure_lines(r.results)))
                     + "</pre></div>")
    res = r.analysis
    if not res.ok:
        parts.append(f'<div class="box err">The analysis could not be computed: '
                     f"{_e(res.error)}</div>")
        return "\n".join(parts)
    metrics = dict(res.summary_metrics)
    if "error" in metrics:
        parts.append(f'<div class="box err">{_e(metrics.pop("error"))}</div>')
    if res.interpretation:
        parts.append("<h2>In short</h2><div class=\"short\">"
                     + "".join(f"<p>{_e(t)}</p>" for t in res.interpretation) + "</div>")
    if metrics:
        rows = "".join(
            f"<tr><td>{_e(k.replace('_', ' '))}</td><td>{_e(_fmt(v))}</td>"
            f"<td class=\"note\">{_e(explain_metric(k) or '')}</td></tr>"
            for k, v in metrics.items())
        parts.append("<h2>Key numbers</h2><div class=\"scroll\"><table><thead><tr>"
                     "<th>Measure</th><th>Value</th><th>What it means</th></tr></thead>"
                     f"<tbody>{rows}</tbody></table></div>")
    if r.table is not None and not r.table.empty:
        parts.append("<h2>Per model</h2>" + _table(r.table))
    notes = list(res.warnings) + [t.message for t in r.tips if t.level in ("error", "warning")]
    if notes:
        parts.append('<h2>Please note</h2><div class="box warn"><ul>'
                     + "".join(f"<li>{_e(n)}</li>" for n in dict.fromkeys(notes))
                     + "</ul></div>")
    if charts and r.figures:
        parts.append("<h2>Charts</h2>")
        for i, fig in enumerate(r.figures):
            parts.append('<div class="chart">' + fig.to_html(
                full_html=False, include_plotlyjs=(i == 0),
                config={"displaylogo": False}) + "</div>")
    return "\n".join(parts)


def to_html(report: AuditReport, charts: bool = True) -> str:
    """A complete, self-contained HTML page (works offline; charts need the [ui] extra)."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    no_charts = "" if (report.figures or not charts) else (
        '<p class="note">Charts are included when Plotly is installed: '
        'pip install "llm-noise-bias-audit[ui]".</p>')
    # The noise audit estimates components for judges and cases like these (see
    # analyses/noise_audit.py); the other analyses describe the answers at hand.
    scope = ("The noise audit estimates level, pattern and occasion noise for judges and "
             "questions like these under these settings, not only for these answers; with "
             "fewer than 5 judges the estimates are very uncertain."
             if report.preset.id == "noise_audit" else
             "The numbers describe these answers under these settings, not the model in "
             "general.")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>LLM noise &amp; bias audit</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<h1>LLM noise &amp; bias audit</h1>
<p class="sub">Created {_e(stamp)} with llm-noise-bias-audit {_e(__version__)}</p>
{report_body(report, charts=charts)}
{no_charts}
<footer>Research and teaching tool. {_e(scope)} Check results yourself before relying on
them. Every single answer is in the .xlsx or .csv export (report.save("audit.xlsx")).</footer>
</main>
</body>
</html>
"""
