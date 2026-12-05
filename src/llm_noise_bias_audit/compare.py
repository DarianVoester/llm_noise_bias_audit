"""More one-liners built on :func:`audit`: estimate, compare models, check stability,
compare two runs.

Example::

    from llm_noise_bias_audit import compare_models, estimate

    print(estimate("Is this email spam?", models="cloud", repetitions=20))
    print(compare_models("How likely is a recession in 2027? Answer in %."))
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from llm_noise_bias_audit.config import CONFIRM_ABOVE_CALLS, CONFIRM_ABOVE_COST_USD
from llm_noise_bias_audit.guidance import PRESET_QUESTIONS
from llm_noise_bias_audit.quick import AuditReport, AuditSetupError, _plan, failure_lines
from llm_noise_bias_audit.schemas import SCHEMA_LABELS, SchemaType


@dataclass(frozen=True)
class _Score:
    column: str
    label: str
    absolute: bool = False  # compare |value| (effect sizes can be negative)


# One headline number per analysis. For all of them: lower is better.
_SCORES: dict[str, _Score] = {
    "mse_decomposition": _Score("rmse", "total error (RMSE)"),
    "mpd_rms_noise": _Score("rms_noise_sd", "noise (typical scatter, RMS SD)"),
    "categorical_stability": _Score("flip_rate", "flip rate"),
    "anchoring_framing_effect": _Score("effect_size", "effect of the irrelevant detail",
                                       absolute=True),
    "ranking_stability": _Score("mean_kendall_tau_distance", "ranking distance"),
}


def _score_table(report: AuditReport) -> tuple[_Score, pd.DataFrame]:
    """(score, DataFrame[model, score]) for a report whose analysis has a per-model score."""
    score = _SCORES.get(report.preset.id)
    table = report.table
    if score is None or table is None or score.column not in table.columns:
        failures = failure_lines(report.results)
        if score is not None and failures:
            raise AuditSetupError("The models could not be scored.\n" + "\n".join(failures))
        raise AuditSetupError(f"The analysis {report.preset.id!r} has no single score per "
                              "model; use another analysis.")
    values = pd.to_numeric(table[score.column], errors="coerce")
    if score.absolute:
        values = values.abs()
    return score, pd.DataFrame({"model": table["model"].astype(str), "score": values})


def _n(value: float) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) \
        else f"{value:.4g}"


# --- estimate -------------------------------------------------------------------------

@dataclass
class Estimate:
    """What an audit would cost, without sending anything. ``print()`` it."""

    requests: int
    cost_usd: float
    seconds: float
    unknown_cost_models: list[str]
    models: list[str]
    answer_format: str
    analysis: str
    within_limits: bool
    limit_message: str | None = None

    def __str__(self) -> str:
        minutes = self.seconds / 60
        duration = f"about {self.seconds:.0f} seconds" if self.seconds < 90 \
            else f"about {minutes:.0f} minutes"
        cost = "free" if self.cost_usd == 0 and not self.unknown_cost_models \
            else f"about ${self.cost_usd:.4f}"
        lines = ["Audit estimate (nothing was sent)",
                 f"Models: {', '.join(self.models)}",
                 f"Answer format: {self.answer_format}",
                 f"Analysis: {self.analysis}",
                 f"Requests: {self.requests}",
                 f"Cost: {cost}" + (" plus models with unknown prices: "
                                    + ", ".join(self.unknown_cost_models)
                                    if self.unknown_cost_models else ""),
                 f"Duration: {duration}"]
        lines.append("Within the default limits: yes" if self.within_limits
                     else f"Within the default limits: no. {self.limit_message}")
        lines.append("Prices are approximate and can change; the provider's bill counts.")
        return "\n".join(lines)


def estimate(question: Any, *, max_cost_usd: float = CONFIRM_ABOVE_COST_USD,
             max_requests: int = CONFIRM_ABOVE_CALLS, **settings: Any) -> Estimate:
    """Number of requests, cost and duration of ``audit(question, **settings)``.

    Takes the same arguments as :func:`audit` and sends nothing.
    """
    plan = _plan(question, **settings)
    est = plan.estimate
    problem = plan.limit_problem(max_cost_usd, max_requests)
    return Estimate(
        requests=est.calls, cost_usd=float(est.est_cost_usd), seconds=float(est.est_seconds),
        unknown_cost_models=list(est.unknown_cost_models),
        models=[m.display_name for m in plan.models],
        answer_format=SCHEMA_LABELS[plan.schema.type],
        analysis=PRESET_QUESTIONS.get(plan.preset.id, plan.preset.id),
        within_limits=problem is None, limit_message=problem)


# --- compare_models -------------------------------------------------------------------

@dataclass
class ModelComparison:
    """Ranking of models for one audit. ``print()`` it; ``.ranking`` is a DataFrame."""

    ranking: pd.DataFrame
    measure: str
    report: AuditReport

    @property
    def best(self) -> str:
        return str(self.ranking.iloc[0]["model"])

    @property
    def worst(self) -> str:
        return str(self.ranking.iloc[-1]["model"])

    def __str__(self) -> str:
        r = self.ranking
        lines = ["Model comparison", f"Question: {self.report.questions[0]}"
                 if len(self.report.questions) == 1
                 else f"Questions: {len(self.report.questions)}",
                 f"Measure: {self.measure} (lower is better), "
                 f"{self.report.repetitions} repetitions per model", "",
                 r.to_string(index=False), ""]
        if len(r) > 1:
            lines.append(f"Best: {self.best} ({_n(r.iloc[0]['score'])}). "
                         f"Worst: {self.worst} ({_n(r.iloc[-1]['score'])}).")
        if self.report.repetitions < 20:
            lines.append("With fewer than 20 repetitions, small differences can be chance.")
        return "\n".join(lines)

    def _repr_markdown_(self) -> str:
        return "```text\n" + str(self) + "\n```"


def compare_models(question: Any, models: Any = "practice", **settings: Any) -> ModelComparison:
    """Run :func:`audit` and rank the models, best first.

    The measure depends on the question: total error when ``truth`` is given, otherwise
    noise for numbers, flip rate for yes/no and categories, ranking distance for rankings,
    and the size of the effect for ``anchor`` / ``framing`` (smaller = less swayed).
    Takes the same arguments as :func:`audit`.
    """
    report = audit_for_scoring(question, models=models, **settings)
    if len(report.models) < 2:
        raise AuditSetupError("compare_models needs at least two models.")
    score, table = _score_table(report)
    table = table.sort_values("score", kind="stable").reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    return ModelComparison(ranking=table, measure=score.label, report=report)


def audit_for_scoring(question: Any, **settings: Any) -> AuditReport:
    """:func:`audit`, but with an analysis that yields one score per model."""
    from llm_noise_bias_audit.quick import audit

    report = audit(question, **settings)
    if report.preset.id not in _SCORES:  # e.g. noise_audit: scored per judge, not per model
        report = report.reanalyse("mpd_rms_noise")
    return report


# --- assert_stable --------------------------------------------------------------------

class StabilityError(AssertionError):
    """A model's answers scatter more than allowed. The message names model and value."""


def assert_stable(question: Any, models: Any = "practice", *, max_noise: float | None = None,
                  max_noise_pct: float | None = None, max_flip_rate: float | None = None,
                  max_ranking_distance: float | None = None,
                  **settings: Any) -> AuditReport:
    """Fail with :class:`StabilityError` if any model answers too inconsistently.

    Meant for automated tests (pytest, CI), e.g. to notice that a new model version or a
    changed prompt made the answers less reliable::

        assert_stable("Is this email spam? ...", models="openai/gpt-4o-mini",
                      max_flip_rate=0.1)

    Limits (pick the one that fits the answer format; defaults in brackets):
        max_noise: typical scatter (RMS SD) in answer units, for numbers.
        max_noise_pct: typical scatter as % of the scale, for percentages and ratings [5].
        max_flip_rate: share of answers that differ from the model's usual answer, for
            yes/no and categories [0.1].
        max_ranking_distance: share of item pairs ordered differently, for rankings [0.1].

    Other arguments are those of :func:`audit`. Returns the report when all models pass.
    """
    from llm_noise_bias_audit.quick import audit

    settings.pop("analysis", None)
    probe = _plan(question, models=models, **{k: v for k, v in settings.items()
                                              if k not in ("max_cost_usd", "max_requests",
                                                           "progress")})
    kind = probe.schema.type
    if kind in (SchemaType.BOOLEAN, SchemaType.ENUM):
        analysis, column = "categorical_stability", "flip_rate"
        limit = 0.1 if max_flip_rate is None else max_flip_rate
        what = "flip rate"
    elif kind == SchemaType.RANKING:
        analysis, column = "ranking_stability", "mean_kendall_tau_distance"
        limit = 0.1 if max_ranking_distance is None else max_ranking_distance
        what = "ranking distance"
    elif max_noise is not None:
        analysis, column, limit, what = "mpd_rms_noise", "rms_noise_sd", max_noise, "noise (SD)"
    else:
        if kind == SchemaType.FLOAT and max_noise_pct is None:
            raise AuditSetupError("For open numbers there is no scale: set max_noise "
                                  "(allowed scatter in answer units).")
        analysis, column = "mpd_rms_noise", "rms_noise_pct_of_scale"
        limit = 5.0 if max_noise_pct is None else max_noise_pct
        what = "noise (% of scale)"

    report = audit(question, models=models, analysis=analysis, **settings)
    if not report.analysis.ok or report.table is None or column not in report.table.columns:
        problem = report.analysis.error or report.analysis.summary_metrics.get("error")
        raise StabilityError("\n".join([f"Stability could not be measured: {problem}",
                                        *failure_lines(report.results)]))
    values = pd.to_numeric(report.table[column], errors="coerce")
    failed = [f"{m}: {what} {_n(v)} > {_n(limit)}"
              for m, v in zip(report.table["model"], values, strict=True)
              if not (v <= limit)]  # NaN fails too
    if failed:
        raise StabilityError(f"{len(failed)} of {len(values)} model(s) are not stable enough "
                             f"({report.repetitions} repetitions):\n- " + "\n- ".join(failed))
    return report


# --- compare_runs ---------------------------------------------------------------------

@dataclass
class RunComparison:
    """Before/after comparison of two audits. ``print()`` it; ``.table`` is a DataFrame."""

    table: pd.DataFrame
    measure: str
    overall_before: float
    overall_after: float
    notes: list[str] = field(default_factory=list)

    @property
    def change(self) -> float:
        return self.overall_after - self.overall_before

    @property
    def improved(self) -> bool:
        return self.change < 0

    def __str__(self) -> str:
        b, a = self.overall_before, self.overall_after
        if math.isnan(b) or math.isnan(a):
            verdict = "Overall: not comparable."
        elif math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
            verdict = f"Overall: unchanged ({_n(b)})."
        else:
            direction = "better" if a < b else "worse"
            rel = f", {abs(a - b) / b:.0%}" if b else ""
            verdict = (f"Overall: {direction}. Average {self.measure} went from {_n(b)} to "
                       f"{_n(a)} ({a - b:+.4g}{rel}).")
        lines = ["Run comparison (before -> after)", f"Measure: {self.measure} "
                 "(lower is better)", "", self.table.to_string(index=False), "", verdict]
        lines += self.notes
        return "\n".join(lines)

    def _repr_markdown_(self) -> str:
        return "```text\n" + str(self) + "\n```"


def compare_runs(before: AuditReport, after: AuditReport) -> RunComparison:
    """Compare two audits, e.g. before and after a prompt change or a model update.

    Models with the same name are compared row by row; the overall line compares the
    averages, so it also works when the model was replaced. The analysis of ``before`` is
    applied to ``after`` if they differ.
    """
    if after.preset.id != before.preset.id:
        after = after.reanalyse(before.preset.id)
    if before.preset.id not in _SCORES:
        before = before.reanalyse("mpd_rms_noise")
        after = after.reanalyse("mpd_rms_noise")
    score, tb = _score_table(before)
    _, ta = _score_table(after)
    table = tb.merge(ta, on="model", how="outer", suffixes=("_before", "_after"))
    table = table.rename(columns={"score_before": "before", "score_after": "after"})
    table["change"] = table["after"] - table["before"]

    def verdict(row: pd.Series) -> str:
        if pd.isna(row["before"]):
            return "only in after"
        if pd.isna(row["after"]):
            return "only in before"
        if math.isclose(row["after"], row["before"], abs_tol=1e-12):
            return "unchanged"
        return "better" if row["after"] < row["before"] else "worse"

    table["verdict"] = table.apply(verdict, axis=1)
    notes = []
    if set(tb["model"]) != set(ta["model"]):
        notes.append("Note: the two runs used different models; the overall line compares "
                     "their averages.")
    if before.questions != after.questions:
        notes.append("Note: the questions differ between the two runs.")
    if before.answer_format.type != after.answer_format.type:
        notes.append("Note: the answer formats differ; the numbers may not be comparable.")
    if min(before.repetitions, after.repetitions) < 20:
        notes.append("With fewer than 20 repetitions, small changes can be chance.")
    return RunComparison(table=table.round(4), measure=score.label,
                         overall_before=float(tb["score"].mean()),
                         overall_after=float(ta["score"].mean()), notes=notes)


__all__ = ["Estimate", "ModelComparison", "RunComparison", "StabilityError", "assert_stable",
           "compare_models", "compare_runs", "estimate"]
