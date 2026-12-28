"""One-line audits: :func:`audit` picks sensible settings and returns a readable report.

Example::

    from llm_noise_bias_audit import audit

    report = audit("How likely is it that it rains in Berlin tomorrow? Answer in %.")
    print(report)

Everything :func:`audit` does can also be done step by step with the lower-level
functions (``build_windows``, ``run_audit_sync``, ``run_analysis``) when you need more
control.
"""

from __future__ import annotations

import difflib
import math
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from llm_noise_bias_audit.analysis import AnalysisResult, run_analysis
from llm_noise_bias_audit.cases import Case, cases_from_csv
from llm_noise_bias_audit.config import (
    CLOUD_MODELS,
    CONFIRM_ABOVE_CALLS,
    CONFIRM_ABOVE_COST_USD,
    DEFAULT_DESIGN_SEED,
    DEFAULT_PERSONAS,
    DEFAULT_TEMPERATURE,
    PROVIDER_KEY_ENV,
)
from llm_noise_bias_audit.context_engine import VariationConfig, VariationMode, build_windows
from llm_noise_bias_audit.export import build_run_config, to_csv_bytes, to_excel_bytes
from llm_noise_bias_audit.guidance import (
    PRESET_QUESTIONS,
    Tip,
    check_setup,
    explain_metric,
    suggest_preset,
)
from llm_noise_bias_audit.llm_runner import (
    RunEstimate,
    RunParams,
    call_failed_mask,
    call_failure_hint,
    call_failure_summary,
    estimate_run,
    mock_model_specs,
    run_audit_sync,
)
from llm_noise_bias_audit.model_registry import (
    cloud_model_specs,
    custom_cloud_spec,
    load_custom_registry,
)
from llm_noise_bias_audit.model_spec import ModelSource, ModelSpec
from llm_noise_bias_audit.presets import PRESETS_BY_ID, Preset
from llm_noise_bias_audit.schemas import SCHEMA_LABELS, SchemaConfig, SchemaType


class AuditSetupError(ValueError):
    """The requested audit cannot run as asked; the message says what to change."""


def _did_you_mean(word: str, choices: Sequence[str]) -> str:
    close = difflib.get_close_matches(word, list(choices), n=1, cutoff=0.6)
    return f" Did you mean {close[0]!r}?" if close else ""


def _whole_number(value: Any, name: str, minimum: int = 1) -> int:
    """``value`` as int (also from "10" or 10.0), or a readable AuditSetupError."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise AuditSetupError(f"{name} must be a whole number, e.g. {name}=10 "
                              f"(got {value!r}).") from None
    if not number.is_integer():
        raise AuditSetupError(f"{name} must be a whole number (got {value!r}).")
    if number < minimum:
        raise AuditSetupError(f"{name} must be at least {minimum} (got {value!r}).")
    return int(number)


def _number(value: Any, name: str) -> float | None:
    """``value`` as float (also from "12.5"), None stays None."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise AuditSetupError(f"{name} must be a number (got {value!r}).")
    try:
        number = float(str(value).replace(",", ".")) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        raise AuditSetupError(f"{name} must be a number, e.g. {name}=42 (got {value!r}).") \
            from None
    if not math.isfinite(number):
        raise AuditSetupError(f"{name} must be a finite number (got {value!r}).")
    return number


def _text_list(value: str | Sequence[str] | None, name: str) -> list[str] | None:
    """A list of texts; a single string is split at commas ("red, green, blue")."""
    if value is None:
        return None
    items = value.split(",") if isinstance(value, str) else list(value)
    out = [str(v).strip() for v in items if str(v).strip()]
    if len({o.lower() for o in out}) != len(out):
        raise AuditSetupError(f"{name} contains the same entry twice: {out}.")
    return out


# --- analysis names -----------------------------------------------------------------

_ANALYSIS_ALIASES = {
    "mse": "mse_decomposition", "bias": "mse_decomposition", "error": "mse_decomposition",
    "noise": "mpd_rms_noise", "mpd": "mpd_rms_noise", "rms": "mpd_rms_noise",
    "audit": "noise_audit", "judges": "noise_audit",
    "flip": "categorical_stability", "flips": "categorical_stability",
    "categorical": "categorical_stability", "stability": "categorical_stability",
    "anchoring": "anchoring_framing_effect", "framing": "anchoring_framing_effect",
    "effect": "anchoring_framing_effect", "ranking": "ranking_stability",
    "rank": "ranking_stability", "order": "ranking_stability",
}


def resolve_analysis(name: str) -> Preset:
    """The analysis for a preset id or a short name such as "noise", "audit", "mse" or "flip".

    "noise" is the spread of the answers (mpd_rms_noise); "audit" is the noise audit
    (noise_audit), which splits disagreement into level, pattern and occasion noise.
    """
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    key = _ANALYSIS_ALIASES.get(key, key)
    if key not in PRESETS_BY_ID:
        raise AuditSetupError(
            f"Unknown analysis {name!r}.{_did_you_mean(key, list(PRESETS_BY_ID))} "
            f"Available: {', '.join(PRESETS_BY_ID)} (short names: noise = spread of the "
            "answers, audit = noise audit, mse, flip, anchoring, ranking).")
    return PRESETS_BY_ID[key]


# --- answer format ------------------------------------------------------------------

_FORMAT_ALIASES: dict[str, SchemaType] = {
    "yes/no": SchemaType.BOOLEAN, "yes_no": SchemaType.BOOLEAN, "yesno": SchemaType.BOOLEAN,
    "boolean": SchemaType.BOOLEAN, "bool": SchemaType.BOOLEAN,
    "percent": SchemaType.PERCENTAGE, "percentage": SchemaType.PERCENTAGE,
    "%": SchemaType.PERCENTAGE,
    "number": SchemaType.FLOAT, "float": SchemaType.FLOAT, "numeric": SchemaType.FLOAT,
    "scale": SchemaType.LIKERT, "rating": SchemaType.LIKERT, "likert": SchemaType.LIKERT,
    "choice": SchemaType.ENUM, "category": SchemaType.ENUM, "enum": SchemaType.ENUM,
    "ranking": SchemaType.RANKING, "rank": SchemaType.RANKING,
    "confidence": SchemaType.CONFIDENCE,
}

_SCALE_RE = re.compile(r"(?:scale|from)\s+(?:of\s+)?(-?\d+)\s*(?:to|-|–)\s*(-?\d+)", re.I)
_YES_NO_RE = re.compile(r"\b(yes\s*(?:or|/)\s*no|true\s*(?:or|/)\s*false)\b", re.I)
_PERCENT_RE = re.compile(r"%|\bpercent|\bpercentage\b|\bprobability\b|\bhow likely\b", re.I)
_RANK_RE = re.compile(r"\b(rank|ranking|order|prioriti[sz]e)\b", re.I)
_YES_NO_START = ("is ", "are ", "does ", "do ", "did ", "should ", "can ", "could ",
                 "will ", "would ", "has ", "have ", "was ", "were ")


def detect_answer_format(question: str, options: Sequence[str] | None = None,
                         scale: tuple[int, int] | None = None) -> SchemaConfig:
    """Guess the answer format from the wording of the question.

    Order of the rules: options given -> ranking or category; a scale given or written
    as "on a scale of 1 to 5" -> rating; "%", "percent", "how likely" -> percentage;
    "yes or no" or a question starting with "Is/Does/Should ..." -> yes/no; otherwise
    any number. Pass ``answer=...`` to :func:`audit` to override the guess.
    """
    text = question.strip()
    if options:
        kind = SchemaType.RANKING if _RANK_RE.search(text) else SchemaType.ENUM
        return SchemaConfig(type=kind, options=list(options))
    if scale is not None:
        return SchemaConfig(type=SchemaType.LIKERT, likert_min=int(scale[0]),
                            likert_max=int(scale[1]))
    m = _SCALE_RE.search(text)
    if m and int(m.group(1)) < int(m.group(2)):
        return SchemaConfig(type=SchemaType.LIKERT, likert_min=int(m.group(1)),
                            likert_max=int(m.group(2)))
    if _PERCENT_RE.search(text):
        return SchemaConfig(type=SchemaType.PERCENTAGE)
    if _YES_NO_RE.search(text) or text.lower().startswith(_YES_NO_START):
        return SchemaConfig(type=SchemaType.BOOLEAN)
    return SchemaConfig(type=SchemaType.FLOAT)


def _answer_format(answer: str | SchemaType | SchemaConfig | None, question: str,
                   options: Sequence[str] | None,
                   scale: tuple[int, int] | None) -> tuple[SchemaConfig, bool]:
    """(format, was_detected_automatically)."""
    if isinstance(answer, SchemaConfig):
        return answer, False
    if scale is not None:
        if isinstance(scale, (str, bytes)) or len(scale) != 2:
            raise AuditSetupError(f"scale must be two numbers, e.g. scale=(1, 5) "
                                  f"(got {scale!r}).")
        scale = (_whole_number(scale[0], "scale", minimum=-1000),
                 _whole_number(scale[1], "scale", minimum=-1000))
    try:
        if answer is None:
            return detect_answer_format(question, options, scale), True
        key = answer.value if isinstance(answer, SchemaType) else str(answer).strip().lower()
        kind = _FORMAT_ALIASES.get(key) or (
            SchemaType(key) if key in SchemaType._value2member_map_ else None)
        if kind is None:
            raise AuditSetupError(
                f"Unknown answer format {answer!r}.{_did_you_mean(key, list(_FORMAT_ALIASES))}"
                " Use one of: yes/no, percentage, number, scale, choice, ranking, confidence.")
        lo, hi = scale or (1, 5)
        return SchemaConfig(type=kind, options=list(options or []), likert_min=lo,
                            likert_max=hi), False
    except AuditSetupError:
        raise
    except ValueError as exc:  # pydantic: keep only the human-readable part
        raise AuditSetupError(f"Answer format: {_first_reason(exc)}") from None


def _first_reason(exc: Exception) -> str:
    errors = getattr(exc, "errors", None)
    if callable(errors):
        try:
            msg = str(errors()[0].get("msg", exc))
            return msg.removeprefix("Value error, ")
        except (IndexError, TypeError, AttributeError):
            pass
    return str(exc).splitlines()[0]


# --- questions ----------------------------------------------------------------------

_MAX_CASE_FILE_BYTES = 10 * 1024 * 1024


def _cases(question: str | Sequence[str] | Path, truth: float | None) -> list[Case]:
    looks_like_file = isinstance(question, Path) or (
        isinstance(question, str) and question.strip().lower().endswith(".csv")
        and "\n" not in question)
    if looks_like_file:
        path = Path(str(question).strip()).expanduser()
        if not path.is_file():
            raise AuditSetupError(f"File not found: {path}. Check the path, or pass the "
                                  "question itself as text.")
        if path.stat().st_size > _MAX_CASE_FILE_BYTES:
            raise AuditSetupError(f"{path.name} is larger than 10 MB; that is far more than "
                                  "a question list needs.")
        try:
            return cases_from_csv(path.read_bytes())
        except ValueError as exc:
            raise AuditSetupError(f"{path.name}: {exc}") from None
    if isinstance(question, str):
        questions = [question]
    else:
        questions = list(question)
    questions = [q.strip() for q in questions if q and q.strip()]
    if not questions:
        raise AuditSetupError("Ask at least one question.")
    return [Case(f"case_{i}", q, truth) for i, q in enumerate(questions, start=1)]


# --- models -------------------------------------------------------------------------

def _resolve_models(models: str | ModelSpec | Sequence[str | ModelSpec],
                    api_keys: dict[str, str]) -> list[ModelSpec]:
    items = [models] if isinstance(models, (str, ModelSpec)) else list(models)
    out: list[ModelSpec] = []
    for item in items:
        if isinstance(item, str):
            item = item.strip()
        if isinstance(item, ModelSpec):
            out.append(item)
        elif item in ("practice", "mock"):
            out += mock_model_specs()
        elif item == "cloud":
            found = cloud_model_specs(api_keys)
            if not found:
                raise AuditSetupError(
                    "No cloud model available: set one of "
                    f"{', '.join(PROVIDER_KEY_ENV.values())} or pass "
                    "api_keys={'openai': 'sk-...'}.")
            out += found
        elif item == "ollama" or item.startswith("ollama/"):
            out += _ollama_models(item)
        elif item.startswith("mock/"):
            match = [m for m in mock_model_specs() if m.id == item]
            if not match:
                names = ", ".join(m.id for m in mock_model_specs())
                raise AuditSetupError(f"Unknown practice model {item!r}. Available: {names}.")
            out += match
        elif item.startswith("custom/"):
            specs, _ = load_custom_registry()
            match = [s.to_model_spec() for s in specs if f"custom/{s.id}" == item]
            if not match:
                raise AuditSetupError(f"No entry {item!r} in your models.toml.")
            out += match
        else:
            known = {m.route_id: m for m in CLOUD_MODELS}
            preset = [s for s in cloud_model_specs({p: "x" for p in PROVIDER_KEY_ENV})
                      if s.id == item] if item in known else []
            try:
                out += preset or [custom_cloud_spec(item)]
            except ValueError as exc:
                raise AuditSetupError(
                    f"Unknown model {item!r}.{_model_suggestion(item)} Use 'practice', "
                    "'cloud', 'ollama', "
                    "'ollama/<name>', 'custom/<id>' or 'provider/model' such as "
                    f"'openai/gpt-4o-mini'. ({exc})") from None
    unique = list({m.id: m for m in out}.values())
    if not unique:
        raise AuditSetupError("No model selected.")
    return unique


def _model_suggestion(item: str) -> str:
    """" Did you mean 'openai/gpt-4o-mini'?" for a typo or a name without provider."""
    known = [m.route_id for m in CLOUD_MODELS]
    by_name = {r.split("/", 1)[1]: r for r in known}
    if item in by_name:
        return f" Did you mean {by_name[item]!r}?"
    close = difflib.get_close_matches(item, known + list(by_name), n=1, cutoff=0.75)
    if not close:
        part = [r for r in known if item.lower() in r.lower()][:3]
        if len(part) == 1:
            return f" Did you mean {part[0]!r}?"
        return f" Did you mean one of {', '.join(map(repr, part))}?" if part else ""
    return f" Did you mean {by_name.get(close[0], close[0])!r}?"


def unknown_model_warning(spec: ModelSpec) -> str:
    """A warning for a cloud model id that is not in the built-in list (often a typo)."""
    known = {m.route_id for m in CLOUD_MODELS}
    if spec.source != ModelSource.CLOUD or spec.id in known:
        return ""
    return (f"{spec.id} is not in the built-in model list, so its price is unknown and the "
            f"name is not checked.{_model_suggestion(spec.id)} If it is a typo, the provider "
            "will answer 'model not found' (HTTP 404).")


def _ollama_models(item: str) -> list[ModelSpec]:
    from llm_noise_bias_audit.local_models import (
        OllamaError,
        list_installed,
        ollama_status,
        spec_for_installed,
    )

    status = ollama_status()
    if not status.reachable:
        raise AuditSetupError(status.message)
    try:
        installed = list_installed()
    except OllamaError as exc:
        raise AuditSetupError(str(exc)) from exc
    if item != "ollama":
        name = item.split("/", 1)[1]
        installed = [m for m in installed if m.name in (name, f"{name}:latest")]
        if not installed:
            raise AuditSetupError(f"Ollama has no model {name!r}. Download it with "
                                  f"`ollama pull {name}`.")
    if not installed:
        raise AuditSetupError("Ollama runs but has no models. Download one, e.g. "
                              "`ollama pull gemma3:1b`.")
    return [spec_for_installed(m) for m in installed]


# --- variation ----------------------------------------------------------------------

def _variation(anchor: str | None, framing: tuple[str, str] | None,
               personas: bool | Sequence[str], facts: Sequence[str] | None) -> VariationConfig:
    chosen = [n for n, v in (("anchor", anchor), ("framing", framing),
                             ("personas", personas), ("facts", facts)) if v]
    if len(chosen) > 1:
        raise AuditSetupError(f"Choose one kind of variation at a time, not {chosen}.")
    try:
        if anchor:
            return VariationConfig(mode=VariationMode.ANCHOR, anchor_text=anchor)
        if framing:
            return VariationConfig(mode=VariationMode.FRAMING, frame_a_text=framing[0],
                                   frame_b_text=framing[1])
        if personas:
            names = list(DEFAULT_PERSONAS) if personas is True else list(personas)
            return VariationConfig(mode=VariationMode.PERSONA, personas=names)
        if facts:
            return VariationConfig(mode=VariationMode.ORDER,
                                   chunks_text="\n---\n".join(facts))
    except ValueError as exc:
        raise AuditSetupError(str(exc)) from exc
    return VariationConfig()


# --- report -------------------------------------------------------------------------

def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


_MAX_FAILURES_SHOWN = 5


def _wrap(text: str, indent: str) -> str:
    return textwrap.fill(text, width=88, initial_indent=indent, subsequent_indent=indent)


def failure_lines(df: pd.DataFrame) -> list[str]:
    """Why model calls failed and what to do about it ([] if every call got a reply)."""
    failures = call_failure_summary(df)
    if failures.empty:
        return []
    calls = df["model"].value_counts()
    lines = ["Failed calls:"]
    for row in failures.head(_MAX_FAILURES_SHOWN).itertuples(index=False):
        lines.append(f"  {row.model}: {row.n} of {calls[row.model]} calls")
        lines.append(_wrap(str(row.error), "      "))
        hint = call_failure_hint(str(row.error))
        if hint:
            lines.append(_wrap(f"What to do: {hint}", "      "))
        if row.not_sent:
            lines.append(_wrap(f"{row.not_sent} of these were not sent, because the same error "
                               "had come back repeatedly; they could only fail the same way.",
                               "      "))
    hidden = len(failures) - _MAX_FAILURES_SHOWN
    if hidden > 0:
        lines.append(f"  ... and {hidden} more (see the column 'error' in report.results)")
    real = [m for m in failures["model"] if not str(m).startswith("mock/")]
    if real:
        lines.append(f"  Test the connection with: check_model({real[0]!r})")
    return lines


@dataclass
class AuditReport:
    """Result of :func:`audit`. ``print(report)`` shows a readable summary."""

    questions: list[str]
    answer_format: SchemaConfig
    format_detected: bool
    variation: VariationConfig
    models: list[ModelSpec]
    repetitions: int
    preset: Preset
    results: pd.DataFrame
    analysis: AnalysisResult
    estimate: RunEstimate
    tips: list[Tip] = field(default_factory=list)
    run_config: dict[str, Any] = field(default_factory=dict)
    ground_truth: float | None = None

    # -- convenient views --
    @property
    def ok(self) -> bool:
        return self.analysis.ok and "error" not in self.analysis.summary_metrics

    @property
    def table(self) -> pd.DataFrame | None:
        """One row per model (or judge), or None if the analysis produced no table."""
        return self.analysis.tables.get("per_model_table")

    @property
    def figures(self) -> list[Any]:
        return self.analysis.figures

    @property
    def parse_rate(self) -> float:
        if self.results.empty:
            return 0.0
        return float(self.results["parse_success"].fillna(False).astype(bool).mean())

    def summary(self) -> str:
        """The report as plain text."""
        lines = ["LLM noise & bias audit", "=" * 22]
        q = self.questions
        lines.append(f"Question: {q[0]}" if len(q) == 1 else f"Questions: {len(q)}")
        how = " (detected; change it with answer=...)" if self.format_detected else ""
        lines.append(f"Answer format: {SCHEMA_LABELS[self.answer_format.type]}{how}")
        if self.variation.mode != VariationMode.OCCASION:
            lines.append(f"Changed between repetitions: {self.variation.mode.value}")
        names = ", ".join(m.display_name for m in self.models)
        failed = int(call_failed_mask(self.results).sum()) if len(self.results) else 0
        lines.append(f"Models: {names}")
        lines.append(f"Answers: {len(self.results)} ({self.repetitions} per model and "
                     f"question), {self.parse_rate:.0%} in the requested format"
                     + (f", {failed} failed calls" if failed else ""))
        if "cost_usd" in self.results.columns:
            cost_s = pd.to_numeric(self.results["cost_usd"], errors="coerce")
            cost = float(cost_s.sum()) if cost_s.notna().any() else 0.0
        else:
            cost = 0.0
        if cost > 0:
            lines.append(f"Cost: about ${cost:.4f}")
        question = PRESET_QUESTIONS.get(self.preset.id, self.preset.name)
        lines.append(f"Analysis: {question} ({self.preset.id})")
        if failed:
            lines += ["", *failure_lines(self.results)]
            if failed == len(self.results):  # the analysis could only report a follow-up error
                lines += ["", "No model call succeeded, so there is nothing to analyse. Every "
                              "call is listed in report.results."]
                return "\n".join(lines)

        res = self.analysis
        if not res.ok:
            lines += ["", f"The analysis could not be computed: {res.error}"]
            return "\n".join(lines)
        metrics = dict(res.summary_metrics)
        if "error" in metrics:
            lines += ["", f"Problem: {metrics.pop('error')}"]
        if res.interpretation:
            lines += ["", "In short:"] + [f"  {t}" for t in res.interpretation]
        if metrics:
            lines += ["", "Key numbers:"]
            for k, v in metrics.items():
                lines.append(f"  {k.replace('_', ' ')}: {_fmt(v)}")
                note = explain_metric(k)
                if note:
                    lines.append(_wrap(note, "      "))
        if self.table is not None and not self.table.empty:
            lines += ["", "Per model:", self.table.to_string(index=False)]
        notes = list(res.warnings) + [t.message for t in self.tips
                                      if t.level in ("error", "warning")]
        if notes:
            lines += ["", "Please note:"] + [f"  - {n}" for n in dict.fromkeys(notes)]
        lines += ["", "More: report.results (every answer), report.table, report.show_charts(), "
                      "report.save('report.html') to share, report.save('audit.xlsx') for all "
                      "data. Research use only; see the disclaimer."]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def _repr_markdown_(self) -> str:  # plain-text fallback for notebook front ends
        return "```text\n" + self.summary() + "\n```"

    def _repr_html_(self) -> str:  # Jupyter: headings and real tables
        from llm_noise_bias_audit.report_html import report_body

        return ('<div style="max-width:960px">' + report_body(self, charts=False)
                + "<p><small>Charts: report.show_charts(). Every answer: report.results. "
                  "Share it: report.save('report.html').</small></p></div>")

    # -- actions --
    def save(self, path: str | Path) -> Path:
        """Save the report.

        ``.html``: a readable page with summary, tables and charts, to open in any browser,
        share or print. ``.xlsx``: every answer plus the analysis tables and settings
        (``load_report`` can read it again). ``.csv``: every answer.
        """
        p = Path(path).expanduser()
        if p.suffix.lower() == ".html":
            from llm_noise_bias_audit.report_html import to_html

            p.write_text(to_html(self), encoding="utf-8")
        elif p.suffix.lower() == ".xlsx":
            p.write_bytes(to_excel_bytes(self.results, self.analysis.tables, self.run_config))
        elif p.suffix.lower() == ".csv":
            p.write_bytes(to_csv_bytes(self.results))
        else:
            raise AuditSetupError("Use a file name ending in .html, .xlsx or .csv.")
        return p

    def show_charts(self) -> None:
        """Open the charts (needs Plotly, which comes with the [ui] extra)."""
        if not self.figures:
            print("No charts: install Plotly (pip install \"llm-noise-bias-audit[ui]\").")
        for fig in self.figures:
            fig.show()

    def reanalyse(self, analysis: str) -> AuditReport:
        """Apply another analysis to the same answers (free, no new requests)."""
        preset = resolve_analysis(analysis)
        new = AuditReport(**{**self.__dict__, "preset": preset})
        new.analysis = run_analysis(preset, self.results, self.ground_truth)
        return new


# --- the one-liner --------------------------------------------------------------------

def audit(
    question: str | Sequence[str] | Path,
    *,
    models: str | ModelSpec | Sequence[str | ModelSpec] = "practice",
    repetitions: int = 10,
    answer: str | SchemaType | SchemaConfig | None = None,
    options: Sequence[str] | None = None,
    scale: tuple[int, int] | None = None,
    truth: float | None = None,
    analysis: str | None = None,
    anchor: str | None = None,
    framing: tuple[str, str] | None = None,
    personas: bool | Sequence[str] = False,
    facts: Sequence[str] | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    api_keys: dict[str, str] | None = None,
    max_cost_usd: float = CONFIRM_ABOVE_COST_USD,
    max_requests: int = CONFIRM_ABOVE_CALLS,
    seed: int = DEFAULT_DESIGN_SEED,
    progress: bool | None = None,
) -> AuditReport:
    """Ask the same question many times in separate conversations and analyse the answers.

    Args:
        question: The question, a list of questions, or the path to a CSV file with the
            columns ``prompt`` and optionally ``case_id`` and ``ground_truth``.
        models: ``"practice"`` (free simulations, the default), ``"cloud"`` (every
            pre-configured cloud model you have an API key for), ``"ollama"`` (every model
            of a running Ollama), or a list of model ids such as
            ``["openai/gpt-4o-mini", "ollama/gemma3:1b", "custom/my-server"]``.
        repetitions: Fresh conversations per model and question (10 for a first look,
            20 or more for anchoring and framing).
        answer: The answer format. Left out, it is guessed from the question. One of
            ``"yes/no"``, ``"percentage"``, ``"number"``, ``"scale"``, ``"choice"``,
            ``"ranking"``, ``"confidence"``.
        options: The categories for ``"choice"`` or the items for ``"ranking"``, as a
            list or as one comma-separated text (``"red, green, blue"``).
        scale: ``(lowest, highest)`` for ``"scale"``, e.g. ``(1, 5)``.
        truth: The correct answer, if known. Enables the bias/noise split.
        analysis: A preset id (see ``PRESETS_BY_ID``) or a short name: ``"noise"``,
            ``"mse"``, ``"flip"``, ``"anchoring"``, ``"ranking"``. Left out, the best fit
            is chosen.
        anchor: A sentence with an irrelevant number, added to half of the conversations.
        framing: Two wordings of the same fact, ``("90 % survive.", "10 % die.")``.
        personas: ``True`` for the built-in roles, or your own list of roles.
        facts: Pieces of information shown in a different order in each conversation.
        temperature: Randomness of the answers, from 0 to 2 (0.7 is a good default).
        api_keys: Keys by provider, e.g. ``{"openai": "sk-..."}``. Left out, they are
            read from ``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ``GEMINI_API_KEY`` and
            ``OPENROUTER_API_KEY``.
        max_cost_usd: Refuse to start if the estimated cost is higher (default $1).
        max_requests: Refuse to start if more requests would be sent to real models
            (default 200; practice models are not limited).
        seed: Makes the design (who gets the anchor, the order of facts) repeatable.
        progress: Print how many answers have arrived. Left out, progress is shown for
            real models (which take a while) and not for practice models.

    Returns:
        An :class:`AuditReport`; ``print(report)`` shows the result in plain words.

    Raises:
        AuditSetupError: If the settings cannot work, with a message that says what to
            change. Errors of single model calls do not raise; they are listed in the report.
    """
    plan = _plan(question, models=models, repetitions=repetitions, answer=answer,
                 options=options, scale=scale, truth=truth, analysis=analysis, anchor=anchor,
                 framing=framing, personas=personas, facts=facts, temperature=temperature,
                 api_keys=api_keys, seed=seed)
    problem = plan.limit_problem(max_cost_usd, max_requests)
    if problem:
        raise AuditSetupError(problem)
    return _execute(plan, progress)


def _default_analysis(kind: SchemaType, mode: VariationMode, n_cases: int,
                      has_truth: bool, n_models: int) -> str:
    """The analysis that answers the most natural question for this setup."""
    if has_truth and mode == VariationMode.OCCASION and \
            PRESETS_BY_ID["mse_decomposition"].compatibility(kind) == "recommended":
        return "mse_decomposition"
    if kind in (SchemaType.BOOLEAN, SchemaType.ENUM) and \
            mode in (VariationMode.OCCASION, VariationMode.PERSONA):
        return "categorical_stability"  # "how often does it change its mind?"
    return suggest_preset(kind, mode, n_cases, has_truth, n_models)


@dataclass
class _Plan:
    cases: list[Case]
    schema: SchemaConfig
    detected: bool
    variation: VariationConfig
    models: list[ModelSpec]
    preset: Preset
    tips: list[Tip]
    windows: list[Any]
    params: RunParams
    estimate: RunEstimate
    repetitions: int
    temperature: float
    seed: int
    truth: float | None
    api_keys: dict[str, str] = field(repr=False)  # never shown in logs or tracebacks

    def limit_problem(self, max_cost_usd: float, max_requests: int) -> str | None:
        est = self.estimate
        all_practice = all(m.source == ModelSource.MOCK for m in self.models)
        if est.calls > max_requests and not all_practice:  # practice models: free, instant
            return (f"This audit would send {est.calls} requests (limit "
                    f"max_requests={max_requests}). Use fewer repetitions or models, or "
                    "raise max_requests.")
        if est.est_cost_usd > max_cost_usd:
            return (f"Estimated cost ${est.est_cost_usd:.2f} is above "
                    f"max_cost_usd=${max_cost_usd:.2f}. Raise max_cost_usd if you accept it.")
        return None


def _plan(question: str | Sequence[str] | Path, *,
          models: str | ModelSpec | Sequence[str | ModelSpec] = "practice",
          repetitions: int = 10, answer: str | SchemaType | SchemaConfig | None = None,
          options: Sequence[str] | None = None, scale: tuple[int, int] | None = None,
          truth: float | None = None, analysis: str | None = None, anchor: str | None = None,
          framing: tuple[str, str] | None = None, personas: bool | Sequence[str] = False,
          facts: Sequence[str] | None = None, temperature: float = DEFAULT_TEMPERATURE,
          api_keys: dict[str, str] | None = None,
          seed: int = DEFAULT_DESIGN_SEED) -> _Plan:
    """Everything up to (not including) sending requests; raises AuditSetupError."""
    api_keys = dict(api_keys or {})
    repetitions = _whole_number(repetitions, "repetitions")
    seed = _whole_number(seed, "seed", minimum=0)
    truth = _number(truth, "truth")
    temperature = _number(temperature, "temperature")  # type: ignore[assignment]
    if temperature is None or not 0 <= temperature <= 2:
        raise AuditSetupError(f"temperature must be between 0 and 2 (got {temperature!r}).")
    if framing is not None and (isinstance(framing, str) or len(framing) != 2):
        raise AuditSetupError("framing needs two wordings: framing=(\"90 % survive.\", "
                              "\"10 % die.\").")
    options = _text_list(options, "options")
    cases = _cases(question, truth)
    schema, detected = _answer_format(answer, cases[0].prompt, options, scale)
    variation = _variation(anchor, framing, personas, facts)
    model_specs = _resolve_models(models, api_keys)
    has_truth = truth is not None or any(c.ground_truth is not None for c in cases)

    if analysis is None:
        analysis = _default_analysis(schema.type, variation.mode, len(cases), has_truth,
                                     len(model_specs))
    preset = resolve_analysis(analysis)

    tips = check_setup(schema=schema.type, mode=variation.mode, preset_id=preset.id,
                       n_windows=repetitions, temperature=temperature,
                       n_models=len(model_specs), n_cases=len(cases), has_truth=has_truth,
                       app=False)
    errors = [t.message for t in tips if t.level == "error"]
    if errors:
        raise AuditSetupError("These settings do not fit together:\n- " + "\n- ".join(errors))

    windows = build_windows(cases, variation, schema, n=repetitions, design_seed=seed)
    params = RunParams(temperature=temperature)
    est = estimate_run(windows, model_specs, params)
    unlisted = [Tip("warning", w) for w in map(unknown_model_warning, model_specs) if w]
    tips += unlisted
    paid_unknown = [m for m in est.unknown_cost_models
                    if any(s.id == m and not s.is_local and not unknown_model_warning(s)
                           for s in model_specs)]
    if unlisted:
        tips.append(Tip("warning", "max_cost_usd cannot protect you for models with an unknown "
                        "price; only max_requests does. Set a spending limit with the provider."))
    if paid_unknown:
        tips.append(Tip("warning", "The price of " + ", ".join(paid_unknown) + " is unknown, "
                        "so max_cost_usd cannot protect you here; only max_requests does. "
                        "Set a spending limit with the provider."))
    return _Plan(cases=cases, schema=schema, detected=detected, variation=variation,
                 models=model_specs, preset=preset, tips=tips, windows=windows, params=params,
                 estimate=est, repetitions=repetitions, temperature=temperature, seed=seed,
                 truth=truth, api_keys=api_keys)


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{max(1, round(seconds))} s"
    return f"{round(seconds / 60)} min"


def _plan_line(plan: _Plan) -> str:
    """One line before sending: how many requests, roughly what they cost and take."""
    est = plan.estimate
    cost = "free" if all(m.is_local for m in plan.models) else (
        f"about ${est.est_cost_usd:.2f}" + (" plus unknown prices" if est.unknown_cost_models
                                            else ""))
    return (f"Sending {est.calls} requests to {len(plan.models)} model(s): {cost}, "
            f"about {_duration(est.est_seconds)}. Stop with Ctrl+C (in Jupyter: the stop "
            "button).")


def _execute(plan: _Plan, progress: bool | None = None) -> AuditReport:
    if progress is None:
        progress = any(m.source != ModelSource.MOCK for m in plan.models)
    if progress:
        print(_plan_line(plan), flush=True)

    def _progress(done: int, total: int) -> None:  # one line that updates itself
        print(f"\r{done} of {total} answers received", end="\n" if done == total else "",
              flush=True)

    pl = plan
    df = run_audit_sync(pl.windows, pl.models, pl.schema, pl.params, api_keys=pl.api_keys,
                        progress=_progress if progress else None)
    result = run_analysis(pl.preset, df, pl.truth)
    config = build_run_config(
        run_id=pl.params.run_id, models=[m.model_dump(mode="json") for m in pl.models],
        schema=pl.schema.model_dump(mode="json"),
        variation=pl.variation.model_dump(mode="json"), n_windows=pl.repetitions,
        temperature=pl.temperature, design_seed=pl.seed,
        cases=[c.__dict__ for c in pl.cases], ground_truth=pl.truth, analysis=pl.preset.id,
    )
    return AuditReport(questions=[c.prompt for c in pl.cases], answer_format=pl.schema,
                       format_detected=pl.detected, variation=pl.variation, models=pl.models,
                       repetitions=pl.repetitions, preset=pl.preset, results=df,
                       analysis=result, estimate=pl.estimate, tips=pl.tips,
                       run_config=config, ground_truth=pl.truth)
