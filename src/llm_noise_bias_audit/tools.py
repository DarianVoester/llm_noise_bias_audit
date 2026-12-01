"""Utility one-liners: check a model connection, load a saved report.

Example::

    from llm_noise_bias_audit import check_model, load_report

    print(check_model("openai/gpt-4o-mini"))
    report = load_report("audit.xlsx")
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from llm_noise_bias_audit.analysis import run_analysis
from llm_noise_bias_audit.context_engine import VariationConfig, VariationMode
from llm_noise_bias_audit.llm_runner import RunEstimate, run_sync
from llm_noise_bias_audit.model_registry import probe
from llm_noise_bias_audit.model_spec import ModelSource, ModelSpec
from llm_noise_bias_audit.presets import PRESETS_BY_ID
from llm_noise_bias_audit.quick import (
    AuditReport,
    AuditSetupError,
    _default_analysis,
    _resolve_models,
)
from llm_noise_bias_audit.schemas import SchemaConfig, SchemaType

# --- check_model ----------------------------------------------------------------------


@dataclass
class ModelCheck:
    """What a model endpoint supports. ``print()`` it; ``.ok`` is True if it answers."""

    model: str
    ok: bool
    latency_s: float | None = None
    system_role: bool | None = None
    seed_reproducible: bool | None = None
    json_mode: bool | None = None
    logprobs: bool | None = None
    messages: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        yn = {True: "yes", False: "no", None: "unknown"}
        lines = [f"Model check: {self.model}",
                 f"Answers: {yn[self.ok]}" + (f" (in {self.latency_s} s)"
                                               if self.latency_s is not None else ""),
                 f"System instruction accepted: {yn[self.system_role]}",
                 f"Same seed gives the same answer: {yn[self.seed_reproducible]}",
                 f"JSON mode: {yn[self.json_mode]}",
                 f"Token probabilities (logprobs): {yn[self.logprobs]}"]
        lines += [f"Note: {m}" for m in self.messages]
        if not self.ok:
            lines.append("The model did not answer. Check the API key, the model name and, "
                         "for local servers, that the server is running.")
        return "\n".join(lines)

    def _repr_markdown_(self) -> str:
        return "```text\n" + str(self) + "\n```"


def check_model(model: str | ModelSpec, *, api_keys: dict[str, str] | None = None,
                timeout_s: float = 60.0) -> ModelCheck:
    """Send a few tiny requests and report whether the model answers and what it supports.

    ``model`` takes the same names as ``audit(models=...)``, e.g. ``"openai/gpt-4o-mini"``,
    ``"ollama/gemma3:1b"`` or ``"custom/my-server"``. Costs a fraction of a cent with paid
    models (about six very short requests).
    """
    specs = _resolve_models(model, dict(api_keys or {}))
    if len(specs) != 1:
        raise AuditSetupError("check_model checks one model at a time; name a single model.")
    spec = specs[0]
    if spec.source == ModelSource.MOCK:
        return ModelCheck(model=spec.id, ok=True, latency_s=0.0, system_role=True,
                          seed_reproducible=True, json_mode=True, logprobs=False,
                          messages=["Practice model: simulated, no connection needed."])
    rep = run_sync(probe(spec, timeout_s=timeout_s, api_keys=dict(api_keys or {})))
    return ModelCheck(model=spec.id, ok=rep.completion_ok, latency_s=rep.latency_s,
                      system_role=rep.system_role, seed_reproducible=rep.seed_deterministic,
                      json_mode=rep.json_mode, logprobs=rep.logprobs,
                      messages=list(rep.messages))


# --- load_report ----------------------------------------------------------------------

def _unescape(value: Any) -> Any:
    """Undo the formula protection of the export ("'=..." back to "=...")."""
    if isinstance(value, str) and len(value) > 1 and value[0] == "'" and \
            value[1:].lstrip(" \n")[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return value[1:]
    return value


def _read_results(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    if path.suffix.lower() == ".xlsx":
        sheets = pd.read_excel(path, sheet_name=None)
        if "df_results" not in sheets:
            raise AuditSetupError(f"{path.name} has no sheet 'df_results'; was it saved with "
                                  "report.save(...) or the app's Excel download?")
        df = sheets["df_results"]
        config: dict[str, Any] = {}
        if "run_config" in sheets:
            for row in sheets["run_config"].itertuples(index=False):
                try:
                    config[str(row[0])] = json.loads(row[1])
                except (TypeError, ValueError):
                    config[str(row[0])] = row[1]
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
        config = {}
    else:
        raise AuditSetupError("load_report reads .xlsx or .csv files.")
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(_unescape)
    df = df.astype(object).where(df.notna(), None).infer_objects()
    if "parse_success" in df.columns:
        df["parse_success"] = df["parse_success"].map(
            lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
    return df, config


def load_report(path: str | Path, analysis: str | None = None,
                truth: float | None = None) -> AuditReport:
    """Load answers saved with ``report.save(...)`` (or the app's download) and analyse them.

    An ``.xlsx`` file restores the settings of the run as well; a ``.csv`` file holds the
    answers only, so the settings are reconstructed from them. Nothing is sent to any model.
    """
    p = Path(path)
    df, cfg = _read_results(p)
    if df.empty:
        raise AuditSetupError(f"{p.name} contains no answers.")

    schema_cfg = cfg.get("schema") if isinstance(cfg.get("schema"), dict) else None
    if schema_cfg:
        schema = SchemaConfig.model_validate(schema_cfg)
    else:
        kind = str(df["schema_type"].dropna().iloc[0]) if "schema_type" in df.columns \
            else SchemaType.FLOAT.value
        schema = SchemaConfig.model_construct(type=SchemaType(kind), options=[],
                                              likert_min=1, likert_max=5)
    var_cfg = cfg.get("variation")
    variation = VariationConfig.model_validate(var_cfg) if isinstance(var_cfg, dict) \
        else VariationConfig.model_construct(mode=_mode_from_variants(df))
    models = [ModelSpec.model_validate(m) for m in cfg.get("models", [])
              if isinstance(m, dict)] or \
        [_spec_from_name(str(m)) for m in df["model"].dropna().unique()]
    questions = [str(c.get("prompt", "")) for c in cfg.get("cases", []) if isinstance(c, dict)]
    if not questions and "case_id" in df.columns:
        questions = [str(c) for c in df["case_id"].dropna().unique()]
    truth = truth if truth is not None else cfg.get("ground_truth")
    has_truth = truth is not None or ("ground_truth" in df.columns and
                                      pd.to_numeric(df["ground_truth"], errors="coerce")
                                      .notna().any())
    n_cases = int(df["case_id"].nunique()) if "case_id" in df.columns else 1
    chosen = analysis or cfg.get("analysis") or _default_analysis(
        schema.type, variation.mode, n_cases, has_truth, len(models))
    if chosen not in PRESETS_BY_ID:
        raise AuditSetupError(f"Unknown analysis {chosen!r}.")
    preset = PRESETS_BY_ID[chosen]
    repetitions = int(cfg.get("n_windows") or
                      df.groupby(["model", "case_id"]).size().max())
    return AuditReport(
        questions=questions, answer_format=schema, format_detected=False,
        variation=variation, models=models, repetitions=repetitions, preset=preset,
        results=df, analysis=run_analysis(preset, df, truth),
        estimate=RunEstimate(calls=len(df), est_cost_usd=0.0, est_seconds=0.0,
                             unknown_cost_models=[]),
        tips=[], run_config=cfg, ground_truth=truth)


def _spec_from_name(name: str) -> ModelSpec:
    """A stand-in model description when only the model id is known (CSV files)."""
    prefix = name.split("/", 1)[0]
    source = {"mock": ModelSource.MOCK, "ollama": ModelSource.OLLAMA,
              "custom": ModelSource.CUSTOM}.get(prefix, ModelSource.CLOUD)
    return ModelSpec(id=name, display_name=name, source=source)


def _mode_from_variants(df: pd.DataFrame) -> VariationMode:
    variants = set(df.get("context_variant", pd.Series(dtype=object)).dropna().astype(str))
    if {"baseline", "anchored"} & variants:
        return VariationMode.ANCHOR
    if {"frame_A", "frame_B"} & variants:
        return VariationMode.FRAMING
    if any(v.startswith("order_") for v in variants):
        return VariationMode.ORDER
    if any(v.startswith("persona_") for v in variants):
        return VariationMode.PERSONA
    return VariationMode.OCCASION


__all__ = ["ModelCheck", "check_model", "load_report"]
