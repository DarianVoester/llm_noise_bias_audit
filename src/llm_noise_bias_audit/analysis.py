"""Run one of the built-in analyses on the results of an audit.

Example::

    from llm_noise_bias_audit import run_analysis

    result = run_analysis("mpd_rms_noise", df_results)
    print(result.summary_metrics)
    result.tables["per_model_table"]

The analyses are ordinary Python functions shipped with this package. You can also apply
your own function to ``df_results``: it is a normal :class:`pandas.DataFrame`.
"""

from __future__ import annotations

import math
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from llm_noise_bias_audit.presets import PRESETS_BY_ID, Preset
from llm_noise_bias_audit.schemas import decode_value


@dataclass
class AnalysisResult:
    """Outcome of :func:`run_analysis`.

    ``figures`` holds Plotly figures and stays empty when Plotly is not installed
    (it comes with the ``[ui]`` extra).
    """

    ok: bool
    summary_metrics: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: list[Any] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    interpretation: list[str] = field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0


def with_decoded_values(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``parsed_value`` column (float, str or list) decoded from the stored answer."""
    if "parsed_value_num" not in df.columns:
        return df
    out = df.copy()
    nums = out["parsed_value_num"].tolist()
    jsons = out["parsed_value_json"].tolist() if "parsed_value_json" in out.columns \
        else [None] * len(out)
    out["parsed_value"] = [decode_value(n, j) for n, j in zip(nums, jsons, strict=True)]
    return out


def _plain(value: Any) -> Any:
    """numpy scalars and NaN to plain Python values, so results print and serialise cleanly."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) else f
    return value


def _table(obj: Any) -> pd.DataFrame | None:
    if isinstance(obj, pd.DataFrame):
        return obj.reset_index(drop=True)
    if isinstance(obj, pd.Series):
        return obj.to_frame().reset_index()
    return None


def _result_from(raw: dict[str, Any]) -> AnalysisResult:
    res = AnalysisResult(ok=True)
    summary = raw.get("summary_metrics", {})
    res.summary_metrics = _plain(summary) if isinstance(summary, dict) else {"value": summary}
    tables = dict(raw.get("tables") or {})
    if "per_model_table" in raw:
        tables = {"per_model_table": raw["per_model_table"], **tables}
    for name, obj in tables.items():
        table = _table(obj)
        if table is not None:
            res.tables[str(name)] = table
    figures = raw.get("figures") or []
    res.figures = list(figures.values()) if isinstance(figures, dict) else list(figures)
    for key in ("warnings", "interpretation"):
        val = raw.get(key, [])
        items = [val] if isinstance(val, str) else val if isinstance(val, list) else []
        setattr(res, key, [str(x) for x in items])
    return res


def run_analysis(preset: str | Preset, df_results: pd.DataFrame,
                 ground_truth: float | None = None) -> AnalysisResult:
    """Run a built-in analysis on the result table of :func:`run_audit_sync`.

    ``preset`` is a preset id (see ``PRESETS_BY_ID``) or a :class:`Preset`.
    ``ground_truth`` is the correct answer, needed by ``mse_decomposition`` unless the
    case file has a ``ground_truth`` column. Errors inside the analysis are returned as
    ``AnalysisResult(ok=False, error=...)`` instead of being raised.
    """
    p = PRESETS_BY_ID[preset] if isinstance(preset, str) else preset
    start = time.perf_counter()
    try:
        raw = p.evaluate(with_decoded_values(df_results), ground_truth)
        if not isinstance(raw, dict):
            raise TypeError(f"analysis returned {type(raw).__name__}, expected dict")
        res = _result_from(raw)
    except Exception as exc:  # report, do not crash the caller (e.g. the app)
        res = AnalysisResult(ok=False, error=f"{type(exc).__name__}: {exc}\n"
                                             + traceback.format_exc(limit=2))
    res.duration_ms = (time.perf_counter() - start) * 1000
    return res
