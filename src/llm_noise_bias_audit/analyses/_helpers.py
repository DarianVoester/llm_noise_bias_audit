"""Shared helpers for the built-in analyses."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def plotting():
    """Return ``(plotly.express, plotly.graph_objects)`` or ``(None, None)``.

    Plotly is only installed with the ``[ui]`` extra. Without it the analyses still
    return all numbers and tables, just no figures.
    """
    try:
        import plotly.express as px
        import plotly.graph_objects as go
    except ImportError:  # pragma: no cover - depends on the installed extras
        return None, None
    return px, go

def clean_numeric(df_results):
    """Rows that parsed successfully and have a numeric value."""
    d = df_results[df_results["parse_success"] == True].copy()
    d = d[pd.to_numeric(d["parsed_value_num"], errors="coerce").notna()]
    d["x"] = d["parsed_value_num"].astype(float)
    return d


def scale_span(df_results):
    """Width of the answer scale (e.g. 100 for percentages) or None if unbounded."""
    if "scale_min" not in df_results.columns or "scale_max" not in df_results.columns:
        return None
    lo = pd.to_numeric(df_results["scale_min"], errors="coerce").dropna()
    hi = pd.to_numeric(df_results["scale_max"], errors="coerce").dropna()
    if lo.empty or hi.empty:
        return None
    span = float(hi.iloc[0]) - float(lo.iloc[0])
    return span if span > 0 else None


def bootstrap_ci(values, stat, n_boot=1000, seed=12345):
    """95% percentile bootstrap confidence interval of stat(values)."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 3:
        return (None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = np.array([stat(values[i]) for i in idx])
    boots = boots[~np.isnan(boots)]
    if len(boots) == 0:
        return (None, None)
    return (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def parse_warnings(df_results, group_col="context_variant", gap=0.10):
    """Warn about failed parses, esp. if failure rates differ between groups."""
    out = []
    total = len(df_results)
    if total == 0:
        return ["No rows to analyse."]
    fail = 1.0 - float(df_results["parse_success"].mean())
    if fail > 0:
        out.append(f"{fail:.0%} of responses could not be parsed and were excluded.")
    if group_col in df_results.columns:
        rates = df_results.groupby(["model", group_col])["parse_success"].mean()
        for model in rates.index.get_level_values(0).unique():
            r = rates.loc[model]
            if len(r) > 1 and (r.max() - r.min()) > gap:
                out.append(f"{model}: parse success differs by {r.max() - r.min():.0%} between "
                           f"{group_col} groups - excluded rows may bias the comparison.")
    return out


def fmt(x, digits=3):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), digits)
