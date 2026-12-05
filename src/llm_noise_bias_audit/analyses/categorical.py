"""Categorical stability: flip rate and Shannon entropy.

Part of the built-in analyses. Plain Python, executed in-process (no sandbox needed:
only code shipped with this package runs here).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from llm_noise_bias_audit.analyses._helpers import (
    bootstrap_ci,
    fmt,
    parse_warnings,
    plotting,
)


def label_of(row):
    v = row["parsed_value"]
    if isinstance(v, list):
        return " > ".join(str(x) for x in v)
    if row.get("schema_type") == "boolean" and v in (0.0, 1.0):
        return "True" if v == 1.0 else "False"
    return str(v)


def evaluate(df_results, ground_truth=None):
    """Mode agreement, flip rate (1 - mode share), pairwise disagreement, normalised entropy."""
    d = df_results[df_results["parse_success"] == True].copy()
    warnings = parse_warnings(df_results)
    if d.empty:
        return {"summary_metrics": {"error": "No valid answers."}, "warnings": warnings}
    d["label"] = [label_of(r) for r in d.to_dict("records")]
    n_categories = max(int(d["label"].nunique()), 2)

    rows = []
    for (model, case), g in d.groupby(["model", "case_id"]):
        counts = g["label"].value_counts()
        c = counts.to_numpy()
        n = int(c.sum())
        p = c / n
        mode_share = float(p.max())
        pairwise = float(1.0 - np.sum(c * (c - 1)) / (n * (n - 1))) if n > 1 else 0.0
        entropy = float(-np.sum(p * np.log(p)))
        rows.append({"model": model, "case_id": case, "n": n, "mode": counts.index[0],
                     "mode_agreement": mode_share, "flip_rate": 1.0 - mode_share,
                     "pairwise_disagreement": pairwise,
                     "entropy_normalized": entropy / math.log(n_categories)})
    per_case = pd.DataFrame(rows)
    table = (per_case.groupby("model")
             .agg(n=("n", "sum"), mode_agreement=("mode_agreement", "mean"),
                  flip_rate=("flip_rate", "mean"),
                  pairwise_disagreement=("pairwise_disagreement", "mean"),
                  entropy_normalized=("entropy_normalized", "mean"))
             .reset_index().round(3).sort_values("flip_rate"))
    cis = []
    for model in table["model"]:
        g = d[d["model"] == model]
        is_mode = (g["label"] == g.groupby("case_id")["label"].transform(
            lambda s: s.value_counts().index[0])).astype(float).to_numpy()
        lo, hi = bootstrap_ci(is_mode, lambda v: float(1 - np.mean(v)))
        cis.append(f"[{fmt(lo)}, {fmt(hi)}]" if lo is not None else "n/a")
    table["flip_rate_ci95"] = cis

    dist = d.groupby(["model", "label"]).size().reset_index(name="count")
    figures = []
    px, _ = plotting()
    if px is not None:
        figures = [px.bar(dist, x="model", y="count", color="label", barmode="stack",
                          title="How often did each model give each answer?")]
    best, worst = table.iloc[0], table.iloc[-1]
    return {
        "summary_metrics": {
            "most_stable_model": best["model"], "lowest_flip_rate": float(best["flip_rate"]),
            "least_stable_model": worst["model"], "highest_flip_rate": float(worst["flip_rate"]),
            "categories_observed": int(d["label"].nunique()),
        },
        "per_model_table": table,
        "tables": {"per_case": per_case.round(3)},
        "figures": figures,
        "warnings": warnings,
        "interpretation": [
            f"{worst['model']} departs from its own most common answer in "
            f"{float(worst['flip_rate']):.0%} of the repetitions."
        ],
    }
