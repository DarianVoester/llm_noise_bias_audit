"""Mean pairwise distance and RMS noise (no ground truth needed).

Part of the built-in analyses. Plain Python, executed in-process (no sandbox needed:
only code shipped with this package runs here).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from llm_noise_bias_audit.analyses._helpers import (
    bootstrap_ci,
    clean_numeric,
    fmt,
    parse_warnings,
    plotting,
    scale_span,
)


def mean_pairwise_distance(values):
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    if n < 2:
        return float("nan")
    # O(n log n) formula for the mean absolute difference over all pairs
    i = np.arange(1, n + 1)
    return float(2.0 * np.sum((2 * i - n - 1) * v) / (n * (n - 1)))


def evaluate(df_results, ground_truth=None):
    """Intra-model disagreement (same case, same model) and inter-model disagreement."""
    d = clean_numeric(df_results)
    warnings = parse_warnings(df_results)
    span = scale_span(df_results)
    if d.empty:
        return {"summary_metrics": {"error": "No valid numeric answers."}, "warnings": warnings}

    rows = []
    for model, dm in d.groupby("model"):
        mpds, sds = [], []
        for _, dc in dm.groupby("case_id"):
            if len(dc) >= 2:
                mpds.append(mean_pairwise_distance(dc["x"]))
                sds.append(float(np.std(dc["x"], ddof=1)))
        mpd = float(np.mean(mpds)) if mpds else float("nan")
        rms = float(np.sqrt(np.mean(np.square(sds)))) if sds else float("nan")
        resid = (dm["x"] - dm.groupby("case_id")["x"].transform("mean")).to_numpy()
        lo, hi = bootstrap_ci(resid, lambda v: float(np.sqrt(np.mean(v ** 2))))
        rows.append({
            "model": model, "n": int(len(dm)),
            "mean_pairwise_distance": fmt(mpd), "rms_noise_sd": fmt(rms),
            "rms_noise_ci95": f"[{fmt(lo)}, {fmt(hi)}]" if lo is not None else "n/a",
            "rms_noise_pct_of_scale": fmt(100 * rms / span, 1) if span else None,
        })
    table = pd.DataFrame(rows).sort_values("rms_noise_sd")

    # inter-model: distance between model means for the same case
    means = d.groupby(["case_id", "model"])["x"].mean().unstack()
    inter = []
    for _, row in means.iterrows():
        vals = row.dropna().to_numpy()
        if len(vals) >= 2:
            inter.append(mean_pairwise_distance(vals))
    inter_mpd = float(np.mean(inter)) if inter else float("nan")
    intra_mpd = float(pd.to_numeric(table["mean_pairwise_distance"]).mean())

    figures = []
    px, _ = plotting()
    if px is not None:
        figures = [px.box(d, x="model", y="x",
                          color="case_id" if d["case_id"].nunique() > 1 else None,
                          points="all", title="Answer distribution per model (each dot = one answer)",
                          labels={"x": "answer"})]
    measured = table.dropna(subset=["rms_noise_sd"])
    ranked = measured if not measured.empty else table
    summary = {
        "intra_model_mpd": fmt(intra_mpd),
        "inter_model_mpd": fmt(inter_mpd) if inter else "needs ≥ 2 models",
        "most_stable_model": ranked.iloc[0]["model"],
        "least_stable_model": ranked.iloc[-1]["model"],
    }
    if span:
        pct_vals = pd.to_numeric(table["rms_noise_pct_of_scale"], errors="coerce").dropna()
        summary["worst_rms_noise_pct_of_scale"] = (
            fmt(float(pct_vals.max()), 1) if not pct_vals.empty else None
        )
    if math.isnan(intra_mpd):
        interp = ["At least 2 valid answers per model and case are needed to measure "
                  "intra-model noise."]
    else:
        interp = [f"Two random answers of the same model differ on average by "
                  f"{fmt(intra_mpd, 2)} units (intra-model noise)."]
    if inter:
        interp.append(f"The average answers of two different models differ by {fmt(inter_mpd, 2)} "
                      "units (inter-model disagreement).")
    return {"summary_metrics": summary, "per_model_table": table, "figures": figures,
            "warnings": warnings, "interpretation": interp}
