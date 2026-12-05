"""Kahneman MSE decomposition: MSE = Bias² + Noise².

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
)


def evaluate(df_results, ground_truth=None):
    """MSE = Bias^2 + Noise^2 per model (population SD, ddof=0), per case, then averaged."""
    d = clean_numeric(df_results)
    warnings = parse_warnings(df_results)
    # ground truth: per-case column wins, otherwise the global value from the UI
    if "ground_truth" in d.columns and pd.to_numeric(d["ground_truth"], errors="coerce").notna().any():
        d["truth"] = pd.to_numeric(d["ground_truth"], errors="coerce")
    else:
        d["truth"] = ground_truth
    d = d[pd.to_numeric(d["truth"], errors="coerce").notna()]
    if d.empty:
        return {"summary_metrics": {"error": "No ground truth available. Enter one in Tab 1 "
                                             "or add a ground_truth column to your case file."},
                "warnings": warnings}
    d["truth"] = d["truth"].astype(float)

    per_case = (d.groupby(["model", "case_id"])
                .agg(mean=("x", "mean"), noise=("x", lambda v: float(np.std(v, ddof=0))),
                     truth=("truth", "first"), n=("x", "size"))
                .reset_index())
    per_case["bias"] = per_case["mean"] - per_case["truth"]
    per_case["mse"] = per_case["bias"] ** 2 + per_case["noise"] ** 2

    rows = []
    for model, g in per_case.groupby("model"):
        dm = d[d["model"] == model]
        err = (dm["x"] - dm["truth"]).to_numpy()
        bias2 = float(np.mean(g["bias"] ** 2))
        noise2 = float(np.mean(g["noise"] ** 2))
        lo, hi = bootstrap_ci(np.abs(err), lambda v: float(np.sqrt(np.mean(v ** 2))))
        rows.append({
            "model": model, "n": int(len(dm)), "cases": int(len(g)),
            "mean_bias": fmt(float(np.mean(g["bias"]))),
            "bias_sq": fmt(bias2), "noise_sq": fmt(noise2), "mse": fmt(bias2 + noise2),
            "rmse": fmt(math.sqrt(bias2 + noise2)),
            "rmse_ci95": f"[{fmt(lo)}, {fmt(hi)}]" if lo is not None else "n/a",
            "noise_share_of_mse": fmt(noise2 / (bias2 + noise2) if bias2 + noise2 > 0 else 0.0),
        })
    table = pd.DataFrame(rows).sort_values("mse")
    if (table["n"] < 5).any():
        warnings.append("Some models have fewer than 5 valid answers - estimates are very uncertain.")

    figures = []
    px, go = plotting()
    if go is not None:
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Bias²", x=table["model"], y=table["bias_sq"]))
        fig.add_trace(go.Bar(name="Noise²", x=table["model"], y=table["noise_sq"]))
        fig.update_layout(barmode="stack", title="Error decomposition: MSE = Bias² + Noise²",
                          yaxis_title="squared error")
        scatter = px.scatter(table, x="mean_bias", y=table["noise_sq"].pow(0.5), text="model",
                             labels={"mean_bias": "Bias (mean − truth)", "y": "Noise (SD)"},
                             title="Bias vs. noise per model (ideal: bottom center)")
        scatter.add_vline(x=0, line_dash="dash")
        figures = [fig, scatter]

    best = table.iloc[0]
    return {
        "summary_metrics": {
            "best_model": best["model"], "best_rmse": best["rmse"],
            "models": int(len(table)), "cases": int(d["case_id"].nunique()),
            "avg_noise_share": fmt(float(table["noise_share_of_mse"].mean())),
        },
        "per_model_table": table,
        "tables": {"per_case": per_case.round(4)},
        "figures": figures,
        "warnings": warnings,
        "interpretation": [
            f"{best['model']} has the lowest total error (RMSE {best['rmse']}).",
            f"On average {float(table['noise_share_of_mse'].mean()):.0%} of the squared error "
            "is noise (scatter), the rest is bias (systematic skew).",
        ],
    }
