"""Noise audit: level, stable pattern and occasion noise.

Part of the built-in analyses. Plain Python, executed in-process (no sandbox needed:
only code shipped with this package runs here).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from llm_noise_bias_audit.analyses._helpers import (
    clean_numeric,
    fmt,
    parse_warnings,
    plotting,
)


def evaluate(df_results, ground_truth=None):
    """Two-way decomposition over judges x cases with replicates.

    judge = model (or model + persona when persona jitter was used)
    System noise² = Level noise² + Stable pattern noise² + Occasion noise²
    """
    d = clean_numeric(df_results)
    warnings = parse_warnings(df_results)
    use_persona = "persona" in d.columns and d["persona"].notna().any()
    d["judge"] = d["model"] + (" | " + d["context_variant"].astype(str) if use_persona else "")
    J, C = d["judge"].nunique(), d["case_id"].nunique()
    if J < 2 or C < 2:
        return {"summary_metrics": {
            "error": f"This analysis needs at least 2 judges and 2 cases (found {J} judge(s), "
                     f"{C} case(s)). Upload a case file with several cases in Tab 1 and "
                     "select at least two models (or use persona jitter)."},
            "warnings": warnings}

    cell = d.groupby(["judge", "case_id"])["x"].agg(["mean", "var", "size"]).reset_index()
    grid = cell.pivot(index="judge", columns="case_id", values="mean")
    if grid.isna().any().any():
        warnings.append("Some judge × case cells have no valid answer; those cases are ignored.")
        grid = grid.dropna(axis=1)
    grand = float(grid.values.mean())
    case_means = grid.mean(axis=0)
    judge_means = grid.mean(axis=1)

    level_var = float(np.var(judge_means.to_numpy(), ddof=0))
    resid = grid.to_numpy() - case_means.to_numpy()[None, :] - judge_means.to_numpy()[:, None] + grand
    interaction_var = float(np.mean(resid ** 2))
    occ = cell["var"].dropna()
    occasion_var = float(occ.mean()) if len(occ) else 0.0
    # cell means still contain occasion noise / n; remove that part (floor at 0)
    mean_n = float(cell["size"].mean())
    stable_pattern_var = max(0.0, interaction_var - occasion_var / max(mean_n, 1.0))
    system_var = level_var + stable_pattern_var + occasion_var

    parts = pd.DataFrame({
        "component": ["Level noise", "Stable pattern noise", "Occasion noise"],
        "variance": [level_var, stable_pattern_var, occasion_var],
    })
    parts["sd"] = np.sqrt(parts["variance"])
    parts["share_of_system_noise"] = parts["variance"] / system_var if system_var > 0 else 0.0
    parts = parts.round(4)

    judge_table = pd.DataFrame({
        "judge": list(judge_means.index),
        "mean_answer": judge_means.to_numpy().round(3),
        "level_deviation": (judge_means.to_numpy() - grand).round(3),
    }).sort_values("level_deviation")

    figures = []
    px, _ = plotting()
    if px is not None:
        figures = [
            px.pie(parts, names="component", values="variance",
                   title="Where does the system noise come from?"),
            px.imshow(grid, aspect="auto", color_continuous_scale="RdBu_r",
                      title="Mean answer per judge (rows) and case (columns)"),
        ]
    top = parts.sort_values("variance", ascending=False).iloc[0]
    return {
        "summary_metrics": {
            "system_noise_sd": fmt(math.sqrt(system_var)),
            "level_noise_sd": fmt(math.sqrt(level_var)),
            "stable_pattern_noise_sd": fmt(math.sqrt(stable_pattern_var)),
            "occasion_noise_sd": fmt(math.sqrt(occasion_var)),
            "judges": int(J), "cases": int(grid.shape[1]),
        },
        "per_model_table": judge_table,
        "tables": {"decomposition": parts},
        "figures": figures,
        "warnings": warnings,
        "interpretation": [
            f"The largest source of noise is {str(top['component']).lower()} "
            f"({float(top['share_of_system_noise']):.0%} of the variance)."
        ],
    }
