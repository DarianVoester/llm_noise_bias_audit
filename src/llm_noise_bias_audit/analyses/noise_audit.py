"""Noise audit: level, stable pattern and occasion noise.

Part of the built-in analyses. Plain Python, executed in-process (no sandbox needed:
only code shipped with this package runs here).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import pandas as pd

from llm_noise_bias_audit.analyses._helpers import (
    clean_numeric,
    fmt,
    parse_warnings,
    plotting,
)

# With fewer judges, level noise rests on too few degrees of freedom: the relative standard
# error of a variance estimate from J judges is about sqrt(2 / (J - 1)), i.e. 100 % for 3.
FEW_JUDGES = 5


class VarianceComponents(NamedTuple):
    """Estimated variances. ``level`` and ``pattern`` can be negative (not yet set to 0)."""

    level: float
    pattern: float
    occasion: float
    occasion_measurable: bool


def variance_components(means, variances, sizes) -> VarianceComponents:
    """Method-of-moments estimates for the two-way random-effects model with replicates.

    Model, with the judges and cases seen as samples of possible judges and cases::

        x_jck = mu + t_c + l_j + p_jc + e_jck
        level l_j ~ (0, L²),  stable pattern p_jc ~ (0, P²),  occasion e_jck ~ (0, O_j²)

    Each judge may have its own occasion noise O_j. ``means``, ``variances`` and ``sizes``
    are J x C arrays over a complete judge x case grid: mean, sample variance (ddof=1; NaN
    for a cell with one answer) and number of answers n_jc of every cell.

    With r_jc the cell means minus judge means minus case means plus the grand mean, and
    s_jc = O_j² / n_jc the sampling variance of a cell mean:

        E[ sum(r_jc²) / ((J-1)(C-1)) ]          = P² + mean(s_jc)
        E[ sample variance of the judge means ] = L² + (P² + mean(s_jc)) / C
        E[ sample variance within cell jc ]     = O_j²

    Solving for L², P² and O² (O² = mean of O_j²) gives unbiased estimates, also when the
    cells hold different numbers of answers. A cell with a single answer has no variance of
    its own; it gets the average variance of its judge's other cells (or of all cells if
    that judge never answered a case twice).
    """
    means = np.asarray(means, dtype=float)
    variances = np.asarray(variances, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    J, C = means.shape
    if J < 2 or C < 2:
        raise ValueError(f"Needs at least 2 judges and 2 cases, got {J} x {C}.")

    judge_means = means.mean(axis=1)
    resid = means - judge_means[:, None] - means.mean(axis=0)[None, :] + means.mean()
    interaction = float(np.sum(resid ** 2)) / ((J - 1) * (C - 1))

    measured = ~np.isnan(variances)
    if measured.any():
        per_judge = measured.sum(axis=1)
        judge_sum = np.where(measured, variances, 0.0).sum(axis=1)
        overall = float(variances[measured].mean())
        judge_var = np.where(per_judge > 0, judge_sum / np.maximum(per_judge, 1), overall)
        cell_var = np.where(measured, variances, judge_var[:, None])
        occasion = float(cell_var.mean())
        sampling = float(np.mean(cell_var / sizes))
    else:  # one answer per cell: occasion noise stays inside the interaction
        occasion = sampling = 0.0

    pattern = interaction - sampling
    level = float(np.var(judge_means, ddof=1)) - interaction / C
    return VarianceComponents(level, pattern, occasion, bool(measured.any()))


def evaluate(df_results, ground_truth=None):
    """Noise audit over judges x cases with several answers per cell.

    judge = model (or model + persona when persona jitter was used)
    System noise² = Level noise² + Stable pattern noise² + Occasion noise²

    The parts are unbiased estimates for judges and cases like these (see
    variance_components), not just a description of the answers at hand. An estimate
    below zero is shown as 0.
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
    C = grid.shape[1]
    if C < 2:
        return {"summary_metrics": {
            "error": f"Only {C} case(s) have a valid answer from every judge, but the noise "
                     "audit needs at least 2. Check the failed answers or add cases."},
            "warnings": warnings}

    def cell_stat(column):
        table = cell.pivot(index="judge", columns="case_id", values=column)
        return table.loc[grid.index, grid.columns].to_numpy(dtype=float)

    est = variance_components(grid.to_numpy(dtype=float), cell_stat("var"), cell_stat("size"))
    level_var = max(0.0, est.level)
    stable_pattern_var = max(0.0, est.pattern)
    occasion_var = est.occasion
    system_var = level_var + stable_pattern_var + occasion_var

    if J < FEW_JUDGES:
        warnings.append(f"Only {J} judges: level noise rests on {J - 1} degree"
                        f"{'' if J == 2 else 's'} of freedom and is very uncertain. More "
                        "models (or personas) make it more reliable.")
    if not est.occasion_measurable:
        warnings.append("Every judge × case cell has a single answer, so occasion noise cannot "
                        "be measured and is counted as stable pattern noise. Ask each question "
                        "at least twice per model.")
    rounding = 1e-9 * max(1.0, system_var)  # an exact 0 may come out as -1e-15
    for name, raw in (("Level noise", est.level), ("Stable pattern noise", est.pattern)):
        if raw < -rounding:
            warnings.append(f"{name} was estimated below zero and is shown as 0: with this "
                            "data it cannot be told apart from zero.")

    grand = float(grid.to_numpy().mean())
    judge_means = grid.mean(axis=1)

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
            "judges": int(J), "cases": int(C),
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
