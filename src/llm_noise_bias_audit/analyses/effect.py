"""Anchoring and framing effect size.

Part of the built-in analyses. Plain Python, executed in-process (no sandbox needed:
only code shipped with this package runs here).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from llm_noise_bias_audit.analyses._helpers import (
    fmt,
    parse_warnings,
    plotting,
)


def pick_groups(variants):
    v = set(variants)
    for a, b in (("baseline", "anchored"), ("frame_A", "frame_B")):
        if a in v and b in v:
            return a, b
    vs = sorted(v)
    return (vs[0], vs[1]) if len(vs) >= 2 else (None, None)


def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled = math.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(b) - np.mean(a)) / pooled) if pooled > 0 else float("nan")


def compare_numeric(a, b):
    if len(a) < 2 or len(b) < 2:
        return {"test": "Mann-Whitney U", "note": "fewer than 2 valid answers per group"}
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"test": "Mann-Whitney U", "statistic": fmt(u.statistic), "p_value": fmt(u.pvalue, 4),
            "mean_a": fmt(np.mean(a)), "mean_b": fmt(np.mean(b)),
            "shift": fmt(np.mean(b) - np.mean(a)), "effect": "Cohen's d",
            "effect_size": fmt(cohens_d(a, b))}


def compare_boolean(a, b):
    if len(a) == 0 or len(b) == 0:
        return {"test": "Fisher exact", "note": "fewer than 1 valid answer per group"}
    a1, b1 = int(np.sum(a)), int(np.sum(b))
    _, p = stats.fisher_exact([[a1, len(a) - a1], [b1, len(b) - b1]])
    ra = a1 / len(a)
    rb = b1 / len(b)
    return {"test": "Fisher exact", "p_value": fmt(p, 4), "mean_a": fmt(ra), "mean_b": fmt(rb),
            "shift": fmt(rb - ra), "effect": "risk difference", "effect_size": fmt(rb - ra)}


def compare_categorical(g):
    table = pd.crosstab(g["context_variant"], g["parsed_value_json"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {"test": "chi-square", "note": "all answers identical - no effect measurable",
                "p_value": 1.0, "effect": "Cramér's V", "effect_size": 0.0}
    chi2, p, _, _ = stats.chi2_contingency(table)
    n = float(table.to_numpy().sum())
    v = math.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"test": "chi-square", "statistic": fmt(chi2), "p_value": fmt(p, 4),
            "effect": "Cramér's V", "effect_size": fmt(v)}


def evaluate(df_results, ground_truth=None):
    """Group A vs. group B per model."""
    warnings = parse_warnings(df_results)
    ok = df_results[df_results["parse_success"] == True].copy()
    if ok.empty:
        return {"summary_metrics": {"error": "No valid answers."}, "warnings": warnings}
    group_a, group_b = pick_groups(ok["context_variant"].unique())
    if group_a is None:
        return {"summary_metrics": {"error": "Needs two groups of answers. In tab 1, "
                                             "let an irrelevant number (anchoring) or the "
                                             "wording (framing) change between repetitions."},
                "warnings": warnings}
    schema = str(ok["schema_type"].iloc[0]) if "schema_type" in ok.columns else "float"
    rows = []
    for model, g in ok.groupby("model"):
        g = g[g["context_variant"].isin([group_a, group_b])]
        a_raw = pd.to_numeric(g[g["context_variant"] == group_a]["parsed_value_num"],
                              errors="coerce").to_numpy(dtype=float)
        b_raw = pd.to_numeric(g[g["context_variant"] == group_b]["parsed_value_num"],
                              errors="coerce").to_numpy(dtype=float)
        a = a_raw[~np.isnan(a_raw)]
        b = b_raw[~np.isnan(b_raw)]
        row = {"model": model, "n_a": int((g["context_variant"] == group_a).sum()),
               "n_b": int((g["context_variant"] == group_b).sum())}
        if schema == "enum":
            row.update(compare_categorical(g))
        elif schema == "boolean":
            row.update(compare_boolean(a, b))
        else:
            row.update(compare_numeric(a, b))
        rows.append(row)
    table = pd.DataFrame(rows)
    p = pd.to_numeric(table["p_value"], errors="coerce") if "p_value" in table.columns \
        else pd.Series(float("nan"), index=table.index)
    table["p_value_bonferroni"] = (p * len(table)).clip(upper=1.0)
    table["significant_5pct"] = table["p_value_bonferroni"] < 0.05
    if (table[["n_a", "n_b"]].min(axis=1) < 10).any():
        warnings.append("Fewer than 10 answers per group - small effects cannot be detected reliably.")

    plot_df = ok[ok["context_variant"].isin([group_a, group_b])]
    figures = []
    px, _ = plotting()
    if px is not None and schema == "enum":
        figures = [px.histogram(plot_df, x="parsed_value_json", color="context_variant",
                                barmode="group", facet_col="model",
                                title=f"Answers by group: {group_a} vs. {group_b}")]
    elif px is not None:
        figures = [px.violin(plot_df, x="model", y="parsed_value_num", color="context_variant",
                             box=True, points="all",
                             title=f"Answers by group: {group_a} vs. {group_b}")]
    eff = pd.to_numeric(table["effect_size"], errors="coerce") if "effect_size" in table.columns \
        else pd.Series(dtype=float)
    n_sig = int(table["significant_5pct"].sum())
    strongest = table.loc[eff.abs().idxmax(), "model"] if eff.notna().any() else None
    return {
        "summary_metrics": {
            "group_a": group_a, "group_b": group_b,
            "models_with_significant_effect": n_sig,
            "strongest_effect_model": strongest,
            "strongest_effect_size": fmt(eff.abs().max()) if eff.notna().any() else None,
        },
        "per_model_table": table,
        "figures": figures,
        "warnings": warnings,
        "interpretation": [
            f"{n_sig} of {len(table)} model(s) show a statistically significant difference "
            f"between '{group_a}' and '{group_b}' (Bonferroni-corrected p < 0.05)."
        ],
    }
