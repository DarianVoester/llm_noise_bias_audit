"""Ranking stability: Kendall's tau distance and Kendall's W.

Part of the built-in analyses. Plain Python, executed in-process (no sandbox needed:
only code shipped with this package runs here).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from llm_noise_bias_audit.analyses._helpers import (
    fmt,
    parse_warnings,
    plotting,
)


def kendall_tau_distance(r1, r2):
    """Normalised Kendall tau distance: share of item pairs ordered differently (0..1)."""
    pos = {item: i for i, item in enumerate(r2)}
    seq = [pos[item] for item in r1]
    n = len(seq)
    if n < 2:
        return 0.0
    discordant = sum(1 for i in range(n) for j in range(i + 1, n) if seq[i] > seq[j])
    return discordant / (n * (n - 1) / 2)


def kendalls_w(rankings):
    """Kendall's coefficient of concordance W (0 = no agreement, 1 = identical rankings)."""
    m = len(rankings)
    items = sorted(rankings[0])
    n = len(items)
    if m < 2 or n < 2:
        return float("nan")
    rank_sums = np.zeros(n)
    for r in rankings:
        pos = {item: i + 1 for i, item in enumerate(r)}
        rank_sums += np.array([pos[it] for it in items])
    s = float(np.sum((rank_sums - rank_sums.mean()) ** 2))
    return 12.0 * s / (m ** 2 * (n ** 3 - n))


def evaluate(df_results, ground_truth=None):
    """Mean pairwise normalised Kendall tau distance and Kendall's W per model."""
    warnings = parse_warnings(df_results)
    d = df_results[df_results["parse_success"] == True].copy()
    d = d[[isinstance(v, list) and len(v) > 0 for v in d["parsed_value"]]]
    if d.empty:
        return {"summary_metrics": {"error": "No valid rankings. Choose the 'Ranking' output "
                                             "format in Tab 1."}, "warnings": warnings}
    rows, first_rows = [], []
    for model, dm in d.groupby("model"):
        dists, ws = [], []
        for _, dc in dm.groupby("case_id"):
            ranks = list(dc["parsed_value"])
            for i in range(len(ranks)):
                for j in range(i + 1, len(ranks)):
                    dists.append(kendall_tau_distance(ranks[i], ranks[j]))
            ws.append(kendalls_w(ranks))
        all_ranks = list(dm["parsed_value"])
        modal = pd.Series([" > ".join(r) for r in all_ranks]).value_counts()
        ws_valid = [w for w in ws if not math.isnan(w)]
        rows.append({
            "model": model, "n": int(len(dm)),
            "mean_kendall_tau_distance": fmt(float(np.mean(dists)) if dists else float("nan")),
            "kendalls_w": fmt(float(np.mean(ws_valid)) if ws_valid else float("nan")),
            "identical_to_modal_ranking": fmt(float(modal.iloc[0]) / len(all_ranks)),
            "modal_ranking": modal.index[0],
        })
        firsts = pd.Series([r[0] for r in all_ranks]).value_counts(normalize=True)
        for item, share in firsts.items():
            first_rows.append({"model": model, "item_ranked_first": item, "share": float(share)})
    table = pd.DataFrame(rows).sort_values("mean_kendall_tau_distance")
    figures = []
    px, _ = plotting()
    if px is not None:
        figures = [px.bar(pd.DataFrame(first_rows), x="model", y="share",
                          color="item_ranked_first", barmode="stack",
                          title="Which item was ranked first? (share of repetitions)")]
    measured = table.dropna(subset=["mean_kendall_tau_distance"])
    ranked = measured if not measured.empty else table
    best, worst = ranked.iloc[0], ranked.iloc[-1]
    if d["context_variant"].astype(str).str.startswith("order_").any():
        warnings.append("Order permutation detected - compare which item is ranked first with "
                        "the chunk shown first (variant name, e.g. order_BAC) to spot primacy.")
    worst_dist = worst["mean_kendall_tau_distance"]
    if worst_dist is None or (isinstance(worst_dist, float) and math.isnan(worst_dist)):
        interp = ["At least 2 valid rankings per model and case are needed to measure "
                  "ranking stability."]
    else:
        interp = [
            f"For {worst['model']}, two random repetitions order "
            f"{float(worst_dist):.0%} of all item pairs differently."
        ]
    return {
        "summary_metrics": {
            "most_stable_model": best["model"],
            "least_stable_model": worst["model"],
            "worst_mean_tau_distance": worst["mean_kendall_tau_distance"],
            "worst_kendalls_w": worst["kendalls_w"],
        },
        "per_model_table": table,
        "figures": figures,
        "warnings": warnings,
        "interpretation": interp,
    }
