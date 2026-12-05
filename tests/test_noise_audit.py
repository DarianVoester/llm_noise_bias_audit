"""Noise audit: the variance components are unbiased estimates (checked against known truth)."""

import math

import numpy as np
import pandas as pd
import pytest

from llm_noise_bias_audit.analyses import noise_audit
from llm_noise_bias_audit.analyses.noise_audit import variance_components


def simulate_cells(rng, sizes, L, P, occasion_sd):
    """Cell means and variances of x_jck = truth_c + l_j + p_jc + e_jck, e_jck ~ N(0, O_j²)."""
    J, C = sizes.shape
    n_max = int(sizes.max())
    used = np.arange(n_max)[None, None, :] < sizes[:, :, None]
    x = (rng.uniform(30, 70, C)[None, :, None] + rng.normal(0, L, J)[:, None, None]
         + rng.normal(0, P, (J, C))[:, :, None]
         + rng.normal(0, 1, (J, C, n_max)) * np.asarray(occasion_sd, dtype=float)[:, None, None])
    means = np.where(used, x, 0.0).sum(axis=2) / sizes
    squares = np.where(used, (x - means[:, :, None]) ** 2, 0.0).sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        variances = np.where(sizes > 1, squares / (sizes - 1), np.nan)
    return means, variances


def mean_estimates(sizes, L, P, occasion_sd, reps=3000, seed=1):
    """Average (level, pattern, occasion) over many simulated audits, before flooring at 0."""
    rng = np.random.default_rng(seed)
    estimates = [variance_components(*simulate_cells(rng, sizes, L, P, occasion_sd), sizes)[:3]
                 for _ in range(reps)]
    return np.mean(estimates, axis=0)


def test_unbiased_for_the_typical_design():
    # 3 models x 15 questions x 10 repetitions. Version 0.1.0 gave about 18 (level) and 13
    # (pattern) here instead of 25 and 25, because it divided by the wrong degrees of freedom.
    level, pattern, occasion = mean_estimates(np.full((3, 15), 10), L=5, P=5, occasion_sd=[8] * 3)
    assert level == pytest.approx(25, abs=2.5)
    assert pattern == pytest.approx(25, abs=1.0)
    assert occasion == pytest.approx(64, abs=0.5)


def test_unbiased_with_unequal_cells_and_judges():
    # Noisier judges have fewer valid answers, some cells only one; every judge has its own
    # occasion noise. Occasion noise of the system = mean of the judges' variances.
    sizes = np.array([[6, 6, 6, 6, 6, 6, 6, 6],
                      [5, 4, 6, 5, 4, 6, 5, 4],
                      [3, 2, 4, 1, 3, 5, 2, 3],
                      [2, 1, 3, 2, 1, 2, 3, 2]])
    level, pattern, occasion = mean_estimates(sizes, L=5, P=4, occasion_sd=[3, 6, 9, 12])
    assert level == pytest.approx(25, abs=2.5)
    assert pattern == pytest.approx(16, abs=1.5)
    assert occasion == pytest.approx(np.mean([9, 36, 81, 144]), abs=1.5)


def test_needs_two_judges_and_two_cases():
    with pytest.raises(ValueError):
        variance_components(np.zeros((1, 3)), np.zeros((1, 3)), np.full((1, 3), 2))


def answers(model, case, values, parsed=True):
    return [{"model": model, "case_id": case, "parsed_value_num": v, "parse_success": parsed,
             "context_variant": "identical"} for v in values]


def test_ignored_case_does_not_count_and_values_match_hand_calculation():
    df = pd.DataFrame(answers("A", "c1", [10, 12]) + answers("A", "c2", [20, 22])
                      + answers("A", "c3", [0, 100])
                      + answers("B", "c1", [30, 34]) + answers("B", "c2", [40, 44])
                      + answers("B", "c3", [None, None], parsed=False))
    r = noise_audit.evaluate(df)
    m = r["summary_metrics"]
    assert m["cases"] == 2  # c3 has no valid answer from B
    # Occasion: cell variances 2, 2, 8, 8 (c3 with variance 5000 is ignored)
    assert m["occasion_noise_sd"] == pytest.approx(math.sqrt(5), abs=1e-3)
    # Level: judge means 16 and 37, sample variance 220.5; no interaction (B = A + 21)
    assert m["level_noise_sd"] == pytest.approx(math.sqrt(220.5), abs=1e-3)
    # Pattern: interaction 0 minus sampling variance mean(2/2, 2/2, 8/2, 8/2) = -2.5 -> 0
    assert m["stable_pattern_noise_sd"] == 0.0
    assert m["system_noise_sd"] == pytest.approx(math.sqrt(225.5), abs=1e-3)
    text = " ".join(r["warnings"])
    assert "ignored" in text and "below zero" in text and "Only 2 judges" in text


def test_single_answers_put_occasion_noise_into_pattern_noise():
    df = pd.DataFrame(answers("A", "c1", [10]) + answers("A", "c2", [20]) + answers("A", "c3", [30])
                      + answers("B", "c1", [15]) + answers("B", "c2", [22]) + answers("B", "c3", [40]))
    r = noise_audit.evaluate(df)
    m = r["summary_metrics"]
    assert m["occasion_noise_sd"] == 0.0
    # Interaction: residuals ±1/3, ±11/6, ±13/6 -> sum of squares 49/3 over (2-1)(3-1) = 49/6
    assert m["stable_pattern_noise_sd"] == pytest.approx(math.sqrt(49 / 6), abs=1e-3)
    # Level: judge means 20 and 77/3 -> sample variance 289/18, minus (49/6) / 3 = 40/3
    assert m["level_noise_sd"] == pytest.approx(math.sqrt(40 / 3), abs=1e-3)
    assert any("single answer" in w for w in r["warnings"])


def test_evaluate_reports_the_estimated_components():
    rng = np.random.default_rng(3)
    J, C, n = 3, 6, 4
    x = rng.normal(50, 10, (J, C, n)) + rng.normal(0, 5, J)[:, None, None]
    df = pd.DataFrame([{"model": f"m{j}", "case_id": f"c{c}", "parsed_value_num": x[j, c, k],
                        "parse_success": True, "context_variant": "identical"}
                       for j in range(J) for c in range(C) for k in range(n)])
    m = noise_audit.evaluate(df)["summary_metrics"]
    est = variance_components(x.mean(axis=2), x.var(axis=2, ddof=1), np.full((J, C), n))
    assert m["level_noise_sd"] == pytest.approx(math.sqrt(max(0.0, est.level)), abs=1e-3)
    assert m["stable_pattern_noise_sd"] == pytest.approx(math.sqrt(max(0.0, est.pattern)), abs=1e-3)
    assert m["occasion_noise_sd"] == pytest.approx(math.sqrt(est.occasion), abs=1e-3)
