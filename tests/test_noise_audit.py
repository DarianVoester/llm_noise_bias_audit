"""Noise audit: the variance components are unbiased estimates (checked against known truth)."""

import math

import numpy as np
import pandas as pd
import pytest

from llm_noise_bias_audit import audit
from llm_noise_bias_audit.analyses import noise_audit
from llm_noise_bias_audit.analyses.noise_audit import variance_components
from llm_noise_bias_audit.quick import resolve_analysis
from llm_noise_bias_audit.report_html import to_html


def simulate_answers(rng, sizes, L, P, occasion_sd):
    """x_jck = truth_c + l_j + p_jc + e_jck with e_jck ~ N(0, O_j²); sizes[j, c] answers per cell.

    Returns the answers as a J x C x max(n) array and a mask of the answers that exist.
    """
    J, C = sizes.shape
    n_max = int(sizes.max())
    used = np.arange(n_max)[None, None, :] < sizes[:, :, None]
    x = (rng.uniform(30, 70, C)[None, :, None] + rng.normal(0, L, J)[:, None, None]
         + rng.normal(0, P, (J, C))[:, :, None]
         + rng.normal(0, 1, (J, C, n_max)) * np.asarray(occasion_sd, dtype=float)[:, None, None])
    return x, used


def simulate_cells(rng, sizes, L, P, occasion_sd):
    """Cell means and variances (NaN for a single answer) of simulated answers."""
    x, used = simulate_answers(rng, sizes, L, P, occasion_sd)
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


# --- Regression: the whole evaluate() on simulated answers with known components ----------

UNEQUAL_SIZES = np.array([[10] * 15,
                          [10, 9, 10, 8, 10, 10, 7, 10, 9, 10, 10, 6, 10, 10, 9],
                          [5, 3, 6, 1, 4, 6, 2, 5, 3, 6, 4, 1, 5, 6, 3]])


def answers_table(x, used):
    """Simulated answers as the results table that a real run produces."""
    J, C, _ = x.shape
    j, c, _ = np.nonzero(used)
    return pd.DataFrame({"model": np.array([f"m{i}" for i in range(J)])[j],
                         "case_id": np.array([f"c{i:02d}" for i in range(C)])[c],
                         "parsed_value_num": x[used], "parse_success": True,
                         "context_variant": "identical"})


@pytest.mark.parametrize(
    ("sizes", "occasion_sd", "truth", "tolerance", "reps"),
    [
        # 3 models x 15 questions x 10 repetitions; 0.1.0 gave about 17.9 / 13.1 / 64
        (np.full((3, 15), 10), [8, 8, 8], (25, 25, 64), (5.0, 1.5, 0.8), 600),
        # 2 models x 10 questions x 10 repetitions; 0.1.0 gave about 14.1 / 7.9 / 64
        (np.full((2, 10), 10), [8, 8], (25, 25, 64), (6.0, 2.0, 1.0), 1000),
        # Failed answers: the noisiest judge has the fewest, two cells hold a single
        # answer. 0.1.0 gave about 18.5 / 18.6 / 71.4
        (UNEQUAL_SIZES, [4, 8, 12], (25, 25, (16 + 64 + 144) / 3), (5.0, 2.5, 2.0), 600),
    ],
    ids=["3x15x10", "2x10x10", "unequal-cells"],
)
def test_evaluate_recovers_known_noise_components(monkeypatch, sizes, occasion_sd, truth,
                                                  tolerance, reps):
    # Level SD 5 and pattern SD 5 (variance 25 each), occasion SD per judge. Averaged over
    # many simulated audits, evaluate() must hit the true variances. It shows a negative
    # estimate as 0, which raises the average a little (at most about 0.7 here, for the
    # level of only 2 judges); the tolerances are about 4.5 standard errors of the average.
    monkeypatch.setattr(noise_audit, "plotting", lambda: (None, None))  # no charts: faster
    rng = np.random.default_rng(2026)
    reported = []
    for _ in range(reps):
        result = noise_audit.evaluate(answers_table(*simulate_answers(rng, sizes, 5, 5, occasion_sd)))
        parts = result["tables"]["decomposition"].set_index("component")["variance"]
        reported.append(parts[["Level noise", "Stable pattern noise", "Occasion noise"]].to_numpy())
    level, pattern, occasion = np.mean(reported, axis=0)
    assert level == pytest.approx(truth[0], abs=tolerance[0])
    assert pattern == pytest.approx(truth[1], abs=tolerance[1])
    assert occasion == pytest.approx(truth[2], abs=tolerance[2])


# --- Names and texts --------------------------------------------------------------------

def test_short_names_tell_spread_and_noise_audit_apart():
    assert resolve_analysis("audit").id == "noise_audit"
    assert resolve_analysis("noise").id == "mpd_rms_noise"  # spread of the answers


def test_html_footer_says_the_noise_audit_estimates():
    questions = ["Chance of rain tomorrow? Answer in %.", "Chance of snow tomorrow? Answer in %.",
                 "Chance of fog tomorrow? Answer in %."]
    audit_page = to_html(audit(questions, analysis="audit", repetitions=3), charts=False)
    assert "estimates level, pattern and occasion noise for judges and questions like these" \
        in audit_page
    assert "not the model in general" not in audit_page
    spread_page = to_html(audit(questions[0], repetitions=3), charts=False)
    assert "not the model in general" in spread_page
