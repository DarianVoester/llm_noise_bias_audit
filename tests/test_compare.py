"""estimate, compare_models, assert_stable and compare_runs."""

import pytest

from llm_noise_bias_audit import (
    AuditSetupError,
    StabilityError,
    assert_stable,
    audit,
    compare_models,
    compare_runs,
    estimate,
)

QUESTION = "How likely is it that it rains in Berlin tomorrow? Answer in %."


def test_estimate_sends_nothing_and_reports_limits():
    est = estimate("Is this email spam?", models=["openai/gpt-4o-mini"], repetitions=20)
    assert est.requests == 20 and est.cost_usd > 0 and est.within_limits
    assert "nothing was sent" in str(est) and "Yes or no" in str(est)
    big = estimate(QUESTION, models="openai/gpt-4o", repetitions=300)
    assert not big.within_limits and "max_requests" in str(big)
    assert estimate(QUESTION).cost_usd == 0  # practice models are free


def test_compare_models_ranks_best_first():
    cmp = compare_models(QUESTION, repetitions=20)
    assert list(cmp.ranking["rank"]) == [1, 2, 3]
    assert cmp.best == "mock/steady-sage" and cmp.worst == "mock/noisy-novice"
    assert cmp.ranking["score"].is_monotonic_increasing
    assert "Best: mock/steady-sage" in str(cmp)


def test_compare_models_uses_the_fitting_measure():
    assert "RMSE" in compare_models("Price in euros?", truth=15000).measure
    assert compare_models("Is this spam?").measure == "flip rate"
    assert "effect" in compare_models("Price in euros?", repetitions=20,
                                      anchor="Someone said 50000.").measure
    with pytest.raises(AuditSetupError, match="two models"):
        compare_models(QUESTION, models="mock/steady-sage")


def test_assert_stable_passes_and_fails_with_a_clear_message():
    report = assert_stable("Rate it from 1 to 5.", models="mock/steady-sage")
    assert report.ok
    with pytest.raises(StabilityError, match="noisy-novice"):
        assert_stable(QUESTION)
    with pytest.raises(StabilityError, match="flip rate"):
        assert_stable("Is this spam?", max_flip_rate=0.0)
    assert assert_stable(QUESTION, models="mock/steady-sage", max_noise=50.0).ok
    with pytest.raises(AuditSetupError, match="max_noise"):
        assert_stable("How many apples?")  # open numbers need an explicit limit
    assert issubclass(StabilityError, AssertionError)  # pytest shows it as a failed assert


def test_compare_runs_before_and_after():
    before = audit(QUESTION, models=["mock/noisy-novice", "mock/steady-sage"], repetitions=20)
    after = audit(QUESTION, models=["mock/steady-sage"], repetitions=20)
    cmp = compare_runs(before, after)
    assert cmp.improved and cmp.change < 0
    rows = dict(zip(cmp.table["model"], cmp.table["verdict"], strict=True))
    assert rows == {"mock/noisy-novice": "only in before", "mock/steady-sage": "unchanged"}
    text = str(cmp)
    assert "Overall: better" in text and "different models" in text


def test_compare_runs_aligns_the_analysis():
    before = audit("Is this spam?", repetitions=20)
    after = before.reanalyse("mpd_rms_noise")
    cmp = compare_runs(before, after)
    assert cmp.measure == "flip rate" and abs(cmp.change) < 1e-12
    assert "unchanged" in str(cmp)
