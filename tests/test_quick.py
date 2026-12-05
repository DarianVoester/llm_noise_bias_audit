"""The one-line audit(): format detection, model selection, safety limits, the report."""

import asyncio

import pandas as pd
import pytest

from llm_noise_bias_audit import (
    AuditReport,
    AuditSetupError,
    SchemaType,
    StabilityError,
    assert_stable,
    audit,
    compare_models,
    detect_answer_format,
)
from llm_noise_bias_audit.model_spec import ModelSource


@pytest.mark.parametrize("question, expected", [
    ("How likely is it that it rains tomorrow? Answer in %.", SchemaType.PERCENTAGE),
    ("What is the probability of a recession?", SchemaType.PERCENTAGE),
    ("Is this email spam?", SchemaType.BOOLEAN),
    ("Answer yes or no: should we hire her?", SchemaType.BOOLEAN),
    ("Rate the essay on a scale of 1 to 10.", SchemaType.LIKERT),
    ("How many years in prison would you give?", SchemaType.FLOAT),
])
def test_detect_answer_format(question, expected):
    assert detect_answer_format(question).type == expected


def test_detect_scale_bounds_and_options():
    s = detect_answer_format("Rate it from 0 to 7.")
    assert (s.likert_min, s.likert_max) == (0, 7)
    assert detect_answer_format("Which colour?", options=["red", "blue"]).type == SchemaType.ENUM
    assert detect_answer_format("Rank these.", options=["a", "b"]).type == SchemaType.RANKING


def test_one_line_audit_with_practice_models():
    report = audit("How likely is it that it rains in Berlin tomorrow? Answer in %.")
    assert isinstance(report, AuditReport) and report.ok
    assert len(report.results) == 30 and report.preset.id == "mpd_rms_noise"
    text = str(report)
    assert "In short:" in text and "Percentage" in text and "detected" in text
    assert report.table is not None and len(report.table) == 3


def test_analysis_is_chosen_from_the_setup():
    assert audit("Is this email spam?").preset.id == "categorical_stability"
    assert audit("Price of a used car in euros?", truth=15000).preset.id == "mse_decomposition"
    anchored = audit("Price of a used car in euros?", repetitions=20,
                     anchor="Someone mentioned 50000 yesterday.")
    assert anchored.preset.id == "anchoring_framing_effect"
    assert audit("Rank by importance", options=["a", "b", "c"]).preset.id == "ranking_stability"


def test_explicit_answer_format_and_analysis():
    r = audit("Your guess?", answer="scale", scale=(1, 7), analysis="mpd_rms_noise")
    assert r.answer_format.type == SchemaType.LIKERT and r.answer_format.likert_max == 7
    assert not r.format_detected


def test_several_questions_and_csv(tmp_path):
    r = audit(["Rate A from 1 to 5.", "Rate B from 1 to 5."], models="mock/steady-sage",
              repetitions=5)
    assert r.results["case_id"].nunique() == 2 and len(r.models) == 1
    csv = tmp_path / "cases.csv"
    csv.write_text("case_id,prompt,ground_truth\na,Guess a number in %.,40\n"
                   "b,Guess another number in %.,60\n")
    r = audit(csv, repetitions=5)
    assert r.preset.id == "mse_decomposition" and r.ok


def test_setup_errors_explain_what_to_change(monkeypatch):
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(AuditSetupError, match="OPENAI_API_KEY"):
        audit("x?", models="cloud")
    with pytest.raises(AuditSetupError, match="Unknown answer format"):
        audit("x?", answer="emoji")
    with pytest.raises(AuditSetupError, match="one kind of variation"):
        audit("x?", anchor="50", framing=("a", "b"))
    with pytest.raises(AuditSetupError, match="Unknown model"):
        audit("x?", models="nonsense")
    with pytest.raises(AuditSetupError, match="ground truth|correct answer"):
        audit("Is it spam?", analysis="mse_decomposition")


def test_cost_and_request_limits_protect_real_models():
    real = "openai/gpt-4o-mini"
    with pytest.raises(AuditSetupError, match="max_requests"):
        audit("x in %?", models=real, repetitions=300, api_keys={"openai": "sk-test"})
    with pytest.raises(AuditSetupError, match="max_cost_usd"):
        audit("x in %?", models=real, repetitions=50, api_keys={"openai": "sk-test"},
              max_cost_usd=0.0)
    # practice models are free: no request limit
    assert len(audit("x in %?", repetitions=100).results) == 300


def test_cloud_model_ids_resolve():
    from llm_noise_bias_audit.quick import _resolve_models

    specs = _resolve_models(["openai/gpt-4o-mini", "openrouter/qwen/qwen3-8b", "practice"], {})
    assert [s.source for s in specs[:2]] == [ModelSource.CLOUD, ModelSource.CLOUD]
    assert len(specs) == 5


def test_report_save_and_reanalyse(tmp_path):
    r = audit("Is this spam?", repetitions=5)
    assert r.save(tmp_path / "a.xlsx").stat().st_size > 0
    df = pd.read_csv(r.save(tmp_path / "a.csv"), encoding="utf-8-sig")
    assert len(df) == 15
    with pytest.raises(ValueError):
        r.save(tmp_path / "a.txt")
    other = r.reanalyse("mpd_rms_noise")
    assert other.preset.id == "mpd_rms_noise" and r.preset.id == "categorical_stability"


CLAUDE = "anthropic/claude-haiku-4-5-20251001"
KEY = {"anthropic": "test-key"}


def _fake_provider(monkeypatch, *, fails):
    """Replace the network call: calls for which ``fails(n, model)`` is true get HTTP 401."""
    from llm_noise_bias_audit import providers

    calls = {"n": 0}

    async def fake(**kwargs):
        calls["n"] += 1
        if fails(calls["n"], kwargs["model"]):
            raise providers.ProviderError("HTTP 401: invalid x-api-key", 401)
        msg = providers.Message('{"answer": 40}')
        return providers.ChatResponse([providers.Choice(msg, "end_turn")], kwargs["model"],
                                      providers.Usage(10, 5))

    monkeypatch.setattr(providers, "acompletion", fake)


def test_report_says_why_every_call_failed(monkeypatch):
    _fake_provider(monkeypatch, fails=lambda n, model: True)
    report = audit("How likely is rain? Answer in %.", models=CLAUDE, repetitions=3,
                   api_keys=KEY)
    text = str(report)
    assert not report.ok and "3 of 3 calls" in text
    assert "HTTP 401: invalid x-api-key" in text
    assert "What to do: The API key was rejected." in text
    # follow-up errors would only distract from the real reason
    assert "No valid numeric answers" not in text and "could not be parsed" not in text
    assert "test-key" not in text


def test_report_keeps_the_analysis_when_only_some_calls_failed(monkeypatch):
    _fake_provider(monkeypatch, fails=lambda n, model: n == 1)
    text = str(audit("How likely is rain? Answer in %.", models=CLAUDE, repetitions=5,
                     api_keys=KEY))
    assert "1 of 5 calls" in text and "HTTP 401" in text
    assert "In short:" in text and "Per model:" in text


def test_report_without_failures_has_no_failure_section():
    assert "Failed calls" not in str(audit("How likely is rain? Answer in %.", repetitions=3))


def test_long_failure_lists_are_shortened():
    from llm_noise_bias_audit.quick import failure_lines

    df = pd.DataFrame({"model": ["m"] * 7, "error": [f"HTTP 500: error {i}" for i in range(7)]})
    text = "\n".join(failure_lines(df))
    assert text.count("1 of 7 calls") == 5 and "... and 2 more" in text


def test_compare_models_and_assert_stable_say_why_calls_failed(monkeypatch):
    _fake_provider(monkeypatch, fails=lambda n, model: True)
    with pytest.raises(AuditSetupError, match="HTTP 401") as err:
        compare_models("How likely is rain? Answer in %.", repetitions=2, api_keys=KEY,
                       models=[CLAUDE, "anthropic/another-model"])
    assert "use another analysis" not in str(err.value)
    with pytest.raises(StabilityError, match="HTTP 401"):
        assert_stable("Is this spam?", models=CLAUDE, repetitions=2, api_keys=KEY)


def test_works_inside_a_running_event_loop():
    """Jupyter runs an event loop; audit() must still work there."""
    async def inside_loop():
        return audit("How likely is rain? Answer in %.", repetitions=3)

    assert asyncio.run(inside_loop()).ok
