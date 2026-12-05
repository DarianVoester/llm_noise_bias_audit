"""Named bias tests, check_model() and load_report()."""

import pytest

from llm_noise_bias_audit import (
    AuditSetupError,
    ModelCheck,
    anchoring_test,
    audit,
    check_model,
    framing_test,
    load_report,
    order_test,
)
from llm_noise_bias_audit.context_engine import VariationMode
from llm_noise_bias_audit.effects import anchor_sentence
from llm_noise_bias_audit.model_registry import CapabilityReport


def test_anchoring_test_turns_a_number_into_a_sentence():
    r = anchoring_test("Estimate the price of a used car in euros.", anchor=50000,
                       repetitions=10)
    assert r.preset.id == "anchoring_framing_effect" and r.ok
    assert r.variation.mode == VariationMode.ANCHOR
    assert "50000" in r.variation.anchor_text
    assert set(r.results["context_variant"]) == {"baseline", "anchored"}
    assert anchor_sentence(1.5e6).startswith("Before you answer")


def test_anchoring_test_accepts_own_sentence():
    r = anchoring_test("Price in euros?", anchor="My neighbour paid 90000.", repetitions=4,
                       models="mock/steady-sage")
    assert r.variation.anchor_text == "My neighbour paid 90000."


def test_framing_test():
    r = framing_test("Should the hospital use the treatment? Answer yes or no.",
                     "The treatment has a 90 % survival rate.",
                     "The treatment has a 10 % mortality rate.", repetitions=6)
    assert r.preset.id == "anchoring_framing_effect" and r.ok
    assert set(r.results["context_variant"]) == {"frame_A", "frame_B"}


def test_order_test():
    r = order_test("Rank the candidates.", ["Anna: 10 years experience.",
                                            "Ben: top degree.", "Cleo: great references."],
                   options=["Anna", "Ben", "Cleo"], repetitions=6)
    assert r.preset.id == "ranking_stability" and r.ok
    assert r.results["context_variant"].str.startswith("order_").all()
    with pytest.raises(AuditSetupError, match="two facts"):
        order_test("Rank.", ["only one"])


def test_bias_tests_refuse_a_second_variation():
    with pytest.raises(AuditSetupError, match="sets the variation itself"):
        anchoring_test("x?", anchor=5, framing=("a", "b"))
    with pytest.raises(AuditSetupError, match="sets the variation itself"):
        framing_test("x?", "a", "b", personas=["p"])


def test_check_model_practice_and_endpoint(monkeypatch):
    ok = check_model("mock/steady-sage")
    assert isinstance(ok, ModelCheck) and ok.ok and "Practice model" in str(ok)
    with pytest.raises(AuditSetupError, match="one model"):
        check_model("practice")

    async def fake_probe(spec, **kwargs):
        assert kwargs["api_keys"] == {"openai": "sk-test"}
        return CapabilityReport(completion_ok=False, messages=["Connection refused"])

    monkeypatch.setattr("llm_noise_bias_audit.tools.probe", fake_probe)
    bad = check_model("openai/gpt-4o-mini", api_keys={"openai": "sk-test"})
    assert not bad.ok and "did not answer" in str(bad) and "Connection refused" in str(bad)


@pytest.mark.parametrize("suffix", [".xlsx", ".csv"])
def test_load_report_round_trip(tmp_path, suffix):
    original = anchoring_test("Price of a used car in euros?", anchor=50000, repetitions=8)
    path = original.save(tmp_path / f"run{suffix}")
    loaded = load_report(path)
    assert loaded.preset.id == original.preset.id
    assert loaded.variation.mode == VariationMode.ANCHOR
    assert loaded.analysis.summary_metrics == original.analysis.summary_metrics
    assert len(loaded.results) == len(original.results) and loaded.repetitions == 8
    assert "In short:" in str(loaded)


def test_load_report_csv_picks_the_same_analysis_and_can_switch(tmp_path):
    original = audit("Is this email spam?", repetitions=5)
    loaded = load_report(original.save(tmp_path / "spam.csv"))
    assert loaded.preset.id == "categorical_stability"
    assert load_report(tmp_path / "spam.csv", analysis="mpd_rms_noise").preset.id == \
        "mpd_rms_noise"


def test_load_report_rejects_other_files(tmp_path):
    with pytest.raises(AuditSetupError, match=".xlsx or .csv"):
        load_report(tmp_path / "notes.txt")
