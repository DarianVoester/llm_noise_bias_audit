"""Safety nets and friendly errors of the one-line API."""

import asyncio
import zipfile

import pytest

from llm_noise_bias_audit import (
    AuditSetupError,
    RunParams,
    SchemaConfig,
    SchemaType,
    VariationConfig,
    audit,
    build_windows,
    load_report,
    run_audit,
    set_api_key,
    single_case,
)
from llm_noise_bias_audit.guidance import check_setup
from llm_noise_bias_audit.llm_runner import call_failed_mask, call_failure_summary
from llm_noise_bias_audit.model_spec import ModelSource, ModelSpec
from llm_noise_bias_audit.quick import _plan, resolve_analysis
from llm_noise_bias_audit.ui.launcher import exposure_warning

# --- API keys --------------------------------------------------------------------------


def test_api_keys_never_appear_in_reprs():
    plan = _plan("x in %?", models="openai/gpt-4o-mini",
                 api_keys={"openai": "sk-SECRET-1234567890"})
    assert "SECRET" not in repr(plan)


def test_set_api_key_sets_the_variable_for_this_process_only(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert set_api_key("OpenAI", " sk-test-1234567890 ") == "OPENAI_API_KEY"
    import os
    assert os.environ["OPENAI_API_KEY"] == "sk-test-1234567890"
    out = capsys.readouterr().out
    assert "not saved" in out and "sk-test" not in out


def test_set_api_key_asks_with_hidden_input(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("getpass.getpass", lambda prompt: "sk-ant-abcdefghijk")
    set_api_key("anthropic")
    import os
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-abcdefghijk"


@pytest.mark.parametrize("provider, key, message", [
    ("opnai", "sk-1234567890", "Did you mean 'openai'"),
    ("openai", "", "No key entered"),
    ("openai", "short", "does not look like"),
    ("openai", "sk-123 4567890", "does not look like"),
])
def test_set_api_key_rejects_mistakes(monkeypatch, provider, key, message):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(AuditSetupError, match=message):
        set_api_key(provider, key)
    import os
    assert "OPENAI_API_KEY" not in os.environ


# --- stop after a rejected key ---------------------------------------------------------

def test_requests_stop_after_a_rejected_key():
    model = ModelSpec(id="custom-x", display_name="X", source=ModelSource.CUSTOM,
                      model_route="openai/x", api_base="http://127.0.0.1:8080/v1",
                      max_concurrency=1)
    sent = []

    class Rejected(Exception):
        status_code = 401

    async def reject(**kwargs):
        sent.append(1)
        raise Rejected("HTTP 401: invalid api key")

    windows = build_windows(single_case("x in %?"), VariationConfig(),
                            SchemaConfig(type=SchemaType.PERCENTAGE), n=8, design_seed=1)
    df = asyncio.run(run_audit(windows, [model], SchemaConfig(type=SchemaType.PERCENTAGE),
                               RunParams(), completion_fn=reject))
    assert len(sent) == 2 and call_failed_mask(df).all()  # stops after the second 401
    summary = call_failure_summary(df)
    assert len(summary) == 1 and summary["n"].iloc[0] == 8
    assert summary["not_sent"].iloc[0] == 6


def test_a_single_rejected_call_does_not_stop_the_model():
    model = ModelSpec(id="custom-x", display_name="X", source=ModelSource.CUSTOM,
                      model_route="openai/x", api_base="http://127.0.0.1:8080/v1",
                      max_concurrency=1)
    sent = []

    class Rejected(Exception):
        status_code = 401

    class Reply:
        def __init__(self):
            msg = type("M", (), {"content": '{"value": 50}'})()
            self.choices = [type("C", (), {"message": msg, "finish_reason": "stop"})()]

    async def flaky(**kwargs):
        sent.append(1)
        if len(sent) == 2:
            raise Rejected("HTTP 401: invalid api key")
        return Reply()

    windows = build_windows(single_case("x in %?"), VariationConfig(),
                            SchemaConfig(type=SchemaType.PERCENTAGE), n=6, design_seed=1)
    asyncio.run(run_audit(windows, [model], SchemaConfig(type=SchemaType.PERCENTAGE),
                          RunParams(), completion_fn=flaky))
    assert len(sent) == 6


def test_report_explains_failed_requests(monkeypatch):
    class Rejected(Exception):
        status_code = 401

    async def reject(**kwargs):
        raise Rejected("HTTP 401: invalid api key")

    monkeypatch.setattr("llm_noise_bias_audit.llm_runner._default_completion", reject)
    report = audit("x in %?", models="openai/gpt-4o-mini", repetitions=3,
                   api_keys={"openai": "sk-test-1234567890"}, progress=False)
    text = str(report)
    assert not report.ok
    assert "3 of 3 calls" in text and "API key was rejected" in text
    assert "check_model('openai/gpt-4o-mini')" in text
    assert "sk-test" not in text


# --- friendly input checks -------------------------------------------------------------

def test_flexible_inputs_are_accepted():
    r = audit("Rank the items.", options="a, b, c", repetitions="4", truth=None)
    assert r.answer_format.options == ["a", "b", "c"] and r.repetitions == 4
    assert audit("Price in euros?", truth="12,5", repetitions=3).ground_truth == 12.5
    assert audit("x in %?", analysis="noise", repetitions=3).preset.id == "mpd_rms_noise"
    assert resolve_analysis("Flip").id == "categorical_stability"


@pytest.mark.parametrize("kwargs, message", [
    ({"repetitions": 2.5}, "whole number"),
    ({"repetitions": "many"}, "whole number"),
    ({"truth": "abc"}, "truth must be a number"),
    ({"temperature": 5}, "between 0 and 2"),
    ({"analysis": "mpd_rms_nosie"}, "Did you mean 'mpd_rms_noise'"),
    ({"answer": "percnt"}, "Did you mean 'percent'"),
    ({"models": "gpt-4o-mini"}, "Did you mean 'openai/gpt-4o-mini'"),
    ({"options": ["a", "A"]}, "same entry twice"),
    ({"scale": (1,)}, "two numbers"),
    ({"framing": "only one"}, "two wordings"),
])
def test_mistakes_get_a_helpful_message(kwargs, message):
    with pytest.raises(AuditSetupError, match=message):
        audit("How likely is it? Answer in %.", **kwargs)


def test_missing_question_file_is_reported():
    with pytest.raises(AuditSetupError, match="File not found"):
        audit("my_questions.csv")


def test_unlisted_model_gets_a_warning():
    tips = [t.message for t in _plan("x in %?", models="openai/gpt-4o-mni").tips]
    assert any("Did you mean 'openai/gpt-4o-mini'" in t for t in tips)
    assert any("max_cost_usd cannot protect you" in t for t in tips)


def test_library_advice_does_not_mention_the_app():
    tips = check_setup(schema=SchemaType.PERCENTAGE, mode=VariationConfig().mode,
                       preset_id="mse_decomposition", n_windows=1, temperature=0.7,
                       n_models=0, n_cases=1, has_truth=False, app=False)
    text = " ".join(t.message for t in tips).lower()
    assert "truth=" in text
    assert not any(word in text for word in ("tab ", "sidebar", "slider", "tick"))


# --- files -----------------------------------------------------------------------------

def test_excel_files_are_parsed_without_xml_entity_expansion():
    import openpyxl.xml

    assert openpyxl.xml.DEFUSEDXML  # defusedxml is installed and used by openpyxl


def test_load_report_refuses_broken_or_huge_files(tmp_path, monkeypatch):
    fake = tmp_path / "fake.xlsx"
    fake.write_text("not a zip file")
    with pytest.raises(AuditSetupError, match="not a valid Excel"):
        load_report(fake)

    bomb = tmp_path / "bomb.xlsx"
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/big.xml", "0" * 2_000_000)
    monkeypatch.setattr("llm_noise_bias_audit.tools.MAX_XLSX_UNPACKED_BYTES", 1_000_000)
    with pytest.raises(AuditSetupError, match="unpacks to far more"):
        load_report(bomb)

    monkeypatch.setattr("llm_noise_bias_audit.tools.MAX_REPORT_FILE_BYTES", 10)
    with pytest.raises(AuditSetupError, match="larger than 50 MB"):
        load_report(bomb)


def test_load_report_checks_the_columns(tmp_path):
    other = tmp_path / "other.csv"
    other.write_text("name,age\nAnna,30\n")
    with pytest.raises(AuditSetupError, match="does not look like saved audit answers"):
        load_report(other)
    with pytest.raises(FileNotFoundError, match="File not found"):
        load_report(tmp_path / "missing.xlsx")


# --- app -------------------------------------------------------------------------------

@pytest.mark.parametrize("args, warns", [
    ([], False),
    (["--server.port", "8502"], False),
    (["--server.address", "127.0.0.1"], False),
    (["--server.address=0.0.0.0"], True),
    (["--server.address", "192.168.1.5"], True),
])
def test_launcher_warns_when_the_app_is_exposed(args, warns):
    assert bool(exposure_warning(args)) == warns
