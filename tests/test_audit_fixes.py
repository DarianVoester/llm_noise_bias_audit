"""Regression tests for functional fixes and security hardenings (Groups 1 & 2)."""

from __future__ import annotations

import asyncio
import warnings
from pathlib import Path

import httpx
import pandas as pd
import pytest

import llm_noise_bias_audit as lib
from llm_noise_bias_audit import AuditSetupError, cli, run_analysis
from llm_noise_bias_audit.model_registry import CustomModelSpec
from llm_noise_bias_audit.providers import MAX_RESPONSE_BYTES, ProviderError, acompletion
from llm_noise_bias_audit.schemas import SchemaConfig, SchemaType, parse_response


def test_enum_and_ranking_options_with_trailing_punctuation_match():
    enum_cfg = SchemaConfig(type=SchemaType.ENUM, options=["Dr.", "Prof."])
    res_e = parse_response('{"answer": "Dr."}', enum_cfg)
    assert res_e.success and res_e.value_json == '"Dr."'

    rank_cfg = SchemaConfig(type=SchemaType.RANKING, options=["A, Inc.", "B Corp"])
    res_r = parse_response('{"answer": ["A, Inc.", "B Corp"]}', rank_cfg)
    assert res_r.success


@pytest.mark.parametrize("stype", [SchemaType.PERCENTAGE, SchemaType.FLOAT, SchemaType.LIKERT])
def test_numeric_schemas_reject_json_booleans(stype):
    cfg = SchemaConfig(type=stype)
    assert not parse_response('{"answer": true}', cfg).success
    assert not parse_response('{"answer": false}', cfg).success


def test_mpd_without_scale_columns_and_single_answer():
    df_two = pd.DataFrame([
        {"model": "m1", "case_id": "c1", "context_variant": "identical",
         "parse_success": True, "parsed_value_num": 10.0},
        {"model": "m1", "case_id": "c1", "context_variant": "identical",
         "parse_success": True, "parsed_value_num": 12.0},
    ])
    res_two = lib.run_analysis("mpd_rms_noise", df_two)
    assert res_two.ok, res_two.error

    res_one = lib.run_analysis("mpd_rms_noise", df_two.iloc[:1])
    assert res_one.ok, res_one.error
    assert "None units" not in res_one.interpretation[0]
    assert "At least 2" in res_one.interpretation[0]


def test_effect_boolean_handles_nan_without_crashing():
    df = pd.DataFrame([
        {"model": "m1", "case_id": "c1", "context_variant": "frame_A",
         "parse_success": True, "parsed_value_num": float("nan"), "schema_type": "boolean"},
        {"model": "m1", "case_id": "c1", "context_variant": "frame_B",
         "parse_success": True, "parsed_value_num": 1.0, "schema_type": "boolean"},
    ])
    res = lib.run_analysis("anchoring_framing_effect", df)
    assert res.ok, res.error
    assert "fewer than 1" in res.tables["per_model_table"].iloc[0]["note"]


def test_ranking_handles_single_answer_without_warning_and_empty_list():
    df_one = pd.DataFrame([
        {"model": "m1", "case_id": "c1", "context_variant": "identical",
         "parse_success": True, "parsed_value_num": float("nan"),
         "parsed_value_json": '["A", "B"]', "schema_type": "ranking"},
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = lib.run_analysis("ranking_stability", df_one)
    assert res.ok, res.error
    assert not caught
    assert pd.isna(res.tables["per_model_table"].iloc[0]["mean_kendall_tau_distance"])
    assert "At least 2" in res.interpretation[0]

    df_empty = pd.DataFrame([
        {"model": "m1", "case_id": "c1", "context_variant": "identical",
         "parse_success": True, "parsed_value_num": float("nan"),
         "parsed_value_json": "[]", "schema_type": "ranking"},
    ])
    res_empty = lib.run_analysis("ranking_stability", df_empty)
    assert res_empty.ok and "error" in res_empty.summary_metrics


def test_cli_save_bad_extension_and_open_truth_validation(tmp_path: Path, capsys):
    rc = cli.main(["audit", "Is this spam?", "-n", "3", "--save", str(tmp_path / "bad.txt")])
    assert rc == 2
    assert ".html, .xlsx or .csv" in capsys.readouterr().err

    saved = lib.audit("Price in euros?", repetitions=3).save(tmp_path / "r.xlsx")
    rc_ok = cli.main(["open", str(saved), "--analysis", "mse", "--truth", "12,5"])
    out = capsys.readouterr().out
    assert rc_ok == 0 and "No ground truth available" not in out

    rc_bad = cli.main(["open", str(saved), "--analysis", "mse", "--truth", "notanumber"])
    assert rc_bad == 2
    assert "truth must be a number" in capsys.readouterr().err


def test_load_report_minimal_and_all_nan_schema_csv(tmp_path: Path):
    min_csv = tmp_path / "minimal.csv"
    min_csv.write_text(
        "model,case_id,parsed_value_num,parse_success\n"
        "mock/a,c1,10,True\nmock/a,c1,12,True\n",
        encoding="utf-8",
    )
    rep = lib.load_report(min_csv)
    assert rep.ok and rep.answer_format.type == SchemaType.FLOAT

    nan_schema = tmp_path / "nan_schema.csv"
    nan_schema.write_text(
        "model,case_id,parsed_value_num,parse_success,schema_type\n"
        "mock/a,c1,10,True,\nmock/a,c1,12,True,\n",
        encoding="utf-8",
    )
    rep2 = lib.load_report(nan_schema)
    assert rep2.ok and rep2.answer_format.type == SchemaType.FLOAT


def test_provider_streaming_aborts_before_reading_huge_response():
    chunks_yielded = {"n": 0}

    class HugeStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = b"x" * (1024 * 1024)
            for _ in range(100):
                chunks_yielded["n"] += 1
                yield chunk

    async def go():
        transport = httpx.MockTransport(lambda r: httpx.Response(200, stream=HugeStream()))
        async with httpx.AsyncClient(transport=transport) as c:
            await acompletion(
                model="openai/x", api_base="http://127.0.0.1:9/v1",
                messages=[{"role": "user", "content": "hi"}], client=c,
            )

    with pytest.raises(ProviderError, match="larger than"):
        asyncio.run(go())
    assert chunks_yielded["n"] <= (MAX_RESPONSE_BYTES // (1024 * 1024)) + 1


@pytest.mark.parametrize("env", ["DATABASE_URL", "HF_TOKEN", "STRIPE_SECRET_KEY",
                                 "PYPI_API_TOKEN", "SLACK_BOT_TOKEN", "PGPASSWORD"])
def test_expanded_reserved_env_prefixes_blocked_on_custom_endpoints(env):
    with pytest.raises(ValueError, match="another service"):
        CustomModelSpec(id="x", model="m", api_base="http://127.0.0.1:8080/v1", api_key_env=env)


def test_match_option_punctuation_only_does_not_false_match():
    cfg = SchemaConfig(type=SchemaType.ENUM, options=[".", "Alpha"])
    assert parse_response('{"answer": "!"}', cfg).success is False
    assert parse_response('{"answer": "."}', cfg).success is True


def test_provider_rejects_non_dict_json_root_and_huge_content_length():
    async def run_non_dict():
        transport = httpx.MockTransport(lambda r: httpx.Response(200, text="[1, 2, 3]"))
        async with httpx.AsyncClient(transport=transport) as c:
            await acompletion(
                model="openai/x", api_base="http://127.0.0.1:9/v1",
                messages=[{"role": "user", "content": "hi"}], client=c,
            )

    with pytest.raises(ProviderError, match="unexpected JSON"):
        asyncio.run(run_non_dict())

    async def run_huge_cl():
        transport = httpx.MockTransport(
            lambda r: httpx.Response(
                200, headers={"content-length": str(MAX_RESPONSE_BYTES + 10)}, content=b"{}"
            )
        )
        async with httpx.AsyncClient(transport=transport) as c:
            await acompletion(
                model="openai/x", api_base="http://127.0.0.1:9/v1",
                messages=[{"role": "user", "content": "hi"}], client=c,
            )

    with pytest.raises(ProviderError, match="larger than"):
        asyncio.run(run_huge_cl())


def test_probe_masks_custom_key_in_error_messages(monkeypatch):
    from llm_noise_bias_audit.model_registry import probe

    secret = "custom-short-key-9876"
    monkeypatch.setenv("MY_PROBE_KEY", secret)
    spec = CustomModelSpec(
        id="p1", model="m1", api_base="http://127.0.0.1:8080/v1", api_key_env="MY_PROBE_KEY",
    ).to_model_spec()

    def failing_get(url, key):
        raise RuntimeError(f"auth failed with {secret}")

    async def failing_completion(**kw):
        raise RuntimeError(f"rejected {secret}")

    rep = asyncio.run(probe(spec, completion_fn=failing_completion, http_get=failing_get))
    assert not rep.completion_ok
    assert all(secret not in msg for msg in rep.messages)


def test_mpd_and_ranking_pick_measurable_models_over_n1():
    df_mpd = pd.DataFrame([
        {"model": "m_measured", "case_id": "c1", "parsed_value_num": 10.0,
         "parse_success": True, "scale_min": 0.0, "scale_max": 100.0},
        {"model": "m_measured", "case_id": "c1", "parsed_value_num": 20.0,
         "parse_success": True, "scale_min": 0.0, "scale_max": 100.0},
        {"model": "m_single", "case_id": "c1", "parsed_value_num": 50.0,
         "parse_success": True, "scale_min": 0.0, "scale_max": 100.0},
    ])
    res = run_analysis("mpd_rms_noise", df_mpd, None)
    assert res.ok
    assert res.summary_metrics["most_stable_model"] == "m_measured"
    assert res.summary_metrics["least_stable_model"] == "m_measured"

    df_rank = pd.DataFrame([
        {"model": "m_measured", "case_id": "c1", "context_variant": "occ",
         "parsed_value": ["A", "B"], "parse_success": True},
        {"model": "m_measured", "case_id": "c1", "context_variant": "occ",
         "parsed_value": ["B", "A"], "parse_success": True},
        {"model": "m_single", "case_id": "c1", "context_variant": "occ",
         "parsed_value": ["A", "B"], "parse_success": True},
    ])
    res_r = run_analysis("ranking_stability", df_rank, None)
    assert res_r.ok
    assert res_r.summary_metrics["least_stable_model"] == "m_measured"
    assert res_r.summary_metrics["worst_mean_tau_distance"] == 1.0


def test_minimal_csv_without_cost_or_case_id_supports_summary_and_html(tmp_path: Path):
    min_csv = tmp_path / "bare.csv"
    min_csv.write_text(
        "model,parsed_value_num,parse_success\n"
        "mock/a,10,True\nmock/a,12,True\n",
        encoding="utf-8",
    )
    rep = lib.load_report(min_csv)
    assert rep.ok
    assert "LLM noise & bias audit" in rep.summary()
    html_path = rep.save(tmp_path / "bare.html")
    assert html_path.exists() and "LLM noise" in html_path.read_text(encoding="utf-8")


def test_load_report_corrupt_schema_type_and_nan_run_config_cells(tmp_path: Path):
    bad_csv = tmp_path / "bad_schema.csv"
    bad_csv.write_text(
        "model,case_id,parsed_value_num,parse_success,schema_type\n"
        "mock/a,c1,10,True,not_a_real_schema\n",
        encoding="utf-8",
    )
    with pytest.raises(AuditSetupError, match="unknown schema_type"):
        lib.load_report(bad_csv)

    xlsx_path = tmp_path / "empty_cfg_cells.xlsx"
    df = pd.DataFrame([
        {"model": "mock/a", "case_id": "c1", "parsed_value_num": 10.0, "parse_success": True},
        {"model": "mock/a", "case_id": "c1", "parsed_value_num": 14.0, "parse_success": True},
    ])
    cfg = pd.DataFrame([
        ("ground_truth", None),
        ("analysis", None),
        ("n_windows", None),
        ("models", None),
        ("cases", None),
    ], columns=["setting", "value"])
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="df_results", index=False)
        cfg.to_excel(writer, sheet_name="run_config", index=False)
    rep = lib.load_report(xlsx_path)
    assert rep.ok and rep.ground_truth is None
