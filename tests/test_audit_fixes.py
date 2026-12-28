"""Regression tests for functional fixes and security hardenings (Groups 1 & 2)."""

from __future__ import annotations

import asyncio
import tomllib
from pathlib import Path

import httpx
import pandas as pd
import pytest

from src.config import GGUF_UPLOAD_LIMIT_BYTES
from src.evaluator import run_sandboxed
from src.local_models import import_gguf
from src.model_registry import CustomModelSpec
from src.presets import PRESET_MPD, PRESET_RANKING, PRESETS_BY_ID
from src.providers import MAX_RESPONSE_BYTES, ProviderError, acompletion
from src.schemas import SchemaConfig, SchemaType, parse_response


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
    res_two = run_sandboxed(PRESETS_BY_ID["mpd_rms_noise"].code, df_two)
    assert res_two.ok, res_two.error

    df_one = df_two.iloc[:1]
    res_one = run_sandboxed(PRESETS_BY_ID["mpd_rms_noise"].code, df_one)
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
    res = run_sandboxed(PRESETS_BY_ID["anchoring_framing_effect"].code, df)
    assert res.ok, res.error
    assert "fewer than 1" in res.tables["per_model_table"].iloc[0]["note"]


def test_ranking_handles_single_answer_and_empty_list():
    df_one = pd.DataFrame([
        {"model": "m1", "case_id": "c1", "context_variant": "identical",
         "parse_success": True, "parsed_value_num": float("nan"),
         "parsed_value_json": '["A", "B"]', "schema_type": "ranking"},
    ])
    res = run_sandboxed(PRESETS_BY_ID["ranking_stability"].code, df_one)
    assert res.ok, res.error
    assert pd.isna(res.tables["per_model_table"].iloc[0]["mean_kendall_tau_distance"])
    assert "At least 2" in res.interpretation[0]

    df_empty = pd.DataFrame([
        {"model": "m1", "case_id": "c1", "context_variant": "identical",
         "parse_success": True, "parsed_value_num": float("nan"),
         "parsed_value_json": "[]", "schema_type": "ranking"},
    ])
    res_empty = run_sandboxed(PRESETS_BY_ID["ranking_stability"].code, df_empty)
    assert res_empty.ok and "error" in res_empty.summary_metrics


def test_provider_streaming_aborts_before_reading_huge_response():
    chunks_yielded = {"n": 0}

    class HugeStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = b"x" * (1024 * 1024)  # 1 MB per chunk
            for _ in range(100):  # would be 100 MB if fully read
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
    # Must stop as soon as MAX_RESPONSE_BYTES (5 MB) is exceeded, not read all 100 chunks.
    assert chunks_yielded["n"] <= (MAX_RESPONSE_BYTES // (1024 * 1024)) + 1


@pytest.mark.parametrize("env", ["DATABASE_URL", "HF_TOKEN", "STRIPE_SECRET_KEY",
                                 "PYPI_API_TOKEN", "SLACK_BOT_TOKEN", "PGPASSWORD"])
def test_expanded_reserved_env_prefixes_blocked_on_custom_endpoints(env):
    with pytest.raises(ValueError, match="another service"):
        CustomModelSpec(id="x", model="m", api_base="http://127.0.0.1:8080/v1", api_key_env=env)


def test_import_gguf_scrubs_api_keys_from_subprocess_env(tmp_path: Path, monkeypatch):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 16)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-pass-to-ollama")
    monkeypatch.setattr("src.local_models.shutil.which", lambda _: "/usr/bin/ollama")
    seen_env = {}

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kw):
        seen_env.update(kw.get("env") or {})
        return FakeProc()

    monkeypatch.setattr("src.local_models.subprocess.run", fake_run)
    assert import_gguf(gguf, "my-model") == "my-model"
    assert "OPENAI_API_KEY" not in seen_env
    assert "OLLAMA_HOST" in seen_env


def test_streamlit_config_hardening_and_upload_limit_aligned():
    cfg = tomllib.loads((Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml")
                        .read_text(encoding="utf-8"))
    assert cfg["client"]["toolbarMode"] == "viewer"
    assert cfg["server"]["maxUploadSize"] == GGUF_UPLOAD_LIMIT_BYTES // (1024**2)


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
    from src.model_registry import probe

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
    res = run_sandboxed(PRESET_MPD.code, df_mpd, None)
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
    res_r = run_sandboxed(PRESET_RANKING.code, df_rank, None)
    assert res_r.ok
    assert res_r.summary_metrics["least_stable_model"] == "m_measured"
    assert res_r.summary_metrics["worst_mean_tau_distance"] == 1.0
