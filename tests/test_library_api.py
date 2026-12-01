"""The public library API: quick start from the README, analyses, launcher, config paths."""

import builtins

import pytest

import llm_noise_bias_audit as lib
from llm_noise_bias_audit.analyses import _helpers
from llm_noise_bias_audit.ui import launcher


def _quick_start_df():
    schema = lib.SchemaConfig(type=lib.SchemaType.PERCENTAGE)
    cases = lib.single_case("How likely is it that it rains in Berlin tomorrow? Answer in %.")
    windows = lib.build_windows(cases, lib.VariationConfig(), schema, n=10)
    return lib.run_audit_sync(windows, lib.mock_model_specs(), schema, lib.RunParams())


def test_readme_quick_start_runs():
    df = _quick_start_df()
    assert len(df) == 30  # 3 practice models x 10 windows
    res = lib.run_analysis("mpd_rms_noise", df)
    assert res.ok, res.error
    assert res.summary_metrics["most_stable_model"].startswith("mock/")
    assert "per_model_table" in res.tables
    # plain Python values, no numpy scalars
    assert all(not type(v).__module__.startswith("numpy") for v in res.summary_metrics.values())


def test_every_preset_reachable_by_id_and_object():
    df = _quick_start_df()
    for preset in lib.PRESETS:
        assert lib.run_analysis(preset.id, df, ground_truth=40.0).ok
        assert lib.run_analysis(preset, df, ground_truth=40.0).ok


def test_analysis_errors_are_returned_not_raised():
    res = lib.run_analysis("mpd_rms_noise", lib.EXAMPLE_CASES_CSV)  # not a DataFrame
    assert not res.ok and res.error


def test_analyses_work_without_plotly(monkeypatch):
    real_import = builtins.__import__

    def no_plotly(name, *args, **kwargs):
        if name.startswith("plotly"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_plotly)
    assert _helpers.plotting() == (None, None)
    res = lib.run_analysis("mpd_rms_noise", _quick_start_df())
    assert res.ok and res.figures == [] and res.tables


def test_preset_code_is_readable_source():
    for preset in lib.PRESETS:
        assert "def evaluate(" in preset.code and "def clean_numeric(" in preset.code


def test_models_file_location(monkeypatch, tmp_path):
    import llm_noise_bias_audit.config as config

    monkeypatch.setenv("LLM_NOISE_MODELS_FILE", str(tmp_path / "mine.toml"))
    assert config._default_models_file() == tmp_path / "mine.toml"
    monkeypatch.delenv("LLM_NOISE_MODELS_FILE")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert config._default_models_file() == tmp_path / "llm-noise-bias-audit" / "models.toml"
    assert config.CUSTOM_MODELS_EXAMPLE_FILE.is_file()
    assert config.PACKAGE_DIR not in config._default_models_file().parents


def test_launcher_binds_to_localhost_by_default():
    cmd = launcher.build_command([])
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].endswith("app.py")
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"
    own = launcher.build_command(["--server.address=0.0.0.0", "--server.port", "8502"])
    assert "127.0.0.1" not in own and own[-2:] == ["--server.port", "8502"]
    assert (launcher.UI_DIR / ".streamlit" / "config.toml").is_file()


def test_version_is_exposed():
    assert lib.__version__.count(".") == 2


@pytest.mark.parametrize("name", lib.__all__)
def test_all_names_exist(name):
    assert hasattr(lib, name)
