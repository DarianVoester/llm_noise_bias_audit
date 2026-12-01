"""LLM Noise & Bias Audit: measure how much LLM answers scatter (noise) and lean (bias).

Quick start (no API key needed, uses the built-in practice models)::

    from llm_noise_bias_audit import (
        RunParams, SchemaConfig, SchemaType, VariationConfig,
        build_windows, mock_model_specs, run_analysis, run_audit_sync, single_case,
    )

    schema = SchemaConfig(type=SchemaType.PERCENTAGE)
    cases = single_case("How likely is it that it rains in Berlin tomorrow? Answer in %.")
    windows = build_windows(cases, VariationConfig(), schema, n=10)
    df = run_audit_sync(windows, mock_model_specs(), schema, RunParams())
    print(run_analysis("mpd_rms_noise", df).summary_metrics)

The optional web app is installed with ``pip install "llm-noise-bias-audit[ui]"`` and
started with the command ``llm-noise-bias-audit-app``.
"""

__version__ = "0.1.0"

from llm_noise_bias_audit.analysis import AnalysisResult, run_analysis  # noqa: E402
from llm_noise_bias_audit.cases import (  # noqa: E402
    EXAMPLE_CASES_CSV,
    Case,
    CaseSetError,
    cases_from_csv,
    cases_from_dataframe,
    single_case,
)
from llm_noise_bias_audit.context_engine import (  # noqa: E402
    ContextWindow,
    VariationConfig,
    VariationMode,
    build_windows,
)
from llm_noise_bias_audit.export import (  # noqa: E402
    build_run_config,
    run_config_json,
    to_csv_bytes,
    to_excel_bytes,
)
from llm_noise_bias_audit.llm_runner import (  # noqa: E402
    RunParams,
    estimate_run,
    mock_model_specs,
    run_audit,
    run_audit_sync,
)
from llm_noise_bias_audit.model_registry import (  # noqa: E402
    cloud_model_specs,
    custom_cloud_spec,
    load_custom_registry,
)
from llm_noise_bias_audit.model_spec import ModelSource, ModelSpec  # noqa: E402
from llm_noise_bias_audit.presets import PRESETS, PRESETS_BY_ID, Preset, presets_for_schema  # noqa: E402
from llm_noise_bias_audit.schemas import SchemaConfig, SchemaType  # noqa: E402

__all__ = [
    "EXAMPLE_CASES_CSV",
    "PRESETS",
    "PRESETS_BY_ID",
    "AnalysisResult",
    "Case",
    "CaseSetError",
    "ContextWindow",
    "ModelSource",
    "ModelSpec",
    "Preset",
    "RunParams",
    "SchemaConfig",
    "SchemaType",
    "VariationConfig",
    "VariationMode",
    "__version__",
    "build_run_config",
    "build_windows",
    "cases_from_csv",
    "cases_from_dataframe",
    "cloud_model_specs",
    "custom_cloud_spec",
    "estimate_run",
    "load_custom_registry",
    "mock_model_specs",
    "presets_for_schema",
    "run_analysis",
    "run_audit",
    "run_audit_sync",
    "run_config_json",
    "single_case",
    "to_csv_bytes",
    "to_excel_bytes",
]
