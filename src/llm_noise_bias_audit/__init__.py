"""LLM Noise & Bias Audit: measure how much LLM answers scatter (noise) and lean (bias).

Quick start (no API key needed, uses the built-in practice models)::

    from llm_noise_bias_audit import audit

    report = audit("How likely is it that it rains in Berlin tomorrow? Answer in %.")
    print(report)

For full control use the building blocks: ``build_windows``, ``run_audit_sync`` and
``run_analysis``.

The optional web app is installed with ``pip install "llm-noise-bias-audit[ui]"`` and
started with the command ``llm-noise-bias-audit-app``.
"""

__version__ = "0.1.1"

from llm_noise_bias_audit.analysis import AnalysisResult, run_analysis  # noqa: E402
from llm_noise_bias_audit.cases import (  # noqa: E402
    EXAMPLE_CASES_CSV,
    Case,
    CaseSetError,
    cases_from_csv,
    cases_from_dataframe,
    single_case,
)
from llm_noise_bias_audit.compare import (  # noqa: E402
    Estimate,
    ModelComparison,
    RunComparison,
    StabilityError,
    assert_stable,
    compare_models,
    compare_runs,
    estimate,
)
from llm_noise_bias_audit.context_engine import (  # noqa: E402
    ContextWindow,
    VariationConfig,
    VariationMode,
    build_windows,
)
from llm_noise_bias_audit.effects import (  # noqa: E402
    anchoring_test,
    framing_test,
    order_test,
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
from llm_noise_bias_audit.quick import (  # noqa: E402
    AuditReport,
    AuditSetupError,
    audit,
    detect_answer_format,
)
from llm_noise_bias_audit.schemas import SchemaConfig, SchemaType  # noqa: E402
from llm_noise_bias_audit.tools import (  # noqa: E402
    ModelCheck,
    check_model,
    load_report,
    set_api_key,
)

__all__ = [
    "EXAMPLE_CASES_CSV",
    "PRESETS",
    "PRESETS_BY_ID",
    "AnalysisResult",
    "AuditReport",
    "AuditSetupError",
    "Case",
    "CaseSetError",
    "ContextWindow",
    "Estimate",
    "ModelCheck",
    "ModelComparison",
    "ModelSource",
    "ModelSpec",
    "Preset",
    "RunComparison",
    "RunParams",
    "SchemaConfig",
    "SchemaType",
    "StabilityError",
    "VariationConfig",
    "VariationMode",
    "__version__",
    "anchoring_test",
    "assert_stable",
    "audit",
    "build_run_config",
    "build_windows",
    "cases_from_csv",
    "check_model",
    "cases_from_dataframe",
    "cloud_model_specs",
    "compare_models",
    "compare_runs",
    "custom_cloud_spec",
    "detect_answer_format",
    "estimate",
    "estimate_run",
    "framing_test",
    "load_report",
    "load_custom_registry",
    "mock_model_specs",
    "order_test",
    "presets_for_schema",
    "run_analysis",
    "run_audit",
    "run_audit_sync",
    "run_config_json",
    "set_api_key",
    "single_case",
    "to_csv_bytes",
    "to_excel_bytes",
]
