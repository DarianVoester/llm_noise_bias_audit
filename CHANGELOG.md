# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0.0, minor versions may contain
breaking changes.

## [0.1.3] - 2026-12-28

### Fixed

- Output parsing (`schemas.py`): JSON booleans (`true`/`false`) are no longer coerced to
  `1.0`/`0.0` in numeric schemas (`percentage`, `float`, `likert`); enum and ranking options
  with trailing punctuation (e.g. `"Dr."`, `"A, Inc."`) now match cleanly without false
  matches on punctuation-only inputs.
- Built-in analyses (`analyses/`): guarded missing `scale_min`/`scale_max` columns in
  `scale_span()`; handled `n=1` (`NaN`) cleanly in `mpd` and `ranking` without selecting
  unmeasurable models as `least_stable_model` or emitting `Mean of empty slice` warnings;
  filtered `NaN` values and empty groups in `effect.py` (`compare_boolean`); filtered empty
  ranking lists (`[]`).
- Reports and CLI (`quick.py`, `report_html.py`, `llm_runner.py`, `tools.py`):
  `AuditReport.save()` now raises `AuditSetupError` on unsupported file extensions so the CLI
  exits cleanly with code `2`; `load_report()` normalises empty Excel `run_config` cells
  (`NaN` → `None`), validates `truth` via `_number()` (including decimal commas), raises
  `AuditSetupError` on unknown `schema_type`, and handles minimal CSVs without `cost_usd`,
  `error`, or `case_id` columns across `summary()` and HTML export.

### Security

- Streaming response size limits: `providers.acompletion()` and `model_registry._http_get_json()`
  stream responses in 64 KB chunks with a `Content-Length` pre-check and abort as soon as the
  5 MB limit is exceeded, rejecting non-object JSON roots cleanly.
- Custom endpoint credentials: expanded `_RESERVED_ENV_PREFIXES` (`DATABASE_`, `POSTGRES_`,
  `HF_`, `STRIPE_`, `PYPI_`, `NPM_`, `DOCKER_`, `SLACK_`, etc.) and masked custom keys via
  `extra_secrets` in `probe()` error messages.
- Supply chain & release CI: constrained `requirements-release.in` against `requirements.txt`
  so all three lockfiles align on `packaging==26.3`, and added `pip-audit` checks on all
  three lockfiles in `.github/workflows/release.yml`.

## [0.1.2] - 2026-12-05

### Added

- Short name `analysis="audit"` (`--analysis audit` in the terminal) for the noise audit.
  `"noise"` still means the spread of the answers (`mpd_rms_noise`); the help texts and the
  README now say so.
- Regression tests that run the noise audit's `evaluate()` on simulated answers with known
  level, pattern and occasion noise (3 × 15 × 10, 2 × 10 × 10 and unequal cell sizes).

### Changed

- The noise audit is recommended with 5 or more judges (models, or model + persona) in
  the app's guide, the user guide and the analysis help, matching its warning: below that,
  level noise is very uncertain. The help also says that occasion noise needs at least 2
  answers per model and question and that an estimate below zero is shown as 0.
- HTML report and getting-started guide: for the noise audit they now say that the numbers
  are estimates for judges and questions like these, not only a description of these
  answers.

## [0.1.1] - 2026-12-05

### Added

- Noise audit warnings: when level noise rests on fewer than 5 judges and is therefore very
  uncertain, when a part is estimated below zero and shown as 0, and when every question
  has only one answer per model, so that occasion noise cannot be measured.

### Fixed

- Noise audit: level noise and stable pattern noise came out too small. Level noise used
  the population variance of the judge means (`ddof=0`) and kept their sampling noise;
  pattern noise divided the interaction by J·C instead of (J−1)(C−1) and then subtracted
  too much occasion noise. With 3 models, 15 questions and 10 repetitions, 0.1.0 reported
  about 30 % too little level variance and about 50 % too little pattern variance, and
  with noisy models pattern noise often came out as 0. The noise audit now uses unbiased
  method-of-moments estimates of the two-way random-effects model. They stay unbiased when
  questions have different numbers of valid answers and when models differ in their
  occasion noise. The same data therefore gives larger level and pattern noise and a
  smaller share of occasion noise than in 0.1.0.
  **Results from 0.1.0 underestimate level and pattern noise and should be analysed
  again.** Saved answers can be re-analysed without new requests:
  `llm-noise-bias-audit open audit.xlsx --analysis noise_audit` in the terminal, or
  `load_report("audit.xlsx", analysis="noise_audit")` in Python.
- Noise audit: questions that are left out because a model gave no valid answer no longer
  count towards occasion noise.

## [0.1.0] - 2026-12-05

First release as an installable Python package on PyPI. The library is developed on the
branch `library-package` and released with tags that start with `lib-v`. The original app
stays on `main`; its GitHub release `v0.1.0` is not this package. "Changed" and "Removed"
below compare the library with that app.

### Added

- `pip install llm-noise-bias-audit` installs the library; the web app comes with the
  optional extra `pip install "llm-noise-bias-audit[ui]"`.
- `audit()`: a whole audit in one line. It guesses the answer format from the question,
  picks the fitting analysis, checks costs before sending anything and returns an
  `AuditReport` that prints as a plain-language summary.
- More one-liners: `estimate()` (requests, cost and duration without sending anything),
  `compare_models()` (ranking of models), `assert_stable()` (raises `StabilityError` for
  use in automated tests) and `compare_runs()` (before/after comparison of two audits).
- When model calls fail, the printed report says why (for example a rejected API key) and
  what to do. If a result cannot be computed because of failed calls, the errors of
  `compare_models()`, `compare_runs()` and `assert_stable()` say so too.
- Named bias tests: `anchoring_test()`, `framing_test()` and `order_test()`.
- `check_model()` reports whether a model answers and what it supports (seed, JSON mode,
  system instruction, logprobs); `load_report()` loads answers saved with
  `report.save(...)` or the app's download and analyses them again.
- Public API in `llm_noise_bias_audit` (see the README quick start), including
  `run_analysis()` and `AnalysisResult` for the six built-in analyses.
- `run_audit_sync()` also works inside Jupyter notebooks (a running event loop).
- `set_api_key()` asks for an API key with hidden input and keeps it in the running
  process only, so keys stay out of code and notebooks.
- Friendlier mistakes: typos in model, analysis, answer-format and provider names get a
  "Did you mean ...?" suggestion; `repetitions="10"`, `truth="12,5"` and
  `options="a, b, c"` are understood; impossible values (temperature 5, repetitions 2.5,
  a missing CSV file) are explained before anything is sent. Short analysis names:
  `"noise"`, `"mse"`, `"flip"`, `"anchoring"`, `"ranking"`.
- The report explains failed requests (first error, what to do, `check_model(...)`).
  After a rejected key (HTTP 401/403) or an unknown model (HTTP 404), the remaining
  requests to that model are not sent.
- Progress is shown automatically for real models.
- A warning for cloud model ids that are not in the built-in list (often a typo; their
  price is unknown, so only `max_requests` limits them).
- `py.typed`: editors and type checkers see the type hints. Python 3.14 is supported.
- Terminal command `llm-noise-bias-audit`: audits without writing Python
  (`llm-noise-bias-audit "Is this spam?"`), plus `estimate`, `compare`, `anchoring`,
  `framing`, `order`, `check`, `open` (a saved report) and `app`. `--ask-key` asks for an
  API key with hidden input.
- `report.save("report.html")`: a self-contained page with summary, explanations, tables
  and charts, to open in any browser, share or print (light and dark mode).
- Jupyter shows a report as a formatted page with real tables.
- Before requests go to real models, one line says how many, roughly what they cost and
  how long they take.
- `docs/GETTING_STARTED.md`: from an empty computer to a first report, step by step,
  including API keys, spending limits, Ollama and common problems.
- Command `llm-noise-bias-audit-app` starts the web app on `127.0.0.1`.
- Command `llm-noise-bias-audit-check` tests a model server (formerly
  `python -m scripts.check_endpoint`).
- Release workflow with PyPI Trusted Publishing (`.github/workflows/release.yml`).
- Python 3.13 in CI.

### Changed

- Security: `defusedxml` is a dependency, so `load_report()` reads Excel files without XML
  entity expansion; `load_report()` refuses oversized files and "zip bombs"; Streamlit needs
  at least 1.54 (older versions have known vulnerabilities); uploads in the app are limited
  to 10 MB; the app's start command warns when `--server.address` makes it reachable from
  other computers; API keys are hidden from object printouts.
- CI and release: Python 3.14 in the test matrix, `pip-audit` also for the development
  tools and before every release, a smoke test of the built wheel, time limits for every
  job, and a seven-day cooldown in the Dependabot configuration.
- TestPyPI rehearsals upload `X.Y.Z.devN`, so they can be repeated (tags `lib-test-vX.Y.Z`,
  `lib-test-vX.Y.Z-2`, ...) and never use up the real version number.

- Code moved to `src/llm_noise_bias_audit/` (library) and
  `src/llm_noise_bias_audit/ui/` (app). Imports change from `src.…` / `ui.…` to
  `llm_noise_bias_audit.…`.
- The six analyses are ordinary Python modules in `llm_noise_bias_audit/analyses/`. Their
  results are unchanged. Charts are produced only when Plotly is installed.
- Your own models are saved in `~/.config/llm-noise-bias-audit/models.toml` (Windows:
  `%APPDATA%`), no longer in `models/models.toml` of the repository. Set
  `LLM_NOISE_MODELS_FILE` to choose the file.
- `build_windows()` uses a default `design_seed` (42) when none is given.

### Removed

- The analysis-code editor in the app and the sandbox that ran edited code
  (`evaluator.py`, `sandbox_child.py`). The app shows the analysis code read-only.
- Installing Ollama, downloading, deleting and importing models
  (`scripts/install_ollama.sh`, `pull_starter_model.sh`, `import_gguf.*`,
  `models/modelfiles/`). Use Ollama's own tools; the library uses models of a running
  Ollama server.
- The restart / stop buttons in the app's sidebar. Stop the app with Ctrl+C; in
  Codespaces, `scripts/start_app.sh` still works.
