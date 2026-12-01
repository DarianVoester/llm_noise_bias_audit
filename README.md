# LLM Noise & Bias Audit

[![CI](https://github.com/DarianVoester/llm_noise_bias_audit/actions/workflows/ci.yml/badge.svg)](https://github.com/DarianVoester/llm_noise_bias_audit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/llm-noise-bias-audit)](https://pypi.org/project/llm-noise-bias-audit/)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

If you ask a language model the same question twenty times, do you get the same answer
twenty times? Usually not. This Python library measures how much the answers scatter
(noise) and whether they lean in one direction (bias). It asks the question in many separate
conversations, so the model never sees its earlier answers, and it can do that for several
models side by side. An optional web app does the same without any programming.

The idea comes from *Noise: A Flaw in Human Judgment* by Daniel Kahneman, Olivier Sibony and
Cass R. Sunstein, which describes the same problem for human judges. Every number comes with
an explanation in plain words.

> **Free, non-commercial research prototype by a private individual, provided "AS IS"
> without warranty.** You run it yourself and are responsible for your API keys, costs,
> data, provider terms and model licenses. Not for decisions about individual people. See
> [DISCLAIMER.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/DISCLAIMER.md) and [SECURITY.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/SECURITY.md).

## Install

```bash
pip install llm-noise-bias-audit            # the library
pip install "llm-noise-bias-audit[ui]"      # the library plus the web app
```

Python 3.11 to 3.13. The library needs pandas, NumPy, SciPy, pydantic, httpx and openpyxl.
The `[ui]` extra adds Streamlit and Plotly.

## Quick start in Python

This first run uses the built-in practice models. They are simulations that cost nothing
and need no account, so you can see what results look like before you connect a real model.

```python
from llm_noise_bias_audit import (
    RunParams, SchemaConfig, SchemaType, VariationConfig,
    build_windows, mock_model_specs, run_analysis, run_audit_sync, single_case,
)

schema = SchemaConfig(type=SchemaType.PERCENTAGE)
cases = single_case("How likely is it that it rains in Berlin tomorrow? Answer in %.")
windows = build_windows(cases, VariationConfig(), schema, n=10)   # 10 fresh conversations
df = run_audit_sync(windows, mock_model_specs(), schema, RunParams())

result = run_analysis("mpd_rms_noise", df)
print(result.interpretation)       # plain-language summary
print(result.summary_metrics)      # the key numbers
result.tables["per_model_table"]   # one row per model (a pandas DataFrame)
```

`df` is an ordinary pandas DataFrame with one row per model, question and repetition, so
you can also analyse it with your own code or save it with `to_csv_bytes(df)` /
`to_excel_bytes(df)`.

### Real models

```python
from llm_noise_bias_audit import cloud_model_specs, estimate_run

# Keys are read from OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY or OPENROUTER_API_KEY,
# or passed directly, e.g. api_keys={"openai": "sk-..."}.
models = cloud_model_specs({})            # the pre-configured cloud models you have keys for
print(estimate_run(windows, models, RunParams()))   # requests, estimated cost and duration
df = run_audit_sync(windows, models, schema, RunParams())
```

OpenAI, Anthropic, Gemini and OpenRouter work with an API key. The provider bills you for
every request, so set a spending limit there.

Models on your own computer work too: start [Ollama](https://ollama.com/download), download
a model with `ollama pull gemma3:1b` and select it in the app, or describe any
OpenAI-compatible server (LM Studio, llama.cpp, vLLM, ...) in a `models.toml` file
(template: `models.example.toml` in the package, guide:
[BRING_YOUR_OWN_MODEL.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/docs/BRING_YOUR_OWN_MODEL.md)). The file lives in your
user config folder (`~/.config/llm-noise-bias-audit/models.toml`, on Windows under
`%APPDATA%`); set `LLM_NOISE_MODELS_FILE` to use another path. Check a server with:

```bash
llm-noise-bias-audit-check --base-url http://127.0.0.1:8080/v1 --model my-model
```

## The web app

```bash
pip install "llm-noise-bias-audit[ui]"
llm-noise-bias-audit-app
```

The app opens in your browser at `http://localhost:8501`. On the page **Start here**,
choose a test and press **Run the test**. The [User Guide](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/docs/USER_GUIDE.md) walks
through the first run, explains which settings belong together and shows how to read the
results. Stop the app with **Ctrl+C** in the terminal.

The app has no login, so it listens on `127.0.0.1` only: it can be opened from the same
computer, not from other machines on the network. Leave it that way, because anyone who can
reach the app can use your API keys. Extra arguments go to Streamlit, e.g.
`llm-noise-bias-audit-app --server.port 8502`.

Without installing anything, you can also try the app in GitHub Codespaces: open the
[repository](https://github.com/DarianVoester/llm_noise_bias_audit), click **Code →
Codespaces → Create codespace** and wait; the app starts by itself.

## What you can test

The app's start page offers seven ready-made tests. Each one is phrased as a question:

- Does a model give the same answer every time?
- How far off is a model, and is that bias or noise?
- Why do different models disagree?
- Does an irrelevant number sway the answer?
- Does the wording change the answer?
- Does a model flip its yes/no decision?
- Does a model reshuffle its priorities?

In the app you can also build your own test in the tabs **1 · Question** and **2 · Analysis &
run**; in Python you do the same with `single_case` / `cases_from_csv`, `SchemaConfig` and
`VariationConfig`.

The answer can be a yes or no, a percentage, any number, a rating on a scale, one of several
categories, a ranking, or a decision plus a confidence. The library adds strict format
instructions to every question (percentages on the 0 to 100 scale, never as fractions, for
example). An answer that breaks the format, such as `0.42` instead of `42`, is rejected and
the model is reminded once in the same conversation. The column `format_retries` and both
replies in `raw_output` show when that happened. In code you can switch the reminder off
with `RunParams(repair_format=False)`.

Between repetitions you can change nothing at all (which measures pure chance), the order
of the facts, an irrelevant number that is slipped into half of the conversations, the
wording of a fact, or the role the model is told to play.

Six analyses are built in:

| Analysis | What it tells you |
|---|---|
| MSE noise decomposition | How much of the error is bias and how much is noise (MSE = Bias² + Noise²). Needs the correct answer. |
| Mean pairwise distance & RMS noise | How much the answers disagree, without knowing the correct answer. |
| Noise audit (level / pattern / occasion) | Why several judges disagree. |
| Categorical stability | How often a model flips its yes/no answer or its category. |
| Anchoring & framing effect size | Whether an irrelevant number or a different wording shifted the answers. |
| Ranking stability | Whether a model keeps its ranking (Kendall's τ and W). |

Before a run, the app checks whether your settings fit together and says what to change if
they do not. It also shows the number of requests, an estimated cost and the expected
duration. Results can be downloaded as CSV, as an Excel file and as a settings file that
lets you repeat the run.

The app has a light and a dark theme and follows your system setting. To switch by hand,
open the menu at the top right, then **Settings → Theme**.

| Preset id | Use it with |
|---|---|
| `mse_decomposition` | `run_analysis("mse_decomposition", df, ground_truth=42.0)` |
| `mpd_rms_noise` | numbers, percentages, ratings |
| `noise_audit` | at least 2 questions and 2 models |
| `categorical_stability` | yes/no, categories |
| `anchoring_framing_effect` | `VariationConfig(mode=VariationMode.ANCHOR, ...)` or `FRAMING` |
| `ranking_stability` | rankings |

`PRESETS_BY_ID[preset_id]` holds the plain-language explanation of each analysis
(`plain_english_summary`, `how_to_interpret`) and its source code (`.code`). Charts are
included in `result.figures` when Plotly is installed (it comes with `[ui]`).

## How the code is organised

```text
src/llm_noise_bias_audit/
  __init__.py           public API (see the quick start)
  config.py             defaults, cloud + local model catalogs
  schemas.py            7 answer formats: strict instructions, validation, repair prompt
  cases.py              single question / CSV files with several questions
  context_engine.py     N isolated conversations per question, 5 kinds of variation
  llm_runner.py         async executor, retries, format reminder, seeds, cost/ETA guard
  providers.py          tiny httpx client: OpenAI-compatible + Anthropic protocols
  mock_simulator.py     deterministic practice models with known noise & bias
  presets.py            the 6 analyses with their explanations
  analyses/             the analyses themselves (plain Python)
  analysis.py           run_analysis() and AnalysisResult
  guidance.py           ready-made tests, settings check, metric glossary, chart tips
  model_registry.py     your own models (models.toml) + capability probe
  local_models.py       models of a running Ollama server
  export.py             safe CSV / XLSX / run config
  security.py           secret masking, URL policy, identifier checks
  check_endpoint.py     command llm-noise-bias-audit-check
  ui/                   the optional Streamlit app (command llm-noise-bias-audit-app)
```

In the code, one of those separate conversations is called a *context window*. The app and
the user guide call it a repetition.

The result table has one row per model, question and repetition. Besides the answer it
records `parsed_value_num`, `parsed_value_json`, `parse_method`, `format_retries`, `seed`,
`temperature`, `dropped_params` (settings a model refused, so the call ran without them),
`model_version_returned`, `latency_ms`, `cost_usd` and more. This is meant to make runs
traceable and, where the provider honours seeds, repeatable. Exact reproducibility is not
guaranteed.

## Development

```bash
git clone https://github.com/DarianVoester/llm_noise_bias_audit && cd llm_noise_bias_audit
python -m venv .venv && source .venv/bin/activate
pip install --require-hashes -r requirements.txt
pip install --require-hashes -r requirements-dev.txt
pip install --no-deps -e .
ruff check .
pytest                 # includes format checks and UI smoke tests
pytest -m ollama       # optional: round trip with a real local model
bash scripts/start_app.sh   # start / stop / restart the app in the background
```

Release steps: [RELEASING.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/RELEASING.md). Changes: [CHANGELOG.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/CHANGELOG.md).

## Security

These measures are **best-effort design goals, not guarantees**. The app has no login and
listens on `127.0.0.1` only. An API key for a custom endpoint must come from a variable of
its own (not `OPENAI_API_KEY` and the like) and is sent to public hosts over `https://`
only. Custom endpoint addresses that point to cloud metadata services are refused in every
notation. Only analysis code that ships with the package is run; the app does not execute
code typed in by users.

The development dependencies are hash-pinned and checked with `pip-audit` in CI, and the
GitHub Actions are pinned to commits. Releases are published from GitHub Actions with PyPI
Trusted Publishing, so no upload token is stored anywhere. LLM calls use a small in-house
`httpx` client instead of a large SDK. Exports are designed to escape spreadsheet formulas
(cells and column headers) and to leave out keys. Details: [SECURITY.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/SECURITY.md).

## AI-Assisted Development

Honest disclosure: the specification was drafted with **Google Gemini** and **Anthropic
Claude**, and the code was written with an AI coding agent.
AI-generated code can contain errors. The code has **not** necessarily been reviewed line by
line, and the automated tests cover only some cases. Neither guarantees correctness,
completeness or security. Check the results yourself before relying on them. Contribution
rules: [CONTRIBUTING.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/CONTRIBUTING.md).

## Licenses

Code: [MIT](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/LICENSE), provided "AS IS". Models you use with this library are
third-party products under their own licenses and terms (e.g. Apache-2.0 for Qwen3, Gemma
Terms of Use, Llama 3.2 Community License, the terms of OpenAI, Anthropic or Google). This
project does not distribute any model weights and is not affiliated with any model provider.
The book *Noise* is cited for its concepts only; this project is not affiliated with its
authors.

**Disclaimer & liability:** see [DISCLAIMER.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/main/DISCLAIMER.md). In short: it is
non-commercial, comes with no warranty, and liability is limited as far as the law allows.
You are responsible for your own use, data and costs.
