# LLM Noise & Bias Audit

[![CI](https://github.com/DarianVoester/llm_noise_bias_audit/actions/workflows/ci.yml/badge.svg?branch=library-package)](https://github.com/DarianVoester/llm_noise_bias_audit/actions/workflows/ci.yml?query=branch%3Alibrary-package)
[![PyPI](https://img.shields.io/pypi/v/llm-noise-bias-audit)](https://pypi.org/project/llm-noise-bias-audit/)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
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
> [DISCLAIMER.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/DISCLAIMER.md) and [SECURITY.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/SECURITY.md).

## Install

```bash
pip install llm-noise-bias-audit            # the library
pip install "llm-noise-bias-audit[ui]"      # the library plus the web app
```

Python 3.11 to 3.14. The library needs pandas, NumPy, SciPy, pydantic, httpx, openpyxl and
defusedxml.
The `[ui]` extra adds Streamlit and Plotly.

**New to Python?** [Getting started](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/docs/GETTING_STARTED.md) takes you from an empty
computer to a first report in about ten minutes, step by step.

## Quick start in the terminal

No code needed:

```bash
llm-noise-bias-audit "Is this email spam? 'You won a prize!'" --save report.html
```

The summary appears in the terminal, and `report.html` opens in any browser, with
explanations and charts, ready to share or print. More commands:

```bash
llm-noise-bias-audit estimate "Is this spam?" --models cloud -n 20    # cost, nothing sent
llm-noise-bias-audit compare "How likely is a recession in 2027? Answer in %."
llm-noise-bias-audit anchoring "Price of a used 2018 VW Golf in euros?" --anchor 50000
llm-noise-bias-audit check openai/gpt-4o-mini --ask-key openai       # key with hidden input
llm-noise-bias-audit open audit.xlsx --analysis noise                 # saved answers again
llm-noise-bias-audit app                                              # the web app
llm-noise-bias-audit --help
```

## Quick start in Python

One line is enough. This first run uses the built-in practice models: simulations that
cost nothing and need no account, so you can see what results look like before you
connect a real model.

```python
from llm_noise_bias_audit import audit

report = audit("How likely is it that it rains in Berlin tomorrow? Answer in %.")
print(report)
```

```text
LLM noise & bias audit
======================
Question: How likely is it that it rains in Berlin tomorrow? Answer in %.
Answer format: Percentage (0 to 100 %) (detected; change it with answer=...)
Models: Steady Sage (mock), Anchored Optimist (mock), Noisy Novice (mock)
Answers: 30 (10 per model and question), 100% in the requested format
Analysis: How much do the answers differ from each other? (mpd_rms_noise)

In short:
  Two random answers of the same model differ on average by 7.7 units (intra-model noise).
  ...
```

`audit()` guesses the answer format from the question (percentage, yes/no, a rating
scale, a number) and picks the analysis that fits. Everything can be set explicitly:

```python
audit("Is this email spam? 'You won a prize!'", repetitions=20)            # flip rate
audit("Price of a used 2018 VW Golf in euros?", truth=15000)               # bias vs. noise
audit("Price of a used 2018 VW Golf in euros?", repetitions=20,
      anchor="A neighbour mentioned the number 50000 yesterday.")          # anchoring
audit("Which offer is best?", options=["A", "B", "C"])                     # categories
audit("Rank these by importance", options=["price", "quality", "delivery"])  # ranking
audit("Rate the essay on a scale of 1 to 10: ...", personas=True)          # roles
audit("cases.csv")                          # several questions (columns prompt, ground_truth)
```

The report keeps everything: `report.results` (every single answer as a pandas
DataFrame), `report.table` (one row per model), `report.save("report.html")` (a page to
read, share or print), `report.save("audit.xlsx")` (all data),
`report.show_charts()` (with the `[ui]` extra) and `report.reanalyse("noise_audit")` to
apply another analysis to the same answers without new requests. If settings do not fit
together, `audit()` raises an `AuditSetupError` that says what to change. A worked
example is in [examples/quickstart.ipynb](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/examples/quickstart.ipynb).

### More one-liners

```python
from llm_noise_bias_audit import assert_stable, compare_models, compare_runs, estimate

print(estimate("Is this email spam? ...", models="cloud", repetitions=20))
# requests, cost and duration, without sending anything

print(compare_models("How likely is a recession in 2027? Answer in %."))
# ranking of the models, best first (noise, flip rate or total error, depending on the question)

assert_stable("Is this email spam? ...", models="openai/gpt-4o-mini", max_flip_rate=0.1)
# raises StabilityError if a model answers too inconsistently: use it in pytest / CI

print(compare_runs(report_before, report_after))
# better or worse? e.g. before and after a prompt change or a model update
```

All of them take the same settings as `audit()` (`models`, `repetitions`, `truth`,
`anchor`, ...).

The classic bias tests have their own names:

```python
from llm_noise_bias_audit import anchoring_test, framing_test, order_test

print(anchoring_test("Estimate the price of a used 2018 VW Golf in euros.", anchor=50000))
# does an irrelevant number pull the answers towards it?

print(framing_test("Should the hospital use the treatment? Answer yes or no.",
                   "The treatment has a 90 % survival rate.",
                   "The treatment has a 10 % mortality rate."))
# does the wording of the same fact change the answers?

print(order_test("Rank the candidates for the job.",
                 ["Anna: 10 years of experience.", "Ben: top university degree.",
                  "Cleo: excellent references."], options=["Anna", "Ben", "Cleo"]))
# does the order in which facts are shown change the ranking?
```

And two helpers around a run:

```python
from llm_noise_bias_audit import check_model, load_report

print(check_model("openai/gpt-4o-mini"))
# does the model answer? Does it accept a seed, JSON mode, a system instruction?

report = load_report("audit.xlsx")
# answers saved earlier with report.save(...) or the app's download, analysed again
```

### Real models

```python
from llm_noise_bias_audit import audit, check_model, set_api_key

set_api_key("openai")      # asks for the key with hidden input; it is not saved anywhere
print(check_model("openai/gpt-4o-mini"))       # does the key work? (a fraction of a cent)

report = audit("How likely is a recession in 2027? Answer in %.",
               models=["openai/gpt-4o-mini", "anthropic/claude-haiku-4-5-20251001"])
report = audit("...", models="cloud")          # every pre-configured model you have a key for
report = audit("...", models="ollama")         # every model of a running Ollama
```

Keys are read from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or
`OPENROUTER_API_KEY`. `set_api_key(...)` fills these for the running Python session only.
Please do not type a key into your code or notebook: it ends up in the saved file, and from
there easily on GitHub.

Before anything is sent, `audit()` estimates the number of requests and the cost and stops
if they exceed `max_requests=200` or `max_cost_usd=1.0` (raise them if you accept more).
If the provider rejects the key or does not know the model, the remaining requests to that
model are not sent, and the report says what went wrong and what to do. OpenAI, Anthropic,
Gemini and OpenRouter work with an API key. The provider bills you for every request, so
set a spending limit there.

Typos are caught before anything is sent, with a suggestion: `models="gpt-4o-mini"` asks
*Did you mean 'openai/gpt-4o-mini'?*, and `analysis="noise"`, `"audit"`, `"mse"`, `"flip"`,
`"anchoring"` and `"ranking"` work as short names. `"noise"` is the spread of the answers
(`mpd_rms_noise`); `"audit"` is the noise audit (`noise_audit`), which splits the
disagreement of several models into level, pattern and occasion noise.

### Step by step

For full control, use the building blocks that `audit()` is made of:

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
```

### Models on your own computer

Start [Ollama](https://ollama.com/download), download a model with `ollama pull gemma3:1b`
and use `audit(..., models="ollama/gemma3:1b")` or select it in the app. Or describe any
OpenAI-compatible server (LM Studio, llama.cpp, vLLM, ...) in a `models.toml` file
(template: `models.example.toml` in the package, guide:
[BRING_YOUR_OWN_MODEL.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/docs/BRING_YOUR_OWN_MODEL.md)). The file lives in your
user config folder (`~/.config/llm-noise-bias-audit/models.toml`, on Windows under
`%APPDATA%`); set `LLM_NOISE_MODELS_FILE` to use another path. Check a server with:

```bash
llm-noise-bias-audit-check --base-url http://127.0.0.1:8080/v1 --model my-model
```

## The web app

```bash
pip install "llm-noise-bias-audit[ui]"
llm-noise-bias-audit app          # or: llm-noise-bias-audit-app
```

The app opens in your browser at `http://localhost:8501`. On the page **Start here**,
choose a test and press **Run the test**. The [User Guide](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/docs/USER_GUIDE.md) walks
through the first run, explains which settings belong together and shows how to read the
results. Stop the app with **Ctrl+C** in the terminal.

The app has no login, so it listens on `127.0.0.1` only: it can be opened from the same
computer, not from other machines on the network. Leave it that way, because anyone who can
reach the app can use your API keys. Extra arguments go to Streamlit, e.g.
`llm-noise-bias-audit-app --server.port 8502`.

Without installing anything, you can also try the app in GitHub Codespaces. There are two
versions, and each one starts by itself:

- [This version](https://codespaces.new/DarianVoester/llm_noise_bias_audit/tree/library-package)
  (branch `library-package`)
- [The original app](https://codespaces.new/DarianVoester/llm_noise_bias_audit/tree/main)
  (branch `main`), which is kept separately and is not changed by the library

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

| Preset id | Chosen automatically by `audit()` when ... |
|---|---|
| `mse_decomposition` | you pass the correct answer: `truth=42` |
| `mpd_rms_noise` | the answer is a number, a percentage or a rating |
| `noise_audit` | you ask for it with `analysis="audit"` or `"noise_audit"` (needs 2+ questions and 2+ models; dependable from about 5 judges) |
| `categorical_stability` | the answer is yes/no or one of several `options` |
| `anchoring_framing_effect` | you pass `anchor="..."` or `framing=("...", "...")` |
| `ranking_stability` | the question asks to rank `options` |

`PRESETS_BY_ID[preset_id]` holds the plain-language explanation of each analysis
(`plain_english_summary`, `how_to_interpret`) and its source code (`.code`). Charts are
included in `report.figures` when Plotly is installed (it comes with `[ui]`).

## How the code is organised

```text
src/llm_noise_bias_audit/
  __init__.py           public API (see the quick start)
  quick.py              audit(): the one-line entry point and AuditReport
  compare.py            estimate, compare_models, assert_stable, compare_runs
  effects.py            anchoring_test, framing_test, order_test
  tools.py              set_api_key, check_model, load_report
  report_html.py        the report as an HTML page (report.save("report.html"), Jupyter)
  cli.py                the terminal command llm-noise-bias-audit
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
git clone -b library-package https://github.com/DarianVoester/llm_noise_bias_audit
cd llm_noise_bias_audit
python -m venv .venv && source .venv/bin/activate
pip install --require-hashes -r requirements.txt
pip install --require-hashes -r requirements-dev.txt
pip install --no-deps -e .
ruff check .
pytest                 # includes format checks and UI smoke tests
pytest -m ollama       # optional: round trip with a real local model
bash scripts/start_app.sh   # start / stop / restart the app in the background
```

Release steps: [RELEASING.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/RELEASING.md). Changes: [CHANGELOG.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/CHANGELOG.md).

## Security

These measures are **best-effort design goals, not guarantees**. The app has no login and
listens on `127.0.0.1` only; the start command warns if you change that. An API key for a custom endpoint must come from a variable of
its own (not `OPENAI_API_KEY` and the like) and is sent to public hosts over `https://`
only. Custom endpoint addresses that point to cloud metadata services are refused in every
notation. Only analysis code that ships with the package is run; the app does not execute
code typed in by users.

The dependencies are hash-pinned and checked with `pip-audit` in CI and before every
release, and the GitHub Actions are pinned to commits. Every release is installed from the built file and tried once before
it is uploaded. Releases are published from GitHub Actions with PyPI
Trusted Publishing, so no upload token is stored anywhere. LLM calls use a small in-house
`httpx` client instead of a large SDK. Exports are designed to escape spreadsheet formulas
(cells and column headers) and to leave out keys. API keys are kept out of reports, error
messages and object printouts. `load_report()` refuses files that are far bigger than a
saved report or unpack to far more data, and reads Excel files with `defusedxml`. Details: [SECURITY.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/SECURITY.md).

## AI-Assisted Development

Honest disclosure: the specification was drafted with **Google Gemini** and **Anthropic
Claude**, and the code was written with an AI coding agent.
AI-generated code can contain errors. The code has **not** necessarily been reviewed line by
line, and the automated tests cover only some cases. Neither guarantees correctness,
completeness or security. Check the results yourself before relying on them. Contribution
rules: [CONTRIBUTING.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/CONTRIBUTING.md).

## Licenses

Code: [MIT](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/LICENSE), provided "AS IS". Models you use with this library are
third-party products under their own licenses and terms (e.g. Apache-2.0 for Qwen3, Gemma
Terms of Use, Llama 3.2 Community License, the terms of OpenAI, Anthropic or Google). This
project does not distribute any model weights and is not affiliated with any model provider.
The book *Noise* is cited for its concepts only; this project is not affiliated with its
authors.

**Disclaimer & liability:** see [DISCLAIMER.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/DISCLAIMER.md). In short: it is
non-commercial, comes with no warranty, and liability is limited as far as the law allows.
You are responsible for your own use, data and costs.
