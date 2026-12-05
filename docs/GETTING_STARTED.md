# Getting started: your first audit in 10 minutes

This guide assumes nothing except a computer. It takes you from "no Python" to a first
report you can open in your browser, and then to a real language model. Every step can
be undone: everything lives in one folder that you can simply delete.

## 1. Install Python

Check whether Python is already there. Open a terminal (Windows: *PowerShell*, Mac:
*Terminal*) and type:

```bash
python3 --version
```

On Windows, type `py --version` instead. If you see `Python 3.11` or higher, go to step 2.
Otherwise install Python from [python.org/downloads](https://www.python.org/downloads/).
On Windows, tick **"Add python.exe to PATH"** in the installer.

## 2. Make a folder with its own Python environment

A *virtual environment* keeps this library and its helpers inside one folder, so nothing
else on your computer changes.

```bash
mkdir llm-audit
cd llm-audit
python3 -m venv .venv                 # Windows: py -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\Activate.ps1
pip install "llm-noise-bias-audit[ui]"
```

When the environment is active, the prompt starts with `(.venv)`. Next time, open a
terminal in the folder and run only the `activate` line.

> Windows shows "running scripts is disabled"? Run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

## 3. Your first audit, without writing any code

```bash
llm-noise-bias-audit "Is this email spam? 'Congratulations, you won a prize!'" --save report.html
```

This asks three built-in *practice models* the same question ten times each, in separate
conversations. Practice models are simulations: free, instant and without an account, so
you can learn how the results look. The summary appears in the terminal, and
`report.html` opens in any browser, with explanations and charts. You can share or print
it.

Try a few more:

```bash
llm-noise-bias-audit "How likely is it that it rains in Berlin tomorrow? Answer in %."
llm-noise-bias-audit "Boiling point of water at sea level in Fahrenheit?" --truth 212
llm-noise-bias-audit anchoring "Price of a used 2018 VW Golf in euros?" --anchor 50000
llm-noise-bias-audit --help
```

Prefer clicking? `llm-noise-bias-audit app` opens the web app in your browser.

## 4. The same in Python

Create a file `first.py` (or a Jupyter notebook) with:

```python
from llm_noise_bias_audit import audit

report = audit("How likely is it that it rains in Berlin tomorrow? Answer in %.")
print(report)
report.save("report.html")
```

and run it with `python first.py`. In Jupyter, just write `report` in the last line of a
cell: it shows as a formatted page.

## 5. A real model

Real models need an account and an API key from the provider (OpenAI, Anthropic, Google
Gemini or OpenRouter). The provider bills you per request; a first audit usually costs a
few cents. **Set a monthly spending limit in the provider's billing settings first.**

Enter the key with hidden input, check the connection, then audit:

```bash
llm-noise-bias-audit check openai/gpt-4o-mini --ask-key openai
llm-noise-bias-audit estimate "Is this email spam?" --models openai/gpt-4o-mini -n 20
llm-noise-bias-audit "Is this email spam?" --models openai/gpt-4o-mini -n 20 --ask-key openai
```

`estimate` shows requests, cost and duration without sending anything. Before every real
audit the library also checks this itself and stops above 200 requests or $1, unless you
raise `--max-requests` / `--max-cost`.

In Python:

```python
from llm_noise_bias_audit import audit, set_api_key

set_api_key("openai")                          # asks; the key is kept for this session only
print(audit("Is this email spam?", models="openai/gpt-4o-mini", repetitions=20))
```

Never type the key itself into a script or notebook: it is saved with the file and from
there easily ends up on GitHub. To keep it across sessions, set the environment variable
`OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) in your
system settings instead.

## 6. Free models on your own computer

Install [Ollama](https://ollama.com/download), then in a terminal:

```bash
ollama pull gemma3:1b
llm-noise-bias-audit "Is this email spam?" --models ollama/gemma3:1b
```

Nothing leaves your computer and nothing is billed.

## When something goes wrong

| You see | What to do |
|---|---|
| `command not found: llm-noise-bias-audit` | Activate the environment (step 2) |
| `Unknown model ... Did you mean ...?` | Use the suggested name; cloud models are written `provider/model` |
| `The API key was rejected` | Check the key with `llm-noise-bias-audit check MODEL --ask-key PROVIDER` |
| `Estimated cost ... is above max_cost_usd` | Use fewer repetitions or models, or raise `--max-cost` |
| `0% in the requested format` | Say the format in the question ("Answer yes or no.", "Answer in %.") or set `--answer` |
| Anything else | The message says what to change; the [User Guide](USER_GUIDE.md) explains every analysis |

What the numbers mean, and which test fits which question, is explained in the
[User Guide](USER_GUIDE.md). This is a research and teaching tool: the numbers describe
these answers under these settings, not the model in general. The noise audit is the
exception: it estimates the noise for models and questions like these, which needs about
five or more judges to be dependable.
