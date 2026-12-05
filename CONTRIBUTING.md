# Contributing

This is a small research and education project. Contributions are welcome. Please keep pull
requests small and include tests.

## Setup

```bash
pip install --require-hashes -r requirements.txt
pip install --require-hashes -r requirements-dev.txt
pip install --no-deps -e .
ruff check .
pytest
llm-noise-bias-audit-app
```

The Codespace installs only the Python extension, which is enough to use and debug the
app. If you edit code, the `charliermarsh.ruff` extension shows lint problems while you
type; `ruff check .` does the same from the terminal.

## Rules

- Code, UI text, docstrings and docs are written in English.
- Use type hints, keep the code clean under `ruff`, and add tests for new features.
- Texts in the app are read by people without a technical background. Use everyday words,
  explain a technical term the first time it appears, and say what the user should do next.
  The tab names live in `src/llm_noise_bias_audit/ui/state.py`; refer to them through those constants.
- Never commit API keys, `.env` files, a `models.toml` with your endpoints or model weights.
- To change a dependency, edit `requirements.in` and regenerate `requirements.txt` with the
  `uv pip compile` command at the top of `requirements.in`. That command enforces the 7-day
  rule through `--exclude-newer`: never bump to a release younger than 7 days. Explain the
  bump in the pull request.
- Changes to `src/llm_noise_bias_audit/security.py` need new tests in
  `tests/test_security.py`.
- The app must never execute code typed in by a user. Analyses are Python modules in
  `src/llm_noise_bias_audit/analyses/`.
- Do not change `[server] address` in `src/llm_noise_bias_audit/ui/.streamlit/config.toml`
  or the default in `ui/launcher.py` away from `127.0.0.1`. The app has no login.
- The public API is what `src/llm_noise_bias_audit/__init__.py` exports. Changing it is a
  breaking change: note it in `CHANGELOG.md`.
- GitHub Actions in `.github/workflows/` are pinned to a commit hash with the version as a
  comment. Keep that form; Dependabot updates both.
- The development tools are hash-pinned too: edit `requirements-dev.in` and regenerate
  `requirements-dev.txt` with the command at the top of `requirements-dev.in`. Do this
  also after every change of `requirements.txt`, so that packages both files share stay
  on the same version.

## AI-assisted contributions

This project itself was specified with Google Gemini and Anthropic Claude and
implemented with an AI coding agent. AI-assisted contributions
are welcome under these conditions:

1. Say so in the PR description (which tool, for what part).
2. As a contributor, read, understand and test the code you submit.
3. Do not submit code you cannot explain or maintain.

Each contributor is responsible for their own contribution. Merging a pull request is
**not** a confirmation by the maintainer that the code was reviewed line by line or is
correct, secure or fit for any purpose, and the maintainer does not take on liability for
it. See [DISCLAIMER.md](DISCLAIMER.md).

## Statistical presets

A new analysis is a module in `src/llm_noise_bias_audit/analyses/` with a function
`evaluate(df_results, ground_truth=None) -> dict` (create figures only through
`plotting()`, so the library works without Plotly). Register it in
`src/llm_noise_bias_audit/presets.py` with a `plain_english_summary`, a
`kahneman_concept` and a `how_to_interpret` text, add an everyday question to
`PRESET_QUESTIONS` (`guidance.py`) and a test that runs it on practice data with
`run_analysis`.
