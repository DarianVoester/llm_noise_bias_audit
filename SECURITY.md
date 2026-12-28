# Security Policy

## Intended scope

LLM Noise & Bias Audit is a single-user research prototype: a Python library
(`pip install llm-noise-bias-audit`) and an optional local web app (`[ui]` extra). It is
designed to run on your own computer, in a virtual environment, a GitHub Codespace or a
local Dev Container.

It is not designed or tested for public multi-user hosting. Do not deploy the app on
a public server. If you do anyway, you are responsible for authentication, network
isolation and rate limiting.

> **Important:** Everything below describes **design goals and best-effort measures**,
> not guaranteed security properties. The code is largely AI-generated and has not had an
> independent security audit. No warranty, see [DISCLAIMER.md](DISCLAIMER.md) and
> [LICENSE](LICENSE).

## Threat model (summary)

| Asset | Threat | Intended mitigation (best effort) |
|---|---|---|
| API keys | leakage via disk, logs, exports, error messages, child processes | Keys intended to live only in `st.session_state` or env (Codespaces Secrets) and not to be persisted; regex masking of error messages |
| API keys | a custom endpoint entry that sends another service's key to a foreign server | `api_key_env` may not name a provider key (`OPENAI_API_KEY`, ...) or common third-party prefixes (`GITHUB_`, `AWS_`, `AZURE_`, `GOOGLE_`, `DATABASE_`, `HF_`, `PYPI_`, `STRIPE_`, ...); a key goes to a public host over `https://` only; no HTTP redirects are followed |
| Host / container | arbitrary code typed into the app | Not possible by design: the app only runs the analyses that ship with the package and has no code editor (see below) |
| App UI | other machines on the network using the app (no login) | Streamlit listens on `127.0.0.1` only (`llm-noise-bias-audit-app`, the app's `.streamlit/config.toml`, `scripts/start_app.sh`) |
| Spreadsheet users | CSV/Excel formula injection from LLM output | Cells and column headers starting with `= + - @ \t \r` (after leading blanks) are prefixed with `'` on export |
| Local model servers | unauthenticated Ollama / OpenAI-compatible APIs | Bound to `127.0.0.1`; never forwarded; custom endpoint URLs restricted to loopback / private networks unless explicitly overridden; link-local / metadata addresses always refused, also as IPv4-mapped IPv6, hex / decimal notation or a host name that resolves to them; proxy variables ignored for local servers |
| App availability | oversized or pathological model replies | Replies are streamed and aborted as soon as they exceed 5 MB; parsing is linear in the reply length and capped at 200 000 characters |
| API keys | keys typed into notebooks or scripts and later committed | `set_api_key()` reads the key with hidden input into the running process only; the README advises against keys in code; keys are excluded from object printouts (`repr`) |
| API keys / cost | a wrong key or model id retried many times | After HTTP 401/403/404 the remaining requests to that model are not sent; cost and request limits are checked before the first request |
| Library users | a crafted `.xlsx` or `.csv` given to `load_report()` | Files over 50 MB, Excel files that unpack to over 250 MB or hold over 2000 parts are refused before parsing; `defusedxml` is a dependency, so openpyxl parses without XML entity expansion |
| App availability | large uploads | Streamlit upload limit 10 MB (the only upload is a CSV list of questions) |
| Supply chain | compromised PyPI packages or GitHub Actions | For development and CI: hash-pinned `requirements.txt` and `requirements-dev.txt`, installed with `--require-hashes`; `pip-audit` + blocklist in CI (temporary ignore for unfixed `pillow 13.0.0` `CVE-2026-137940` in unused `PIL.ImageMath`); GitHub Actions pinned to commit hashes; Dependabot. The published package declares minimum versions only, like other libraries; pin and audit your own environment. **Open:** the Dev Container image is referenced by tag, not by digest |
| Release process | a stolen upload token, a tampered release | Releases are built and uploaded by GitHub Actions with PyPI Trusted Publishing (OIDC, no stored token) and digital attestations; uploads need manual approval in a protected GitHub environment |
| Shell | command injection through model names | Strict regex validation of model names; the only subprocess (the app launcher) uses an argument list (`shell=False`) |

## Analyses run only shipped code

Earlier versions of the app had a code editor whose contents ran in a best-effort
sandbox. Since version 0.1.0 of the library this editor and the sandbox are gone. The six
built-in analyses are ordinary Python modules in `llm_noise_bias_audit/analyses/` and run
in the same process as the rest of the library. The app shows their code read-only and
never executes code typed in by a user.

If you run your own analysis on the result table from Python, it is your code, running
with your permissions, like any other script.

## Port policy

- Port 8501 (Streamlit) must stay **private** in Codespaces. A public port would let
  anyone with the URL use your API keys.
- The app has no login. It listens on `127.0.0.1` only (the launcher passes
  `--server.address 127.0.0.1`, and the app's `.streamlit/config.toml` sets the same). The launcher prints a warning
  if `--server.address` is set to anything else. Do not change this to `0.0.0.0` and do not publish the port
  from a container (`docker run -p ...`) on a shared network.
- Port 11434 (Ollama) is bound to loopback and is never forwarded.
- Custom endpoint host names are checked when they are configured; the name is resolved
  again when the request is sent, so a hostile DNS server could answer differently then
  (DNS rebinding). Only allow public endpoints you trust.

## Supply-chain notice: LiteLLM (removed)

In 2026 several LiteLLM releases on PyPI were compromised (`1.82.7`, `1.82.8`,
`1.107.0`). Early development versions of this project pinned `litellm==1.106.2`; its
dependency tree also kept `filelock < 4` with open advisories. LiteLLM was removed on
2026-11-08. All LLM calls now go through `llm_noise_bias_audit/providers.py`, a small client built on
`httpx` (already a dependency) that speaks the OpenAI Chat Completions and Anthropic
Messages protocols. This reduced the locked dependencies from 81 to 47 packages.
CI fails if `litellm` reappears in `requirements.txt`.

If you ever installed one of the compromised versions in any environment, **rotate all
API keys and cloud credentials** that were present on that machine.

Upgrade policy (intention, not a commitment): dependency bumps via pull requests, not to
releases younger than 7 days (`.github/dependabot.yml` sets a 7-day cooldown; Dependabot
reads that file from the default branch). The
package requires `streamlit>=1.54` for the app, because older versions have published
vulnerabilities.

## Reporting a vulnerability

Please do not open a public issue for security problems. Use GitHub's
"Report a vulnerability" form (Security tab, then Private vulnerability reporting) on this
repository. Include steps to reproduce, impact and affected version/commit.

This is a volunteer hobby project. Reports are handled when time allows; there is no
guaranteed response time, no obligation to fix, and no bug bounty.

## Supported versions

There are no supported versions in the sense of a maintenance commitment. If security
fixes to the library are made, they go to the latest commit on `library-package` and, when
a release is made, to the latest version on PyPI only. The original app on `main` is
separate.
