# Bring Your Own Model

You can test your own model in the app without writing any Python, or from Python with
the library. There are two ways, depending on what you already have:

| You have | Use |
|---|---|
| a model in Ollama (from ollama.com, from Hugging Face, or your own `.gguf` file) | [1. Ollama](#1-models-in-ollama) |
| a server that is already running (LM Studio, llama.cpp, vLLM, LocalAI and others) | [2. Model server](#2-a-model-server-that-is-already-running) |

This project does not install Ollama or download models for you. Use the tools of Ollama
or of your model server for that, and check the license of every model you download.

## What "local" means

On your own computer, "local" is that computer. In GitHub Codespaces, "local" is the
Codespace itself: a virtual machine with 2 CPU cores, 8 GB RAM and, by default, no GPU. A
model that runs on your laptop, in LM Studio for example, cannot be reached from a
Codespace in the cloud.

In a Dev Container (**VS Code → Dev Containers: Reopen in Container**), servers that run
on the host are reachable at `http://host.docker.internal:<port>`.

## 1. Models in Ollama

Install Ollama from <https://ollama.com/download> and start it. Then download or import a
model with Ollama's own commands:

```bash
ollama pull qwen3:1.7b                                         # from ollama.com
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M  # a GGUF model on Hugging Face
ollama create my-finetune -f Modelfile                         # your own .gguf file
```

For your own `.gguf` file, the `Modelfile` contains at least `FROM ./my-model.gguf`; see
the [Ollama documentation](https://github.com/ollama/ollama/blob/main/docs/modelfile.md)
for chat templates. A wrong template is the most common reason for nonsense output.

Every model in a running Ollama appears in the app's sidebar (switch practice mode off
first) and in the tab **More models**. Keep Ollama on `127.0.0.1`; it has no login.

## 2. A model server that is already running

Any server that speaks the OpenAI Chat Completions API will work. These are the usual
default addresses. Check your server's documentation to be sure.

| Server | Base URL |
|---|---|
| LM Studio | `http://127.0.0.1:1234/v1` |
| llama.cpp `llama-server` | `http://127.0.0.1:8080/v1` |
| vLLM | `http://127.0.0.1:8000/v1` |
| LocalAI | `http://127.0.0.1:8080/v1` |
| Ollama (OpenAI mode) | `http://127.0.0.1:11434/v1` |

### With the form in the app

Open the tab **More models**, section *Connect a model of your own*. Pick the server type, give the
model a short name of your choice, and enter the model name the server expects and its
address. Press **Test the connection**. Then choose **Use until I close the app** or **Save
permanently**, which writes the entry to your `models.toml` (see below).

### With the config file

The file is `~/.config/llm-noise-bias-audit/models.toml` (on Windows
`%APPDATA%\llm-noise-bias-audit\models.toml`). Set the environment variable
`LLM_NOISE_MODELS_FILE` to use another file. A commented template is printed by:

```bash
python -c "from llm_noise_bias_audit.config import CUSTOM_MODELS_EXAMPLE_FILE as f; print(f.read_text())"
```

```toml
[[model]]
id           = "llamacpp-ft"
display_name = "My fine-tune"
provider     = "openai_compatible"   # or "ollama"
model        = "my-finetune"
api_base     = "http://127.0.0.1:8080/v1"
api_key_env  = ""                    # NAME of an env var of its own (e.g. MY_SERVER_KEY), never the key itself
supports_json_mode = false
max_concurrency    = 1
```

Then click **Reload the file**. If an entry is invalid, the app names the field and the
reason and still loads the other entries.

### From the command line

```bash
llm-noise-bias-audit-check --base-url http://127.0.0.1:8080/v1 --model my-finetune
llm-noise-bias-audit-check --ollama gemma3:270m
llm-noise-bias-audit-check --registry-id llamacpp-ft
```

### What the connection test checks

| Check | Why it matters |
|---|---|
| A completion works, and how long it takes | Basic connectivity. The time feeds the duration estimate. |
| The system role is accepted | If not, the background instruction is merged into the question. |
| The seed is reproducible | Two seeded calls at temperature 1.0 return identical text, so runs can be repeated exactly. |
| JSON mode | Without it the app relies on its format instructions and tolerant parsing. |
| Logprobs | Fills the `token_prob` column. |

The outcome of the test is saved with the settings of each run, so the export documents
what the model actually supported.

## Security rules

These are the intended rules (best effort, no guarantee, see [DISCLAIMER.md](https://github.com/DarianVoester/llm_noise_bias_audit/blob/library-package/DISCLAIMER.md)):

- Custom URLs are limited to loopback, private networks and `host.docker.internal`.
  Public hosts need `allow_public_endpoint = true`. Your prompts then leave the machine.
- Cloud metadata addresses (`169.254.x.x`) are designed to be blocked, also when written
  as IPv6 (`::ffff:169.254.169.254`), as a hex or decimal number, or as a host name that
  resolves to them. Write IP addresses as four decimal numbers, e.g. `192.168.1.20`.
- `api_key_env` must name a variable that belongs to this server, for example
  `MY_SERVER_KEY`. The keys of other services (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
  `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, and variables starting with `GITHUB_`, `GH_`,
  `AWS_`, `AZURE_`, `GOOGLE_`, `GCP_`, `CODESPACE`, `DATABASE_`, `POSTGRES_`, `HF_`,
  `STRIPE_`, `PYPI_`, `NPM_`, `DOCKER_`, `SLACK_`, etc.) are not sent to custom endpoints.
- A key is sent to a public host over `https://` only. Plain `http://` with a key works
  for local and private-network servers.
- Redirects are not followed, and proxy settings of the environment (`HTTP_PROXY`, ...)
  are ignored for local servers.
- Model names are validated.
- Never expose port 11434 (Ollama has no authentication).
- You are responsible for the licenses of the weights you download or import.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `Connection refused` | The server is not running, the port is wrong, or (in Codespaces) the server runs on your laptop. |
| `404 model not found` | The model name is not the one the server expects. The connection test lists the names it found. |
| Nonsense or endless output | The chat template is wrong. Set `TEMPLATE` in the Modelfile and run `ollama create` again. |
| Many answers in the wrong form | Small models tend to ignore formats. Try a larger model, JSON mode, or the rating or yes/no format. |
| Out of memory, or the process is killed | Use a smaller or more strongly quantized model (Q4) and close other models. |
| Very slow | The model runs on the CPU. Use fewer repetitions, a model of at most 3B parameters, or a 4-core Codespace. |
| `qwen3` shows `<think>` text | Nothing to do. The app removes reasoning blocks before it reads the answer. |
