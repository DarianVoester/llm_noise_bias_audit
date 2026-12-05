"""Use models from an Ollama server that is already running (status, installed models).

Talks to the Ollama HTTP API on the loopback interface only. Installing Ollama and
downloading or importing models is left to Ollama's own tools (``ollama pull``).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass

import httpx

from llm_noise_bias_audit.config import LOCAL_MODEL_CATALOG, OLLAMA_API_BASE, LocalModelInfo
from llm_noise_bias_audit.model_spec import ModelSource, ModelSpec
from llm_noise_bias_audit.security import check_endpoint_url


class OllamaError(RuntimeError):
    """Raised for Ollama API failures with a user-friendly message."""


@dataclass
class OllamaStatus:
    reachable: bool
    version: str | None
    base_url: str
    message: str


@dataclass
class InstalledModel:
    name: str
    size_bytes: int
    family: str | None
    parameter_size: str | None
    quantization: str | None

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1024**3


def _base(base_url: str | None) -> str:
    return check_endpoint_url(base_url or OLLAMA_API_BASE)


def _client(timeout: float | httpx.Timeout) -> httpx.Client:
    """Client for the local Ollama server.

    ``trust_env=False``: proxy variables (HTTP_PROXY, ALL_PROXY) and ~/.netrc are ignored,
    so requests to the loopback server are never routed through a proxy.
    """
    return httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)


def ollama_status(base_url: str | None = None, client: httpx.Client | None = None) -> OllamaStatus:
    base = _base(base_url)
    c = client or _client(3.0)
    try:
        r = c.get(f"{base}/api/version")
        r.raise_for_status()
        version = r.json().get("version")
        return OllamaStatus(True, version, base, f"Ollama {version} is running.")
    except (httpx.HTTPError, ValueError):
        installed = shutil.which("ollama") is not None
        hint = ("Ollama is installed but not running. Start it with: "
                "OLLAMA_HOST=127.0.0.1:11434 ollama serve &") if installed else \
            "Ollama is not installed. See https://ollama.com/download"
        return OllamaStatus(False, None, base, hint)
    finally:
        if client is None:
            c.close()


def list_installed(base_url: str | None = None,
                   client: httpx.Client | None = None) -> list[InstalledModel]:
    base = _base(base_url)
    c = client or _client(10.0)
    try:
        r = c.get(f"{base}/api/tags")
        r.raise_for_status()
        out = []
        for m in r.json().get("models", []):
            details = m.get("details") or {}
            out.append(InstalledModel(
                name=m.get("name") or m.get("model", "?"),
                size_bytes=int(m.get("size") or 0),
                family=details.get("family"),
                parameter_size=details.get("parameter_size"),
                quantization=details.get("quantization_level"),
            ))
        return sorted(out, key=lambda x: x.name)
    except httpx.HTTPError as exc:
        raise OllamaError(f"Could not list models: {exc}") from exc
    finally:
        if client is None:
            c.close()


def catalog_entry(tag: str) -> LocalModelInfo | None:
    return next((m for m in LOCAL_MODEL_CATALOG if m.tag == tag), None)


def spec_for_installed(model: InstalledModel, base_url: str | None = None) -> ModelSpec:
    """ModelSpec for an installed Ollama model (Ollama's OpenAI-compatible /v1 API)."""
    cat = catalog_entry(model.name)
    return ModelSpec(
        id=f"ollama/{model.name}",
        display_name=(cat.display_name if cat else model.name) + " (local)",
        source=ModelSource.OLLAMA,
        model_route=f"ollama_chat/{model.name}",
        api_base=_base(base_url),
        supports_seed=True,
        supports_json_mode=True,
        max_concurrency=2,
        timeout_s=300.0,
        license=cat.license if cat else None,
        notes=cat.notes if cat else None,
    )

