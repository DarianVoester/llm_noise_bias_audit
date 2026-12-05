"""Tests for using a running Ollama server, against a mocked HTTP API (no network)."""

import httpx
import pytest

from llm_noise_bias_audit.local_models import (
    InstalledModel,
    OllamaError,
    list_installed,
    ollama_status,
    spec_for_installed,
)
from llm_noise_bias_audit.model_spec import ModelSource

TAGS = {"models": [
    {"name": "gemma3:270m", "size": 291_554_000,
     "details": {"family": "gemma3", "parameter_size": "268M", "quantization_level": "Q8_0"}},
    {"name": "my-finetune:latest", "size": 1_000_000_000, "details": {}},
]}


def handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/api/version":
        return httpx.Response(200, json={"version": "0.40.13"})
    if path == "/api/tags":
        return httpx.Response(200, json=TAGS)
    return httpx.Response(404)


@pytest.fixture
def client():
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_status_reachable(client):
    st = ollama_status(client=client)
    assert st.reachable and st.version == "0.40.13" and "11434" in st.base_url


def test_status_unreachable():
    def down(request):
        raise httpx.ConnectError("refused")

    st = ollama_status(client=httpx.Client(transport=httpx.MockTransport(down)))
    assert not st.reachable and ("ollama.com" in st.message or "ollama serve" in st.message)


def test_status_rejects_public_base():
    with pytest.raises(ValueError):
        ollama_status("https://ollama.example.com")


def test_list_installed(client):
    models = list_installed(client=client)
    assert [m.name for m in models] == ["gemma3:270m", "my-finetune:latest"]
    assert models[0].parameter_size == "268M"


def test_list_installed_error():
    def broken(request):
        return httpx.Response(500)

    with pytest.raises(OllamaError):
        list_installed(client=httpx.Client(transport=httpx.MockTransport(broken)))


def test_spec_for_installed():
    spec = spec_for_installed(InstalledModel("gemma3:270m", 1, None, None, None))
    assert spec.source == ModelSource.OLLAMA and spec.model_route == "ollama_chat/gemma3:270m"
    assert spec.license == "Gemma Terms of Use" and spec.id == "ollama/gemma3:270m"
