"""Models tab - use free local models (a running Ollama) or connect your own model."""

from __future__ import annotations

import asyncio

import pandas as pd
import streamlit as st

from llm_noise_bias_audit.config import CUSTOM_MODELS_FILE, ENDPOINT_PRESETS, LOCAL_MODEL_CATALOG
from llm_noise_bias_audit.local_models import OllamaError, list_installed, ollama_status
from llm_noise_bias_audit.model_registry import (
    CustomModelSpec,
    append_custom_model,
    apply_probe,
    load_custom_registry,
    probe,
    remove_custom_model,
)
from llm_noise_bias_audit.security import mask_secrets
from llm_noise_bias_audit.ui.models_catalog import _ollama_models
from llm_noise_bias_audit.ui.state import ICON_INFO


def _refresh() -> None:
    _ollama_models.clear()
    st.rerun()


def _ollama_section() -> None:
    st.markdown("### Free models that run on this machine")
    st.caption("Ollama is a free program that runs openly available AI models on your own "
               "computer, without an account and without costs per request. They are slower "
               "and weaker than the big cloud models, but fine for trying things out. This "
               "app uses an Ollama that is already running; it does not install Ollama or "
               "download models itself.")
    status = ollama_status()
    if not status.reachable:
        st.warning(status.message)
        st.caption("Install Ollama from https://ollama.com/download, start it, download a "
                   "small model in a terminal (for example `ollama pull gemma3:1b`) and then "
                   "click **Check again**.")
        if st.button("Check again", key="refresh_ollama_down"):
            _refresh()
        return
    st.success(status.message)
    try:
        installed = list_installed()
    except OllamaError as exc:
        st.error(str(exc))
        return
    st.markdown("**Installed models** (select them in the sidebar after switching practice "
                "mode off)")
    if not installed:
        st.caption("None yet. Download one in a terminal, e.g. `ollama pull gemma3:1b`.")
    for m in installed:
        st.markdown(f"`{m.name}` · {m.parameter_size or '?'} · {m.quantization or ''} · "
                    f"{m.size_gb:.2f} GB")

    st.markdown("**Small models to start with** (run without a graphics card; names checked "
                "on 2026-11-08, they may change)")
    names = {m.name for m in installed}
    rows = [{"model": info.tag, "size": f"{info.params_b:g}B parameters",
             "download": f"{info.approx_disk_gb:.2f} GB", "license": info.license,
             "open source": "yes" if info.open_source_osi else "weights only",
             "installed": "yes" if info.tag in names else ""}
            for info in LOCAL_MODEL_CATALOG]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Download with `ollama pull <model>`. The models come from third parties under "
               "their own licenses; check them before use. This project does not "
               "redistribute any model.")
    if st.button("Refresh the list"):
        _refresh()


def _byom_endpoint() -> None:
    ss = st.session_state
    preset = st.selectbox("Server type (pre-fills the URL)", ENDPOINT_PRESETS,
                          format_func=lambda p: p.name, key="byom_preset")
    if preset.note:
        st.caption(preset.note)
    c1, c2 = st.columns(2)
    mid = c1.text_input("Short name of your choice", placeholder="my-llamacpp", key="byom_id")
    model = c2.text_input("Model name the server expects", key="byom_model")
    base = st.text_input("Address of the server (base URL)", preset.api_base,
                         key=f"byom_base_{preset.name}")
    with st.expander("Advanced"):
        key_env = st.text_input("Name of the environment variable that holds the API key "
                                "(optional; the name, not the key itself)", key="byom_env")
        conc = st.number_input("Requests sent at the same time", 1, 32, 1, key="byom_conc")
        timeout = st.number_input("Seconds to wait for an answer", 5, 3600, 120,
                                  key="byom_timeout")
        public = st.checkbox("Allow public endpoint (prompts leave this machine)",
                             key="byom_public")
    try:
        spec = CustomModelSpec(id=mid or "x", model=model or "x", api_base=base,
                               api_key_env=key_env, max_concurrency=int(conc),
                               timeout_s=float(timeout), allow_public_endpoint=public)
        spec.checked_api_base()
    except ValueError as exc:
        st.error(mask_secrets(str(exc).strip().splitlines()[-1]))
        return
    valid = bool(mid and model)
    b1, b2, b3 = st.columns(3)
    if b1.button("Test the connection", disabled=not valid):
        with st.spinner("Testing the connection…"):
            ss[f"probe_{mid}"] = asyncio.run(probe(spec.to_model_spec()))
    rep = ss.get(f"probe_{mid}")
    if rep is not None:
        yn = {True: "yes", False: "no", None: "unknown"}
        st.markdown(
            f"Answers: **{yn[rep.completion_ok]}** · system role: {yn[rep.system_role]} · "
            f"seed reproducible: {yn[rep.seed_deterministic]} · JSON mode: {yn[rep.json_mode]} · "
            f"logprobs: {yn[rep.logprobs]} · response time: {rep.latency_s} s")
        for m in rep.messages:
            st.caption(m)
    if b2.button("Use until I close the app", disabled=not valid):
        ms = spec.to_model_spec()
        if rep is not None and rep.completion_ok:
            ms = apply_probe(ms, rep)
        ss.session_custom_specs = [s for s in ss.session_custom_specs if s["id"] != ms.id]
        ss.session_custom_specs.append(ms.model_dump())
        st.success("Added. Select it in the sidebar (switch practice mode off first).")
    if b3.button("Save permanently", disabled=not valid):
        try:
            append_custom_model(spec)
            st.success(f"Saved to {CUSTOM_MODELS_FILE}.")
        except ValueError as exc:
            st.error(str(exc))


def _registry_section() -> None:
    specs, errors = load_custom_registry()
    st.markdown("### Saved models")
    st.caption(f"File: `{CUSTOM_MODELS_FILE}` (change it with the environment variable "
               "`LLM_NOISE_MODELS_FILE`).")
    if not specs and not errors:
        st.caption("Nothing saved yet. Models you save permanently above are listed here. "
                   "The file can also be edited by hand; see `models.example.toml` in the "
                   "package for a template.")
    for e in errors:
        st.error(str(e))
    for s in specs:
        a, b = st.columns([5, 1])
        a.markdown(f"`custom/{s.id}`: model `{s.model}` at {s.api_base}")
        if b.button("Remove", key=f"rm_{s.id}"):
            remove_custom_model(s.id)
            st.rerun()
    if st.button("Reload the file"):
        st.rerun()


def render_models_tab() -> None:
    st.info("You do not need this page to try the app. The practice models work without "
            "any setup. Come here when you want to test real models for free on this "
            "machine, or connect a model of your own. Cloud models from OpenAI, Anthropic, "
            "Google or OpenRouter only need an API key, which you enter in the sidebar.",
            icon=ICON_INFO)
    _ollama_section()
    st.divider()
    st.markdown("### Connect a model of your own")
    st.caption("For a model server that is already running (llama.cpp, LM Studio, vLLM, "
               "Ollama or any OpenAI-compatible API). No programming needed. Step-by-step "
               "guide: docs/BRING_YOUR_OWN_MODEL.md in the project repository.")
    _byom_endpoint()
    st.divider()
    _registry_section()

