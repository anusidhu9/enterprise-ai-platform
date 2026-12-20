"""Settings: active LLM provider and model, runtime overrides, backend connection."""

from __future__ import annotations

import streamlit as st

import api_client as api
from components.ui import call, header

EFFORTS = ["low", "medium", "high", "xhigh", "max"]
PROVIDER_LABELS = {"mock": "Offline demo (mock)", "anthropic": "Claude (Anthropic)", "ollama": "Local model (Ollama)"}
MODES = {"mock": "Offline demo (local NLP)", "anthropic": "Claude (Anthropic API)", "ollama": "Local model (Ollama)"}


def render() -> None:
    header("Settings", "Choose the LLM provider and model. Changes apply immediately and last until the "
                       "backend restarts; defaults come from the backend's .env file.")
    cfg = call(api.get, "/settings/llm")
    if cfg is None:
        return
    provider_now = cfg["provider"]
    details = f" · effort `{cfg['effort']}`" if provider_now == "anthropic" else ""
    st.markdown(f"**Active:** {MODES.get(provider_now, provider_now)} · model `{cfg['model']}`{details}"
                + (" · *overridden at runtime*" if cfg["overridden"] else ""))
    _ollama_status(cfg.get("ollama") or {})
    if provider_now == "anthropic" and not cfg["anthropic_credentials_available"]:
        st.info("No Anthropic credentials were found by the backend. Set `ANTHROPIC_API_KEY` in `.env` (or run "
                "`ant auth login`) and restart it to use Claude. API keys are never entered here.", icon="🔑")

    with st.form("llm-settings"):
        c1, c2 = st.columns(2)
        provider = c1.selectbox("Provider", cfg["providers"], index=cfg["providers"].index(provider_now),
                                format_func=lambda p: PROVIDER_LABELS.get(p, p))
        model = c2.text_input("Model", cfg["model"], max_chars=100,
                              help="Leave unchanged when switching provider to use that provider's default "
                                   f"({', '.join(f'{p}: {m}' for p, m in cfg['default_models'].items())}).")
        c1, c2, c3 = st.columns(3)
        effort = c1.select_slider("Effort", EFFORTS, value=cfg["effort"])
        max_tokens = c2.number_input("Max output tokens", 256, 128000, int(cfg["max_tokens"]), step=256)
        fallbacks = c3.checkbox("Refusal fallbacks", value=cfg["enable_fallbacks"])
        st.caption("Effort and refusal fallbacks apply to Claude only.")
        if st.form_submit_button("Apply", type="primary"):
            body = {"provider": provider, "effort": effort, "max_tokens": int(max_tokens),
                    "enable_fallbacks": fallbacks}
            # A model left as it was is not sent when the provider changes, so the
            # backend picks the new provider's default model.
            if provider == provider_now or model.strip() != cfg["model"]:
                body["model"] = model.strip()
            updated = call(api.put, "/settings/llm", body)
            if updated:
                st.success("Settings applied.")
                st.rerun()
    if cfg["overridden"] and st.button("Reset to .env defaults"):
        if call(api.post, "/settings/llm/reset"):
            st.rerun()

    st.divider()
    st.markdown("**Backend**")
    health = call(api.get, "/health")
    if health:
        st.markdown(f"`{api.backend_url()}` · {health['app']} v{health['version']} · {health['environment']}")


def _ollama_status(status: dict) -> None:
    if not status:
        return
    if status.get("reachable"):
        models = ", ".join(f"`{m}`" for m in status["models"]) or "none yet (run `ollama pull <model>`)"
        st.caption(f"✅ Ollama reachable at `{status['base_url']}` · installed models: {models}")
    else:
        st.caption(f"⚪ Ollama not reachable at `{status['base_url']}` · install it from ollama.com and run "
                   "`ollama serve` to use local models.")
