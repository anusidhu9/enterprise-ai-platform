"""Settings: active LLM provider and model, runtime overrides, backend connection."""

from __future__ import annotations

import streamlit as st

import api_client as api
from components.ui import call, header

EFFORTS = ["low", "medium", "high", "xhigh", "max"]


def render() -> None:
    header("Settings", "Choose the LLM provider and model. Changes apply immediately and last until the "
                       "backend restarts; defaults come from the backend's .env file.")
    cfg = call(api.get, "/settings/llm")
    if cfg is None:
        return
    mode = "Offline demo (local NLP)" if cfg["provider"] == "mock" else "Claude (Anthropic API)"
    st.markdown(f"**Active:** {mode} · model `{cfg['model']}` · effort `{cfg['effort']}`"
                + (" · *overridden at runtime*" if cfg["overridden"] else ""))
    if not cfg["anthropic_credentials_available"]:
        st.info("No Anthropic credentials were found by the backend. Set `ANTHROPIC_API_KEY` in `.env` (or run "
                "`ant auth login`) and restart it to use Claude. API keys are never entered here.", icon="🔑")

    with st.form("llm-settings"):
        c1, c2 = st.columns(2)
        provider = c1.selectbox("Provider", cfg["providers"], index=cfg["providers"].index(cfg["provider"]),
                                format_func={"mock": "Offline demo (mock)", "anthropic": "Claude (Anthropic)"}.get)
        model = c2.text_input("Model", cfg["model"], max_chars=100)
        c1, c2, c3 = st.columns(3)
        effort = c1.select_slider("Effort", EFFORTS, value=cfg["effort"])
        max_tokens = c2.number_input("Max output tokens", 256, 128000, int(cfg["max_tokens"]), step=256)
        fallbacks = c3.checkbox("Refusal fallbacks", value=cfg["enable_fallbacks"])
        if st.form_submit_button("Apply", type="primary"):
            updated = call(api.put, "/settings/llm", {"provider": provider, "model": model.strip(), "effort": effort,
                                                      "max_tokens": int(max_tokens), "enable_fallbacks": fallbacks})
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
