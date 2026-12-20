"""Home dashboard: health, platform counts, 30-day usage and recent activity."""

from __future__ import annotations

import streamlit as st

import api_client as api
import navigation
from components.ui import call, fmt_number, header

FEATURES = [
    ("💬", "AI Assistant", "Chat with memory; attach a document to ask about it.", "assistant"),
    ("✍️", "Content Studio", "Draft emails, reports and posts; rewrite and summarise.", "content"),
    ("🔎", "Information Extraction", "Entities, custom fields as JSON, and classification.", "extraction"),
    ("📄", "Document Intelligence", "Upload PDF, Word or text files; analyse, ask, summarise.", "documents"),
    ("📊", "Data Analysis", "Upload CSV or Excel; statistics, trends, anomalies and AI insights.", "analysis"),
    ("⚙️", "Workflows", "Chain AI steps into repeatable, conditional pipelines.", "workflows"),
]


def render() -> None:
    header("Enterprise AI Platform", "AI assistant, content, extraction, documents, workflows and data "
                                     "analysis in one place.")
    health = call(api.get, "/health")
    if health is None:
        st.info("Start the backend with `uvicorn app.main:app --app-dir backend` and reload this page.")
        return
    mode = {"mock": "offline demo mode (local NLP, no API key)",
            "ollama": f"local model via Ollama · {health['llm_model']}"}.get(
        health["llm_provider"], f"Claude · {health['llm_model']}")
    st.success(f"Backend connected · {mode}", icon="✅")

    overview = call(api.get, "/usage/overview") or {}
    if overview:
        cols = st.columns(6)
        for col, (label, key) in zip(cols, [("Conversations", "conversations"), ("Documents", "documents"),
                                            ("Datasets", "datasets"), ("Workflow runs", "workflow_runs"),
                                            ("Saved results", "saved_results"),
                                            ("Prompt templates", "prompt_templates")], strict=True):
            col.metric(label, fmt_number(overview.get(key, 0)))

        u = overview.get("usage_30d", {})
        st.subheader("Last 30 days")
        cols = st.columns(4)
        cols[0].metric("LLM calls", fmt_number(u.get("calls", 0)))
        cols[1].metric("Success rate", f"{u['success_rate']:.1f}%" if u.get("success_rate") is not None else "–")
        cols[2].metric("Tokens", fmt_number(u.get("total_tokens", 0)))
        cols[3].metric("Est. cost", f"${u.get('cost_usd', 0):,.4f}")

    st.subheader("What you can do")
    for row in range(0, len(FEATURES), 3):
        cols = st.columns(3)
        for col, (icon, title, text, path) in zip(cols, FEATURES[row:row + 3], strict=False):
            with col.container(border=True):
                st.markdown(f"**{icon} {title}**")
                st.caption(text)
                st.page_link(navigation.page(path), label="Open", icon="➡️")

    st.subheader("Recent activity")
    recent = call(api.get, "/history", limit=8) or {"items": []}
    if not recent["items"]:
        st.caption("Nothing yet: results you generate appear here.")
    for item in recent["items"]:
        st.markdown(f"- **{item['title']}** · {item['feature']} · {item['created_at'][:16].replace('T', ' ')}")

