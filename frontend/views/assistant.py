"""AI Assistant: multi-turn chat with memory, personas and an optional attached document."""

from __future__ import annotations

import streamlit as st

import api_client as api
from components.ui import call, fmt_duration, header, succeeded

PERSONAS = {"general": "General assistant", "analyst": "Business analyst", "writer": "Writer & editor",
            "support": "Customer support", "technical": "Technical expert"}
KEY = "assistant_conversation"


def render() -> None:
    header("AI Assistant", "A conversational assistant that remembers the conversation. Attach a "
                           "document to ask questions about it.")
    conversations = call(api.get, "/assistant/conversations") or []
    docs = call(api.get, "/documents") or []

    left, right = st.columns([1, 3], gap="large")
    with left:
        _sidebar(conversations, docs)
    with right:
        conv_id = st.session_state.get(KEY)
        if conv_id is None:
            st.info("Start a new conversation, or pick one on the left.", icon="💬")
            return
        _chat(conv_id, docs)


def _sidebar(conversations: list[dict], docs: list[dict]) -> None:
    with st.popover("➕ New conversation", width="stretch"):
        persona = st.selectbox("Persona", list(PERSONAS), format_func=PERSONAS.get, key="new_persona")
        doc_ids = [None] + [d["id"] for d in docs]
        names = {d["id"]: d["filename"] for d in docs}
        doc = st.selectbox("Attach a document (optional)", doc_ids,
                           format_func=lambda i: "No document" if i is None else names[i], key="new_doc")
        if st.button("Start", type="primary", width="stretch"):
            created = call(api.post, "/assistant/conversations", {"persona": persona, "document_id": doc})
            if created:
                st.session_state[KEY] = created["id"]
                st.rerun()

    st.markdown("**Conversations**")
    if not conversations:
        st.caption("No conversations yet.")
    current = st.session_state.get(KEY)
    for conv in conversations:
        label = f"{'📎 ' if conv['document_id'] else ''}{conv['title']}"
        if st.button(label, key=f"conv-{conv['id']}", width="stretch",
                     type="primary" if conv["id"] == current else "secondary",
                     help=f"{PERSONAS.get(conv['persona'], conv['persona'])} · {conv['message_count']} messages"):
            st.session_state[KEY] = conv["id"]
            st.rerun()


def _chat(conv_id: int, docs: list[dict]) -> None:
    conv = call(api.get, f"/assistant/conversations/{conv_id}")
    if conv is None:
        st.session_state.pop(KEY, None)
        return

    top = st.columns([4, 1, 1])
    doc_name = next((d["filename"] for d in docs if d["id"] == conv["document_id"]), None)
    top[0].markdown(f"### {conv['title']}")
    top[0].caption(PERSONAS.get(conv["persona"], conv["persona"])
                   + (f" · 📎 {doc_name}" if doc_name else ""))
    with top[1].popover("Edit", width="stretch"):
        title = st.text_input("Title", conv["title"], max_chars=200)
        persona = st.selectbox("Persona", list(PERSONAS), index=list(PERSONAS).index(conv["persona"]),
                               format_func=PERSONAS.get)
        if st.button("Save", type="primary"):
            if call(api.patch, f"/assistant/conversations/{conv_id}", {"title": title, "persona": persona}):
                st.rerun()
        if conv["document_id"] and st.button("Detach document"):
            if call(api.patch, f"/assistant/conversations/{conv_id}", {"detach_document": True}):
                st.rerun()
    if top[2].button("Delete", width="stretch") and succeeded(api.delete, f"/assistant/conversations/{conv_id}"):
        st.session_state.pop(KEY, None)
        st.rerun()

    for msg in conv["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("output_tokens") is not None:
                st.caption(f"{msg['input_tokens']:,} in / {msg['output_tokens']:,} out tokens · "
                           f"{fmt_duration(msg['latency_ms'])}")

    if prompt := st.chat_input("Ask anything, e.g. 'Summarize this: …' or 'Draft an email about …'"):
        with st.chat_message("user"):
            st.markdown(prompt)
        result = call(api.post, f"/assistant/conversations/{conv_id}/messages", {"message": prompt},
                      spinner="Thinking…")
        if result:
            st.rerun()
