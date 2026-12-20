"""Content Studio: generate business content, rewrite in a style, summarise."""

from __future__ import annotations

import streamlit as st

import api_client as api
from components.ui import call, download_buttons, header, lines, usage_caption

CONTENT_TYPES = {"email": "Email", "report": "Report", "proposal": "Proposal", "announcement": "Announcement",
                 "social_post": "Social media post", "executive_summary": "Executive summary"}
TONES = ["professional", "formal", "friendly", "persuasive", "concise", "enthusiastic", "empathetic"]
STYLES = ["professional", "formal", "concise", "friendly", "simple", "persuasive", "executive"]
LENGTHS = ["short", "medium", "long"]


def render() -> None:
    header("Content Studio", "Draft business content from a few inputs, rewrite text in a new style, or "
                             "summarise long material.")
    generate, rewrite, summarize = st.tabs(["Generate", "Rewrite", "Summarize"])
    with generate:
        _generate()
    with rewrite:
        _rewrite()
    with summarize:
        _summarize()


def _generate() -> None:
    with st.form("generate"):
        c1, c2, c3 = st.columns(3)
        ctype = c1.selectbox("Content type", list(CONTENT_TYPES), format_func=CONTENT_TYPES.get)
        tone = c2.selectbox("Tone", TONES)
        length = c3.select_slider("Length", LENGTHS, value="medium")
        topic = st.text_input("Topic *", placeholder="Q3 product launch timeline", max_chars=500)
        c1, c2, c3 = st.columns(3)
        audience = c1.text_input("Audience", "the team", max_chars=200)
        recipient = c2.text_input("Recipient name", max_chars=100)
        sender = c3.text_input("Sender name", max_chars=100)
        points = st.text_area("Key points (one per line)", height=110)
        cta = st.text_input("Call to action", max_chars=500)
        context = st.text_area("Background material (optional)", height=110)
        submitted = st.form_submit_button("Generate", type="primary")
    if submitted:
        if not topic.strip():
            st.warning("Please enter a topic.")
            return
        body = {"content_type": ctype, "topic": topic, "tone": tone, "length": length, "audience": audience,
                "key_points": lines(points), "recipient_name": recipient or None, "sender_name": sender or None,
                "call_to_action": cta or None, "context": context or None}
        st.session_state["content_generate"] = call(api.post, "/content/generate", body, spinner="Writing…")
    _output("content_generate", "generated")


def _rewrite() -> None:
    with st.form("rewrite"):
        text = st.text_area("Text to rewrite *", height=200)
        style = st.selectbox("Style", STYLES)
        submitted = st.form_submit_button("Rewrite", type="primary")
    if submitted:
        if not text.strip():
            st.warning("Please paste some text.")
            return
        st.session_state["content_rewrite"] = call(api.post, "/content/rewrite", {"text": text, "style": style},
                                                   spinner="Rewriting…")
    _output("content_rewrite", "rewritten")


def _summarize() -> None:
    with st.form("summarize"):
        text = st.text_area("Text to summarise *", height=240)
        length = st.select_slider("Summary length", LENGTHS, value="medium")
        submitted = st.form_submit_button("Summarize", type="primary")
    if submitted:
        if not text.strip():
            st.warning("Please paste some text.")
            return
        st.session_state["content_summarize"] = call(api.post, "/content/summarize",
                                                     {"text": text, "length": length}, spinner="Summarising…")
    _output("content_summarize", "summary")


def _output(key: str, name: str) -> None:
    result = st.session_state.get(key)
    if not result:
        return
    st.divider()
    with st.container(border=True):
        st.markdown(result["content"])
    usage_caption(result["usage"])
    with st.expander("Copy as plain text"):
        st.code(result["content"], language=None, wrap_lines=True)
    download_buttons(name, text=result["content"], key=key)
