"""Document Intelligence: upload, analyse, ask questions and summarise documents."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import api_client as api
from components.ui import bullet_list, call, download_buttons, header, succeeded, usage_caption

KEY = "documents_selected"
ENTITY_LABELS = {"people": "People", "organizations": "Organisations", "locations": "Locations",
                 "dates": "Dates", "monetary_values": "Money", "percentages": "Percentages",
                 "emails": "Emails", "phone_numbers": "Phone numbers", "urls": "URLs"}


def render() -> None:
    header("Document Intelligence", "Upload PDF, Word, text or Markdown files, then analyse them, ask "
                                    "questions with supporting quotes, or get a structured summary.")
    _upload()
    docs = call(api.get, "/documents") or []
    if not docs:
        st.info("Upload a document to get started.", icon="📄")
        return

    names = {d["id"]: f"{d['filename']} · {d['word_count']:,} words" for d in docs}
    ids = list(names)
    current = st.session_state.get(KEY)
    selected = st.selectbox("Document", ids, index=ids.index(current) if current in ids else 0,
                            format_func=names.get)
    st.session_state[KEY] = selected
    doc = call(api.get, f"/documents/{selected}")
    if doc is None:
        return

    overview, analysis, ask, summary, text = st.tabs(["Overview", "Analysis", "Ask", "Structured summary", "Text"])
    with overview:
        _overview(doc)
    with analysis:
        _analysis(doc)
    with ask:
        _ask(doc)
    with summary:
        _summary(doc)
    with text:
        st.text_area("Extracted text", doc["text"], height=420, disabled=True, label_visibility="collapsed")


def _upload() -> None:
    with st.expander("⬆️ Upload a document", expanded=False):
        file = st.file_uploader("PDF, Word (.docx), .txt or .md", type=["pdf", "docx", "txt", "md"])
        if file and st.button("Upload", type="primary"):
            result = call(api.upload, "/documents", file.name, file.getvalue(), file.type or "application/octet-stream",
                          spinner="Extracting text…")
            if result:
                st.session_state[KEY] = result["document"]["id"]
                for warning in result["warnings"]:
                    st.warning(warning)
                st.success(f"Uploaded {file.name}.")
                st.rerun()


def _overview(doc: dict) -> None:
    stats = doc["stats"]
    cols = st.columns(5)
    cols[0].metric("Words", f"{doc['word_count']:,}")
    cols[1].metric("Pages", doc["page_count"] or "–")
    cols[2].metric("Reading time", f"{stats.get('reading_time_minutes', 0)} min")
    cols[3].metric("Sentences", f"{stats.get('sentence_count', 0):,}")
    cols[4].metric("Est. tokens", f"{stats.get('estimated_tokens', 0):,}")
    st.markdown("**Keywords:** " + (", ".join(stats.get("keywords", [])) or "–"))
    st.caption(f"{doc['file_type'].upper()} · {doc['size_bytes'] / 1024:,.1f} KB · uploaded "
               f"{doc['created_at'][:16].replace('T', ' ')}")
    if stats.get("truncated_for_llm"):
        st.warning("This document is long: only its first part is sent to the model for AI features.", icon="✂️")
    if st.button("Delete document") and succeeded(api.delete, f"/documents/{doc['id']}"):
        st.session_state.pop(KEY, None)
        st.rerun()


def _analysis(doc: dict) -> None:
    state_key = f"doc_analysis_{doc['id']}"
    label = "Re-run analysis" if doc["analysis"] else "Analyse"
    if st.button(label, type="secondary" if doc["analysis"] else "primary", key="doc_analyse"):
        st.session_state[state_key] = call(api.post, f"/documents/{doc['id']}/analyze",
                                           params={"refresh": bool(doc["analysis"])}, spinner="Analysing…")
    result = st.session_state.get(state_key)
    if not result and doc["analysis"]:  # saved analysis: show it without another model call
        result = {"analysis": doc["analysis"], "cached": True, "usage": None}
    if not result:
        st.caption("Summary, entities, dates, action items and risks for the whole document.")
        return
    a = result["analysis"]
    st.markdown(f"### {a['title']}")
    st.caption(f"{a['document_type'].title()} · sentiment: {a['sentiment']}"
               + (" · cached result" if result["cached"] else ""))
    st.markdown(a["summary"])
    c1, c2 = st.columns(2)
    with c1:
        bullet_list("Key points", a["key_points"])
        bullet_list("Action items", a["action_items"])
    with c2:
        bullet_list("Risks", a["risks"])
        st.markdown("**Topics:** " + (", ".join(a["topics"]) or "–"))
    if a["important_dates"]:
        st.markdown("**Important dates**")
        st.dataframe(pd.DataFrame(a["important_dates"]), hide_index=True, width="stretch")
    found = {ENTITY_LABELS.get(k, k): ", ".join(v) for k, v in a["entities"].items() if v}
    if found:
        st.markdown("**Entities**")
        st.dataframe(pd.DataFrame({"Type": list(found), "Values": list(found.values())}),
                     hide_index=True, width="stretch")
    usage_caption(result["usage"])
    download_buttons(f"analysis-{doc['id']}", data=a, key=state_key)


def _ask(doc: dict) -> None:
    with st.form(f"ask-{doc['id']}"):
        question = st.text_input("Question", placeholder="What is the budget for the launch?", max_chars=2000)
        submitted = st.form_submit_button("Ask", type="primary")
    state_key = f"doc_answer_{doc['id']}"
    if submitted and len(question.strip()) >= 3:
        st.session_state[state_key] = call(api.post, f"/documents/{doc['id']}/ask", {"question": question},
                                           spinner="Searching the document…")
    result = st.session_state.get(state_key)
    if not result:
        return
    data = result["data"]
    if data["answerable"]:
        st.markdown(data["answer"])
    else:
        st.warning(data["answer"] or "The document does not answer this question.", icon="❔")
    st.caption(f"Confidence: {data['confidence']}")
    for quote in data["supporting_quotes"]:
        st.markdown(f"> {quote}")
    usage_caption(result["usage"])


def _summary(doc: dict) -> None:
    state_key = f"doc_summary_{doc['id']}"
    if st.button("Create structured summary", type="primary"):
        st.session_state[state_key] = call(api.post, f"/documents/{doc['id']}/summary", spinner="Summarising…")
    result = st.session_state.get(state_key)
    if not result:
        return
    s = result["data"]
    st.markdown(f"### {s['title']}")
    st.info(s["tldr"], icon="📝")
    c1, c2 = st.columns(2)
    with c1:
        bullet_list("Key points", s["key_points"])
        bullet_list("Decisions", s["decisions"])
    with c2:
        bullet_list("Action items", s["action_items"])
        bullet_list("Open questions", s["open_questions"])
    usage_caption(result["usage"])
    md = "\n\n".join([f"# {s['title']}", s["tldr"]] + [
        f"## {title}\n" + "\n".join(f"- {i}" for i in s[key])
        for title, key in [("Key points", "key_points"), ("Decisions", "decisions"),
                           ("Action items", "action_items"), ("Open questions", "open_questions")] if s[key]])
    download_buttons(f"summary-{doc['id']}", text=md, data=s, key=state_key)
