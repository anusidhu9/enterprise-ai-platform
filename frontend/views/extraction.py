"""Information Extraction: entities, custom fields as JSON, and classification."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import api_client as api
from components.ui import bullet_list, call, download_buttons, header, lines, usage_caption

SAMPLE = ("On 3 February 2026, Maria Lopez from Northwind Traders met the operations team in Chicago. "
          "The budget is $250,000 and the target is a 15% cost reduction. David will send the vendor "
          "shortlist by 20 February 2026. Contact maria.lopez@northwind.com for questions.\n"
          "Invoice Number: INV-2041")
DEFAULT_FIELDS = pd.DataFrame([
    {"name": "invoice_number", "type": "string", "description": "Invoice reference"},
    {"name": "budget", "type": "string", "description": "Total budget amount"},
    {"name": "deadline", "type": "date", "description": "Next deadline"},
])
ENTITY_LABELS = {"people": "People", "organizations": "Organisations", "locations": "Locations",
                 "dates": "Dates", "monetary_values": "Money", "percentages": "Percentages",
                 "emails": "Emails", "phone_numbers": "Phone numbers", "urls": "URLs"}


def render() -> None:
    header("Information Extraction", "Turn unstructured text into structured data: entities, your own "
                                     "fields as JSON, or a category with sentiment and urgency.")
    text = st.text_area("Text", SAMPLE, height=170, key="extraction_text")
    entities, custom, classify = st.tabs(["Entities & key info", "Custom fields", "Classify"])
    with entities:
        _entities(text)
    with custom:
        _custom(text)
    with classify:
        _classify(text)


def _need_text(text: str) -> bool:
    if not text.strip():
        st.warning("Please enter some text above.")
        return False
    return True


def _entities(text: str) -> None:
    if st.button("Extract entities", type="primary") and _need_text(text):
        st.session_state["ex_entities"] = call(api.post, "/extraction/entities", {"text": text},
                                               spinner="Extracting…")
    result = st.session_state.get("ex_entities")
    if not result:
        return
    data = result["data"]
    st.markdown(f"**Summary:** {data['summary']}")
    found = [(ENTITY_LABELS.get(k, k), v) for k, v in data["entities"].items() if v]
    if found:
        cols = st.columns(3)
        for i, (label, values) in enumerate(found):
            with cols[i % 3].container(border=True):
                st.markdown(f"**{label}**")
                st.markdown("\n".join(f"- {v}" for v in values))
    else:
        st.caption("No entities found.")
    c1, c2 = st.columns(2)
    with c1:
        bullet_list("Key points", data["key_points"])
    with c2:
        st.markdown("**Topics**")
        st.markdown(", ".join(data["topics"]) or "–")
        if data["important_dates"]:
            st.markdown("**Important dates**")
            st.dataframe(pd.DataFrame(data["important_dates"]), hide_index=True, width="stretch")
    usage_caption(result["usage"])
    download_buttons("entities", data=data, key="ex_entities")


def _custom(text: str) -> None:
    st.caption("Define the fields to extract. Missing values come back as null rather than being invented.")
    fields = st.data_editor(
        DEFAULT_FIELDS, num_rows="dynamic", hide_index=True, width="stretch", key="ex_fields",
        column_config={
            "name": st.column_config.TextColumn("Field name", help="lower_snake_case", required=True),
            "type": st.column_config.SelectboxColumn("Type", options=["string", "number", "date", "boolean", "list"],
                                                     required=True, default="string"),
            "description": st.column_config.TextColumn("Description"),
        })
    if st.button("Extract fields", type="primary") and _need_text(text):
        defs = [{"name": str(r["name"]).strip(), "type": r["type"] or "string",
                 "description": str(r["description"] or "")}
                for r in fields.to_dict("records") if r.get("name") and str(r["name"]).strip()]
        if not defs:
            st.warning("Add at least one field.")
            return
        st.session_state["ex_custom"] = call(api.post, "/extraction/custom", {"text": text, "fields": defs},
                                             spinner="Extracting…")
    result = st.session_state.get("ex_custom")
    if result:
        st.json(result["data"])
        usage_caption(result["usage"])
        download_buttons("fields", data=result["data"], key="ex_custom")


def _classify(text: str) -> None:
    cats = st.text_area("Categories (one per line, at least two)",
                        "billing\ntechnical issue\naccount access\nfeature request\ncomplaint", height=130)
    if st.button("Classify", type="primary") and _need_text(text):
        st.session_state["ex_classify"] = call(api.post, "/extraction/classify",
                                               {"text": text, "categories": lines(cats)}, spinner="Classifying…")
    result = st.session_state.get("ex_classify")
    if not result:
        return
    data = result["data"]
    cols = st.columns(4)
    cols[0].metric("Category", data["category"])
    cols[1].metric("Confidence", f"{data['confidence']:.0%}")
    cols[2].metric("Sentiment", data["sentiment"].title())
    cols[3].metric("Urgency", {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}[data["urgency"]])
    st.caption(data["rationale"])
    usage_caption(result["usage"])
