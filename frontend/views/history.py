"""History: saved AI results across features."""

from __future__ import annotations

import streamlit as st

import api_client as api
from components.ui import call, download_buttons, header, succeeded

FEATURES = [None, "content", "extraction", "classification", "documents", "workflows", "analysis"]
PAGE_SIZE = 15


def render() -> None:
    header("History", "Generated content, extractions, analyses and workflow results, newest first.")
    c1, c2 = st.columns([2, 1])
    feature = c1.selectbox("Feature", FEATURES, format_func=lambda f: "All" if f is None else f.title())
    page_no = c2.number_input("Page", min_value=1, value=1, step=1)
    page = call(api.get, "/history", feature=feature, limit=PAGE_SIZE, offset=(page_no - 1) * PAGE_SIZE)
    if not page:
        return
    if not page["items"]:
        st.caption("Nothing here yet.")
        return
    st.caption(f"{page['total']:,} result(s)")
    for item in page["items"]:
        when = item["created_at"][:16].replace("T", " ")
        with st.expander(f"{item['title']} · {item['feature']} · {when}"):
            if item["input_preview"]:
                st.caption(f"Input: {item['input_preview']}")
            output = item["output"]
            if isinstance(output.get("content"), str):
                st.markdown(output["content"])
            else:
                st.json(output, expanded=False)
            download_buttons(f"result-{item['id']}", data=output, key=f"hist-{item['id']}")
            if st.button("Delete", key=f"del-{item['id']}") and succeeded(api.delete, f"/history/{item['id']}"):
                st.rerun()
