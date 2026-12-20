"""Usage Analytics: LLM calls, tokens, cost, latency and errors over time."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import api_client as api
from components import charts
from components.ui import call, fmt_duration, header

WINDOWS = {7: "Last 7 days", 30: "Last 30 days", 90: "Last 90 days", 365: "Last 12 months"}


def render() -> None:
    header("Usage Analytics", "Every LLM call is recorded: volume, tokens, estimated cost, latency and failures.")
    features = [r["feature"] for r in call(api.get, "/usage/breakdown", by="feature", days=365) or []]
    c1, c2 = st.columns(2)
    days = c1.selectbox("Period", list(WINDOWS), index=1, format_func=WINDOWS.get)
    feature = c2.selectbox("Feature", [None] + features, format_func=lambda f: "All features" if f is None else f)

    s = call(api.get, "/usage/summary", days=days, feature=feature)
    if s is None:
        return
    if not s["calls"]:
        st.info("No LLM calls in this period yet. Use any AI feature and come back.", icon="📈")
        return
    cols = st.columns(6)
    cols[0].metric("Calls", f"{s['calls']:,}")
    cols[1].metric("Success rate", f"{s['success_rate']:.1f}%")
    cols[2].metric("Tokens", f"{s['total_tokens']:,}")
    cols[3].metric("Est. cost", f"${s['cost_usd']:,.4f}")
    cols[4].metric("Median latency", fmt_duration(s["p50_latency_ms"]))
    cols[5].metric("p95 latency", fmt_duration(s["p95_latency_ms"]))
    if s["estimated_token_calls"]:
        st.caption(f"{s['estimated_token_calls']:,} call(s) used estimated token counts (offline mode).")

    series = pd.DataFrame(call(api.get, "/usage/timeseries", days=days, feature=feature) or [])
    if not series.empty:
        series["tokens"] = series["total_tokens"]
        c1, c2 = st.columns(2)  # separate charts: never two y-axes on one plot
        with c1:
            st.markdown("**Calls per day**")
            charts.show(charts.line(series, "date", "calls", y_title="Calls", area=True), key="calls-day")
        with c2:
            st.markdown("**Tokens per day**")
            charts.show(charts.line(series, "date", "tokens", y_title="Tokens", area=True), key="tokens-day")
        with st.expander("View daily data"):
            st.dataframe(series[["date", "calls", "errors", "input_tokens", "output_tokens", "cost_usd",
                                 "avg_latency_ms"]], hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Calls by feature**" if feature is None else f"**Operations in {feature}**")
        by = "feature" if feature is None else "operation"
        rows = pd.DataFrame(call(api.get, "/usage/breakdown", by=by, days=days, feature=feature) or [])
        if not rows.empty:
            label = "feature" if feature is None else "operation"
            charts.show(charts.bars(rows, label, "calls", value_title="Calls"),
                        rows[[label, "calls", "errors", "total_tokens", "cost_usd", "avg_latency_ms"]], key="by-feature")
    with c2:
        st.markdown("**By model**")
        models = pd.DataFrame(call(api.get, "/usage/breakdown", by="model", days=days, feature=feature) or [])
        if not models.empty:
            st.dataframe(models[["provider", "model", "calls", "success_rate", "total_tokens", "cost_usd",
                                 "avg_latency_ms"]], hide_index=True, width="stretch")

    st.markdown("**Recent failures**")
    errors = call(api.get, "/usage/calls", errors_only=True, limit=20, feature=feature) or {"items": []}
    if errors["items"]:
        st.dataframe(pd.DataFrame(errors["items"])[["created_at", "feature", "operation", "model", "error"]],
                     hide_index=True, width="stretch")
    else:
        st.caption("✅ No failed calls.")
