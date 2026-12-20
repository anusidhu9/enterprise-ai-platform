"""Data Analysis: upload a dataset; profile, findings, chart builder and AI insights."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import api_client as api
from components import charts
from components.ui import bullet_list, call, fmt_number, header, succeeded, usage_caption

KEY = "analysis_selected"
SAMPLE = Path(__file__).resolve().parents[2] / "sample_data" / "sales_2025.csv"
KIND_ICONS = {"numeric": "🔢 Numeric", "categorical": "🏷️ Category", "datetime": "📅 Date",
              "identifier": "🔑 ID", "boolean": "☑️ Yes/No", "text": "📝 Text"}


def render() -> None:
    header("Data Analysis", "Upload a CSV or Excel file. Statistics are computed exactly in code; "
                            "the AI interprets them into insights and recommendations.")
    _upload()
    datasets = call(api.get, "/datasets") or []
    if not datasets:
        st.info("Upload a dataset, or load the sample sales data above.", icon="📊")
        return
    names = {d["id"]: f"{d['filename']} · {d['row_count']:,} rows × {d['column_count']} columns" for d in datasets}
    ids = list(names)
    current = st.session_state.get(KEY)
    selected = st.selectbox("Dataset", ids, index=ids.index(current) if current in ids else 0, format_func=names.get)
    st.session_state[KEY] = selected
    stats = call(api.get, f"/datasets/{selected}/analysis", spinner="Analysing the data…")
    if stats is None:
        return

    tabs = st.tabs(["Overview", "Findings", "Chart builder", "AI insights", "Preview"])
    with tabs[0]:
        _overview(selected, stats)
    with tabs[1]:
        _findings(stats)
    with tabs[2]:
        _chart_builder(selected, stats)
    with tabs[3]:
        _insights(selected)
    with tabs[4]:
        _preview(selected)


def _upload() -> None:
    with st.expander("⬆️ Upload a dataset", expanded=False):
        file = st.file_uploader("CSV, TSV or Excel (.xlsx)", type=["csv", "tsv", "xlsx"])
        c1, c2 = st.columns(2)
        if file and c1.button("Upload", type="primary", width="stretch"):
            _store(file.name, file.getvalue())
        if SAMPLE.exists() and c2.button("Load sample sales data (720 orders)", width="stretch"):
            _store(SAMPLE.name, SAMPLE.read_bytes())


def _store(name: str, data: bytes) -> None:
    result = call(api.upload, "/datasets", name, data, spinner="Reading the file…")
    if result:
        st.session_state[KEY] = result["dataset"]["id"]
        st.rerun()


# ------------------------------------------------------------------ overview ---
def _overview(dataset_id: int, s: dict) -> None:
    cols = st.columns(4)
    cols[0].metric("Rows", f"{s['row_count']:,}")
    cols[1].metric("Columns", s["column_count"])
    cols[2].metric("Missing cells", f"{s['missing_cells_pct']}%")
    cols[3].metric("Duplicate rows", f"{s['duplicate_rows']:,}")

    table = pd.DataFrame([{
        "Column": c["name"], "Kind": KIND_ICONS.get(c["kind"], c["kind"]), "Missing %": c["missing_pct"],
        "Unique": c["unique"], "Mean": c.get("mean"), "Median": c.get("median"),
        "Min": _cell(c.get("min")), "Max": _cell(c.get("max")),
        "Top values": ", ".join(v["value"] for v in c.get("top_values", [])[:3]),
    } for c in s["columns"]])
    st.dataframe(table, hide_index=True, width="stretch")

    numeric = [c for c in s["columns"] if c.get("histogram")]
    if numeric:
        st.markdown("**Distribution**")
        name = st.selectbox("Column", [c["name"] for c in numeric], key=f"hist-{dataset_id}")
        col = next(c for c in numeric if c["name"] == name)
        h = col["histogram"]
        charts.show(charts.histogram(h["edges"], h["counts"], name),
                    pd.DataFrame({"From": h["edges"][:-1] or h["edges"][:1], "To": h["edges"][1:] or h["edges"][:1],
                                  "Rows": h["counts"]}), key=f"hist-chart-{dataset_id}")
        st.caption(f"{col['outliers']} value(s) fall outside 1.5× the interquartile range.")
    if st.button("Delete dataset") and succeeded(api.delete, f"/datasets/{dataset_id}"):
        st.session_state.pop(KEY, None)
        st.rerun()


def _cell(value) -> str:
    """Min/Max hold numbers for measures and ISO timestamps for dates: show both as text."""
    if isinstance(value, str):
        return value[:10]
    return fmt_number(value)


# ------------------------------------------------------------------ findings ---
def _findings(s: dict) -> None:
    st.markdown("#### Trends")
    series = {t["column"]: t for t in s["time_series"] if t["points"]}
    if series:
        trend_by_col = {t["column"]: t for t in s["trends"]}
        metric = st.selectbox("Measure", list(series), key="trend-metric",
                              format_func=lambda c: f"{c} ({series[c]['agg']} per {series[c]['period'][:-1]})")
        t = series[metric]
        df = pd.DataFrame(t["points"])
        charts.show(charts.line(df, "period", "value", y_title=f"{metric} ({t['agg']})", area=True), df,
                    key="trend-chart")
        if metric in trend_by_col:
            tr = trend_by_col[metric]
            arrow = "📈" if tr["direction"] == "increasing" else "📉"
            st.markdown(f"{arrow} **{metric}** is {tr['direction']} over {tr['over']}: "
                        f"{tr['pct_change']:+.1f}% (fit R² {tr['r2']:.2f}).")
        else:
            st.caption("No significant trend for this measure.")
    else:
        st.caption("No date column found, so there is no trend analysis.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Correlations")
        if s["top_correlations"]:
            st.dataframe(pd.DataFrame(s["top_correlations"]).rename(columns={
                "a": "Column A", "b": "Column B", "correlation": "r", "strength": "Strength"}),
                hide_index=True, width="stretch")
        else:
            st.caption("No strong correlations (|r| ≥ 0.5).")
    with c2:
        st.markdown("#### Anomalies")
        a = s["anomalies"]
        if a["count"]:
            st.markdown(f"⚠️ **{a['count']}** unusual row(s) ({a['pct']}% of the data).")
            st.dataframe(pd.DataFrame(a["rows"]).rename(columns={
                "row": "Row", "column": "Column", "value": "Value", "typical": "Typical (median)",
                "robust_z": "Robust z"}), hide_index=True, width="stretch")
        else:
            st.caption("No anomalous rows found.")

    st.markdown("#### Segments")
    if s["segments"]:
        labels = [f"{g['metric']} by {g['dimension']}" for g in s["segments"]]
        choice = st.selectbox("Breakdown", range(len(labels)), format_func=labels.__getitem__, key="segment")
        seg = s["segments"][choice]
        df = pd.DataFrame(seg["breakdown"]).rename(columns={"label": seg["dimension"], "value": seg["metric"],
                                                            "share": "Share %"})
        charts.show(charts.bars(df, seg["dimension"], seg["metric"], value_title=f"Total {seg['metric']}"), df,
                    key="segment-chart")
        st.caption(f"'{seg['top']}' accounts for {seg['top_share']}% of total {seg['metric']} "
                   f"across {seg['groups']} groups.")
    else:
        st.caption("No category columns suitable for segmentation.")

    st.markdown("#### Clusters")
    cl = s["clusters"]
    if cl:
        st.markdown(f"K-means found **{cl['k']}** natural groups (silhouette {cl['silhouette']}).")
        st.dataframe(pd.DataFrame([{"Cluster": p["cluster"], "Rows": p["size"], **p["means"]} for p in cl["profiles"]]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No clear natural groupings in the numeric columns.")


# ------------------------------------------------------------- chart builder ---
def _chart_builder(dataset_id: int, s: dict) -> None:
    kinds = {c["name"]: c["kind"] for c in s["columns"]}
    dims = [c for c, k in kinds.items() if k in {"categorical", "datetime", "boolean"}]
    measures = [c for c, k in kinds.items() if k == "numeric"]
    if not dims:
        st.caption("No category or date columns to group by.")
        return
    c1, c2, c3, c4 = st.columns(4)
    group_by = c1.selectbox("Group by", dims, key="cb-group")
    agg = c2.selectbox("Aggregation", ["sum", "mean", "median", "count", "min", "max"], key="cb-agg")
    metric = None if agg == "count" else c3.selectbox("Measure", measures or [None], key="cb-metric")
    is_time = kinds[group_by] == "datetime"
    period = c4.selectbox("Period", ["day", "week", "month", "quarter", "year"], index=2, key="cb-period",
                          disabled=not is_time)
    if agg != "count" and metric is None:
        st.caption("This dataset has no numeric measures; use the count aggregation.")
        return
    result = call(api.get, f"/datasets/{dataset_id}/aggregate", group_by=group_by, metric=metric, agg=agg,
                  period=period)
    if not result or not result["rows"]:
        return
    df = pd.DataFrame(result["rows"]).rename(columns={"group": group_by, "value": f"{agg}({metric or 'rows'})"})
    value_col = df.columns[1]
    fig = (charts.line(df, group_by, value_col, y_title=value_col) if is_time
           else charts.bars(df.head(25), group_by, value_col, value_title=value_col))
    charts.show(fig, df, key="cb-chart")
    if result["truncated"] or (not is_time and len(df) > 25):
        st.caption(f"Showing the top {min(len(df), 25)} of {result['groups']} groups.")


# ------------------------------------------------------------------ insights ---
def _insights(dataset_id: int) -> None:
    with st.form(f"insights-{dataset_id}"):
        question = st.text_input("Focus question (optional)", placeholder="Which region drives revenue growth?",
                                 max_chars=1000)
        submitted = st.form_submit_button("Generate insights", type="primary")
    key = f"insights_{dataset_id}"
    if submitted:
        st.session_state[key] = call(api.post, f"/datasets/{dataset_id}/insights",
                                     {"question": question or None}, spinner="Interpreting the statistics…")
    result = st.session_state.get(key)
    if not result:
        return
    data = result["data"]
    st.markdown(f"### {data['headline']}")
    for insight in data["insights"]:
        with st.container(border=True):
            st.markdown(f"**{insight['title']}**")
            st.markdown(insight["detail"])
    bullet_list("Recommendations", data["recommendations"])
    usage_caption(result["usage"])


def _preview(dataset_id: int) -> None:
    page = call(api.get, f"/datasets/{dataset_id}/preview", limit=200)
    if page:
        st.caption(f"First {len(page['rows'])} of {page['total']:,} rows, after cleaning "
                   f"(currency, percentages and dates converted).")
        st.dataframe(pd.DataFrame(page["rows"], columns=page["columns"]), hide_index=True, width="stretch")

