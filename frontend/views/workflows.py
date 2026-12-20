"""Workflows: run built-in or custom multi-step AI pipelines; build your own."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import api_client as api
from components.ui import call, header, status_label, succeeded

KEY = "workflow_selected"
TEMPLATE = {
    "name": "My workflow",
    "description": "Summarise the input, then rewrite the summary for executives.",
    "input_label": "Input text",
    "steps": [
        {"id": "summary", "type": "summarize", "input": "{{ input }}", "config": {"length": "short"}},
        {"id": "executive", "type": "rewrite", "config": {"style": "executive"}},
    ],
}


def render() -> None:
    header("Workflows", "Chain AI steps into repeatable pipelines. Each step can use the original input, the "
                        "previous step's output or any earlier step's result, and can run conditionally.")
    workflows = call(api.get, "/workflows") or []
    run_tab, build_tab = st.tabs(["Run", "Build"])
    with build_tab:
        _builder(workflows)
    with run_tab:
        if not workflows:
            st.info("No workflows yet.")
            return
        names = {w["id"]: ("⭐ " if w["is_builtin"] else "") + w["name"] for w in workflows}
        ids = list(names)
        current = st.session_state.get(KEY)
        selected = st.selectbox("Workflow", ids, index=ids.index(current) if current in ids else 0,
                                format_func=names.get)
        st.session_state[KEY] = selected
        _run(next(w for w in workflows if w["id"] == selected))


def _describe_steps(wf: dict) -> None:
    for i, step in enumerate(wf["steps"], 1):
        when = f" · runs only if `{step['when']}`" if step.get("when") else ""
        st.markdown(f"{i}. **{step['name']}** (`{step['type']}`, id `{step['id']}`){when}")


def _run(wf: dict) -> None:
    st.caption(wf["description"])
    with st.expander(f"{len(wf['steps'])} steps", expanded=True):
        _describe_steps(wf)

    docs = call(api.get, "/documents") or []
    source = st.radio("Input", ["Text", "Uploaded document"], horizontal=True, key=f"src-{wf['id']}",
                      disabled=not docs)
    body: dict = {}
    if source == "Text":
        body["input_text"] = st.text_area(wf["input_label"], height=200, key=f"input-{wf['id']}")
    else:
        names = {d["id"]: d["filename"] for d in docs}
        body["document_id"] = st.selectbox("Document", list(names), format_func=names.get, key=f"doc-{wf['id']}")

    state_key = f"run_{wf['id']}"
    if st.button("Run workflow", type="primary"):
        if "input_text" in body and not body["input_text"].strip():
            st.warning(f"Please provide the {wf['input_label'].lower()}.")
        else:
            st.session_state[state_key] = call(api.post, f"/workflows/{wf['id']}/runs", body,
                                               spinner=f"Running {len(wf['steps'])} steps…")
    if run := st.session_state.get(state_key):
        _show_run(run)

    _history(wf)


def _show_run(run: dict) -> None:
    st.divider()
    cols = st.columns(4)
    cols[0].metric("Status", status_label(run["status"]))
    cols[1].metric("Duration", f"{(run['duration_ms'] or 0) / 1000:,.1f} s")
    cols[2].metric("Steps completed", f"{run['usage']['steps_completed']} / {len(run['step_results'])}")
    cols[3].metric("Tokens", f"{run['usage']['input_tokens'] + run['usage']['output_tokens']:,}")
    if run["error"]:
        st.error(run["error"], icon="❌")
    if run["final_output"]:
        st.markdown("#### Result")
        with st.container(border=True):
            st.markdown(run["final_output"].get("text", ""))
    st.markdown("#### Steps")
    for step in run["step_results"]:
        extra = f" · {step['duration_ms']:,.0f} ms" if step.get("duration_ms") is not None else ""
        with st.expander(f"{status_label(step['status'])} · {step['name']}{extra}"):
            if step.get("error"):
                st.error(step["error"])
            if output := step.get("output"):
                st.markdown(output.get("text", ""))
                structured = {k: v for k, v in output.items() if k != "text"}
                if structured:
                    st.json(structured, expanded=False)
            elif step["status"] == "skipped":
                st.caption("The step's condition was false, so it did not run.")


def _history(wf: dict) -> None:
    runs = call(api.get, f"/workflows/{wf['id']}/runs", limit=20)
    if not runs or not runs["items"]:
        return
    with st.expander(f"Run history ({runs['total']})"):
        table = pd.DataFrame([{"Run": r["id"], "Status": status_label(r["status"]),
                               "Started": r["started_at"][:19].replace("T", " "),
                               "Duration (s)": round((r["duration_ms"] or 0) / 1000, 2),
                               "Error": r["error"] or ""} for r in runs["items"]])
        st.dataframe(table, hide_index=True, width="stretch")
        run_id = st.selectbox("Open a run", [r["id"] for r in runs["items"]], key=f"open-run-{wf['id']}")
        if st.button("Show run", key=f"show-run-{wf['id']}"):
            st.session_state[f"run_{wf['id']}"] = call(api.get, f"/workflows/runs/{run_id}")
            st.rerun()


# -------------------------------------------------------------------- builder ---
def _builder(workflows: list[dict]) -> None:
    st.markdown("Define a workflow as JSON. It is validated when you save: unknown step types, invalid "
                "settings, template errors and references to later steps are all reported.")
    custom = {w["id"]: w for w in workflows if not w["is_builtin"]}
    builtins = {w["id"]: w for w in workflows if w["is_builtin"]}

    c1, c2 = st.columns(2)
    with c1:
        mode = st.radio("Start from", ["New", "Edit a custom workflow"], horizontal=True,
                        disabled=not custom, key="builder-mode")
    editing = None
    if mode != "New" and custom:
        editing = c2.selectbox("Custom workflow", list(custom), format_func=lambda i: custom[i]["name"])
    source = custom[editing] if editing else TEMPLATE
    definition = {k: source[k] for k in ("name", "description", "input_label", "steps")}
    text = st.text_area("Definition (JSON)", json.dumps(definition, indent=2), height=380,
                        key=f"builder-json-{editing or 'new'}")

    b1, b2, b3 = st.columns(3)
    if b1.button("Save", type="primary", width="stretch"):
        try:
            spec = json.loads(text)
        except json.JSONDecodeError as exc:
            st.error(f"Invalid JSON: {exc}")
            return
        saved = (call(api.put, f"/workflows/{editing}", spec) if editing
                 else call(api.post, "/workflows", spec))
        if saved:
            st.session_state[KEY] = saved["id"]
            st.success(f"Saved '{saved['name']}'. Switch to the Run tab to try it.")
    if editing and b2.button("Delete", width="stretch"):
        if succeeded(api.delete, f"/workflows/{editing}"):
            st.rerun()
    if builtins:
        with b3.popover("Clone a built-in", width="stretch"):
            src = st.selectbox("Built-in", list(builtins), format_func=lambda i: builtins[i]["name"])
            if st.button("Clone"):
                cloned = call(api.post, f"/workflows/{src}/clone")
                if cloned:
                    st.success(f"Created '{cloned['name']}'. Choose it under *Edit a custom workflow*.")

    with st.expander("Step types reference"):
        st.markdown("Templates can use `input`, `previous` (the last step's output) and `steps.<id>` "
                    "(an earlier step's output). `when` is an expression such as "
                    "`steps.triage.urgency == 'high'`.")
        for t in call(api.get, "/workflows/step-types") or []:
            props = t["config_schema"].get("properties", {})
            config = ", ".join(f"`{k}`" for k in props) or "none"
            st.markdown(f"- **`{t['type']}`**: {t['description']} Config: {config}. "
                        f"Outputs: {', '.join(f'`{o}`' for o in t['outputs'])}.")
