"""Prompt Library: browse templates, preview and test them, manage custom ones, and a playground."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

import api_client as api
from components.ui import call, header, succeeded, usage_caption

KEY = "prompt_selected"
DRAFT = {
    "key": "my.headline",
    "name": "Headline writer",
    "category": "marketing",
    "description": "Writes a headline for a piece of text.",
    "task": "generate",
    "system_prompt": "You write short, accurate headlines.",
    "user_prompt": "Write a {{ tone }} headline for:\n<text>\n{{ text }}\n</text>",
    "parameters": [
        {"name": "text", "type": "text"},
        {"name": "tone", "type": "enum", "options": ["bold", "calm"], "default": "bold"},
    ],
}
SPEC_FIELDS = ("key", "name", "category", "description", "task", "system_prompt", "user_prompt", "parameters")


def render() -> None:
    header("Prompt Library", "Every AI feature runs on a versioned prompt template. Inspect them, preview the "
                             "exact prompt, test with your own inputs, or build your own.")
    library, playground = st.tabs(["Library", "Playground"])
    with library:
        _library()
    with playground:
        _playground()


def _library() -> None:
    cats = call(api.get, "/prompts/categories") or []
    c1, c2, c3 = st.columns([1, 2, 1])
    category = c1.selectbox("Category", [None] + [c["category"] for c in cats],
                            format_func=lambda c: "All" if c is None else c.title())
    search = c2.text_input("Search", placeholder="name, key or description")
    origin = c3.selectbox("Origin", [None, True, False],
                          format_func=lambda v: {None: "All", True: "Built-in", False: "Custom"}[v])
    templates = call(api.get, "/prompts", category=category, search=search or None, builtin=origin) or []
    if not templates:
        st.caption("No templates match.")
        return
    keys = [t["key"] for t in templates]
    current = st.session_state.get(KEY)
    key = st.selectbox("Template", keys, index=keys.index(current) if current in keys else 0,
                       format_func=lambda k: next(f"{t['name']} ({k})" for t in templates if t["key"] == k))
    st.session_state[KEY] = key
    tpl = next(t for t in templates if t["key"] == key)

    st.markdown(f"### {tpl['name']}")
    st.caption(f"`{tpl['key']}` · {tpl['category']} · task: {tpl['task']} · version {tpl['version']} · "
               + ("⭐ built-in (read-only)" if tpl["is_builtin"] else "✏️ custom"))
    st.markdown(tpl["description"] or "")
    view, test, manage = st.tabs(["Template", "Try it", "Manage"])
    with view:
        if tpl["system_prompt"]:
            st.markdown("**System prompt**")
            st.code(tpl["system_prompt"], language="jinja2", wrap_lines=True)
        st.markdown("**User prompt**")
        st.code(tpl["user_prompt"], language="jinja2", wrap_lines=True)
        if tpl["parameters"]:
            st.markdown("**Parameters**")
            st.dataframe(pd.DataFrame(tpl["parameters"]), hide_index=True, width="stretch")
    with test:
        _try(tpl)
    with manage:
        _manage(tpl)


def param_inputs(parameters: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    """One input widget per template parameter, chosen by its type."""
    values: dict[str, Any] = {}
    for p in parameters:
        label = p["name"] + ("" if p.get("required", True) else " (optional)")
        key, default, help_ = f"{prefix}-{p['name']}", p.get("default"), p.get("description") or None
        ptype = p.get("type", "string")
        if ptype == "enum" and p.get("options"):
            opts = p["options"]
            values[p["name"]] = st.selectbox(label, opts, index=opts.index(default) if default in opts else 0,
                                             key=key, help=help_)
        elif ptype == "boolean":
            values[p["name"]] = st.checkbox(label, value=bool(default), key=key, help=help_)
        elif ptype == "integer":
            values[p["name"]] = st.number_input(label, value=int(default or 0), step=1, key=key, help=help_)
        elif ptype == "text":
            values[p["name"]] = st.text_area(label, str(default or ""), height=140, key=key, help=help_)
        elif ptype == "list":
            raw = st.text_area(label + " - one per line, or a JSON array", height=90, key=key, help=help_)
            values[p["name"]] = _parse_list(raw)
        else:
            values[p["name"]] = st.text_input(label, str(default or ""), key=key, help=help_)
    return values


def _parse_list(raw: str) -> list[Any]:
    raw = raw.strip()
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            pass
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _try(tpl: dict) -> None:
    params = param_inputs(tpl["parameters"], f"try-{tpl['key']}")
    c1, c2 = st.columns(2)
    state = f"try_{tpl['key']}"
    if c1.button("Preview prompt", width="stretch"):
        st.session_state[state] = {"rendered": call(api.post, f"/prompts/{tpl['key']}/render", {"params": params})}
    if c2.button("Run with the model", type="primary", width="stretch"):
        st.session_state[state] = call(api.post, f"/prompts/{tpl['key']}/test", {"params": params},
                                       spinner="Running…")
    _show_result(st.session_state.get(state))


def _show_result(result: dict | None) -> None:
    if not result or not result.get("rendered"):
        return
    r = result["rendered"]
    with st.expander("Rendered prompt", expanded="output" not in result):
        if r["system"]:
            st.markdown("**System**")
            st.code(r["system"], language=None, wrap_lines=True)
        st.markdown("**User**")
        st.code(r["user"], language=None, wrap_lines=True)
    if "output" in result:
        st.markdown("**Output**")
        with st.container(border=True):
            st.markdown(result["output"])
        usage_caption(result["usage"])


def _manage(tpl: dict) -> None:
    with st.form(f"clone-{tpl['key']}"):
        st.markdown("**Clone**: make an editable copy")
        c1, c2 = st.columns(2)
        new_key = c1.text_input("New key (optional)", placeholder=f"{tpl['key']}-copy")
        new_name = c2.text_input("New name (optional)", placeholder=f"{tpl['name']} (copy)")
        if st.form_submit_button("Clone"):
            cloned = call(api.post, f"/prompts/{tpl['key']}/clone",
                          {"key": new_key or None, "name": new_name or None})
            if cloned:
                st.session_state[KEY] = cloned["key"]
                st.rerun()
    if tpl["is_builtin"]:
        st.caption("Built-in templates are maintained in code and cannot be edited or deleted.")
        return
    st.markdown("**Edit** (the version increases when anything changes)")
    spec = {k: tpl[k] for k in SPEC_FIELDS}
    text = st.text_area("Template (JSON)", json.dumps(spec, indent=2), height=360, key=f"edit-{tpl['key']}")
    c1, c2 = st.columns(2)
    if c1.button("Save changes", type="primary", width="stretch"):
        try:
            body = json.loads(text)
        except json.JSONDecodeError as exc:
            st.error(f"Invalid JSON: {exc}")
            return
        if call(api.put, f"/prompts/{tpl['key']}", body):
            st.rerun()
    if c2.button("Delete template", width="stretch") and succeeded(api.delete, f"/prompts/{tpl['key']}"):
        st.session_state.pop(KEY, None)
        st.rerun()


def _playground() -> None:
    st.markdown("Write a template and run it without saving. Parameters are declared in `parameters` and used "
                "in the prompts as `{{ name }}` (Jinja2).")
    text = st.text_area("Template (JSON)", json.dumps(DRAFT, indent=2), height=380, key="draft-json")
    try:
        spec = json.loads(text)
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON: {exc}")
        return
    if not isinstance(spec, dict) or not isinstance(spec.get("parameters", []), list):
        st.error("The template must be a JSON object with a 'parameters' list.")
        return
    st.markdown("**Inputs**")
    params = param_inputs([p for p in spec.get("parameters", []) if isinstance(p, dict) and p.get("name")],
                          "draft")
    c1, c2 = st.columns(2)
    if c1.button("Run draft", type="primary", width="stretch"):
        st.session_state["draft_result"] = call(api.post, "/prompts/draft/test",
                                                {"template": spec, "params": params}, spinner="Running…")
    if c2.button("Save to library", width="stretch"):
        saved = call(api.post, "/prompts", spec)
        if saved:
            st.session_state[KEY] = saved["key"]
            st.success(f"Saved as `{saved['key']}`; find it in the Library tab.")
    _show_result(st.session_state.get("draft_result"))
