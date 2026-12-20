"""Shared page building blocks."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, TypeVar

import streamlit as st

from api_client import ApiError

T = TypeVar("T")

STATUS = {  # status is never colour alone: icon + label
    "completed": ("✅", "Completed"), "failed": ("❌", "Failed"), "skipped": ("⏭️", "Skipped"),
    "not_run": ("⏸️", "Not run"), "running": ("⏳", "Running"), "pending": ("⏳", "Pending"),
}


def header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)


def call(fn: Callable[..., T], *args: Any, spinner: str | None = None, **kwargs: Any) -> T | None:
    """Run an API call; show the backend's error message instead of raising."""
    try:
        if spinner:
            with st.spinner(spinner):
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)
    except ApiError as exc:
        st.error(exc.describe(), icon="⚠️")
        return None


def succeeded(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
    """Like ``call`` for actions without a useful result (e.g. delete): True when it worked."""
    try:
        fn(*args, **kwargs)
        return True
    except ApiError as exc:
        st.error(exc.describe(), icon="⚠️")
        return False


def usage_caption(usage: dict[str, Any] | None) -> None:
    if not usage:
        return
    approx = " (estimated)" if usage.get("tokens_estimated") else ""
    st.caption(f"{usage['provider']} · {usage['model']} · {usage['input_tokens']:,} in / "
               f"{usage['output_tokens']:,} out tokens{approx} · {fmt_duration(usage['latency_ms'])}")


def status_label(status: str) -> str:
    icon, label = STATUS.get(status, ("•", status.replace("_", " ").title()))
    return f"{icon} {label}"


def bullet_list(title: str, items: list[str], empty: str = "None found.") -> None:
    st.markdown(f"**{title}**")
    if items:
        st.markdown("\n".join(f"- {i}" for i in items))
    else:
        st.caption(empty)


def download_buttons(name: str, text: str | None = None, data: Any = None, key: str | None = None) -> None:
    cols = st.columns(2)
    if text is not None:
        cols[0].download_button("Download as Markdown", text, file_name=f"{name}.md",
                                mime="text/markdown", key=f"{key or name}-md", width="stretch")
    if data is not None:
        cols[1].download_button("Download as JSON", json.dumps(data, indent=2, ensure_ascii=False),
                                file_name=f"{name}.json", mime="application/json",
                                key=f"{key or name}-json", width="stretch")


def lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def fmt_duration(ms: float | None) -> str:
    """Milliseconds below one second, seconds above: local models take tens of seconds."""
    ms = ms or 0
    return f"{ms:,.0f} ms" if ms < 1000 else f"{ms / 1000:,.1f} s"


def fmt_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:,.{digits}f}".rstrip("0").rstrip(".") if abs(value) < 1e15 else f"{value:.3g}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)
