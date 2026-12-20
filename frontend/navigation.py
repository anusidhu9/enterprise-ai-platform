"""Page registry: builds the navigation and lets pages link to each other by url path."""

from __future__ import annotations

import streamlit as st

_pages: dict[str, st.Page] = {}


def build():
    from views import (
        analysis,
        assistant,
        content,
        documents,
        extraction,
        history,
        home,
        prompt_library,
        settings,
        usage,
        workflows,
    )

    def make(render, title: str, icon: str, path: str, default: bool = False) -> st.Page:
        _pages[path] = st.Page(render, title=title, icon=icon, url_path=path, default=default)
        return _pages[path]

    _pages.clear()
    return st.navigation({
        "": [make(home.render, "Home", "🏠", "home", default=True)],
        "AI tools": [
            make(assistant.render, "AI Assistant", "💬", "assistant"),
            make(content.render, "Content Studio", "✍️", "content"),
            make(extraction.render, "Information Extraction", "🔎", "extraction"),
        ],
        "Knowledge": [
            make(documents.render, "Document Intelligence", "📄", "documents"),
            make(analysis.render, "Data Analysis", "📊", "analysis"),
        ],
        "Automation": [
            make(workflows.render, "Workflows", "⚙️", "workflows"),
            make(prompt_library.render, "Prompt Library", "🧩", "prompts"),
        ],
        "Admin": [
            make(usage.render, "Usage Analytics", "📈", "usage"),
            make(history.render, "History", "🗂️", "history"),
            make(settings.render, "Settings", "🛠️", "settings"),
        ],
    })


def page(url_path: str) -> st.Page:
    return _pages[url_path]
