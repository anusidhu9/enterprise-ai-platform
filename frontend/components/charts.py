"""Plotly chart helpers with one consistent, accessible style.

Conventions (from the data-viz method this project follows):

* one series -> one colour (``SERIES[0]``); categorical hues are assigned in a
  fixed order and follow the entity, never its rank;
* never two y-axes: different measures get separate charts;
* thin marks (2px lines, rounded bar ends), recessive hairline grid, no
  chart borders;
* every chart has hover tooltips and a "View data" table beside it, so no
  reading depends on colour alone.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Validated categorical order (adjacent-pair CVD-safe); slot 1 is the single-series colour.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRID = "rgba(128,128,128,0.18)"
AXIS_TEXT = "rgba(128,128,128,0.95)"


def _layout(fig: go.Figure, *, height: int = 320, x_title: str = "", y_title: str = "",
            legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin={"l": 8, "r": 20, "t": 12, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend, hovermode="x unified" if not legend else "closest",
        legend={"orientation": "h", "y": -0.2},
        font={"size": 13},
    )
    axis = {"gridcolor": GRID, "linecolor": GRID, "zeroline": False,
            "tickfont": {"color": AXIS_TEXT}, "title": {"font": {"color": AXIS_TEXT}}}
    fig.update_xaxes(**axis, title_text=x_title, showgrid=False)
    fig.update_yaxes(**axis, title_text=y_title, showgrid=True)
    return fig


def show(fig: go.Figure, data: pd.DataFrame | None = None, key: str | None = None) -> None:
    st.plotly_chart(fig, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
                    key=key)
    if data is not None:
        with st.expander("View data"):
            st.dataframe(data, hide_index=True, width="stretch")


def line(df: pd.DataFrame, x: str, y: str, *, y_title: str = "", x_title: str = "",
         area: bool = False, height: int = 300) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=df[x], y=df[y], mode="lines+markers" if len(df) <= 14 else "lines", cliponaxis=False,
        line={"width": 2, "color": SERIES[0]}, marker={"size": 8, "color": SERIES[0]},
        fill="tozeroy" if area else None, fillcolor="rgba(37,125,224,0.12)" if area else None,
        name=y_title or y, hovertemplate="%{y:,.4~g}<extra></extra>",
    ))
    return _layout(fig, height=height, x_title=x_title, y_title=y_title)


def bars(df: pd.DataFrame, label: str, value: str, *, value_title: str = "", horizontal: bool = True,
         height: int | None = None, color: str = SERIES[0], suffix: str = "") -> go.Figure:
    """Single-series ranked bars (one colour: bar length already shows magnitude)."""
    data = df.iloc[::-1] if horizontal else df  # largest on top
    kwargs = ({"x": data[value], "y": data[label], "orientation": "h"} if horizontal
              else {"x": data[label], "y": data[value]})
    fig = go.Figure(go.Bar(**kwargs, marker={"color": color, "cornerradius": 4},
                           hovertemplate=f"%{{{'y' if horizontal else 'x'}}}: "
                                         f"%{{{'x' if horizontal else 'y'}:,.4~g}}{suffix}<extra></extra>"))
    fig.update_layout(bargap=0.35)
    height = height or (max(200, 34 * len(df) + 40) if horizontal else 320)
    fig = _layout(fig, height=height, x_title=value_title if horizontal else "",
                  y_title="" if horizontal else value_title)
    if horizontal:  # value axis is x: grid on x, not y
        fig.update_xaxes(showgrid=True)
        fig.update_yaxes(showgrid=False)
    return fig


def histogram(edges: list[float], counts: list[int], title: str = "") -> go.Figure:
    mids = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:], strict=False)] or edges[:1]
    widths = [(b - a) for a, b in zip(edges[:-1], edges[1:], strict=False)] or [1]
    labels = [f"{a:,.4g} – {b:,.4g}" for a, b in zip(edges[:-1], edges[1:], strict=False)] or [str(edges[0])]
    fig = go.Figure(go.Bar(x=mids, y=counts, width=[w * 0.92 for w in widths], customdata=labels,
                           marker={"color": SERIES[0], "cornerradius": 3},
                           hovertemplate="%{customdata}<br>%{y:,} rows<extra></extra>"))
    return _layout(fig, height=220, x_title=title, y_title="Rows")

