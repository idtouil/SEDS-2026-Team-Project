"""Small shared helpers for Plotly figures and formatting."""
from __future__ import annotations

import plotly.graph_objects as go

from src.config import FONT_FAMILY, NAVY, PALETTE


def style_figure(fig: go.Figure, title: str | None = None, height: int | None = None, **layout) -> go.Figure:
    """Apply the dashboard's consistent Plotly layout."""
    updates = dict(
        template="plotly_white",
        font=dict(family=FONT_FAMILY, color="#1F2937", size=13),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        colorway=PALETTE,
        margin=dict(l=20, r=20, t=64 if title else 30, b=20),
        hoverlabel=dict(font=dict(family=FONT_FAMILY, size=12)),
    )
    if title:
        updates["title"] = dict(text=title, x=0.01, xanchor="left", font=dict(size=16, color=NAVY))
    if height:
        updates["height"] = height
    updates.update(layout)
    fig.update_layout(**updates)
    return fig


def empty_figure(message: str, height: int = 340) -> go.Figure:
    """A figure that clearly says that the current filters return no data."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(family=FONT_FAMILY, size=15, color="#4B5563"),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig


def format_int(value: int | float) -> str:
    """Format an integer with thousands separators."""
    return f"{int(round(value)):,}"
