"""shared UI callouts and plotly layout helpers for dashboard views."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

def takeaway_box(label: str, text: str) -> None:
    # render a highlighted key-takeaway callout below a chart or table
    st.info(f"**{label}:** {text}")

def caveat_box(label: str, text: str) -> None:
    # render an editorial methodological caveat inside a bordered container
    with st.container(border=True):
        st.markdown(f"**{label}**\n\n{text}")

def apply_clean_layout(
    figure: go.Figure,
    *,
    height: int,
    margin: dict | None = None,
    **kwargs
) -> go.Figure:
    # apply consistent transparent backgrounds, margins, and overrides to a plotly figure
    layout = {
        "height": height,
        "margin": margin or {"l": 10, "r": 10, "t": 30, "b": 10},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)"
    }
    layout.update(kwargs)
    figure.update_layout(**layout)
    return figure
