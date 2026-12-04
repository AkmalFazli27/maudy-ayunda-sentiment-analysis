"""sentiment: does the gap survive, and do the words explain it?"""
import plotly.graph_objects as go
import streamlit as st

from lib.artifacts import load
from lib.i18n import fmt_int, group_name, label_name, t

overview = load("overview")
sentiment = load("sentiment")
matrix = sentiment["matrix"]
keywords = sentiment["keyword_contrast"]
composition = {row["group"]: row for row in overview["composition"]}

def confidence_chart(rows: list[dict]) -> go.Figure:
    ordered = sorted(rows, key=lambda row: row["share"]["negative"])
    names = [
        f"{group_name(row['group'])} · {fmt_int(row['n'])} → "
        f"{fmt_int(composition[row['group']]['n_confident'])}"
        for row in ordered
    ]
    positions = list(range(len(ordered)))

    figure = go.Figure()
    for index, row in enumerate(ordered):
        figure.add_shape(
            type="line",
            x0=row["share"]["negative"],
            x1=composition[row["group"]]["neg_confident"],
            y0=index,
            y1=index,
            line=dict(color="#B0B0B0", width=2)
        )

    figure.add_trace(
        go.Scatter(
            x=[row["share"]["negative"] for row in ordered],
            y=positions,
            mode="markers",
            marker=dict(size=11, color="#333333"),
            name=t("sentiment.all_labels"),
            customdata=[[fmt_int(row["n"])] for row in ordered],
            hovertemplate="%{x:.1f}% of %{customdata[0]} rows<extra></extra>"
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[composition[row["group"]]["neg_confident"] for row in ordered],
            y=positions,
            mode="markers",
            marker=dict(size=10, color="#FFFFFF", line=dict(color="#333333", width=2)),
            name=t("sentiment.confident_labels"),
            customdata=[
                [fmt_int(composition[row["group"]]["n_confident"])]
                for row in ordered
            ],
            hovertemplate="%{x:.1f}% of %{customdata[0]} rows<extra></extra>"
        )
    )

    figure.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        xaxis=dict(range=[0, 100], ticksuffix="%", title=None),
        yaxis=dict(
            range=[-0.6, len(ordered) - 0.4],
            tickmode="array",
            tickvals=positions,
            ticktext=names,
            title=None
        )
    )
    return figure

def keyword_chart(rows: list[dict]) -> go.Figure:
    ordered = sorted(rows, key=lambda row: row["delta"])
    names = [
        f"{row['term']} · {row['delta']:+.1f} pp"
        for row in ordered
    ]
    positions = list(range(len(ordered)))

    figure = go.Figure()
    figure.add_shape(
        type="line",
        x0=0,
        x1=0,
        y0=-0.6,
        y1=len(ordered) - 0.4,
        line=dict(color="#999999", width=1, dash="dash")
    )
    for index, row in enumerate(ordered):
        figure.add_shape(
            type="line",
            x0=row["delta_min"],
            x1=row["delta_max"],
            y0=index,
            y1=index,
            line=dict(color="#4C78A8", width=6)
        )

    figure.add_trace(
        go.Scatter(
            x=[(row["delta_min"] + row["delta_max"]) / 2 for row in ordered],
            y=positions,
            mode="markers",
            marker=dict(size=14, color="rgba(0,0,0,0)"),
            showlegend=False,
            customdata=[
                [
                    row["batches_compared"],
                    row["with_n"],
                    row["with_neg"],
                    row["without_n"],
                    row["without_neg"]
                ]
                for row in ordered
            ],
            hovertemplate=(
                "with %{customdata[1]} rows: %{customdata[2]:.1f}%<br>"
                "without %{customdata[3]} rows: %{customdata[4]:.1f}%<br>"
                "%{customdata[0]} batches compared<extra></extra>"
            )
        )
    )

    figure.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(range=[-65, 30], ticksuffix=" pp", title=None),
        yaxis=dict(
            range=[-0.6, len(ordered) - 0.4],
            tickmode="array",
            tickvals=positions,
            ticktext=names,
            title=None
        ),
        showlegend=False
    )
    return figure