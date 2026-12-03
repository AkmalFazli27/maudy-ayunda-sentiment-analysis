"""overview: what the corpus contains and how it was collected."""
import plotly.graph_objects as go
import streamlit as st

from lib.artifacts import load
from lib.i18n import (
    LABEL_COLOR,
    fmt_int,
    group_name,
    label_name,
    t
)

overview = load("overview")
kpis = overview["kpis"]
composition = overview["composition"]
sampling = overview["sampling"]
funnel = overview["funnel"]


def composition_chart(rows: list[dict], confident: bool) -> go.Figure:
    suffix = "_confident" if confident else ""
    fields = [f"neg{suffix}", f"net{suffix}", f"pos{suffix}"]
    size = "n_confident" if confident else "n"
    ordered = sorted(rows, key=lambda row: row[fields[0]])
    names = [
        f"{group_name(row['group'])} · n={fmt_int(row[size])}"
        for row in ordered
    ]

    figure = go.Figure()
    for field, label in zip(fields, ["negative", "netral", "positive"]):
        figure.add_bar(
            y=names,
            x=[row[field] for row in ordered],
            name=label_name(label),
            orientation="h",
            marker_color=LABEL_COLOR[label],
            customdata=[[fmt_int(row[size])] for row in ordered],
            hovertemplate="%{x:.1f}% of %{customdata[0]} rows<extra>%{fullData.name}</extra>"
        )

    figure.update_layout(
        barmode="stack",
        bargap=0.35,
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        xaxis=dict(range=[0, 100], ticksuffix="%", title=None),
        yaxis=dict(title=None),
        hovermode="y unified"
    )
    return figure


st.title(t("overview.title"))
st.markdown(t("overview.lede"))

first, second, third, fourth = st.columns(4)
first.metric(t("overview.kpi.tweets"), fmt_int(kpis["tweets"]))
second.metric(t("overview.kpi.negative"), f"{kpis['pct_negative']:.1f}%")
third.metric(
    t("overview.kpi.queries"),
    fmt_int(kpis["queries"]),
    help=t("overview.kpi.queries_help")
)
fourth.metric(
    t("overview.kpi.flagged"),
    fmt_int(kpis["needs_review"]),
    help=t("overview.kpi.flagged_help")
)
st.caption(
    t("overview.range", dates=kpis["date_range"], batches=fmt_int(kpis["batches"]))
)

st.subheader(t("overview.hero.title"))
confident = st.toggle(
    t("overview.toggle.confident"),
    value=False,
    help=t("overview.toggle.help")
)
st.plotly_chart(composition_chart(composition, confident), width="stretch")
st.caption(t("overview.hero.caption"))

suffix = "_confident" if confident else ""
field = f"neg{suffix}"
high = max(composition, key=lambda row: row[field])
low = min(composition, key=lambda row: row[field])
st.markdown(
    t(
        "overview.reading",
        high=high[field],
        high_group=group_name(high["group"]),
        low=low[field],
        low_group=group_name(low["group"])
    )
)

with st.expander(t("overview.sampling.title")):
    st.caption(
        t(
            "overview.sampling.caption",
            collected=fmt_int(funnel["collected"]),
            labeled=fmt_int(funnel["labeled"]),
            modeled=fmt_int(funnel["modeled"])
        )
    )
    st.dataframe(
        [
            {
                "batch": row["batch"],
                "query": row["query"],
                "cap": row["max_items"],
                "collected": row["collected"],
                "labeled": row["labeled"],
                "modeled": row["modeled"],
                "capped": row["capped"]
            }
            for row in sampling
        ],
        hide_index=True,
        width="stretch",
        height=430,
        column_config={
            "batch": st.column_config.TextColumn(t("overview.sampling.batch"), width="small"),
            "query": st.column_config.TextColumn(t("overview.sampling.query"), width="large"),
            "cap": st.column_config.NumberColumn(t("overview.sampling.cap"), format="%d"),
            "collected": st.column_config.NumberColumn(t("overview.sampling.collected"), format="%d"),
            "labeled": st.column_config.NumberColumn(t("overview.sampling.labeled"), format="%d"),
            "modeled": st.column_config.NumberColumn(t("overview.sampling.modeled"), format="%d"),
            "capped": st.column_config.CheckboxColumn(t("overview.sampling.capped"))
        }
    )

with st.expander(t("overview.notes.title")):
    for note in overview["method_notes"]:
        st.markdown(f"- {note}")