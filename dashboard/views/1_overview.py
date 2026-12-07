"""overview: what the corpus contains and how it was collected."""
import plotly.graph_objects as go
import streamlit as st

from lib.artifacts import load
from lib.components import apply_clean_layout, caveat_box, takeaway_box
from lib.i18n import (
    LABEL_COLOR,
    LABEL_ORDER,
    fmt_int,
    group_name,
    label_name,
    t
)

overview = load("overview")
kpis = overview["kpis"]
composition = overview["composition"]
unlisted = overview["unlisted_batches"]
sampling = overview["sampling"]
funnel = overview["funnel"]
pipeline_stages = overview["pipeline_stages"]
daily_timeline = overview["daily_timeline"]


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
    for field, label in zip(fields, LABEL_ORDER):
        figure.add_bar(
            y=names,
            x=[row[field] for row in ordered],
            name=label_name(label),
            orientation="h",
            marker_color=LABEL_COLOR[label],
            customdata=[[fmt_int(row[size])] for row in ordered],
            hovertemplate="%{x:.1f}% of %{customdata[0]} rows<extra>%{fullData.name}</extra>"
        )

    return apply_clean_layout(
        figure,
        height=380,
        barmode="stack",
        bargap=0.35,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        xaxis=dict(range=[0, 100], ticksuffix="%", title=None),
        yaxis=dict(title=None),
        hovermode="y unified",
    )


def funnel_chart(stages: list[dict]) -> go.Figure:
    ordered = list(reversed(stages))
    labels = [t(f"overview.stage.{row['stage']}") for row in ordered]
    values = [row["n"] for row in ordered]
    max_n = max(values) if values else 1

    figure = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker_color="#4C78A8",
            text=[fmt_int(v) for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:,} rows<extra></extra>",
        )
    )
    return apply_clean_layout(
        figure,
        height=280,
        margin=dict(l=10, r=45, t=20, b=10),
        bargap=0.35,
        xaxis=dict(range=[0, max_n * 1.18], title=None, showgrid=True),
        yaxis=dict(title=None),
        showlegend=False,
    )


def timeline_chart(rows: list[dict]) -> go.Figure:
    dates = [row["date"] for row in rows]
    figure = go.Figure()
    for label in LABEL_ORDER:
        figure.add_bar(
            x=dates,
            y=[row[label] for row in rows],
            name=label_name(label),
            marker_color=LABEL_COLOR[label],
            hovertemplate="%{x}: %{y} rows<extra>%{fullData.name}</extra>",
        )

    figure.add_trace(
        go.Scatter(
            x=dates,
            y=[row["pct_negative"] for row in rows],
            name=t("overview.timeline.neg_line"),
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#1F2937", width=2, dash="dot"),
            marker=dict(size=6, color="#1F2937"),
            hovertemplate="%{x}: %{y:.1f}%<extra>%{fullData.name}</extra>",
        )
    )

    return apply_clean_layout(
        figure,
        height=310,
        margin=dict(l=10, r=45, t=40, b=10),
        barmode="stack",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=None, type="category"),
        yaxis=dict(title=t("overview.timeline.tweets_axis")),
        yaxis2=dict(
            title=t("overview.timeline.neg_axis"),
            overlaying="y",
            side="right",
            range=[0, 105],
            ticksuffix="%",
            showgrid=False,
        ),
        hovermode="x unified",
    )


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

with st.container(border=True):
    st.subheader(t("overview.context.title"))
    st.markdown(t("overview.context.body"))
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown(f"**{t('overview.takeaway.sampling.title')}**")
            st.markdown(t("overview.takeaway.sampling.body"))
    with c2:
        with st.container(border=True):
            st.markdown(f"**{t('overview.takeaway.discourse.title')}**")
            st.markdown(t("overview.takeaway.discourse.body"))
    with c3:
        with st.container(border=True):
            st.markdown(f"**{t('overview.takeaway.modeling.title')}**")
            st.markdown(t("overview.takeaway.modeling.body"))

st.subheader(t("overview.hero.title"))
confident = st.toggle(
    t("overview.toggle.confident"),
    value=False,
    help=t("overview.toggle.help")
)
st.plotly_chart(composition_chart(composition, confident), width="stretch")
st.caption(t("overview.hero.caption"))

shown_count = sum(row["n"] for row in composition)
st.caption(
    t(
        "overview.hero.coverage",
        shown=fmt_int(shown_count),
        total=fmt_int(kpis["tweets"]),
        other=fmt_int(unlisted["n"]),
    )
)

suffix = "_confident" if confident else ""
field = f"neg{suffix}"
high = max(composition, key=lambda row: row[field])
low = min(composition, key=lambda row: row[field])
takeaway_box(
    t("common.takeaway"),
    t(
        "overview.reading",
        high=high[field],
        high_group=group_name(high["group"]),
        low=low[field],
        low_group=group_name(low["group"])
    ),
)

with st.expander(t("overview.unlisted.title", count=fmt_int(unlisted["n"]))):
    st.markdown(
        t(
            "overview.unlisted.summary",
            neg=unlisted[f"neg{suffix}"],
            n_conf=fmt_int(unlisted["n_confident"]),
        )
    )
    st.dataframe(
        unlisted["batches"],
        hide_index=True,
        width="stretch",
        column_config={
            "batch": st.column_config.TextColumn(t("overview.unlisted.batch"), width="medium"),
            "n": st.column_config.NumberColumn(t("overview.unlisted.rows"), format="%d"),
            "neg": st.column_config.NumberColumn(t("overview.unlisted.neg"), format="%.1f%%"),
            "net": st.column_config.NumberColumn(t("overview.unlisted.net"), format="%.1f%%"),
            "pos": st.column_config.NumberColumn(t("overview.unlisted.pos"), format="%.1f%%"),
        },
    )

left_col, right_col = st.columns(2)
with left_col:
    st.subheader(t("overview.funnel.title"))
    st.plotly_chart(funnel_chart(pipeline_stages["stages"]), width="stretch")
    st.caption(t("overview.funnel.caption"))
    split_info = pipeline_stages["split"]
    st.markdown(
        t(
            "overview.funnel.split_note",
            uncertain=fmt_int(split_info["uncertain_excluded"]),
            groups_total=fmt_int(split_info["groups_total"]),
            max_size=fmt_int(split_info["max_group_size"]),
            train=fmt_int(split_info["train"]),
            groups_train=fmt_int(split_info["groups_train"]),
            test=fmt_int(split_info["test"]),
            groups_test=fmt_int(split_info["groups_test"]),
        )
    )

with right_col:
    st.subheader(t("overview.timeline.title", dates=kpis["date_range"]))
    st.plotly_chart(timeline_chart(daily_timeline), width="stretch")
    st.caption(t("overview.timeline.caption"))
    caveat_box(t("common.caveat"), t("overview.timeline.caveat"))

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
    for idx in range(1, 5):
        st.markdown(f"- {t(f'overview.notes.{idx}')}")
