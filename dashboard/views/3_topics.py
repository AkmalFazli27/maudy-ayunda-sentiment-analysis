"""topics: lexical signals from TF-IDF, preprocessing symmetry, and query framing."""
import plotly.graph_objects as go
import streamlit as st

from lib.artifacts import load
from lib.components import apply_clean_layout, caveat_box, takeaway_box
from lib.i18n import LABEL_COLOR, LABEL_ORDER, fmt_int, label_name, t

topics = load("topics")
features = topics["features"]
feature_meta = topics["feature_meta"]
queries = topics["queries"]
framing_summary = topics["framing_summary"]

def feature_chart(rows: list[dict], label: str) -> go.Figure:
    ordered = sorted(rows, key=lambda row: row["weight"])
    max_weight = max((row["weight"] for row in ordered), default=1.0)

    figure = go.Figure(
        go.Bar(
            y=[row["term"] for row in ordered],
            x=[row["weight"] for row in ordered],
            orientation="h",
            marker_color=LABEL_COLOR[label],
            text=[f"{row['weight']:.2f}" for row in ordered],
            textposition="outside",
            customdata=[[row["rank"], row["kind"]] for row in ordered],
            hovertemplate=(
                "%{y} (%{customdata[1]}, rank #%{customdata[0]}): "
                "%{x:.4f}<extra></extra>"
            )
        )
    )
    return apply_clean_layout(
        figure,
        height=max(260, 24 * len(ordered) + 60),
        margin=dict(l=10, r=45, t=20, b=10),
        bargap=0.3,
        xaxis=dict(
            range=[0, max_weight * 1.22],
            title=t("topics.features.weight_axis"),
        ),
        yaxis=dict(title=None),
        showlegend=False
    )


def framing_yield_chart(rows: list[dict]) -> go.Figure:
    ordered = sorted(rows, key=lambda row: row["modeled"])
    names = [t(f"topics.framing.cat.{row['framing']}") for row in ordered]
    max_items = max((row["collected"] for row in ordered), default=1)

    figure = go.Figure()
    figure.add_bar(
        y=names,
        x=[row["collected"] for row in ordered],
        name=t("topics.framing.collected"),
        orientation="h",
        marker_color="#94A3B8",
        customdata=[[row["batches"], row["yield_pct"]] for row in ordered],
        hovertemplate=(
            "%{x:,} rows across %{customdata[0]} queries<extra>%{fullData.name}</extra>"
        )
    )
    figure.add_bar(
        y=names,
        x=[row["modeled"] for row in ordered],
        name=t("topics.framing.modeled"),
        orientation="h",
        marker_color="#4C78A8",
        customdata=[[row["batches"], row["yield_pct"]] for row in ordered],
        hovertemplate=(
            "%{x:,} rows (%{customdata[1]:.1f}% yield, %{customdata[0]} queries)"
            "<extra>%{fullData.name}</extra>"
        )
    )
    return apply_clean_layout(
        figure,
        height=340,
        margin=dict(l=10, r=20, t=35, b=10),
        barmode="group",
        bargap=0.28,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        xaxis=dict(range=[0, max_items * 1.1], title=None),
        yaxis=dict(title=None),
        hovermode="y unified"
    )


st.title(t("topics.title"))
st.markdown(t("topics.lede"))

st.subheader(t("topics.features.title"))
top_n = st.slider(t("topics.features.top_n"), min_value=5, max_value=15, value=12)

cols = st.columns(len(LABEL_ORDER))
for col, label in zip(cols, LABEL_ORDER):
    class_rows = [
        row for row in features if row["label"] == label and row["rank"] <= top_n
    ]
    with col:
        st.markdown(f"**{label_name(label)}**")
        st.plotly_chart(feature_chart(class_rows, label), width="stretch")

st.caption(
    t(
        "topics.features.caption",
        model=feature_meta["model"],
        c=feature_meta["C"],
        min_df=feature_meta["min_df"],
        word_count=fmt_int(feature_meta["word_count"]),
        total=fmt_int(feature_meta["total_exported"])
    )
)
takeaway_box(t("common.takeaway"), t("topics.features.takeaway"))

st.subheader(t("topics.prep.title"))
st.caption(t("topics.prep.caption"))
prep_left, prep_right = st.columns(2)
with prep_left:
    with st.container(border=True):
        st.markdown(f"**{t('topics.prep.applied_title')}**")
        st.markdown(t("topics.prep.applied_items"))
with prep_right:
    with st.container(border=True):
        st.markdown(f"**{t('topics.prep.kept_title')}**")
        st.markdown(t("topics.prep.kept_items"))

st.subheader(t("topics.framing.title"))
st.plotly_chart(framing_yield_chart(framing_summary), width="stretch")
st.caption(t("topics.framing.caption"))
caveat_box(t("common.caveat"), t("topics.framing.caveat"))

framing_options = ["all"] + [row["framing"] for row in framing_summary]
selected_framing = st.selectbox(
    t("topics.framing.filter"),
    options=framing_options,
    format_func=lambda code: (
        t("topics.framing.all") if code == "all" else t(f"topics.framing.cat.{code}")
    )
)

filtered_queries = (
    queries
    if selected_framing == "all"
    else [row for row in queries if row["framing"] == selected_framing]
)

st.dataframe(
    [
        {
            "batch": row["batch"],
            "framing": t(f"topics.framing.cat.{row['framing']}"),
            "query": row["query"],
            "collected": row["items"],
            "labeled": row["labeled"],
            "modeled": row["modeled"],
            "yield_pct": row["yield_pct"],
            "capped": row["capped"]
        }
        for row in filtered_queries
    ],
    hide_index=True,
    width="stretch",
    height=380,
    column_config={
        "batch": st.column_config.TextColumn(t("topics.table.batch"), width="small"),
        "framing": st.column_config.TextColumn(t("topics.table.framing"), width="medium"),
        "query": st.column_config.TextColumn(t("topics.table.query"), width="large"),
        "collected": st.column_config.NumberColumn(t("topics.table.collected"), format="%d"),
        "labeled": st.column_config.NumberColumn(t("topics.table.labeled"), format="%d"),
        "modeled": st.column_config.NumberColumn(t("topics.table.modeled"), format="%d"),
        "yield_pct": st.column_config.NumberColumn(t("topics.table.yield"), format="%.1f%%"),
        "capped": st.column_config.CheckboxColumn(t("topics.table.capped"))
    }
)
