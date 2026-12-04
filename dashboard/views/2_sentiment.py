"""sentiment: does the gap survive, and do the words explain it?"""
import plotly.graph_objects as go
import streamlit as st

from lib.artifacts import load
from lib.components import apply_clean_layout, takeaway_box
from lib.i18n import LABEL_COLOR, fmt_int, group_name, label_name, t

overview = load("overview")
sentiment = load("sentiment")
matrix = sentiment["matrix"]
keywords = sentiment["keyword_contrast"]
review_reasons = sentiment["review_reasons"]
imbalance = sentiment["imbalance_summary"]
samples = sentiment["sample_tweets"]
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

    return apply_clean_layout(
        figure,
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        xaxis=dict(range=[0, 100], ticksuffix="%", title=None),
        yaxis=dict(
            range=[-0.6, len(ordered) - 0.4],
            tickmode="array",
            tickvals=positions,
            ticktext=names,
            title=None
        ),
    )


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

    return apply_clean_layout(
        figure,
        height=300,
        xaxis=dict(range=[-65, 30], ticksuffix=" pp", title=None),
        yaxis=dict(
            range=[-0.6, len(ordered) - 0.4],
            tickmode="array",
            tickvals=positions,
            ticktext=names,
            title=None
        ),
        showlegend=False,
    )


def imbalance_chart(summary: dict) -> go.Figure:
    modeling = summary["modeling"]
    categories = [
        (t("sentiment.imbalance.uncertain"), summary["uncertain_excluded"], "#CBD5E1"),
        (label_name("positive"), modeling["positive"], LABEL_COLOR["positive"]),
        (label_name("netral"), modeling["netral"], LABEL_COLOR["netral"]),
        (label_name("negative"), modeling["negative"], LABEL_COLOR["negative"])
    ]
    labels = [item[0] for item in categories]
    values = [item[1] for item in categories]
    colors = [item[2] for item in categories]
    max_val = max(values) if values else 1

    figure = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker_color=colors,
            text=[fmt_int(v) for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:,} rows<extra></extra>"
        )
    )
    return apply_clean_layout(
        figure,
        height=250,
        margin=dict(l=10, r=45, t=20, b=10),
        bargap=0.35,
        xaxis=dict(range=[0, max_val * 1.18], title=None),
        yaxis=dict(title=None),
        showlegend=False
    )


st.title(t("sentiment.title"))
st.markdown(t("sentiment.lede"))

st.subheader(t("sentiment.confidence.title"))
st.plotly_chart(confidence_chart(matrix), width="stretch")
st.caption(t("sentiment.confidence.caption"))

most_flagged = max(matrix, key=lambda row: row["pct_needs_review"])
lowest_confident = min(composition.values(), key=lambda row: row["neg_confident"])
takeaway_box(
    t("common.takeaway"),
    t(
        "sentiment.confidence.reading",
        group=group_name(most_flagged["group"]),
        flagged=most_flagged["pct_needs_review"],
        low=lowest_confident["neg_confident"]
    ),
)

no_maudy_count = next(
    (row["count"] for row in review_reasons if row["reason"] == "no_maudy_but_has_issue"),
    0,
)
with st.expander(t("sentiment.qc.title")):
    st.markdown(
        t(
            "sentiment.qc.body",
            no_maudy=fmt_int(no_maudy_count),
            group=group_name(most_flagged["group"])
        )
    )
    st.dataframe(
        [
            {
                "reason": t(f"sentiment.qc.reason.{row['reason']}"),
                "count": row["count"]
            }
            for row in review_reasons
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "reason": st.column_config.TextColumn(t("sentiment.qc.reason_col"), width="large"),
            "count": st.column_config.NumberColumn(t("sentiment.qc.count_col"), format="%d")
        },
    )

st.subheader(t("sentiment.keyword.title"))
st.plotly_chart(keyword_chart(keywords), width="stretch")
st.caption(t("sentiment.keyword.caption"))
takeaway_box(t("common.takeaway"), t("sentiment.keyword.reading"))

st.subheader(t("sentiment.matrix.title"))
st.dataframe(
    [
        {
            "group": group_name(row["group"]),
            "rows": row["n"],
            "neg": row["share"]["negative"],
            "net": row["share"]["netral"],
            "pos": row["share"]["positive"],
            "counts": (
                f"{fmt_int(row['counts']['negative'])} / "
                f"{fmt_int(row['counts']['netral'])} / "
                f"{fmt_int(row['counts']['positive'])}"
            ),
            "flagged": row["pct_needs_review"]
        }
        for row in matrix
    ],
    hide_index=True,
    width="stretch",
    column_config={
        "group": st.column_config.TextColumn(t("sentiment.matrix.group"), width="medium"),
        "rows": st.column_config.NumberColumn(t("sentiment.matrix.rows"), format="%d"),
        "neg": st.column_config.NumberColumn(t("sentiment.matrix.neg"), format="%.1f%%"),
        "net": st.column_config.NumberColumn(t("sentiment.matrix.net"), format="%.1f%%"),
        "pos": st.column_config.NumberColumn(t("sentiment.matrix.pos"), format="%.1f%%"),
        "counts": st.column_config.TextColumn(t("sentiment.matrix.counts"), width="medium"),
        "flagged": st.column_config.NumberColumn(t("sentiment.matrix.flagged"), format="%.1f%%")
    },
)

st.subheader(t("sentiment.imbalance.title"))
st.plotly_chart(imbalance_chart(imbalance), width="stretch")
st.caption(t("sentiment.imbalance.caption"))
takeaway_box(
    t("common.takeaway"),
    t(
        "sentiment.imbalance.takeaway",
        pos_n=fmt_int(imbalance["modeling"]["positive"]),
        pos_train=fmt_int(imbalance["train"]["positive"]),
        pos_test=fmt_int(imbalance["test"]["positive"])
    ),
)

st.subheader(t("sentiment.samples.title"))
st.caption(t("sentiment.samples.caption"))
for start in range(0, len(samples), 2):
    cols = st.columns(2)
    for col, item in zip(cols, samples[start : start + 2]):
        with col:
            with st.container(border=True):
                flag_text = (
                    t("sentiment.samples.flagged_yes")
                    if item["needs_review"]
                    else t("sentiment.samples.flagged_no")
                )
                st.markdown(f"**{t('sentiment.samples.role.' + item['role'])}**")
                st.caption(
                    f"{label_name(item['label'])} · "
                    f"{t('sentiment.samples.batch')}: `{item['source_batch']}` · "
                    f"{flag_text}"
                )
                st.markdown(f"> {item['text_clean']}")
