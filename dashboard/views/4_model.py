"""model evaluation: hold-out test, CV experiments, error analysis, and live sandbox."""
import plotly.graph_objects as go
import streamlit as st

from lib.artifacts import load
from lib.components import apply_clean_layout, caveat_box, takeaway_box
from lib.i18n import LABEL_COLOR, LABEL_ORDER, fmt_int, label_name, t
from preprocessing.clean_text import clean_text

evaluation = load("evaluation")
cv_data = evaluation["cv"]
confusion_data = evaluation["confusion"]
test_data = evaluation["test"]
comparison = evaluation["comparison"]
protocol = evaluation["protocol"]
tfidf_cv = evaluation["tfidf_cv"]
tfidf_test = evaluation["tfidf_test"]
indobert_sweep = evaluation["indobert_sweep"]
train_curve = evaluation["train_curve"]
oof_vs_test = evaluation["oof_vs_test"]
error_analysis = evaluation["error_analysis"]
provenance = evaluation["demo_provenance"]

SANDBOX_PRESETS = [
    ("tone_deaf", "maudy ayunda benar-benar tone deaf, ngomongin mindfulness di tengah orang susah"),
    ("news", "Maudy Ayunda membahas pentingnya mindfulness dalam menghadapi berita buruk di podcast"),
    ("apology", "akhirnya ada yang mau minta maaf, terima kasih maudy ayunda"),
    ("sarcasm", "iya nih mindfulness, sementara rakyat napak tanah ya bagus banget")
]

def per_class_chart(rows: list[dict]) -> go.Figure:
    by_class = {row["class"]: row for row in rows}
    classes = [label_name(label) for label in LABEL_ORDER]
    tfidf_vals = [by_class[label]["tfidf_f1"] for label in LABEL_ORDER]
    bert_vals = [by_class[label]["indobert_f1"] for label in LABEL_ORDER]

    figure = go.Figure()
    figure.add_bar(
        x=classes,
        y=tfidf_vals,
        name=t("model.name.tfidf"),
        marker_color="#94A3B8",
        text=[f"{v:.3f}" for v in tfidf_vals],
        textposition="outside",
        hovertemplate="%{x}: %{y:.4f}<extra>%{fullData.name}</extra>"
    )
    figure.add_bar(
        x=classes,
        y=bert_vals,
        name=t("model.name.indobert"),
        marker_color="#2563EB",
        text=[f"{v:.3f}" for v in bert_vals],
        textposition="outside",
        hovertemplate="%{x}: %{y:.4f}<extra>%{fullData.name}</extra>"
    )
    return apply_clean_layout(
        figure,
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        barmode="group",
        bargap=0.28,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=None),
        yaxis=dict(range=[0, 1.08], title=t("model.per_class.f1_axis"))
    )


def confusion_heatmap(matrix: list[list[int]], title: str) -> go.Figure:
    labels = [label_name(label) for label in LABEL_ORDER]
    text_grid = [[fmt_int(val) for val in row] for row in matrix]
    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            text=text_grid,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
            hovertemplate=(
                f"{t('model.cm.actual')}: %{{y}}<br>"
                f"{t('model.cm.predicted')}: %{{x}}<br>"
                "Count: %{z}<extra></extra>"
            )
        )
    )
    return apply_clean_layout(
        figure,
        height=310,
        margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text=title, x=0),
        xaxis=dict(title=t("model.cm.predicted"), side="bottom"),
        yaxis=dict(title=t("model.cm.actual"), autorange="reversed")
    )


def oof_test_chart(data: dict) -> go.Figure:
    classes = [label_name(label) for label in LABEL_ORDER]
    series = [
        (f"{t('model.name.tfidf')} · {t('model.oof.label_oof')}", data["tfidf"]["oof"], "#CBD5E1"),
        (f"{t('model.name.tfidf')} · {t('model.oof.label_test')}", data["tfidf"]["test"], "#64748B"),
        (f"{t('model.name.indobert')} · {t('model.oof.label_oof')}", data["indobert"]["oof"], "#93C5FD"),
        (f"{t('model.name.indobert')} · {t('model.oof.label_test')}", data["indobert"]["test"], "#2563EB")
    ]
    figure = go.Figure()
    for name, scores, color in series:
        vals = [scores[label] for label in LABEL_ORDER]
        figure.add_bar(
            x=classes,
            y=vals,
            name=name,
            marker_color=color,
            hovertemplate="%{x}: %{y:.4f}<extra>%{fullData.name}</extra>"
        )
    return apply_clean_layout(
        figure,
        height=330,
        margin=dict(l=10, r=10, t=45, b=10),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=None),
        yaxis=dict(range=[0, 1.05], title=t("model.per_class.f1_axis"))
    )


def tfidf_cv_chart(rows: list[dict]) -> go.Figure:
    ordered = sorted(rows, key=lambda r: r["macro_f1_mean"])
    names = [
        f"{r['model']} · C={r['C']} · min_df={r['min_df']}"
        for r in ordered
    ]
    best_name = names[-1]
    colors = ["#2563EB" if name == best_name else "#94A3B8" for name in names]

    figure = go.Figure(
        go.Bar(
            y=names,
            x=[r["macro_f1_mean"] for r in ordered],
            orientation="h",
            marker_color=colors,
            error_x=dict(
                type="data",
                array=[r["macro_f1_std"] for r in ordered],
                color="#475569",
                thickness=1.2,
            ),
            text=[f"{r['macro_f1_mean']:.4f}" for r in ordered],
            textposition="outside",
            hovertemplate="%{y}: %{x:.4f} (±%{error_x.array:.4f})<extra></extra>"
        )
    )
    return apply_clean_layout(
        figure,
        height=380,
        margin=dict(l=10, r=55, t=20, b=10),
        bargap=0.28,
        xaxis=dict(range=[0.42, 0.68], title=t("model.per_class.f1_axis")),
        yaxis=dict(title=None),
        showlegend=False
    )


def lr_sweep_chart(rows: list[dict]) -> go.Figure:
    names = [t(f"model.sweep.run.{r['run_id']}") for r in rows]
    means = [r["macro_f1_mean"] for r in rows]
    stds = [r["macro_f1_std"] for r in rows]
    colors = ["#94A3B8", "#60A5FA", "#2563EB"]

    figure = go.Figure(
        go.Bar(
            x=names,
            y=means,
            marker_color=colors,
            error_y=dict(type="data", array=stds, color="#334155", thickness=1.5),
            text=[f"{m:.4f}" for m in means],
            textposition="outside",
            hovertemplate="%{x}: %{y:.4f} ± %{error_y.array:.4f}<extra></extra>"
        )
    )
    return apply_clean_layout(
        figure,
        height=310,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title=None),
        yaxis=dict(range=[0.50, 0.80], title=t("model.per_class.f1_axis")),
        showlegend=False
    )


def seed_runs_chart(runs: list[dict]) -> go.Figure:
    seed_colors = {42: "#2563EB", 43: "#0EA5E9", 44: "#F59E0B"}
    figure = go.Figure()
    for seed in sorted({r["seed"] for r in runs}):
        sub = sorted((r for r in runs if r["seed"] == seed), key=lambda r: r["fold"])
        figure.add_trace(
            go.Scatter(
                x=[f"Fold {r['fold']}" for r in sub],
                y=[r["macro_f1"] for r in sub],
                mode="lines+markers",
                name=t("model.sweep.seed", seed=seed),
                marker=dict(size=8, color=seed_colors.get(seed, "#475569")),
                line=dict(color=seed_colors.get(seed, "#475569"), width=2),
                customdata=[[r["best_epoch"]] for r in sub],
                hovertemplate=(
                    "%{x}: %{y:.4f} (best epoch %{customdata[0]})"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )
    return apply_clean_layout(
        figure,
        height=310,
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=None),
        yaxis=dict(range=[0.55, 0.80], title=t("model.per_class.f1_axis"))
    )


def learning_curve_chart(epochs: list[dict]) -> go.Figure:
    x_vals = [f"E{row['epoch']}" for row in epochs]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x_vals,
            y=[row["train_loss_mean"] for row in epochs],
            name=t("model.curve.loss_axis"),
            mode="lines+markers",
            line=dict(color="#DC2626", width=2.5),
            marker=dict(size=7),
            hovertemplate="%{x}: %{y:.4f}<extra>%{fullData.name}</extra>"
        )
    )
    figure.add_trace(
        go.Scatter(
            x=x_vals,
            y=[row["val_macro_f1_mean"] for row in epochs],
            name=t("model.curve.f1_axis"),
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#2563EB", width=2.5),
            marker=dict(size=7),
            hovertemplate="%{x}: %{y:.4f}<extra>%{fullData.name}</extra>"
        )
    )
    return apply_clean_layout(
        figure,
        height=300,
        margin=dict(l=10, r=45, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=t("model.curve.epoch_axis")),
        yaxis=dict(range=[0, 1.15], title=t("model.curve.loss_axis")),
        yaxis2=dict(
            title=t("model.curve.f1_axis"),
            overlaying="y",
            side="right",
            range=[0.45, 0.78],
            showgrid=False,
        ),
        hovermode="x unified"
    )


def best_epoch_chart(counts_list: list[dict]) -> go.Figure:
    labels = [f"Epoch {row['epoch']}" for row in counts_list]
    vals = [row["count"] for row in counts_list]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker_color="#4C78A8",
            text=[fmt_int(v) for v in vals],
            textposition="outside",
            hovertemplate="%{x}: %{y} runs<extra></extra>"
        )
    )
    return apply_clean_layout(
        figure,
        height=300,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title=None),
        yaxis=dict(range=[0, max(vals) + 2], title=t("model.curve.count_axis")),
        showlegend=False
    )


def agreement_chart(agreement: dict) -> go.Figure:
    buckets = ["both_ok", "tfidf_only", "indobert_only", "both_wrong"]
    colors = ["#2E8B57", "#64748B", "#2563EB", "#C0392B"]
    labels = [t(f"model.err.bucket.{b}") for b in buckets]
    vals = [agreement[b] for b in buckets]

    figure = go.Figure(
        go.Bar(
            y=list(reversed(labels)),
            x=list(reversed(vals)),
            orientation="h",
            marker_color=list(reversed(colors)),
            text=[fmt_int(v) for v in reversed(vals)],
            textposition="outside",
            hovertemplate="%{y}: %{x} tweets<extra></extra>"
        )
    )
    return apply_clean_layout(
        figure,
        height=270,
        margin=dict(l=10, r=40, t=20, b=10),
        bargap=0.35,
        xaxis=dict(range=[0, max(vals) * 1.18], title=None),
        yaxis=dict(title=None),
        showlegend=False
    )


def slice_chart(by_review: list[dict]) -> go.Figure:
    slices = [
        t("model.err.slice.flagged", n=row["n"])
        if row["needs_review"]
        else t("model.err.slice.confident", n=row["n"])
        for row in by_review
    ]
    tfidf_vals = [row["tfidf_macro_f1"] for row in by_review]
    bert_vals = [row["indobert_macro_f1"] for row in by_review]

    figure = go.Figure()
    figure.add_bar(
        x=slices,
        y=tfidf_vals,
        name=t("model.name.tfidf"),
        marker_color="#94A3B8",
        text=[f"{v:.4f}" for v in tfidf_vals],
        textposition="outside"
    )
    figure.add_bar(
        x=slices,
        y=bert_vals,
        name=t("model.name.indobert"),
        marker_color="#2563EB",
        text=[f"{v:.4f}" for v in bert_vals],
        textposition="outside"
    )
    return apply_clean_layout(
        figure,
        height=270,
        margin=dict(l=10, r=10, t=35, b=10),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=None),
        yaxis=dict(range=[0, 0.78], title=t("model.per_class.f1_axis"))
    )

def prob_chart(probs: dict[str, float]) -> go.Figure:
    ordered = list(reversed(LABEL_ORDER))
    labels = [label_name(label) for label in ordered]
    values = [probs[label] for label in ordered]
    colors = [LABEL_COLOR[label] for label in ordered]

    figure = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1%}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.4f}<extra></extra>"
        )
    )
    return apply_clean_layout(
        figure,
        height=210,
        margin=dict(l=10, r=45, t=15, b=10),
        bargap=0.35,
        xaxis=dict(range=[0, 1.18], tickformat=".0%", title=t("model.sandbox.prob_axis")),
        yaxis=dict(title=None),
        showlegend=False
    )


st.title(t("model.title"))
st.markdown(t("model.lede"))

tab_test, tab_cv, tab_errors, tab_sandbox = st.tabs([
    t("model.tab.test"),
    t("model.tab.cv"),
    t("model.tab.errors"),
    t("model.tab.sandbox")
])

with tab_test:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        t("model.kpi.tfidf"),
        f"{tfidf_test['metrics']['macro_f1']:.4f}",
        help=t(
            "model.kpi.tfidf_help",
            lo=tfidf_test["bootstrap_macro_f1"]["lo"],
            hi=tfidf_test["bootstrap_macro_f1"]["hi"],
            n=tfidf_test["metrics"]["n"],
            sec=tfidf_test["fit_seconds"]
        )
    )
    c2.metric(
        t("model.kpi.indobert"),
        f"{test_data['metrics']['macro_f1']:.4f}",
        delta=f"+{comparison['delta_macro_f1']:.4f}",
        help=t(
            "model.kpi.indobert_help",
            lo=test_data["bootstrap_macro_f1"]["lo"],
            hi=test_data["bootstrap_macro_f1"]["hi"],
            n=test_data["metrics"]["n"],
            epochs=test_data["final_epochs"],
            lr=test_data["config"]["lr"]
        )
    )
    c3.metric(
        t("model.kpi.bootstrap"),
        f"{comparison['paired_bootstrap']['p_b_better']:.1%}",
        help=t(
            "model.kpi.bootstrap_help",
            lo=comparison["paired_bootstrap"]["lo"],
            hi=comparison["paired_bootstrap"]["hi"],
            n_boot=comparison["paired_bootstrap"]["n_boot"],
            p_better=comparison["paired_bootstrap"]["p_b_better"]
        )
    )
    c4.metric(
        t("model.kpi.mcnemar"),
        f"{comparison['mcnemar']['p_value']:.4f}",
        help=t(
            "model.kpi.mcnemar_help",
            n_a=comparison["mcnemar"]["n_a_only"],
            n_b=comparison["mcnemar"]["n_b_only"]
        )
    )

    takeaway_box(
        t("common.takeaway"),
        t(
            "model.test.stat_takeaway",
            delta=comparison["delta_macro_f1"],
            lo=comparison["paired_bootstrap"]["lo"],
            hi=comparison["paired_bootstrap"]["hi"],
            p_better=comparison["paired_bootstrap"]["p_b_better"],
            mcnemar_p=comparison["mcnemar"]["p_value"],
            n_a=comparison["mcnemar"]["n_a_only"],
            n_b=comparison["mcnemar"]["n_b_only"]
        )
    )

    st.subheader(t("model.per_class.title"))
    st.plotly_chart(per_class_chart(comparison["per_class"]), width="stretch")
    st.caption(
        t(
            "model.per_class.caption",
            neg=fmt_int(test_data["metrics"]["support_negative"]),
            net=fmt_int(test_data["metrics"]["support_netral"]),
            pos=fmt_int(test_data["metrics"]["support_positive"])
        )
    )

    st.subheader(t("model.cm.title"))
    cm_left, cm_right = st.columns(2)
    with cm_left:
        st.plotly_chart(
            confusion_heatmap(confusion_data["tfidf"], t("model.name.tfidf")),
            width="stretch"
        )
    with cm_right:
        st.plotly_chart(
            confusion_heatmap(confusion_data["indobert"], t("model.name.indobert")),
            width="stretch"
        )
    st.caption(t("model.cm.caption"))

    st.subheader(t("model.oof.title"))
    st.plotly_chart(oof_test_chart(oof_vs_test), width="stretch")
    st.caption(t("model.oof.caption"))
    caveat_box(t("common.caveat"), t("model.oof.caveat"))

with tab_cv:
    with st.container(border=True):
        st.subheader(t("model.protocol.title"))
        st.markdown(
            t(
                "model.protocol.body",
                groups_total=fmt_int(protocol["groups_total"]),
                max_group=fmt_int(protocol["max_group_size"]),
                train_rows=fmt_int(protocol["train_rows"]),
                groups_train=fmt_int(protocol["groups_train"]),
                tr_neg=fmt_int(protocol["train_counts"]["negative"]),
                tr_net=fmt_int(protocol["train_counts"]["netral"]),
                tr_pos=fmt_int(protocol["train_counts"]["positive"]),
                test_rows=fmt_int(protocol["test_rows"]),
                groups_test=fmt_int(protocol["groups_test"]),
                te_neg=fmt_int(protocol["test_counts"]["negative"]),
                te_net=fmt_int(protocol["test_counts"]["netral"]),
                te_pos=fmt_int(protocol["test_counts"]["positive"])
            )
        )

    st.subheader(t("model.tfidf_cv.title"))
    st.plotly_chart(tfidf_cv_chart(tfidf_cv), width="stretch")
    st.caption(t("model.tfidf_cv.caption"))

    st.subheader(t("model.sweep.title"))
    sweep_left, sweep_right = st.columns(2)
    with sweep_left:
        st.markdown(f"**{t('model.sweep.lr_title')}**")
        st.plotly_chart(lr_sweep_chart(indobert_sweep), width="stretch")
    with sweep_right:
        st.markdown(f"**{t('model.sweep.runs_title')}**")
        st.plotly_chart(seed_runs_chart(cv_data["runs"]), width="stretch")
    caveat_box(t("common.caveat"), t("model.sweep.caveat"))

    st.subheader(t("model.curve.title"))
    curve_left, curve_right = st.columns(2)
    with curve_left:
        st.markdown(f"**{t('model.curve.loss_title')}**")
        st.plotly_chart(learning_curve_chart(train_curve["epochs"]), width="stretch")
    with curve_right:
        st.markdown(f"**{t('model.curve.epoch_title')}**")
        st.plotly_chart(best_epoch_chart(train_curve["best_epoch_counts"]), width="stretch")
    st.caption(t("model.curve.caption", median_epoch=train_curve["median_best_epoch"]))

with tab_errors:
    err_left, err_right = st.columns(2)
    with err_left:
        st.subheader(t("model.err.agreement_title"))
        st.plotly_chart(agreement_chart(error_analysis["agreement"]), width="stretch")
    with err_right:
        st.subheader(t("model.err.slice_title"))
        st.plotly_chart(slice_chart(error_analysis["by_review"]), width="stretch")

    confident_slice = next(r for r in error_analysis["by_review"] if not r["needs_review"])
    takeaway_box(
        t("common.takeaway"),
        t("model.err.slice_takeaway", delta_conf=confident_slice["delta_macro_f1"])
    )

    st.subheader(t("model.err.samples_title"))
    st.caption(t("model.err.samples_caption"))
    bucket_options = ["all", "indobert_only", "tfidf_only", "both_wrong"]
    selected_bucket = st.selectbox(
        t("model.err.filter"),
        options=bucket_options,
        format_func=lambda b: (
            t("model.err.filter_all") if b == "all" else t(f"model.err.bucket.{b}")
        )
    )

    samples = error_analysis["disagreement_samples"]
    visible_samples = (
        samples
        if selected_bucket == "all"
        else [s for s in samples if s["bucket"] == selected_bucket]
    )
    for start in range(0, len(visible_samples), 2):
        cols = st.columns(2)
        for col, item in zip(cols, visible_samples[start : start + 2]):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{t('model.err.bucket.' + item['bucket'])}**")
                    st.caption(
                        f"{t('model.err.true_label')}: **{label_name(item['y_true'])}** · "
                        f"{t('model.err.pred_tfidf')}: `{label_name(item['pred_tfidf'])}` · "
                        f"{t('model.err.pred_indobert')}: `{label_name(item['pred_indobert'])}` · "
                        f"`{item['source_batch']}`"
                    )
                    st.markdown(f"> {item['text_clean']}")

    with st.container(border=True):
        st.subheader(t("model.neg_findings.title"))
        st.markdown(t("model.neg_findings.body"))

with tab_sandbox:
    st.subheader(t("model.sandbox.title"))
    st.markdown(t("model.sandbox.lede"))

    if "sandbox_text" not in st.session_state:
        st.session_state["sandbox_text"] = SANDBOX_PRESETS[0][1]

    st.caption(t("model.sandbox.presets_label"))
    preset_cols = st.columns(len(SANDBOX_PRESETS))
    for col, (preset_key, preset_text) in zip(preset_cols, SANDBOX_PRESETS):
        with col:
            if st.button(
                t(f"model.sandbox.preset.{preset_key}"),
                key=f"preset_{preset_key}",
                width="stretch"
            ):
                st.session_state["sandbox_text"] = preset_text

    raw_text = st.text_area(
        t("model.sandbox.input_label"),
        key="sandbox_text",
        placeholder=t("model.sandbox.input_placeholder"),
        height=100
    )

    if st.button(t("model.sandbox.run_button"), type="primary"):
        cleaned = clean_text(raw_text)
        if not cleaned:
            st.warning(t("model.sandbox.empty_warning"))
        else:
            from lib.inference import predict_indobert, predict_tfidf

            tfidf_probs = predict_tfidf(raw_text)
            indobert_probs = predict_indobert(raw_text)

            st.caption(f"{t('model.sandbox.cleaned_label')}: `{cleaned}`")
            sb_left, sb_right = st.columns(2)
            with sb_left:
                pred_t = max(tfidf_probs, key=tfidf_probs.get)
                st.markdown(f"**{t('model.name.tfidf')}**")
                st.markdown(
                    t(
                        "model.sandbox.prediction_label",
                        pred=label_name(pred_t),
                        prob=tfidf_probs[pred_t]
                    )
                )
                st.plotly_chart(prob_chart(tfidf_probs), width="stretch")
            with sb_right:
                pred_i = max(indobert_probs, key=indobert_probs.get)
                st.markdown(f"**{t('model.name.indobert')}**")
                st.markdown(
                    t(
                        "model.sandbox.prediction_label",
                        pred=label_name(pred_i),
                        prob=indobert_probs[pred_i]
                    )
                )
                st.plotly_chart(prob_chart(indobert_probs), width="stretch")

    caveat_box(
        t("common.caveat"),
        t(
            "model.sandbox.provenance",
            base=provenance["base"],
            lr=provenance["lr"],
            epochs=provenance["final_epochs"],
            max_len=provenance["max_len"],
            batch_size=provenance["batch_size"],
            seed=provenance["seed"],
            train_rows=fmt_int(provenance["train_rows"]),
            note=provenance["note"]
        )
    )
