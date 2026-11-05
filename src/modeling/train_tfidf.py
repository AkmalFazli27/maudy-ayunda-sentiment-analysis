"""TF-IDF baseline for Maudy Ayunda sentiment classification.

Usage:
    uv run python src/modeling/train_tfidf.py
    uv run python src/modeling/train_tfidf.py --predict-test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from modeling.common import (
    EXPECTED_FOLDS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    bootstrap_macro_f1,
    class_weights,
    compute_metrics,
    get_fold,
    get_train_test,
    load_dataset,
    save_predictions,
    summarize_folds
)

DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "reports"
RANDOM_STATE = 42

# C grids are deliberately small: 856 training rows cannot support more
MODEL_GRID = {
    "logreg": [0.5, 1.0, 2.0],
    "linear_svc": [0.1, 0.5, 1.0],
}
MIN_DF_GRID = (1, 2)

def build_configs() -> list[dict]:
    return [
        {"model": model, "C": c, "min_df": min_df}
        for model, c_values in MODEL_GRID.items()
        for c in c_values
        for min_df in MIN_DF_GRID
    ]

def fold_class_weight(frame: pd.DataFrame) -> dict[str, float]:
    # balanced weights for one training fold, keyed by label name
    encoded = frame["sentiment_label"].map(LABEL_TO_ID).to_numpy()
    weights = class_weights(encoded)
    return {ID_TO_LABEL[idx]: value for idx, value in weights.items()}

def build_pipeline(config: dict, class_weight: dict[str, float]) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=config["min_df"],
                    sublinear_tf=True,
                    lowercase=False
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=config["min_df"],
                    sublinear_tf=True,
                    lowercase=False
                ),
            )
        ]
    )

    if config["model"] == "logreg":
        classifier = LogisticRegression(
            C=config["C"],
            class_weight=class_weight,
            max_iter=2000,
            random_state=RANDOM_STATE
        )
    elif config["model"] == "linear_svc":
        classifier = LinearSVC(
            C=config["C"],
            class_weight=class_weight,
            max_iter=5000,
            random_state=RANDOM_STATE
        )
    else:
        raise ValueError(f"Unknown model: {config['model']}")

    return Pipeline([("features", features), ("classifier", classifier)])

def fit_predict(train: pd.DataFrame, valid: pd.DataFrame, config: dict) -> tuple[Pipeline, list[str], float]:
    class_weight = fold_class_weight(train)
    pipeline = build_pipeline(config, class_weight)

    started = time.perf_counter()
    pipeline.fit(train["text_clean"], train["sentiment_label"])
    fit_seconds = time.perf_counter() - started

    predictions = pipeline.predict(valid["text_clean"]).tolist()
    return pipeline, predictions, fit_seconds

def run_cv(df: pd.DataFrame, configs: list[dict]) -> pd.DataFrame:
    train, _ = get_train_test(df)
    rows: list[dict] = []

    for idx, config in enumerate(configs, start=1):
        fold_metrics: list[dict] = []
        started = time.perf_counter()

        for fold in sorted(EXPECTED_FOLDS):
            train_part, valid_part = get_fold(train, fold)
            _, predictions, fit_seconds = fit_predict(train_part, valid_part, config)
            metrics = compute_metrics(valid_part["sentiment_label"], predictions)
            fold_metrics.append(metrics)

            rows.append(
                {
                    "model": config["model"],
                    "C": config["C"],
                    "min_df": config["min_df"],
                    "fold": fold,
                    "fit_seconds": fit_seconds,
                    **metrics
                }
            )

        stats = summarize_folds(fold_metrics)
        elapsed = time.perf_counter() - started
        print(
            f"[{idx:02d}/{len(configs)}] {config['model']:10s} "
            f"C={config['C']:<4} min_df={config['min_df']} "
            f"macro_f1={stats['mean']:.4f} +/- {stats['std']:.4f} "
            f"({elapsed:.1f}s)"
        )
    
    return pd.DataFrame(rows)

def build_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (model, c, min_df), group in results.groupby(
        ["model", "C", "min_df"], sort=False
    ):
        stats = summarize_folds(group.to_dict("records"))
        rows.append(
            {
                "model": model,
                "C": float(c),
                "min_df": int(min_df),
                "macro_f1_mean": stats["mean"],
                "macro_f1_std": stats["std"],
                "macro_f1_min": stats["min"],
                "macro_f1_max": stats["max"],
                "n_folds": stats["n_folds"]
            }
        )

    summary = pd.DataFrame(rows)
    return summary.sort_values(
        ["macro_f1_mean", "macro_f1_std"],
        ascending=[False, True],
    ).reset_index(drop=True)

def select_best(summary: pd.DataFrame) -> dict:
    if summary.empty:
        raise ValueError("Empty CV summary")
    best = summary.iloc[0]
    return {
        "model": str(best["model"]),
        "C": float(best["C"]),
        "min_df": int(best["min_df"]),
        "cv_macro_f1_mean": float(best["macro_f1_mean"]),
        "cv_macro_f1_std": float(best["macro_f1_std"])
    }

def write_oof(df: pd.DataFrame, config: dict, out_dir: Path) -> pd.DataFrame:
    # out of fold predictions for selected config, 856 rows
    train, _ = get_train_test(df)
    frames: list[pd.DataFrame] = []

    for fold in sorted(EXPECTED_FOLDS):
        train_part, valid_part = get_fold(train, fold)
        _, predictions, _ = fit_predict(train_part, valid_part, config)
        frames.append(
            pd.DataFrame(
                {
                    "id": valid_part["id"].to_numpy(),
                    "fold": fold,
                    "y_true": valid_part["sentiment_label"].to_numpy(),
                    "prediction": predictions
                }
            )
        )

    oof = pd.concat(frames, ignore_index=True)
    oof = oof.sort_values("id", kind="mergesort").reset_index(drop=True)
    save_predictions(
        oof[["id", "y_true", "prediction"]],
        out_dir / "tfidf_oof_predictions.csv"
    )
    return oof

def save_top_features(pipeline: Pipeline, out_dir: Path, top_n: int = 20) -> None:
    # export the strongest coefficients per class
    feature_names = pipeline.named_steps["features"].get_feature_names_out()
    classifier = pipeline.named_steps["classifier"]
    coefficients = classifier.coef_

    rows: list[dict] = []
    for row_index, label in enumerate(classifier.classes_):
        order = np.argsort(coefficients[row_index])[::-1][:top_n]
        for rank, feature_index in enumerate(order, start=1):
            rows.append(
                {
                    "label": label,
                    "rank": rank,
                    "feature": feature_names[feature_index],
                    "weight": float(coefficients[row_index][feature_index])
                }
            )

    pd.DataFrame(rows).to_csv(out_dir / "tfidf_top_features.csv", index=False)

def evaluate_test(df: pd.DataFrame, config: dict, out_dir: Path) -> dict:
    train, test = get_train_test(df)
    pipeline, predictions, fit_seconds = fit_predict(train, test, config)

    metrics = compute_metrics(test["sentiment_label"], predictions)
    ci = bootstrap_macro_f1(test["sentiment_label"], predictions)

    save_predictions(
        pd.DataFrame(
            {
                "id": test["id"].to_numpy(),
                "y_true": test["sentiment_label"].to_numpy(),
                "prediction": predictions
            }
        ),
        out_dir / "preds_tfidf.csv"
    )
    save_top_features(pipeline, out_dir)

    report = {
        "config": config,
        "fit_seconds": fit_seconds,
        "metrics": metrics,
        "bootstrap_macro_f1": ci
    }
    (out_dir / "tfidf_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predict-test",
        action="store_true",
        help="Retrain on all train rows and evaluate the hold-out test once"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for reports and predictions"
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    n_train = int((df["split"] == "train").sum())
    n_test = int((df["split"] == "test").sum())
    print(f"rows={len(df)} train={n_train} test={n_test}")

    configs = build_configs()
    print(
        f"configs={len(configs)} folds={len(EXPECTED_FOLDS)} "
        f"fits={len(configs) * len(EXPECTED_FOLDS)}"
    )

    results = run_cv(df, configs)
    results.to_csv(args.out_dir / "tfidf_cv_results.csv", index=False)

    summary = build_summary(results)
    summary.to_csv(args.out_dir / "tfidf_cv_summary.csv", index=False)

    best = select_best(summary)
    (args.out_dir / "tfidf_best_config.json").write_text(
        json.dumps(best, indent=2), encoding="utf-8"
    )

    print()
    print(summary.to_string(index=False))
    print()
    print("best config:", json.dumps(best, indent=2))

    write_oof(df, best, args.out_dir)
    print("wrote:", args.out_dir / "tfidf_oof_predictions.csv")

    if not args.predict_test:
        print()
        print(
            "Test set was NOT touched "
            "Re-run with --predict-test to evaluate once"
        )
        return

    report = evaluate_test(df, best, args.out_dir)
    print()
    print("test report:")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()