from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

SCRIPT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_INPUT_ROOT = Path("/kaggle/input/datasets/akmalfazli/maudy-sentiment")
KAGGLE_OUTPUT_ROOT = Path("/kaggle/working")

for candidate in (SCRIPT_PROJECT_ROOT / "src", KAGGLE_INPUT_ROOT / "src"):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import modeling.common as common
from modeling.common import (
    EXPECTED_FOLDS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    LABELS,
    bootstrap_macro_f1,
    class_weights,
    compute_metrics,
    get_fold,
    get_train_test,
    load_dataset,
    save_predictions,
    summarize_folds
)

DEFAULT_MODEL = "indolem/indobertweet-base-uncased"

def default_project_root() -> Path:
    if (KAGGLE_INPUT_ROOT / "data" / "processed" / "modeling.csv").is_file():
        return KAGGLE_INPUT_ROOT
    return SCRIPT_PROJECT_ROOT

def default_out_dir() -> Path:
    if KAGGLE_OUTPUT_ROOT.is_dir():
        return KAGGLE_OUTPUT_ROOT
    return default_project_root() / "data" / "reports"

def configure_paths(project_root: Path) -> None:
    common.MODELING_PATH = project_root / "data" / "processed" / "modeling.csv"
    common.SPLITS_PATH = project_root / "data" / "processed" / "splits.csv"

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def fold_class_weight(frame: pd.DataFrame) -> dict[str, float]:
    encoded = frame["sentiment_label"].map(LABEL_TO_ID).to_numpy()
    weights = class_weights(encoded)
    return {ID_TO_LABEL[index]: value for index, value in weights.items()}

def class_weight_tensor(frame: pd.DataFrame, device: torch.device) -> torch.Tensor:
    weights = fold_class_weight(frame)
    values = [weights[label] for label in LABELS]
    return torch.tensor(values, dtype=torch.float, device=device)

class TweetDataset(Dataset):
    def __init__(self, encodings: list[list[int]], labels: list[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index) -> dict:
        return {
            "input_ids": self.encodings[index],
            "label": int(self.labels[index])
        }

def make_collate(pad_token_id: int):
    def collate(batch: list[dict]) -> dict:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)

        for row, item in enumerate(batch):
            length = len(item["input_ids"])
            input_ids[row, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[row, :length] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    return collate

def frame_to_lists(frame: pd.DataFrame, encoding_by_id: dict[str, list[int]]) -> tuple[list[list[int]], list[int]]:
    encodings = [encoding_by_id[str(text_id)] for text_id in frame["id"]]
    labels = [LABEL_TO_ID[label] for label in frame["sentiment_label"]]
    return encodings, labels

def build_model(model_name: str, device: torch.device):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label={index: label for index, label in enumerate(LABELS)},
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True
    )
    return model.to(device)

def train_epoch(
    model, loader, optimizer, scheduler,
    criterion, device, scaler, use_fp16: bool
) -> float:
    model.train()
    total_loss = 0.0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits.float(), labels)

        if use_fp16:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        total_loss += loss.item()

    return total_loss / max(1, len(loader))

def predict(model, loader, device) -> list[str]:
    model.eval()
    predictions: list[int] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())

    return [ID_TO_LABEL[index] for index in predictions]

def run_fold(train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame, encoding_by_id: dict[str, list[int]],
    config: dict, device: torch.device, use_fp16: bool,
    seed: int, fold: int
) -> tuple[dict, list[str], int, list[dict], float]:
    set_seed(seed)

    train_encodings, train_labels = frame_to_lists(train_frame, encoding_by_id)
    valid_encodings, valid_labels = frame_to_lists(valid_frame, encoding_by_id)

    collate = make_collate(config["pad_token_id"])
    train_loader = DataLoader(
        TweetDataset(train_encodings, train_labels),
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate
    )
    valid_loader = DataLoader(
        TweetDataset(valid_encodings, valid_labels),
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=collate
    )

    model = build_model(config["model_name"], device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weight_tensor(train_frame, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01)

    total_steps = max(1, len(train_loader) * config["epochs"])
    warmup_steps = max(1, int(total_steps) * 0.1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_fp16)

    best_f1 = -1.0
    best_epoch = 0
    best_predictions: list[str] = []
    best_metrics: dict = {}
    patience_counter = 0
    log_rows: list[dict] = []

    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, scaler, use_fp16
        )
        val_predictions = predict(model, valid_loader, device)
        val_metrics = compute_metrics(valid_frame["sentiment_label"], val_predictions)

        log_rows.append(
            {
                "seed": seed,
                "fold": fold,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_macro_f1": val_metrics["macro_f1"]
            }
        )
        print(
            f"  seed={seed} fold={fold} epoch={epoch}/{config['epochs']} "
            f"loss={train_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_predictions = val_predictions
            best_metrics = val_metrics
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config["patience"]:
                print(f"  early stop at epoch {epoch}")
                break

    elapsed = time.perf_counter() - started
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_metrics, best_predictions, best_epoch, log_rows, elapsed

def run_cv(
    df: pd.DataFrame,
    encoding_by_id: dict[str, list[int]],
    config: dict,
    device: torch.device,
    use_fp16: bool,
    folds: list[int]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, _ = get_train_test(df)
    rows: list[dict] = []
    log_rows: list[dict] = []
    oof_frames: list[pd.DataFrame] = []
    first_seed = config["seeds"][0]

    for seed in config["seeds"]:
        for fold in folds:
            print(f"[seed {seed} | fold {fold}]")
            train_part, valid_part = get_fold(train, fold)
            metrics, predictions, best_epoch, fold_log, elapsed = run_fold(
                train_part, valid_part, encoding_by_id, config,
                device, use_fp16, seed, fold
            )

            rows.append(
                {
                    "model_name": config["model_name"],
                    "lr": config["lr"],
                    "max_len": config["max_len"],
                    "batch_size": config["batch_size"],
                    "epochs": config["epochs"],
                    "seed": seed,
                    "fold": fold,
                    "best_epoch": best_epoch,
                    "fit_seconds": elapsed,
                    **metrics
                }
            )
            log_rows.extend(fold_log)

            if seed == first_seed:
                oof_frames.append(
                    pd.DataFrame(
                        {
                            "id": valid_part["id"].to_numpy(),
                            "fold": fold,
                            "y_true": valid_part["sentiment_label"].to_numpy(),
                            "prediction": predictions
                        }
                    )
                )

            print(
                f"  best epoch={best_epoch} "
                f"macro_f1={metrics['macro_f1']:.4f} ({elapsed:.1f}s)"
            )

    oof = (
        pd.concat(oof_frames, ignore_index=True)
        if oof_frames
        else pd.DataFrame()
    )
    return pd.DataFrame(rows), pd.DataFrame(log_rows), oof

def build_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    for (model_name, lr, max_len, batch_size), group in results.groupby(
        ["model_name", "lr", "max_len", "batch_size"], sort=False
    ):
        stats = summarize_folds(group.to_dict("records"))
        rows.append(
            {
                "model_name": model_name,
                "lr": float(lr),
                "max_len": int(max_len),
                "batch_size": int(batch_size),
                "macro_f1_mean": stats["mean"],
                "macro_f1_std": stats["std"],
                "macro_f1_min": stats["min"],
                "macro_f1_max": stats["max"],
                "n_runs": stats["n_folds"]
            }
        )

    return (
        pd.DataFrame(rows).sort_values(
            ["macro_f1_mean", "macro_f1_std"], ascending=[False, True]
        ).reset_index(drop=True)
    )

def fit_full_and_predict(
        df: pd.DataFrame, encoding_by_id: dict[str, list[int]], config: dict,
        final_epochs: int, device: torch.device, use_fp16: bool, seed: int
) -> list[str]:
    train, test = get_train_test(df)
    set_seed(seed)
    train_encodings, train_labels = frame_to_lists(train, encoding_by_id)
    test_encodings, _ = frame_to_lists(test, encoding_by_id)

    collate = make_collate(config["pad_token_id"])
    train_loader = DataLoader(
        TweetDataset(train_encodings, train_labels),
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate
    )
    test_loader = DataLoader(
        TweetDataset(test_encodings, [0] * len(test_encodings)),
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=collate
    )

    model = build_model(config["model_name"], device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weight_tensor(train, device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=0.01
    )

    total_steps = max(1, len(train_loader) * final_epochs)
    warmup_steps = max(1, int(total_steps * 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_fp16)

    for epoch in range(1, final_epochs + 1):
        loss = train_epoch(
            model, train_loader, optimizer, scheduler,
            criterion, device, scaler, use_fp16
        )
        print(f"  final epoch={epoch}/{final_epochs} loss={loss:.4f}")

    predictions = predict(model, test_loader, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions

def evaluate_test(
        df: pd.DataFrame, encoding_by_id: dict[str, list[int]], config: dict, 
        final_epochs: int, out_dir: Path, device: torch.device, use_fp16: bool
) -> dict:
    train, test = get_train_test(df)
    predictions = fit_full_and_predict(
        df, encoding_by_id, config, final_epochs, device,
        use_fp16, seed=config["seeds"][0]
    )

    metrics = compute_metrics(test["sentiment_label"], predictions)
    ci = bootstrap_macro_f1(test["sentiment_label"], predictions)

    save_predictions(
        pd.DataFrame(
            {
                "id": test["id"].to_numpy(),
                "y_true": test["sentiment_label"].to_numpy(),
                "prediction": predictions
            }
        ), out_dir / "preds_indobert.csv"
    )

    report = {
        "config": config,
        "final_epochs": final_epochs,
        "metrics": metrics,
        "bootstrap_macro_f1": ci,
    }
    (out_dir / "indobert_test_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=default_project_root()
    )
    parser.add_argument("--out-dir", type=Path, default=default_out_dir())
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument(
        "--folds", type=int, nargs="+", default=sorted(EXPECTED_FOLDS)
    )
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = parse_args()

    if args.smoke:
        args.folds = [0]
        args.epochs = 1
        args.patience = 1
        args.seeds = [args.seeds[0]]
        args.predict_test = False

    if args.predict_test and set(args.folds) != EXPECTED_FOLDS:
        raise ValueError("--predict-test requires all 5 folds")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_paths(args.project_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else ""
    use_fp16 = device.type == "cuda" and "P100" not in gpu_name
    print(f"device={device} gpu={gpu_name} or '-' fp16={use_fp16}")

    df = load_dataset()
    print(
        f"rows={len(df)} train={int((df['split'] == 'train').sum())} "
        f"test={int((df['split'] == 'test').sum())}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized = tokenizer(
        df["text_clean"].tolist(),
        add_special_tokens=True,
        truncation=True,
        max_length=args.max_len,
        padding=False
    )["input_ids"]
    encoding_by_id = dict(zip(df["id"].tolist(), tokenized))

    config = {
        "model_name": args.model_name,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "seeds": args.seeds,
        "pad_token_id": tokenizer.pad_token_id
    }

    results, train_log, oof = run_cv(
        df, encoding_by_id, config, device, use_fp16, args.folds
    )
    results.to_csv(args.out_dir / "indobert_cv_results.csv", index=False)
    train_log.to_csv(args.out_dir / "indobert_train_log.csv", index=False)

    summary = build_summary(results)
    summary.to_csv(args.out_dir / "indobert_cv_summary.csv", index=False)

    (args.out_dir / "indobert_config.json").write_text(
        json.dumps(
            {
                **config,
                "folds": args.folds,
                "device": str(device),
                "gpu": gpu_name,
                "fp16": use_fp16
            },
            indent=2,
        ),
        encoding="utf-8"
    )

    print()
    print(summary.to_string(index=False))

    if set(args.folds) == EXPECTED_FOLDS:
        oof = oof.sort_values("id", kind="mergesort").reset_index(drop=True)
        save_predictions(
            oof[["id", "y_true", "prediction"]],
            args.out_dir / "indobert_oof_predictions.csv",
        )
        print("wrote:", args.out_dir / "indobert_oof_predictions.csv")
    else:
        print("OOF skipped: not all folds were run")

    if not args.predict_test:
        print()
        print(
            "Test set was NOT touched. "
            "Re-run with --predict-test to evaluate once."
        )
        return

    final_epochs = int(round(float(np.median(results["best_epoch"]))))
    final_epochs = max(1, min(final_epochs, args.epochs))
    print()
    print(f"final fit on all train rows for {final_epochs} epoch(s)")

    report = evaluate_test(
        df, encoding_by_id, config, final_epochs,
        args.out_dir, device, use_fp16,
    )
    print()
    print("test report:")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()