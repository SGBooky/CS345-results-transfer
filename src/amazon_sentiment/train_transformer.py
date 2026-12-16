"""Fine-tune RoBERTa-base or DistilBERT for binary sentiment."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from amazon_sentiment import LABEL_NAMES
from amazon_sentiment.config import ensure_dirs, load_config
from amazon_sentiment.metrics_utils import (
    compute_classification_metrics,
    model_size_mb,
    plot_confusion_matrix,
    save_json,
)


def load_split_csvs(
    processed_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load preprocessed CSVs."""
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    for frame in (train_df, val_df, test_df):
        frame["text"] = frame["text"].fillna("")
        frame["label"] = frame["label"].astype(int)
    return train_df, val_df, test_df


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    """Hugging Face Trainer metric hook."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
    }


def tokenize_frame(
    df: pd.DataFrame, tokenizer: AutoTokenizer, max_length: int
) -> Dataset:
    """Convert a pandas frame into a tokenized HF Dataset."""
    ds = Dataset.from_pandas(df[["text", "label"]], preserve_index=False)

    def _tokenize(batch: dict) -> dict:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    return ds.map(_tokenize, batched=True, remove_columns=["text"])


def train_one_model(
    model_name: str,
    cfg: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Fine-tune a single transformer and evaluate on the held-out test set."""
    tcfg = cfg["transformer"]
    set_seed(int(cfg["seed"]))

    safe_name = model_name.replace("/", "_")
    out_dir = Path(cfg["paths"]["models_dir"]) / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_NAMES),
        id2label={i: name for i, name in LABEL_NAMES.items()},
        label2id={name: i for i, name in LABEL_NAMES.items()},
    )

    train_ds = tokenize_frame(train_df, tokenizer, int(tcfg["max_length"]))
    val_ds = tokenize_frame(val_df, tokenizer, int(tcfg["max_length"]))
    test_ds = tokenize_frame(test_df, tokenizer, int(tcfg["max_length"]))

    use_fp16 = bool(tcfg.get("fp16", True)) and torch.cuda.is_available()
    train_batch = int(tcfg["per_device_train_batch_size"])
    grad_accum = int(tcfg["gradient_accumulation_steps"])
    epochs = float(tcfg["num_train_epochs"])
    steps_per_epoch = max(1, (len(train_ds) + train_batch - 1) // train_batch)
    optimizer_steps = max(1, (steps_per_epoch + grad_accum - 1) // grad_accum)
    total_steps = max(1, int(optimizer_steps * epochs))
    warmup_steps = max(1, int(total_steps * float(tcfg.get("warmup_ratio", 0.06))))

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        learning_rate=float(tcfg["learning_rate"]),
        per_device_train_batch_size=train_batch,
        per_device_eval_batch_size=int(tcfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        weight_decay=float(tcfg["weight_decay"]),
        warmup_steps=warmup_steps,
        eval_strategy=tcfg["eval_strategy"],
        save_strategy=tcfg["save_strategy"],
        load_best_model_at_end=bool(tcfg["load_best_model_at_end"]),
        metric_for_best_model=tcfg["metric_for_best_model"],
        greater_is_better=True,
        logging_steps=int(tcfg["logging_steps"]),
        fp16=use_fp16,
        report_to=[],
        seed=int(cfg["seed"]),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print(f"\n=== Fine-tuning {model_name} ===")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    train_start = time.perf_counter()
    train_result = trainer.train()
    train_seconds = time.perf_counter() - train_start
    peak_gpu_memory_mb: float | None = None
    if torch.cuda.is_available():
        peak_gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    best_dir = out_dir / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    size_mb = model_size_mb(best_dir)

    infer_start = time.perf_counter()
    pred_output = trainer.predict(test_ds)
    infer_seconds = time.perf_counter() - infer_start
    preds = np.argmax(pred_output.predictions, axis=-1)
    test_metrics = compute_classification_metrics(test_df["label"].to_numpy(), preds)
    test_metrics["inference_seconds"] = infer_seconds
    test_metrics["inference_examples_per_sec"] = len(test_df) / max(infer_seconds, 1e-9)
    test_metrics["inference_ms_per_review"] = (
        1000.0 * infer_seconds / max(len(test_df), 1)
    )
    test_metrics["model_size_mb"] = size_mb
    test_metrics["peak_gpu_memory_mb"] = peak_gpu_memory_mb

    hyper = {
        "model_name": model_name,
        "max_length": tcfg["max_length"],
        "per_device_train_batch_size": tcfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": tcfg["gradient_accumulation_steps"],
        "learning_rate": tcfg["learning_rate"],
        "num_train_epochs": tcfg["num_train_epochs"],
        "fp16": use_fp16,
        "seed": cfg["seed"],
        "num_labels": len(LABEL_NAMES),
    }
    (best_dir / "hyperparameters.json").write_text(
        json.dumps(hyper, indent=2), encoding="utf-8"
    )

    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        Path(cfg["paths"]["figures_dir"]) / f"{safe_name}_confusion_matrix.png",
        title=f"{model_name} (test)",
    )

    payload = {
        "model": model_name,
        "train_runtime_seconds": train_seconds,
        "trainer_metrics": train_result.metrics,
        "test": test_metrics,
        "best_model_dir": str(best_dir),
        "model_size_mb": size_mb,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "hyperparameters": hyper,
    }
    metrics_path = Path(cfg["paths"]["metrics_dir"]) / f"{safe_name}_test_metrics.json"
    save_json(payload, metrics_path)
    print(
        f"{model_name} test accuracy={test_metrics['accuracy']:.4f} "
        f"f1_macro={test_metrics['f1_macro']:.4f}"
    )
    print(f"Saved best checkpoint -> {best_dir}")
    print(f"Metrics -> {metrics_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--model",
        choices=["roberta", "distilbert", "both"],
        default="roberta",
        help="Which transformer(s) to fine-tune",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    train_df, val_df, test_df = load_split_csvs(Path(cfg["data"]["processed_dir"]))

    models: list[str] = []
    if args.model in ("roberta", "both"):
        models.append(cfg["transformer"]["model_name"])
    if args.model in ("distilbert", "both"):
        models.append(cfg["transformer"]["optional_model_name"])

    results = [train_one_model(name, cfg, train_df, val_df, test_df) for name in models]
    summary_path = Path(cfg["paths"]["metrics_dir"]) / "transformer_summary.json"
    save_json({"results": results}, summary_path)


if __name__ == "__main__":
    main()
