"""Train TF-IDF + Logistic Regression with joint GridSearchCV (f1_macro)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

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
    """Load preprocessed train/val/test CSVs."""
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    for name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        if frame.empty:
            raise ValueError(f"{name}.csv is empty")
        frame["text"] = frame["text"].fillna("")
        frame["label"] = frame["label"].astype(int)
    return train_df, val_df, test_df


def maybe_downsample_train(
    train_df: pd.DataFrame,
    train_size: int | None,
    seed: int,
) -> pd.DataFrame:
    """Downsample train after the initial split (test stays untouched)."""
    if train_size is None or train_size >= len(train_df):
        return train_df
    return train_df.sample(n=train_size, random_state=seed).reset_index(drop=True)


def build_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Create an unfitted TF-IDF + LogReg pipeline."""
    baseline = cfg["baseline"]
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=int(baseline["max_features"]),
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=int(baseline["max_iter"]),
                    class_weight=baseline.get("class_weight"),
                    solver="saga",
                ),
            ),
        ]
    )


def normalize_param_grid(raw_grid: dict[str, Any]) -> dict[str, list[Any]]:
    """Convert YAML param grid values (e.g. ngram lists) into sklearn-ready types."""
    grid: dict[str, list[Any]] = {}
    for key, values in raw_grid.items():
        converted: list[Any] = []
        for value in values:
            if key.endswith("ngram_range") and isinstance(value, list):
                converted.append(tuple(value))
            else:
                converted.append(value)
        grid[key] = converted
    return grid


def jsonable_params(params: dict[str, Any]) -> dict[str, Any]:
    """Make GridSearchCV best_params JSON-serializable."""
    out: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, tuple):
            out[key] = list(value)
        else:
            out[key] = value
    return out


def tune_and_train(
    pipeline: Pipeline,
    train_df: pd.DataFrame,
    param_grid: dict[str, list[Any]],
    cv_folds: int,
    n_jobs: int,
) -> tuple[Pipeline, dict[str, Any]]:
    """Joint vectorizer+classifier search via stratified k-fold GridSearchCV."""
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv_folds,
        n_jobs=n_jobs,
        refit=True,
        verbose=1,
    )
    start = time.perf_counter()
    search.fit(train_df["text"], train_df["label"])
    train_seconds = time.perf_counter() - start

    best_pipeline: Pipeline = search.best_estimator_
    return best_pipeline, {
        "best_params": jsonable_params(dict(search.best_params_)),
        "best_cv_f1_macro": float(search.best_score_),
        "cv_folds": cv_folds,
        "train_seconds": train_seconds,
        "n_candidates": int(len(search.cv_results_["params"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--tag",
        default="full",
        help="Run label used in model/metrics paths (e.g. full or small)",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=None,
        help=(
            "Optional train downsample size after the split. "
            "Omit for full train.csv (recommended for the 'full' run)."
        ),
    )
    parser.add_argument(
        "--small",
        action="store_true",
        help="Shorthand: tag=small and train-size=baseline.small_train_size",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    tag = "small" if args.small else args.tag
    train_size = args.train_size
    if args.small and train_size is None:
        train_size = int(cfg["baseline"]["small_train_size"])

    processed_dir = Path(cfg["data"]["processed_dir"])
    train_df, val_df, test_df = load_split_csvs(processed_dir)
    # Val is unused for LogReg tuning (GridSearchCV CV); kept for transformers.
    del val_df

    train_df = maybe_downsample_train(train_df, train_size, int(cfg["seed"]))
    print(f"Baseline tag={tag}: n_train={len(train_df):,} n_test={len(test_df):,}")

    pipeline = build_pipeline(cfg)
    param_grid = normalize_param_grid(dict(cfg["baseline"]["param_grid"]))
    best_pipeline, tune_info = tune_and_train(
        pipeline,
        train_df,
        param_grid,
        cv_folds=int(cfg["baseline"]["cv_folds"]),
        n_jobs=int(cfg["baseline"]["n_jobs"]),
    )

    model_dir = Path(cfg["paths"]["models_dir"]) / f"tfidf_logreg_{tag}"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    joblib.dump(best_pipeline, model_path)
    size_mb = model_size_mb(model_path)

    infer_start = time.perf_counter()
    test_pred = best_pipeline.predict(test_df["text"])
    infer_seconds = time.perf_counter() - infer_start
    test_metrics = compute_classification_metrics(
        test_df["label"].to_numpy(),
        test_pred,
    )
    test_metrics["inference_seconds"] = infer_seconds
    test_metrics["inference_examples_per_sec"] = len(test_df) / max(infer_seconds, 1e-9)
    test_metrics["inference_ms_per_review"] = (
        1000.0 * infer_seconds / max(len(test_df), 1)
    )
    test_metrics["model_size_mb"] = size_mb
    test_metrics["peak_gpu_memory_mb"] = None

    payload = {
        "model": f"tfidf_logreg_{tag}",
        "tag": tag,
        "tune": tune_info,
        "test": test_metrics,
        "model_path": str(model_path),
        "model_size_mb": size_mb,
        "train_runtime_seconds": tune_info["train_seconds"],
        "peak_gpu_memory_mb": None,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "train_size_requested": train_size,
    }
    metrics_path = (
        Path(cfg["paths"]["metrics_dir"]) / f"baseline_{tag}_test_metrics.json"
    )
    save_json(payload, metrics_path)
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        Path(cfg["paths"]["figures_dir"]) / f"baseline_{tag}_confusion_matrix.png",
        title=f"TF-IDF + LogReg [{tag}] (test)",
    )

    hyper_path = model_dir / "hyperparameters.json"
    hyper_path.write_text(
        json.dumps(
            {
                "tag": tag,
                "best_params": tune_info["best_params"],
                "best_cv_f1_macro": tune_info["best_cv_f1_macro"],
                "max_features": cfg["baseline"]["max_features"],
                "class_weight": cfg["baseline"].get("class_weight"),
                "cv_folds": cfg["baseline"]["cv_folds"],
                "param_grid": cfg["baseline"]["param_grid"],
                "n_train": len(train_df),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved model -> {model_path} ({size_mb:.2f} MB)")
    print(
        f"Test accuracy={test_metrics['accuracy']:.4f} "
        f"f1_macro={test_metrics['f1_macro']:.4f}"
    )
    print(f"Metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
