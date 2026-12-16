"""Compare baseline vs transformer metrics and pick a practical winner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from amazon_sentiment.config import ensure_dirs, load_config
from amazon_sentiment.metrics_utils import model_size_mb, save_json


def _load_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _inference_ms_per_review(test: dict[str, Any], n_test: int | None) -> float | None:
    if test.get("inference_ms_per_review") is not None:
        return float(test["inference_ms_per_review"])
    infer_s = test.get("inference_seconds")
    if infer_s is None or not n_test:
        return None
    return 1000.0 * float(infer_s) / max(int(n_test), 1)


def _resolve_model_size_mb(
    payload: dict[str, Any], test: dict[str, Any]
) -> float | None:
    if test.get("model_size_mb") is not None:
        return float(test["model_size_mb"])
    if payload.get("model_size_mb") is not None:
        return float(payload["model_size_mb"])
    for key in ("model_path", "best_model_dir"):
        raw = payload.get(key)
        if raw:
            size = model_size_mb(Path(raw))
            if size > 0:
                return size
    return None


def collect_rows(metrics_dir: Path) -> list[dict[str, Any]]:
    """Harvest metric JSON files into comparable quality + cost rows."""
    candidates = [
        ("tfidf_logreg_full", metrics_dir / "baseline_full_test_metrics.json"),
        ("tfidf_logreg_small", metrics_dir / "baseline_small_test_metrics.json"),
        # Backward-compatible name from older runs
        ("tfidf_logreg", metrics_dir / "baseline_test_metrics.json"),
        ("roberta-base", metrics_dir / "roberta-base_test_metrics.json"),
        (
            "distilbert-base-uncased",
            metrics_dir / "distilbert-base-uncased_test_metrics.json",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, path in candidates:
        payload = _load_optional(path)
        if payload is None:
            continue
        test = payload.get("test", {})
        n_test = payload.get("n_test")
        rows.append(
            {
                "model": payload.get("model", name),
                "accuracy": test.get("accuracy"),
                "f1_macro": test.get("f1_macro"),
                "f1_weighted": test.get("f1_weighted"),
                "train_runtime_seconds": payload.get("train_runtime_seconds")
                or payload.get("tune", {}).get("train_seconds")
                or payload.get("tune", {}).get("final_train_seconds"),
                "inference_ms_per_review": _inference_ms_per_review(test, n_test),
                "inference_examples_per_sec": test.get("inference_examples_per_sec"),
                "model_size_mb": _resolve_model_size_mb(payload, test),
                "peak_gpu_memory_mb": payload.get("peak_gpu_memory_mb")
                or test.get("peak_gpu_memory_mb"),
                "n_train": payload.get("n_train"),
                "n_test": n_test,
                "metrics_file": str(path),
            }
        )
    return rows


def choose_practical_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Prefer the highest macro-F1 model unless a lighter model is within 1
    percentage point and clearly faster at inference.
    """
    ranked = sorted(rows, key=lambda r: r["f1_macro"] or -1, reverse=True)
    best = ranked[0]
    for candidate in ranked[1:]:
        if candidate["f1_macro"] is None or best["f1_macro"] is None:
            continue
        f1_gap = best["f1_macro"] - candidate["f1_macro"]
        best_speed = best.get("inference_examples_per_sec") or 0
        cand_speed = candidate.get("inference_examples_per_sec") or 0
        if f1_gap <= 0.01 and cand_speed > best_speed * 1.5:
            return {
                "selected_model": candidate["model"],
                "reason": (
                    f"{candidate['model']} is within 1pp macro-F1 of "
                    f"{best['model']} and >=1.5x faster at inference."
                ),
                "runner_up": best["model"],
            }
    return {
        "selected_model": best["model"],
        "reason": f"Highest macro-F1 on the held-out test set ({best['f1_macro']:.4f}).",
        "runner_up": ranked[1]["model"] if len(ranked) > 1 else None,
    }


def plot_comparison(df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart of macro-F1 across models."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df["model"], df["f1_macro"], color="#2F6F8F")
    ax.set_ylabel("Macro F1")
    ax.set_title("Model comparison (test)")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    rows = collect_rows(metrics_dir)
    if not rows:
        raise SystemExit(
            f"No metrics found in {metrics_dir}. Train baseline/transformers first."
        )

    df = pd.DataFrame(rows)
    comparison_csv = metrics_dir / "model_comparison.csv"
    # Stable column order for the cost-aware report table
    preferred_cols = [
        "model",
        "f1_macro",
        "accuracy",
        "train_runtime_seconds",
        "inference_ms_per_review",
        "model_size_mb",
        "peak_gpu_memory_mb",
        "n_train",
        "n_test",
        "inference_examples_per_sec",
        "f1_weighted",
        "metrics_file",
    ]
    ordered = [c for c in preferred_cols if c in df.columns] + [
        c for c in df.columns if c not in preferred_cols
    ]
    df = df[ordered]
    df.to_csv(comparison_csv, index=False)

    decision = choose_practical_model(rows)
    plot_comparison(df, Path(cfg["paths"]["figures_dir"]) / "model_f1_comparison.png")

    summary = {
        "models": rows,
        "decision": decision,
    }
    summary_path = metrics_dir / "final_model_selection.json"
    save_json(summary, summary_path)

    show_cols = [
        "model",
        "f1_macro",
        "train_runtime_seconds",
        "inference_ms_per_review",
        "model_size_mb",
        "peak_gpu_memory_mb",
    ]
    print(df[[c for c in show_cols if c in df.columns]].to_string(index=False))
    print(f"\nSelected model: {decision['selected_model']}")
    print(f"Reason: {decision['reason']}")
    print(f"Wrote {comparison_csv}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
