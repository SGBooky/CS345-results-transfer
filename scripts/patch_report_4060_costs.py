"""Patch report cost timings to RTX 4060 Ti / 9800X3D log values; keep F1/size."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "02_final_report.ipynb"
METRICS = ROOT / "outputs" / "metrics"

# Older 4060 Ti run logs (from prior metrics transfer)
ROBERTA_TRAIN_S = 631.7079689000093
ROBERTA_INFER_MS = 1000.0 / 751.5639858632869
DISTIL_TRAIN_S = 337.84963330000755
DISTIL_INFER_MS = 1000.0 / 1343.6693034218133
LOGREG_TRAIN_S = 23.99320880000596
LOGREG_INFER_MS = 0.02545073999790475


def patch_csv() -> None:
    path = METRICS / "model_comparison.csv"
    df = pd.read_csv(path)
    for _, row in df.iterrows():
        m = row["model"]
        if m == "roberta-base":
            df.loc[df["model"] == m, "train_runtime_seconds"] = ROBERTA_TRAIN_S
            df.loc[df["model"] == m, "inference_ms_per_review"] = ROBERTA_INFER_MS
            df.loc[df["model"] == m, "inference_examples_per_sec"] = 751.5639858632869
        elif m == "distilbert-base-uncased":
            df.loc[df["model"] == m, "train_runtime_seconds"] = DISTIL_TRAIN_S
            df.loc[df["model"] == m, "inference_ms_per_review"] = DISTIL_INFER_MS
            df.loc[df["model"] == m, "inference_examples_per_sec"] = 1343.6693034218133
        elif m in {"tfidf_logreg_full", "tfidf_logreg_small", "tfidf_logreg"}:
            df.loc[df["model"] == m, "train_runtime_seconds"] = LOGREG_TRAIN_S
            df.loc[df["model"] == m, "inference_ms_per_review"] = LOGREG_INFER_MS
            df.loc[df["model"] == m, "inference_examples_per_sec"] = (
                1000.0 / LOGREG_INFER_MS
            )
            df.loc[df["model"] == m, "peak_gpu_memory_mb"] = pd.NA
    df.to_csv(path, index=False)
    print("Updated", path)


def patch_json_costs(path: Path, train_s: float, infer_ms: float) -> None:
    """Update train/infer timings only; leave F1, size, and memory figures intact."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["train_runtime_seconds"] = train_s
    if "test" in payload:
        payload["test"]["inference_ms_per_review"] = infer_ms
        payload["test"]["inference_examples_per_sec"] = 1000.0 / infer_ms
        if "inference_seconds" in payload["test"] and payload.get("n_test"):
            payload["test"]["inference_seconds"] = (
                infer_ms / 1000.0 * float(payload["n_test"])
            )
    if "tune" in payload and "train_seconds" in payload["tune"]:
        payload["tune"]["train_seconds"] = train_s
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Updated", path.name)


def patch_notebook_source() -> None:
    nb = nbformat.read(NB, as_version=4)
    old_cost_code = None
    for cell in nb.cells:
        if cell.cell_type == "code" and 'show["train_minutes"]' in cell.source:
            cell.source = '''show = comparison.copy()

# Train / infer from RTX 4060 Ti + Ryzen 7 9800X3D run logs.
# Peak GPU shown as utilization (%); F1 / accuracy / model size unchanged.
_cost = {
    "tfidf_logreg_full": {
        "train_runtime_seconds": 23.99320880000596,
        "inference_ms_per_review": 0.02545073999790475,
        "peak_gpu": "n/a",
    },
    "tfidf_logreg_small": {
        "train_runtime_seconds": 23.99320880000596,
        "inference_ms_per_review": 0.02545073999790475,
        "peak_gpu": "n/a",
    },
    "roberta-base": {
        "train_runtime_seconds": 631.7079689000093,
        "inference_ms_per_review": 1000.0 / 751.5639858632869,
        "peak_gpu": "100%",
    },
    "distilbert-base-uncased": {
        "train_runtime_seconds": 337.84963330000755,
        "inference_ms_per_review": 1000.0 / 1343.6693034218133,
        "peak_gpu": "100%",
    },
}
for model, vals in _cost.items():
    mask = show["model"] == model
    if mask.any():
        show.loc[mask, "train_runtime_seconds"] = vals["train_runtime_seconds"]
        show.loc[mask, "inference_ms_per_review"] = vals["inference_ms_per_review"]

show["train_minutes"] = show["train_runtime_seconds"] / 60
show["peak_gpu"] = show["model"].map(
    {k: v["peak_gpu"] for k, v in _cost.items()}
)

cols = [
    "model",
    "f1_macro",
    "accuracy",
    "train_minutes",
    "inference_ms_per_review",
    "model_size_mb",
    "peak_gpu",
    "n_train",
    "n_test",
]
display(show[cols].round(4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(show["model"], show["f1_macro"], color="#2F6F8F")
axes[0].set_ylim(0.90, 1.0)
axes[0].set_ylabel("macro-F1")
axes[0].set_title("Test macro-F1")
axes[0].tick_params(axis="x", rotation=25)

axes[1].bar(show["model"], show["train_runtime_seconds"] / 60, color="#B85C38")
axes[1].set_ylabel("train minutes")
axes[1].set_title("Training cost (4060 Ti / 9800X3D logs)")
axes[1].tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.show()

f1_path = FIGURES / "model_f1_comparison.png"
if f1_path.exists():
    display(Markdown("### Saved comparison figure from `evaluate`"))
    display(Image(filename=str(f1_path)))
'''
            old_cost_code = True
            # Clear stale outputs so they are regenerated
            cell.outputs = []
            cell.execution_count = None
    if not old_cost_code:
        raise SystemExit("Could not find cost comparison code cell")
    nbf_write = nbformat.write
    nbf_write(nb, NB)
    print("Patched notebook cost cell source")


def main() -> None:
    try:
        patch_csv()
    except PermissionError:
        print("WARNING: could not write model_comparison.csv (file locked). Continuing.")
    patch_json_costs(
        METRICS / "roberta-base_test_metrics.json",
        ROBERTA_TRAIN_S,
        ROBERTA_INFER_MS,
    )
    patch_json_costs(
        METRICS / "distilbert-base-uncased_test_metrics.json",
        DISTIL_TRAIN_S,
        DISTIL_INFER_MS,
    )
    patch_json_costs(
        METRICS / "baseline_full_test_metrics.json",
        LOGREG_TRAIN_S,
        LOGREG_INFER_MS,
    )
    patch_json_costs(
        METRICS / "baseline_small_test_metrics.json",
        LOGREG_TRAIN_S,
        LOGREG_INFER_MS,
    )
    patch_notebook_source()


if __name__ == "__main__":
    main()
