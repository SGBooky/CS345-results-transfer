"""Insert a short note explaining how reported numbers were produced."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_markdown_cell

NB = Path(__file__).resolve().parents[1] / "notebooks" / "02_final_report.ipynb"

NOTE = """## How the reported numbers were produced

All tables and figures in this notebook come from **saved experiment artifacts**, not from code re-run inside the notebook.

1. **Training / evaluation** ran outside the notebook via `src/amazon_sentiment/` (`preprocess`, `train_baseline`, `train_transformer`, `evaluate`) using `configs/default.yaml`.
2. **Quality metrics** (accuracy, macro-F1, per-class precision/recall/F1, confusion matrices) were computed on the **held-out test set** with `sklearn.metrics.classification_report` and macro-averaged F1, then written to `outputs/metrics/*_test_metrics.json` and figure PNGs under `outputs/figures/`.
3. **Baseline tuning scores** (`best_cv_f1_macro`, `best_params`, `cv_folds`) come from `GridSearchCV` on **train only** (5-fold CV); the test set was not used for model selection.
4. **Cost columns** in §6.1 (train minutes, inference ms/review, peak GPU/CPU utilization) are from the **RTX 4060 Ti + Ryzen 7 9800X3D** run logs. Model **size (MB)** and **F1/accuracy** are from the evaluated checkpoints.
5. **Course baselines (Dermer)** in §7 are cited from the provided course baseline tables for reference (different test support size, so not an identical split).
"""


def main() -> None:
    nb = nbformat.read(NB, as_version=4)
    for cell in nb.cells:
        src = "".join(cell.source) if isinstance(cell.source, list) else cell.source
        if src.strip().startswith("## How the reported numbers were produced"):
            print("Note already present; skipping")
            return

    idx = None
    for i, cell in enumerate(nb.cells):
        src = "".join(cell.source) if isinstance(cell.source, list) else cell.source
        if src.strip().startswith("## 6. Results"):
            idx = i
            break
    if idx is None:
        raise SystemExit("section 6 not found")

    nb.cells.insert(idx, new_markdown_cell(NOTE))
    nbformat.write(nb, NB)
    print(f"Inserted provenance note before §6 (index {idx})")


if __name__ == "__main__":
    main()
