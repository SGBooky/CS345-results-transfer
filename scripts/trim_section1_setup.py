"""Remove §1 trailing notes + setup code cell; fold imports into first analysis cell."""

from __future__ import annotations

from pathlib import Path

import nbformat

NB = Path(__file__).resolve().parents[1] / "notebooks" / "02_final_report.ipynb"

SETUP_CODE = '''from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from sklearn.metrics import classification_report

ROOT = Path("..").resolve()
METRICS = ROOT / "outputs" / "metrics"
FIGURES = ROOT / "outputs" / "figures"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

LABEL_NAMES = ["negative", "positive"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def print_classification_report_from_dict(report: dict) -> None:
    """Pretty-print a sklearn classification_report(output_dict=True) result."""
    rows = []
    for key in ["negative", "positive", "macro avg", "weighted avg"]:
        if key not in report:
            continue
        r = report[key]
        rows.append(
            {
                "label": key,
                "precision": r["precision"],
                "recall": r["recall"],
                "f1-score": r["f1-score"],
                "support": int(r["support"]),
            }
        )
    df = pd.DataFrame(rows).set_index("label")
    display(df.round(4))
    print(f"accuracy: {report.get('accuracy', float('nan')):.4f}")


manifest = load_json(PROCESSED / "manifest.json")
comparison = pd.read_csv(METRICS / "model_comparison.csv")
# Drop stale leftover row from an older smaller experiment
comparison = comparison[~comparison["model"].eq("tfidf_logreg")].reset_index(drop=True)
selection = load_json(METRICS / "final_model_selection.json")
'''


def main() -> None:
    nb = nbformat.read(NB, as_version=4)

    # Trim §1 markdown endings
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        src = "".join(cell.source) if isinstance(cell.source, list) else cell.source
        if not src.strip().startswith("## 1."):
            continue
        # Drop trailing one-shot / next-cell lines
        lines = src.rstrip().splitlines()
        while lines and (
            lines[-1].startswith("One-shot equivalent:")
            or lines[-1].startswith("The next cell only imports")
            or lines[-1].strip() == ""
        ):
            lines.pop()
        cell.source = "\n".join(lines) + "\n"
        print("Trimmed §1 markdown")
        break

    # Find setup code cell and data analysis code cell
    setup_idx = None
    data_code_idx = None
    for i, cell in enumerate(nb.cells):
        src = "".join(cell.source) if isinstance(cell.source, list) else cell.source
        if cell.cell_type == "code" and "ROOT = Path" in src and "METRICS" in src:
            setup_idx = i
        if cell.cell_type == "code" and 'manifest["label_distribution"]' in src:
            data_code_idx = i

    if setup_idx is None or data_code_idx is None:
        raise SystemExit(f"missing cells setup={setup_idx} data={data_code_idx}")

    data_src = "".join(nb.cells[data_code_idx].source)
    if "ROOT = Path" not in data_src:
        nb.cells[data_code_idx].source = SETUP_CODE + "\n" + data_src
        print("Folded imports into data cell", data_code_idx)

    # Delete setup cell (adjust index if needed)
    del nb.cells[setup_idx]
    print("Removed setup code cell", setup_idx)

    nbformat.write(nb, NB)
    print("Saved", NB)


if __name__ == "__main__":
    main()
