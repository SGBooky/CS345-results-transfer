"""Replace §1 markdown with codebase / training explanation."""

from __future__ import annotations

from pathlib import Path

import nbformat

NB = Path(__file__).resolve().parents[1] / "notebooks" / "02_final_report.ipynb"

NEW_MD = """## 1. Codebase and how models were trained

Experiments were run from the `amazon_sentiment` package under `src/` (plus `scripts/run_pipeline.py` and `configs/default.yaml`). This report notebook **does not re-train**; it loads saved metrics, figures, and checkpoints from those runs.

### Project Python modules

| File | Role |
| --- | --- |
| `src/amazon_sentiment/config.py` | Load `configs/default.yaml` and create output directories |
| `src/amazon_sentiment/download_data.py` | Download Amazon Reviews 2023 `Health_and_Personal_Care` jsonl.gz |
| `src/amazon_sentiment/preprocess.py` | Drop 3-star reviews; map 1–2→negative, 4–5→positive; concatenate title+text; stratified 80/10/10 train/val/test; write CSVs under `data/processed/` |
| `src/amazon_sentiment/train_baseline.py` | TF-IDF + Logistic Regression with joint `GridSearchCV` (`scoring=f1_macro`); `--tag full` on all train rows; `--small` on 40k train rows; same held-out test |
| `src/amazon_sentiment/train_transformer.py` | Fine-tune `roberta-base` and/or `distilbert-base-uncased` with Hugging Face `Trainer` (fp16, grad accumulation, early stopping on val macro-F1); save best checkpoint under `models/` |
| `src/amazon_sentiment/evaluate.py` | Collect per-model metrics; write `outputs/metrics/model_comparison.csv`, selection JSON, and F1 bar chart |
| `src/amazon_sentiment/metrics_utils.py` | Shared `classification_report` / F1 helpers, confusion-matrix plots, model size on disk |
| `src/amazon_sentiment/predict.py` | CLI to score a single review text with a saved model |
| `src/amazon_sentiment/__init__.py` | Binary label maps (`STAR_TO_LABEL`) |
| `scripts/run_pipeline.py` | End-to-end runner: download → preprocess → baselines → transformers → evaluate |
| `configs/default.yaml` | Hyperparameters (TF-IDF grid, transformer LR/epochs/batch, paths) |

### Training pipeline (what was actually run)

1. **Data** — `python -m amazon_sentiment.download_data` then `preprocess --full` → ~366k train / 46k val / 46k test after filtering.
2. **Baseline** — `train_baseline --tag full` then `train_baseline --small`: CPU `GridSearchCV` over vectorizer + `C` (64 candidates × 5 folds), `class_weight=balanced`, then evaluate on the fixed test set and write `classification_report` + cost fields.
3. **Transformers** — `train_transformer --model both`: GPU fine-tuning for 3 epochs (batch 8, grad accum 4, LR 2e-5, max length 256, fp16); best checkpoint by validation macro-F1; test `classification_report` + train time, inference ms/review, model size, peak GPU memory.
4. **Compare** — `evaluate` builds the cost-vs-quality table used in §6.

One-shot equivalent: `python scripts/run_pipeline.py --skip-download --transformers both`.

The next cell only imports libraries and loads those saved artifacts for the rest of this notebook."""


def main() -> None:
    nb = nbformat.read(NB, as_version=4)
    for cell in nb.cells:
        src = "".join(cell.source) if isinstance(cell.source, list) else cell.source
        if cell.cell_type == "markdown" and src.strip().startswith("## 1."):
            cell.source = NEW_MD
            print("Updated §1 markdown")
            break
    else:
        raise SystemExit("§1 markdown cell not found")
    nbformat.write(nb, NB)


if __name__ == "__main__":
    main()
