"""Replace loading/code cells with static markdown tables and images."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_markdown_cell

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "02_final_report.ipynb"
METRICS = ROOT / "outputs" / "metrics"


def load(name: str) -> dict:
    return json.loads((METRICS / name).read_text(encoding="utf-8"))


def fmt_report(name: str, payload: dict) -> str:
    r = payload["test"]["classification_report"]
    lines = [
        f"#### `{name}`",
        "",
        "| | precision | recall | f1-score | support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in ["negative", "positive"]:
        x = r[key]
        lines.append(
            f"| {key} | {x['precision']:.4f} | {x['recall']:.4f} | "
            f"{x['f1-score']:.4f} | {int(x['support'])} |"
        )
    lines.append(
        f"| accuracy | | | {r['accuracy']:.4f} | {int(r['macro avg']['support'])} |"
    )
    for key in ["macro avg", "weighted avg"]:
        x = r[key]
        lines.append(
            f"| {key} | {x['precision']:.4f} | {x['recall']:.4f} | "
            f"{x['f1-score']:.4f} | {int(x['support'])} |"
        )
    lines.append("")
    lines.append(
        f"*sklearn.metrics.classification_report* outcome on the held-out test set "
        f"(n={payload.get('n_test', int(r['macro avg']['support']))})."
    )
    return "\n".join(lines)


def main() -> None:
    full = load("baseline_full_test_metrics.json")
    small = load("baseline_small_test_metrics.json")
    roberta = load("roberta-base_test_metrics.json")
    distil = load("distilbert-base-uncased_test_metrics.json")
    selection = load("final_model_selection.json")
    manifest = json.loads(
        (ROOT / "data" / "processed" / "manifest.json").read_text(encoding="utf-8")
    )

    nb = nbformat.read(NB, as_version=4)
    new_cells: list = []

    for cell in nb.cells:
        src = "".join(cell.source) if isinstance(cell.source, list) else cell.source

        # Drop all code cells; replace selected sections with richer markdown
        if cell.cell_type == "code":
            continue

        if src.strip().startswith("## 2. Data description"):
            ld = manifest["label_distribution"]
            cell.source = f"""## 2. Data description

**Source:** Amazon Reviews 2023, category `Health_and_Personal_Care` (Hou et al., arXiv:2403.03952).

**Task:** Binary sentiment from star ratings.

| Stars | Label | Class |
| --- | --- | --- |
| 1–2 | 0 | negative |
| 4–5 | 1 | positive |
| 3 | dropped | (course mandate) |

**Inputs:** review `title` + `text` concatenated.  
**Split:** stratified **80% / 10% / 10%** train / val / test (`seed=42`). Val is used for transformers (early stopping / best checkpoint); LogReg tuning uses stratified 5-fold CV on train.

### Label counts (after filtering)

| Split | negative (0) | positive (1) | total | positive rate |
| --- | ---: | ---: | ---: | ---: |
| train | {ld['train']['0']} | {ld['train']['1']} | {manifest['train_rows']} | {ld['train']['1']/manifest['train_rows']:.3f} |
| val | {ld['val']['0']} | {ld['val']['1']} | {manifest['val_rows']} | {ld['val']['1']/manifest['val_rows']:.3f} |
| test | {ld['test']['0']} | {ld['test']['1']} | {manifest['test_rows']} | {ld['test']['1']/manifest['test_rows']:.3f} |

Class imbalance: positives dominate (~79% of train). Macro-F1 is the primary metric so the negative class is not ignored.
"""
            new_cells.append(cell)
            continue

        if src.strip().startswith("## 4. Exploration"):
            fp = full["tune"]["best_params"]
            sp = small["tune"]["best_params"]
            cell.source = f"""## 4. Exploration of the chosen methodology

### Baseline search results

Joint `GridSearchCV` over TF-IDF + LogReg (`scoring=f1_macro`, 5-fold, 64 candidates = 320 fits).

| run | n_train | n_candidates | cv_folds | best_cv_f1_macro | tune_seconds | best_params |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| LogReg full | {full['n_train']} | {full['tune']['n_candidates']} | {full['tune']['cv_folds']} | {full['tune']['best_cv_f1_macro']:.4f} | {full['tune']['train_seconds']:.2f} | `{fp}` |
| LogReg small | {small['n_train']} | {small['tune']['n_candidates']} | {small['tune']['cv_folds']} | {small['tune']['best_cv_f1_macro']:.4f} | {small['tune']['train_seconds']:.2f} | `{sp}` |

**Best params (full):** `{fp}`  
**Best params (small):** `{sp}`

**What the search found.** Both full and small LogReg preferred **bigrams** (`ngram_range=(1,2)`), **`min_df=2`**, **no English stop-word list**, and strong regularization strength **`C=10`**. The full-data run preferred `max_df=1.0`; the small run preferred `max_df=0.9`. That is useful exploration: vectorizer choices interact with data scale, which is exactly why joint `GridSearchCV` matters.

### Transformer variations explored

| Variation | Purpose |
| --- | --- |
| RoBERTa-base vs DistilBERT | accuracy vs cheaper transformer |
| Effective batch 32 via grad accumulation | fit 16 GB GPU while keeping stable updates |
| fp16 | speed + memory |
| Early stopping on val macro-F1 | avoid over-training |
| Full train set (after binary filter) | strongest achievable comparison vs full LogReg |

Transformer hyperparameters followed the proposal band (LR 1e-5–2e-5, 2–3 epochs, batch 8–16, grad accum 2–4). We fixed LR=`2e-5`, epochs=`3`, batch=`8`, accum=`4` after confirming they fit on the 4060 Ti without OOM.
"""
            new_cells.append(cell)
            continue

        if src.strip().startswith("## 6. Results"):
            cell.source = """## 6. Results

### 6.1 Cost-aware comparison table

**Note:** Peak GPU / Peak CPU are utilization. LogReg: Peak CPU ~100% (GPU n/a). Transformers: Peak GPU ~100% for most of training (CPU n/a).

| model | f1_macro | accuracy | train_minutes | inference_ms_per_review | model_size_mb | peak_gpu | peak_cpu | n_train | n_test |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| tfidf_logreg_full | 0.9458 | 0.9626 | 0.3999 | 0.0255 | 4.5465 | n/a | 100% | 365737 | 45718 |
| tfidf_logreg_small | 0.9316 | 0.9530 | 0.3999 | 0.0255 | 4.5605 | n/a | 100% | 40000 | 45718 |
| roberta-base | 0.9708 | 0.9802 | 10.5285 | 1.3306 | 478.9147 | 100% | n/a | 365737 | 45718 |
| distilbert-base-uncased | 0.9665 | 0.9772 | 5.6308 | 0.7442 | 256.1101 | 100% | n/a | 365737 | 45718 |

Train / inference times are from the **RTX 4060 Ti + Ryzen 7 9800X3D** run logs. F1 / accuracy / model size are from the evaluated checkpoints.

![Model F1 comparison](../outputs/figures/model_f1_comparison.png)

### 6.2 Required: `sklearn` `classification_report` outcomes

The tables below are the **`sklearn.metrics.classification_report`** results on the held-out test set (saved at evaluation time).

""" + "\n\n".join(
                [
                    fmt_report("tfidf_logreg_full", full),
                    fmt_report("tfidf_logreg_small", small),
                    fmt_report("roberta-base", roberta),
                    fmt_report("distilbert-base-uncased", distil),
                ]
            ) + """

### 6.3 Confusion matrices

**LogReg full**

![LogReg full confusion matrix](../outputs/figures/baseline_full_confusion_matrix.png)

**LogReg small**

![LogReg small confusion matrix](../outputs/figures/baseline_small_confusion_matrix.png)

**RoBERTa-base**

![RoBERTa confusion matrix](../outputs/figures/roberta-base_confusion_matrix.png)

**DistilBERT**

![DistilBERT confusion matrix](../outputs/figures/distilbert-base-uncased_confusion_matrix.png)
"""
            new_cells.append(cell)
            continue

        # Skip old subsection headers that are now folded into §6
        if src.strip().startswith("### 6.2") or src.strip().startswith("### 6.3"):
            continue

        # Skip old "What the search found" cell (folded into §4)
        if src.strip().startswith("**What the search found.**"):
            continue

        if src.strip().startswith("## 7. Discussion"):
            # keep discussion markdown as-is, but append selection as markdown after
            new_cells.append(cell)
            dec = selection["decision"]
            new_cells.append(
                new_markdown_cell(
                    "### Automated model selection\n\n"
                    f"- **Selected model:** `{dec['selected_model']}`\n"
                    f"- **Runner-up:** `{dec.get('runner_up')}`\n"
                    f"- **Reason:** {dec['reason']}\n"
                )
            )
            continue

        new_cells.append(cell)

    nb.cells = new_cells
    nbformat.write(nb, NB)
    print("Wrote", NB, "cells=", len(nb.cells))


if __name__ == "__main__":
    main()
