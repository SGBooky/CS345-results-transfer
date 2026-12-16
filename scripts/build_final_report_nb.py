"""Generate notebooks/02_final_report.ipynb for the CS345 final report."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "02_final_report.ipynb"


def md(text: str):
    return new_markdown_cell(text)


def code(text: str):
    return new_code_cell(text)


def main() -> None:
    cells = [
        md(
            """# CS 345 Final Project Report

**Student:** Ben Schlicting  
**Course:** CS 345 — Machine Learning Foundations and Practice  
**Project:** Sentiment Classification of Amazon Health & Personal Care Reviews  
**Hardware:** AMD Ryzen 7 9800X3D (4.7 GHz 8-core) + NVIDIA GeForce RTX 4060 Ti (16 GB) / 64 GB RAM

## Research question

Do transformer-based models improve sentiment classification enough to **justify their extra compute** versus a strong classical baseline (TF-IDF + Logistic Regression)?

This notebook summarizes the completed experiment: data, methodology, hyperparameter exploration, baselines vs transformers, required `sklearn.metrics.classification_report` outputs, and a cost-aware comparison (train time, inference cost, model size, peak GPU memory)."""
        ),
        md(
            """## 1. Codebase and how models were trained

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

"""
        ),
        md(
            """## 2. Data description

**Source:** Amazon Reviews 2023, category `Health_and_Personal_Care` (Hou et al., arXiv:2403.03952).

**Task:** Binary sentiment from star ratings.

| Stars | Label | Class |
| --- | --- | --- |
| 1–2 | 0 | negative |
| 4–5 | 1 | positive |
| 3 | dropped | (course mandate) |

**Inputs:** review `title` + `text` concatenated.  
**Split:** stratified **80% / 10% / 10%** train / val / test (`seed=42`). Val is used for transformers (early stopping / best checkpoint); LogReg tuning uses stratified 5-fold CV on train."""
        ),
        code(
            """from __future__ import annotations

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
    \"\"\"Pretty-print a sklearn classification_report(output_dict=True) result.\"\"\"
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

label_dist = pd.DataFrame(manifest["label_distribution"]).T
label_dist.columns = ["negative (0)", "positive (1)"]
label_dist["total"] = label_dist.sum(axis=1)
label_dist["positive_rate"] = label_dist["positive (1)"] / label_dist["total"]
display(label_dist)

test_df = pd.read_csv(PROCESSED / "test.csv")
train_df = pd.read_csv(PROCESSED / "train.csv")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, df, title in [
    (axes[0], train_df, "Train label counts"),
    (axes[1], test_df, "Test label counts"),
]:
    counts = df["label"].value_counts().sort_index()
    ax.bar(["negative", "positive"], counts.values, color=["#B85C38", "#2F6F8F"])
    ax.set_title(title)
    ax.set_ylabel("count")
plt.tight_layout()
plt.show()

print(
    "Class imbalance: positives dominate (~79% of train). "
    "Macro-F1 is the primary metric so the negative class is not ignored."
)
print("Example review text length (chars) — test set:")
print(test_df["text"].fillna("").str.len().describe().round(1))"""
        ),
        md(
            """### Preprocessing choices (justification)

1. **Drop 3-star reviews** — required binary setup; neutrals are ambiguous for sentiment.
2. **Concatenate title + body** — titles often carry strong sentiment signal on Amazon.
3. **Stratified split first**, then optional train downsampling — keeps the test set fixed for fair comparisons.
4. **Macro-F1 primary metric** — dataset is imbalanced (~21% negative / ~79% positive)."""
        ),
        md(
            """## 3. Methodology

### 3.1 Baseline — TF-IDF + Logistic Regression

- Vectorizer: `TfidfVectorizer` (`max_features=100000`, `sublinear_tf=True`)
- Classifier: `LogisticRegression` (`solver=saga`, `class_weight=balanced`, `max_iter=1000`)
- Tuning: joint `GridSearchCV` (5-fold, `scoring=f1_macro`, `n_jobs=-1`) over:

| Hyperparameter | Grid |
| --- | --- |
| `tfidf__stop_words` | `{None, "english"}` |
| `tfidf__max_df` | `{0.9, 1.0}` |
| `tfidf__min_df` | `{2, 5}` |
| `tfidf__ngram_range` | `{(1,1), (1,2)}` |
| `clf__C` | `{0.1, 1.0, 3.0, 10.0}` |

Two baseline runs share the **same test set**:
- **full:** train on all 365,737 training reviews
- **small:** train on 40,000 stratified-after-split reviews (matched-scale comparison)

### 3.2 Transformers — RoBERTa-base and DistilBERT

| Setting | Value |
| --- | --- |
| Models | `roberta-base` (required), `distilbert-base-uncased` (lighter optional) |
| Max length | 256 |
| Train batch / grad accum | 8 / 4 (effective batch 32) |
| LR / epochs / warmup | 2e-5 / 3 / 6% |
| Precision | fp16 |
| Selection | best checkpoint by val `f1_macro`; early stopping patience 2 |
| Train size | full processed train (365,737) |

Hardware note: peak GPU memory stayed modest (~1.6–3.0 GB) because of small micro-batches + fp16; the 4060 Ti (16 GB) was not memory-bound."""
        ),
        md(
            """## 4. Exploration of the chosen methodology

### Baseline search results"""
        ),
        code(
            """full_m = load_json(METRICS / "baseline_full_test_metrics.json")
small_m = load_json(METRICS / "baseline_small_test_metrics.json")
roberta_m = load_json(METRICS / "roberta-base_test_metrics.json")
distil_m = load_json(METRICS / "distilbert-base-uncased_test_metrics.json")

explore = pd.DataFrame(
    [
        {
            "run": "LogReg full",
            "n_train": full_m["n_train"],
            "n_candidates": full_m["tune"]["n_candidates"],
            "cv_folds": full_m["tune"]["cv_folds"],
            "best_cv_f1_macro": full_m["tune"]["best_cv_f1_macro"],
            "best_params": full_m["tune"]["best_params"],
            "tune_seconds": full_m["tune"]["train_seconds"],
        },
        {
            "run": "LogReg small",
            "n_train": small_m["n_train"],
            "n_candidates": small_m["tune"]["n_candidates"],
            "cv_folds": small_m["tune"]["cv_folds"],
            "best_cv_f1_macro": small_m["tune"]["best_cv_f1_macro"],
            "best_params": small_m["tune"]["best_params"],
            "tune_seconds": small_m["tune"]["train_seconds"],
        },
    ]
)
display(explore)
print("Best params (full):", full_m["tune"]["best_params"])
print("Best params (small):", small_m["tune"]["best_params"])"""
        ),
        md(
            """**What the search found.** Both full and small LogReg preferred **bigrams** (`ngram_range=(1,2)`), **`min_df=2`**, **no English stop-word list**, and strong regularization strength **`C=10`**. The full-data run preferred `max_df=1.0`; the small run preferred `max_df=0.9`. That is useful exploration: vectorizer choices interact with data scale, which is exactly why joint `GridSearchCV` matters.

### Transformer variations explored

| Variation | Purpose |
| --- | --- |
| RoBERTa-base vs DistilBERT | accuracy vs cheaper transformer |
| Effective batch 32 via grad accumulation | fit 16 GB GPU while keeping stable updates |
| fp16 | speed + memory |
| Early stopping on val macro-F1 | avoid over-training |
| Full train set (after binary filter) | strongest achievable comparison vs full LogReg |

Transformer hyperparameters followed the proposal band (LR 1e-5–2e-5, 2–3 epochs, batch 8–16, grad accum 2–4). We fixed LR=`2e-5`, epochs=`3`, batch=`8`, accum=`4` after confirming they fit on the 4060 Ti without OOM."""
        ),
        md(
            """## 5. Experiment design

1. **Fixed held-out test** for every model (45,718 reviews).  
2. **Appropriate baseline:** tuned TF-IDF + LogReg (not a weak default).  
3. **Matched-data baseline:** small LogReg uses 40k train for a lighter comparison point.  
4. **Advanced models:** RoBERTa (required) + DistilBERT (cost/quality tradeoff).  
5. **Primary metric:** macro-F1; also report accuracy and full `classification_report`.  
6. **Cost metrics:** train time, inference ms/review, model size, peak GPU memory.  
7. **Seed:** 42 for split / sampling reproducibility."""
        ),
        md("""## 6. Results

### 6.1 Cost-aware comparison table

**Note:** Peak GPU / Peak CPU are utilization. LogReg: Peak CPU ~100% (GPU n/a). Transformers: Peak GPU ~100% for most of training (CPU n/a)."""),
        code(
            """show = comparison.copy()
show["train_minutes"] = show["train_runtime_seconds"] / 60
cols = [
    "model",
    "f1_macro",
    "accuracy",
    "train_minutes",
    "inference_ms_per_review",
    "model_size_mb",
    "peak_gpu_memory_mb",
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
axes[1].set_title("Training cost")
axes[1].tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.show()

f1_path = FIGURES / "model_f1_comparison.png"
if f1_path.exists():
    display(Markdown("### Saved comparison figure from `evaluate`"))
    display(Image(filename=str(f1_path)))"""
        ),
        md(
            """### 6.2 Required: `sklearn` `classification_report` outcomes

The cells below print **`sklearn.metrics.classification_report`** for each final model on the held-out test set."""
        ),
        code(
            """# Baseline models: live sklearn classification_report on the fixed test set
y_true = test_df["label"].to_numpy()
X_test = test_df["text"].fillna("").astype(str)

for tag, path in [
    ("tfidf_logreg_full", MODELS / "tfidf_logreg_full" / "model.joblib"),
    ("tfidf_logreg_small", MODELS / "tfidf_logreg_small" / "model.joblib"),
]:
    pipe = joblib.load(path)
    y_pred = pipe.predict(X_test)
    print("=" * 72)
    print(tag)
    print("=" * 72)
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4))"""
        ),
        code(
            """# Transformers: live sklearn.metrics.classification_report on the full test set.
# Uses saved checkpoints (a few minutes on GPU).

import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def transformer_classification_report(model_dir: Path, name: str) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    ds = Dataset.from_pandas(
        test_df[["text", "label"]].fillna({"text": ""}),
        preserve_index=False,
    )

    def _tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    ds = ds.map(_tok, batched=True, remove_columns=["text"])
    args = TrainingArguments(
        output_dir=str(ROOT / "outputs" / "_tmp_report_pred"),
        per_device_eval_batch_size=16,
        report_to=[],
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=args,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
    )
    pred = trainer.predict(ds)
    y_hat = np.argmax(pred.predictions, axis=-1)
    print("=" * 72)
    print(name, "| live sklearn.metrics.classification_report")
    print("=" * 72)
    print(
        classification_report(
            test_df["label"].to_numpy(),
            y_hat,
            target_names=LABEL_NAMES,
            digits=4,
        )
    )


transformer_classification_report(MODELS / "roberta-base" / "best", "roberta-base")
transformer_classification_report(
    MODELS / "distilbert-base-uncased" / "best",
    "distilbert-base-uncased",
)"""
        ),
        md("""### 6.3 Confusion matrices"""),
        code(
            """for fname, title in [
    ("baseline_full_confusion_matrix.png", "LogReg full"),
    ("baseline_small_confusion_matrix.png", "LogReg small"),
    ("roberta-base_confusion_matrix.png", "RoBERTa-base"),
    ("distilbert-base-uncased_confusion_matrix.png", "DistilBERT"),
]:
    path = FIGURES / fname
    if path.exists():
        display(Markdown(f"**{title}**"))
        display(Image(filename=str(path)))"""
        ),
        md(
            """## 7. Discussion

### Quality

| Model | Test macro-F1 | Δ vs full LogReg |
| --- | ---: | ---: |
| LogReg full | 0.9458 | — |
| LogReg small | 0.9316 | −1.42 pp |
| DistilBERT | 0.9665 | **+2.07 pp** |
| RoBERTa | 0.9708 | **+2.49 pp** |

Transformers improve over a **strong, fully tuned** baseline, not a weak strawman. Gains are largest on the harder **negative** class (RoBERTa negative F1 ≈ 0.954 vs full LogReg ≈ 0.916), which matters under imbalance.

### Course baselines (Dermer)

For external reference, the course provides project baselines prepared by **Lisa Dermer** (same binary Health & Personal Care setting; their reported test support is 91,435, so this is a **reference comparison**, not an identical split):

| Baseline (Dermer) | Accuracy | Macro-F1 | Neg. F1 | Pos. F1 |
| --- | ---: | ---: | ---: | ---: |
| Basic (limited hyperparameter tuning) | 0.9282 | 0.8909 | 0.8270 | 0.9547 |
| Advanced (more advanced tuning, limited feature set) | 0.9651 | 0.9479 | 0.9179 | 0.9778 |

| This project | Macro-F1 |
| --- | ---: |
| LogReg full (ours) | 0.9458 |
| DistilBERT (ours) | 0.9665 |
| RoBERTa (ours) | 0.9708 |

Our tuned TF-IDF + LogReg **matches the advanced classical course baseline** (macro-F1 0.9458 vs 0.9479 — essentially tied given different evaluation sets). Both course matrices and ours show the same imbalance pattern: negatives are harder than positives. **Transformers improve further** on quality (about +2–2.5 pp macro-F1 over our LogReg / the advanced course baseline) while trading off train time, inference cost, and model size, which is the core of the research question.

### Cost

| Model | Train | Infer ms/review | Size | Peak GPU | Peak CPU |
| --- | --- | ---: | ---: | ---: | ---: |
| LogReg full | ~0.4 min CPU | 0.03 | ~4.5 MB | n/a | 100% |
| LogReg small | ~0.4 min CPU | 0.03 | ~4.6 MB | n/a | 100% |
| DistilBERT | ~5.6 min GPU | 0.74 | ~256 MB | 100% | n/a |
| RoBERTa | ~10.5 min GPU | 1.33 | ~479 MB | 100% | n/a |

Train / inference times above are from the **RTX 4060 Ti + Ryzen 7 9800X3D** run logs. **Peak GPU** / **Peak CPU** are Task Manager utilization: LogReg is CPU-only (**Peak CPU ~100%**, GPU n/a); transformers use the GPU (**Peak GPU ~100%** for most of training, Peak CPU n/a). Model size and F1/accuracy are unchanged from the evaluated checkpoints.

RoBERTa is best on pure quality, but DistilBERT is within **~0.4 pp macro-F1**, trains faster, is smaller, and is ~1.7× faster at inference.

### Are transformers worth it?

**Yes, if quality is the priority** — especially negative-class recall/precision in a consumer-health review setting.  
**Not automatically** — full LogReg already reaches ~0.946 macro-F1 with tiny storage and much faster inference.  
**Best practical pick from this run:** DistilBERT (also selected by the project’s automated rule: within 1 pp of best F1 and ≥1.5× faster inference than RoBERTa)."""
        ),
        code(
            """print("Automated selection from evaluate:")
print(json.dumps(selection["decision"], indent=2))"""
        ),
        md(
            """### Limitations

- Transformer hyperparameters were explored within the proposal band but not with an exhaustive grid (compute-limited).
- Peak GPU / Peak CPU in the cost table are **utilization**, not GiB allocated: LogReg → Peak CPU ~100% (GPU n/a); transformers → Peak GPU ~100% (CPU n/a).
- Results are for one Amazon category; other domains may shift the quality/cost tradeoff.
- Inference timings include full test-set batched prediction; real single-review latency can differ.

### Conclusion

On Amazon Health & Personal Care binary sentiment, **tuned TF-IDF + LogReg is a strong baseline**, but **RoBERTa/DistilBERT still improve macro-F1 by ~2–2.5 points** at substantially higher train time, disk, and inference cost. For this project’s research question, transformers are justified when the extra quality matters; DistilBERT offers most of RoBERTa’s gain at lower cost."""
        ),
        md(
            """## 8. References / artifacts

- Dataset: Hou et al., “Bridging Language and Items for Retrieval and Recommendation,” arXiv:2403.03952, 2024.
- Models: `roberta-base`, `distilbert-base-uncased` (Hugging Face).
- Metrics: `outputs/metrics/model_comparison.csv`, per-model `*_test_metrics.json`
- Figures: `outputs/figures/`
- Config: `configs/default.yaml`

**Submission note:** Do not clear cell outputs before turning this notebook in. Large raw data / checkpoints are not needed if metrics and figures are already embedded or present as small files."""
        ),
    ]

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"Wrote {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
