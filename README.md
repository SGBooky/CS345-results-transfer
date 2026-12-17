# Sentiment Classification of Amazon Health & Personal Care Reviews

**Course:** CS 345 — Machine Learning Foundations and Practice  
**Student:** Ben Schlicting  
**Repo:** [SGBooky/CS345-Final-Project](https://github.com/SGBooky/CS345-Final-Project)

## Research question

Do transformer-based models improve sentiment classification enough to justify their extra compute versus lighter models?

## Dataset

Amazon Reviews **2023** category **`Health_and_Personal_Care`** (~494,100 reviews).  
**Binary** labels from star ratings (3-star reviews discarded per course mandate):

| Stars | Label | Class    |
| ----- | ----- | -------- |
| 1–2   | 0     | negative |
| 4–5   | 1     | positive |

Inputs: review **title + text**. Splits: **80% / 10% / 10%** train/val/test (stratified).  
Split first, then optionally downsample **train** for transformer-matched LogReg runs (test never changes).

## Models

| Model                        | Role                                                         |
| ---------------------------- | ------------------------------------------------------------ |
| TF-IDF + Logistic Regression | Required baseline (joint `GridSearchCV`, `scoring=f1_macro`) |
| RoBERTa-base                 | Required advanced model                                      |
| DistilBERT                   | Optional cheaper transformer                                 |

Baseline cost comparison: train on **full train split** and on a **small train subsample** (same held-out test).

## Quick start

See **[SETUP.md](SETUP.md)** for everything you must install/configure manually (Python venv, CUDA PyTorch, Hugging Face login, dataset download).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .

$env:PYTHONPATH = "src"
python -m amazon_sentiment.download_data
# Prefer --full for LogReg; use default/~50k sample if transformers are limited by GPU
python -m amazon_sentiment.preprocess --full
python -m amazon_sentiment.train_baseline --tag full
python -m amazon_sentiment.train_baseline --small
# Transformers need a GPU (local 4060 Ti or Colab/lab)
python -m amazon_sentiment.train_transformer --model roberta
python -m amazon_sentiment.evaluate
```

`evaluate` writes `outputs/metrics/model_comparison.csv` with macro-F1, train time, inference ms/review, model size, and peak GPU memory (when logged).

## Repo layout

```
configs/default.yaml          # hyperparameters
src/amazon_sentiment/         # download → preprocess → train → evaluate → predict
scripts/run_pipeline.py       # end-to-end runner
notebooks/01_eda.ipynb        # exploratory analysis
notebooks/02_final_report.ipynb  # graded project report
data/raw/                     # downloaded jsonl.gz (not committed)
data/processed/               # train/val/test CSVs (not committed)
models/                       # checkpoints (not committed)
outputs/metrics|figures/      # result artifacts
docs/project_proposal.pdf     # submitted proposal
```

## Hardware note

Proposal settings assume an **RTX 4060ti 16 GB / 64 GB RAM** machine for transformers: max length 256, batch 8–16, grad accumulation 2–4, LR 1e-5–2e-5, 2–3 epochs.  
TF-IDF + LogReg runs on **CPU** (full data + GridSearchCV is fine). Start transformers with a **5k pilot**, then **~50k**, then scale if feasible.
