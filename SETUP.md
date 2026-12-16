# Manual setup checklist (CS345 Final Project)

Your machine already has an **RTX 4060 Ti (16 GB)** and NVIDIA driver with **CUDA 12.3** reported by `nvidia-smi`. The repo code is scaffolded; you still need to do the steps below locally.

## 1. Use the correct GitHub repo

This project lives in:

- Local: `Desktop/CS345/Final Project/CS345-Final-Project`
- Remote: `https://github.com/SGBooky/CS345-Final-Project.git`

Do **not** put this work in `CS-457-Final-Project` (that is your networks game).

## 2. Python environment (manual)

Python **3.11 or 3.12** is the safest for PyTorch + Transformers. You currently have **3.13** system-wide; it may work, but if installs fail, create a 3.12 venv.

```powershell
cd "C:\Users\bbsch\OneDrive\Desktop\CS345\Final Project\CS345-Final-Project"

# Option A: use current Python
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Option B (recommended if wheels fail): install Python 3.12 from python.org,
# then:
# py -3.12 -m venv .venv
# .\.venv\Scripts\Activate.ps1
```

## 3. Install PyTorch with CUDA (manual — important)

Install the CUDA build that matches your GPU stack **before** the rest of `requirements.txt`:

```powershell
# Python 3.13 needs a newer CUDA wheel index (cu121 has no cp313 Windows wheels).
# cu126 works with an RTX 4060 Ti on current drivers.
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Verify:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

You want `True` and `NVIDIA GeForce RTX 4060 Ti`.

If that prints `False`, fix drivers/CUDA wheel choice before training transformers.

## 4. Install project dependencies (manual)

```powershell
pip install -r requirements.txt
pip install -e .
```

## 5. Hugging Face access (manual, usually required)

Transformer weights download from Hugging Face (`roberta-base`, `distilbert-base-uncased`).

1. Create a free account at https://huggingface.co
2. Create an access token (read) at https://huggingface.co/settings/tokens
3. Log in once:

```powershell
huggingface-cli login
# paste token when prompted
```

Optional: accept any model license pages if a download is gated (base RoBERTa/DistilBERT are normally public).

## 6. Download the dataset (semi-automatic)

Category: **Health_and_Personal_Care** (~494.1k reviews) from Amazon Reviews 2023.

Preferred scripted download:

```powershell
$env:PYTHONPATH = "src"
python -m amazon_sentiment.download_data
```

Fallback if the UCSD URL is blocked:

```powershell
python -m amazon_sentiment.download_data --source hf
```

Manual browser download (if both fail):

1. Open https://amazon-reviews-2023.github.io/
2. Find **Health_and_Personal_Care** → review file
3. Save as `data/raw/Health_and_Personal_Care.jsonl.gz`

Dataset citation (required in your report):

> Hou et al., “Bridging Language and Items for Retrieval and Recommendation,” arXiv:2403.03952, 2024.

## 7. Disk / time expectations (plan for these)

| Item | Rough size / time |
| --- | --- |
| Raw jsonl.gz | hundreds of MB (compressed) |
| Processed CSVs (~50k sample) | tens of MB |
| RoBERTa checkpoints | several GB under `models/` |
| DistilBERT checkpoints | smaller than RoBERTa |
| Baseline train on 50k | minutes on CPU |
| RoBERTa 2–3 epochs on 50k | often tens of minutes on 4060 Ti |
| Full 494k fine-tune | much longer; only if pilot + 50k succeed |

## 8. Run order (after setup)

Pilot first (proposal step: validate 5k):

```powershell
$env:PYTHONPATH = "src"
python -m amazon_sentiment.preprocess --pilot
python -m amazon_sentiment.train_baseline
python -m amazon_sentiment.train_transformer --model roberta
```

Then ~50k comparison:

```powershell
python -m amazon_sentiment.preprocess
python -m amazon_sentiment.train_baseline
python -m amazon_sentiment.train_transformer --model both
python -m amazon_sentiment.evaluate
```

Or one-shot:

```powershell
python scripts/run_pipeline.py --pilot
python scripts/run_pipeline.py --transformers both
```

Inference smoke test:

```powershell
python -m amazon_sentiment.predict --text "Great vitamins. Helped my energy without stomach issues."
```

## 9. GitHub (manual)

Repo remote already points at `SGBooky/CS345-Final-Project`. After the scaffold is committed:

```powershell
git add .
git commit -m "Scaffold CS345 Amazon sentiment classification project"
git push -u origin main
```

Do **not** commit `data/raw/*`, large checkpoints, or `.venv/` (already gitignored).

## 10. Course deliverables you still write yourself

The repo automates experiments; you still need to produce:

- Final report / presentation slides per CS345 rubric
- Discussion answering the research question (accuracy vs compute for transformers)
- Screenshots / tables from `outputs/metrics` and `outputs/figures`
- Proper dataset + model citations

Proposal PDF is saved at `docs/project_proposal.pdf`.
