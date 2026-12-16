"""CLI inference helper for the selected (or specified) sentiment model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from amazon_sentiment import LABEL_NAMES
from amazon_sentiment.config import load_config


def load_selection(metrics_dir: Path) -> str | None:
    """Read evaluate.py's selected model name, if available."""
    path = metrics_dir / "final_model_selection.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("decision", {}).get("selected_model")


def predict_baseline(text: str, model_path: Path) -> dict[str, Any]:
    """Predict with the sklearn pipeline."""
    pipeline = joblib.load(model_path)
    pred = int(pipeline.predict([text])[0])
    proba = None
    if hasattr(pipeline, "predict_proba"):
        proba = {
            LABEL_NAMES[i]: float(p)
            for i, p in enumerate(pipeline.predict_proba([text])[0])
        }
    return {"label": pred, "sentiment": LABEL_NAMES[pred], "probabilities": proba}


def predict_transformer(text: str, model_dir: Path) -> dict[str, Any]:
    """Predict with a saved Hugging Face checkpoint."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    pred = int(torch.argmax(logits, dim=-1).item())
    return {
        "label": pred,
        "sentiment": LABEL_NAMES[pred],
        "probabilities": {LABEL_NAMES[i]: float(p) for i, p in enumerate(probs)},
    }


def resolve_model_dir(cfg: dict[str, Any], model_key: str) -> tuple[str, Path]:
    """Map a short model key to on-disk artifacts."""
    models_dir = Path(cfg["paths"]["models_dir"])
    if model_key in ("tfidf_logreg", "tfidf_logreg_full"):
        full_path = models_dir / "tfidf_logreg_full" / "model.joblib"
        legacy_path = models_dir / "tfidf_logreg" / "model.joblib"
        return "baseline", full_path if full_path.exists() else legacy_path
    if model_key == "tfidf_logreg_small":
        return "baseline", models_dir / "tfidf_logreg_small" / "model.joblib"
    if model_key in ("roberta-base", "roberta"):
        return "transformer", models_dir / "roberta-base" / "best"
    if model_key in ("distilbert-base-uncased", "distilbert"):
        return "transformer", models_dir / "distilbert-base-uncased" / "best"
    raise ValueError(f"Unknown model key: {model_key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--text", required=True, help="Review title + body text")
    parser.add_argument(
        "--model",
        default=None,
        help="tfidf_logreg_full | tfidf_logreg_small | roberta-base | "
        "distilbert-base-uncased (default: evaluate.py selection, else roberta-base)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_key = (
        args.model
        or load_selection(Path(cfg["paths"]["metrics_dir"]))
        or "roberta-base"
    )
    kind, path = resolve_model_dir(cfg, model_key)
    if not path.exists():
        raise SystemExit(f"Model artifact not found: {path}")

    if kind == "baseline":
        result = predict_baseline(args.text, path)
    else:
        result = predict_transformer(args.text, path)

    result["model"] = model_key
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
