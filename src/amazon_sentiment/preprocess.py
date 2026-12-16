"""Clean reviews, map star ratings to binary labels, and create splits.

Binary scheme (course mandate): 1-2 -> negative (0), 4-5 -> positive (1).
3-star reviews are discarded.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from amazon_sentiment import STAR_TO_LABEL
from amazon_sentiment.config import ensure_dirs, load_config

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: object) -> str:
    """Collapse whitespace and coerce nulls to empty strings."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).replace("\u0000", " ")
    return _WHITESPACE_RE.sub(" ", text).strip()


def stars_to_label(rating: float) -> int | None:
    """Map 1-2 -> 0 and 4-5 -> 1. Returns None for 3-star or invalid ratings."""
    try:
        star = int(round(float(rating)))
    except (TypeError, ValueError):
        return None
    return STAR_TO_LABEL.get(star)


def load_raw_reviews(path: Path, sample_size: int | None, seed: int) -> pd.DataFrame:
    """Load jsonl or jsonl.gz reviews into a DataFrame."""
    print(f"Reading {path} ...")
    df = pd.read_json(path, lines=True, compression="infer")
    print(f"Loaded {len(df):,} raw rows")

    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
        print(f"Sampled down to {len(df):,} rows (sample_size={sample_size})")
    return df


def build_labeled_frame(df: pd.DataFrame, text_fields: list[str]) -> pd.DataFrame:
    """Create combined text + sentiment label columns."""
    parts = [
        df[field].map(normalize_text) for field in text_fields if field in df.columns
    ]
    if not parts:
        raise KeyError(f"None of {text_fields} found in columns: {list(df.columns)}")

    combined = parts[0]
    for part in parts[1:]:
        combined = (combined + " " + part).str.strip()

    out = pd.DataFrame(
        {
            "text": combined,
            "rating": df["rating"],
            "label": df["rating"].map(stars_to_label),
        }
    )
    before = len(out)
    out = out.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)
    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    print(f"Kept {len(out):,} / {before:,} rows after label+text filtering")
    print("Label counts:\n", out["label"].value_counts().sort_index().to_string())
    return out


def stratified_splits(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train/val/test splits."""
    del test_ratio  # derived from remainder for numerical stability
    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=df["label"],
    )
    relative_val = val_ratio / (val_ratio + (1.0 - train_ratio - val_ratio))
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - relative_val),
        random_state=seed,
        stratify=temp_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    processed_dir: Path,
) -> None:
    """Persist CSV splits and a small JSON manifest."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_path = processed_dir / "train.csv"
    val_path = processed_dir / "val.csv"
    test_path = processed_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    manifest = {
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "label_distribution": {
            "train": train_df["label"].value_counts().sort_index().to_dict(),
            "val": val_df["label"].value_counts().sort_index().to_dict(),
            "test": test_df["label"].value_counts().sort_index().to_dict(),
        },
        "files": {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
        },
    }
    manifest_path = processed_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote splits to {processed_dir}")
    print(json.dumps(manifest["label_distribution"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Use pilot_size (5k) instead of sample_size (~50k)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the entire downloaded category (ignore sample_size)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    raw_path = Path(cfg["data"]["raw_dir"]) / cfg["data"]["raw_filename"]
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw data at {raw_path}. Run: python -m amazon_sentiment.download_data"
        )

    if args.full:
        sample_size: int | None = None
    elif args.pilot:
        sample_size = int(cfg["data"]["pilot_size"])
    else:
        sample_size = int(cfg["data"]["sample_size"])

    raw_df = load_raw_reviews(raw_path, sample_size=sample_size, seed=int(cfg["seed"]))
    labeled = build_labeled_frame(raw_df, list(cfg["data"]["text_fields"]))
    train_df, val_df, test_df = stratified_splits(
        labeled,
        train_ratio=float(cfg["data"]["train_ratio"]),
        val_ratio=float(cfg["data"]["val_ratio"]),
        test_ratio=float(cfg["data"]["test_ratio"]),
        seed=int(cfg["seed"]),
    )
    save_splits(train_df, val_df, test_df, Path(cfg["data"]["processed_dir"]))


if __name__ == "__main__":
    main()
