"""Download Amazon Reviews 2023 Health_and_Personal_Care reviews."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from amazon_sentiment.config import ensure_dirs, load_config


def download_via_url(url: str, destination: Path) -> Path:
    """Download a file with a simple progress callback."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already present: {destination}")
        return destination

    print(f"Downloading:\n  {url}\n-> {destination}")

    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        pct = min(100.0, downloaded * 100.0 / total_size)
        if block_num % 50 == 0 or pct >= 100.0:
            print(f"  {pct:5.1f}% ({downloaded / 1e6:.1f} / {total_size / 1e6:.1f} MB)")

    urllib.request.urlretrieve(url, destination, reporthook=_reporthook)
    print("Download complete.")
    return destination


def download_via_huggingface(cfg_name: str, dataset_name: str, destination: Path) -> Path:
    """Fallback: stream the HF dataset and write a local jsonl.gz."""
    import gzip
    import json

    from datasets import load_dataset

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already present: {destination}")
        return destination

    print(f"Loading Hugging Face dataset {dataset_name} / {cfg_name} ...")
    ds = load_dataset(dataset_name, cfg_name, split="full", trust_remote_code=True)

    print(f"Writing {len(ds):,} rows -> {destination}")
    with gzip.open(destination, "wt", encoding="utf-8") as handle:
        for row in ds:
            handle.write(json.dumps(row) + "\n")
    print("Hugging Face export complete.")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to YAML config")
    parser.add_argument(
        "--source",
        choices=["url", "hf"],
        default="url",
        help="Download from McAuley URL (default) or Hugging Face datasets",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    out = Path(cfg["data"]["raw_dir"]) / cfg["data"]["raw_filename"]
    if args.source == "url":
        try:
            download_via_url(cfg["data"]["download_url"], out)
        except Exception as exc:  # noqa: BLE001 - surface fallback advice
            print(f"URL download failed ({exc}). Retrying via Hugging Face...")
            download_via_huggingface(
                cfg["data"]["hf_config"],
                cfg["data"]["hf_dataset"],
                out,
            )
    else:
        download_via_huggingface(
            cfg["data"]["hf_config"],
            cfg["data"]["hf_dataset"],
            out,
        )


if __name__ == "__main__":
    main()
