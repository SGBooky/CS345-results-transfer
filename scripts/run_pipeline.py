"""Convenience runner for the end-to-end experiment pipeline."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"


def run_step(module: str, extra: list[str] | None = None) -> None:
    """Run a package module with the repo src/ on PYTHONPATH."""
    cmd = [sys.executable, "-m", module, *(extra or [])]
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC}{os.pathsep}{existing}" if existing else str(SRC)
    print(f"\n>>> {' '.join(cmd)}")
    completed = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Use 5k pilot sample")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-transformers", action="store_true")
    parser.add_argument(
        "--transformers",
        choices=["roberta", "distilbert", "both"],
        default="both",
    )
    args = parser.parse_args()

    if not args.skip_download:
        run_step("amazon_sentiment.download_data")

    preprocess_flags = ["--pilot"] if args.pilot else ["--full"]
    run_step("amazon_sentiment.preprocess", preprocess_flags)
    run_step("amazon_sentiment.train_baseline", ["--tag", "full"])
    run_step("amazon_sentiment.train_baseline", ["--small"])

    if not args.skip_transformers:
        run_step("amazon_sentiment.train_transformer", ["--model", args.transformers])

    run_step("amazon_sentiment.evaluate")


if __name__ == "__main__":
    main()
