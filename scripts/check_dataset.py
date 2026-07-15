#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from recsys_smoke.config import dataset_path, load_config  # noqa: E402
from recsys_smoke.data import read_interactions, summarize  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Check smoke dataset.")
    parser.add_argument("--config", default=PROJECT_ROOT / "configs" / "formal-movielens25m-500k-v1.yaml")
    args = parser.parse_args()

    config, project_root = load_config(args.config)
    path = dataset_path(config, project_root)
    if not path.exists():
        print(
            f"Missing dataset file: {path}\n"
            "Place the configured interaction file at this path.",
            file=sys.stderr,
        )
        return 1

    interactions = read_interactions(config, project_root)
    print(f"dataset_file: {path}")
    for key, value in summarize(interactions).items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
