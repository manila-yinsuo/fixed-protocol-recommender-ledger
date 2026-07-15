#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from recsys_smoke.config import output_path, load_config  # noqa: E402
from recsys_smoke.pipeline import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run recommender smoke experiment.")
    parser.add_argument("--config", default=PROJECT_ROOT / "configs" / "formal-movielens25m-500k-v1.yaml")
    args = parser.parse_args()

    results = run(args.config)
    config, project_root = load_config(args.config)
    print(results.to_string(index=False))
    print(f"wrote: {output_path(config, project_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
