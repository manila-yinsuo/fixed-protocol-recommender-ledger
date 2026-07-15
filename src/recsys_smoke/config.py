from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import yaml


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    return config, config_path.parent.parent


def dataset_path(config: dict[str, Any], project_root: Path) -> Path:
    dataset = config["dataset"]
    return project_root / dataset["raw_dir"] / dataset["interaction_file"]


def output_path(config: dict[str, Any], project_root: Path) -> Path:
    dataset_name = str(config["dataset"]["name"])
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", dataset_name).strip("_").lower()
    return project_root / "results" / "raw" / f"smoke_{safe_name}.csv"


def per_user_output_path(config: dict[str, Any], project_root: Path) -> Path:
    destination = output_path(config, project_root)
    return destination.with_name(destination.name.replace("smoke_", "per_user_", 1))
