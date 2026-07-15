from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import dataset_path


CANONICAL_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


def read_interactions(config: dict[str, Any], project_root: Path) -> pd.DataFrame:
    path = dataset_path(config, project_root)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {path}\n"
            "Place the configured interaction file at this path."
        )

    fields = config["dataset"]["fields"]
    rename_map = {source: target for target, source in fields.items()}
    max_rows = config.get("runtime", {}).get("max_interactions")
    frame = pd.read_csv(path, usecols=list(rename_map), nrows=max_rows)
    frame = frame.rename(columns=rename_map)
    frame = frame[CANONICAL_COLUMNS].dropna()

    threshold = float(config.get("filtering", {}).get("implicit_threshold", 0))
    frame = frame[frame["rating"].astype(float) >= threshold].copy()
    frame["timestamp"] = frame["timestamp"].astype("int64")
    frame = frame.sort_values(["user_id", "timestamp", "item_id"]).reset_index(drop=True)
    return filter_interactions(frame, config)


def filter_interactions(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    filtering = config.get("filtering", {})
    min_user = int(filtering.get("min_user_interactions", 1))
    min_item = int(filtering.get("min_item_interactions", 1))

    current = frame.copy()
    while len(current):
        before = len(current)
        user_counts = current["user_id"].value_counts()
        item_counts = current["item_id"].value_counts()
        current = current[
            current["user_id"].isin(user_counts[user_counts >= min_user].index)
            & current["item_id"].isin(item_counts[item_counts >= min_item].index)
        ].copy()
        if len(current) == before:
            break
    return current.reset_index(drop=True)


def summarize(frame: pd.DataFrame) -> dict[str, float | int]:
    users = frame["user_id"].nunique()
    items = frame["item_id"].nunique()
    interactions = len(frame)
    possible = users * items
    sparsity = 1.0 - (interactions / possible) if possible else 0.0
    return {
        "users": int(users),
        "items": int(items),
        "interactions": int(interactions),
        "sparsity": float(sparsity),
        "mean_user_interactions": float(interactions / users) if users else 0.0,
    }
