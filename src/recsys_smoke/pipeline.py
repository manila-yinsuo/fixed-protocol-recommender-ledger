from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from .config import load_config, output_path, per_user_output_path
from .data import read_interactions
from .metrics import evaluate_topk_per_user, summarize_topk
from .models import build_model
from .splits import make_split


def run(config_path: str | Path) -> pd.DataFrame:
    config, project_root = load_config(config_path)
    interactions = read_interactions(config, project_root)
    if interactions.empty:
        raise ValueError("No interactions left after filtering; relax filtering or inspect the dataset.")

    rows: list[dict[str, Any]] = []
    runtime = config.get("runtime", {})
    top_k = int(runtime.get("top_k", 20))
    max_eval_users = runtime.get("max_eval_users")
    max_eval_users = int(max_eval_users) if max_eval_users is not None else None
    save_per_user_metrics = bool(runtime.get("save_per_user_metrics", False))
    per_user_frames: list[pd.DataFrame] = []

    for seed in config.get("seeds", [0]):
        for split_name in config["splits"]:
            split = make_split(interactions, split_name, int(seed))
            all_items = sorted(split.train["item_id"].unique())
            for model_name in config["baselines"]:
                model = build_model(model_name, config)
                train_start = perf_counter()
                model.fit(split.train, all_items, int(seed))
                train_seconds = perf_counter() - train_start

                eval_start = perf_counter()
                per_user = evaluate_topk_per_user(
                    model,
                    split.train,
                    split.test,
                    all_items=all_items,
                    k=top_k,
                    max_users=max_eval_users,
                )
                metrics = summarize_topk(per_user)
                eval_seconds = perf_counter() - eval_start

                if save_per_user_metrics:
                    details = per_user.copy()
                    details.insert(0, "seed", int(seed))
                    details.insert(0, "model", model_name)
                    details.insert(0, "split_protocol", split.name)
                    details.insert(0, "dataset", config["dataset"]["name"])
                    per_user_frames.append(details)

                rows.append(
                    {
                        "dataset": config["dataset"]["name"],
                        "split_protocol": split.name,
                        "model": model_name,
                        "seed": int(seed),
                        "recall_at_20": metrics["recall_at_k"],
                        "ndcg_at_20": metrics["ndcg_at_k"],
                        "mrr_at_20": metrics["mrr_at_k"],
                        "train_seconds": train_seconds,
                        "eval_seconds": eval_seconds,
                        "train_interactions": len(split.train),
                        "valid_interactions": len(split.valid),
                        "test_interactions": len(split.test),
                        "evaluated_users": metrics["evaluated_users"],
                    }
                )

    results = pd.DataFrame(rows)
    destination = output_path(config, project_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination, index=False)
    if save_per_user_metrics:
        details_destination = per_user_output_path(config, project_root)
        pd.concat(per_user_frames, ignore_index=True).to_csv(details_destination, index=False)
    return results
