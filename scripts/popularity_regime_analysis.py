#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from recsys_smoke.config import load_config  # noqa: E402
from recsys_smoke.data import read_interactions  # noqa: E402
from recsys_smoke.metrics import _ndcg, user_items  # noqa: E402
from recsys_smoke.models import build_model  # noqa: E402
from recsys_smoke.splits import make_split  # noqa: E402

CONFIG_PATHS = [
    PROJECT_ROOT / "configs" / "formal-movielens25m-500k-v1.yaml",
    PROJECT_ROOT / "configs" / "formal-amazon-reviews2023-musical-instruments-100k-v1.yaml",
]
REGIMES = ("head", "mid", "tail")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze popularity concentration and head/mid/tail metrics.")
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--raw-dir", default=PROJECT_ROOT / "results" / "raw")
    parser.add_argument("--tables-dir", default=PROJECT_ROOT / "results" / "tables")
    args = parser.parse_args()

    self_check()
    if args.self_check_only:
        print("popularity_regime_analysis self-check: OK")
        return 0

    concentration_rows: list[dict[str, object]] = []
    seed_rows: list[dict[str, object]] = []

    for config_path in CONFIG_PATHS:
        config, project_root = load_config(config_path)
        interactions = read_interactions(config, project_root)
        dataset = config["dataset"]["name"]
        concentration_rows.append(concentration_summary(dataset, interactions))

        runtime = config.get("runtime", {})
        top_k = int(runtime.get("top_k", 20))
        max_users = runtime.get("max_eval_users")
        max_users = int(max_users) if max_users is not None else None

        for seed in config.get("seeds", [0]):
            for split_name in config["splits"]:
                split = make_split(interactions, split_name, int(seed))
                all_items = sorted(split.train["item_id"].unique())
                regime_by_item = assign_regimes(split.train)
                regime_item_counts = Counter(regime_by_item.values())

                for model_name in config["baselines"]:
                    model = build_model(model_name, config)
                    model.fit(split.train, all_items, int(seed))
                    metrics = evaluate_regimes(
                        model,
                        split.train,
                        split.test,
                        all_items=all_items,
                        regime_by_item=regime_by_item,
                        k=top_k,
                        max_users=max_users,
                    )
                    for regime in REGIMES:
                        row = metrics[regime]
                        seed_rows.append(
                            {
                                "dataset": dataset,
                                "split_protocol": split.name,
                                "seed": int(seed),
                                "model": model_name,
                                "regime": regime,
                                "train_items": regime_item_counts.get(regime, 0),
                                **row,
                            }
                        )

    concentration = pd.DataFrame(concentration_rows).sort_values("dataset").reset_index(drop=True)
    seed_level = pd.DataFrame(seed_rows)
    aggregate = aggregate_metrics(seed_level)

    raw_dir = Path(args.raw_dir)
    tables_dir = Path(args.tables_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    seed_level.to_csv(raw_dir / "popularity_regime_seed_level.csv", index=False)
    write_table(concentration, tables_dir / "popularity_concentration_summary")
    write_table(aggregate, tables_dir / "popularity_regime_metrics")

    print("popularity_regime_analysis self-check: OK")
    print(f"wrote: {raw_dir / 'popularity_regime_seed_level.csv'}")
    print(f"wrote: {tables_dir / 'popularity_concentration_summary.csv'}")
    print(f"wrote: {tables_dir / 'popularity_concentration_summary.md'}")
    print(f"wrote: {tables_dir / 'popularity_regime_metrics.csv'}")
    print(f"wrote: {tables_dir / 'popularity_regime_metrics.md'}")
    return 0


def gini(values: Iterable[float]) -> float:
    array = np.sort(np.asarray(list(values), dtype=float))
    if len(array) == 0 or array.sum() == 0:
        return 0.0
    if np.any(array < 0):
        raise ValueError("Gini values must be non-negative.")
    indices = np.arange(1, len(array) + 1, dtype=float)
    return float((2.0 * np.sum(indices * array) / (len(array) * array.sum())) - ((len(array) + 1) / len(array)))


def concentration_summary(dataset: str, interactions: pd.DataFrame) -> dict[str, object]:
    counts = interactions["item_id"].value_counts().sort_values(ascending=False)
    total = int(counts.sum())
    return {
        "dataset": dataset,
        "items": int(len(counts)),
        "interactions": total,
        "item_count_gini": gini(counts.to_numpy()),
        "top_1pct_share": top_share(counts, 0.01),
        "top_5pct_share": top_share(counts, 0.05),
        "top_10pct_share": top_share(counts, 0.10),
        "mean_interactions_per_item": float(counts.mean()) if len(counts) else 0.0,
        "median_interactions_per_item": float(counts.median()) if len(counts) else 0.0,
    }


def top_share(counts: pd.Series, fraction: float) -> float:
    if len(counts) == 0 or counts.sum() == 0:
        return 0.0
    count = max(1, int(np.ceil(len(counts) * fraction)))
    return float(counts.iloc[:count].sum() / counts.sum())


def assign_regimes(train: pd.DataFrame) -> dict[object, str]:
    counts = train["item_id"].value_counts().rename_axis("item_id").reset_index(name="count")
    counts["item_key"] = counts["item_id"].map(str)
    counts = counts.sort_values(["count", "item_key"], ascending=[False, True]).reset_index(drop=True)
    item_count = len(counts)
    head_end = int(np.ceil(item_count * 0.20))
    mid_end = int(np.ceil(item_count * 0.50))
    return {
        item_id: "head" if index < head_end else "mid" if index < mid_end else "tail"
        for index, item_id in enumerate(counts["item_id"])
    }


def evaluate_regimes(
    model: object,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    all_items: Iterable[object],
    regime_by_item: dict[object, str],
    k: int,
    max_users: int | None,
) -> dict[str, dict[str, float | int]]:
    train_by_user = user_items(train)
    test_by_user = user_items(test)
    item_list = sorted(all_items)
    users = list(test_by_user)
    if max_users is not None:
        users = users[:max_users]

    scores_by_regime = {
        regime: {"recall": [], "ndcg": [], "mrr": [], "positive_count": 0}
        for regime in REGIMES
    }

    for user_id in users:
        seen = train_by_user.get(user_id, set())
        candidates = [item for item in item_list if item not in seen]
        relevant = test_by_user[user_id].intersection(candidates)
        if not candidates or not relevant:
            continue

        scores = model.score(user_id, candidates)
        order = np.argsort(-scores, kind="stable")[:k]
        ranked = [candidates[index] for index in order]

        for regime in REGIMES:
            regime_relevant = {item for item in relevant if regime_by_item.get(item) == regime}
            if not regime_relevant:
                continue
            hit_positions = [
                index for index, item in enumerate(ranked, start=1) if item in regime_relevant
            ]
            values = scores_by_regime[regime]
            values["recall"].append(len(hit_positions) / len(regime_relevant))
            values["ndcg"].append(_ndcg(hit_positions, min(len(regime_relevant), k)))
            values["mrr"].append((1.0 / hit_positions[0]) if hit_positions else 0.0)
            values["positive_count"] += len(regime_relevant)

    total_positives = sum(int(values["positive_count"]) for values in scores_by_regime.values())
    output: dict[str, dict[str, float | int]] = {}
    for regime, values in scores_by_regime.items():
        recalls = values["recall"]
        ndcgs = values["ndcg"]
        mrrs = values["mrr"]
        positive_count = int(values["positive_count"])
        output[regime] = {
            "test_positive_count": positive_count,
            "test_positive_share": (positive_count / total_positives) if total_positives else 0.0,
            "evaluated_users": len(recalls),
            "recall_at_20": float(np.mean(recalls)) if recalls else 0.0,
            "ndcg_at_20": float(np.mean(ndcgs)) if ndcgs else 0.0,
            "mrr_at_20": float(np.mean(mrrs)) if mrrs else 0.0,
        }
    return output


def aggregate_metrics(seed_level: pd.DataFrame) -> pd.DataFrame:
    aggregate = (
        seed_level.groupby(["dataset", "split_protocol", "model", "regime"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            train_items_mean=("train_items", "mean"),
            test_positive_share_mean=("test_positive_share", "mean"),
            test_positive_share_std=("test_positive_share", "std"),
            evaluated_users_mean=("evaluated_users", "mean"),
            recall_at_20_mean=("recall_at_20", "mean"),
            recall_at_20_std=("recall_at_20", "std"),
            ndcg_at_20_mean=("ndcg_at_20", "mean"),
            ndcg_at_20_std=("ndcg_at_20", "std"),
            mrr_at_20_mean=("mrr_at_20", "mean"),
            mrr_at_20_std=("mrr_at_20", "std"),
        )
        .fillna(0)
    )
    regime_order = pd.Categorical(aggregate["regime"], categories=REGIMES, ordered=True)
    aggregate = aggregate.assign(_regime_order=regime_order)
    return aggregate.sort_values(
        ["dataset", "split_protocol", "model", "_regime_order"]
    ).drop(columns="_regime_order").reset_index(drop=True)


def write_table(frame: pd.DataFrame, destination: Path) -> None:
    frame.to_csv(destination.with_suffix(".csv"), index=False)
    destination.with_suffix(".md").write_text(to_markdown(frame), encoding="utf-8")


def to_markdown(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include="float").columns:
        display[column] = display[column].map(lambda value: f"{value:.6f}")
    headers = list(display.columns)
    rows = [[str(value) for value in row] for row in display.itertuples(index=False, name=None)]
    widths = [
        max(len(header), *(len(row[index]) for row in rows)) if rows else len(header)
        for index, header in enumerate(headers)
    ]
    lines = [
        "| " + " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)) + " |",
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    lines.extend(
        "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(headers))) + " |"
        for row in rows
    )
    return "\n".join(lines) + "\n"


def self_check() -> None:
    assert abs(gini([1, 1, 1])) < 1e-12
    assert abs(gini([0, 0, 1]) - (2.0 / 3.0)) < 1e-12

    train = pd.DataFrame(
        [(item, item, 1.0, item) for item in range(10, 0, -1) for _ in range(item)],
        columns=["user_id", "item_id", "rating", "timestamp"],
    )
    regimes = assign_regimes(train)
    counts = Counter(regimes.values())
    assert counts == {"head": 2, "mid": 3, "tail": 5}

    class ScoreByItem:
        def score(self, user_id: object, candidates: list[object]) -> np.ndarray:
            return np.asarray(candidates, dtype=float)

    tiny_train = pd.DataFrame(
        [("u1", 1, 1.0, 1), ("u2", 1, 1.0, 1)],
        columns=["user_id", "item_id", "rating", "timestamp"],
    )
    tiny_test = pd.DataFrame(
        [("u1", 3, 1.0, 2), ("u2", 2, 1.0, 2)],
        columns=["user_id", "item_id", "rating", "timestamp"],
    )
    result = evaluate_regimes(
        ScoreByItem(),
        tiny_train,
        tiny_test,
        all_items=[1, 2, 3],
        regime_by_item={1: "tail", 2: "mid", 3: "head"},
        k=2,
        max_users=2,
    )
    assert result["head"]["recall_at_20"] == 1.0
    assert result["mid"]["recall_at_20"] == 1.0
    assert result["head"]["test_positive_share"] == 0.5
    assert result["tail"]["evaluated_users"] == 0

    class TiedScoreModel:
        def score(self, user_id: object, candidates: list[object]) -> np.ndarray:
            return np.zeros(len(candidates), dtype=float)

    tied = evaluate_regimes(
        TiedScoreModel(),
        pd.DataFrame(columns=["user_id", "item_id"]),
        pd.DataFrame([{"user_id": "u1", "item_id": 2}]),
        all_items=range(20, 0, -1),
        regime_by_item=dict.fromkeys(range(1, 21), "head"),
        k=2,
        max_users=None,
    )
    assert tied["head"]["recall_at_20"] == 1.0
    assert tied["head"]["mrr_at_20"] == 0.5


if __name__ == "__main__":
    raise SystemExit(main())
