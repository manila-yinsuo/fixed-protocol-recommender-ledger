from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from recsys_smoke.config import output_path, per_user_output_path  # noqa: E402
from recsys_smoke.metrics import evaluate_topk, evaluate_topk_per_user, summarize_topk  # noqa: E402
from recsys_smoke.models import BPRMFModel, LightGCNModel, PopularityModel  # noqa: E402
from recsys_smoke.splits import make_split  # noqa: E402


def tiny_frame() -> pd.DataFrame:
    rows = []
    timestamp = 1
    for user in range(1, 5):
        items = list(range(1, 6))
        rotated = items[user - 1 :] + items[: user - 1]
        for item in rotated:
            rows.append({"user_id": user, "item_id": item, "rating": 5.0, "timestamp": timestamp})
            timestamp += 1
    return pd.DataFrame(rows)


def assert_no_overlap() -> None:
    frame = tiny_frame()
    for split_name in ["random", "leave_one_out", "temporal"]:
        split = make_split(frame, split_name, seed=7)
        train = _interaction_keys(split.train)
        valid = _interaction_keys(split.valid)
        test = _interaction_keys(split.test)
        assert train.isdisjoint(valid)
        assert train.isdisjoint(test)
        assert valid.isdisjoint(test)
        if split_name == "temporal":
            for user_id in frame["user_id"].unique():
                train = split.train[split.train["user_id"] == user_id]
                valid = split.valid[split.valid["user_id"] == user_id]
                test = split.test[split.test["user_id"] == user_id]
                assert train["timestamp"].max() <= valid["timestamp"].min()
                assert valid["timestamp"].max() <= test["timestamp"].min()


def _interaction_keys(frame: pd.DataFrame) -> set[tuple[int, int, int]]:
    return set(frame[["user_id", "item_id", "timestamp"]].itertuples(index=False, name=None))


def assert_popularity_metrics_shape() -> None:
    frame = tiny_frame()
    split = make_split(frame, "leave_one_out", seed=7)
    all_items = sorted(split.train["item_id"].unique())
    model = PopularityModel()
    model.fit(split.train, all_items, seed=7)
    metrics = evaluate_topk(model, split.train, split.test, all_items=all_items, k=3, max_users=None)
    assert set(metrics) == {"recall_at_k", "ndcg_at_k", "mrr_at_k", "evaluated_users"}
    assert metrics["evaluated_users"] > 0


def assert_per_user_metrics_match_aggregate() -> None:
    frame = tiny_frame()
    split = make_split(frame, "leave_one_out", seed=7)
    all_items = sorted(split.train["item_id"].unique())
    model = PopularityModel()
    model.fit(split.train, all_items, seed=7)
    aggregate = evaluate_topk(model, split.train, split.test, all_items=all_items, k=3, max_users=None)
    per_user = evaluate_topk_per_user(
        model,
        split.train,
        split.test,
        all_items=all_items,
        k=3,
        max_users=None,
    )
    assert set(per_user) == {"user_id", "recall_at_k", "ndcg_at_k", "mrr_at_k", "relevant_items", "hits_at_k"}
    assert summarize_topk(per_user) == aggregate


def assert_score_ties_follow_item_order() -> None:
    class TiedScoreModel:
        def score(self, user_id: object, candidates: list[object]) -> np.ndarray:
            return np.zeros(len(candidates), dtype=float)

    train = pd.DataFrame(columns=["user_id", "item_id"])
    test = pd.DataFrame([{"user_id": 1, "item_id": 2}])
    per_user = evaluate_topk_per_user(
        TiedScoreModel(),
        train,
        test,
        all_items=range(1, 21),
        k=2,
        max_users=None,
    )
    assert per_user.iloc[0]["recall_at_k"] == 1.0
    assert per_user.iloc[0]["mrr_at_k"] == 0.5


def assert_bpr_trains() -> None:
    frame = tiny_frame()
    split = make_split(frame, "leave_one_out", seed=7)
    all_items = sorted(split.train["item_id"].unique())
    model = BPRMFModel(factors=4, epochs=1, learning_rate=0.01, regularization=0.001)
    model.fit(split.train, all_items, seed=7)
    assert model.score(1, all_items).shape == (len(all_items),)


def assert_lightgcn_trains() -> None:
    frame = tiny_frame()
    split = make_split(frame, "leave_one_out", seed=7)
    all_items = sorted(split.train["item_id"].unique())
    model = LightGCNModel(factors=4, layers=1, epochs=1, learning_rate=0.01, regularization=0.001)
    model.fit(split.train, all_items, seed=7)
    assert model.score(1, all_items).shape == (len(all_items),)


def assert_output_path_is_dataset_scoped() -> None:
    config = {"dataset": {"name": "MovieLens Latest Small"}}
    assert output_path(config, PROJECT_ROOT).name == "smoke_movielens_latest_small.csv"
    assert per_user_output_path(config, PROJECT_ROOT).name == "per_user_movielens_latest_small.csv"


def main() -> int:
    assert_no_overlap()
    assert_popularity_metrics_shape()
    assert_per_user_metrics_match_aggregate()
    assert_score_ties_follow_item_order()
    assert_bpr_trains()
    assert_lightgcn_trains()
    assert_output_path_is_dataset_scoped()
    print("self_check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
