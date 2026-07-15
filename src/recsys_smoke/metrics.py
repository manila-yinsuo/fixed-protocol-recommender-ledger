from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import pandas as pd


def user_items(frame: pd.DataFrame) -> dict[object, set[object]]:
    grouped: dict[object, set[object]] = defaultdict(set)
    for user_id, item_id in frame[["user_id", "item_id"]].itertuples(index=False):
        grouped[user_id].add(item_id)
    return dict(grouped)


def evaluate_topk(
    model: object,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    all_items: Iterable[object],
    k: int,
    max_users: int | None,
) -> dict[str, float | int]:
    return summarize_topk(
        evaluate_topk_per_user(
            model,
            train,
            test,
            all_items=all_items,
            k=k,
            max_users=max_users,
        )
    )


def evaluate_topk_per_user(
    model: object,
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    all_items: Iterable[object],
    k: int,
    max_users: int | None,
) -> pd.DataFrame:
    train_by_user = user_items(train)
    test_by_user = user_items(test)
    item_list = sorted(all_items)
    rows: list[dict[str, object]] = []

    users = list(test_by_user)
    if max_users is not None:
        users = users[:max_users]

    for user_id in users:
        seen = train_by_user.get(user_id, set())
        relevant = test_by_user[user_id]
        candidates = [item for item in item_list if item not in seen]
        relevant = relevant.intersection(candidates)
        if not candidates or not relevant:
            continue

        scores = model.score(user_id, candidates)
        order = np.argsort(-scores, kind="stable")[:k]
        ranked = [candidates[index] for index in order]
        hit_positions = [idx for idx, item in enumerate(ranked, start=1) if item in relevant]

        rows.append(
            {
                "user_id": user_id,
                "recall_at_k": len(hit_positions) / len(relevant),
                "ndcg_at_k": _ndcg(hit_positions, min(len(relevant), k)),
                "mrr_at_k": (1.0 / hit_positions[0]) if hit_positions else 0.0,
                "relevant_items": len(relevant),
                "hits_at_k": len(hit_positions),
            }
        )

    return pd.DataFrame(
        rows,
        columns=["user_id", "recall_at_k", "ndcg_at_k", "mrr_at_k", "relevant_items", "hits_at_k"],
    )


def summarize_topk(per_user: pd.DataFrame) -> dict[str, float | int]:
    return {
        "recall_at_k": float(per_user["recall_at_k"].mean()) if not per_user.empty else 0.0,
        "ndcg_at_k": float(per_user["ndcg_at_k"].mean()) if not per_user.empty else 0.0,
        "mrr_at_k": float(per_user["mrr_at_k"].mean()) if not per_user.empty else 0.0,
        "evaluated_users": len(per_user),
    }


def _ndcg(hit_positions: list[int], ideal_hits: int) -> float:
    if not hit_positions or ideal_hits == 0:
        return 0.0
    dcg = sum(1.0 / np.log2(position + 1) for position in hit_positions)
    idcg = sum(1.0 / np.log2(position + 1) for position in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg else 0.0
