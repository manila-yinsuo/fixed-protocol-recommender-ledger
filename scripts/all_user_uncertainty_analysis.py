#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from training_budget_sensitivity import write_table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "movielens-25m-500k": {
        "formal": "smoke_movielens_25m_500k_formal_v1.csv",
        "fairness": "smoke_movielens_25m_500k_fairness_v1.csv",
        "all_user": "smoke_movielens_25m_500k_all_user_v1.csv",
        "per_user": "per_user_movielens_25m_500k_all_user_v1.csv",
        "left_model": "itemknn",
        "right_model": "bpr_mf",
    },
    "amazon-musical-instruments-100k": {
        "formal": "smoke_amazon_reviews2023_musical_instruments_100k_formal_v1.csv",
        "fairness": "smoke_amazon_reviews2023_musical_instruments_100k_fairness_v1.csv",
        "all_user": "smoke_amazon_reviews2023_musical_instruments_100k_all_user_v1.csv",
        "per_user": "per_user_amazon_reviews2023_musical_instruments_100k_all_user_v1.csv",
        "left_model": "lightgcn",
        "right_model": "popularity",
    },
}
LEARNED_MODELS = {"bpr_mf", "lightgcn"}
FIXED_MODELS = {"popularity", "itemknn"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize all-user rankings and hierarchical paired bootstrap CIs.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "results" / "raw")
    parser.add_argument("--tables-dir", type=Path, default=PROJECT_ROOT / "results" / "tables")
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260710)
    parser.add_argument("--self-check-only", action="store_true")
    args = parser.parse_args()

    self_check()
    if args.self_check_only:
        print("all_user_uncertainty_analysis self-check passed")
        return 0

    rank_frames = []
    sensitivity_frames = []
    contrast_frames = []
    for offset, (label, spec) in enumerate(SPECS.items()):
        formal = pd.read_csv(args.raw_dir / spec["formal"])
        fairness = pd.read_csv(args.raw_dir / spec["fairness"])
        all_user = pd.read_csv(args.raw_dir / spec["all_user"])
        per_user = pd.read_csv(args.raw_dir / spec["per_user"])
        capped = capped_composite(formal, fairness)
        validate_all_user(all_user, per_user, label)
        rank_frames.append(build_rank_check(all_user, label))
        sensitivity_frames.append(build_cap_sensitivity(capped, all_user, label))
        contrast_frames.append(
            build_focal_contrast_ci(
                per_user,
                label,
                spec["left_model"],
                spec["right_model"],
                args.bootstrap_reps,
                args.bootstrap_seed + offset,
            )
        )

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    write_table(pd.concat(rank_frames, ignore_index=True), args.tables_dir / "all_user_rank_check")
    write_table(pd.concat(sensitivity_frames, ignore_index=True), args.tables_dir / "all_user_cap_sensitivity")
    write_table(pd.concat(contrast_frames, ignore_index=True), args.tables_dir / "all_user_focal_contrast_ci")
    return 0


def capped_composite(formal: pd.DataFrame, fairness: pd.DataFrame) -> pd.DataFrame:
    fixed = formal[formal["model"].isin(FIXED_MODELS)]
    learned = fairness[fairness["model"].isin(LEARNED_MODELS)]
    combined = pd.concat([fixed, learned], ignore_index=True)
    expected = 3 * 3 * 4
    if len(combined) != expected:
        raise ValueError(f"Capped composite has {len(combined)} rows; expected {expected}")
    return combined


def validate_all_user(all_user: pd.DataFrame, per_user: pd.DataFrame, label: str) -> None:
    expected_models = FIXED_MODELS | LEARNED_MODELS
    if len(all_user) != 3 * 3 * 4 or set(all_user["model"]) != expected_models:
        raise ValueError(f"{label}: all-user aggregate must contain 36 rows and four models")
    keys = ["split_protocol", "model", "seed"]
    groups = per_user.groupby(keys).size().sort_index()
    if len(groups) != 3 * 4 * 3 or (groups <= 500).any():
        raise ValueError(f"{label}: per-user output is incomplete or still capped")
    aggregate = all_user.set_index(keys).sort_index()
    if not groups.equals(aggregate["evaluated_users"].astype(int)):
        raise ValueError(f"{label}: aggregate and per-user row counts differ")
    per_user_means = per_user.groupby(keys)["ndcg_at_k"].mean().sort_index()
    if (per_user_means - aggregate["ndcg_at_20"]).abs().max() >= 1e-12:
        raise ValueError(f"{label}: aggregate and per-user NDCG means differ")


def build_rank_check(all_user: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for split, group in all_user.groupby("split_protocol", sort=True):
        means = group.groupby("model")["ndcg_at_20"].mean().sort_values(ascending=False)
        rows.append(
            {
                "dataset": label,
                "split_protocol": split,
                "winner": means.index[0],
                "winner_mean_ndcg_at_20": means.iloc[0],
                "runner_up": means.index[1],
                "runner_up_mean_ndcg_at_20": means.iloc[1],
                "winner_margin": means.iloc[0] - means.iloc[1],
                "itemknn_rank": int(means.index.get_loc("itemknn") + 1),
                "ranking": " > ".join(means.index),
            }
        )
    return pd.DataFrame(rows)


def build_cap_sensitivity(capped: pd.DataFrame, all_user: pd.DataFrame, label: str) -> pd.DataFrame:
    keys = ["split_protocol", "model"]
    capped_summary = capped.groupby(keys).agg(
        capped_mean_ndcg_at_20=("ndcg_at_20", "mean"),
        capped_users_min=("evaluated_users", "min"),
        capped_users_max=("evaluated_users", "max"),
    )
    all_user_summary = all_user.groupby(keys).agg(
        all_user_mean_ndcg_at_20=("ndcg_at_20", "mean"),
        all_user_users_min=("evaluated_users", "min"),
        all_user_users_max=("evaluated_users", "max"),
    )
    result = capped_summary.join(all_user_summary, how="inner").reset_index()
    result.insert(0, "dataset", label)
    result["all_user_minus_capped"] = result["all_user_mean_ndcg_at_20"] - result["capped_mean_ndcg_at_20"]
    return result


def build_focal_contrast_ci(
    per_user: pd.DataFrame,
    label: str,
    left_model: str,
    right_model: str,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for split, group in per_user.groupby("split_protocol", sort=True):
        left = group[group["model"] == left_model][["seed", "user_id", "ndcg_at_k"]].rename(
            columns={"ndcg_at_k": "left_ndcg"}
        )
        right = group[group["model"] == right_model][["seed", "user_id", "ndcg_at_k"]].rename(
            columns={"ndcg_at_k": "right_ndcg"}
        )
        paired = left.merge(right, on=["seed", "user_id"], how="inner", validate="one_to_one")
        paired["difference"] = paired["left_ndcg"] - paired["right_ndcg"]
        arrays = [seed_group["difference"].to_numpy() for _, seed_group in paired.groupby("seed", sort=True)]
        if len(arrays) != 3 or any(len(values) == 0 for values in arrays):
            raise ValueError(f"{label}/{split}: focal contrast lacks three non-empty paired seeds")
        observed = float(np.mean([values.mean() for values in arrays]))
        lower, upper = hierarchical_paired_bootstrap(arrays, reps, np.random.default_rng(seed))
        seed_means = [float(values.mean()) for values in arrays]
        rows.append(
            {
                "dataset": label,
                "split_protocol": split,
                "contrast": f"{left_model} - {right_model}",
                "paired_users_min": min(map(len, arrays)),
                "paired_users_max": max(map(len, arrays)),
                "observed_mean_difference": observed,
                "ci_95_lower": lower,
                "ci_95_upper": upper,
                "ci_excludes_zero": bool(lower > 0 or upper < 0),
                "all_seed_means_same_direction": bool(all(value > 0 for value in seed_means) or all(value < 0 for value in seed_means)),
                "seed_mean_differences": "; ".join(f"{value:.6f}" for value in seed_means),
                "bootstrap_reps": reps,
            }
        )
    return pd.DataFrame(rows)


def hierarchical_paired_bootstrap(
    arrays: list[np.ndarray],
    reps: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    estimates = np.empty(reps, dtype=float)
    for iteration in range(reps):
        sampled_seeds = rng.integers(0, len(arrays), size=len(arrays))
        seed_means = []
        for seed_index in sampled_seeds:
            values = arrays[int(seed_index)]
            sampled_users = rng.integers(0, len(values), size=len(values))
            seed_means.append(values[sampled_users].mean())
        estimates[iteration] = np.mean(seed_means)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(lower), float(upper)


def self_check() -> None:
    arrays = [np.full(20, 0.1), np.full(20, 0.2), np.full(20, 0.3)]
    lower, upper = hierarchical_paired_bootstrap(arrays, 200, np.random.default_rng(7))
    assert lower > 0
    assert upper >= lower

    rows = []
    for seed in [1, 2, 3]:
        for split in ["random", "leave_one_out", "temporal"]:
            for model, value in [("itemknn", 0.4), ("bpr_mf", 0.3), ("lightgcn", 0.2), ("popularity", 0.1)]:
                rows.append(
                    {
                        "split_protocol": split,
                        "model": model,
                        "seed": seed,
                        "ndcg_at_20": value,
                        "evaluated_users": 10,
                    }
                )
    frame = pd.DataFrame(rows)
    ranks = build_rank_check(frame, "fixture")
    assert (ranks["winner"] == "itemknn").all()
    sensitivity = build_cap_sensitivity(frame, frame, "fixture")
    assert (sensitivity["all_user_minus_capped"] == 0).all()


if __name__ == "__main__":
    raise SystemExit(main())
