#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "movielens-25m-500k": (
        "smoke_movielens_25m_500k_formal_v1.csv",
        "smoke_movielens_25m_500k_fairness_v1.csv",
    ),
    "amazon-musical-instruments-100k": (
        "smoke_amazon_reviews2023_musical_instruments_100k_formal_v1.csv",
        "smoke_amazon_reviews2023_musical_instruments_100k_fairness_v1.csv",
    ),
}
LEARNED_MODELS = {"bpr_mf", "lightgcn"}
FIXED_MODELS = {"popularity", "itemknn"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare formal-v1 and 10-epoch learned-baseline results.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "results" / "raw")
    parser.add_argument("--tables-dir", type=Path, default=PROJECT_ROOT / "results" / "tables")
    parser.add_argument("--self-check-only", action="store_true")
    args = parser.parse_args()

    self_check()
    if args.self_check_only:
        print("training_budget_sensitivity self-check passed")
        return 0

    sensitivity_frames = []
    rank_frames = []
    for label, (low_name, high_name) in SPECS.items():
        low = pd.read_csv(args.raw_dir / low_name)
        high = pd.read_csv(args.raw_dir / high_name)
        validate_inputs(low, high, label)
        sensitivity_frames.append(build_sensitivity(low, high, label))
        rank_frames.append(build_rank_check(low, high, label))

    sensitivity = pd.concat(sensitivity_frames, ignore_index=True)
    ranks = pd.concat(rank_frames, ignore_index=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    write_table(sensitivity, args.tables_dir / "training_budget_sensitivity")
    write_table(ranks, args.tables_dir / "training_budget_rank_check")
    return 0


def validate_inputs(low: pd.DataFrame, high: pd.DataFrame, label: str) -> None:
    keys = ["split_protocol", "model", "seed"]
    expected_low = set(low[low["model"].isin(LEARNED_MODELS)][keys].itertuples(index=False, name=None))
    actual_high = set(high[keys].itertuples(index=False, name=None))
    if expected_low != actual_high:
        missing = sorted(expected_low - actual_high)
        extra = sorted(actual_high - expected_low)
        raise ValueError(f"{label}: low/high learned rows differ; missing={missing[:3]}, extra={extra[:3]}")
    if set(high["model"]) != LEARNED_MODELS:
        raise ValueError(f"{label}: high-budget file must contain only {sorted(LEARNED_MODELS)}")
    if not FIXED_MODELS.issubset(set(low["model"])):
        raise ValueError(f"{label}: low-budget file lacks fixed reference models")


def build_sensitivity(low: pd.DataFrame, high: pd.DataFrame, label: str) -> pd.DataFrame:
    metric = "ndcg_at_20"
    low_learned = low[low["model"].isin(LEARNED_MODELS)]
    paired = low_learned.merge(
        high,
        on=["split_protocol", "model", "seed"],
        suffixes=("_low", "_high"),
        validate="one_to_one",
    )
    paired["delta"] = paired[f"{metric}_high"] - paired[f"{metric}_low"]
    rows = []
    for (split, model), group in paired.groupby(["split_protocol", "model"], sort=True):
        rows.append(
            {
                "dataset": label,
                "split_protocol": split,
                "model": model,
                "n_paired_seeds": len(group),
                "low_budget_mean_ndcg_at_20": group[f"{metric}_low"].mean(),
                "high_budget_mean_ndcg_at_20": group[f"{metric}_high"].mean(),
                "mean_delta": group["delta"].mean(),
                "min_delta": group["delta"].min(),
                "max_delta": group["delta"].max(),
                "high_above_low_all_seeds": bool((group["delta"] > 0).all()),
            }
        )
    return pd.DataFrame(rows)


def build_rank_check(low: pd.DataFrame, high: pd.DataFrame, label: str) -> pd.DataFrame:
    metric = "ndcg_at_20"
    combined = pd.concat([low[low["model"].isin(FIXED_MODELS)], high], ignore_index=True)
    rows = []
    for split, group in combined.groupby("split_protocol", sort=True):
        means = group.groupby("model")[metric].mean().sort_values(ascending=False)
        rows.append(
            {
                "dataset": label,
                "split_protocol": split,
                "winner": means.index[0],
                "winner_mean_ndcg_at_20": means.iloc[0],
                "runner_up": means.index[1],
                "runner_up_mean_ndcg_at_20": means.iloc[1],
                "winner_margin": means.iloc[0] - means.iloc[1],
                "ranking": " > ".join(means.index),
                "expected_winner_retained": bool(
                    (label == "movielens-25m-500k" and means.index[0] == "itemknn")
                    or (label == "amazon-musical-instruments-100k" and means.index[0] == "popularity")
                ),
            }
        )
    return pd.DataFrame(rows)


def write_table(frame: pd.DataFrame, destination: Path) -> None:
    frame.to_csv(destination.with_suffix(".csv"), index=False)
    destination.with_suffix(".md").write_text(to_markdown(frame), encoding="utf-8")
    print(f"wrote: {destination.with_suffix('.csv')}")
    print(f"wrote: {destination.with_suffix('.md')}")


def to_markdown(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include="float").columns:
        display[column] = display[column].map(lambda value: f"{value:.6f}")
    headers = list(display.columns)
    rows = [[str(value) for value in row] for row in display.itertuples(index=False, name=None)]
    widths = [max(len(header), *(len(row[i]) for row in rows)) for i, header in enumerate(headers)]
    lines = [
        "| " + " | ".join(header.ljust(widths[i]) for i, header in enumerate(headers)) + " |",
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    lines.extend("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def self_check() -> None:
    rows = []
    for split in ["random", "temporal"]:
        for seed in [1, 2, 3]:
            for model, value in [("popularity", 0.4), ("itemknn", 0.5), ("bpr_mf", 0.2), ("lightgcn", 0.3)]:
                rows.append({"split_protocol": split, "model": model, "seed": seed, "ndcg_at_20": value})
    low = pd.DataFrame(rows)
    high = low[low["model"].isin(LEARNED_MODELS)].copy()
    high["ndcg_at_20"] += 0.1
    validate_inputs(low, high, "movielens-25m-500k")
    sensitivity = build_sensitivity(low, high, "movielens-25m-500k")
    ranks = build_rank_check(low, high, "movielens-25m-500k")
    assert len(sensitivity) == 4
    assert (sensitivity["mean_delta"].round(12) == 0.1).all()
    assert (ranks["winner"] == "itemknn").all()
    assert ranks["expected_winner_retained"].all()


if __name__ == "__main__":
    raise SystemExit(main())
