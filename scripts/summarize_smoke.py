#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_COLUMNS = [
    "dataset",
    "split_protocol",
    "model",
    "seed",
    "recall_at_20",
    "ndcg_at_20",
    "mrr_at_20",
    "train_seconds",
    "eval_seconds",
    "evaluated_users",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize smoke experiment results.")
    parser.add_argument("--raw-dir", default=PROJECT_ROOT / "results" / "raw")
    parser.add_argument("--tables-dir", default=PROJECT_ROOT / "results" / "tables")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    tables_dir = Path(args.tables_dir)
    frames = [pd.read_csv(path) for path in sorted(raw_dir.glob("smoke_*.csv"))]
    if not frames:
        raise SystemExit(f"No smoke CSV files found in {raw_dir}")

    summary = pd.concat(frames, ignore_index=True)[SUMMARY_COLUMNS]
    summary = summary.sort_values(["dataset", "split_protocol", "model", "seed"]).reset_index(drop=True)

    aggregate = (
        summary.groupby(["dataset", "split_protocol", "model"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            recall_at_20_mean=("recall_at_20", "mean"),
            recall_at_20_std=("recall_at_20", "std"),
            ndcg_at_20_mean=("ndcg_at_20", "mean"),
            ndcg_at_20_std=("ndcg_at_20", "std"),
            mrr_at_20_mean=("mrr_at_20", "mean"),
            mrr_at_20_std=("mrr_at_20", "std"),
            train_seconds_mean=("train_seconds", "mean"),
            eval_seconds_mean=("eval_seconds", "mean"),
            evaluated_users=("evaluated_users", "max"),
        )
        .fillna(0)
    )

    rank = aggregate.copy()
    rank["ndcg_rank"] = (
        rank.groupby(["dataset", "split_protocol"])["ndcg_at_20_mean"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    rank = rank.sort_values(["dataset", "split_protocol", "ndcg_rank", "model"]).reset_index(drop=True)

    tables_dir.mkdir(parents=True, exist_ok=True)
    _write_table(summary, tables_dir / "smoke_summary")
    _write_table(aggregate, tables_dir / "smoke_mean_std")
    _write_table(rank, tables_dir / "smoke_rank_by_ndcg")

    print(f"wrote: {tables_dir / 'smoke_summary.csv'}")
    print(f"wrote: {tables_dir / 'smoke_summary.md'}")
    print(f"wrote: {tables_dir / 'smoke_mean_std.csv'}")
    print(f"wrote: {tables_dir / 'smoke_mean_std.md'}")
    print(f"wrote: {tables_dir / 'smoke_rank_by_ndcg.csv'}")
    print(f"wrote: {tables_dir / 'smoke_rank_by_ndcg.md'}")
    return 0


def _write_table(frame: pd.DataFrame, stem: Path) -> None:
    frame.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".md").write_text(_to_markdown(frame), encoding="utf-8")


def _to_markdown(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include="float").columns:
        display[column] = display[column].map(lambda value: f"{value:.6f}")

    headers = list(display.columns)
    rows = [[str(value) for value in row] for row in display.itertuples(index=False, name=None)]
    widths = [
        max(len(header), *(len(row[index]) for row in rows)) if rows else len(header)
        for index, header in enumerate(headers)
    ]
    header_line = "| " + " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body]) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
