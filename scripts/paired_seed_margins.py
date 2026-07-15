#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORMAL_DATASETS = [
    "movielens-25m-500k-formal-v1",
    "amazon-reviews2023-musical-instruments-100k-formal-v1",
    "amazon-reviews2023-industrial-and-scientific-100k-formal-v1",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build paired seed margin table for formal-v1 results.")
    parser.add_argument("--raw-dir", default=PROJECT_ROOT / "results" / "raw")
    parser.add_argument("--tables-dir", default=PROJECT_ROOT / "results" / "tables")
    parser.add_argument("--metric", default="ndcg_at_20")
    parser.add_argument("--output-name", default="formal_v1_paired_seed_margins")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    tables_dir = Path(args.tables_dir)
    frames = [pd.read_csv(path) for path in sorted(raw_dir.glob("smoke_*.csv"))]
    if not frames:
        raise SystemExit(f"No raw CSV files found in {raw_dir}")

    summary = pd.concat(frames, ignore_index=True)
    summary = summary[summary["dataset"].isin(FORMAL_DATASETS)].copy()
    if summary.empty:
        raise SystemExit("No formal-v1 rows found.")

    margins = build_margins(summary, args.metric)
    tables_dir.mkdir(parents=True, exist_ok=True)
    destination = tables_dir / args.output_name
    margins.to_csv(destination.with_suffix(".csv"), index=False)
    destination.with_suffix(".md").write_text(to_markdown(margins), encoding="utf-8")
    print(f"wrote: {destination.with_suffix('.csv')}")
    print(f"wrote: {destination.with_suffix('.md')}")
    return 0


def build_margins(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (dataset, split), group in summary.groupby(["dataset", "split_protocol"], sort=True):
        means = group.groupby("model")[metric].mean().sort_values(ascending=False)
        if len(means) < 2:
            continue

        top_model, runner_up_model = means.index[:2]
        top = group[group["model"] == top_model][["seed", metric]].rename(columns={metric: "top_value"})
        runner = group[group["model"] == runner_up_model][["seed", metric]].rename(columns={metric: "runner_up_value"})
        paired = top.merge(runner, on="seed", how="inner").sort_values("seed")
        paired["margin"] = paired["top_value"] - paired["runner_up_value"]
        if paired.empty:
            continue

        rows.append(
            {
                "dataset": dataset,
                "split_protocol": split,
                "metric": metric,
                "top_model": top_model,
                "runner_up_model": runner_up_model,
                "n_paired_seeds": len(paired),
                "top_mean": means.iloc[0],
                "runner_up_mean": means.iloc[1],
                "mean_margin": paired["margin"].mean(),
                "margin_std": paired["margin"].std(ddof=1) if len(paired) > 1 else 0.0,
                "min_margin": paired["margin"].min(),
                "max_margin": paired["margin"].max(),
                "all_seeds_top_above_runner": bool((paired["margin"] > 0).all()),
                "seed_margins": "; ".join(
                    f"{int(seed)}:{margin:.6f}" for seed, margin in paired[["seed", "margin"]].itertuples(index=False)
                ),
            }
        )
    return pd.DataFrame(rows)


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
    header_line = "| " + " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body]) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
