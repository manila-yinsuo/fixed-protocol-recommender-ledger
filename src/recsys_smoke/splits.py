from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitData:
    name: str
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def make_split(frame: pd.DataFrame, name: str, seed: int) -> SplitData:
    if name == "random":
        return _random_split(frame, seed)
    if name == "leave_one_out":
        return _leave_one_out_split(frame)
    if name == "temporal":
        return _temporal_split(frame)
    raise ValueError(f"Unsupported split: {name}")


def _random_split(frame: pd.DataFrame, seed: int) -> SplitData:
    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    valid_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, user_frame in frame.groupby("user_id", sort=False):
        positions = np.arange(len(user_frame))
        rng.shuffle(positions)
        test_parts.append(user_frame.iloc[positions[:1]])
        if len(positions) > 2:
            valid_parts.append(user_frame.iloc[positions[1:2]])
            train_parts.append(user_frame.iloc[positions[2:]])
        else:
            train_parts.append(user_frame.iloc[positions[1:]])

    return _pack("random", train_parts, valid_parts, test_parts)


def _leave_one_out_split(frame: pd.DataFrame) -> SplitData:
    train_parts: list[pd.DataFrame] = []
    valid_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, user_frame in frame.groupby("user_id", sort=False):
        ordered = user_frame.sort_values(["timestamp", "item_id"])
        test_parts.append(ordered.tail(1))
        if len(ordered) > 2:
            valid_parts.append(ordered.iloc[[-2]])
            train_parts.append(ordered.iloc[:-2])
        else:
            train_parts.append(ordered.iloc[:-1])

    return _pack("leave_one_out", train_parts, valid_parts, test_parts)


def _temporal_split(frame: pd.DataFrame) -> SplitData:
    train_parts: list[pd.DataFrame] = []
    valid_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, user_frame in frame.groupby("user_id", sort=False):
        ordered = user_frame.sort_values(["timestamp", "item_id"])
        test_count = max(1, int(np.ceil(len(ordered) * 0.1)))
        valid_count = max(1, int(np.ceil(len(ordered) * 0.1)))
        if test_count + valid_count >= len(ordered):
            test_count = 1
            valid_count = 1 if len(ordered) > 2 else 0
        test_parts.append(ordered.tail(test_count))
        if valid_count:
            valid_parts.append(ordered.iloc[-(test_count + valid_count) : -test_count])
        train_parts.append(ordered.iloc[: -(test_count + valid_count)])

    return _pack("temporal", train_parts, valid_parts, test_parts)


def _pack(
    name: str,
    train_parts: list[pd.DataFrame],
    valid_parts: list[pd.DataFrame],
    test_parts: list[pd.DataFrame],
) -> SplitData:
    columns = ["user_id", "item_id", "rating", "timestamp"]
    return SplitData(
        name=name,
        train=_concat(train_parts, columns),
        valid=_concat(valid_parts, columns),
        test=_concat(test_parts, columns),
    )


def _concat(parts: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)
