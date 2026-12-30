#!/usr/bin/env python3
"""Audit SmellNet train/test split and window-level inference granularity."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd

DEFAULT_SMELLNET_ROOT = Path(os.environ.get("ENOSE_CHEM_SMELLNET_ROOT", "SmellNet"))


def csv_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.csv") if path.is_file())


def infer_recording_index(path: Path) -> int | None:
    match = re.search(r"_(\d+)\.csv$", path.name)
    return int(match.group(1)) if match else None


def display_path(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def summarize_split(
    root: Path, split: str, base: Path
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    detail: list[dict[str, object]] = []
    for food_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        files = csv_files(food_dir)
        recordings = [infer_recording_index(path) for path in files]
        lengths = []
        columns = None
        for path in files:
            frame = pd.read_csv(path)
            lengths.append(len(frame))
            columns = list(frame.columns) if columns is None else columns
            detail.append(
                {
                    "split": split,
                    "food_name": food_dir.name,
                    "file": display_path(path, base),
                    "day_or_recording_index": infer_recording_index(path),
                    "rows": len(frame),
                    "columns": len(frame.columns),
                }
            )
        rows.append(
            {
                "split": split,
                "food_name": food_dir.name,
                "n_files": len(files),
                "recording_indices": ",".join(
                    "" if item is None else str(item) for item in recordings
                ),
                "min_rows": min(lengths) if lengths else None,
                "max_rows": max(lengths) if lengths else None,
                "n_columns": len(columns) if columns is not None else None,
            }
        )
    return rows, detail


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows found._"
    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in frame.columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smellnet-root", type=Path, default=DEFAULT_SMELLNET_ROOT)
    parser.add_argument("--train-dir", type=Path)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/canonical/chemical_supervision_audits")
    )
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--stride", type=int, default=50)
    args = parser.parse_args()
    smellnet_root = args.smellnet_root.resolve()
    train_dir = args.train_dir or smellnet_root / "base_data" / "training"
    test_dir = args.test_dir or smellnet_root / "base_data" / "testing"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_rows, train_detail = summarize_split(train_dir, "train", smellnet_root)
    test_rows, test_detail = summarize_split(test_dir, "test", smellnet_root)
    split_df = pd.DataFrame(train_rows + test_rows)
    detail_df = pd.DataFrame(train_detail + test_detail)
    if not detail_df.empty:
        detail_df["n_windows_w100_s50"] = (
            (detail_df["rows"] - args.window) // args.stride + 1
        ).clip(lower=0)

    split_df.to_csv(args.out_dir / "split_audit_by_food.csv", index=False)
    detail_df.to_csv(args.out_dir / "split_audit_by_file.csv", index=False)
    split_summary = (
        split_df.groupby("split")
        .agg(
            foods=("food_name", "nunique"),
            files=("n_files", "sum"),
            min_files_per_food=("n_files", "min"),
            max_files_per_food=("n_files", "max"),
            min_rows=("min_rows", "min"),
            max_rows=("max_rows", "max"),
        )
        .reset_index()
    )
    window_summary = (
        detail_df.groupby("split")
        .agg(
            files=("file", "count"),
            windows_w100_s50=("n_windows_w100_s50", "sum"),
            min_windows_per_file=("n_windows_w100_s50", "min"),
            max_windows_per_file=("n_windows_w100_s50", "max"),
        )
        .reset_index()
    )
    lines = [
        "# Split And Inference Audit",
        "",
        (
            "The standard SmellNet split uses fixed directories: "
            "`base_data/training` and `base_data/testing`. Evaluation in the "
            "original SmellNet scripts is window-level: each held-out recording "
            "is converted into overlapping windows, each window receives a class "
            "prediction, and metrics are computed over windows."
        ),
        "",
        (
            "Chemical targets are food-level targets. In contrastive runs, every "
            "window from the same food is paired with the same food-level chemical "
            "target during training and evaluated by cosine retrieval against the "
            "food target bank."
        ),
        "",
        "## Split Summary",
        "",
        markdown_table(split_summary),
        "",
        "## Window Summary",
        "",
        markdown_table(window_summary),
        "",
        "## Reproducibility Notes",
        "",
        (
            "- Default main experiments use `window=100`, `stride=50`, "
            "`gradient=25`, `batch_size=32`, `lr=0.0003`, and `epochs=90` "
            "unless otherwise stated."
        ),
        (
            "- The testing split contains one recording per food in the standard "
            "split; recording-holdout experiments rebuild train/test from "
            "filename suffixes rather than using this fixed directory split."
        ),
        (
            "- This audit does not prove filename suffixes are true acquisition "
            "days; it only records the available split and recording indices."
        ),
        "",
    ]
    (args.out_dir / "split_inference_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote split audit under {args.out_dir}")


if __name__ == "__main__":
    main()
