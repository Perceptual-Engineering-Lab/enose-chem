#!/usr/bin/env python3
"""Summarize enose-chem robustness and causal-analysis run records."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["accuracy_top1", "accuracy_top5", "macro_f1"]


def realization(identifier: str) -> int | None:
    match = re.search(r"_realization_(\d+)(?:_|$)", identifier)
    return int(match.group(1)) if match else None


def fold(identifier: str) -> int | None:
    match = re.search(r"_fold_(\d+)$", identifier)
    return int(match.group(1)) if match else None


def base_condition(identifier: str) -> str:
    value = identifier
    if value.startswith("recording_holdout_"):
        value = value.removeprefix("recording_holdout_")
        value = re.sub(r"_fold_\d+$", "_recording_holdout", value)
    return value


def load_runs(root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in sorted(root.rglob("run.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        config = record.get("resolved_configuration", {}) or {}
        identifier = str(record.get("experiment_identifier") or config.get("identifier") or "")
        metrics = record.get("metrics", {}) or {}
        target = (config.get("target", {}) or {}).get("identifier")
        rows.append(
            {
                "experiment_identifier": identifier,
                "base_condition": base_condition(identifier),
                "target_identifier": target,
                "seed": record.get("seed"),
                "fold": fold(identifier),
                "realization": realization(identifier),
                "run_id": record.get("run_id"),
                "run_json": str(path),
                **{metric: metrics.get(metric) for metric in METRICS},
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    for column in ["seed", "fold", "realization", *METRICS]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values(["base_condition", "realization", "fold", "seed"])


def paired_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["fold"] = work["fold"].fillna(-1)
    work["realization"] = work["realization"].fillna(-1)
    keys = ["seed", "fold", "realization"]
    pivot = work.pivot_table(index=keys, columns="base_condition", values=METRICS, aggfunc="first")
    if pivot.empty:
        return pd.DataFrame()
    pivot.columns = [f"{metric}_{condition}" for metric, condition in pivot.columns]
    paired = pivot.reset_index()
    comparisons = [
        ("ei_priority_gcms", "acquisition_agnostic_gcms"),
        ("source_matched_rose_1h_nmr", "source_matched_binned_1h_nmr"),
        (
            "ei_priority_gcms_source_matched_rose_1h_nmr",
            "ei_priority_gcms_source_matched_binned_1h_nmr",
        ),
        ("ei_priority_gcms_recording_holdout", "sensor_only_recording_holdout"),
        (
            "shuffled_chemistry_control_realization_0_recording_holdout",
            "ei_priority_gcms_recording_holdout",
        ),
        ("matched_443_ei_priority_gcms", "matched_443_full_reference_ei_priority_gcms"),
        ("matched_443_source_matched_binned_1h_nmr", "matched_443_ei_priority_gcms"),
        (
            "matched_443_ei_priority_gcms_source_matched_binned_1h_nmr",
            "matched_443_ei_priority_gcms",
        ),
    ]
    for metric in METRICS:
        for candidate, reference in comparisons:
            candidate_column = f"{metric}_{candidate}"
            reference_column = f"{metric}_{reference}"
            if candidate_column in paired and reference_column in paired:
                paired[f"delta_{metric}_{candidate}_vs_{reference}"] = (
                    paired[candidate_column] - paired[reference_column]
                )
    return paired


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows found._"
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.6g}"
            )
    lines = [
        "| " + " | ".join(display.columns) + " |",
        "| " + " | ".join(["---"] * len(display.columns)) + " |",
    ]
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in display.columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("results/runs/robustness"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/robustness_summary"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.runs_root)
    runs.to_csv(args.out_dir / "all_runs.csv", index=False)
    if runs.empty:
        (args.out_dir / "robustness_summary.md").write_text(
            "# Robustness Summary\n\n_No runs found._\n", encoding="utf-8"
        )
        print(args.out_dir / "robustness_summary.md")
        return

    condition_summary = (
        runs.groupby("base_condition")[METRICS]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .reset_index()
    )
    condition_summary.columns = [
        "_".join(str(part) for part in column if part != "")
        if isinstance(column, tuple)
        else column
        for column in condition_summary.columns
    ]
    condition_summary.to_csv(args.out_dir / "condition_summary.csv", index=False)

    realization_summary = (
        runs.dropna(subset=["realization"])
        .groupby(["base_condition", "realization"])[METRICS]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    realization_summary.columns = [
        "_".join(str(part) for part in column if part != "")
        if isinstance(column, tuple)
        else column
        for column in realization_summary.columns
    ]
    realization_summary.to_csv(args.out_dir / "realization_summary.csv", index=False)

    paired = paired_deltas(runs)
    paired.to_csv(args.out_dir / "paired_by_seed_fold_realization.csv", index=False)
    delta_columns = [column for column in paired.columns if column.startswith("delta_")]
    delta_summary = pd.DataFrame()
    if delta_columns:
        delta_summary = (
            paired[delta_columns]
            .replace([np.inf, -np.inf], np.nan)
            .agg(["count", "mean", "std", "median", "min", "max"])
            .T.reset_index()
            .rename(columns={"index": "comparison_metric"})
        )
    delta_summary.to_csv(args.out_dir / "paired_delta_summary.csv", index=False)

    report = "\n".join(
        [
            "# Robustness Summary",
            "",
            "## Condition Summary",
            "",
            markdown_table(condition_summary),
            "",
            "## Paired Delta Summary",
            "",
            markdown_table(delta_summary),
            "",
            "## Control Realization Summary",
            "",
            markdown_table(realization_summary),
            "",
        ]
    )
    summary = args.out_dir / "robustness_summary.md"
    summary.write_text(report, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
