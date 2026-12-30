#!/usr/bin/env python3
"""Aggregate sensor-embedding RSA run metadata."""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover
    scipy_stats = None


METRICS = [
    "accuracy_top1",
    "accuracy_top5",
    "macro_f1",
    "rsa_mode2",
    "nn_overlap_mode2",
]


def ci95(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return np.nan, np.nan
    if len(finite) == 1:
        return float(finite[0]), float(finite[0])
    crit = float(scipy_stats.t.ppf(0.975, len(finite) - 1)) if scipy_stats is not None else 1.96
    mean = float(finite.mean())
    sem = float(finite.std(ddof=1) / sqrt(len(finite)))
    return mean - crit * sem, mean + crit * sem


def load_run(path: Path) -> dict[str, object] | None:
    metadata_path = path / "metadata.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    row: dict[str, object] = {
        "condition": metadata.get("condition"),
        "seed": metadata.get("seed"),
        "experiment_identifier": metadata.get("experiment_identifier"),
        "contrastive": metadata.get("contrastive"),
        "gradient": metadata.get("gradient"),
        "window": metadata.get("window"),
        "lr": metadata.get("lr"),
        "epochs": metadata.get("epochs"),
        "target_csv": metadata.get("target_csv"),
    }
    metrics = metadata.get("metrics", {}) or {}
    results = metadata.get("results", {}) or {}
    row["accuracy_top1"] = metrics.get("accuracy_top1", results.get("acc@1"))
    row["accuracy_top5"] = metrics.get("accuracy_top5", results.get("acc@5"))
    row["macro_f1"] = metrics.get("macro_f1", results.get("f1_macro"))
    for item in metadata.get("rsa", []) or []:
        reference = item.get("reference")
        row[f"rsa_{reference}"] = item.get("spearman_sensor_distance_vs_reference_distance")
    for item in metadata.get("neighbor_overlap", []) or []:
        reference = item.get("reference")
        row[f"nn_overlap_{reference}"] = item.get("mean_topk_neighbor_overlap")
    return row


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition, group in frame.groupby("condition"):
        row: dict[str, object] = {"condition": condition, "n": int(group["seed"].nunique())}
        for metric in METRICS:
            if metric not in group:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if len(values) == 0:
                continue
            low, high = ci95(values)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows).sort_values("condition")


def paired_deltas(frame: pd.DataFrame, baseline: str = "mode2") -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        if metric not in frame:
            continue
        pivot = frame.pivot_table(index="seed", columns="condition", values=metric, aggfunc="first")
        if baseline not in pivot:
            continue
        for condition in pivot.columns:
            if condition == baseline:
                continue
            pair = pivot[[condition, baseline]].dropna()
            if pair.empty:
                continue
            delta = pair[condition].to_numpy(dtype=float) - pair[baseline].to_numpy(dtype=float)
            low, high = ci95(delta)
            rows.append(
                {
                    "comparison": f"{condition}_minus_{baseline}",
                    "metric": metric,
                    "n": len(delta),
                    "mean_delta": float(delta.mean()),
                    "sd_delta": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                    "ci95_low": low,
                    "ci95_high": high,
                    "positive_seeds": int((delta > 0).sum()),
                    "negative_seeds": int((delta < 0).sum()),
                    "zero_seeds": int((delta == 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def requested_mode2_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    """Write paper-facing deltas in the requested direction: mode2 - comparator."""
    rows = []
    comparisons = [
        ("mode2_minus_sensor_only", "mode2", "sensor_only"),
        ("mode2_minus_random_mode2_r0", "mode2", "random_mode2_r0"),
        ("mode2_minus_shuffled_mode2_r0", "mode2", "shuffled_mode2_r0"),
        ("mode2_minus_random_mode2_r1", "mode2", "random_mode2_r1"),
        ("mode2_minus_shuffled_mode2_r1", "mode2", "shuffled_mode2_r1"),
    ]
    for metric in METRICS:
        if metric not in frame:
            continue
        pivot = frame.pivot_table(index="seed", columns="condition", values=metric, aggfunc="first")
        for name, target, baseline in comparisons:
            if target not in pivot or baseline not in pivot:
                continue
            pair = pivot[[target, baseline]].dropna()
            if pair.empty:
                continue
            delta = pair[target].to_numpy(dtype=float) - pair[baseline].to_numpy(dtype=float)
            low, high = ci95(delta)
            rows.append(
                {
                    "comparison": name,
                    "metric": metric,
                    "target": target,
                    "baseline": baseline,
                    "n": len(delta),
                    "mean_delta": float(delta.mean()),
                    "sd_delta": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                    "ci95_low": low,
                    "ci95_high": high,
                    "positive_seeds": int((delta > 0).sum()),
                    "negative_seeds": int((delta < 0).sum()),
                    "zero_seeds": int((delta == 0).sum()),
                }
            )
    return pd.DataFrame(rows)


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
    parser.add_argument("--in-dir", type=Path, default=Path("results/sensor_embedding_rsa"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/sensor_embedding_rsa_summary")
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    if args.in_dir.exists():
        for path in sorted(args.in_dir.iterdir()):
            if path.is_dir():
                row = load_run(path)
                if row is not None:
                    rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        (args.out_dir / "sensor_embedding_rsa_summary.md").write_text(
            "# Sensor-Embedding RSA Summary\n\n_No completed RSA runs found._\n",
            encoding="utf-8",
        )
        print("No completed RSA runs found.")
        return

    for column in ["seed", "gradient", "window", "epochs", *METRICS]:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    summary = summarize(frame)
    deltas = paired_deltas(frame)
    requested_deltas = requested_mode2_deltas(frame)

    frame.to_csv(args.out_dir / "all_runs.csv", index=False)
    summary.to_csv(args.out_dir / "condition_summary.csv", index=False)
    deltas.to_csv(args.out_dir / "paired_deltas_vs_mode2.csv", index=False)
    requested_deltas.to_csv(args.out_dir / "paired_deltas.csv", index=False)
    completed_columns = [
        column
        for column in [
            "condition",
            "seed",
            "accuracy_top1",
            "accuracy_top5",
            "macro_f1",
            "rsa_mode2",
            "nn_overlap_mode2",
        ]
        if column in frame
    ]
    lines = [
        "# Sensor-Embedding RSA Summary",
        "",
        (
            "Sensor embeddings are held-out embeddings averaged into one centroid "
            "per food. RSA uses Spearman correlation between upper-triangular "
            "food-food distance matrices."
        ),
        "",
        "## Condition Summary",
        "",
        markdown_table(summary),
        "",
        "## Paired Deltas Versus Mode2",
        "",
        markdown_table(deltas),
        "",
        "## Requested Paired Deltas",
        "",
        "Deltas are computed as `mode2 - comparator`, matching the paper-facing direction.",
        "",
        markdown_table(requested_deltas),
        "",
        "## Completed Runs",
        "",
        markdown_table(frame[completed_columns].sort_values(["condition", "seed"])),
        "",
    ]
    (args.out_dir / "sensor_embedding_rsa_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"Wrote RSA summary under {args.out_dir}")


if __name__ == "__main__":
    main()
