#!/usr/bin/env python3
"""Run paper-priority statistical audits without new training."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["acc1", "acc5", "f1_macro"]
BOOTSTRAP_SEED = 20261118


def bootstrap_ci(
    values: np.ndarray, *, n_bootstrap: int, rng: np.random.Generator
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), float(values[0])
    indices = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]).astype(float))


def first_by_seed(frame: pd.DataFrame, condition_col: str, condition: str) -> pd.DataFrame:
    out = frame[frame[condition_col].eq(condition)].copy()
    if out.empty:
        return out
    return out.sort_values("seed").drop_duplicates("seed", keep="first")


def paired_table(
    frame: pd.DataFrame,
    *,
    condition_col: str,
    comparison: str,
    target: str,
    baseline: str,
    source: str,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    target_frame = first_by_seed(frame, condition_col, target)
    baseline_frame = first_by_seed(frame, condition_col, baseline)
    merged = target_frame[["seed", *METRICS]].merge(
        baseline_frame[["seed", *METRICS]],
        on="seed",
        suffixes=("_target", "_baseline"),
    )
    rows = []
    per_seed_rows = []
    for _, record in merged.sort_values("seed").iterrows():
        per_seed = {
            "comparison": comparison,
            "seed": int(record["seed"]),
            "target": target,
            "baseline": baseline,
            "source": source,
        }
        for metric in METRICS:
            per_seed[f"{metric}_target"] = float(record[f"{metric}_target"])
            per_seed[f"{metric}_baseline"] = float(record[f"{metric}_baseline"])
            per_seed[f"{metric}_delta"] = float(
                record[f"{metric}_target"] - record[f"{metric}_baseline"]
            )
        per_seed_rows.append(per_seed)
    for metric in METRICS:
        delta = merged[f"{metric}_target"].to_numpy(dtype=float) - merged[
            f"{metric}_baseline"
        ].to_numpy(dtype=float)
        low, high = bootstrap_ci(delta, n_bootstrap=n_bootstrap, rng=rng)
        rows.append(
            {
                "comparison": comparison,
                "metric": metric,
                "target": target,
                "baseline": baseline,
                "source": source,
                "n_seeds": len(delta),
                "mean_delta": float(np.mean(delta)) if len(delta) else np.nan,
                "sd_delta": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
                "bootstrap_ci95_low": low,
                "bootstrap_ci95_high": high,
                "positive_seeds": int((delta > 0).sum()),
                "negative_seeds": int((delta < 0).sum()),
                "zero_seeds": int((delta == 0).sum()),
            }
        )
    return rows, pd.DataFrame(per_seed_rows)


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


def summarize_controls(robustness: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    delta_rows = []
    mode2 = first_by_seed(robustness, "base_condition", "mode2")[["seed", *METRICS]]
    for family, prefix in [("random", "random_mode2_r"), ("shuffled", "shuffled_mode2_r")]:
        for realization in range(5):
            condition = f"{prefix}{realization}"
            control = first_by_seed(robustness, "base_condition", condition)
            if control.empty:
                continue
            row = {
                "family": family,
                "realization": f"r{realization}",
                "condition": condition,
                "n_seeds": int(control["seed"].nunique()),
            }
            for metric in METRICS:
                values = control[metric].to_numpy(dtype=float)
                row[f"{metric}_mean"] = float(np.mean(values))
                row[f"{metric}_sd_over_seeds"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                )
            rows.append(row)
            merged = mode2.merge(
                control[["seed", *METRICS]], on="seed", suffixes=("_mode2", "_control")
            )
            for metric in METRICS:
                delta = merged[f"{metric}_mode2"].to_numpy(dtype=float) - merged[
                    f"{metric}_control"
                ].to_numpy(dtype=float)
                delta_rows.append(
                    {
                        "family": family,
                        "realization": f"r{realization}",
                        "condition": condition,
                        "metric": metric,
                        "n_seeds": len(delta),
                        "mean_mode2_minus_control": float(np.mean(delta)) if len(delta) else np.nan,
                        "sd_over_seeds": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
                        "positive_seeds": int((delta > 0).sum()),
                        "negative_seeds": int((delta < 0).sum()),
                        "zero_seeds": int((delta == 0).sum()),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(delta_rows)


def summarize_realization_level(
    per_realization: pd.DataFrame, deltas: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for family, group in per_realization.groupby("family"):
        row: dict[str, object] = {
            "family": family,
            "n_realizations": int(group["realization"].nunique()),
        }
        for metric in ["acc1", "f1_macro"]:
            values = group[f"{metric}_mean"].to_numpy(dtype=float)
            row[f"{metric}_mean_across_realizations"] = float(np.mean(values))
            row[f"{metric}_sd_across_realizations"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
            row[f"{metric}_min_realization_mean"] = float(np.min(values))
            row[f"{metric}_max_realization_mean"] = float(np.max(values))
        rows.append(row)
    for family, group in deltas.groupby("family"):
        for metric in ["acc1", "f1_macro"]:
            subset = group[group["metric"].eq(metric)]
            values = subset["mean_mode2_minus_control"].to_numpy(dtype=float)
            rows.append(
                {
                    "family": f"{family}_mode2_minus_control",
                    "n_realizations": int(subset["realization"].nunique()),
                    f"{metric}_mean_across_realizations": float(np.mean(values)),
                    f"{metric}_sd_across_realizations": float(np.std(values, ddof=1))
                    if len(values) > 1
                    else 0.0,
                    f"{metric}_min_realization_mean": float(np.min(values)),
                    f"{metric}_max_realization_mean": float(np.max(values)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paired-input",
        type=Path,
        default=Path("results/canonical/causal_analysis_summary/paired_statistics_input_runs.csv"),
    )
    parser.add_argument(
        "--robustness-runs",
        type=Path,
        default=Path("results/canonical/robustness_summary/all_runs.csv"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/paper_priority_audits"))
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paired_input = pd.read_csv(args.paired_input)
    robustness = pd.read_csv(args.robustness_runs)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    comparison_specs = [
        (paired_input, "condition", "acq_aware_gcms_minus_sensor", "mode2", "sensor"),
        (
            robustness,
            "base_condition",
            "acq_aware_gcms_minus_acq_agnostic_gcms",
            "mode2",
            "unfiltered_gc_ms",
        ),
        (paired_input, "condition", "scent_minus_binned_gcms", "scent_molformer", "mode2"),
        (
            robustness,
            "base_condition",
            "rose_nmr_minus_binned_nmr",
            "source_matched_rose_nmr",
            "source_matched_binned_nmr",
        ),
        (
            paired_input,
            "condition",
            "gcms_total_area_nmr_minus_gcms",
            "mode2_nmr_filtered_total_area",
            "mode2",
        ),
    ]
    bootstrap_rows = []
    per_seed_frames = []
    source_lookup = {
        id(paired_input): str(args.paired_input),
        id(robustness): str(args.robustness_runs),
    }
    for frame, condition_col, comparison, target, baseline in comparison_specs:
        rows, per_seed = paired_table(
            frame,
            condition_col=condition_col,
            comparison=comparison,
            target=target,
            baseline=baseline,
            source=source_lookup[id(frame)],
            n_bootstrap=args.n_bootstrap,
            rng=rng,
        )
        bootstrap_rows.extend(rows)
        per_seed_frames.append(per_seed)

    bootstrap = pd.DataFrame(bootstrap_rows)
    per_seed = pd.concat(per_seed_frames, ignore_index=True) if per_seed_frames else pd.DataFrame()
    per_realization, control_deltas = summarize_controls(robustness)
    realization_summary = summarize_realization_level(per_realization, control_deltas)

    bootstrap.to_csv(args.out_dir / "table2_paired_bootstrap_cis.csv", index=False)
    per_seed.to_csv(args.out_dir / "table2_paired_seed_deltas.csv", index=False)
    per_realization.to_csv(args.out_dir / "control_realization_means.csv", index=False)
    control_deltas.to_csv(args.out_dir / "control_realization_deltas.csv", index=False)
    realization_summary.to_csv(args.out_dir / "control_realization_summary.csv", index=False)

    acc1_bootstrap = bootstrap[bootstrap["metric"].eq("acc1")][
        [
            "comparison",
            "n_seeds",
            "mean_delta",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
            "positive_seeds",
            "negative_seeds",
        ]
    ]
    control_key = realization_summary[
        realization_summary["family"].isin(
            ["random", "shuffled", "random_mode2_minus_control", "shuffled_mode2_minus_control"]
        )
    ]
    lines = [
        "# Paper Priority Statistical Audits",
        "",
        (
            f"Bootstrap seed: `{BOOTSTRAP_SEED}`. "
            f"Bootstrap resamples per comparison: `{args.n_bootstrap}`."
        ),
        "",
        "## Paired Bootstrap 95% CIs",
        "",
        "All deltas are `target - baseline` over matched training seeds.",
        "",
        markdown_table(acc1_bootstrap),
        "",
        "Full metric table: `table2_paired_bootstrap_cis.csv`.",
        "",
        "## Random/Shuffled Control Hierarchical Summary",
        "",
        (
            "Controls are summarized by target realization first, then across "
            "realizations. This avoids treating the 5 x 10 crossed runs as 50 "
            "fully independent target draws."
        ),
        "",
        markdown_table(control_key),
        "",
        "Per-realization means: `control_realization_means.csv`.",
        "",
        "Per-realization Mode2-minus-control deltas: `control_realization_deltas.csv`.",
        "",
    ]
    (args.out_dir / "paper_priority_statistical_audits.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"Wrote paper-priority audits under {args.out_dir}")


if __name__ == "__main__":
    main()
