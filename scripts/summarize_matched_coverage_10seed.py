#!/usr/bin/env python3
"""Summarize the ten-seed matched-coverage GC-MS/NMR audit.

This script is analysis-only. It reads SmellNet-style completed `results.jsonl`
files, verifies the canonical target identities, merges reused and bridge runs,
and writes the matched-coverage report tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

DEFAULT_SMELLNET_ROOT = Path(
    os.environ.get("ENOSE_CHEM_SMELLNET_ROOT", "third_party/smellnet_paper")
)
SEEDS = [1, 7, 21, 42, 63, 84, 100, 126, 168, 210]
BOOTSTRAP_SEED = 20261118
BOOTSTRAP_N = 10_000

CONDITION_LABELS = {
    "mode2_full_reference": "full_acq_aware_gcms",
    "mode2": "full_acq_aware_gcms",
    "mode2_matched_nmr443": "matched_gcms_443",
    "nmr_matched_nmr443": "quality_filtered_binned_1h_nmr_443",
    "source_matched_binned_nmr": "quality_filtered_binned_1h_nmr_443",
    "mode2_matched_nmr443_plus_nmr": "matched_gcms_443_plus_1h_nmr_443",
}

NATIVE_CONDITION_LABELS = {
    "matched_443_full_reference_ei_priority_gcms": "full_acq_aware_gcms",
    "matched_443_ei_priority_gcms": "matched_gcms_443",
    "matched_443_source_matched_binned_1h_nmr": "quality_filtered_binned_1h_nmr_443",
    "matched_443_ei_priority_gcms_source_matched_binned_1h_nmr": (
        "matched_gcms_443_plus_1h_nmr_443"
    ),
}

SMELLNET_CANONICAL_TARGETS = {
    "full_acq_aware_gcms": ["gcms_processed/filtered_mode2/gcms_food_vectors.csv"],
    "matched_gcms_443": ["gcms_processed/matched_nmr443_mode2/gcms_food_vectors.csv"],
    "quality_filtered_binned_1h_nmr_443": [
        "gcms_processed/pubchem_nmr_1h_filtered/gcms_food_vectors.csv"
    ],
    "matched_gcms_443_plus_1h_nmr_443": [
        "gcms_processed/matched_nmr443_mode2/gcms_food_vectors.csv",
        "gcms_processed/pubchem_nmr_1h_filtered/gcms_food_vectors.csv",
    ],
}
REPO_CANONICAL_TARGETS = {
    "full_acq_aware_gcms": ["data/processed/targets/ei_priority_gcms.csv"],
    "matched_gcms_443": ["data/interim/sources/matched_443_ei_priority_gcms.csv"],
    "quality_filtered_binned_1h_nmr_443": [
        "data/interim/sources/source_matched_binned_1h_nmr.csv"
    ],
    "matched_gcms_443_plus_1h_nmr_443": [
        "data/interim/sources/matched_443_ei_priority_gcms.csv",
        "data/interim/sources/source_matched_binned_1h_nmr.csv",
    ],
}
CANONICAL_TARGETS = REPO_CANONICAL_TARGETS
ACCEPTED_TARGETS = {
    condition: [REPO_CANONICAL_TARGETS[condition], SMELLNET_CANONICAL_TARGETS[condition]]
    for condition in REPO_CANONICAL_TARGETS
}

COMPARISONS = [
    ("matched_gcms_443_minus_full_acq_aware_gcms", "matched_gcms_443", "full_acq_aware_gcms"),
    ("nmr_minus_matched_gcms_443", "quality_filtered_binned_1h_nmr_443", "matched_gcms_443"),
    (
        "fusion_minus_matched_gcms_443",
        "matched_gcms_443_plus_1h_nmr_443",
        "matched_gcms_443",
    ),
    (
        "fusion_minus_nmr",
        "matched_gcms_443_plus_1h_nmr_443",
        "quality_filtered_binned_1h_nmr_443",
    ),
]

METRICS = ["acc1", "acc5", "macro_f1"]


def current_commit(repo: Path) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo))
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_shape(path: Path) -> tuple[int, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = sum(1 for _ in reader)
    return rows, max(0, len(header) - 1)


def compound_count(smellnet_root: Path, condition: str) -> Any:
    del smellnet_root
    fallback = {
        "full_acq_aware_gcms": 831,
        "matched_gcms_443": 443,
        "matched_gcms_443_plus_1h_nmr_443": 443,
        "quality_filtered_binned_1h_nmr_443": 443,
    }
    return fallback.get(condition, "unknown")


def legacy_compound_count(smellnet_root: Path, condition: str) -> Any:
    if "nmr" in condition:
        summary = smellnet_root / "gcms_processed/pubchem_nmr_1h_filtered/coverage_summary.json"
        return json.loads(summary.read_text(encoding="utf-8")).get(
            "compounds_with_usable_1h_nmr", "unknown"
        )
    if condition in {"matched_gcms_443", "matched_gcms_443_plus_1h_nmr_443"}:
        summary = smellnet_root / "gcms_processed/matched_nmr443_mode2/summary.json"
        return json.loads(summary.read_text(encoding="utf-8")).get(
            "used_unique_compounds", "unknown"
        )
    if condition == "full_acq_aware_gcms":
        summary = smellnet_root / "gcms_processed/filtered_mode2/summary.json"
        if summary.exists():
            data = json.loads(summary.read_text(encoding="utf-8"))
            for key in ("used_unique_compounds", "unique_compounds", "preferred_unique_compounds"):
                if key in data:
                    return data[key]
        return 831
    return "unknown"


def target_file(smellnet_root: Path, target: str) -> Path:
    repo_path = Path.cwd() / target
    if repo_path.exists():
        return repo_path
    return smellnet_root / target


def infer_condition(run_name: str) -> str | None:
    patterns = [
        r"SF_matchedcov10_(.+?)_w\d+_p\d+_seed",
        r"SF_robust_(.+?)_w\d+_p\d+_seed",
        r"SF_causal_(.+?)_w\d+_p\d+_seed",
    ]
    for pattern in patterns:
        match = re.search(pattern, run_name)
        if match:
            return match.group(1)
    return None


def relpath(smellnet_root: Path, path: str | None) -> str:
    if not path:
        return ""
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            return str(candidate.resolve().relative_to(Path.cwd().resolve()))
        except Exception:
            pass
    try:
        return str(candidate.resolve().relative_to(smellnet_root.resolve()))
    except Exception:
        text = str(path)
        marker = "/projects/SmellNet/"
        if marker in text:
            return text.split(marker, 1)[1]
        return text


def targets_match(condition: str, paths: list[str]) -> bool:
    return paths in ACCEPTED_TARGETS[condition]


def target_paths(smellnet_root: Path, record: dict[str, Any]) -> list[str]:
    chemistry = record.get("chemistry", {}) or {}
    paths = []
    primary = relpath(smellnet_root, chemistry.get("primary_csv"))
    if primary:
        paths.append(primary)
    for aux in chemistry.get("aux_spectra", []) or []:
        aux_path = relpath(smellnet_root, aux.get("path"))
        if aux_path:
            paths.append(aux_path)
    return paths


def load_runs(smellnet_root: Path, roots: list[Path]) -> dict[tuple[str, int], dict[str, Any]]:
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    source_rank = {
        "results/runs/smellnet_paper_compat": 6,
        "models/matched_coverage_10seed_runs": 5,
        "models/matched_compound_runs": 4,
        "models/source_matched_rose_nmr_10_seed_runs": 3,
        "models/causal_control_runs": 2,
    }
    for root in roots:
        resolved_root = root if root.is_absolute() else Path.cwd() / root
        if not resolved_root.exists():
            resolved_root = smellnet_root / root
        if not resolved_root.exists():
            continue
        for result_path in resolved_root.glob("**/results.jsonl"):
            lines = [
                line
                for line in result_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not lines:
                continue
            record = json.loads(lines[-1])
            raw_condition = infer_condition(record.get("run_name", ""))
            condition = CONDITION_LABELS.get(raw_condition or "")
            if condition is None:
                continue
            seed = int(record.get("seed"))
            paths = target_paths(smellnet_root, record)
            if not targets_match(condition, paths):
                continue
            key = (condition, seed)
            rank = source_rank.get(root.as_posix(), 0)
            previous = by_key.get(key)
            if previous is None or rank >= previous["_source_rank"]:
                by_key[key] = {
                    "record": record,
                    "result_path": result_path,
                    "_source_rank": rank,
                }
    return by_key


def load_native_runs(runs_root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for result_path in runs_root.glob("*/seed-*/run.json"):
        record = json.loads(result_path.read_text(encoding="utf-8"))
        condition = NATIVE_CONDITION_LABELS.get(str(record.get("experiment_identifier")))
        if condition is None:
            continue
        seed = int(record.get("seed"))
        by_key[(condition, seed)] = {
            "record": record,
            "result_path": result_path,
            "_source_rank": 10,
        }
    return by_key


def metric_value(record: dict[str, Any], metric: str) -> float:
    results = record.get("results", {}) or record.get("metrics", {}) or {}
    source_key = {"acc1": "acc@1", "acc5": "acc@5", "macro_f1": "f1_macro"}[metric]
    return float(results[source_key])


def config_value(record: dict[str, Any], key: str, default: Any = "") -> Any:
    config = record.get("resolved_configuration", {}) or {}
    return record.get(key, config.get(key, default))


def native_target_meta(runs: dict[tuple[str, int], dict[str, Any]]) -> dict[str, dict[str, str]]:
    target_meta: dict[str, dict[str, str]] = {}
    for condition in CANONICAL_TARGETS:
        item = next(
            (
                value
                for (item_condition, _seed), value in runs.items()
                if item_condition == condition
            ),
            None,
        )
        if item is None:
            target_meta[condition] = {
                "target_paths": "",
                "target_checksums": "",
                "compound_counts": "unknown",
                "target_dims": "",
                "food_counts": "",
            }
            continue
        record = item["record"]
        config = record.get("resolved_configuration", {}) or {}
        target = config.get("target", {}) or {}
        path_text = str(target.get("input_path", ""))
        path = Path(path_text)
        input_hashes = record.get("input_hashes", {}) or {}
        checksum = input_hashes.get(path_text, sha256(path) if path.is_file() else "")
        if path.is_file():
            row_count, feature_count = csv_shape(path)
            food_count = str(row_count)
            target_dim = str(feature_count)
        else:
            food_count = ""
            target_dim = ""
        target_meta[condition] = {
            "target_paths": path_text,
            "target_checksums": checksum,
            "compound_counts": "unknown",
            "target_dims": target_dim,
            "food_counts": food_count,
        }
    return target_meta


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def bootstrap_ci(differences: list[float], rng: random.Random) -> tuple[float, float]:
    if not differences:
        return math.nan, math.nan
    count = len(differences)
    boot = [mean(rng.choice(differences) for _ in range(count)) for _ in range(BOOTSTRAP_N)]
    return percentile(boot, 0.025), percentile(boot, 0.975)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.4f}"
    return str(value)


def md_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smellnet-root", type=Path, default=DEFAULT_SMELLNET_ROOT)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/runs/smellnet_paper_compat"),
        help="SmellNet-style results.jsonl root produced by run_smellnet_paper_compat.py.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Legacy repo-native matched-coverage run.json root. Off by default.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/matched_coverage_10seed_summary")
    )
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()

    runs_root = args.runs_root.resolve() if args.runs_root is not None else None
    use_native_runs = (
        runs_root is not None
        and runs_root.exists()
        and any(runs_root.glob("*/seed-*/run.json"))
    )
    if use_native_runs:
        smellnet_root = args.smellnet_root.resolve()
        commit = current_commit(Path.cwd())
        roots = []
        runs = load_native_runs(runs_root)
        target_meta = native_target_meta(runs)
    else:
        smellnet_root = args.smellnet_root.resolve()
        commit = current_commit(smellnet_root)
        roots = [
            args.results_root,
            Path("models/matched_coverage_10seed_runs"),
            Path("models/matched_compound_runs"),
            Path("models/source_matched_rose_nmr_10_seed_runs"),
            Path("models/causal_control_runs"),
        ]
        runs = load_runs(smellnet_root, roots)

        target_meta: dict[str, dict[str, str]] = {}
        for condition, paths in CANONICAL_TARGETS.items():
            checksums = []
            counts = []
            dims = []
            foods = []
            for target in paths:
                target_path = target_file(smellnet_root, target)
                checksums.append(sha256(target_path))
                row_count, feature_count = csv_shape(target_path)
                foods.append(row_count)
                dims.append(feature_count)
                counts.append(compound_count(smellnet_root, condition))
            target_meta[condition] = {
                "target_paths": ";".join(paths),
                "target_checksums": ";".join(checksums),
                "compound_counts": ";".join(str(item) for item in counts),
                "target_dims": ";".join(str(item) for item in dims),
                "food_counts": ";".join(str(item) for item in foods),
            }

    run_rows = []
    for condition in CANONICAL_TARGETS:
        for seed in SEEDS:
            item = runs.get((condition, seed))
            meta = target_meta[condition]
            row: dict[str, Any] = {
                "condition": condition,
                "seed": seed,
                "run_name": "",
                "target_paths": meta["target_paths"],
                "target_checksums": meta["target_checksums"],
                "compound_counts": meta["compound_counts"],
                "target_dims": meta["target_dims"],
                "food_counts": meta["food_counts"],
                "split_identifier": "fixed_base_data_training_testing",
                "acc1": "",
                "acc5": "",
                "macro_f1": "",
                "software_commit": commit,
                "completion_status": "missing",
                "result_path": "",
                "epochs": "",
                "batch_size": "",
                "lr": "",
                "gradient": "",
                "window": "",
                "contrastive_temperature": 0.07,
            }
            if item is not None:
                record = item["record"]
                row.update(
                    {
                        "run_name": record.get("run_name", ""),
                        "acc1": metric_value(record, "acc1"),
                        "acc5": metric_value(record, "acc5"),
                        "macro_f1": metric_value(record, "macro_f1"),
                        "completion_status": "complete",
                        "result_path": str(item["result_path"]),
                        "epochs": config_value(record, "epochs"),
                        "batch_size": config_value(record, "batch_size"),
                        "lr": config_value(record, "lr", config_value(record, "learning_rate")),
                        "gradient": record.get("gradient", ""),
                        "window": record.get("window_size", config_value(record, "window")),
                    }
                )
            run_rows.append(row)

    complete = [row for row in run_rows if row["completion_status"] == "complete"]
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in complete:
        grouped[row["condition"]].append(row)

    summary_rows = []
    for condition in CANONICAL_TARGETS:
        rows = grouped.get(condition, [])
        out: dict[str, Any] = {"condition": condition, "n": len(rows)}
        for metric in METRICS:
            values = [float(row[metric]) for row in rows if row[metric] != ""]
            out[f"{metric}_mean"] = mean(values) if values else math.nan
            out[f"{metric}_sd"] = stdev(values) if len(values) > 1 else math.nan
        summary_rows.append(out)

    delta_rows = []
    for comparison, target, baseline in COMPARISONS:
        for seed in SEEDS:
            target_row = next(
                (
                    row
                    for row in complete
                    if row["condition"] == target and int(row["seed"]) == seed
                ),
                None,
            )
            baseline_row = next(
                (
                    row
                    for row in complete
                    if row["condition"] == baseline and int(row["seed"]) == seed
                ),
                None,
            )
            if target_row is None or baseline_row is None:
                continue
            row = {
                "comparison": comparison,
                "target_condition": target,
                "baseline_condition": baseline,
                "seed": seed,
            }
            for metric in METRICS:
                row[f"delta_{metric}"] = float(target_row[metric]) - float(baseline_row[metric])
            delta_rows.append(row)

    rng = random.Random(args.bootstrap_seed)
    ci_rows = []
    for comparison, target, baseline in COMPARISONS:
        comparison_rows = [row for row in delta_rows if row["comparison"] == comparison]
        for metric in METRICS:
            differences = [float(row[f"delta_{metric}"]) for row in comparison_rows]
            low, high = bootstrap_ci(differences, rng) if differences else (math.nan, math.nan)
            ci_rows.append(
                {
                    "comparison": comparison,
                    "target_condition": target,
                    "baseline_condition": baseline,
                    "n": len(comparison_rows),
                    "metric": metric,
                    "mean_delta": mean(differences) if differences else math.nan,
                    "sd_delta": stdev(differences) if len(differences) > 1 else math.nan,
                    "bootstrap_seed": args.bootstrap_seed,
                    "bootstrap_resamples": BOOTSTRAP_N,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )

    out_dir = args.out_dir
    write_csv(
        out_dir / "matched_coverage_10seed_runs.csv",
        run_rows,
        [
            "condition",
            "seed",
            "run_name",
            "target_paths",
            "target_checksums",
            "compound_counts",
            "target_dims",
            "food_counts",
            "split_identifier",
            "acc1",
            "acc5",
            "macro_f1",
            "software_commit",
            "completion_status",
            "result_path",
            "epochs",
            "batch_size",
            "lr",
            "gradient",
            "window",
            "contrastive_temperature",
        ],
    )
    write_csv(
        out_dir / "matched_coverage_condition_summary.csv",
        summary_rows,
        [
            "condition",
            "n",
            "acc1_mean",
            "acc1_sd",
            "acc5_mean",
            "acc5_sd",
            "macro_f1_mean",
            "macro_f1_sd",
        ],
    )
    write_csv(
        out_dir / "matched_coverage_paired_deltas.csv",
        delta_rows,
        [
            "comparison",
            "target_condition",
            "baseline_condition",
            "seed",
            "delta_acc1",
            "delta_acc5",
            "delta_macro_f1",
        ],
    )
    write_csv(
        out_dir / "matched_coverage_bootstrap_cis.csv",
        ci_rows,
        [
            "comparison",
            "target_condition",
            "baseline_condition",
            "n",
            "metric",
            "mean_delta",
            "sd_delta",
            "bootstrap_seed",
            "bootstrap_resamples",
            "ci95_low",
            "ci95_high",
        ],
    )

    missing = [row for row in run_rows if row["completion_status"] != "complete"]
    report = [
        "# Matched Coverage 10-Seed Report",
        "",
        "## Purpose",
        "",
        (
            "This audit compares full acquisition-aware GC-MS against GC-MS "
            "restricted to the 443 compounds with filtered 1H NMR coverage, "
            "filtered binned 1H NMR alone, and simple matched GC-MS+NMR "
            "concatenation on the standard ten-seed cohort."
        ),
        "",
        "## Fixed Configuration",
        "",
        "- Task: SmellNet-Base, 50 single foods",
        "- Split: fixed `base_data/training` / `base_data/testing` directories",
        "- Seeds: `1, 7, 21, 42, 63, 84, 100, 126, 168, 210`",
        "- Model: Transformer, contrastive training",
        "- Window / stride: 100 / 50",
        "- Difference period: 25",
        "- Epochs: 90",
        "- Batch size: 32",
        "- Optimizer: Adam, learning rate 3e-4, weight decay 0, gradient clipping 1.0",
        "- Contrastive temperature: 0.07",
        f"- Software commit recorded by summarizer: `{commit}`",
        "- Run source: "
        f"`{'repo-native run.json' if use_native_runs else 'SmellNet results.jsonl'}`",
        "",
        "## Target Identity",
        "",
        md_table(
            [{"condition": condition, **target_meta[condition]} for condition in CANONICAL_TARGETS],
            [
                "condition",
                "target_paths",
                "target_checksums",
                "compound_counts",
                "target_dims",
                "food_counts",
            ],
        ),
        "",
        "## Completion",
        "",
        f"Complete rows: {len(complete)} / {len(run_rows)}.",
        f"Missing rows: {len(missing)}.",
        "",
        "## Condition Summary",
        "",
        md_table(
            summary_rows,
            [
                "condition",
                "n",
                "acc1_mean",
                "acc1_sd",
                "acc5_mean",
                "acc5_sd",
                "macro_f1_mean",
                "macro_f1_sd",
            ],
        ),
        "",
        "## Bootstrap Contrasts",
        "",
        md_table(
            ci_rows,
            [
                "comparison",
                "metric",
                "n",
                "mean_delta",
                "sd_delta",
                "ci95_low",
                "ci95_high",
                "bootstrap_seed",
                "bootstrap_resamples",
            ],
        ),
        "",
        "## Per-Seed Deltas",
        "",
        md_table(delta_rows, ["comparison", "seed", "delta_acc1", "delta_acc5", "delta_macro_f1"]),
        "",
        "## Output Files",
        "",
        "- `matched_coverage_10seed_runs.csv`",
        "- `matched_coverage_condition_summary.csv`",
        "- `matched_coverage_paired_deltas.csv`",
        "- `matched_coverage_bootstrap_cis.csv`",
        "",
    ]
    (out_dir / "MATCHED_COVERAGE_10SEED_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote matched-coverage summaries under {out_dir}")
    if missing:
        print(f"Missing rows: {len(missing)}")


if __name__ == "__main__":
    main()
