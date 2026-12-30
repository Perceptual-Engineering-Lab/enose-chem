#!/usr/bin/env python
"""Run the vendored SmellNet paper training path."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

DEFAULT_SEEDS = [1, 7, 21, 42, 63, 84, 100, 126, 168, 210]
DEFAULT_CORE_EXPERIMENTS = [
    "quality_filtered_1h_nmr",
    "total_area_1h_nmr",
    "ei_priority_gcms_total_area_1h_nmr",
]
MATCHED_COVERAGE_EXPERIMENTS = [
    "matched_443_full_reference_ei_priority_gcms",
    "matched_443_ei_priority_gcms",
    "matched_443_source_matched_binned_1h_nmr",
    "matched_443_ei_priority_gcms_source_matched_binned_1h_nmr",
]

MATCHED_443_GCMS_CSV = "data/interim/sources/matched_443_ei_priority_gcms.csv"
SOURCE_MATCHED_BINNED_NMR_CSV = "data/interim/sources/source_matched_binned_1h_nmr.csv"
PAPER_RUNTIME = {
    "python": "3.14.7",
    "torch": "2.14.0+cu130",
    "cuda": "13.0",
    "cudnn": "92400",
    "numpy": "2.5.3",
    "pandas": "3.0.6",
    "sklearn": "1.9.1",
}


@dataclass(frozen=True)
class CompatExperiment:
    name: str
    primary_csv: str
    aux_csvs: tuple[str, ...] = ()
    contrastive: bool = True
    condition_slug: str | None = None


EXPERIMENTS = {
    "sensor_only": CompatExperiment(
        name="sensor_only",
        primary_csv="data/processed/targets/ei_priority_gcms.csv",
        contrastive=False,
        condition_slug="sensor_only",
    ),
    "acquisition_agnostic_gcms": CompatExperiment(
        name="acquisition_agnostic_gcms",
        primary_csv="data/processed/targets/acquisition_agnostic_gcms.csv",
        condition_slug="acquisition_agnostic_gcms",
    ),
    "ei_priority_gcms": CompatExperiment(
        name="ei_priority_gcms",
        primary_csv="data/processed/targets/ei_priority_gcms.csv",
        condition_slug="mode2",
    ),
    "quality_filtered_1h_nmr": CompatExperiment(
        name="quality_filtered_1h_nmr",
        primary_csv="data/processed/targets/quality_filtered_1h_nmr.csv",
        condition_slug="source_matched_binned_nmr",
    ),
    "total_area_1h_nmr": CompatExperiment(
        name="total_area_1h_nmr",
        primary_csv="data/processed/targets/total_area_1h_nmr.csv",
        condition_slug="total_area_nmr",
    ),
    "rose_1h_nmr": CompatExperiment(
        name="rose_1h_nmr",
        primary_csv="data/processed/targets/rose_1h_nmr.csv",
        condition_slug="source_matched_rose_nmr",
    ),
    "source_matched_binned_1h_nmr": CompatExperiment(
        name="source_matched_binned_1h_nmr",
        primary_csv=SOURCE_MATCHED_BINNED_NMR_CSV,
        condition_slug="source_matched_binned_nmr",
    ),
    "source_matched_rose_1h_nmr": CompatExperiment(
        name="source_matched_rose_1h_nmr",
        primary_csv="data/processed/targets/source_matched_rose_1h_nmr.csv",
        condition_slug="source_matched_rose_nmr",
    ),
    "ei_priority_gcms_total_area_1h_nmr": CompatExperiment(
        name="ei_priority_gcms_total_area_1h_nmr",
        primary_csv="data/processed/targets/ei_priority_gcms.csv",
        aux_csvs=("data/processed/targets/total_area_1h_nmr.csv",),
        condition_slug="mode2_plus_total_area_nmr",
    ),
    "ei_priority_gcms_source_matched_binned_1h_nmr": CompatExperiment(
        name="ei_priority_gcms_source_matched_binned_1h_nmr",
        primary_csv="data/processed/targets/ei_priority_gcms.csv",
        aux_csvs=(SOURCE_MATCHED_BINNED_NMR_CSV,),
        condition_slug="mode2_source_matched_binned_nmr",
    ),
    "ei_priority_gcms_source_matched_rose_1h_nmr": CompatExperiment(
        name="ei_priority_gcms_source_matched_rose_1h_nmr",
        primary_csv="data/processed/targets/ei_priority_gcms.csv",
        aux_csvs=("data/processed/targets/source_matched_rose_1h_nmr.csv",),
        condition_slug="mode2_source_matched_rose_nmr",
    ),
    "matched_443_full_reference_ei_priority_gcms": CompatExperiment(
        name="matched_443_full_reference_ei_priority_gcms",
        primary_csv="data/processed/targets/ei_priority_gcms.csv",
        condition_slug="mode2_full_reference",
    ),
    "matched_443_ei_priority_gcms": CompatExperiment(
        name="matched_443_ei_priority_gcms",
        primary_csv=MATCHED_443_GCMS_CSV,
        condition_slug="mode2_matched_nmr443",
    ),
    "matched_443_source_matched_binned_1h_nmr": CompatExperiment(
        name="matched_443_source_matched_binned_1h_nmr",
        primary_csv=SOURCE_MATCHED_BINNED_NMR_CSV,
        condition_slug="source_matched_binned_nmr",
    ),
    "matched_443_ei_priority_gcms_source_matched_binned_1h_nmr": CompatExperiment(
        name="matched_443_ei_priority_gcms_source_matched_binned_1h_nmr",
        primary_csv=MATCHED_443_GCMS_CSV,
        aux_csvs=(SOURCE_MATCHED_BINNED_NMR_CSV,),
        condition_slug="mode2_matched_nmr443_plus_nmr",
    ),
    **{
        f"random_class_vector_control_realization_{index}": CompatExperiment(
            name=f"random_class_vector_control_realization_{index}",
            primary_csv=f"data/processed/targets/random_class_vector_control_realization_{index}.csv",
            condition_slug=f"random_mode2_r{index}",
        )
        for index in range(5)
    },
    **{
        f"shuffled_chemistry_control_realization_{index}": CompatExperiment(
            name=f"shuffled_chemistry_control_realization_{index}",
            primary_csv=(
                f"data/processed/targets/shuffled_chemistry_control_realization_{index}.csv"
            ),
            condition_slug=f"shuffled_mode2_r{index}",
        )
        for index in range(5)
    },
}


def _last_jsonl_record(path: Path) -> dict:
    record: dict | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
    if record is None:
        raise ValueError(f"empty results file: {path}")
    return record


def _find_result(log_dir: Path, prefix: str, seed: int) -> Path:
    pattern = f"{prefix}-transformer-c*-g25-w100-bs32-lr0.0003-seed{seed}-*/results.jsonl"
    matches = sorted(log_dir.glob(pattern), key=lambda path: path.stat().st_mtime)
    if not matches:
        raise FileNotFoundError(f"no results.jsonl found for prefix={prefix} seed={seed}")
    return matches[-1]


def _version_info() -> dict[str, str]:
    try:
        import numpy
        import pandas
        import sklearn
        import torch

        return {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
            "cudnn": str(torch.backends.cudnn.version()),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "sklearn": sklearn.__version__,
            "cuda_available": str(torch.cuda.is_available()),
        }
    except Exception as error:  # pragma: no cover - diagnostic only
        return {"error": repr(error)}


def _paper_runtime_mismatches(version_info: dict[str, str]) -> list[str]:
    mismatches = []
    for key, expected in PAPER_RUNTIME.items():
        actual = version_info.get(key)
        if actual != expected:
            mismatches.append(f"{key}: expected {expected}, observed {actual}")
    if version_info.get("cuda_available") != "True":
        mismatches.append("cuda_available: expected True")
    return mismatches


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _prefix(prefix_family: str, experiment: CompatExperiment, seed: int) -> str:
    slug = experiment.condition_slug or experiment.name
    return f"{prefix_family}_{slug}_w100_p25_seed{seed}"


def run_one(
    *,
    repo_root: Path,
    smellnet_root: Path,
    output_dir: Path,
    experiment: CompatExperiment,
    seed: int,
    epochs: int,
    prefix_family: str,
    device: str | None,
) -> dict:
    models_dir = smellnet_root / "models"
    if not (models_dir / "run.py").is_file():
        raise FileNotFoundError(f"vendored SmellNet run.py not found under {models_dir}")

    output_dir = output_dir.resolve()
    exp_log_dir = output_dir / experiment.name
    save_dir = output_dir / "_checkpoints"
    exp_log_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    prefix = _prefix(prefix_family, experiment, seed)
    command = [
        sys.executable,
        "run.py",
        "--train-dir",
        str(repo_root / "data/processed/sensor/base_data/training"),
        "--test-dir",
        str(repo_root / "data/processed/sensor/base_data/testing"),
        "--real-test-dir",
        str(repo_root / "data/processed/sensor/base_data/testing"),
        "--gcms-csv",
        str(_resolve(repo_root, experiment.primary_csv)),
        "--models",
        "transformer",
        "--contrastive",
        "on" if experiment.contrastive else "off",
        "--gradients",
        "25",
        "--window-sizes",
        "100",
        "--seed",
        str(seed),
        "--epochs",
        str(epochs),
        "--batch-size",
        "32",
        "--lr",
        "0.0003",
        "--run-name-prefix",
        prefix,
        "--log-dir",
        str(exp_log_dir),
        "--save-dir",
        str(save_dir),
    ]
    if device:
        command.extend(["--device", device])
    if experiment.aux_csvs:
        command.extend(["--aux-spectra-csv"])
        command.extend(str(_resolve(repo_root, path)) for path in experiment.aux_csvs)

    log_path = exp_log_dir / f"{prefix}.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write(" ".join(command) + "\n\n")
        log.flush()
        subprocess.run(command, cwd=models_dir, check=True, stdout=log, stderr=subprocess.STDOUT)
    result_path = _find_result(exp_log_dir, prefix, seed)
    record = _last_jsonl_record(result_path)
    return {
        "experiment": experiment.name,
        "seed": seed,
        "acc@1": float(record["results"]["acc@1"]),
        "acc@5": float(record["results"]["acc@5"]),
        "f1_macro": float(record["results"]["f1_macro"]),
        "results_jsonl": str(result_path),
        "run_name": record.get("run_name", result_path.parent.name),
        "log": str(log_path),
    }


def write_summary(output_dir: Path, rows: list[dict], version_info: dict[str, str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    row_path = output_dir / "runs.csv"
    with row_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "experiment",
                "seed",
                "acc@1",
                "acc@5",
                "f1_macro",
                "results_jsonl",
                "run_name",
                "log",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for experiment in sorted({row["experiment"] for row in rows}):
        exp_rows = [row for row in rows if row["experiment"] == experiment]
        item = {"experiment": experiment, "n": len(exp_rows)}
        for metric in ("acc@1", "acc@5", "f1_macro"):
            values = [row[metric] for row in exp_rows]
            item[f"{metric}_mean"] = mean(values)
            item[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0.0
        summary.append(item)

    payload = {"runtime": version_info, "summary": summary, "runs": rows}
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with (output_dir / "summary.md").open("w", encoding="utf-8") as handle:
        handle.write(
            "| experiment | n | Acc@1 mean +/- std | Acc@5 mean +/- std | F1 mean +/- std |\n"
        )
        handle.write("|---|---:|---:|---:|---:|\n")
        for item in summary:
            handle.write(
                "| {experiment} | {n} | {acc1:.2f} +/- {acc1s:.2f} | "
                "{acc5:.2f} +/- {acc5s:.2f} | {f1:.2f} +/- {f1s:.2f} |\n".format(
                    experiment=item["experiment"],
                    n=item["n"],
                    acc1=item["acc@1_mean"],
                    acc1s=item["acc@1_std"],
                    acc5=item["acc@5_mean"],
                    acc5s=item["acc@5_std"],
                    f1=item["f1_macro_mean"],
                    f1s=item["f1_macro_std"],
                )
            )


def selected_experiments(args: argparse.Namespace) -> list[str]:
    if args.experiments:
        return args.experiments
    if args.suite == "matched_coverage_10seed":
        return MATCHED_COVERAGE_EXPERIMENTS
    return DEFAULT_CORE_EXPERIMENTS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smellnet-root",
        type=Path,
        default=Path("third_party/smellnet_paper"),
        help="Vendored SmellNet reproduction root containing models/run.py.",
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/runs/smellnet_paper_compat"),
    )
    parser.add_argument("--suite", choices=["core", "matched_coverage_10seed"], default="core")
    parser.add_argument("--experiments", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--prefix-family", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument(
        "--require-paper-runtime",
        action="store_true",
        help="Fail unless running under the exact historical paper runtime.",
    )
    args = parser.parse_args()

    experiments = selected_experiments(args)
    unknown = sorted(set(experiments) - set(EXPERIMENTS))
    if unknown:
        raise SystemExit(f"unknown experiments: {', '.join(unknown)}")

    repo_root = args.repo_root.resolve()
    smellnet_root = (repo_root / args.smellnet_root).resolve()
    if args.smellnet_root.is_absolute():
        smellnet_root = args.smellnet_root.resolve()
    prefix_family = args.prefix_family
    if prefix_family is None:
        prefix_family = "SF_matchedcov10" if args.suite == "matched_coverage_10seed" else "SF_paper"

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    version_info = _version_info()
    print("runtime:", json.dumps(version_info, sort_keys=True))
    if args.require_paper_runtime:
        mismatches = _paper_runtime_mismatches(version_info)
        if mismatches:
            raise SystemExit(
                "historical paper runtime mismatch:\n"
                + "\n".join(f"- {item}" for item in mismatches)
            )

    rows: list[dict] = []
    for experiment_name in experiments:
        experiment = EXPERIMENTS[experiment_name]
        for seed in args.seeds:
            row = run_one(
                repo_root=repo_root,
                smellnet_root=smellnet_root,
                output_dir=args.output_dir,
                experiment=experiment,
                seed=seed,
                epochs=args.epochs,
                prefix_family=prefix_family,
                device=args.device,
            )
            rows.append(row)
            write_summary(args.output_dir, rows, version_info)
            print(
                "{experiment} seed={seed} acc@1={acc1:.2f} acc@5={acc5:.2f} f1={f1:.2f}".format(
                    experiment=experiment.name,
                    seed=seed,
                    acc1=row["acc@1"],
                    acc5=row["acc@5"],
                    f1=row["f1_macro"],
                ),
                flush=True,
            )

    print(args.output_dir / "summary.md")


if __name__ == "__main__":
    main()
