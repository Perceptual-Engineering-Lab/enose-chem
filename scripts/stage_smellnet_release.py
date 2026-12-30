#!/usr/bin/env python3
"""Stage redistributable SmellNet-derived data for enose-chem releases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SMELLNET_ROOT = Path(os.environ.get("ENOSE_CHEM_SMELLNET_ROOT", "SmellNet"))
ORIGINAL_SMELLNET_REPOSITORY = "DeweiFeng/SmellNet"
ORIGINAL_SMELLNET_REVISION = "45405fec862fcd98cec03215b5e0d1477a377bec"
ORIGINAL_SMELLNET_BASE_URL = (
    "https://huggingface.co/datasets/"
    f"{ORIGINAL_SMELLNET_REPOSITORY}/blob/{ORIGINAL_SMELLNET_REVISION}"
)
PUBLIC_REPOSITORY_URL = "https://github.com/Perceptual-Engineering-Lab/enose-chem"
MANIFEST_HEADER = [
    "path",
    "sha256",
    "bytes",
    "media_type",
    "source_url",
    "source_license",
    "redistributable",
]

REPRODUCIBILITY_PATHS = [
    Path("LICENSE"),
    Path("REPRODUCIBILITY.md"),
    Path("pyproject.toml"),
    Path("uv.lock"),
    Path("configs/README.md"),
    Path("data/manifests/README.md"),
    Path("data/manifests/references.csv"),
    Path("data/schemas/run-record.schema.json"),
    Path("workflow/Snakefile"),
    Path("scripts/stage_smellnet_release.py"),
    Path("scripts/summarize_robustness_runs.py"),
    Path("scripts/prepare_sensor_embedding_rsa_runs.py"),
    Path("scripts/export_sensor_embedding_rsa.py"),
    Path("scripts/summarize_sensor_embedding_rsa.py"),
    Path("scripts/analyze_paper_priority_audits.py"),
    Path("scripts/check_paper_alignment.py"),
    Path("scripts/check_single_seed_parity.py"),
    Path("scripts/run_smellnet_paper_compat.py"),
    Path("scripts/run_smellnet_paper_exact.py"),
    Path("scripts/summarize_matched_coverage_10seed.py"),
    Path("scripts/audit_split_inference.py"),
    Path("scripts/audit_gcms_acquisition_selection.py"),
    Path("third_party/smellnet_paper/LICENSE"),
    Path("third_party/smellnet_paper/README.md"),
]

REPRODUCIBILITY_GLOBS = [
    "configs/analysis/*.yaml",
    "configs/experiments/*.yaml",
    "configs/manifests/*.tsv",
    "configs/suites/*.yaml",
    "configs/targets/*.yaml",
    "results/canonical/sensor_embedding_rsa_summary/*.csv",
    "results/canonical/sensor_embedding_rsa_summary/*.md",
    "results/canonical/paper_priority_audits/*.csv",
    "results/canonical/paper_priority_audits/*.md",
    "results/canonical/matched_coverage_10seed_summary/*.csv",
    "results/canonical/matched_coverage_10seed_summary/*.md",
    "results/canonical/causal_analysis_summary/*.csv",
    "results/canonical/robustness_summary/*.csv",
    "results/canonical/chemical_supervision_audits/*.csv",
    "results/canonical/chemical_supervision_audits/*.md",
    "third_party/smellnet_paper/models/*.py",
]


@dataclass(frozen=True)
class VectorSource:
    identifier: str
    source_relative: Path
    destination_relative: Path


TARGET_SOURCES = [
    VectorSource(
        "acquisition_agnostic_gcms",
        Path("gcms_processed/gcms_food_vectors.csv"),
        Path("data/processed/targets/acquisition_agnostic_gcms.csv"),
    ),
    VectorSource(
        "ei_priority_gcms",
        Path("gcms_processed/filtered_mode2/gcms_food_vectors.csv"),
        Path("data/processed/targets/ei_priority_gcms.csv"),
    ),
    VectorSource(
        "scent_gcms",
        Path("gcms_processed/scent_molformer_mode2/gcms_food_vectors.csv"),
        Path("data/processed/targets/scent_gcms.csv"),
    ),
    VectorSource(
        "total_area_1h_nmr",
        Path("gcms_processed/pubchem_nmr_1h_filtered_total_area/gcms_food_vectors.csv"),
        Path("data/processed/targets/total_area_1h_nmr.csv"),
    ),
    VectorSource(
        "rose_1h_nmr",
        Path("gcms_processed/rose_nmr_1h/gcms_food_vectors.csv"),
        Path("data/processed/targets/rose_1h_nmr.csv"),
    ),
    VectorSource(
        "quality_filtered_1h_nmr",
        Path("gcms_processed/pubchem_nmr_1h_filtered/gcms_food_vectors.csv"),
        Path("data/processed/targets/quality_filtered_1h_nmr.csv"),
    ),
    VectorSource(
        "source_matched_binned_1h_nmr",
        Path("gcms_processed/pubchem_nmr_1h_filtered/gcms_food_vectors.csv"),
        Path("data/processed/targets/source_matched_binned_1h_nmr.csv"),
    ),
    VectorSource(
        "source_matched_rose_1h_nmr",
        Path("gcms_processed/rose_nmr_1h_filtered/gcms_food_vectors.csv"),
        Path("data/processed/targets/source_matched_rose_1h_nmr.csv"),
    ),
    VectorSource(
        "matched_443_ei_priority_gcms",
        Path("gcms_processed/matched_nmr443_mode2/gcms_food_vectors.csv"),
        Path("data/processed/targets/matched_443_ei_priority_gcms.csv"),
    ),
    VectorSource(
        "random_class_vector_control_realization_0",
        Path("gcms_processed/causal_controls/random_mode2_dim460/gcms_food_vectors.csv"),
        Path("data/processed/targets/random_class_vector_control_realization_0.csv"),
    ),
    VectorSource(
        "shuffled_chemistry_control_realization_0",
        Path("gcms_processed/causal_controls/shuffled_mode2_dim460/gcms_food_vectors.csv"),
        Path("data/processed/targets/shuffled_chemistry_control_realization_0.csv"),
    ),
]

for realization in range(1, 5):
    TARGET_SOURCES.extend(
        [
            VectorSource(
                f"random_class_vector_control_realization_{realization}",
                Path(
                    "gcms_processed"
                    f"/causal_controls_multi/r{realization}/random_mode2_dim460"
                    "/gcms_food_vectors.csv"
                ),
                Path(
                    "data/processed/targets"
                    f"/random_class_vector_control_realization_{realization}.csv"
                ),
            ),
            VectorSource(
                f"shuffled_chemistry_control_realization_{realization}",
                Path(
                    "gcms_processed"
                    f"/causal_controls_multi/r{realization}/shuffled_mode2_dim460"
                    "/gcms_food_vectors.csv"
                ),
                Path(
                    "data/processed/targets"
                    f"/shuffled_chemistry_control_realization_{realization}.csv"
                ),
            ),
        ]
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def media_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "text/csv"
    if suffix == ".md":
        return "text/markdown"
    if suffix == ".json":
        return "application/json"
    if suffix == ".npz":
        return "application/octet-stream"
    return "application/octet-stream"


def canonicalize_vector_csv(source: Path, destination: Path, *, dry_run: bool) -> list[str]:
    if not source.is_file():
        raise FileNotFoundError(source)
    frame = pd.read_csv(source)
    if frame.empty:
        raise ValueError(f"empty vector table: {source}")
    label_column = frame.columns[0]
    frame = frame.rename(columns={label_column: "label"})
    frame["label"] = frame["label"].astype(str)
    if frame["label"].duplicated().any():
        duplicates = sorted(frame.loc[frame["label"].duplicated(), "label"].unique())
        raise ValueError(f"duplicate labels in {source}: {duplicates}")
    for column in frame.columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False)
    return frame["label"].tolist()


def copy_to_source_mirror(target_path: Path, source_path: Path, *, dry_run: bool) -> None:
    if dry_run:
        return
    source_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target_path, source_path)


def read_sensor_csv(path: Path, channels: list[str] | None) -> tuple[np.ndarray, list[str]]:
    frame = pd.read_csv(path)
    if channels is None:
        channels = list(frame.columns)
    if list(frame.columns) != channels:
        raise ValueError(f"sensor channels differ in {path}")
    values = frame[channels].to_numpy(dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"invalid sensor file: {path}")
    return values, channels


def parse_recording_id(csv_path: Path) -> int:
    match = re.search(r"_(\d+)\.csv$", csv_path.name)
    if not match:
        raise ValueError(f"cannot infer recording id from sensor file name: {csv_path}")
    return int(match.group(1))


def load_sensor_split(split_dir: Path) -> tuple[list[np.ndarray], list[str], list[int], list[str]]:
    arrays: list[np.ndarray] = []
    labels: list[str] = []
    recordings: list[int] = []
    channels: list[str] | None = None
    for label_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        for csv_path in sorted(label_dir.glob("*.csv")):
            values, channels = read_sensor_csv(csv_path, channels)
            arrays.append(values)
            labels.append(label_dir.name)
            recordings.append(parse_recording_id(csv_path))
    if not arrays or channels is None:
        raise ValueError(f"no sensor CSVs found in {split_dir}")
    return arrays, labels, recordings, channels


def pad_sensor_arrays(arrays: list[np.ndarray], length: int) -> np.ndarray:
    channels = arrays[0].shape[1]
    result = np.empty((len(arrays), length, channels), dtype=np.float32)
    for index, values in enumerate(arrays):
        result[index, : values.shape[0], :] = values
        if values.shape[0] < length:
            result[index, values.shape[0] :, :] = values[-1]
    return result


def write_sensor_dataset(smellnet_root: Path, destination: Path, *, dry_run: bool) -> list[str]:
    train_arrays, train_labels, train_recordings, channels = load_sensor_split(
        smellnet_root / "base_data" / "training"
    )
    test_arrays, test_labels, test_recordings, test_channels = load_sensor_split(
        smellnet_root / "base_data" / "testing"
    )
    if channels != test_channels:
        raise ValueError("training and testing channel layouts differ")
    max_length = max(array.shape[0] for array in [*train_arrays, *test_arrays])
    if not dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            X_train=pad_sensor_arrays(train_arrays, max_length),
            y_train=np.asarray(train_labels),
            recording_train=np.asarray(train_recordings, dtype=np.int16),
            X_test=pad_sensor_arrays(test_arrays, max_length),
            y_test=np.asarray(test_labels),
            recording_test=np.asarray(test_recordings, dtype=np.int16),
            channel_names=np.asarray(channels),
        )
    return sorted(set(train_labels) | set(test_labels))


def copy_sensor_base_data(smellnet_root: Path, destination: Path, *, dry_run: bool) -> list[Path]:
    source_root = smellnet_root / "base_data"
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    copied: list[Path] = []
    for split in ("training", "testing"):
        for source_path in sorted((source_root / split).glob("*/*.csv")):
            relative = source_path.relative_to(source_root)
            target_path = destination / relative
            copied.append(target_path)
            if not dry_run:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, target_path)
    if not copied:
        raise ValueError(f"no SmellNet sensor CSVs found under {source_root}")
    return copied


def write_class_labels(labels: list[str], destination: Path, *, dry_run: bool) -> None:
    if dry_run:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label"])
        for label in sorted(labels):
            writer.writerow([label])


def manifest_row(repo_root: Path, relative_path: Path, source: str, license_name: str) -> list[str]:
    path = repo_root / relative_path
    return [
        relative_path.as_posix(),
        sha256_file(path),
        str(path.stat().st_size),
        media_type(path),
        source,
        license_name,
        "true",
    ]


def original_smellnet_url(path: Path) -> str:
    return f"{ORIGINAL_SMELLNET_BASE_URL}/{path.as_posix()}"


def write_manifest(repo_root: Path, paths: list[tuple[Path, str, str]], *, dry_run: bool) -> None:
    if dry_run:
        return
    rows = [manifest_row(repo_root, Path("data/DATASET_CARD.md"), PUBLIC_REPOSITORY_URL, "MIT")]
    for relative_path, source, license_name in paths:
        rows.append(manifest_row(repo_root, relative_path, source, license_name))
    manifest = repo_root / "data" / "manifests" / "release.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(MANIFEST_HEADER)
        writer.writerows(rows)


def add_if_present(
    repo_root: Path,
    staged: list[tuple[Path, str, str]],
    relative_path: Path,
    source: str,
    license_name: str,
) -> None:
    if (repo_root / relative_path).is_file() and relative_path not in {
        path for path, _, _ in staged
    }:
        staged.append((relative_path, source, license_name))


def add_reproducibility_files(repo_root: Path, staged: list[tuple[Path, str, str]]) -> None:
    for target_path in sorted((repo_root / "data" / "processed" / "targets").glob("*.csv")):
        add_if_present(
            repo_root,
            staged,
            target_path.relative_to(repo_root),
            "Generated by enose-chem target configuration or staged SmellNet release input",
            "SmellNet MIT; derived upstream terms apply",
        )
    for audit_path in sorted((repo_root / "data" / "processed" / "audits").glob("*.csv")):
        add_if_present(
            repo_root,
            staged,
            audit_path.relative_to(repo_root),
            "Generated by enose-chem target builder",
            "SmellNet MIT; derived upstream terms apply",
        )
    for relative_path in REPRODUCIBILITY_PATHS:
        add_if_present(
            repo_root,
            staged,
            relative_path,
            PUBLIC_REPOSITORY_URL,
            "MIT",
        )
    for pattern in REPRODUCIBILITY_GLOBS:
        for path in sorted(repo_root.glob(pattern)):
            add_if_present(
                repo_root,
                staged,
                path.relative_to(repo_root),
                PUBLIC_REPOSITORY_URL,
                "MIT",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smellnet-root", type=Path, default=DEFAULT_SMELLNET_ROOT)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    smellnet_root = args.smellnet_root.resolve()
    repo_root = args.repo_root.resolve()
    if not smellnet_root.is_dir():
        raise SystemExit(f"SmellNet root does not exist: {smellnet_root}")
    if not (repo_root / "pyproject.toml").is_file():
        raise SystemExit(f"repo root does not look like enose-chem: {repo_root}")

    staged: list[tuple[Path, str, str]] = []
    target_label_sets: list[set[str]] = []
    for source in TARGET_SOURCES:
        source_path = smellnet_root / source.source_relative
        destination = repo_root / source.destination_relative
        labels = canonicalize_vector_csv(source_path, destination, dry_run=args.dry_run)
        target_label_sets.append(set(labels))
        source_mirror = repo_root / "data" / "interim" / "sources" / f"{source.identifier}.csv"
        copy_to_source_mirror(destination, source_mirror, dry_run=args.dry_run)
        staged.append(
            (
                source.destination_relative,
                original_smellnet_url(source.source_relative),
                "SmellNet MIT; derived upstream terms apply",
            )
        )
        staged.append(
            (
                source_mirror.relative_to(repo_root),
                original_smellnet_url(source.source_relative),
                "SmellNet MIT; derived upstream terms apply",
            )
        )
        print(f"{source.identifier}: {source_path} -> {source.destination_relative}")
        print(f"  labels: {len(labels)}")

    sensor_path = Path("data/processed/sensor/dataset.npz")
    sensor_labels = set(
        write_sensor_dataset(smellnet_root, repo_root / sensor_path, dry_run=args.dry_run)
    )
    staged.append(
        (
            sensor_path,
            "https://huggingface.co/datasets/"
            f"{ORIGINAL_SMELLNET_REPOSITORY}/tree/{ORIGINAL_SMELLNET_REVISION}/base_data",
            "SmellNet MIT; sensor collection terms apply",
        )
    )
    print(f"sensor dataset: {len(sensor_labels)} labels")

    sensor_csv_root = Path("data/processed/sensor/base_data")
    sensor_csv_paths = copy_sensor_base_data(
        smellnet_root, repo_root / sensor_csv_root, dry_run=args.dry_run
    )
    for path in sensor_csv_paths:
        staged.append(
            (
                path.relative_to(repo_root),
                "https://huggingface.co/datasets/"
                f"{ORIGINAL_SMELLNET_REPOSITORY}/tree/{ORIGINAL_SMELLNET_REVISION}/base_data",
                "SmellNet MIT; sensor collection terms apply",
            )
        )
    print(f"sensor CSV recordings: {len(sensor_csv_paths)} files")

    common_target_labels = set.intersection(*target_label_sets)
    if sensor_labels != common_target_labels:
        missing_in_targets = sorted(sensor_labels - common_target_labels)
        missing_in_sensor = sorted(common_target_labels - sensor_labels)
        raise SystemExit(
            "label mismatch between sensor dataset and staged targets; "
            f"missing_in_targets={missing_in_targets}; missing_in_sensor={missing_in_sensor}"
        )

    class_labels_path = Path("data/interim/sources/class_labels.csv")
    write_class_labels(sorted(sensor_labels), repo_root / class_labels_path, dry_run=args.dry_run)
    staged.append(
        (
            class_labels_path,
            "Generated from SmellNet sensor labels",
            "SmellNet MIT; sensor collection terms apply",
        )
    )

    add_reproducibility_files(repo_root, staged)
    write_manifest(repo_root, staged, dry_run=args.dry_run)
    print("dry run complete; no files were written" if args.dry_run else "staging complete")


if __name__ == "__main__":
    main()
