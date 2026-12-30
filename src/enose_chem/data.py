"""Hugging Face dataset transfer and checksum verification."""

from __future__ import annotations

import csv
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from enose_chem.hashing import sha256_file

DEFAULT_REPOSITORY = "terrytwk/enose-chem-data"


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"path", "sha256"}.issubset(rows[0]):
        raise ValueError("manifest must contain path and sha256 columns")
    return rows


def verify_manifest(root: Path, manifest: Path) -> list[str]:
    errors: list[str] = []
    root = root.resolve()
    for row in read_manifest(manifest):
        candidate = (root / row["path"]).resolve()
        if root not in candidate.parents and candidate != root:
            errors.append(f"unsafe path: {row['path']}")
        elif not candidate.is_file():
            errors.append(f"missing: {row['path']}")
        elif sha256_file(candidate) != row["sha256"]:
            errors.append(f"checksum mismatch: {row['path']}")
    return errors


def download(repository: str, destination: Path, revision: str | None = None) -> Path:
    result = snapshot_download(
        repo_id=repository,
        repo_type="dataset",
        revision=revision,
        local_dir=destination,
        allow_patterns=["data/interim/*", "data/processed/*"],
    )
    return Path(result)


def download_release(repository: str, destination: Path, revision: str | None = None) -> Path:
    result = snapshot_download(
        repo_id=repository,
        repo_type="dataset",
        revision=revision,
        local_dir=destination,
    )
    return Path(result)


def stage(source: Path, staging: Path, manifest: Path, dry_run: bool = False) -> list[Path]:
    source_root = source.resolve()
    rows = read_manifest(manifest)
    staged: list[Path] = []
    if not dry_run and staging.exists():
        shutil.rmtree(staging)
    for row in rows:
        src = source / row["path"]
        if not src.is_file() or sha256_file(src) != row["sha256"]:
            raise ValueError(f"source failed validation: {row['path']}")
        destination = staging / row["path"]
        staged.append(destination)
        if not dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, destination)
    dataset_card = staging / "data" / "DATASET_CARD.md"
    hub_readme = staging / "README.md"
    if dataset_card.is_file() and not dry_run:
        shutil.copy2(dataset_card, hub_readme)
        staged.append(hub_readme)
    manifest_source = manifest if manifest.is_absolute() else source / manifest
    if manifest_source.is_file():
        try:
            manifest_relative = manifest_source.resolve().relative_to(source_root)
        except ValueError:
            manifest_relative = None
        if manifest_relative is not None:
            manifest_destination = staging / manifest_relative
            staged.append(manifest_destination)
            if not dry_run:
                manifest_destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(manifest_source, manifest_destination)
    return staged


def upload(
    repository: str,
    staging: Path,
    manifest: Path | None = None,
    dry_run: bool = False,
    delete_patterns: list[str] | None = None,
) -> None:
    if manifest is not None:
        errors = verify_manifest(staging, manifest)
        if errors:
            raise ValueError("staging validation failed: " + "; ".join(errors))
    if dry_run:
        return
    HfApi().upload_folder(
        repo_id=repository,
        repo_type="dataset",
        folder_path=staging,
        delete_patterns=delete_patterns,
    )
    if manifest is not None:
        with tempfile.TemporaryDirectory(prefix="enose-chem-verification-") as directory:
            downloaded = download_release(repository, Path(directory))
            errors = verify_manifest(downloaded, manifest)
            if errors:
                raise RuntimeError("post-upload verification failed: " + "; ".join(errors))
