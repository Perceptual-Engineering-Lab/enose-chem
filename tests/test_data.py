import hashlib
from pathlib import Path

from enose_chem.data import stage, verify_manifest


def test_manifest_verification_and_dry_run_staging(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    payload = source / "target.csv"
    payload.write_bytes(b"label,f0\na,1\n")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"path,sha256\ntarget.csv,{digest}\n", encoding="utf-8")
    assert verify_manifest(source, manifest) == []
    destinations = stage(source, tmp_path / "staging", manifest, dry_run=True)
    assert destinations == [tmp_path / "staging" / "target.csv"]
    assert not destinations[0].exists()


def test_staging_replaces_stale_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    payload = source / "target.csv"
    payload.write_bytes(b"label,f0\na,1\n")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"path,sha256\ntarget.csv,{digest}\n", encoding="utf-8")
    staging = tmp_path / "staging"
    stale = staging / "old.md"
    stale.parent.mkdir()
    stale.write_text("stale", encoding="utf-8")

    stage(source, staging, manifest)

    assert (staging / "target.csv").is_file()
    assert not stale.exists()
