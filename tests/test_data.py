import hashlib
from pathlib import Path

from enose_chem import data as data_api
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


def test_upload_post_verification_downloads_full_release(tmp_path: Path, monkeypatch) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    payload = staging / "REPRODUCIBILITY.md"
    payload.write_text("release notes\n", encoding="utf-8")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"path,sha256\nREPRODUCIBILITY.md,{digest}\n", encoding="utf-8")
    calls = []

    class FakeApi:
        def upload_folder(self, **kwargs) -> None:
            calls.append(("upload_folder", kwargs))

    def fake_download_release(
        repository: str, destination: Path, revision: str | None = None
    ) -> Path:
        calls.append(("download_release", {"repository": repository, "revision": revision}))
        copied = destination / "REPRODUCIBILITY.md"
        copied.write_text(payload.read_text(encoding="utf-8"), encoding="utf-8")
        return destination

    monkeypatch.setattr(data_api, "HfApi", FakeApi)
    monkeypatch.setattr(data_api, "download_release", fake_download_release)
    monkeypatch.setattr(
        data_api,
        "download",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("used data-only download")),
    )

    data_api.upload("example/release", staging, manifest, dry_run=False)

    assert [name for name, _ in calls] == ["upload_folder", "download_release"]
