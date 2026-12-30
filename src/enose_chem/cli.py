"""Command-line interface."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from enose_chem import data as data_api
from enose_chem.config import load_experiment, load_target
from enose_chem.records import create_run_record

app = typer.Typer(no_args_is_help=True)
data_app = typer.Typer(no_args_is_help=True)
targets_app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(targets_app, name="targets")


@data_app.command("download")
def data_download(
    destination: Path = Path("."),
    repository: str = data_api.DEFAULT_REPOSITORY,
    revision: str | None = None,
) -> None:
    typer.echo(data_api.download(repository, destination, revision))


@data_app.command("verify")
def data_verify(
    root: Path = Path("."), manifest: Path = Path("data/manifests/release.csv")
) -> None:
    errors = data_api.verify_manifest(root, manifest)
    if errors:
        for error in errors:
            typer.echo(error, err=True)
        raise typer.Exit(1)
    typer.echo("all manifest entries verified")


@data_app.command("stage-hf")
def data_stage_hf(
    source: Path = Path("."),
    staging: Path = Path("data/staging"),
    manifest: Path = Path("data/manifests/release.csv"),
    dry_run: bool = False,
) -> None:
    for path in data_api.stage(source, staging, manifest, dry_run):
        typer.echo(path)


@data_app.command("upload-hf")
def data_upload_hf(
    staging: Path = Path("data/staging"),
    repository: str = data_api.DEFAULT_REPOSITORY,
    manifest: Path = Path("data/manifests/release.csv"),
    dry_run: bool = False,
    delete_pattern: list[str] | None = None,
) -> None:
    data_api.upload(repository, staging, manifest, dry_run, delete_pattern)
    typer.echo("upload validated" if dry_run else "upload complete")


@targets_app.command("build")
def targets_build(config: Annotated[Path, typer.Option("--config")]) -> None:
    spec = load_target(config)
    from enose_chem.targets import build_target

    typer.echo(build_target(spec))


@app.command("train")
def train(
    config: Annotated[Path, typer.Option("--config")],
    seed: int | None = None,
    epochs: int | None = None,
    data_fraction: float | None = None,
    output_dir: Path | None = None,
) -> None:
    spec = load_experiment(config)
    updates = {}
    if epochs is not None:
        updates["epochs"] = epochs
    if data_fraction is not None:
        updates["data_fraction"] = data_fraction
    if output_dir is not None:
        updates["output_dir"] = output_dir
    spec = type(spec).model_validate({**spec.model_dump(), **updates})
    selected_seed = spec.seeds[0] if seed is None else seed
    if selected_seed not in spec.seeds:
        raise typer.BadParameter(f"seed {selected_seed} is not declared in the configuration")
    output = spec.output_dir / spec.identifier / f"seed-{selected_seed}" / "run.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    from enose_chem.training import run_training

    result = run_training(spec, selected_seed)
    record = create_run_record(spec, selected_seed, [config, *result.inputs])
    record.metrics = result.metrics
    record.outputs = result.outputs
    record.outputs["run_record"] = str(output)
    record.completed_at = datetime.now(UTC)
    output.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    typer.echo(output)


@app.command("analyze")
def analyze(config: Annotated[Path, typer.Option("--config")]) -> None:
    from enose_chem.analysis import analyze_config

    typer.echo(analyze_config(config))


@app.command("reproduce")
def reproduce(suite: Annotated[str, typer.Option("--suite")]) -> None:
    if suite not in {
        "smoke",
        "main",
        "appendix",
        "regression",
        "robustness",
        "sensor_embedding_rsa",
        "matched_coverage_10seed",
    }:
        raise typer.BadParameter(
            "suite must be smoke, main, appendix, regression, robustness, "
            "sensor_embedding_rsa, or matched_coverage_10seed"
        )
    command = [
        "snakemake",
        "--snakefile",
        "workflow/Snakefile",
        "--config",
        f"suite={suite}",
    ]
    raise typer.Exit(subprocess.run(command, check=False).returncode)


if __name__ == "__main__":
    app()
