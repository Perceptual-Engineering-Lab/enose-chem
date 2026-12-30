"""Run provenance capture."""

from __future__ import annotations

import platform
import socket
import subprocess
from pathlib import Path

from enose_chem.hashing import sha256_file
from enose_chem.schemas import ExperimentSpec, RunRecord


def git_revision(root: Path | None = None) -> str:
    root = root or Path.cwd()
    process = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=False, capture_output=True, text=True
    )
    return process.stdout.strip() if process.returncode == 0 else "uncommitted"


def create_run_record(
    spec: ExperimentSpec, seed: int, inputs: list[Path], root: Path | None = None
) -> RunRecord:
    run_id = f"{spec.identifier}-seed-{seed}"
    return RunRecord(
        run_id=run_id,
        experiment_identifier=spec.identifier,
        resolved_configuration=spec.model_dump(mode="json"),
        seed=seed,
        git_revision=git_revision(root),
        environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        input_hashes={str(path): sha256_file(path) for path in inputs if path.is_file()},
        hardware={"hostname": socket.gethostname(), "machine": platform.machine()},
    )
