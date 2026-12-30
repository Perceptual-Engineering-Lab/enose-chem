#!/usr/bin/env python
"""Launch SmellNet paper reproduction with the exact historical runtime."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

PAPER_COMMAND_ENV = "ENOSE_CHEM_PAPER_COMMAND"
PAPER_PYTHON_ENV = "ENOSE_CHEM_PAPER_PYTHON"
EXPECTED = {
    "python": "3.14.7",
    "torch": "2.14.0+cu130",
    "cuda": "13.0",
    "cudnn": "92400",
    "numpy": "2.5.3",
    "pandas": "3.0.6",
    "sklearn": "1.9.1",
    "cuda_available": "True",
}


def candidate_command(runtime_command: str | None, explicit_python: str | None) -> list[str]:
    if runtime_command:
        return shlex.split(runtime_command)
    env_command = os.environ.get(PAPER_COMMAND_ENV)
    if env_command:
        return shlex.split(env_command)
    python = candidate_python(explicit_python)
    return [str(python)]


def candidate_python(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    env_value = os.environ.get(PAPER_PYTHON_ENV)
    if env_value:
        return Path(env_value)
    raise SystemExit(
        "No exact paper runtime was provided.\n"
        f"Set {PAPER_PYTHON_ENV}, pass --paper-python, or use "
        f"{PAPER_COMMAND_ENV}/--runtime-command for a container command."
    )


def runtime_info(command: list[str]) -> dict[str, str]:
    probe = """
import json
import sys
import numpy
import pandas
import sklearn
import torch
print(json.dumps({
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": str(torch.version.cuda),
    "cudnn": str(torch.backends.cudnn.version()),
    "numpy": numpy.__version__,
    "pandas": pandas.__version__,
    "sklearn": sklearn.__version__,
    "cuda_available": str(torch.cuda.is_available()),
}, sort_keys=True))
"""
    completed = subprocess.run(
        [*command, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def check_runtime(command: list[str]) -> dict[str, str]:
    if len(command) == 1 and not Path(command[0]).is_file():
        raise SystemExit(
            f"paper Python not found: {command[0]}\n"
            f"Set {PAPER_PYTHON_ENV}, pass --paper-python, or use "
            f"{PAPER_COMMAND_ENV}/--runtime-command for a container command."
        )
    try:
        info = runtime_info(command)
    except FileNotFoundError as error:
        raise SystemExit(f"paper runtime command failed: {error}") from error
    mismatches = [
        f"{key}: expected {expected}, observed {info.get(key)}"
        for key, expected in EXPECTED.items()
        if info.get(key) != expected
    ]
    if mismatches:
        raise SystemExit(
            f"{' '.join(command)} is not the historical paper runtime:\n"
            + "\n".join(f"- {item}" for item in mismatches)
        )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper-python",
        help=f"Exact paper Python interpreter. Defaults to {PAPER_PYTHON_ENV} when set.",
    )
    parser.add_argument(
        "--runtime-command",
        help=(
            "Command prefix that behaves like the exact paper Python, for example "
            "'apptainer exec --nv smellnet-paper.sif python'. Defaults to "
            f"{PAPER_COMMAND_ENV} when set."
        ),
    )
    parser.add_argument(
        "--print-runtime",
        action="store_true",
        help="Print the selected runtime and exit without launching training.",
    )
    args, forwarded = parser.parse_known_args()

    repo_root = Path(__file__).resolve().parents[1]
    command_prefix = candidate_command(args.runtime_command, args.paper_python)
    info = check_runtime(command_prefix)
    print("paper runtime:", json.dumps(info, sort_keys=True), flush=True)
    if args.print_runtime:
        return

    command = [
        *command_prefix,
        str(repo_root / "scripts/run_smellnet_paper_compat.py"),
        "--repo-root",
        str(repo_root),
        "--require-paper-runtime",
        *forwarded,
    ]
    raise SystemExit(subprocess.run(command, cwd=repo_root).returncode)


if __name__ == "__main__":
    main()
