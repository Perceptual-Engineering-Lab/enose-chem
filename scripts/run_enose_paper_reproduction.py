#!/usr/bin/env python
"""Run the legacy independent SmellNet-style reproduction implementation.

The canonical paper reproduction path is now `scripts/run_smellnet_paper_compat.py`,
which calls the vendored original SmellNet runner under `third_party/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from enose_chem.smellnet_paper import DEFAULT_SEEDS, run_paper_experiment, write_summary

DEFAULT_EXPERIMENTS = [
    "quality_filtered_1h_nmr",
    "total_area_1h_nmr",
    "ei_priority_gcms_total_area_1h_nmr",
]


def _config_path(experiment: str) -> Path:
    path = Path("configs") / "experiments" / f"{experiment}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"missing experiment config: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="+", default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/runs/enose_paper_reproduction")
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print("python:", sys.version.split()[0], flush=True)
    try:
        import torch

        print(
            "torch:",
            json.dumps(
                {
                    "torch": torch.__version__,
                    "cuda": str(torch.version.cuda),
                    "cudnn": str(torch.backends.cudnn.version()),
                    "cuda_available": torch.cuda.is_available(),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    except Exception as error:
        print(f"torch: unavailable ({error!r})", flush=True)

    for experiment in args.experiments:
        config_path = _config_path(experiment)
        for seed in args.seeds:
            row = run_paper_experiment(
                config_path,
                seed=seed,
                output_dir=args.output_dir,
                epochs=args.epochs,
                quiet=args.quiet,
            )
            rows.append(row)
            write_summary(args.output_dir, rows)
            print(
                f"{row.experiment} seed={row.seed} acc@1={row.acc1:.2f} "
                f"acc@5={row.acc5:.2f} f1={row.f1_macro:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
