#!/usr/bin/env python3
"""Prepare sensor-embedding RSA manifests used for paper runs."""

from __future__ import annotations

import argparse
from pathlib import Path

FIVE_SEEDS = [21, 42, 84, 126, 168]
TEN_SEEDS = [1, 7, 21, 42, 63, 84, 100, 126, 168, 210]
HEADER = [
    "condition",
    "experiment_config",
    "contrastive",
    "gradient",
    "window",
    "lr",
    "seed",
    "target_csv",
    "out_dir",
]
CONDITIONS = [
    (
        "sensor_only",
        "configs/experiments/sensor_only.yaml",
        "off",
        "data/processed/targets/ei_priority_gcms.csv",
    ),
    (
        "mode2",
        "configs/experiments/ei_priority_gcms.yaml",
        "on",
        "data/processed/targets/ei_priority_gcms.csv",
    ),
    (
        "random_mode2_r0",
        "configs/experiments/random_class_vector_control_realization_0.yaml",
        "on",
        "data/processed/targets/random_class_vector_control_realization_0.csv",
    ),
    (
        "shuffled_mode2_r0",
        "configs/experiments/shuffled_chemistry_control_realization_0.yaml",
        "on",
        "data/processed/targets/shuffled_chemistry_control_realization_0.csv",
    ),
]
R1_CONDITIONS = [
    (
        "random_mode2_r1",
        "configs/experiments/random_class_vector_control_realization_1.yaml",
        "on",
        "data/processed/targets/random_class_vector_control_realization_1.csv",
    ),
    (
        "shuffled_mode2_r1",
        "configs/experiments/shuffled_chemistry_control_realization_1.yaml",
        "on",
        "data/processed/targets/shuffled_chemistry_control_realization_1.csv",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("configs/manifests/sensor_embedding_rsa_runs.tsv")
    )
    parser.add_argument(
        "--seed-cohort",
        choices=["five", "ten"],
        default="five",
        help="Use 'ten' for the paper RSA expansion cohort.",
    )
    parser.add_argument(
        "--include-r1-controls",
        action="store_true",
        help="Add random_mode2_r1 and shuffled_mode2_r1 rows.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip rows whose metadata.json already exists under --out-dir.",
    )
    parser.add_argument("--gradient", type=int, default=25)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--lr", default="0.0003")
    parser.add_argument("--out-dir", default="results/sensor_embedding_rsa")
    args = parser.parse_args()

    seeds = FIVE_SEEDS if args.seed_cohort == "five" else TEN_SEEDS
    conditions = [*CONDITIONS, *(R1_CONDITIONS if args.include_r1_controls else [])]
    out_root = Path(args.out_dir)
    rows = []
    for seed in seeds:
        for condition, config, contrastive, target_csv in conditions:
            if (
                args.skip_existing
                and (out_root / f"{condition}_seed{seed}" / "metadata.json").is_file()
            ):
                continue
            rows.append(
                [
                    condition,
                    config,
                    contrastive,
                    str(args.gradient),
                    str(args.window),
                    args.lr,
                    str(seed),
                    target_csv,
                    args.out_dir,
                ]
            )

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        "\n".join("\t".join(row) for row in [HEADER, *rows]) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(rows)} rows to {args.manifest}")


if __name__ == "__main__":
    main()
