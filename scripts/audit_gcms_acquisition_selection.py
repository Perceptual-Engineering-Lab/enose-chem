#!/usr/bin/env python3
"""Audit GC-MS acquisition/source selection coverage from SmellNet processed files."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

DEFAULT_SMELLNET_ROOT = Path(os.environ.get("ENOSE_CHEM_SMELLNET_ROOT", "SmellNet"))


def pct(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def display_path(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows found._"
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: f"{value:.2f}")
    lines = [
        "| " + " | ".join(display.columns) + " |",
        "| " + " | ".join(["---"] * len(display.columns)) + " |",
    ]
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in display.columns) + " |")
    return "\n".join(lines)


def load_mode(mode: int, gcms_root: Path, base: Path) -> pd.DataFrame:
    path = gcms_root / f"filtered_mode{mode}" / "selection_audit.csv"
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame["mode"] = mode
    frame["selection_audit_path"] = display_path(path, base)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smellnet-root", type=Path, default=DEFAULT_SMELLNET_ROOT)
    parser.add_argument("--gcms-root", type=Path)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/canonical/chemical_supervision_audits")
    )
    args = parser.parse_args()
    smellnet_root = args.smellnet_root.resolve()
    gcms_root = args.gcms_root or smellnet_root / "gcms_processed"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.concat(
        [load_mode(mode, gcms_root, smellnet_root) for mode in [1, 2, 3]],
        ignore_index=True,
    )
    if frame.empty:
        raise SystemExit("No selection_audit.csv files found for filtered modes 1-3.")

    source_counts = (
        frame.groupby(["mode", "source_group"])
        .size()
        .reset_index(name="food_compound_rows")
        .sort_values(["mode", "source_group"])
    )
    mode_totals = frame.groupby("mode").size().rename("mode_total").reset_index()
    source_counts = source_counts.merge(mode_totals, on="mode")
    source_counts["percent_of_mode"] = source_counts.apply(
        lambda row: pct(int(row["food_compound_rows"]), int(row["mode_total"])), axis=1
    )
    per_food = (
        frame.groupby(["mode", "food_name", "source_group"])
        .size()
        .reset_index(name="food_compound_rows")
        .pivot_table(
            index=["mode", "food_name"],
            columns="source_group",
            values="food_compound_rows",
            fill_value=0,
        )
        .reset_index()
    )
    source_columns = [column for column in per_food.columns if column not in {"mode", "food_name"}]
    per_food["total_food_compounds"] = per_food[source_columns].sum(axis=1)
    for column in source_columns:
        per_food[f"{column}_pct"] = per_food.apply(
            lambda row, column=column: pct(int(row[column]), int(row["total_food_compounds"])),
            axis=1,
        )
    spectra_summary = (
        frame.groupby("mode")
        .agg(
            food_compound_rows=("fdb_id", "count"),
            unique_foods=("food_name", "nunique"),
            unique_compounds=("fdb_id", "nunique"),
            median_spectra_per_food_compound=("n_spectra", "median"),
            max_spectra_per_food_compound=("n_spectra", "max"),
        )
        .reset_index()
    )
    frame.to_csv(args.out_dir / "gcms_selection_audit_rows.csv", index=False)
    source_counts.to_csv(args.out_dir / "gcms_selection_source_group_counts.csv", index=False)
    per_food.to_csv(args.out_dir / "gcms_selection_source_group_by_food.csv", index=False)
    spectra_summary.to_csv(args.out_dir / "gcms_selection_mode_summary.csv", index=False)
    lines = [
        "# GC-MS Acquisition Selection Audit",
        "",
        (
            "This audit summarizes the existing filtered GC-MS mode selection files. "
            "The available audit schema records `source_group` and `n_spectra` per "
            "food-compound row, but it does not expose a chemically explicit "
            "derivatization flag such as native/derivatized/unknown. Therefore "
            "derivatization claims should remain conservative unless the raw upstream "
            "spectra metadata are re-parsed into a dedicated derivative-status field."
        ),
        "",
        "## Mode Summary",
        "",
        markdown_table(spectra_summary),
        "",
        "## Source-Group Counts",
        "",
        markdown_table(source_counts),
        "",
        "## Interpretation",
        "",
        (
            "- Mode 2 is the main acquisition-aware GC-MS setting used in the "
            "paper-facing comparisons."
        ),
        (
            "- `source_group` captures the acquisition/source grouping currently "
            "available in the processed audit files."
        ),
        (
            "- The per-food table `gcms_selection_source_group_by_food.csv` should "
            "be used for appendix-level coverage details."
        ),
        (
            "- Because derivative status is not directly represented here, any "
            "main-text language should say acquisition/source-aware filtering "
            "rather than confirmed non-derivatized filtering."
        ),
        "",
    ]
    (args.out_dir / "gcms_acquisition_selection_audit.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"Wrote GC-MS acquisition audit under {args.out_dir}")


if __name__ == "__main__":
    main()
