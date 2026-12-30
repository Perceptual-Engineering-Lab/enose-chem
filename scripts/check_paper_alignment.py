#!/usr/bin/env python
"""Check generated paper summaries against expected rounded metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

EXPECTED_CORE = {
    "quality_filtered_1h_nmr": (57.21, 84.60, 54.69),
    "total_area_1h_nmr": (55.04, 82.75, 52.52),
    "ei_priority_gcms_total_area_1h_nmr": (58.55, 85.88, 57.13),
}
EXPECTED_MATCHED = {
    "full_acq_aware_gcms": (57.93, 86.31, 56.24),
    "matched_gcms_443": (54.56, 83.51, 52.16),
    "quality_filtered_binned_1h_nmr_443": (57.21, 84.60, 54.69),
    "matched_gcms_443_plus_1h_nmr_443": (55.12, 83.39, 52.75),
}


def close(actual: float, expected: float, tolerance: float) -> bool:
    return abs(round(actual, 2) - expected) <= tolerance


def check_values(
    *,
    label: str,
    actual: tuple[float, float, float],
    expected: tuple[float, float, float],
    tolerance: float,
) -> list[str]:
    failures = []
    for metric, actual_value, expected_value in zip(
        ("Acc@1", "Acc@5", "macro F1"), actual, expected, strict=True
    ):
        if not close(actual_value, expected_value, tolerance):
            failures.append(
                f"{label} {metric}: observed {actual_value:.4f}, expected {expected_value:.2f}"
            )
    return failures


def check_core(path: Path, tolerance: float) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = {row["experiment"]: row for row in payload.get("summary", [])}
    failures = []
    for experiment, expected in EXPECTED_CORE.items():
        row = rows.get(experiment)
        if row is None:
            failures.append(f"missing core experiment: {experiment}")
            continue
        if int(row.get("n", 0)) != 10:
            failures.append(f"{experiment} n={row.get('n')}, expected 10")
        actual = (row["acc@1_mean"], row["acc@5_mean"], row["f1_macro_mean"])
        failures.extend(
            check_values(
                label=experiment, actual=actual, expected=expected, tolerance=tolerance
            )
        )
    return failures


def check_matched(path: Path, tolerance: float) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["condition"]: row for row in csv.DictReader(handle)}
    failures = []
    for condition, expected in EXPECTED_MATCHED.items():
        row = rows.get(condition)
        if row is None:
            failures.append(f"missing matched condition: {condition}")
            continue
        if int(row.get("n", 0)) != 10:
            failures.append(f"{condition} n={row.get('n')}, expected 10")
        actual = (
            float(row["acc1_mean"]),
            float(row["acc5_mean"]),
            float(row["macro_f1_mean"]),
        )
        failures.extend(
            check_values(label=condition, actual=actual, expected=expected, tolerance=tolerance)
        )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-summary-json", type=Path)
    parser.add_argument("--matched-summary-csv", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args()

    if args.core_summary_json is None and args.matched_summary_csv is None:
        raise SystemExit("provide --core-summary-json and/or --matched-summary-csv")

    failures = []
    if args.core_summary_json is not None:
        failures.extend(check_core(args.core_summary_json, args.tolerance))
    if args.matched_summary_csv is not None:
        failures.extend(check_matched(args.matched_summary_csv, args.tolerance))

    if failures:
        raise SystemExit("\n".join(failures))
    print("Paper summary alignment checks passed.")


if __name__ == "__main__":
    main()
