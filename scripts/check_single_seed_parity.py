#!/usr/bin/env python
"""Compare one SmellNet results.jsonl against expected single-seed metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ("acc@1", "acc@5", "f1_macro")


def last_jsonl_record(path: Path) -> dict:
    record: dict | None = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
    if record is None:
        raise ValueError(f"empty results file: {path}")
    return record


def metric_values(record: dict) -> dict[str, float]:
    results = record.get("results", {}) or record.get("metrics", {}) or {}
    return {metric: float(results[metric]) for metric in METRICS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed-jsonl", type=Path, required=True)
    parser.add_argument("--expected-jsonl", type=Path)
    parser.add_argument("--expected-acc1", type=float)
    parser.add_argument("--expected-acc5", type=float)
    parser.add_argument("--expected-f1-macro", type=float)
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args()

    observed = metric_values(last_jsonl_record(args.observed_jsonl))
    if args.expected_jsonl is not None:
        expected = metric_values(last_jsonl_record(args.expected_jsonl))
    else:
        supplied = {
            "acc@1": args.expected_acc1,
            "acc@5": args.expected_acc5,
            "f1_macro": args.expected_f1_macro,
        }
        missing = [metric for metric, value in supplied.items() if value is None]
        if missing:
            raise SystemExit(
                "provide --expected-jsonl or all explicit metrics: "
                + ", ".join(missing)
            )
        expected = {metric: float(value) for metric, value in supplied.items() if value is not None}

    failures = []
    for metric in METRICS:
        delta = observed[metric] - expected[metric]
        print(
            f"{metric}: observed={observed[metric]:.6f} "
            f"expected={expected[metric]:.6f} delta={delta:+.6f}"
        )
        if abs(delta) > args.tolerance:
            failures.append(metric)

    if failures:
        raise SystemExit("single-seed parity check failed for: " + ", ".join(failures))
    print("Single-seed parity check passed.")


if __name__ == "__main__":
    main()
