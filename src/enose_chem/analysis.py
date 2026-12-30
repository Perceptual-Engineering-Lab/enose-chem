"""Configuration-driven result analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from enose_chem.config import load_yaml
from enose_chem.statistics import paired_statistics


def analyze_config(path: Path) -> Path:
    config = load_yaml(path)
    frame = pd.read_csv(config["input"])
    keys = config.get("pair_keys", ["seed"])
    metric = config.get("metric", "accuracy_top1")
    pivot = frame.pivot(index=keys, columns="experiment_identifier", values=metric)
    reference = config["reference"]
    output: dict[str, object] = {"metric": metric, "reference": reference, "comparisons": {}}
    for candidate in config["candidates"]:
        paired = pivot[[reference, candidate]].dropna()
        output["comparisons"][candidate] = paired_statistics(
            paired[reference].to_numpy(), paired[candidate].to_numpy()
        )
    output_path = Path(config.get("output", "results/canonical/paired_statistics.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output_path
