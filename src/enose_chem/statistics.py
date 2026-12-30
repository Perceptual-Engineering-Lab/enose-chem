"""Paired reporting statistics with explicit sample alignment."""

from __future__ import annotations

import numpy as np
from scipy import stats


def paired_statistics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float | int]:
    left = np.asarray(reference, dtype=float)
    right = np.asarray(candidate, dtype=float)
    if left.shape != right.shape or left.ndim != 1 or left.size < 2:
        raise ValueError(
            "paired samples must be equal-length vectors with at least two observations"
        )
    delta = right - left
    test = stats.ttest_rel(right, left)
    effect = float(delta.mean() / delta.std(ddof=1)) if delta.std(ddof=1) else 0.0
    return {
        "n": int(left.size),
        "mean_delta": float(delta.mean()),
        "positive": int((delta > 0).sum()),
        "paired_t": float(test.statistic),
        "p_value": float(test.pvalue),
        "paired_effect_size": effect,
    }
