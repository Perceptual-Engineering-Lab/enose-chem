import numpy as np
import pytest

from enose_chem.statistics import paired_statistics


def test_paired_statistics_preserves_pairing() -> None:
    result = paired_statistics(np.array([1.0, 2.0, 4.0]), np.array([2.0, 2.0, 5.0]))
    assert result["n"] == 3
    assert result["positive"] == 2
    assert result["mean_delta"] == pytest.approx(2 / 3)
