from pathlib import Path

from enose_chem.config import load_experiment
from enose_chem.smellnet_paper import _resolve_sensor_split, _target_paths_for_experiment


def test_paper_reproduction_target_paths_are_explicit() -> None:
    expected = {
        "quality_filtered_1h_nmr": (
            "data/processed/targets/quality_filtered_1h_nmr.csv",
            [],
        ),
        "total_area_1h_nmr": (
            "data/processed/targets/total_area_1h_nmr.csv",
            [],
        ),
        "ei_priority_gcms_total_area_1h_nmr": (
            "data/processed/targets/ei_priority_gcms.csv",
            ["data/processed/targets/total_area_1h_nmr.csv"],
        ),
    }

    root = Path(__file__).resolve().parents[1]
    for experiment, (primary_suffix, aux_suffixes) in expected.items():
        spec = load_experiment(root / "configs" / "experiments" / f"{experiment}.yaml")
        primary, aux_paths = _target_paths_for_experiment(spec)
        assert primary == root / primary_suffix
        assert aux_paths == [root / suffix for suffix in aux_suffixes]


def test_paper_reproduction_accepts_staged_base_data_layout(tmp_path: Path) -> None:
    root = tmp_path / "sensor"
    (root / "base_data" / "training").mkdir(parents=True)
    (root / "base_data" / "testing").mkdir(parents=True)

    assert _resolve_sensor_split(root, "training") == root / "base_data" / "training"
    assert _resolve_sensor_split(root, "testing") == root / "base_data" / "testing"
