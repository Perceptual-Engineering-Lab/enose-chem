from pathlib import Path

import pytest
from pydantic import ValidationError

from enose_chem.config import load_experiment
from enose_chem.schemas import ExperimentSpec, RunRecord, TargetSpec


def test_rejects_ambiguous_identifiers() -> None:
    for identifier in ("raw", "gcms_raw_target", "mode1", "study_mode3_target"):
        with pytest.raises(ValidationError):
            TargetSpec(identifier=identifier, modality="gcms")


def test_fusion_requires_components() -> None:
    with pytest.raises(ValidationError):
        TargetSpec(identifier="combined_spectra", modality="fusion", components=["gcms"])


def test_principal_config_contract() -> None:
    spec = load_experiment(Path("configs/experiments/ei_priority_gcms.yaml"))
    assert spec.window == 100
    assert spec.differencing_period == 25
    assert spec.learning_rate == 3e-4
    assert spec.batch_size == 32
    assert spec.epochs == 90
    assert spec.seeds == [1, 7, 21, 42, 63, 84, 100, 126, 168, 210]


def test_run_record_requires_complete_provenance() -> None:
    with pytest.raises(ValidationError):
        RunRecord(run_id="x", experiment_identifier="sensor_only", seed=1)


def test_all_experiment_configs_validate() -> None:
    for path in Path("configs/experiments").glob("*.yaml"):
        spec = load_experiment(path)
        assert isinstance(spec, ExperimentSpec)
