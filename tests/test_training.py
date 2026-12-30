from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from enose_chem.schemas import ExperimentSpec, TargetSpec
from enose_chem.training import run_training


def _write_tiny_sensor_dataset(path: Path) -> None:
    path.mkdir(parents=True)
    labels = np.array(["apple", "banana", "pear"])
    time = np.arange(6, dtype=np.float32).reshape(1, 6, 1)
    x_train = np.concatenate(
        [
            np.full((2, 6, 3), 0.1, dtype=np.float32) + time,
            np.full((2, 6, 3), 1.0, dtype=np.float32) + time,
            np.full((2, 6, 3), 2.0, dtype=np.float32) + time,
        ],
        axis=0,
    )
    y_train = np.repeat(labels, 2)
    x_test = np.concatenate(
        [
            np.full((1, 6, 3), 0.2, dtype=np.float32) + time,
            np.full((1, 6, 3), 1.1, dtype=np.float32) + time,
            np.full((1, 6, 3), 2.1, dtype=np.float32) + time,
        ],
        axis=0,
    )
    np.savez(path / "dataset.npz", X_train=x_train, y_train=y_train, X_test=x_test, y_test=labels)


def _write_tiny_sensor_dataset_with_recordings(path: Path) -> None:
    path.mkdir(parents=True)
    labels = np.array(["apple", "banana", "pear"])
    time = np.arange(6, dtype=np.float32).reshape(1, 6, 1)
    x_train = np.concatenate(
        [
            np.full((2, 6, 3), 0.1, dtype=np.float32) + time,
            np.full((2, 6, 3), 1.0, dtype=np.float32) + time,
            np.full((2, 6, 3), 2.0, dtype=np.float32) + time,
        ],
        axis=0,
    )
    y_train = np.repeat(labels, 2)
    x_test = np.concatenate(
        [
            np.full((1, 6, 3), 0.2, dtype=np.float32) + time,
            np.full((1, 6, 3), 1.1, dtype=np.float32) + time,
            np.full((1, 6, 3), 2.1, dtype=np.float32) + time,
        ],
        axis=0,
    )
    np.savez(
        path / "dataset.npz",
        X_train=x_train,
        y_train=y_train,
        X_test=x_test,
        y_test=labels,
        recording_train=np.array([1, 2, 1, 2, 1, 2]),
        recording_test=np.array([1, 2, 1]),
    )

    base_training = path / "base_data" / "training" / "apple"
    base_testing = path / "base_data" / "testing" / "apple"
    base_training.mkdir(parents=True)
    base_testing.mkdir(parents=True)
    pd.DataFrame(np.ones((6, 3)), columns=["a", "b", "c"]).to_csv(
        base_training / "apple_1.csv", index=False
    )
    pd.DataFrame(np.ones((6, 3)), columns=["a", "b", "c"]).to_csv(
        base_testing / "apple_2.csv", index=False
    )


def test_target_supervised_training_uses_retrieval_checkpoint(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    sensor_dir = tmp_path / "sensor"
    _write_tiny_sensor_dataset(sensor_dir)
    target_path = tmp_path / "targets.csv"
    pd.DataFrame(
        {
            "label": ["apple", "banana", "pear"],
            "feature_0": [1.0, 0.0, 0.0],
            "feature_1": [0.0, 1.0, 0.0],
            "feature_2": [0.0, 0.0, 1.0],
        }
    ).to_csv(target_path, index=False)
    spec = ExperimentSpec(
        identifier="ei_priority_gcms",
        target=TargetSpec(
            identifier="ei_priority_gcms",
            modality="gcms",
            input_path=target_path,
            normalization="none",
        ),
        window=3,
        differencing_period=0,
        epochs=1,
        batch_size=2,
        seeds=[0],
        sensor_data=sensor_dir,
        output_dir=tmp_path / "runs",
    )

    result = run_training(spec, seed=0)

    assert result.metrics["acc@1"] == pytest.approx(result.metrics["accuracy_top1"] * 100.0)
    checkpoint = Path(result.outputs["checkpoint"])
    assert checkpoint.is_file()

    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["evaluation"] == "target_bank_cosine_retrieval"
    assert payload["contrastive_temperature"] == 0.07
    assert "target_encoder" in payload


def test_recording_holdout_prefers_archived_npz_when_base_data_exists(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    sensor_dir = tmp_path / "sensor"
    _write_tiny_sensor_dataset_with_recordings(sensor_dir)
    target_path = tmp_path / "targets.csv"
    pd.DataFrame(
        {
            "label": ["apple", "banana", "pear"],
            "feature_0": [1.0, 0.0, 0.0],
            "feature_1": [0.0, 1.0, 0.0],
            "feature_2": [0.0, 0.0, 1.0],
        }
    ).to_csv(target_path, index=False)
    spec = ExperimentSpec(
        identifier="recording_holdout_ei_priority_gcms_fold_1",
        target=TargetSpec(
            identifier="ei_priority_gcms",
            modality="gcms",
            input_path=target_path,
            normalization="none",
        ),
        window=3,
        differencing_period=0,
        epochs=1,
        batch_size=2,
        seeds=[0],
        sensor_data=sensor_dir,
        output_dir=tmp_path / "runs",
        held_out_recording=2,
    )

    result = run_training(spec, seed=0)

    assert Path(result.outputs["checkpoint"]).is_file()
