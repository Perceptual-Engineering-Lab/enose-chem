import numpy as np
import pandas as pd
import pytest

from enose_chem.schemas import TargetSpec
from enose_chem.targets import (
    align_labels,
    apply_standardizer,
    build_target,
    fit_train_standardizer,
    fuse_targets,
    normalize_rows,
    random_class_vectors,
    select_gcms_spectra,
    select_nmr_spectra,
    shuffle_chemistry,
)


def test_total_area_normalization_handles_zero_rows() -> None:
    values = np.array([[1.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    result = normalize_rows(values, "l1_total_area")
    np.testing.assert_allclose(result[0].sum(), 1.0)
    np.testing.assert_allclose(result[1], 0.0)


def test_label_alignment_is_strict_and_ordered() -> None:
    frame = pd.DataFrame({"label": ["pear", "apple"], "f0": [2.0, 1.0]})
    result = align_labels(frame, ["apple", "pear"])
    assert result["label"].tolist() == ["apple", "pear"]
    with pytest.raises(ValueError, match="missing labels"):
        align_labels(frame.iloc[:1], ["apple", "pear"])


def test_fusion_checks_alignment_shape() -> None:
    result = fuse_targets(np.ones((2, 3)), np.zeros((2, 4)))
    assert result.shape == (2, 7)
    with pytest.raises(ValueError):
        fuse_targets(np.ones((2, 3)), np.ones((3, 4)))


def test_gcms_ei_priority_fallback() -> None:
    records = pd.DataFrame(
        {
            "compound_id": ["a", "a", "b", "b", "c"],
            "acquisition": ["ei", "ci", "generic_gcms", "ci", "ci"],
            "spectrum_id": [2, 1, 3, 4, 5],
        }
    )
    result = select_gcms_spectra(records, "ei_priority_gcms")
    assert list(zip(result.compound_id, result.acquisition, strict=True)) == [
        ("a", "ei"),
        ("b", "generic_gcms"),
    ]


def test_nmr_selection_is_quality_filtered_and_deterministic() -> None:
    records = pd.DataFrame(
        {
            "compound_id": ["a", "a", "b", "c"],
            "nucleus": ["1H", "1H", "13C", "1H"],
            "peak_count": [5, 5, 9, 2],
            "spectrum_id": ["z", "a", "b", "c"],
        }
    )
    result = select_nmr_spectra(records, minimum_peaks=3)
    assert result.spectrum_id.tolist() == ["a"]


def test_controls_are_deterministic() -> None:
    first = random_class_vectors(["a", "b", "c"], 4, seed=7)
    second = random_class_vectors(["a", "b", "c"], 4, seed=7)
    np.testing.assert_array_equal(first, second)
    values = np.arange(12).reshape(3, 4)
    np.testing.assert_array_equal(shuffle_chemistry(values, 9), shuffle_chemistry(values, 9))


def test_scaler_is_fit_on_train_only() -> None:
    train = np.array([[0.0], [2.0]])
    test = np.array([[100.0]])
    mean, scale = fit_train_standardizer(train)
    np.testing.assert_allclose(apply_standardizer(train, mean, scale), [[-1.0], [1.0]])
    np.testing.assert_allclose(apply_standardizer(test, mean, scale), [[99.0]])


def test_target_builder_records_selection_audit(tmp_path) -> None:
    source = tmp_path / "spectra.csv"
    output = tmp_path / "target.csv"
    audit = tmp_path / "audit.csv"
    pd.DataFrame(
        {
            "label": ["apple", "apple", "pear"],
            "compound_id": ["a", "a", "b"],
            "spectrum_id": [1, 2, 3],
            "acquisition": ["ei", "ci", "generic_gcms"],
            "feature_0": [2.0, 100.0, 4.0],
        }
    ).to_csv(source, index=False)
    spec = TargetSpec(
        identifier="ei_priority_gcms",
        modality="gcms",
        input_path=output,
        normalization="none",
        selection={"source_path": str(source), "audit_path": str(audit)},
    )
    assert build_target(spec) == output
    result = pd.read_csv(output)
    assert result.feature_0.tolist() == [2.0, 4.0]
    assert len(pd.read_csv(audit)) == 2
