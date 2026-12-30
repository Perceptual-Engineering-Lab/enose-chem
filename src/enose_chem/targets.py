"""Deterministic target construction primitives shared by all modalities."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from enose_chem.schemas import TargetSpec


def normalize_rows(values: np.ndarray, method: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("target matrix must have shape [classes, features]")
    if method == "none":
        return array.copy()
    if method == "standard":
        scale = array.std(axis=0)
        scale[scale == 0] = 1.0
        return (array - array.mean(axis=0)) / scale
    if method == "l1_total_area":
        denom = np.abs(array).sum(axis=1, keepdims=True)
    elif method == "l2":
        denom = np.linalg.norm(array, axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown normalization: {method}")
    denom[denom == 0] = 1.0
    return array / denom


def fit_train_standardizer(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_array = np.asarray(train, dtype=np.float64)
    mean = train_array.mean(axis=0)
    scale = train_array.std(axis=0)
    scale[scale == 0] = 1.0
    return mean, scale


def apply_standardizer(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.float64) - mean) / scale


def align_labels(
    frame: pd.DataFrame, labels: Sequence[str], label_column: str = "label"
) -> pd.DataFrame:
    if frame[label_column].duplicated().any():
        raise ValueError("target labels must be unique")
    indexed = frame.set_index(label_column)
    missing = sorted(set(labels) - set(indexed.index.astype(str)))
    extra = sorted(set(indexed.index.astype(str)) - set(labels))
    if missing:
        raise ValueError(f"target is missing labels: {missing}")
    if extra:
        raise ValueError(f"target contains unexpected labels: {extra}")
    return indexed.loc[list(labels)].reset_index()


def fuse_targets(*arrays: np.ndarray) -> np.ndarray:
    if len(arrays) < 2:
        raise ValueError("fusion requires at least two target arrays")
    matrices = [np.asarray(array) for array in arrays]
    if any(matrix.ndim != 2 for matrix in matrices):
        raise ValueError("all fusion inputs must be matrices")
    if len({matrix.shape[0] for matrix in matrices}) != 1:
        raise ValueError("fusion inputs must have identical label counts")
    return np.concatenate(matrices, axis=1)


def select_gcms_spectra(records: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Select one acquisition group per compound using a declared priority."""
    priorities = {
        "acquisition_agnostic_gcms": ["ei", "generic_gcms", "ci"],
        "ei_only_gcms": ["ei"],
        "ei_priority_gcms": ["ei", "generic_gcms"],
        "gcms_with_ci_fallback": ["ei", "generic_gcms", "ci"],
    }
    if strategy not in priorities:
        raise ValueError(f"unsupported GC-MS selection strategy: {strategy}")
    required = {"compound_id", "acquisition", "spectrum_id"}
    if missing := required - set(records.columns):
        raise ValueError(f"missing selection columns: {sorted(missing)}")
    if strategy == "acquisition_agnostic_gcms":
        return records.sort_values(["compound_id", "spectrum_id"], kind="stable").copy()
    selected: list[pd.DataFrame] = []
    for _, group in records.groupby("compound_id", sort=True):
        for acquisition in priorities[strategy]:
            candidates = group[group["acquisition"] == acquisition]
            if not candidates.empty:
                selected.append(candidates.sort_values("spectrum_id", kind="stable"))
                break
    if not selected:
        return records.iloc[0:0].copy()
    return pd.concat(selected, ignore_index=True)


def select_nmr_spectra(records: pd.DataFrame, minimum_peaks: int = 3) -> pd.DataFrame:
    required = {"compound_id", "nucleus", "peak_count", "spectrum_id"}
    if missing := required - set(records.columns):
        raise ValueError(f"missing selection columns: {sorted(missing)}")
    eligible = records[(records["nucleus"] == "1H") & (records["peak_count"] >= minimum_peaks)]
    ordered = eligible.sort_values(
        ["compound_id", "peak_count", "spectrum_id"], ascending=[True, False, True], kind="stable"
    )
    return ordered.drop_duplicates("compound_id", keep="first").reset_index(drop=True)


def random_class_vectors(labels: Sequence[str], dimension: int, seed: int) -> np.ndarray:
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    generator = np.random.default_rng(seed)
    return generator.standard_normal((len(labels), dimension))


def shuffle_chemistry(values: np.ndarray, seed: int) -> np.ndarray:
    matrix = np.asarray(values)
    return matrix[np.random.default_rng(seed).permutation(matrix.shape[0])].copy()


def pool_compound_vectors(
    links: pd.DataFrame, compound_vectors: pd.DataFrame, feature_columns: Iterable[str]
) -> pd.DataFrame:
    columns = list(feature_columns)
    joined = links.merge(
        compound_vectors[["compound_id", *columns]], on="compound_id", validate="m:1"
    )
    return joined.groupby("label", sort=True)[columns].mean().reset_index()


def build_target(spec: TargetSpec) -> Path:
    """Build a canonical label-aligned target table from a declarative specification."""
    if spec.input_path is None:
        raise ValueError("target configuration requires input_path as its output path")
    source_value = spec.selection.get("source_path")
    if spec.modality == "fusion":
        component_paths = [Path(path) for path in spec.selection.get("component_paths", [])]
        if len(component_paths) != len(spec.components):
            raise ValueError("fusion requires one component_path for every component")
        frames = [pd.read_csv(path) for path in component_paths]
        labels = frames[0]["label"].astype(str).tolist()
        aligned = [align_labels(frame, labels) for frame in frames]
        values = fuse_targets(*(frame.drop(columns="label").to_numpy() for frame in aligned))
        result = pd.DataFrame(
            values, columns=[f"feature_{index}" for index in range(values.shape[1])]
        )
        result.insert(0, "label", labels)
    elif spec.identifier == "random_class_vector_control":
        if source_value is None:
            raise ValueError("random controls require selection.source_path with a label column")
        labels = pd.read_csv(source_value)["label"].astype(str).tolist()
        dimension = int(spec.output_dim or spec.selection.get("dimension", 128))
        values = random_class_vectors(labels, dimension, int(spec.selection.get("seed", 42)))
        result = pd.DataFrame(values, columns=[f"feature_{index}" for index in range(dimension)])
        result.insert(0, "label", labels)
    elif spec.identifier in {"shuffled_chemistry_control", "learned_class_vector_control"}:
        if source_value is None:
            raise ValueError("class controls require selection.source_path with a label column")
        source = pd.read_csv(source_value)
        labels = source["label"].astype(str).tolist()
        if spec.identifier == "learned_class_vector_control":
            values = np.arange(len(labels), dtype=float).reshape(-1, 1)
        else:
            values = shuffle_chemistry(
                source.drop(columns="label").to_numpy(dtype=float),
                int(spec.selection.get("seed", 42)),
            )
        result = pd.DataFrame(
            values, columns=[f"feature_{index}" for index in range(values.shape[1])]
        )
        result.insert(0, "label", labels)
    else:
        if source_value is None:
            raise ValueError("target configuration requires selection.source_path")
        source = pd.read_csv(source_value)
        selected = source
        if spec.identifier in {
            "acquisition_agnostic_gcms",
            "ei_only_gcms",
            "ei_priority_gcms",
            "gcms_with_ci_fallback",
        }:
            selected = select_gcms_spectra(source, spec.identifier)
        elif spec.identifier in {
            "quality_filtered_1h_nmr",
            "total_area_1h_nmr",
            "rose_1h_nmr",
        } and {"nucleus", "peak_count"}.issubset(source.columns):
            selected = select_nmr_spectra(source, int(spec.selection.get("minimum_peaks", 3)))
        if "label" not in selected:
            raise ValueError("source table requires a label column")
        metadata = {
            "label",
            "compound_id",
            "spectrum_id",
            "acquisition",
            "nucleus",
            "peak_count",
        }
        feature_columns = [
            column
            for column in selected.columns
            if column not in metadata and pd.api.types.is_numeric_dtype(selected[column])
        ]
        if not feature_columns:
            raise ValueError("source table has no numeric feature columns")
        result = selected.groupby("label", sort=True)[feature_columns].mean().reset_index()
        audit_value = spec.selection.get("audit_path")
        if audit_value:
            audit_path = Path(audit_value)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            selected.to_csv(audit_path, index=False)
    feature_values = normalize_rows(result.drop(columns="label").to_numpy(), spec.normalization)
    result.loc[:, result.columns != "label"] = feature_values
    spec.input_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(spec.input_path, index=False)
    return spec.input_path
