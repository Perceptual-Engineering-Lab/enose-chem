"""Validated public configuration and provenance models."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CANONICAL_TARGETS = {
    "sensor_only",
    "acquisition_agnostic_gcms",
    "ei_only_gcms",
    "ei_priority_gcms",
    "gcms_with_ci_fallback",
    "scent_gcms",
    "unfiltered_binned_1h_nmr",
    "quality_filtered_1h_nmr",
    "total_area_1h_nmr",
    "rose_1h_nmr",
    "source_matched_binned_1h_nmr",
    "source_matched_rose_1h_nmr",
    "ei_priority_gcms_source_matched_binned_1h_nmr",
    "ei_priority_gcms_source_matched_rose_1h_nmr",
    "matched_443_ei_priority_gcms",
    "matched_443_ei_priority_gcms_source_matched_binned_1h_nmr",
    "random_class_vector_control",
    "shuffled_chemistry_control",
    "learned_class_vector_control",
    "random_class_vector_control_realization_0",
    "random_class_vector_control_realization_1",
    "random_class_vector_control_realization_2",
    "random_class_vector_control_realization_3",
    "random_class_vector_control_realization_4",
    "shuffled_chemistry_control_realization_0",
    "shuffled_chemistry_control_realization_1",
    "shuffled_chemistry_control_realization_2",
    "shuffled_chemistry_control_realization_3",
    "shuffled_chemistry_control_realization_4",
    "experimental_lcms_rt_tic_mapped_31",
    "gcms_tic",
    "gcms_volatility",
}
AMBIGUOUS_IDENTIFIER = re.compile(r"(?:^|_)(?:raw|mode[123])(?:_|$)", re.IGNORECASE)
IDENTIFIER = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


def validate_identifier(value: str) -> str:
    """Reject aliases and underspecified identifiers at every config boundary."""
    if AMBIGUOUS_IDENTIFIER.search(value):
        raise ValueError(f"ambiguous experiment identifier: {value!r}")
    if not IDENTIFIER.fullmatch(value):
        raise ValueError("identifier must be lower snake_case")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class TargetSpec(StrictModel):
    identifier: str
    modality: Literal["sensor", "gcms", "nmr", "lcms", "control", "fusion"]
    source: str | None = None
    input_path: Path | None = None
    selection: dict[str, Any] = Field(default_factory=dict)
    normalization: Literal["none", "standard", "l1_total_area", "l2"] = "standard"
    components: list[str] = Field(default_factory=list)
    output_dim: int | None = Field(default=None, gt=0)

    _identifier = field_validator("identifier")(validate_identifier)

    @model_validator(mode="after")
    def validate_target(self) -> TargetSpec:
        if self.modality == "fusion" and len(self.components) < 2:
            raise ValueError("fusion targets require at least two components")
        if self.identifier == "sensor_only" and self.modality != "sensor":
            raise ValueError("sensor_only must use the sensor modality")
        return self


class ResourceSpec(StrictModel):
    cpus: int = Field(default=4, ge=1)
    memory_mb: int = Field(default=16000, ge=512)
    gpus: int = Field(default=0, ge=0)
    runtime_minutes: int = Field(default=60, ge=1)


class ExperimentSpec(StrictModel):
    identifier: str
    target: TargetSpec
    model: Literal["scentformer", "transformer", "mlp", "cnn", "lstm"] = "scentformer"
    window: int = Field(default=100, gt=0)
    differencing_period: int = Field(default=25, ge=0)
    learning_rate: float = Field(default=3e-4, gt=0)
    batch_size: int = Field(default=32, gt=0)
    epochs: int = Field(default=90, gt=0)
    seeds: list[int] = Field(default_factory=lambda: [1, 7, 21, 42, 63, 84, 100, 126, 168, 210])
    sensor_data: Path = Path("data/processed/sensor")
    output_dir: Path = Path("results/runs")
    resources: ResourceSpec = Field(default_factory=ResourceSpec)
    held_out_recording: int | None = None
    data_fraction: float = Field(default=1.0, gt=0, le=1)

    _identifier = field_validator("identifier")(validate_identifier)

    @field_validator("seeds")
    @classmethod
    def unique_seeds(cls, value: list[int]) -> list[int]:
        if not value or len(value) != len(set(value)) or any(seed < 0 for seed in value):
            raise ValueError("seeds must be a non-empty unique list of non-negative integers")
        return value


class RunRecord(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    run_id: str
    experiment_identifier: str
    resolved_configuration: dict[str, Any]
    seed: int = Field(ge=0)
    git_revision: str
    environment: dict[str, str]
    input_hashes: dict[str, str]
    hardware: dict[str, Any]
    metrics: dict[str, float] = Field(default_factory=dict)
    outputs: dict[str, str] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None

    _experiment_identifier = field_validator("experiment_identifier")(validate_identifier)
