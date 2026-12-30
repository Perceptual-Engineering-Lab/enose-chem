"""Configuration loading with recursive environment and path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from enose_chem.schemas import ExperimentSpec, TargetSpec

ModelT = TypeVar("ModelT", bound=BaseModel)


def _expand(value: Any, base: Path) -> Any:
    if isinstance(value, dict):
        return {key: _expand(item, base) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item, base) for item in value]
    if isinstance(value, str):
        return os.path.expandvars(value.replace("${CONFIG_DIR}", str(base)))
    return value


def load_yaml(path: Path | str) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be a mapping: {config_path}")
    return _expand(value, config_path.parent)


def load_model(path: Path | str, model: type[ModelT]) -> ModelT:
    return model.model_validate(load_yaml(path))


def load_target(path: Path | str) -> TargetSpec:
    return load_model(path, TargetSpec)


def load_experiment(path: Path | str) -> ExperimentSpec:
    return load_model(path, ExperimentSpec)
