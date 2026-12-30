#!/usr/bin/env python3
"""Train an enose-chem condition and export sensor-embedding RSA artifacts.

This is the repo-native analogue of the SmellNet paper script. It uses the
compact enose-chem training backend and writes the same small artifact family
used by the paper-facing Sensor-Embedding RSA summaries.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from enose_chem.config import load_experiment
from enose_chem.schemas import ExperimentSpec
from enose_chem.targets import align_labels, normalize_rows
from enose_chem.training import _load_sensor_dataset

DEFAULT_CONFIGS = {
    "sensor_only": Path("configs/experiments/sensor_only.yaml"),
    "mode2": Path("configs/experiments/ei_priority_gcms.yaml"),
    "random_mode2_r0": Path("configs/experiments/random_class_vector_control_realization_0.yaml"),
    "shuffled_mode2_r0": Path("configs/experiments/shuffled_chemistry_control_realization_0.yaml"),
    "random_mode2_r1": Path("configs/experiments/random_class_vector_control_realization_1.yaml"),
    "shuffled_mode2_r1": Path("configs/experiments/shuffled_chemistry_control_realization_1.yaml"),
}
DEFAULT_REFERENCES = {
    "mode2": Path("data/processed/targets/ei_priority_gcms.csv"),
    "random_mode2_r0": Path("data/processed/targets/random_class_vector_control_realization_0.csv"),
    "shuffled_mode2_r0": Path(
        "data/processed/targets/shuffled_chemistry_control_realization_0.csv"
    ),
    "random_mode2_r1": Path("data/processed/targets/random_class_vector_control_realization_1.csv"),
    "shuffled_mode2_r1": Path(
        "data/processed/targets/shuffled_chemistry_control_realization_1.csv"
    ),
}


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def seed_everything(seed: int, torch: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def parse_reference(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    name, path = value.split("=", 1)
    return name, Path(path)


def resolve_references(values: list[str]) -> dict[str, Path]:
    references = dict(DEFAULT_REFERENCES)
    for value in values:
        name, path = parse_reference(value)
        references[name] = path
    return references


def load_aligned_reference(path: Path, labels: list[str]) -> np.ndarray:
    frame = align_labels(pd.read_csv(path), labels)
    return normalize_rows(frame.drop(columns="label").to_numpy(dtype=float), "standard")


def cosine_similarity(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    denom = np.linalg.norm(values, axis=1, keepdims=True)
    denom[denom == 0.0] = 1.0
    unit = values / denom
    return unit @ unit.T


def upper_triangle(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices_from(matrix, k=1)]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a_rank = pd.Series(a).rank(method="average").to_numpy(dtype=np.float64)
    b_rank = pd.Series(b).rank(method="average").to_numpy(dtype=np.float64)
    if np.std(a_rank) == 0.0 or np.std(b_rank) == 0.0:
        return float("nan")
    return float(np.corrcoef(a_rank, b_rank)[0, 1])


def nearest_neighbors(
    similarity: np.ndarray, labels: list[str], top_k: int
) -> dict[str, list[str]]:
    similarity = similarity.copy()
    np.fill_diagonal(similarity, -np.inf)
    out: dict[str, list[str]] = {}
    for index, label in enumerate(labels):
        order = np.argsort(similarity[index])[::-1][:top_k]
        out[label] = [labels[item] for item in order]
    return out


def mean_topk_overlap(a: dict[str, list[str]], b: dict[str, list[str]]) -> float:
    values = []
    for label, neighbors in a.items():
        if label not in b:
            continue
        values.append(len(set(neighbors) & set(b[label])) / max(1, len(neighbors)))
    return float(np.mean(values)) if values else float("nan")


def centroid_by_label(embeddings: np.ndarray, y_index: np.ndarray, labels: list[str]) -> np.ndarray:
    rows = []
    for class_id in range(len(labels)):
        mask = y_index == class_id
        if not np.any(mask):
            rows.append(np.full(embeddings.shape[1], np.nan, dtype=np.float64))
            continue
        centroid = embeddings[mask].mean(axis=0)
        norm = np.linalg.norm(centroid)
        rows.append(centroid / norm if norm > 0 else centroid)
    return np.vstack(rows)


def save_square_matrix(path: Path, labels: list[str], matrix: np.ndarray) -> None:
    frame = pd.DataFrame(matrix, index=labels, columns=labels)
    frame.index.name = "food_name"
    frame.to_csv(path)


def load_spec(args: argparse.Namespace) -> ExperimentSpec:
    config = args.config
    if config is None:
        config = DEFAULT_CONFIGS.get(args.condition)
    if config is None:
        raise SystemExit(f"unknown condition without --config: {args.condition}")
    spec = load_experiment(config)
    updates: dict[str, Any] = {"output_dir": args.out_dir}
    if args.epochs is not None:
        updates["epochs"] = args.epochs
    if args.batch_size is not None:
        updates["batch_size"] = args.batch_size
    if args.lr is not None:
        updates["learning_rate"] = args.lr
    if args.data_fraction is not None:
        updates["data_fraction"] = args.data_fraction
    return type(spec).model_validate({**spec.model_dump(), **updates})


def train_and_export(args: argparse.Namespace) -> Path:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("Sensor-Embedding RSA export requires the 'scent' extra") from error

    spec = load_spec(args)
    seed_everything(args.seed, torch)
    arrays, sensor_path = _load_sensor_dataset(spec, args.seed)
    x_train = arrays["X_train"].astype(np.float32)
    x_test = arrays["X_test"].astype(np.float32)
    labels = sorted({str(item) for item in np.concatenate([arrays["y_train"], arrays["y_test"]])})
    label_to_index = {label: index for index, label in enumerate(labels)}
    y_train = np.array([label_to_index[str(item)] for item in arrays["y_train"]], dtype=np.int64)
    y_test = np.array([label_to_index[str(item)] for item in arrays["y_test"]], dtype=np.int64)

    mean = x_train.mean(axis=(0, 1), keepdims=True)
    scale = x_train.std(axis=(0, 1), keepdims=True)
    scale[scale == 0] = 1
    x_train = (x_train - mean) / scale
    x_test = (x_test - mean) / scale

    target_values: np.ndarray | None = None
    target_csv = spec.target.input_path
    if spec.target.identifier not in {"sensor_only", "learned_class_vector_control"}:
        if target_csv is None or not target_csv.is_file():
            raise FileNotFoundError(f"target table does not exist: {target_csv}")
        target_frame = align_labels(pd.read_csv(target_csv), labels)
        target_values = normalize_rows(
            target_frame.drop(columns="label").to_numpy(dtype=float), spec.target.normalization
        ).astype(np.float32)

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            channels = x_train.shape[2]
            dimension = 128
            self.input = nn.Linear(channels, dimension)
            layer = nn.TransformerEncoderLayer(
                dimension, nhead=8, dim_feedforward=256, dropout=0.1, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=3)
            self.classifier = nn.Linear(dimension, len(labels))

        def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            embedding = self.encoder(self.input(values)).mean(dim=1)
            return self.classifier(embedding), embedding

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = Encoder().to(device)
    target_dimension = 128
    target_projector = None
    learned_targets = None
    fixed_targets = None
    if spec.target.identifier == "learned_class_vector_control":
        learned_targets = nn.Embedding(len(labels), target_dimension).to(device)
    elif target_values is not None:
        fixed_targets = torch.tensor(target_values, device=device)
        target_projector = nn.Linear(target_values.shape[1], target_dimension).to(device)

    parameters = list(model.parameters())
    if target_projector is not None:
        parameters.extend(target_projector.parameters())
    if learned_targets is not None:
        parameters.extend(learned_targets.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=spec.learning_rate)
    loader = DataLoader(
        TensorDataset(torch.tensor(x_train), torch.tensor(y_train)),
        batch_size=spec.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    model.train()
    for _ in range(spec.epochs):
        for batch_values, batch_labels in loader:
            batch_values, batch_labels = batch_values.to(device), batch_labels.to(device)
            logits, embeddings = model(batch_values)
            loss = nn.functional.cross_entropy(logits, batch_labels)
            if learned_targets is not None:
                targets = learned_targets(batch_labels)
                loss = loss + (1 - nn.functional.cosine_similarity(embeddings, targets)).mean()
            elif target_projector is not None and fixed_targets is not None:
                targets = target_projector(fixed_targets[batch_labels])
                loss = loss + (1 - nn.functional.cosine_similarity(embeddings, targets)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits, embeddings = model(torch.tensor(x_test, device=device))
        embeddings = nn.functional.normalize(embeddings, dim=1).cpu().numpy()
    predictions = logits.argmax(dim=1).cpu().numpy()
    top_k = logits.topk(min(5, len(labels)), dim=1).indices.cpu().numpy()
    metrics = {
        "accuracy_top1": float((predictions == y_test).mean()),
        "accuracy_top5": float(
            np.mean([truth in row for truth, row in zip(y_test, top_k, strict=True)])
        ),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    }

    out_dir = args.out_dir / f"{args.condition}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    centroids = centroid_by_label(embeddings, y_test, labels)
    sensor_similarity = cosine_similarity(centroids)
    sensor_distances = upper_triangle(1.0 - sensor_similarity)

    rsa_rows = []
    neighbor_rows = []
    for name, path in resolve_references(args.reference).items():
        if not path.is_file():
            continue
        reference_values = load_aligned_reference(path, labels)
        reference_similarity = cosine_similarity(reference_values)
        rsa_rows.append(
            {
                "reference": name,
                "spearman_sensor_distance_vs_reference_distance": spearman(
                    sensor_distances, upper_triangle(1.0 - reference_similarity)
                ),
            }
        )
        neighbor_rows.append(
            {
                "reference": name,
                "mean_topk_neighbor_overlap": mean_topk_overlap(
                    nearest_neighbors(sensor_similarity, labels, args.top_k),
                    nearest_neighbors(reference_similarity, labels, args.top_k),
                ),
                "top_k": args.top_k,
            }
        )

    save_square_matrix(out_dir / "sensor_centroid_cosine.csv", labels, sensor_similarity)
    pd.DataFrame(centroids, index=labels).rename_axis("food_name").to_csv(
        out_dir / "sensor_centroids.csv"
    )
    pd.DataFrame(rsa_rows).to_csv(out_dir / "rsa_summary.csv", index=False)
    pd.DataFrame(neighbor_rows).to_csv(out_dir / "neighbor_overlap_summary.csv", index=False)
    metadata = {
        "condition": args.condition,
        "seed": args.seed,
        "experiment_identifier": spec.identifier,
        "contrastive": spec.target.identifier != "sensor_only",
        "gradient": spec.differencing_period,
        "window": spec.window,
        "stride": max(1, spec.window // 2),
        "epochs": spec.epochs,
        "batch_size": spec.batch_size,
        "lr": spec.learning_rate,
        "device": str(device),
        "sensor_dataset": str(sensor_path),
        "target_csv": str(target_csv) if target_csv is not None else None,
        "dataset": {
            "train_examples": int(x_train.shape[0]),
            "test_examples": int(x_test.shape[0]),
            "classes": len(labels),
            "timesteps": int(x_train.shape[1]),
            "channels": int(x_train.shape[2]),
        },
        "metrics": metrics,
        "rsa": rsa_rows,
        "neighbor_overlap": neighbor_rows,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(jsonable(metadata), indent=2), encoding="utf-8"
    )
    print(json.dumps(jsonable({"out_dir": out_dir, "metrics": metrics, "rsa": rsa_rows}), indent=2))
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/sensor_embedding_rsa"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--data-fraction", type=float)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--reference", action="append", default=[])
    train_and_export(parser.parse_args())


if __name__ == "__main__":
    main()
