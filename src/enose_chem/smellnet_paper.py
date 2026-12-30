"""Legacy independent SmellNet-style reproduction path.

This module vendors the small part of the original SmellNet training path that
is needed for the paper-style contrastive experiments. It intentionally keeps
the original data ordering, sampler, model construction, optimizer parameter
order, and metric calculations boringly close to the oracle implementation.

The canonical paper reproduction path now calls the vendored original SmellNet
runner under `third_party/smellnet_paper` via
`scripts/run_smellnet_paper_compat.py`.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset, Sampler

from enose_chem.config import load_experiment
from enose_chem.schemas import ExperimentSpec

DEFAULT_SEEDS = [21, 42, 84, 126, 168]
REMOVED_FILTERED_COLUMNS = [
    "Benzene",
    "Temperature",
    "Pressure",
    "Humidity",
    "Gas_Resistance",
    "Altitude",
]


@dataclass(frozen=True)
class PaperRunResult:
    experiment: str
    seed: int
    acc1: float
    acc5: float
    f1_macro: float
    result_json: str


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].unsqueeze(0)


class Transformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        model_dim: int,
        num_classes: int,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_positional_encoding: bool = True,
        use_cls_token: bool = False,
        pool: str = "mean",
    ):
        super().__init__()
        if pool not in ("mean", "cls"):
            raise ValueError("pool must be 'mean' or 'cls'")

        self.input_proj = nn.Sequential(nn.Linear(input_dim, model_dim), nn.LayerNorm(model_dim))
        self.pos = (
            SinusoidalPositionalEncoding(model_dim) if use_positional_encoding else nn.Identity()
        )
        self.use_cls_token = use_cls_token
        self.pool = pool

        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=4 * model_dim,
            dropout=dropout,
            batch_first=True,
            activation=activation,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, model_dim))
            nn.init.normal_(self.cls_token, std=0.02)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(model_dim, model_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim // 2, num_classes),
        )

    def _key_padding_mask(self, lengths: torch.Tensor, time_steps: int) -> torch.Tensor:
        rng = torch.arange(time_steps, device=lengths.device).unsqueeze(0)
        return rng >= lengths.unsqueeze(1)

    def forward_features(
        self, x: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos(x)

        key_padding_mask = None
        if lengths is not None:
            key_padding_mask = self._key_padding_mask(lengths, x.size(1))

        if self.use_cls_token:
            cls = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat([cls, x], dim=1)
            if key_padding_mask is not None:
                pad0 = torch.zeros((key_padding_mask.size(0), 1), dtype=torch.bool, device=x.device)
                key_padding_mask = torch.cat([pad0, key_padding_mask], dim=1)

        h = self.transformer(x, src_key_padding_mask=key_padding_mask)

        if self.use_cls_token and self.pool == "cls":
            return h[:, 0]

        tokens = h[:, 1:] if self.use_cls_token else h
        if key_padding_mask is None:
            return tokens.mean(dim=1)

        mask = (~key_padding_mask).float()
        if self.use_cls_token:
            mask = mask[:, 1:]
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return (tokens * mask.unsqueeze(-1)).sum(dim=1) / denom

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.dropout(self.forward_features(x, lengths))
        return self.classifier(feat)


class GCMSMLPEncoder(nn.Module):
    def __init__(
        self,
        in_features: int,
        embedding_dim: int = 256,
        hidden: tuple[int, ...] = (512, 256),
        dropout: float = 0.1,
        use_layernorm: bool = True,
        use_batchnorm: bool = False,
        l2_normalize: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        if use_layernorm:
            layers.append(nn.LayerNorm(in_features))
        last = in_features
        for h in hidden:
            layers.append(nn.Linear(last, h))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = h
        layers.append(nn.Linear(last, embedding_dim))
        self.net = nn.Sequential(*layers)
        self.l2_normalize = l2_normalize

    def forward_features(
        self, x: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x.dim() != 2:
            x = x.view(x.size(0), -1)
        z = self.net(x)
        if self.l2_normalize:
            z = F.normalize(z, dim=-1)
        return z

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_features(x, lengths)


class PairedDataset(Dataset):
    def __init__(self, data: list[tuple[np.ndarray, np.ndarray]], transformer: bool = False):
        self.data = data
        self.transformer = transformer

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        gcms_vec, smell_vec = self.data[idx]
        if isinstance(gcms_vec, torch.Tensor):
            gcms_tensor = gcms_vec.detach().clone()
        else:
            gcms_tensor = torch.tensor(gcms_vec, dtype=torch.float)

        if isinstance(smell_vec, torch.Tensor):
            smell_tensor = smell_vec.detach().clone()
        else:
            smell_tensor = torch.tensor(smell_vec, dtype=torch.float)

        if self.transformer and smell_tensor.dim() == 1:
            smell_tensor = smell_tensor.unsqueeze(0)
        return gcms_tensor, smell_tensor


class UniqueGCMSampler(Sampler[int]):
    def __init__(self, data: list[tuple[np.ndarray, np.ndarray]], batch_size: int):
        self.data = data
        self.batch_size = batch_size
        self.gcms_to_indices: dict[tuple[float, ...], list[int]] = {}
        for idx, (gcms_vec, _) in enumerate(data):
            gcms_key = tuple(gcms_vec)
            self.gcms_to_indices.setdefault(gcms_key, []).append(idx)
        for idx_list in self.gcms_to_indices.values():
            random.shuffle(idx_list)
        self.unique_gcms = list(self.gcms_to_indices.keys())

    def __iter__(self):
        gcms_queues = {key: list(indices) for key, indices in self.gcms_to_indices.items()}
        all_batches = []
        while any(gcms_queues.values()):
            random.shuffle(self.unique_gcms)
            current_batch = []
            for gcms_key in self.unique_gcms:
                queue = gcms_queues[gcms_key]
                if queue:
                    current_batch.append(queue.pop())
                    if len(current_batch) == self.batch_size:
                        all_batches.append(current_batch)
                        current_batch = []
            if current_batch:
                all_batches.append(current_batch)
        return iter([idx for batch in all_batches for idx in batch])

    def __len__(self) -> int:
        return len(self.data)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_sensor_data(
    training_path: Path,
    testing_path: Path,
    real_time_testing_path: Path,
    removed_filtered_columns: Sequence[str] = REMOVED_FILTERED_COLUMNS,
) -> tuple[
    dict[str, list[pd.DataFrame]], dict[str, list[pd.DataFrame]], dict[str, list[pd.DataFrame]]
]:
    training_data: dict[str, list[pd.DataFrame]] = {}
    testing_data: dict[str, list[pd.DataFrame]] = {}
    real_time_testing_data: dict[str, list[pd.DataFrame]] = {}

    def subtract_first_row(df: pd.DataFrame) -> pd.DataFrame:
        return df - df.iloc[0]

    def load_split(root: Path) -> dict[str, list[pd.DataFrame]]:
        split_data: dict[str, list[pd.DataFrame]] = {}
        for folder_name in os.listdir(root):
            folder_path = root / folder_name
            if not folder_path.is_dir():
                continue
            for filename in os.listdir(folder_path):
                if filename.endswith(".csv"):
                    df = pd.read_csv(folder_path / filename)
                    df = subtract_first_row(df)
                    drop_cols = [col for col in removed_filtered_columns if col in df.columns]
                    if drop_cols:
                        df = df.drop(columns=drop_cols)
                    split_data.setdefault(folder_name, []).append(df)
        return split_data

    training_data.update(load_split(training_path))
    testing_data.update(load_split(testing_path))
    real_time_testing_data.update(load_split(real_time_testing_path))
    return training_data, testing_data, real_time_testing_data


def load_feature_csv(path: Path) -> tuple[np.ndarray, np.ndarray, LabelEncoder, StandardScaler]:
    df = pd.read_csv(path)
    feature_cols = df.columns[1:]
    label_col = df.columns[0]
    x = df[feature_cols].values
    y = df[label_col].astype(str).values
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    return x_scaled, y_encoded, le, scaler


def load_aligned_feature_csv(path: Path, le: LabelEncoder) -> tuple[np.ndarray, StandardScaler]:
    df = pd.read_csv(path)
    feature_cols = df.columns[1:]
    label_col = df.columns[0]
    labels = df[label_col].astype(str).values
    label_to_ix = {label: i for i, label in enumerate(labels)}
    missing = [label for label in le.classes_ if label not in label_to_ix]
    if missing:
        raise ValueError(f"{path} is missing labels required by the primary target CSV: {missing}")
    ordered = df.iloc[[label_to_ix[label] for label in le.classes_]]
    scaler = StandardScaler()
    return scaler.fit_transform(ordered[feature_cols].values), scaler


def concatenate_aux_feature_csvs(
    primary_x: np.ndarray,
    le: LabelEncoder,
    aux_paths: Sequence[Path],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if not aux_paths:
        return primary_x, []

    arrays = [primary_x]
    metadata: list[dict[str, Any]] = []
    for path in aux_paths:
        x_aux, scaler = load_aligned_feature_csv(path, le)
        arrays.append(x_aux)
        metadata.append(
            {"path": str(path), "dim": int(x_aux.shape[1]), "scaler_mean_shape": len(scaler.mean_)}
        )
    return np.concatenate(arrays, axis=1), metadata


def diff_data_like(
    data: dict[str, list[pd.DataFrame]], periods: int = 25
) -> dict[str, list[pd.DataFrame]]:
    out: dict[str, list[pd.DataFrame]] = {}
    for label, dfs in data.items():
        out[label] = [df.diff(periods=periods).iloc[periods:] for df in dfs]
    return out


def make_sliding_window_dataset(
    data: dict[str, list[pd.DataFrame]],
    le: LabelEncoder,
    window_size: int = 100,
    stride: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    x = []
    y = []
    for ingredient, dfs in data.items():
        for df in dfs:
            for start in range(0, len(df) - window_size + 1, stride):
                x.append(df.iloc[start : start + window_size].values)
                y.append(ingredient)
    return np.array(x), le.transform(y)


def fit_standardizer_from_windows(x: np.ndarray) -> StandardScaler:
    n, t, c = x.shape
    scaler = StandardScaler()
    scaler.fit(x.reshape(n * t, c))
    return scaler


def apply_standardizer(x: np.ndarray, scaler: StandardScaler | None) -> np.ndarray:
    if scaler is None:
        return x
    n, t, c = x.shape
    return scaler.transform(x.reshape(n * t, c)).reshape(n, t, c).astype(np.float32, copy=False)


def create_pair_data(
    smell_data: np.ndarray, smell_label: np.ndarray, target_data: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(target_data[smell_label[i]], smell_data[i]) for i in range(len(smell_label))]


def cross_modal_contrastive_loss(
    z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.07
) -> torch.Tensor:
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    sim = torch.matmul(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))


def contrastive_train(
    target_encoder: nn.Module,
    sensor_encoder: nn.Module,
    dataloader: DataLoader,
    *,
    temperature: float = 0.07,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    grad_clip: float | None = 1.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    quiet: bool = False,
) -> list[float]:
    if dtype == torch.float64:
        target_encoder.double()
        sensor_encoder.double()
    else:
        target_encoder.float()
        sensor_encoder.float()

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_encoder.to(device).train()
    sensor_encoder.to(device).train()

    params = list(target_encoder.parameters()) + list(sensor_encoder.parameters())
    optimizer = optim.Adam(params, lr=lr, weight_decay=weight_decay)
    losses: list[float] = []

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        num_batches = 0
        for x_target, x_sensor in dataloader:
            x_target = x_target.to(device, dtype=torch.float32)
            x_sensor = x_sensor.to(device, dtype=torch.float32)

            optimizer.zero_grad()
            z_target = target_encoder.forward_features(x_target)
            z_sensor = sensor_encoder.forward_features(x_sensor)
            loss = cross_modal_contrastive_loss(z_target, z_sensor, temperature)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg = total_loss / max(num_batches, 1)
        losses.append(avg)
        if not quiet:
            print(f"Epoch {epoch:03d} | contrastive loss {avg:.4f}", flush=True)
    return losses


def evaluate_contrastive(
    target_encoder: nn.Module,
    sensor_encoder: nn.Module,
    *,
    target_data: np.ndarray,
    sensor_data: np.ndarray,
    sensor_labels: np.ndarray,
    topk: Sequence[int] = (1, 5),
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_encoder.to(dev).eval()
    sensor_encoder.to(dev).eval()

    target_tensor = torch.tensor(target_data).to(dev, dtype)
    label_tensor = torch.tensor(sensor_labels, dtype=torch.long).to(dev)
    sensor_tensor = torch.tensor(sensor_data)

    with torch.no_grad():
        z_target = F.normalize(target_encoder.forward_features(target_tensor), dim=1)
        z_sensor_chunks = []
        if batch_size is None:
            z_sensor_chunks.append(sensor_encoder.forward_features(sensor_tensor.to(dev, dtype)))
        else:
            for i in range(0, sensor_tensor.size(0), batch_size):
                z_sensor_chunks.append(
                    sensor_encoder.forward_features(
                        sensor_tensor[i : i + batch_size].to(dev, dtype)
                    )
                )
        z_sensor = F.normalize(torch.cat(z_sensor_chunks, dim=0), dim=1)
        sim = z_sensor @ z_target.T
        top1 = sim.argmax(dim=1)
        max_k = min(max(topk), sim.shape[1])
        topk_val_all, topk_idx_all = torch.topk(sim, k=max_k, dim=1)

        results: dict[str, Any] = {}
        for k in topk:
            kk = min(k, sim.shape[1])
            idx_k = topk_idx_all[:, :kk]
            results[f"acc@{k}"] = (idx_k == label_tensor.unsqueeze(1)).any(
                dim=1
            ).float().mean().item() * 100.0

    y_np = label_tensor.cpu().numpy()
    p_np = top1.cpu().numpy()
    results["precision_macro"] = precision_score(y_np, p_np, average="macro", zero_division=0) * 100
    results["recall_macro"] = recall_score(y_np, p_np, average="macro", zero_division=0) * 100
    results["f1_macro"] = f1_score(y_np, p_np, average="macro", zero_division=0) * 100
    results["confusion_matrix"] = confusion_matrix(y_np, p_np)
    results["topk_idx"] = topk_idx_all[:, :max_k].cpu().numpy()
    results["topk_sim"] = topk_val_all[:, :max_k].cpu().numpy()
    return results


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_sensor_split(sensor_data: Path, split: str) -> Path:
    candidates = [sensor_data / split, sensor_data / "base_data" / split]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"could not find sensor split {split!r} under {sensor_data}")


def _target_paths_for_experiment(spec: ExperimentSpec) -> tuple[Path, list[Path]]:
    root = _repo_root()
    if spec.target.modality == "fusion":
        if not spec.target.components:
            raise ValueError(f"{spec.identifier} is a fusion target without components")
        target_dir = (
            spec.target.input_path.parent
            if spec.target.input_path
            else Path("data/processed/targets")
        )
        paths = [target_dir / f"{component}.csv" for component in spec.target.components]
        paths = [path if path.is_absolute() else root / path for path in paths]
        return paths[0], paths[1:]
    if spec.target.input_path is None:
        raise ValueError(f"{spec.identifier} target does not define input_path")
    primary = (
        spec.target.input_path
        if spec.target.input_path.is_absolute()
        else root / spec.target.input_path
    )
    return primary, []


def _runtime_info() -> dict[str, str]:
    try:
        import sklearn

        return {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
            "cudnn": str(torch.backends.cudnn.version()),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        }
    except Exception as error:
        return {"error": repr(error)}


def run_paper_experiment(
    config_path: Path,
    *,
    seed: int,
    output_dir: Path,
    epochs: int | None = None,
    quiet: bool = False,
) -> PaperRunResult:
    root = _repo_root()
    spec = load_experiment(config_path)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    batch_size = spec.batch_size
    run_epochs = epochs if epochs is not None else spec.epochs

    sensor_root = spec.sensor_data if spec.sensor_data.is_absolute() else root / spec.sensor_data
    train_dir = _resolve_sensor_split(sensor_root, "training")
    test_dir = _resolve_sensor_split(sensor_root, "testing")
    real_test_dir = test_dir

    target_path, aux_paths = _target_paths_for_experiment(spec)
    target_scaled, _y_encoded, le, target_scaler = load_feature_csv(target_path)
    primary_dim = int(target_scaled.shape[1])
    target_scaled, aux_metadata = concatenate_aux_feature_csvs(target_scaled, le, aux_paths)

    train_data, test_data, _real_data = load_sensor_data(
        train_dir,
        test_dir,
        real_test_dir,
        removed_filtered_columns=[],
    )
    if spec.differencing_period and spec.differencing_period > 0:
        train_data = diff_data_like(train_data, periods=spec.differencing_period)
        test_data = diff_data_like(test_data, periods=spec.differencing_period)

    stride = max(1, spec.window // 2)
    x_train, y_train = make_sliding_window_dataset(
        train_data, le, window_size=spec.window, stride=stride
    )
    x_test, y_test = make_sliding_window_dataset(
        test_data, le, window_size=spec.window, stride=stride
    )

    window_scaler = fit_standardizer_from_windows(x_train)
    x_train = apply_standardizer(x_train, window_scaler)
    x_test = apply_standardizer(x_test, window_scaler)

    classes = len(le.classes_)
    channels = int(x_train.shape[2])
    sensor_encoder = Transformer(
        input_dim=channels,
        model_dim=256,
        num_classes=classes,
        num_heads=8,
        num_layers=3,
        dropout=0.1,
    )
    target_encoder = GCMSMLPEncoder(
        in_features=int(target_scaled.shape[1]), embedding_dim=256, l2_normalize=False
    )

    train_pair_data = create_pair_data(x_train, y_train, target_scaled)
    train_dataset = PairedDataset(train_pair_data)
    train_sampler = UniqueGCMSampler(train_dataset.data, batch_size=batch_size)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler)

    losses = contrastive_train(
        target_encoder,
        sensor_encoder,
        train_loader,
        epochs=run_epochs,
        lr=spec.learning_rate,
        device=device,
        dtype=dtype,
        quiet=quiet,
    )
    metrics = evaluate_contrastive(
        target_encoder,
        sensor_encoder,
        target_data=target_scaled,
        sensor_data=x_test,
        sensor_labels=y_test,
        device=device,
        dtype=dtype,
    )

    experiment_dir = output_dir / spec.identifier / f"seed_{seed}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment": spec.identifier,
        "seed": seed,
        "config": str(config_path),
        "runtime": _runtime_info(),
        "target": {
            "primary_csv": str(target_path),
            "primary_dim": primary_dim,
            "aux_spectra": aux_metadata,
            "total_dim": int(target_scaled.shape[1]),
            "scaler_mean_shape": len(target_scaler.mean_),
        },
        "dataset": {
            "train_windows": int(x_train.shape[0]),
            "test_windows": int(x_test.shape[0]),
            "window": int(x_train.shape[1]),
            "channels": channels,
            "classes": classes,
            "stride": stride,
        },
        "losses": losses,
        "results": metrics,
    }
    result_path = experiment_dir / "result.json"
    result_path.write_text(
        json.dumps(_jsonable(payload), separators=(",", ":"), sort_keys=True), encoding="utf-8"
    )

    return PaperRunResult(
        experiment=spec.identifier,
        seed=seed,
        acc1=float(metrics["acc@1"]),
        acc5=float(metrics["acc@5"]),
        f1_macro=float(metrics["f1_macro"]),
        result_json=str(result_path),
    )


def write_summary(output_dir: Path, rows: Sequence[PaperRunResult]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["experiment", "seed", "acc@1", "acc@5", "f1_macro", "result_json"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "experiment": row.experiment,
                    "seed": row.seed,
                    "acc@1": row.acc1,
                    "acc@5": row.acc5,
                    "f1_macro": row.f1_macro,
                    "result_json": row.result_json,
                }
            )

    summary = []
    for experiment in sorted({row.experiment for row in rows}):
        exp_rows = [row for row in rows if row.experiment == experiment]
        summary.append(
            {
                "experiment": experiment,
                "n": len(exp_rows),
                "acc@1_mean": mean(row.acc1 for row in exp_rows),
                "acc@1_std": stdev(row.acc1 for row in exp_rows) if len(exp_rows) > 1 else 0.0,
                "acc@5_mean": mean(row.acc5 for row in exp_rows),
                "acc@5_std": stdev(row.acc5 for row in exp_rows) if len(exp_rows) > 1 else 0.0,
                "f1_macro_mean": mean(row.f1_macro for row in exp_rows),
                "f1_macro_std": stdev(row.f1_macro for row in exp_rows)
                if len(exp_rows) > 1
                else 0.0,
            }
        )

    payload = {
        "runtime": _runtime_info(),
        "summary": summary,
        "runs": [row.__dict__ for row in rows],
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with (output_dir / "summary.md").open("w", encoding="utf-8") as handle:
        handle.write(
            "| experiment | n | Acc@1 mean +/- std | Acc@5 mean +/- std | F1 mean +/- std |\n"
        )
        handle.write("|---|---:|---:|---:|---:|\n")
        for item in summary:
            handle.write(
                "| {experiment} | {n} | {acc1:.2f} +/- {acc1s:.2f} | "
                "{acc5:.2f} +/- {acc5s:.2f} | {f1:.2f} +/- {f1s:.2f} |\n".format(
                    experiment=item["experiment"],
                    n=item["n"],
                    acc1=item["acc@1_mean"],
                    acc1s=item["acc@1_std"],
                    acc5=item["acc@5_mean"],
                    acc5s=item["acc@5_std"],
                    f1=item["f1_macro_mean"],
                    f1s=item["f1_macro_std"],
                )
            )
