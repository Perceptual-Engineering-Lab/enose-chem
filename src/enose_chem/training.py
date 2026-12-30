"""ScentFormer-style training backend used by configured workflows."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

from enose_chem.schemas import ExperimentSpec
from enose_chem.targets import align_labels, normalize_rows

REMOVED_SENSOR_COLUMNS = [
    "Benzene",
    "Temperature",
    "Pressure",
    "Humidity",
    "Gas_Resistance",
    "Altitude",
]


@dataclass
class TrainingResult:
    metrics: dict[str, float]
    outputs: dict[str, str]
    inputs: list[Path]


def _seed_everything(seed: int, torch: object) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_sensor_csv_split(split_dir: Path) -> dict[str, list[pd.DataFrame]]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"expected SmellNet sensor split directory: {split_dir}")
    split: dict[str, list[pd.DataFrame]] = {}
    for label_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        recordings: list[pd.DataFrame] = []
        for csv_path in sorted(label_dir.glob("*.csv")):
            frame = pd.read_csv(csv_path)
            frame = frame - frame.iloc[0]
            frame = frame.drop(columns=REMOVED_SENSOR_COLUMNS, errors="ignore")
            recordings.append(frame)
        if recordings:
            split[label_dir.name] = recordings
    if not split:
        raise ValueError(f"no sensor CSV recordings found in {split_dir}")
    return split


def _load_sensor_dataset(spec: ExperimentSpec, seed: int) -> tuple[dict[str, object], Path]:
    base_data = spec.sensor_data / "base_data"
    if (
        spec.held_out_recording is None
        and (base_data / "training").is_dir()
        and (base_data / "testing").is_dir()
    ):
        return {
            "train_frames": _load_sensor_csv_split(base_data / "training"),
            "test_frames": _load_sensor_csv_split(base_data / "testing"),
        }, base_data

    path = (
        spec.sensor_data if spec.sensor_data.suffix == ".npz" else spec.sensor_data / "dataset.npz"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"expected sensor dataset at {path}; it must contain X_train, y_train, X_test, y_test"
        )
    loaded = np.load(path, allow_pickle=False)
    required = {"X_train", "y_train", "X_test", "y_test"}
    if missing := required - set(loaded.files):
        raise ValueError(f"sensor dataset is missing arrays: {sorted(missing)}")
    arrays = {name: np.asarray(loaded[name]) for name in required}
    if arrays["X_train"].ndim != 3 or arrays["X_test"].ndim != 3:
        raise ValueError("sensor arrays must have shape [samples, time, channels]")
    if spec.held_out_recording is not None:
        recording_required = {"recording_train", "recording_test"}
        if missing_recordings := recording_required - set(loaded.files):
            raise ValueError(
                f"recording holdout requires sensor dataset arrays: {sorted(missing_recordings)}"
            )
        recordings = np.concatenate(
            [np.asarray(loaded["recording_train"]), np.asarray(loaded["recording_test"])]
        )
        held_out = int(spec.held_out_recording)
        test_mask = recordings == held_out
        if not test_mask.any():
            raise ValueError(f"held_out_recording={held_out} is absent from the sensor dataset")
        if test_mask.all():
            raise ValueError(f"held_out_recording={held_out} leaves no training recordings")
        all_x = np.concatenate([arrays["X_train"], arrays["X_test"]], axis=0)
        all_y = np.concatenate([arrays["y_train"], arrays["y_test"]], axis=0)
        arrays = {
            "X_train": all_x[~test_mask],
            "y_train": all_y[~test_mask],
            "X_test": all_x[test_mask],
            "y_test": all_y[test_mask],
        }
    return arrays, path


def _trim_padded_recording(recording: np.ndarray) -> np.ndarray:
    """Remove release padding, which repeats the final real row."""
    end = len(recording)
    while end > 1 and np.array_equal(recording[end - 1], recording[end - 2]):
        end -= 1
    return recording[:end]


def _window_recordings(
    recordings: np.ndarray,
    labels: np.ndarray,
    label_to_index: dict[str, int],
    *,
    window: int,
    differencing_period: int,
) -> tuple[np.ndarray, np.ndarray]:
    stride = max(1, window // 2)
    windows: list[np.ndarray] = []
    encoded: list[int] = []
    for recording, label in zip(recordings, labels, strict=True):
        values = _trim_padded_recording(np.asarray(recording, dtype=np.float32))
        values = values - values[0]
        if differencing_period > 0:
            values = values[differencing_period:] - values[:-differencing_period]
        for start in range(0, len(values) - window + 1, stride):
            windows.append(values[start : start + window])
            encoded.append(label_to_index[str(label)])
    if not windows:
        raise ValueError(
            f"no windows produced with window={window}, differencing_period={differencing_period}"
        )
    return np.stack(windows).astype(np.float32, copy=False), np.asarray(encoded, dtype=np.int64)


def _window_frame_split(
    split: dict[str, list[pd.DataFrame]],
    label_encoder: LabelEncoder,
    *,
    window: int,
    differencing_period: int,
) -> tuple[np.ndarray, np.ndarray]:
    stride = max(1, window // 2)
    diffed: dict[str, list[pd.DataFrame]] = {}
    for label, frames in split.items():
        diffed[label] = []
        for frame in frames:
            if differencing_period > 0:
                diffed[label].append(
                    frame.diff(periods=differencing_period).iloc[differencing_period:]
                )
            else:
                diffed[label].append(frame)

    windows: list[np.ndarray] = []
    labels: list[str] = []
    for label, frames in diffed.items():
        for frame in frames:
            for start in range(0, len(frame) - window + 1, stride):
                windows.append(frame.iloc[start : start + window].values)
                labels.append(label)
    if not windows:
        raise ValueError(
            f"no windows produced with window={window}, differencing_period={differencing_period}"
        )
    return (
        np.asarray(windows, dtype=np.float32),
        label_encoder.transform(labels).astype(np.int64, copy=False),
    )


def _standardize_windows_like_smellnet(
    x_train: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match SmellNet's train-fitted sklearn StandardScaler on flattened windows."""
    scaler = StandardScaler()
    train_shape = x_train.shape
    test_shape = x_test.shape
    x_train_scaled = scaler.fit_transform(x_train.reshape(-1, train_shape[-1]))
    x_test_scaled = scaler.transform(x_test.reshape(-1, test_shape[-1]))
    mean = scaler.mean_.reshape(1, 1, -1).astype(np.float32)
    scale = scaler.scale_.reshape(1, 1, -1).astype(np.float32)
    return (
        x_train_scaled.reshape(train_shape).astype(np.float32, copy=False),
        x_test_scaled.reshape(test_shape).astype(np.float32, copy=False),
        mean,
        scale,
    )


def _standardize_targets_like_smellnet(frame: pd.DataFrame) -> np.ndarray:
    values = frame.drop(columns="label").to_numpy(dtype=float)
    return StandardScaler().fit_transform(values).astype(np.float32, copy=False)


def _load_target_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    label_column = frame.columns[0]
    return frame.rename(columns={label_column: "label"})


def _load_target_values_like_smellnet(
    spec: ExperimentSpec,
    source_frame: pd.DataFrame,
    labels: list[str],
) -> np.ndarray:
    """Reproduce the local SmellNet target-bank ordering used for paper runs.

    SmellNet standardizes the primary target CSV in file order and does not
    reorder it to LabelEncoder.classes_. Auxiliary fusion CSVs are aligned to
    class order before concatenation.
    """
    if spec.target.modality == "fusion":
        configured_paths = spec.target.selection.get("component_paths")
        if configured_paths:
            component_paths = [Path(path) for path in configured_paths]
        elif spec.target.components:
            target_dir = spec.target.input_path.parent if spec.target.input_path else Path(".")
            component_paths = [
                target_dir / f"{component}.csv" for component in spec.target.components
            ]
        else:
            component_paths = []
    else:
        component_paths = []

    if component_paths:
        primary_frame = _load_target_frame(component_paths[0])
        arrays = [_standardize_targets_like_smellnet(primary_frame)]
        for component_path in component_paths[1:]:
            component_frame = align_labels(_load_target_frame(component_path), labels)
            arrays.append(_standardize_targets_like_smellnet(component_frame))
        return np.concatenate(arrays, axis=1).astype(np.float32, copy=False)

    if spec.target.normalization == "standard":
        return _standardize_targets_like_smellnet(source_frame)
    return normalize_rows(
        source_frame.drop(columns="label").to_numpy(dtype=float), spec.target.normalization
    ).astype(np.float32)


class _UniqueLabelBatchSampler:
    """Yield batches with at most one window per food label, matching SmellNet contrastive runs."""

    def __init__(self, labels: np.ndarray, batch_size: int, seed: int) -> None:
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.groups: dict[int, np.ndarray] = {
            int(label): np.flatnonzero(labels == label) for label in sorted(set(labels.tolist()))
        }

    def __iter__(self):
        generator = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        shuffled = {
            label: generator.permutation(indices).tolist() for label, indices in self.groups.items()
        }
        active = [label for label, indices in shuffled.items() if indices]
        while active:
            active = generator.permutation(active).tolist()
            batch_labels = active[: self.batch_size]
            batch = [shuffled[label].pop() for label in batch_labels]
            yield batch
            active = [label for label in active if shuffled[label]]

    def __len__(self) -> int:
        return int(np.ceil(sum(len(indices) for indices in self.groups.values()) / self.batch_size))


class _SmellNetUniqueTargetSampler:
    """Mirror SmellNet's UniqueGCMSampler while returning sensor-window indices."""

    def __init__(self, group_keys: np.ndarray, batch_size: int) -> None:
        self.group_keys = np.asarray(group_keys)
        self.batch_size = int(batch_size)
        self.key_to_indices: dict[tuple[float, ...], list[int]] = {}
        for index, key in enumerate(self.group_keys):
            group_key = tuple(np.asarray(key).ravel().tolist())
            self.key_to_indices.setdefault(group_key, []).append(index)
        for indices in self.key_to_indices.values():
            random.shuffle(indices)
        self.unique_keys = list(self.key_to_indices.keys())

    def __iter__(self):
        key_to_indices = {key: list(indices) for key, indices in self.key_to_indices.items()}
        batches: list[list[int]] = []
        while any(key_to_indices.values()):
            random.shuffle(self.unique_keys)
            current_batch: list[int] = []
            for key in self.unique_keys:
                queue = key_to_indices[key]
                if queue:
                    current_batch.append(queue.pop())
                    if len(current_batch) == self.batch_size:
                        batches.append(current_batch)
                        current_batch = []
            if current_batch:
                batches.append(current_batch)

        return iter(index for batch in batches for index in batch)

    def __len__(self) -> int:
        return len(self.group_keys)


def _classification_metrics(
    predictions: np.ndarray, top_k: np.ndarray, y_test: np.ndarray
) -> dict[str, float]:
    accuracy_top1 = float((predictions == y_test).mean())
    accuracy_top5 = float(np.mean([truth in row for truth, row in zip(y_test, top_k, strict=True)]))
    macro_f1 = float(f1_score(y_test, predictions, average="macro", zero_division=0))
    return {
        "accuracy_top1": accuracy_top1,
        "accuracy_top5": accuracy_top5,
        "macro_f1": macro_f1,
        "acc@1": accuracy_top1 * 100.0,
        "acc@5": accuracy_top5 * 100.0,
        "f1_macro": macro_f1 * 100.0,
    }


def run_training(spec: ExperimentSpec, seed: int) -> TrainingResult:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as error:
        raise RuntimeError("training requires the 'scent' optional dependency") from error

    _seed_everything(seed, torch)
    arrays, sensor_path = _load_sensor_dataset(spec, seed)

    target_values: np.ndarray | None = None
    inputs = [sensor_path]
    labels: list[str]
    target_defines_labels = (
        spec.target.identifier == "learned_class_vector_control"
        or spec.target.identifier != "sensor_only"
    )
    if target_defines_labels:
        if spec.target.input_path is None or not spec.target.input_path.is_file():
            raise FileNotFoundError(f"target table does not exist: {spec.target.input_path}")
        source_frame = pd.read_csv(spec.target.input_path)
        label_column = source_frame.columns[0]
        source_frame = source_frame.rename(columns={label_column: "label"})
        label_encoder = LabelEncoder().fit(source_frame["label"].astype(str).to_numpy())
        labels = [str(label) for label in label_encoder.classes_]
        if spec.target.identifier != "learned_class_vector_control":
            target_values = _load_target_values_like_smellnet(spec, source_frame, labels)
        inputs.append(spec.target.input_path)
    else:
        if "train_frames" in arrays:
            sensor_labels = set(arrays["train_frames"]) | set(arrays["test_frames"])  # type: ignore[arg-type]
        else:
            sensor_labels = {
                str(item)
                for item in np.concatenate([arrays["y_train"], arrays["y_test"]])  # type: ignore[index]
            }
        label_encoder = LabelEncoder().fit(sorted(sensor_labels))
        labels = [str(label) for label in label_encoder.classes_]

    if "train_frames" in arrays:
        x_train, y_train = _window_frame_split(
            arrays["train_frames"],  # type: ignore[arg-type]
            label_encoder,
            window=spec.window,
            differencing_period=spec.differencing_period,
        )
        x_test, y_test = _window_frame_split(
            arrays["test_frames"],  # type: ignore[arg-type]
            label_encoder,
            window=spec.window,
            differencing_period=spec.differencing_period,
        )
    else:
        label_to_index = {label: index for index, label in enumerate(labels)}
        x_train, y_train = _window_recordings(
            arrays["X_train"],  # type: ignore[index]
            arrays["y_train"],  # type: ignore[index]
            label_to_index,
            window=spec.window,
            differencing_period=spec.differencing_period,
        )
        x_test, y_test = _window_recordings(
            arrays["X_test"],  # type: ignore[index]
            arrays["y_test"],  # type: ignore[index]
            label_to_index,
            window=spec.window,
            differencing_period=spec.differencing_period,
        )

    if spec.data_fraction < 1:
        generator = np.random.default_rng(seed)
        count = max(2, int(len(x_train) * spec.data_fraction))
        indices = generator.permutation(len(x_train))[:count]
        x_train = x_train[indices]
        y_train = y_train[indices]

    x_train, x_test, mean, scale = _standardize_windows_like_smellnet(x_train, x_test)

    class SinusoidalPositionalEncoding(nn.Module):
        def __init__(self, dimension: int, max_length: int = 10000) -> None:
            super().__init__()
            positions = torch.arange(max_length).unsqueeze(1)
            frequencies = torch.exp(torch.arange(0, dimension, 2) * (-np.log(10000.0) / dimension))
            encoding = torch.zeros(max_length, dimension)
            encoding[:, 0::2] = torch.sin(positions * frequencies)
            encoding[:, 1::2] = torch.cos(positions * frequencies)
            self.register_buffer("encoding", encoding, persistent=False)

        def forward(self, values: torch.Tensor) -> torch.Tensor:
            return values + self.encoding[: values.shape[1]].unsqueeze(0)

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            channels = x_train.shape[2]
            dimension = 256
            self.input = nn.Sequential(nn.Linear(channels, dimension), nn.LayerNorm(dimension))
            self.position = SinusoidalPositionalEncoding(dimension)
            layer = nn.TransformerEncoderLayer(
                dimension,
                nhead=8,
                dim_feedforward=4 * dimension,
                dropout=0.1,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=3)
            self.dropout = nn.Dropout(0.1)
            self.classifier = nn.Sequential(
                nn.Linear(dimension, dimension // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(dimension // 2, len(labels)),
            )

        def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            embedding = self.forward_features(values)
            return self.classifier(self.dropout(embedding)), embedding

        def forward_features(self, values: torch.Tensor) -> torch.Tensor:
            return self.encoder(self.position(self.input(values))).mean(dim=1)

    class TargetEncoder(nn.Module):
        def __init__(self, input_dimension: int, output_dimension: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(input_dimension),
                nn.Linear(input_dimension, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(512, output_dimension),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(output_dimension, output_dimension),
            )

        def forward_features(self, values: torch.Tensor) -> torch.Tensor:
            return self.net(values)

    def contrastive_loss(
        target_embeddings: torch.Tensor, sensor_embeddings: torch.Tensor
    ) -> torch.Tensor:
        target_embeddings = nn.functional.normalize(target_embeddings, dim=1)
        sensor_embeddings = nn.functional.normalize(sensor_embeddings, dim=1)
        similarity = target_embeddings @ sensor_embeddings.T / 0.07
        diagonal = torch.arange(similarity.shape[0], device=similarity.device)
        return 0.5 * (
            nn.functional.cross_entropy(similarity, diagonal)
            + nn.functional.cross_entropy(similarity.T, diagonal)
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Encoder()
    checkpoint_payload: dict[str, object]
    if spec.target.identifier == "sensor_only":
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=spec.learning_rate, weight_decay=0.0)
        loader = DataLoader(
            TensorDataset(torch.tensor(x_train), torch.tensor(y_train)),
            batch_size=spec.batch_size,
            shuffle=True,
        )
        model.train()
        for _ in range(spec.epochs):
            for batch_values, batch_labels in loader:
                batch_values, batch_labels = batch_values.to(device), batch_labels.to(device)
                logits, _ = model(batch_values)
                loss = nn.functional.cross_entropy(logits, batch_labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        model.eval()
        with torch.no_grad():
            logits, _ = model(torch.tensor(x_test, device=device))
        predictions = logits.argmax(dim=1).cpu().numpy()
        k = min(5, len(labels))
        top_k = logits.topk(k, dim=1).indices.cpu().numpy()
        metrics = _classification_metrics(predictions, top_k, y_test)
        checkpoint_payload = {"model": model.state_dict()}
    else:
        embedding_dimension = 256
        if spec.target.identifier == "learned_class_vector_control":
            sampler = _SmellNetUniqueTargetSampler(y_train.reshape(-1, 1), spec.batch_size)
            learned_input_dimension = int(spec.target.output_dim or 460)
            learned_codebook = nn.Embedding(len(labels), learned_input_dimension).to(device)
            target_encoder = TargetEncoder(learned_input_dimension, embedding_dimension)

            def encode_targets(class_indices: torch.Tensor) -> torch.Tensor:
                return target_encoder.forward_features(learned_codebook(class_indices))

            target_bank_input = torch.arange(len(labels), device=device, dtype=torch.long)
            target_parameters = [*learned_codebook.parameters(), *target_encoder.parameters()]
        elif target_values is not None:
            train_targets = target_values[y_train]
            sampler = _SmellNetUniqueTargetSampler(train_targets, spec.batch_size)
            fixed_targets = torch.tensor(target_values, device=device)
            target_encoder = TargetEncoder(target_values.shape[1], embedding_dimension)

            def encode_targets(class_indices: torch.Tensor) -> torch.Tensor:
                return target_encoder.forward_features(fixed_targets[class_indices])

            target_bank_input = fixed_targets
            target_parameters = list(target_encoder.parameters())
        else:
            raise ValueError(
                f"target-supervised run has no target values: {spec.target.identifier}"
            )

        target_encoder = target_encoder.to(device)
        model = model.to(device)
        optimizer = torch.optim.Adam(
            [*target_parameters, *model.parameters()],
            lr=spec.learning_rate,
            weight_decay=0.0,
        )
        if spec.target.identifier == "learned_class_vector_control":
            loader = DataLoader(
                TensorDataset(torch.tensor(x_train), torch.tensor(y_train)),
                batch_size=spec.batch_size,
                sampler=sampler,
            )
        else:
            loader = DataLoader(
                TensorDataset(torch.tensor(train_targets), torch.tensor(x_train)),
                batch_size=spec.batch_size,
                sampler=sampler,
            )
        model.train()
        for _ in range(spec.epochs):
            for batch in loader:
                if spec.target.identifier == "learned_class_vector_control":
                    batch_values, batch_labels = batch
                    batch_values, batch_labels = batch_values.to(device), batch_labels.to(device)
                    target_embeddings = encode_targets(batch_labels)
                else:
                    batch_targets, batch_values = batch
                    batch_values = batch_values.to(device)
                    batch_targets = batch_targets.to(device)
                    target_embeddings = target_encoder.forward_features(batch_targets)
                sensor_embeddings = model.forward_features(batch_values)
                loss = contrastive_loss(target_embeddings, sensor_embeddings)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*model.parameters(), *target_parameters], 1.0)
                optimizer.step()

        model.eval()
        target_encoder.eval()
        with torch.no_grad():
            sensor_embeddings = model.forward_features(torch.tensor(x_test, device=device))
            sensor_embeddings = nn.functional.normalize(sensor_embeddings, dim=1)
            if spec.target.identifier == "learned_class_vector_control":
                target_bank = target_encoder.forward_features(learned_codebook(target_bank_input))
            else:
                target_bank = target_encoder.forward_features(target_bank_input)
            target_bank = nn.functional.normalize(target_bank, dim=1)
            similarity = sensor_embeddings @ target_bank.T
        predictions = similarity.argmax(dim=1).cpu().numpy()
        k = min(5, len(labels))
        top_k = similarity.topk(k, dim=1).indices.cpu().numpy()
        metrics = _classification_metrics(predictions, top_k, y_test)
        checkpoint_payload = {
            "model": model.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "contrastive_temperature": 0.07,
            "evaluation": "target_bank_cosine_retrieval",
        }
        if spec.target.identifier == "learned_class_vector_control":
            checkpoint_payload["learned_codebook"] = learned_codebook.state_dict()
            checkpoint_payload["learned_class_target_dim"] = int(spec.target.output_dim or 460)
    run_dir = spec.output_dir / spec.identifier / f"seed-{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    torch.save(
        {**checkpoint_payload, "labels": labels, "mean": mean, "scale": scale},
        checkpoint,
    )
    return TrainingResult(metrics=metrics, outputs={"checkpoint": str(checkpoint)}, inputs=inputs)
