"""Single-file research code: angular-frequency calibration of a pretrained SO(2) CNN.

Primary commands (no training from scratch):
    uv run python main.py optimized run --output artifacts/ablation_runs/new_optimized
    uv run python main.py optimized resume --output artifacts/ablation_runs/new_optimized
    uv run python main.py optimized summary --output artifacts/ablation_runs/cutoff_optimized
    uv run python main.py verify summarize --output artifacts/ablation_runs/verification

Historical experiments are retained as explicit subcommands. See --help.
Original source hashes and symbol names: artifacts/reports/source_manifest.json.
Architecture/preprocessing: Gabriele Cesa, UvA DL tutorial, steerable CNNs.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torch.nn.functional as functional
from escnn import gspaces
from escnn import nn as enn
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms
from torchvision.datasets import MNIST, FashionMNIST
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as vision_functional
from torchvision.transforms.functional import rotate

# %% Local output paths

ARTIFACTS_ROOT: Final = Path("artifacts")
RUNS_ROOT: Final = ARTIFACTS_ROOT / "ablation_runs"
REPORTS_ROOT: Final = ARTIFACTS_ROOT / "reports"
TABLES_ROOT: Final = ARTIFACTS_ROOT / "tables"
FIGURES_ROOT: Final = ARTIFACTS_ROOT / "figures"

# %% synthetic: consolidated from main.py

SYNTHETIC_RESULTS_PATH: Final = TABLES_ROOT / "results.csv"

SYNTHETIC_ACCURACY_FIGURE_PATH: Final = FIGURES_ROOT / "figure_accuracy.pdf"

SYNTHETIC_INVARIANCE_FIGURE_PATH: Final = FIGURES_ROOT / "figure_invariance_error.pdf"

# %% SyntheticConfig


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 42
    image_size: int = 28
    number_of_classes: int = 4
    train_samples: int = 4000
    test_samples: int = 2000
    batch_size: int = 128
    epochs: int = 15
    learning_rate: float = 0.001
    noise_std: float = 0.12
    translation_jitter: int = 2


SYNTHETIC_SMOKE_CONFIG: Final = SyntheticConfig(
    train_samples=256, test_samples=128, batch_size=64, epochs=1
)

SYNTHETIC_FULL_CONFIG: Final = SyntheticConfig()

# %% SyntheticResultRow


class SyntheticResultRow(TypedDict):
    model: str
    seed: int
    rotation_degrees: int
    accuracy: float
    invariance_error: float
    parameters: int
    train_seconds: float


# %% synthetic_seed_everything


def synthetic_seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# %% synthetic_select_device


def synthetic_select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# %% synthetic_canonical_shape


def synthetic_canonical_shape(label: int, size: int) -> np.ndarray:
    """Создаёт каноническое бинарное изображение одного из четырёх классов."""
    image = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    match label:
        case 0:
            image[center - 2 : center + 2, 5 : size - 5] = 1.0
        case 1:
            image[5 : size - 5, 6:10] = 1.0
            image[size - 9 : size - 5, 6 : size - 6] = 1.0
        case 2:
            image[5:9, 5 : size - 5] = 1.0
            image[5 : size - 5, center - 2 : center + 2] = 1.0
        case 3:
            image[5:9, 5 : size - 9] = 1.0
            image[5 : center + 2, size - 13 : size - 9] = 1.0
            image[center - 2 : center + 2, 9 : size - 9] = 1.0
            image[center - 2 : size - 5, 9:13] = 1.0
            image[size - 9 : size - 5, 9 : size - 5] = 1.0
        case _:
            raise ValueError(f"Unknown shape label: {label}")
    return image


# %% synthetic_translate_without_wrap


def synthetic_translate_without_wrap(image: np.ndarray, shift_y: int, shift_x: int) -> np.ndarray:
    """Сдвигает изображение, заполняя освободившуюся область нулями."""
    output = np.zeros_like(image)
    height, width = image.shape
    source_y_start = max(0, -shift_y)
    source_y_end = min(height, height - shift_y)
    source_x_start = max(0, -shift_x)
    source_x_end = min(width, width - shift_x)
    target_y_start = max(0, shift_y)
    target_y_end = target_y_start + (source_y_end - source_y_start)
    target_x_start = max(0, shift_x)
    target_x_end = target_x_start + (source_x_end - source_x_start)
    output[target_y_start:target_y_end, target_x_start:target_x_end] = image[
        source_y_start:source_y_end, source_x_start:source_x_end
    ]
    return output


# %% synthetic_generate_dataset


def synthetic_generate_dataset(
    sample_count: int, config: SyntheticConfig, *, rotations: tuple[int, ...], seed_offset: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Генерирует фигуры, метки классов и номера поворотов из группы C4."""
    rng = np.random.default_rng(config.seed + seed_offset)
    images = np.empty((sample_count, 1, config.image_size, config.image_size), dtype=np.float32)
    labels = np.empty(sample_count, dtype=np.int64)
    rotation_ids = np.empty(sample_count, dtype=np.int64)
    for index in range(sample_count):
        label = int(rng.integers(config.number_of_classes))
        rotation_id = int(rotations[index % len(rotations)])
        image = synthetic_canonical_shape(label, config.image_size)
        shift_y = int(rng.integers(-config.translation_jitter, config.translation_jitter + 1))
        shift_x = int(rng.integers(-config.translation_jitter, config.translation_jitter + 1))
        image = synthetic_translate_without_wrap(image, shift_y, shift_x)
        image = np.rot90(image, k=rotation_id).copy()
        intensity = float(rng.uniform(0.75, 1.25))
        noise = rng.normal(0.0, config.noise_std, image.shape).astype(np.float32)
        image = np.clip(intensity * image + noise, 0.0, 1.0)
        images[index, 0] = image
        labels[index] = label
        rotation_ids[index] = rotation_id
    permutation = rng.permutation(sample_count)
    return (images[permutation], labels[permutation], rotation_ids[permutation])


# %% synthetic_make_loaders


def synthetic_make_loaders(config: SyntheticConfig) -> tuple[DataLoader, DataLoader]:
    """Обучение использует одну ориентацию, тест использует всю группу C4."""
    train_x, train_y, train_r = synthetic_generate_dataset(
        config.train_samples, config, rotations=(0,), seed_offset=0
    )
    test_x, test_y, test_r = synthetic_generate_dataset(
        config.test_samples, config, rotations=(0, 1, 2, 3), seed_offset=1
    )
    train_dataset = TensorDataset(
        torch.from_numpy(train_x), torch.from_numpy(train_y), torch.from_numpy(train_r)
    )
    test_dataset = TensorDataset(
        torch.from_numpy(test_x), torch.from_numpy(test_y), torch.from_numpy(test_r)
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, generator=generator
    )
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
    return (train_loader, test_loader)


# %% SyntheticSmallCNN


class SyntheticSmallCNN(nn.Module):
    """Обычная CNN, используемая как общий обучаемый backbone."""

    def __init__(self, number_of_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(32, number_of_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs).flatten(start_dim=1)
        return self.classifier(features)


# %% SyntheticC4InvariantCNN


class SyntheticC4InvariantCNN(nn.Module):
    """Инвариантная модель, полученная усреднением предсказаний по C4.

    Для любого поворота ``h`` из C4 выполняется

        F(h x) = 1/|C4| sum_g backbone(g h x) = F(x).

    Эта конструкция служит первым проверяемым baseline. В дальнейшем её можно
    заменить внутренними C4- или SE(2)-эквивариантными слоями.
    """

    def __init__(self, number_of_classes: int) -> None:
        super().__init__()
        self.backbone = SyntheticSmallCNN(number_of_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        orbit_logits = [
            self.backbone(torch.rot90(inputs, k=rotation_id, dims=(-2, -1)))
            for rotation_id in range(4)
        ]
        return torch.stack(orbit_logits, dim=0).mean(dim=0)


# %% synthetic_make_model


def synthetic_make_model(model_name: str, config: SyntheticConfig) -> nn.Module:
    match model_name:
        case "cnn":
            return SyntheticSmallCNN(config.number_of_classes)
        case "c4_invariant":
            return SyntheticC4InvariantCNN(config.number_of_classes)
        case _:
            raise ValueError(f"Unknown model: {model_name}")


# %% synthetic_count_parameters


def synthetic_count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# %% synthetic_train_model


def synthetic_train_model(
    model: nn.Module, train_loader: DataLoader, config: SyntheticConfig, device: torch.device
) -> float:
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.CrossEntropyLoss()
    started_at = time.perf_counter()
    for epoch in range(config.epochs):
        loss_sum = 0.0
        sample_count = 0
        for inputs, labels, _ in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * labels.shape[0]
            sample_count += labels.shape[0]
        mean_loss = loss_sum / max(sample_count, 1)
        print(f"epoch={epoch + 1:02d}/{config.epochs:02d} loss={mean_loss:.5f}")
    return time.perf_counter() - started_at


# %% synthetic_invariance_error


@torch.no_grad()
def synthetic_invariance_error(model: nn.Module, inputs: torch.Tensor) -> float:
    """Средняя относительная ошибка F(gx) = F(x) по ненулевым g из C4."""
    reference = model(inputs)
    denominator = reference.norm(dim=1).clamp_min(1e-08)
    errors: list[torch.Tensor] = []
    for rotation_id in range(1, 4):
        transformed = torch.rot90(inputs, k=rotation_id, dims=(-2, -1))
        transformed_logits = model(transformed)
        relative_error = (transformed_logits - reference).norm(dim=1) / denominator
        errors.append(relative_error)
    return float(torch.cat(errors).mean().item())


# %% synthetic_evaluate_by_rotation


@torch.no_grad()
def synthetic_evaluate_by_rotation(
    model: nn.Module, test_loader: DataLoader, device: torch.device
) -> tuple[dict[int, float], float]:
    model.eval()
    correct = {rotation_id: 0 for rotation_id in range(4)}
    totals = {rotation_id: 0 for rotation_id in range(4)}
    error_sum = 0.0
    batch_count = 0
    for inputs, labels, rotation_ids in test_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        logits = model(inputs)
        predictions = logits.argmax(dim=1)
        for rotation_id in range(4):
            mask = rotation_ids == rotation_id
            mask_device = mask.to(device)
            correct[rotation_id] += int(
                (predictions[mask_device] == labels[mask_device]).sum().item()
            )
            totals[rotation_id] += int(mask.sum().item())
        error_sum += synthetic_invariance_error(model, inputs)
        batch_count += 1
    accuracy = {
        rotation_id: correct[rotation_id] / max(totals[rotation_id], 1) for rotation_id in range(4)
    }
    return (accuracy, error_sum / max(batch_count, 1))


# %% synthetic_run_single_model


def synthetic_run_single_model(
    model_name: str, config: SyntheticConfig, device: torch.device
) -> list[SyntheticResultRow]:
    print(f"\nmodel={model_name} device={device}")
    synthetic_seed_everything(config.seed)
    train_loader, test_loader = synthetic_make_loaders(config)
    model = synthetic_make_model(model_name, config)
    train_seconds = synthetic_train_model(model, train_loader, config, device)
    accuracy, error = synthetic_evaluate_by_rotation(model, test_loader, device)
    parameter_count = synthetic_count_parameters(model)
    return [
        SyntheticResultRow(
            model=model_name,
            seed=config.seed,
            rotation_degrees=rotation_id * 90,
            accuracy=accuracy[rotation_id],
            invariance_error=error,
            parameters=parameter_count,
            train_seconds=train_seconds,
        )
        for rotation_id in range(4)
    ]


# %% synthetic_run_suite


def synthetic_run_suite(config: SyntheticConfig) -> list[SyntheticResultRow]:
    synthetic_seed_everything(config.seed)
    device = synthetic_select_device()
    rows: list[SyntheticResultRow] = []
    for model_name in ("cnn", "c4_invariant"):
        rows.extend(synthetic_run_single_model(model_name, config, device))
    synthetic_write_results(rows, SYNTHETIC_RESULTS_PATH)
    return rows


# %% synthetic_write_results


def synthetic_write_results(rows: list[SyntheticResultRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(SyntheticResultRow.__annotations__.keys())
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}")


# %% synthetic_read_results


def synthetic_read_results(path: Path) -> list[SyntheticResultRow]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist; run `python main.py synthetic train` first"
        )
    rows: list[SyntheticResultRow] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        for raw_row in csv.DictReader(file):
            rows.append(
                SyntheticResultRow(
                    model=raw_row["model"],
                    seed=int(raw_row["seed"]),
                    rotation_degrees=int(raw_row["rotation_degrees"]),
                    accuracy=float(raw_row["accuracy"]),
                    invariance_error=float(raw_row["invariance_error"]),
                    parameters=int(raw_row["parameters"]),
                    train_seconds=float(raw_row["train_seconds"]),
                )
            )
    return rows


# %% synthetic_make_figures


def synthetic_make_figures(rows: list[SyntheticResultRow]) -> None:
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "Figure generation requires matplotlib: `python -m pip install matplotlib`"
        ) from error
    model_names = sorted({row["model"] for row in rows})
    plt.figure(figsize=(6.4, 4.0))
    for model_name in model_names:
        model_rows = sorted(
            (row for row in rows if row["model"] == model_name),
            key=lambda row: row["rotation_degrees"],
        )
        angles = np.asarray([row["rotation_degrees"] for row in model_rows], dtype=np.int64)
        accuracy = np.asarray([row["accuracy"] for row in model_rows], dtype=np.float64)
        plt.plot(angles, accuracy, marker="o", label=model_name)
    plt.xlabel("Rotation, degrees")
    plt.ylabel("Accuracy")
    plt.xticks([0, 90, 180, 270])
    plt.ylim(0.0, 1.02)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(SYNTHETIC_ACCURACY_FIGURE_PATH, bbox_inches="tight")
    plt.close()
    errors = np.asarray(
        [
            next(row["invariance_error"] for row in rows if row["model"] == model_name)
            for model_name in model_names
        ],
        dtype=np.float64,
    )
    errors = np.maximum(errors, 1e-12)
    plt.figure(figsize=(5.5, 3.8))
    plt.bar(model_names, errors)
    plt.yscale("log")
    plt.ylabel("Relative invariance error")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(SYNTHETIC_INVARIANCE_FIGURE_PATH, bbox_inches="tight")
    plt.close()
    print(f"saved {SYNTHETIC_ACCURACY_FIGURE_PATH}")
    print(f"saved {SYNTHETIC_INVARIANCE_FIGURE_PATH}")


# %% synthetic_run_checks


def synthetic_run_checks() -> None:
    config = SYNTHETIC_SMOKE_CONFIG
    synthetic_seed_everything(config.seed)
    for label in range(config.number_of_classes):
        shape = synthetic_canonical_shape(label, config.image_size)
        assert shape.shape == (config.image_size, config.image_size)
        assert shape.dtype == np.float32
        assert 0.0 <= float(shape.min()) <= float(shape.max()) <= 1.0
    inputs = torch.randn(3, 1, config.image_size, config.image_size)
    for model_name in ("cnn", "c4_invariant"):
        model = synthetic_make_model(model_name, config)
        output = model(inputs)
        assert output.shape == (3, config.number_of_classes)
        assert torch.isfinite(output).all()
    invariant_model = synthetic_make_model("c4_invariant", config).eval()
    error = synthetic_invariance_error(invariant_model, inputs)
    assert error < 1e-05, error
    print(f"checks passed; C4 invariance error={error:.3e}")


# %% synthetic_parse_args


def synthetic_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Historical C4 baseline on synthetic shapes. Use: python main.py synthetic {check,smoke,train,figures,all}"
    )
    parser.add_argument(
        "command", nargs="?", default="smoke", choices=("smoke", "train", "figures", "all", "check")
    )
    return parser.parse_args()


# %% synthetic_main


def synthetic_main() -> None:
    args = synthetic_parse_args()
    match args.command:
        case "smoke":
            rows = synthetic_run_suite(SYNTHETIC_SMOKE_CONFIG)
            synthetic_make_figures(rows)
        case "train":
            synthetic_run_suite(SYNTHETIC_FULL_CONFIG)
        case "figures":
            synthetic_make_figures(synthetic_read_results(SYNTHETIC_RESULTS_PATH))
        case "all":
            rows = synthetic_run_suite(SYNTHETIC_FULL_CONFIG)
            synthetic_make_figures(rows)
        case "check":
            synthetic_run_checks()
        case _:
            raise ValueError(f"Unknown command: {args.command}")


# %% synthetic: command-line entry point


def synthetic_cli() -> None:
    synthetic_main()


# %% learned: consolidated from learnable_cutoff.py

LearnedModelName = Literal["cnn", "so2_fixed", "so2_learned"]

LEARNED_DATA_ROOT: Final = Path(".data")

LEARNED_RESULTS_PATH: Final = TABLES_ROOT / "learnable_cutoff_results.csv"

LEARNED_ACCURACY_FIGURE_PATH: Final = FIGURES_ROOT / "learnable_cutoff_accuracy.pdf"

LEARNED_BANDLIMIT_FIGURE_PATH: Final = FIGURES_ROOT / "learnable_cutoff_bandlimits.pdf"

# %% LearnedConfig


@dataclass(frozen=True)
class LearnedConfig:
    seed: int = 42
    train_samples: int = 12000
    test_samples: int = 4000
    batch_size: int = 64
    epochs: int = 8
    learning_rate: float = 0.002
    bandlimit_learning_rate: float = 0.05
    weight_decay: float = 1e-05
    max_frequency: int = 4
    hidden_fields: int = 4
    angular_samples: int = 16
    kernel_size: int = 5
    initial_bandlimit: float = 4.0
    gate_temperature_start: float = 0.8
    gate_temperature_end: float = 0.15
    cutoff_penalty: float = 0.02
    rotation_degrees: float = 180.0
    workers: int = 0


LEARNED_SMOKE_CONFIG: Final = LearnedConfig(
    train_samples=512,
    test_samples=512,
    batch_size=64,
    epochs=1,
    hidden_fields=2,
    angular_samples=12,
    max_frequency=3,
    initial_bandlimit=3.0,
)

LEARNED_FULL_CONFIG: Final = LearnedConfig()

# %% LearnedResultRow


class LearnedResultRow(TypedDict):
    model: str
    seed: int
    angle: int
    accuracy: float
    invariance_error: float
    parameters: int
    effective_basis: float
    bandlimit_1: float
    bandlimit_2: float
    train_seconds: float


# %% learned_seed_everything


def learned_seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# %% learned_select_device


def learned_select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# %% learned_dataset_subset


def learned_dataset_subset(dataset: Dataset[Any], count: int, seed: int) -> Dataset[Any]:
    dataset_size = cast(Any, dataset).__len__()
    if count >= dataset_size:
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_size, generator=generator)[:count].tolist()
    return Subset(dataset, indices)


# %% learned_make_loaders


def learned_make_loaders(config: LearnedConfig) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Load FashionMNIST and add continuous rotation augmentation to training."""
    train_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.RandomRotation(
                degrees=config.rotation_degrees,
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=0,
            ),
            transforms.Normalize((0.286,), (0.353,)),
        ]
    )
    test_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.286,), (0.353,))]
    )
    train_data = datasets.FashionMNIST(
        root=LEARNED_DATA_ROOT, train=True, transform=train_transform, download=True
    )
    test_data = datasets.FashionMNIST(
        root=LEARNED_DATA_ROOT, train=False, transform=test_transform, download=True
    )
    train_data = learned_dataset_subset(train_data, config.train_samples, config.seed)
    test_data = learned_dataset_subset(test_data, config.test_samples, config.seed + 1)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        generator=generator,
    )
    test_loader = DataLoader(
        test_data, batch_size=config.batch_size, shuffle=False, num_workers=config.workers
    )
    return (train_loader, test_loader)


# %% LearnedLearnableBandlimitR2Conv


class LearnedLearnableBandlimitR2Conv(enn.R2Conv):
    """R2Conv with a differentiable low-pass gate over angular harmonics.

    Each basis coefficient has metadata ``irrep:frequency``. A single learned
    scalar ``bandlimit_parameter`` controls a monotone gate over these
    frequencies. Multiplying basis coefficients by scalars keeps the kernel in
    the same equivariant vector space, so the continuous steerability
    constraint is preserved.
    """

    max_frequency: int
    bandlimit_parameter: nn.Parameter
    gate_temperature: torch.Tensor
    basis_frequencies: torch.Tensor

    def __init__(
        self,
        in_type: enn.FieldType,
        out_type: enn.FieldType,
        kernel_size: int,
        *,
        max_frequency: int,
        initial_bandlimit: float,
        temperature: float,
        padding: int,
    ) -> None:
        self.max_frequency = max_frequency

        def all_frequencies(_radius: float) -> int:
            return max_frequency

        super().__init__(
            in_type,
            out_type,
            kernel_size=kernel_size,
            padding=padding,
            frequencies_cutoff=all_frequencies,
            initialize=True,
        )
        basis_info = list(self.basisexpansion.get_basis_info())
        frequencies = torch.tensor(
            [float(info["irrep:frequency"]) for info in basis_info], dtype=self.weights.dtype
        )
        self.register_buffer("basis_frequencies", frequencies, persistent=True)
        self.register_buffer(
            "gate_temperature",
            torch.tensor(float(temperature), dtype=self.weights.dtype),
            persistent=True,
        )
        self.bandlimit_parameter = nn.Parameter(
            torch.tensor(float(initial_bandlimit), dtype=self.weights.dtype)
        )

    def bandlimit(self) -> torch.Tensor:
        return self.bandlimit_parameter.clamp(0.0, float(self.max_frequency + 1))

    def frequency_gates(self) -> torch.Tensor:
        temperature = self.gate_temperature.clamp_min(0.0001)
        gates = torch.sigmoid((self.bandlimit() - self.basis_frequencies) / temperature)
        return torch.where(self.basis_frequencies == 0, torch.ones_like(gates), gates)

    def set_temperature(self, temperature: float) -> None:
        self.gate_temperature.fill_(float(temperature))

    def expected_basis_size(self) -> torch.Tensor:
        return self.frequency_gates().sum()

    def active_basis_size(self, threshold: float = 0.5) -> int:
        return int((self.frequency_gates().detach() >= threshold).sum().item())

    def cutoff_regularizer(self) -> torch.Tensor:
        """Fraction of non-zero-frequency basis elements expected to stay active."""
        nonzero = self.basis_frequencies > 0
        if not bool(nonzero.any()):
            return self.weights.new_zeros(())
        return self.frequency_gates()[nonzero].mean()

    def expand_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        gated_weights = self.weights * self.frequency_gates()
        expanded_filter = self.basisexpansion(gated_weights)
        expanded_filter = expanded_filter.reshape(
            expanded_filter.shape[0], expanded_filter.shape[1], *(self.kernel_size,) * self.d
        )
        expanded_bias = (
            cast(torch.Tensor, None)
            if self.bias is None
            else cast(torch.Tensor, self.bias_expansion) @ self.bias
        )
        return (expanded_filter, expanded_bias)


# %% LearnedStandardCNN


class LearnedStandardCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ELU(),
            nn.Conv2d(16, 24, kernel_size=5, padding=2),
            nn.ELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(24, 10),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.network(inputs))

    def cutoff_regularizer(self) -> torch.Tensor:
        return next(self.parameters()).new_zeros(())

    def bandlimit_summary(self) -> tuple[float, float, float]:
        return (math.nan, math.nan, math.nan)

    def set_gate_temperature(self, _temperature: float) -> None:
        return


# %% LearnedSO2SteerableCNN


class LearnedSO2SteerableCNN(nn.Module):
    """Small SO(2)-steerable classifier with fixed or learnable bandlimits."""

    def __init__(self, config: LearnedConfig, *, learnable_cutoff: bool) -> None:
        super().__init__()
        self.learnable_cutoff = learnable_cutoff
        self.gspace = gspaces.rot2dOnR2(N=-1, maximum_frequency=config.max_frequency)
        group = self.gspace.fibergroup
        irrep_ids = [representation.id for representation in group.irreps()]
        self.input_type = enn.FieldType(self.gspace, [group.trivial_representation])
        self.activation_1 = enn.FourierELU(
            self.gspace,
            config.hidden_fields,
            irreps=irrep_ids,
            N=config.angular_samples,
            inplace=False,
        )
        hidden_type = cast(enn.FieldType, self.activation_1.in_type)
        self.activation_2 = enn.FourierELU(
            self.gspace,
            config.hidden_fields,
            irreps=irrep_ids,
            N=config.angular_samples,
            inplace=False,
        )
        assert hidden_type == self.activation_2.in_type
        padding = config.kernel_size // 2
        if learnable_cutoff:
            self.conv_1: enn.R2Conv = LearnedLearnableBandlimitR2Conv(
                self.input_type,
                hidden_type,
                config.kernel_size,
                max_frequency=config.max_frequency,
                initial_bandlimit=config.initial_bandlimit,
                temperature=config.gate_temperature_start,
                padding=padding,
            )
            self.conv_2: enn.R2Conv = LearnedLearnableBandlimitR2Conv(
                hidden_type,
                hidden_type,
                config.kernel_size,
                max_frequency=config.max_frequency,
                initial_bandlimit=config.initial_bandlimit,
                temperature=config.gate_temperature_start,
                padding=padding,
            )
        else:
            self.conv_1 = enn.R2Conv(
                self.input_type,
                hidden_type,
                kernel_size=config.kernel_size,
                padding=padding,
                frequencies_cutoff=lambda _radius: config.max_frequency,
            )
            self.conv_2 = enn.R2Conv(
                hidden_type,
                hidden_type,
                kernel_size=config.kernel_size,
                padding=padding,
                frequencies_cutoff=lambda _radius: config.max_frequency,
            )
        self.invariant_pool = enn.NormPool(hidden_type)
        invariant_type = cast(enn.FieldType, self.invariant_pool.out_type)
        self.classifier = nn.Linear(invariant_type.size, 10)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.input_type(inputs)
        features = self.activation_1(self.conv_1(features))
        features = self.activation_2(self.conv_2(features))
        invariant = self.invariant_pool(features).tensor
        invariant = invariant.mean(dim=(-2, -1))
        return self.classifier(invariant)

    def learnable_layers(self) -> list[LearnedLearnableBandlimitR2Conv]:
        if not self.learnable_cutoff:
            return []
        return [
            cast(LearnedLearnableBandlimitR2Conv, self.conv_1),
            cast(LearnedLearnableBandlimitR2Conv, self.conv_2),
        ]

    def cutoff_regularizer(self) -> torch.Tensor:
        layers = self.learnable_layers()
        if not layers:
            return next(self.parameters()).new_zeros(())
        return torch.stack([layer.cutoff_regularizer() for layer in layers]).mean()

    def set_gate_temperature(self, temperature: float) -> None:
        for layer in self.learnable_layers():
            layer.set_temperature(temperature)

    def bandlimit_summary(self) -> tuple[float, float, float]:
        layers = self.learnable_layers()
        if not layers:
            basis_size = float(
                self.conv_1.basisexpansion.dimension() + self.conv_2.basisexpansion.dimension()
            )
            return (math.nan, math.nan, basis_size)
        bandlimits = [float(layer.bandlimit().detach().cpu()) for layer in layers]
        effective_basis = sum(float(layer.expected_basis_size().detach().cpu()) for layer in layers)
        return (bandlimits[0], bandlimits[1], effective_basis)


# %% learned_make_model


def learned_make_model(model_name: LearnedModelName, config: LearnedConfig) -> nn.Module:
    match model_name:
        case "cnn":
            return LearnedStandardCNN()
        case "so2_fixed":
            return LearnedSO2SteerableCNN(config, learnable_cutoff=False)
        case "so2_learned":
            return LearnedSO2SteerableCNN(config, learnable_cutoff=True)


# %% learned_cosine_temperature


def learned_cosine_temperature(config: LearnedConfig, epoch: int) -> float:
    if config.epochs <= 1:
        return config.gate_temperature_end
    progress = epoch / (config.epochs - 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return (
        config.gate_temperature_end
        + (config.gate_temperature_start - config.gate_temperature_end) * cosine
    )


# %% learned_count_parameters


def learned_count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# %% learned_train_model


def learned_train_model(
    model: nn.Module, loader: DataLoader[Any], config: LearnedConfig, device: torch.device
) -> float:
    model.to(device)
    bandlimit_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.endswith("bandlimit_parameter")
    ]
    bandlimit_parameter_ids = {id(parameter) for parameter in bandlimit_parameters}
    network_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in bandlimit_parameter_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": network_parameters,
                "lr": config.learning_rate,
                "weight_decay": config.weight_decay,
            },
            {
                "params": bandlimit_parameters,
                "lr": config.bandlimit_learning_rate,
                "weight_decay": 0.0,
            },
        ]
    )
    started_at = time.perf_counter()
    for epoch in range(config.epochs):
        model.train()
        temperature = learned_cosine_temperature(config, epoch)
        cast(Any, model).set_gate_temperature(temperature)
        total_loss = 0.0
        total_task_loss = 0.0
        sample_count = 0
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            task_loss = functional.cross_entropy(logits, labels)
            cutoff_loss = cast(Any, model).cutoff_regularizer()
            loss = task_loss + config.cutoff_penalty * cutoff_loss
            loss.backward()
            optimizer.step()
            batch_size = labels.shape[0]
            total_loss += float(loss.detach()) * batch_size
            total_task_loss += float(task_loss.detach()) * batch_size
            sample_count += batch_size
        bandlimit_1, bandlimit_2, effective_basis = cast(Any, model).bandlimit_summary()
        print(
            f"epoch={epoch + 1:02d}/{config.epochs:02d} loss={total_loss / sample_count:.4f} task={total_task_loss / sample_count:.4f} temperature={temperature:.3f} bandlimits=({bandlimit_1:.2f}, {bandlimit_2:.2f}) basis={effective_basis:.1f}"
        )
    return time.perf_counter() - started_at


# %% learned_rotate_batch


def learned_rotate_batch(inputs: torch.Tensor, angle: float) -> torch.Tensor:
    if angle % 90 == 0:
        return torch.rot90(inputs, int(angle / 90), (-2, -1))
    return vision_functional.rotate(
        inputs,
        angle=angle,
        interpolation=transforms.InterpolationMode.BILINEAR,
        fill=[-0.286 / 0.353],
    )


# %% learned_evaluate_at_angle


@torch.no_grad()
def learned_evaluate_at_angle(
    model: nn.Module, loader: DataLoader[Any], device: torch.device, angle: float
) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    difference_sum = 0.0
    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        rotated = learned_rotate_batch(inputs, angle)
        reference_logits = model(inputs)
        rotated_logits = model(rotated)
        predictions = rotated_logits.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += labels.shape[0]
        denominator = reference_logits.norm(dim=1).clamp_min(1e-08)
        relative_error = (rotated_logits - reference_logits).norm(dim=1) / denominator
        difference_sum += float(relative_error.sum().item())
    return (correct / max(total, 1), difference_sum / max(total, 1))


# %% learned_run_model


def learned_run_model(
    model_name: LearnedModelName,
    config: LearnedConfig,
    train_loader: DataLoader[Any],
    test_loader: DataLoader[Any],
    device: torch.device,
) -> list[LearnedResultRow]:
    print(f"\nmodel={model_name} device={device}")
    learned_seed_everything(config.seed)
    model = learned_make_model(model_name, config)
    train_seconds = learned_train_model(model, train_loader, config, device)
    parameters = learned_count_parameters(model)
    bandlimit_1, bandlimit_2, effective_basis = cast(Any, model).bandlimit_summary()
    rows: list[LearnedResultRow] = []
    for angle in (0, 30, 60, 90, 120, 150):
        accuracy, error = learned_evaluate_at_angle(model, test_loader, device, float(angle))
        rows.append(
            LearnedResultRow(
                model=model_name,
                seed=config.seed,
                angle=angle,
                accuracy=accuracy,
                invariance_error=error,
                parameters=parameters,
                effective_basis=effective_basis,
                bandlimit_1=bandlimit_1,
                bandlimit_2=bandlimit_2,
                train_seconds=train_seconds,
            )
        )
        print(f"angle={angle:3d} accuracy={accuracy:.4f} invariance_error={error:.4e}")
    return rows


# %% learned_run_suite


def learned_run_suite(
    config: LearnedConfig, models: Sequence[LearnedModelName]
) -> list[LearnedResultRow]:
    learned_seed_everything(config.seed)
    train_loader, test_loader = learned_make_loaders(config)
    device = learned_select_device()
    rows: list[LearnedResultRow] = []
    for model_name in models:
        train_loader, test_loader = learned_make_loaders(config)
        rows.extend(learned_run_model(model_name, config, train_loader, test_loader, device))
    learned_write_results(rows, LEARNED_RESULTS_PATH)
    return rows


# %% learned_write_results


def learned_write_results(rows: Iterable[LearnedResultRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LearnedResultRow.__annotations__.keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}")


# %% learned_read_results


def learned_read_results(path: Path) -> list[LearnedResultRow]:
    rows: list[LearnedResultRow] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        for raw in csv.DictReader(file):
            rows.append(
                LearnedResultRow(
                    model=raw["model"],
                    seed=int(raw["seed"]),
                    angle=int(raw["angle"]),
                    accuracy=float(raw["accuracy"]),
                    invariance_error=float(raw["invariance_error"]),
                    parameters=int(raw["parameters"]),
                    effective_basis=float(raw["effective_basis"]),
                    bandlimit_1=float(raw["bandlimit_1"]),
                    bandlimit_2=float(raw["bandlimit_2"]),
                    train_seconds=float(raw["train_seconds"]),
                )
            )
    return rows


# %% learned_make_figures


def learned_make_figures(rows: Sequence[LearnedResultRow]) -> None:
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    model_names = list(dict.fromkeys(row["model"] for row in rows))
    colors = {"cnn": "#C53B3B", "so2_fixed": "#5B4BDB", "so2_learned": "#16845B"}
    plt.figure(figsize=(6.4, 4.0))
    for model_name in model_names:
        selected = sorted(
            (row for row in rows if row["model"] == model_name), key=lambda row: row["angle"]
        )
        angles = np.asarray([row["angle"] for row in selected], dtype=np.int64)
        accuracies = np.asarray([row["accuracy"] for row in selected], dtype=np.float64)
        plt.plot(angles, accuracies, marker="o", label=model_name, color=colors.get(model_name))
    plt.xlabel("Test rotation, degrees")
    plt.ylabel("Accuracy")
    plt.xticks([0, 30, 60, 90, 120, 150])
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(LEARNED_ACCURACY_FIGURE_PATH, bbox_inches="tight")
    plt.close()
    learned = next((row for row in rows if row["model"] == "so2_learned"), None)
    if learned is not None:
        plt.figure(figsize=(4.8, 3.7))
        plt.bar(
            ["layer 1", "layer 2"],
            [learned["bandlimit_1"], learned["bandlimit_2"]],
            color=["#5B4BDB", "#16845B"],
        )
        plt.ylabel("Learned angular bandlimit")
        plt.ylim(0, max(5.0, learned["bandlimit_1"] + 0.5, learned["bandlimit_2"] + 0.5))
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(LEARNED_BANDLIMIT_FIGURE_PATH, bbox_inches="tight")
        plt.close()
    print(f"saved {LEARNED_ACCURACY_FIGURE_PATH}")
    if learned is not None:
        print(f"saved {LEARNED_BANDLIMIT_FIGURE_PATH}")


# %% learned_run_checks


def learned_run_checks() -> None:
    config = LEARNED_SMOKE_CONFIG
    learned_seed_everything(config.seed)
    model = LearnedSO2SteerableCNN(config, learnable_cutoff=True)
    inputs = torch.randn(2, 1, 28, 28)
    outputs = model(inputs)
    assert outputs.shape == (2, 10)
    assert torch.isfinite(outputs).all()
    layers = model.learnable_layers()
    assert len(layers) == 2
    for layer in layers:
        assert layer.frequency_gates().shape == layer.weights.shape
        assert torch.all(layer.frequency_gates() >= 0)
        assert torch.all(layer.frequency_gates() <= 1)
        assert layer.bandlimit().requires_grad
    loss = outputs.square().mean() + config.cutoff_penalty * model.cutoff_regularizer()
    loss.backward()
    for layer in layers:
        assert layer.bandlimit_parameter.grad is not None
        assert torch.isfinite(layer.bandlimit_parameter.grad).all()
    bandlimits = [float(layer.bandlimit().detach()) for layer in layers]
    print(f"checks passed; initial bandlimits={bandlimits}")


# %% learned_parse_args


def learned_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Learnable angular bandlimits for SO(2)-steerable CNNs.\n\nResearch question\n-----------------\nCan every equivariant convolutional layer learn the smallest angular Fourier\nbandwidth it needs while preserving the steerable kernel constraint?\n\nThe experiment compares:\n\n* a conventional CNN;\n* a fixed-bandwidth SO(2)-steerable CNN;\n* the same SO(2)-steerable CNN with a learnable monotone frequency gate.\n\nExamples\n--------\n    uv run python main.py learned check\n    uv run python main.py learned smoke\n    uv run python main.py learned train\n    uv run python main.py learned figures\n    uv run python main.py learned all"
    )
    parser.add_argument(
        "command", nargs="?", default="smoke", choices=("check", "smoke", "train", "figures", "all")
    )
    parser.add_argument(
        "--model", choices=("cnn", "so2_fixed", "so2_learned", "all"), default="all"
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--test-samples", type=int)
    parser.add_argument("--cutoff-penalty", type=float)
    return parser.parse_args()


# %% learned_selected_models


def learned_selected_models(value: str) -> tuple[LearnedModelName, ...]:
    match value:
        case "cnn":
            return ("cnn",)
        case "so2_fixed":
            return ("so2_fixed",)
        case "so2_learned":
            return ("so2_learned",)
        case "all":
            return ("cnn", "so2_fixed", "so2_learned")
        case _:
            raise ValueError(value)


# %% learned_override_config


def learned_override_config(config: LearnedConfig, args: argparse.Namespace) -> LearnedConfig:
    updates: dict[str, Any] = {}
    for name in ("epochs", "train_samples", "test_samples", "cutoff_penalty"):
        value = getattr(args, name)
        if value is not None:
            updates[name] = value
    return replace(config, **updates)


# %% learned_main


def learned_main() -> None:
    args = learned_parse_args()
    models = learned_selected_models(args.model)
    match args.command:
        case "check":
            learned_run_checks()
        case "smoke":
            config = learned_override_config(LEARNED_SMOKE_CONFIG, args)
            smoke_models: tuple[LearnedModelName, ...] = (
                ("so2_learned",) if args.model == "all" else models
            )
            rows = learned_run_suite(config, smoke_models)
            learned_make_figures(rows)
        case "train":
            config = learned_override_config(LEARNED_FULL_CONFIG, args)
            learned_run_suite(config, models)
        case "figures":
            learned_make_figures(learned_read_results(LEARNED_RESULTS_PATH))
        case "all":
            config = learned_override_config(LEARNED_FULL_CONFIG, args)
            rows = learned_run_suite(config, models)
            learned_make_figures(rows)


# %% learned: command-line entry point


def learned_cli() -> None:
    learned_main()


# %% ablation: consolidated from cutoff_ablation.py

# %% AblationSettings


@dataclass
class AblationSettings:
    device: str = "auto"
    seeds: tuple[int, ...] = (42, 43)
    train_size: int = 2000
    val_size: int = 600
    test_size: int = 1000
    epochs: int = 6
    batch: int = 64
    calibration_steps: int = 60
    fields: int = 4
    maximum: int = 4
    threads: int = 1


# %% ablation_select_device


def ablation_select_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA unavailable. Select a GPU runtime and install the cuda group.")
    return torch.device(value)


# %% ablation_synchronize


def ablation_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# %% ablation_data


def ablation_data(cfg: AblationSettings, seed: int) -> tuple[torch.Tensor, ...]:
    train = FashionMNIST(".data", train=True, download=True)
    test = FashionMNIST(".data", train=False, download=True)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(train), generator=generator)
    test_order = torch.randperm(len(test), generator=generator)[: cfg.test_size]
    tr, va = (order[: cfg.train_size], order[cfg.train_size : cfg.train_size + cfg.val_size])

    def images(source: Any, indices: torch.Tensor) -> torch.Tensor:
        values = source.data[indices].float().unsqueeze(1) / 255
        return (F.pad(values, (4, 5, 4, 5)) - 0.286) / 0.353

    return (
        images(train, tr),
        train.targets[tr],
        images(train, va),
        train.targets[va],
        images(test, test_order),
        test.targets[test_order],
    )


# %% AblationRadialConv


class AblationRadialConv(enn.R2Conv):
    shell_masks: torch.Tensor
    radius_grid: torch.Tensor
    bias_expansion: torch.Tensor

    def __init__(self, source: Any) -> None:
        super().__init__(source.in_type, source.out_type, 5, padding=2, initialize=False)
        self.weights.data.copy_(source.weights.data)
        assert self.bias is not None
        self.bias.data.copy_(source.bias.data)
        info = list(self.basisexpansion.get_basis_info())
        shells = sorted({(float(a["radius"]), float(a["sigma"])) for a in info})
        self.shells = shells
        self.shift = nn.Parameter(torch.zeros(len(shells)))
        self.width = nn.Parameter(torch.zeros(len(shells)))
        self.register_buffer(
            "shell_masks",
            torch.tensor(
                [
                    [float((float(a["radius"]), float(a["sigma"])) == shell) for a in info]
                    for shell in shells
                ]
            ),
        )
        axis = torch.arange(-2, 3, dtype=torch.float32)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("radius_grid", (xx.square() + yy.square()).sqrt())

    def expand_parameters(self) -> Any:
        assert self.out_type is not None and self.in_type is not None and (self.bias is not None)
        kernels = []
        for index, (radius, sigma) in enumerate(self.shells):
            kernel = self.basisexpansion(self.weights * self.shell_masks[index])
            kernel = kernel.reshape(self.out_type.size, self.in_type.size, 5, 5)
            if radius > 0:
                new_radius = radius + 0.25 * self.shift[index].tanh()
                new_sigma = sigma * (1 + 0.25 * self.width[index].tanh())
                log_ratio = ((self.radius_grid - radius) / sigma).square() / 2
                log_ratio = log_ratio - ((self.radius_grid - new_radius) / new_sigma).square() / 2
                kernel = kernel * log_ratio.clamp(-6, 6).exp()
            kernels.append(kernel)
        return (torch.stack(kernels).sum(0), self.bias_expansion @ self.bias)


# %% AblationNetwork


class AblationNetwork(nn.Module):
    layers: Any
    mask: torch.Tensor

    def __init__(
        self, cfg: AblationSettings, kind: str = "default", fields: int | None = None
    ) -> None:
        super().__init__()
        fields = cfg.fields if fields is None else fields
        self.kind = kind
        self.space = gspaces.rot2dOnR2(N=-1, maximum_frequency=cfg.maximum)
        group = self.space.fibergroup
        self.input_type = enn.FieldType(self.space, [group.trivial_representation])
        self.act = enn.FourierELU(
            self.space, fields, irreps=[(m,) for m in range(5)], N=16, inplace=False
        )
        hidden = cast(enn.FieldType, self.act.in_type)
        self.layers = nn.ModuleList()
        for input_type in (self.input_type, hidden):
            match kind:
                case "learned":
                    layer = LearnedLearnableBandlimitR2Conv(
                        input_type,
                        hidden,
                        5,
                        padding=2,
                        max_frequency=4,
                        initial_bandlimit=4.5,
                        temperature=0.5,
                    )
                case "full":
                    layer = enn.R2Conv(
                        input_type, hidden, 5, padding=2, frequencies_cutoff=lambda _r: 4
                    )
                case "low":
                    layer = enn.R2Conv(
                        input_type,
                        hidden,
                        5,
                        padding=2,
                        frequencies_cutoff=lambda r: min(int(2 * r), 1),
                    )
                case _:
                    layer = enn.R2Conv(input_type, hidden, 5, padding=2)
            self.layers.append(layer)
        self.pool = enn.NormPool(hidden)
        self.head = nn.Linear(fields, 10)
        axis = torch.linspace(-1, 1, 37)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("mask", (xx.square() + yy.square() < 0.78**2).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.input_type(x)
        for layer in self.layers:
            features = self.act(layer(features))
        scalars = self.pool(features).tensor
        return self.head((scalars * self.mask).sum((-2, -1)) / self.mask.sum())


# %% AblationBaselineNetwork


class AblationBaselineNetwork(AblationNetwork):
    """Four steerable blocks with field-aware batch normalization."""

    norms: Any

    def __init__(self, cfg: AblationSettings) -> None:
        super().__init__(cfg)
        hidden = cast(enn.FieldType, self.act.in_type)
        self.layers.extend([enn.R2Conv(hidden, hidden, 5, padding=2) for _ in range(2)])
        self.norms = nn.ModuleList([enn.IIDBatchNorm2d(hidden) for _ in self.layers])
        self.head = nn.Sequential(nn.Linear(cfg.fields, 64), nn.ELU(), nn.Linear(64, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.input_type(x)
        for layer, norm in zip(self.layers, self.norms, strict=True):
            features = self.act(norm(layer(features)))
        scalars = self.pool(features).tensor
        return self.head((scalars * self.mask).sum((-2, -1)) / self.mask.sum())


# %% ablation_validation


@torch.no_grad()
def ablation_validation(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    correct, count, loss = (0, 0, 0.0)
    for angle in (0.0, 37.0, 90.0):
        for start in range(0, len(x), 64):
            target = y[start : start + 64].to(device)
            logits = model(learned_rotate_batch(x[start : start + 64].to(device), angle))
            loss += float(F.cross_entropy(logits, target, reduction="sum"))
            correct += int((logits.argmax(1) == target).sum())
            count += len(target)
    return {"loss": loss / count, "accuracy": correct / count}


# %% ablation_baseline


def ablation_baseline(cfg: AblationSettings, directory: Path, resume: bool, patience: int) -> None:
    """Epoch checkpoints include optimizer, scheduler and RNG. Selection uses validation only."""
    device = ablation_select_device(cfg.device)
    directory.mkdir(parents=True, exist_ok=resume)
    config_path = directory / "config.json"
    if resume:
        assert json.loads(config_path.read_text()) == json.loads(json.dumps(asdict(cfg)))
    else:
        config_path.write_text(json.dumps(asdict(cfg), indent=2))
    x, y, vx, vy, tx, ty = ablation_data(cfg, cfg.seeds[0])
    learned_seed_everything(cfg.seeds[0])
    model = AblationBaselineNetwork(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
    history: list[dict[str, Any]] = []
    first, best_loss, stale = (0, float("inf"), 0)
    model.train()
    if resume:
        state = torch.load(directory / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first, best_loss, stale = (state["epoch"], state["best_loss"], state["stale"])
        history = state["history"]
        torch.set_rng_state(state["rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    print(
        f"Baseline: {device}, {cfg.fields} fields, four layers, {len(x)} train, {len(vx)} val",
        flush=True,
    )
    for epoch in range(first, cfg.epochs):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(x))
        loss_sum, correct = (0.0, 0)
        for start in range(0, len(x), cfg.batch):
            ids = order[start : start + cfg.batch]
            batch = learned_rotate_batch(x[ids].to(device), float(torch.rand(()) * 360))
            target = y[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = F.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ids)
            correct += int((logits.detach().argmax(1) == target).sum())
        val = ablation_validation(model, vx, vy)
        scheduler.step(val["loss"])
        row = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / len(x),
            "train_accuracy": correct / len(x),
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "seconds": time.perf_counter() - started,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        model.train()
        if val["loss"] < best_loss:
            best_loss, stale = (val["loss"], 0)
            torch.save(model.state_dict(), directory / "best.pt")
        else:
            stale += 1
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch + 1,
            "best_loss": best_loss,
            "stale": stale,
            "history": history,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        torch.save(state, directory / "last.tmp.pt")
        (directory / "last.tmp.pt").replace(directory / "last.pt")
        (directory / "history.json").write_text(json.dumps(history, indent=2))
        print(row, flush=True)
        if stale >= patience:
            break
    model.train()
    model.load_state_dict(torch.load(directory / "best.pt", map_location=device, weights_only=True))
    result = ablation_metrics(model, tx, ty)
    (directory / "test.json").write_text(json.dumps(result, indent=2))
    print("Best-checkpoint test:", result, flush=True)


# %% ablation_fit


def ablation_fit(
    model: Any,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: AblationSettings,
    seed: int,
    epochs: int | None = None,
    warmup: bool = False,
) -> list[dict[str, Any]]:
    learned_seed_everything(seed + 100)
    device = ablation_select_device(cfg.device)
    model.to(device)
    epochs = cfg.epochs if epochs is None else epochs
    gates = [p for n, p in model.named_parameters() if "bandlimit_parameter" in n]
    gate_ids = {id(p) for p in gates}
    weights = [p for p in model.parameters() if id(p) not in gate_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": weights, "lr": 0.002, "weight_decay": 0.0001},
            {"params": gates, "lr": 0.02, "weight_decay": 0.0},
        ]
    )
    history = []
    for epoch in range(epochs):
        model.train()
        strength = max(0.0, (epoch - 2) / max(epochs - 3, 1)) if warmup else 0.0
        for p in gates:
            p.requires_grad_(strength > 0)
        order = torch.randperm(len(x))
        losses = []
        for start in range(0, len(x), cfg.batch):
            ids = order[start : start + cfg.batch]
            angle = float(torch.rand(()) * 360)
            batch = learned_rotate_batch(x[ids].to(device), angle)
            optimizer.zero_grad()
            output = model(batch)
            loss = F.cross_entropy(output, y[ids].to(device))
            if strength > 0 and gates:
                penalty = torch.stack([layer.cutoff_regularizer() for layer in model.layers]).mean()
                other = model(learned_rotate_batch(batch, 37.0))
                consistency = (output.softmax(1) - other.softmax(1)).square().mean()
                loss = loss + strength * (0.01 * penalty + 0.1 * consistency)
            loss.backward()
            optimizer.step()
            for p in gates:
                p.data.clamp_(0, 5)
            losses.append(float(loss.detach()))
        row = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "cutoffs": [float(p.detach()) for p in gates],
        }
        history.append(row)
        print(row, flush=True)
    return history


# %% ablation_layer_error


def ablation_layer_error(model: AblationNetwork, batch: torch.Tensor, angle: float) -> torch.Tensor:
    """First-layer commutator, spatial rotation AND channel representation action."""
    layer = model.layers[0]
    reference = layer(model.input_type(batch)).tensor
    observed = layer(model.input_type(learned_rotate_batch(batch, angle))).tensor
    moved = rotate(reference, angle, interpolation=InterpolationMode.BILINEAR, fill=[0.0])
    element = model.space.fibergroup.element(angle * np.pi / 180)
    representation = torch.as_tensor(
        layer.out_type.representation(element), dtype=batch.dtype, device=batch.device
    )
    expected = torch.einsum("ij,bjhw->bihw", representation, moved)
    denominator = (expected.square() * model.mask).sum().clamp_min(1e-08)
    return (((observed - expected).square() * model.mask).sum() / denominator).sqrt()


# %% ablation_metrics


@torch.no_grad()
def ablation_metrics(model: Any, x: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    outputs = {}
    for angle in (0, 30, 60, 90, 120, 150):
        outputs[angle] = torch.cat(
            [
                model(learned_rotate_batch(batch.to(device), angle)).softmax(1).cpu()
                for batch in x.split(64)
            ]
        )
    accuracy = {a: float((out.argmax(1) == y).float().mean()) for a, out in outputs.items()}
    error = {a: float((out - outputs[0]).abs().sum(1).mean() / 2) for a, out in outputs.items()}
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    sample = x[:1].to(device)
    for _ in range(5):
        model(sample)
    timings = []
    for _ in range(40):
        ablation_synchronize(device)
        start = time.perf_counter()
        model(sample)
        ablation_synchronize(device)
        timings.append((time.perf_counter() - start) * 1000)
    torch.set_num_threads(old_threads)
    return {
        "device": str(device),
        "layer_error_37": float(ablation_layer_error(model, x[:64].to(device), 37.0))
        if isinstance(model, AblationNetwork)
        else None,
        "accuracy": float(np.mean(list(accuracy.values()))),
        "tv_error": float(np.mean([error[a] for a in (30, 60, 120, 150)])),
        "quarter_error": error[90],
        "latency_ms": float(np.median(timings)),
        "parameters": sum(p.numel() for p in model.parameters()),
        "angle_accuracy": accuracy,
    }


# %% ablation_calibrate


def ablation_calibrate(
    source: AblationNetwork,
    kind: str,
    x: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    cfg: AblationSettings,
) -> tuple[AblationNetwork, list[dict[str, Any]]]:
    device = next(source.parameters()).device
    teacher = copy.deepcopy(source).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = copy.deepcopy(source)
    if kind == "radial":
        student.layers = nn.ModuleList([AblationRadialConv(layer) for layer in source.layers])
    else:
        for layer in student.layers:
            layer.__class__ = LearnedLearnableBandlimitR2Conv
            layer.max_frequency = 8
            layer.register_buffer(
                "basis_frequencies",
                torch.tensor(
                    [float(i["irrep:frequency"]) for i in layer.basisexpansion.get_basis_info()]
                ),
            )
            layer.register_buffer("gate_temperature", torch.tensor(0.5))
            layer.bandlimit_parameter = nn.Parameter(torch.tensor(6.0))
    student.to(device)
    for name, p in student.named_parameters():
        p.requires_grad_(any(s in name for s in ("shift", "width", "bandlimit_parameter")))
    optimizer = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=0.02)
    best = copy.deepcopy(student)
    reference = ablation_metrics(teacher, vx, vy)
    best_score = float("inf")
    history = []
    for step in range(cfg.calibration_steps):
        student.train()
        ids = torch.arange(step * 16, (step + 1) * 16) % len(x)
        batch = x[ids].to(device)
        rotated = learned_rotate_batch(batch, (17.0, 43.0, 71.0)[step % 3])
        with torch.no_grad():
            target = teacher(batch)
        logits = student(batch)
        rotated_logits = student(rotated)
        match_loss = F.mse_loss(logits, target)
        consistency = F.mse_loss(logits.softmax(1), rotated_logits.softmax(1))
        local = student.layers[0](student.input_type(batch)).tensor
        with torch.no_grad():
            target_local = teacher.layers[0](teacher.input_type(batch)).tensor
        spatial_error = ablation_layer_error(student, batch, (17.0, 43.0, 71.0)[step % 3])
        loss = (
            consistency
            + 0.1 * match_loss
            + 0.1 * F.mse_loss(local, target_local)
            + 0.1 * spatial_error.square()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0 or step + 1 == cfg.calibration_steps:
            score = ablation_metrics(student, vx, vy)
            history.append({"step": step + 1, "loss": float(loss.detach()), **score})
            objective = score["tv_error"] + score["layer_error_37"]
            if score["accuracy"] >= reference["accuracy"] - 0.01 and objective < best_score:
                best, best_score = (copy.deepcopy(student), objective)
    if best_score >= reference["tv_error"] + reference["layer_error_37"]:
        best = copy.deepcopy(source)
    return (best, history)


# %% ablation_basis_key


def ablation_basis_key(info: dict[str, Any], in_field: int, out_field: int) -> str:
    keys = (
        "radius",
        "sigma",
        "irrep:frequency",
        "in_irrep",
        "out_irrep",
        "i",
        "s",
        "k",
        "j_idx",
        "irreps_basis_idx",
    )
    return repr((in_field, out_field, tuple(info[k] for k in keys)))


# %% ablation_prune


@torch.no_grad()
def ablation_prune(
    source: AblationNetwork, cfg: AblationSettings
) -> tuple[AblationNetwork, list[int]]:
    keep = sorted(source.head.weight.square().sum(0).topk(max(1, cfg.fields // 2)).indices.tolist())
    small = AblationNetwork(cfg, fields=len(keep)).to(next(source.parameters()).device)
    for index, (old, new) in enumerate(zip(source.layers, small.layers, strict=True)):
        lookup = {
            ablation_basis_key(i, i["in_field_position"], i["out_field_position"]): j
            for j, i in enumerate(old.basisexpansion.get_basis_info())
        }
        assert len(lookup) == old.weights.numel(), "basis metadata key is ambiguous"
        ids = [
            lookup[
                ablation_basis_key(
                    i,
                    0 if index == 0 else keep[i["in_field_position"]],
                    keep[i["out_field_position"]],
                )
            ]
            for i in new.basisexpansion.get_basis_info()
        ]
        new.weights.copy_(old.weights[ids])
        new.bias.copy_(old.bias[keep])
    small.head.weight.copy_(source.head.weight[:, keep])
    small.head.bias.copy_(source.head.bias)
    return (small, keep)


# %% AblationBlur


class AblationBlur(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel = x.new_tensor([1, 2, 1])
        kernel = (kernel[:, None] * kernel[None, :] / 16).reshape(1, 1, 3, 3)
        return self.model(F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel))


# %% ablation_checks


def ablation_checks(cfg: AblationSettings) -> None:
    learned_seed_everything(42)
    device = ablation_select_device(cfg.device)
    net = AblationNetwork(cfg).to(device)
    radial = AblationRadialConv(net.layers[0]).to(device)
    a, _ = net.layers[0].expand_parameters()
    b, _ = radial.expand_parameters()
    torch.testing.assert_close(a, b)
    b.square().sum().backward()
    assert radial.width.grad is not None and radial.width.grad.abs().sum() > 0
    small, keep = ablation_prune(net, cfg)
    dim = cast(enn.FieldType, net.act.in_type).representations[0].size
    channels = [i * dim + j for i in keep for j in range(dim)]
    for index in range(2):
        original, _ = net.layers[index].expand_parameters()
        compact, _ = small.layers[index].expand_parameters()
        expected = original[channels]
        if index == 1:
            expected = expected[:, channels]
        torch.testing.assert_close(compact, expected, rtol=0.0001, atol=1e-05)
    x = torch.randn(4, 1, 37, 37, device=device)
    small.eval()
    torch.testing.assert_close(
        small(x), small(learned_rotate_batch(x, 90)), rtol=0.0001, atol=1e-05
    )
    torch.testing.assert_close(x, learned_rotate_batch(x, 0), rtol=0, atol=0)
    assert float(ablation_layer_error(small, x, 90).detach()) < 1e-05
    assert sum(p.numel() for p in small.parameters()) < sum(p.numel() for p in net.parameters())
    print("Checks passed: radial identity/gradient, compact kernel equivalence, C4, identity.")


# %% ablation_run


def ablation_run(cfg: AblationSettings, directory: Path, resume: bool = False) -> None:
    device = ablation_select_device(cfg.device)
    print(f"Device: {device}; torch={torch.__version__}", flush=True)
    directory.mkdir(parents=True, exist_ok=resume)
    if resume:
        saved = json.loads((directory / "config.json").read_text())
        assert saved == json.loads(json.dumps(asdict(cfg))), "Resume configuration mismatch"
    (directory / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    rows = []
    for seed in cfg.seeds:
        x, y, vx, vy, tx, ty = ablation_data(cfg, seed)
        learned_seed_everything(seed)
        initial = AblationNetwork(cfg)
        models: dict[str, Any] = {}
        for name in ("cnn", "default", "full", "low", "learned_warmup", "radial_joint"):
            learned_seed_everything(seed)
            match name:
                case "cnn":
                    model = LearnedStandardCNN()
                case "default":
                    model = copy.deepcopy(initial)
                case "radial_joint":
                    model = copy.deepcopy(initial)
                    model.layers = nn.ModuleList(
                        [AblationRadialConv(layer) for layer in initial.layers]
                    )
                case "learned_warmup":
                    model = AblationNetwork(cfg, "learned")
                case _:
                    model = AblationNetwork(cfg, name)
            print(f"Seed {seed}: {name}", flush=True)
            checkpoint = directory / f"{seed}_{name}.pt"
            if resume and checkpoint.exists():
                model.train()
                state = torch.load(checkpoint, weights_only=True, map_location="cpu")
                state = {
                    k: v for k, v in state.items() if not k.endswith((".filter", ".expanded_bias"))
                }
                model.load_state_dict(state)
                model.to(device)
                models[name] = model
                print("Loaded checkpoint", flush=True)
                continue
            history = ablation_fit(model, x, y, cfg, seed, warmup=name == "learned_warmup")
            (directory / f"{seed}_{name}_history.json").write_text(json.dumps(history, indent=2))
            models[name] = model
            torch.save(model.state_dict(), directory / f"{seed}_{name}.pt")
        baseline = models["default"]
        models["blur"] = AblationBlur(copy.deepcopy(baseline))
        for name in ("radial", "cutoff"):
            print(f"Seed {seed}: calibrate {name}", flush=True)
            calibrated, history = ablation_calibrate(baseline, name, x, vx, vy, cfg)
            models[f"calibrated_{name}"] = calibrated
            (directory / f"{seed}_{name}_calibration.json").write_text(
                json.dumps(history, indent=2)
            )
        small, keep = ablation_prune(baseline, cfg)
        models["pruned"] = copy.deepcopy(small)
        print(f"Seed {seed}: fine-tune fields {keep}", flush=True)
        ablation_fit(small, x, y, cfg, seed, epochs=2)
        models["pruned_finetuned"] = small
        control = copy.deepcopy(baseline)
        ablation_fit(control, x, y, cfg, seed, epochs=2)
        models["default_extra_training"] = control
        learned_seed_everything(seed)
        small_scratch = AblationNetwork(cfg, fields=len(keep))
        ablation_fit(small_scratch, x, y, cfg, seed, epochs=cfg.epochs + 2)
        models["small_from_scratch"] = small_scratch
        for name, model in models.items():
            result = ablation_metrics(model, tx, ty)
            extra = {}
            if isinstance(model, AblationNetwork):
                for i, layer in enumerate(model.layers):
                    if isinstance(layer, AblationRadialConv):
                        extra[f"layer_{i}_shift"] = layer.shift.detach().tolist()
                        extra[f"layer_{i}_width"] = layer.width.detach().tolist()
                    elif isinstance(layer, LearnedLearnableBandlimitR2Conv):
                        extra[f"layer_{i}_cutoff"] = float(layer.bandlimit().detach())
            row = {"seed": seed, "model": name, **result, "details": extra}
            rows.append(row)
            print(row, flush=True)
            torch.save(model.state_dict(), directory / f"{seed}_{name}.pt")
        (directory / "results.json").write_text(json.dumps(rows, indent=2))
        with (directory / "summary.csv").open("w", newline="") as file:
            keys = (
                "seed",
                "model",
                "accuracy",
                "tv_error",
                "quarter_error",
                "latency_ms",
                "parameters",
            )
            writer = csv.DictWriter(file, keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    ablation_plot_results(directory)


# %% ablation_plot_results


def ablation_plot_results(directory: Path) -> None:
    rows = json.loads((directory / "results.json").read_text())
    names = list(dict.fromkeys(row["model"] for row in rows))
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
    for ax, metric, scale, label in zip(
        axes,
        ["accuracy", "tv_error", "latency_ms"],
        [100, 1, 1],
        ["Accuracy (%)", "Prediction TV under rotation", "Latency (ms / image)"],
        strict=True,
    ):
        values = [[row[metric] * scale for row in rows if row["model"] == name] for name in names]
        mean = np.array([np.mean(v) for v in values])
        minimum = np.array([min(v) for v in values])
        maximum = np.array([max(v) for v in values])
        ax.barh(names, mean, color="#5B4BDB", alpha=0.7)
        ax.errorbar(mean, names, xerr=[mean - minimum, maximum - mean], fmt="none", color="black")
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.suptitle("Mean across seeds; whiskers show min/max")
    fig.tight_layout()
    fig.savefig(directory / "comparison.png", dpi=140)
    fig.savefig(directory / "comparison.pdf")
    plt.close(fig)


# %% ablation: command-line entry point


def ablation_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled CPU ablations. Run: uv run python main.py ablation run\n\nNew outputs go to a new run directory; previous results are never overwritten.\nCalibration uses training data only, selection uses validation data, test is held out.\nRadial profiles and gates preserve continuous kernel constraints, not exact SO(2)\nequivariance on a square grid. Basis gating alone does not reduce dense-conv FLOPs."
    )
    parser.add_argument("command", choices=["check", "smoke", "run", "figures", "baseline"])
    parser.add_argument("--val-size", type=int, default=600)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--fields", type=int, default=4)
    parser.add_argument("--output", type=Path, default=RUNS_ROOT / time.strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    settings = AblationSettings(
        device=args.device,
        epochs=args.epochs,
        train_size=args.train_size,
        fields=args.fields,
        val_size=args.val_size,
        test_size=args.test_size,
    )
    torch.set_num_threads(settings.threads)
    match args.command:
        case "baseline":
            if settings.train_size + settings.val_size > 60000:
                raise ValueError("Training and validation subsets must fit in 60,000 images")
            ablation_baseline(settings, args.output, args.resume, args.patience)
        case "check":
            ablation_checks(settings)
        case "figures":
            ablation_plot_results(args.output)
        case "smoke":
            settings = AblationSettings(
                device=args.device,
                seeds=(42,),
                train_size=128,
                val_size=64,
                test_size=64,
                epochs=1,
                calibration_steps=2,
            )
            ablation_checks(settings)
            ablation_run(settings, args.output, args.resume)
        case "run":
            ablation_checks(settings)
            ablation_run(settings, args.output, args.resume)


# %% pretrained: consolidated from pretrained_mnist.py

# %% PretrainedPretrainedSO2


class PretrainedPretrainedSO2(torch.nn.Module):
    def __init__(self, widths: tuple[int, ...] = (8, 16, 32, 32, 64, 64)) -> None:
        super().__init__()
        self.r2_act = gspaces.rot2dOnR2(N=-1)
        input_type = enn.FieldType(self.r2_act, [self.r2_act.trivial_repr])
        self.input_type = input_type
        self.mask = enn.MaskModule(input_type, 29, margin=1)
        for i, (channels, kernel, padding) in enumerate(
            [
                (widths[0], 7, 1),
                (widths[1], 5, 2),
                (widths[2], 5, 2),
                (widths[3], 5, 2),
                (widths[4], 5, 2),
                (widths[5], 5, 1),
            ],
            1,
        ):
            activation = enn.FourierELU(
                self.r2_act, channels, irreps=[(m,) for m in range(4)], N=16, inplace=True
            )
            output_type: Any = activation.in_type
            block = enn.SequentialModule(
                enn.R2Conv(input_type, output_type, kernel, padding=padding, bias=False),
                enn.IIDBatchNorm2d(output_type),
                activation,
            )
            setattr(self, f"block{i}", block)
            if i in (2, 4):
                setattr(
                    self,
                    f"pool{i // 2}",
                    enn.SequentialModule(
                        enn.PointwiseAvgPoolAntialiased(output_type, sigma=0.66, stride=2)
                    ),
                )
            input_type = output_type
        self.pool3 = enn.PointwiseAvgPoolAntialiased(input_type, sigma=0.66, stride=1, padding=0)
        scalar_type = enn.FieldType(self.r2_act, 64 * [self.r2_act.trivial_repr])
        self.invariant_map = enn.R2Conv(input_type, scalar_type, kernel_size=1, bias=False)
        self.fully_net = torch.nn.Sequential(
            torch.nn.BatchNorm1d(64), torch.nn.ELU(inplace=True), torch.nn.Linear(64, 10)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.mask(self.input_type(inputs))
        for i in range(1, 7):
            x = getattr(self, f"block{i}")(x)
            if i in (2, 4):
                x = getattr(self, f"pool{i // 2}")(x)
        x = self.invariant_map(self.pool3(x)).tensor
        return self.fully_net(x.reshape(x.shape[0], -1))


# %% pretrained_load_model


@torch.no_grad()
def pretrained_load_model(device: torch.device) -> PretrainedPretrainedSO2:
    path = Path(".data/steerable_so2-pretrained.ckpt")
    path.parent.mkdir(exist_ok=True)
    url = "https://raw.githubusercontent.com/phlippe/saved_models/main/DL2/GDL/steerable_so2-pretrained.ckpt"
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    print("Checkpoint SHA256:", hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    model = PretrainedPretrainedSO2().cpu()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.eval()
    model.load_state_dict(state, strict=True)
    for module in model.modules():
        if isinstance(module, enn.R2Conv):
            expanded, _ = module.expand_parameters()
            torch.testing.assert_close(expanded, module.filter, atol=1e-05, rtol=0.0001)
    print("Strict checkpoint loading passed.", flush=True)
    return model.to(device).eval()


# %% pretrained_transform


def pretrained_transform(pixels: torch.Tensor, angle: float) -> torch.Tensor:
    array: np.ndarray = np.zeros((29, 29), dtype=np.float32)
    array[:28, :28] = pixels.numpy().astype(np.float32) / 256
    image = Image.fromarray(array)
    image = image.resize((87, 87), Image.Resampling.BILINEAR)
    image = image.rotate(angle, Image.Resampling.BILINEAR)
    image = image.resize((29, 29), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image, copy=True)).unsqueeze(0)


# %% pretrained_evaluate


@torch.no_grad()
def pretrained_evaluate(count: int, device: torch.device, output: Path) -> None:
    model = pretrained_load_model(device)
    dataset = MNIST(".data", train=False, download=True)
    rows = []
    for angle in (0, 30, 60, 90):
        start = time.perf_counter()
        correct = 0
        for index in range(0, count, 64):
            end = min(index + 64, count)
            batch = torch.stack(
                [pretrained_transform(p, angle) for p in dataset.data[index:end]]
            ).to(device)
            predicted = model(batch).argmax(1).cpu()
            correct += int((predicted == dataset.targets[index:end]).sum())
            elapsed = time.perf_counter() - start
            print(
                f"angle={angle} {end}/{count} accuracy={correct / end:.3%} ETA={elapsed * (count - end) / end:.0f}s",
                flush=True,
            )
        rows.append(
            {"angle": angle, "accuracy": correct / count, "seconds": time.perf_counter() - start}
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "dataset": "torchvision MNIST test (transfer check)",
                "samples": count,
                "device": str(device),
                "results": rows,
            },
            indent=2,
        )
    )


# %% pretrained: command-line entry point


def pretrained_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate UvA's published SO(2) checkpoint without training.\n\nArchitecture/preprocessing adapted from Gabriele Cesa's UvA tutorial:\nhttps://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/DL2/Geometric_deep_learning/tutorial2_steerable_cnns.html\nCheckpoint: https://github.com/phlippe/saved_models/tree/main/DL2/GDL\nThe default torchvision MNIST test is a transfer sanity check, not a reproduction\nof the tutorial's separate AMAT test split."
    )
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--output", type=Path, default=REPORTS_ROOT / "pretrained_mnist_results.json"
    )
    args = parser.parse_args()
    if not 1 <= args.samples <= 10000:
        raise ValueError("samples must be between 1 and 10000")
    torch.set_num_threads(2)
    pretrained_evaluate(args.samples, torch.device(args.device), args.output)


# %% intervention: consolidated from pretrained_experiments.py

# %% InterventionAdaptedConv


class InterventionAdaptedConv(enn.R2Conv):
    cutoff: nn.Parameter
    shift: nn.Parameter
    width: nn.Parameter
    shells: list[tuple[float, float]]
    mode: str
    freq: torch.Tensor
    initial_gate: torch.Tensor
    radius_grid: torch.Tensor
    shell_masks: torch.Tensor

    def expand_parameters(self) -> Any:
        assert self.out_type is not None and self.in_type is not None
        if self.mode == "gate":
            gate = ((self.cutoff - self.freq) / 0.4).sigmoid() / self.initial_gate
            gate = torch.where(self.freq == 0, torch.ones_like(gate), gate.clamp(max=1))
            kernel = self.basisexpansion(self.weights * gate)
            kernel = kernel.reshape(
                self.out_type.size, self.in_type.size, self.kernel_size, self.kernel_size
            )
        else:
            parts = []
            for i, (radius, sigma) in enumerate(self.shells):
                kernel = self.basisexpansion(self.weights * self.shell_masks[i])
                kernel = kernel.reshape(
                    self.out_type.size, self.in_type.size, self.kernel_size, self.kernel_size
                )
                if radius > 0:
                    mu = radius + 0.25 * self.shift[i].tanh()
                    width = sigma * (1 + 0.25 * self.width[i].tanh())
                    ratio = 0.5 * ((self.radius_grid - radius) / sigma).square()
                    ratio = ratio - 0.5 * ((self.radius_grid - mu) / width).square()
                    kernel = kernel * ratio.clamp(-6, 6).exp()
                parts.append(kernel)
            kernel = torch.stack(parts).sum(0)
        return (kernel, None)


# %% intervention_adapt


def intervention_adapt(model: Any, mode: str, start_block: int = 1) -> list[Any]:
    layers = []
    for i in range(start_block, 7 if mode == "gate" else 3):
        layer = getattr(model, f"block{i}")[0]
        layer.__class__ = InterventionAdaptedConv
        layer.mode = mode
        infos = list(layer.basisexpansion.get_basis_info())
        device = layer.weights.device
        if mode == "gate":
            freq = torch.tensor([a["irrep:frequency"] for a in infos], device=device).float()
            layer.register_buffer("freq", freq)
            initial = float(freq.max()) + 0.5
            layer.cutoff = nn.Parameter(torch.tensor(initial, device=device))
            layer.register_buffer("initial_gate", ((initial - freq) / 0.4).sigmoid())
        else:
            shells = sorted({(float(a["radius"]), float(a["sigma"])) for a in infos})
            layer.shells = shells
            layer.shift = nn.Parameter(torch.zeros(len(shells), device=device))
            layer.width = nn.Parameter(torch.zeros(len(shells), device=device))
            layer.register_buffer(
                "shell_masks",
                torch.tensor(
                    [
                        [float((float(a["radius"]), float(a["sigma"])) == s) for a in infos]
                        for s in shells
                    ],
                    device=device,
                ),
            )
            axis = (
                torch.arange(layer.kernel_size, device=device).float() - (layer.kernel_size - 1) / 2
            )
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            layer.register_buffer("radius_grid", (xx.square() + yy.square()).sqrt())
        layers.append(layer)
    return layers


# %% intervention_compact


@torch.no_grad()
def intervention_compact(source: Any) -> Any:
    widths = (8, 16, 32, 32, 64, 64)
    student = PretrainedPretrainedSO2(tuple(w // 2 for w in widths)).to(
        next(source.parameters()).device
    )
    previous = [0]
    for index in range(1, 8):
        old = getattr(source, f"block{index}")[0] if index < 7 else source.invariant_map
        new = getattr(student, f"block{index}")[0] if index < 7 else student.invariant_map
        info = list(old.basisexpansion.get_basis_info())
        if index < 7:
            energy = torch.zeros(widths[index - 1], device=old.weights.device)
            field_ids = torch.tensor([a["out_field_position"] for a in info], device=energy.device)
            energy.scatter_add_(0, field_ids, old.weights.square())
            keep = sorted(energy.topk(widths[index - 1] // 2).indices.tolist())
        else:
            keep = list(range(64))
        lookup = {
            ablation_basis_key(a, a["in_field_position"], a["out_field_position"]): j
            for j, a in enumerate(info)
        }
        assert len(lookup) == old.weights.numel()
        ids = [
            lookup[
                ablation_basis_key(
                    a, previous[a["in_field_position"]], keep[a["out_field_position"]]
                )
            ]
            for a in new.basisexpansion.get_basis_info()
        ]
        new.weights.copy_(old.weights[ids])
        in_dim = old.in_type.representations[0].size
        out_dim = old.out_type.representations[0].size
        ins = [p * in_dim + j for p in previous for j in range(in_dim)]
        outs = [p * out_dim + j for p in keep for j in range(out_dim)]
        old_kernel, _ = old.expand_parameters()
        new_kernel, _ = new.expand_parameters()
        torch.testing.assert_close(new_kernel, old_kernel[outs][:, ins], rtol=0.0001, atol=1e-05)
        if index < 7:
            old_bn, new_bn = (
                getattr(source, f"block{index}")[1],
                getattr(student, f"block{index}")[1],
            )
            state = old_bn.state_dict()
            for key in state:
                if key.endswith(("_weight", "_bias", "_running_mean", "_running_var")):
                    state[key] = state[key][keep]
            new_bn.load_state_dict(state, strict=True)
        previous = keep
    student.fully_net.load_state_dict(source.fully_net.state_dict(), strict=True)
    return student.eval()


# %% intervention_views


def intervention_views(
    dataset: Any, ids: list[int], angles: tuple[int, ...]
) -> dict[int, torch.Tensor]:
    return {
        angle: torch.stack([pretrained_transform(dataset.data[i], angle) for i in ids])
        for angle in angles
    }


# %% intervention_evaluate


@torch.no_grad()
def intervention_evaluate(
    model: Any,
    xs: dict[int, torch.Tensor],
    labels: torch.Tensor,
    device: torch.device,
    save: Path | None = None,
) -> dict[str, Any]:
    model.eval()
    outputs = {
        a: torch.cat([model(b.to(device)).softmax(1).cpu() for b in x.split(32)])
        for a, x in xs.items()
    }
    if save is not None:
        np.savez_compressed(
            save,
            angles=np.array(list(outputs)),
            labels=labels.numpy(),
            probabilities=torch.stack(list(outputs.values())).numpy(),
        )
    accuracies = {a: float((out.argmax(1) == labels).float().mean()) for a, out in outputs.items()}
    tv = [
        float((out - outputs[0]).abs().sum(1).mean() / 2)
        for a, out in outputs.items()
        if a not in (0, 90)
    ]
    batch = xs[0][:1].to(device)
    for _ in range(5):
        model(batch)
    times = []
    for _ in range(20):
        ablation_synchronize(device)
        t = time.perf_counter()
        model(batch)
        ablation_synchronize(device)
        times.append(1000 * (time.perf_counter() - t))
    return {
        "accuracy": float(np.mean(list(accuracies.values()))),
        "tv": float(np.mean(tv)),
        "angle_accuracy": accuracies,
        "latency_ms": float(np.median(times)),
        "parameters": sum(p.numel() for p in model.parameters()),
    }


# %% intervention_tune


def intervention_tune(
    model: Any,
    teacher: Any,
    train: Any,
    ids: list[int],
    mode: str,
    steps: int,
    device: torch.device,
    validation: dict[int, torch.Tensor],
    targets: torch.Tensor,
    seed: int = 42,
    penalty: float = 0.02,
    learning_rate: float | None = None,
    consistent_selection: bool = False,
    use_teacher: bool = True,
    start_block: int = 1,
) -> tuple[Any, list[dict[str, Any]]]:
    for name, p in model.named_parameters():
        p.requires_grad_(
            mode in ("finetune", "radial_joint") or name.endswith((".cutoff", ".shift", ".width"))
        )
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate
        if learning_rate is not None
        else 0.01
        if mode in ("gate", "radial")
        else 0.0001,
    )
    teacher.eval()
    before = intervention_evaluate(model, validation, targets, device)
    best = copy.deepcopy(model)
    best_accuracy = before["accuracy"]
    best_tv = before["tv"]
    history = []
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    for step in range(steps):
        model.train()
        for i in range(1, start_block):
            getattr(model, f"block{i}").eval()
        for module in model.modules():
            if isinstance(module, (enn.IIDBatchNorm2d, nn.BatchNorm1d)):
                module.eval()
        chosen = rng.choice(ids, 16, replace=False).tolist()
        angle = float(rng.uniform(0, 360))
        batch = torch.stack([pretrained_transform(train.data[i], angle) for i in chosen]).to(device)
        labels = train.targets[chosen].to(device)
        optimizer.zero_grad()
        logits = model(batch)
        loss = F.cross_entropy(logits, labels)
        if use_teacher and mode in ("gate", "radial"):
            with torch.no_grad():
                target = teacher(batch)
            loss = loss + 0.2 * F.mse_loss(logits, target)
        if mode == "gate":
            penalties = [
                ((m.cutoff - m.freq) / 0.4).sigmoid().mean()
                for m in model.modules()
                if isinstance(m, InterventionAdaptedConv)
            ]
            loss = loss + penalty * torch.stack(penalties).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            score = intervention_evaluate(model, validation, targets, device)
            history.append({"step": step + 1, "loss": float(loss.detach()), **score})
            if consistent_selection or mode in ("gate", "radial"):
                accept = score["accuracy"] >= before["accuracy"] - 0.005 and score["tv"] < best_tv
            else:
                accept = score["accuracy"] > best_accuracy or (
                    score["accuracy"] == best_accuracy and score["tv"] < best_tv
                )
            if accept:
                best, best_accuracy, best_tv = (
                    copy.deepcopy(model),
                    score["accuracy"],
                    score["tv"],
                )
            elapsed = time.perf_counter() - started
            print(
                f"{mode} {step + 1}/{steps} val={score['accuracy']:.3%} TV={score['tv']:.4f} ETA={elapsed * (steps - step - 1) / (step + 1):.0f}s",
                flush=True,
            )
    return (best, history)


# %% InterventionBlur


class InterventionBlur(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = x.new_tensor([1, 2, 1])
        kernel = (k[:, None] * k[None, :] / 16).reshape(1, 1, 3, 3)
        return self.model(F.conv2d(x, kernel, padding=1))


# %% intervention_run


def intervention_run(
    output: Path,
    steps: int,
    test_size: int,
    device: torch.device,
    seed: int = 42,
    val_size: int = 256,
    focused: bool = False,
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    teacher = pretrained_load_model(device)
    train = MNIST(".data", train=True, download=True)
    test = MNIST(".data", train=False, download=True)
    ids = np.random.default_rng(seed).permutation(len(train)).tolist()
    val_ids, train_ids = (ids[:val_size], ids[val_size : val_size + 4000])
    val = intervention_views(train, val_ids, (0, 37, 90))
    test_views = intervention_views(test, list(range(test_size)), (0, 30, 60, 90))
    val_y, test_y = (train.targets[val_ids], test.targets[:test_size])
    (output / "config.json").write_text(
        json.dumps(
            {
                "steps": steps,
                "test_size": test_size,
                "seed": seed,
                "val_size": val_size,
                "device": str(device),
                "split_note": "torchvision MNIST transfer check; AMAT train/test pixel audit: artifacts/reports/mnist_split_audit.json",
            },
            indent=2,
        )
    )
    rows = []
    names = (
        "pretrained",
        "fixed_m1",
        "fixed_m2",
        "fixed_m3",
        "blur",
        "cutoff_calibrated",
        "radial_calibrated",
        "radial_joint",
        "pruned",
        "pruned_finetuned",
        "control_finetuned",
    )
    if focused:
        names = ("pretrained", "cutoff_calibrated", "radial_calibrated")
    for name in names:
        print(f"Experiment: {name}", flush=True)
        model = copy.deepcopy(teacher)
        history = []
        match name:
            case "fixed_m1" | "fixed_m2" | "fixed_m3":
                maximum = int(name[-1])
                for module in model.modules():
                    if isinstance(module, enn.R2Conv):
                        allowed = module.weights.new_tensor(
                            [
                                float(a["irrep:frequency"] <= maximum)
                                for a in module.basisexpansion.get_basis_info()
                            ]
                        )
                        module.weights.data.mul_(allowed)
                model.train()
            case "blur":
                model = InterventionBlur(model)
            case "cutoff_calibrated" | "radial_calibrated" | "radial_joint":
                mode = "gate" if name == "cutoff_calibrated" else "radial"
                intervention_adapt(model, mode)
                for module in model.modules():
                    if isinstance(module, InterventionAdaptedConv):
                        kernel, _ = module.expand_parameters()
                        torch.testing.assert_close(kernel, module.filter, atol=1e-05, rtol=0.0001)
                model, history = intervention_tune(
                    model,
                    teacher,
                    train,
                    train_ids,
                    "radial_joint" if name == "radial_joint" else mode,
                    steps,
                    device,
                    val,
                    val_y,
                    seed,
                )
            case "pruned" | "pruned_finetuned":
                model = intervention_compact(teacher)
                if name == "pruned_finetuned":
                    model, history = intervention_tune(
                        model,
                        teacher,
                        train,
                        train_ids,
                        "finetune",
                        steps,
                        device,
                        val,
                        val_y,
                        seed,
                    )
            case "control_finetuned":
                model, history = intervention_tune(
                    model, teacher, train, train_ids, "finetune", steps, device, val, val_y, seed
                )
        score = intervention_evaluate(model, test_views, test_y, device)
        details = {
            n: p.detach().cpu().tolist()
            for n, p in model.named_parameters()
            if n.endswith((".cutoff", ".shift", ".width"))
        }
        rows.append({"model": name, **score, "adapter": details})
        print(rows[-1], flush=True)
        (output / f"{name}_history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), output / f"{name}.pt")
        (output / "results.json").write_text(json.dumps(rows, indent=2))
        with (output / "summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(
                file, ["model", "accuracy", "tv", "latency_ms", "parameters"], extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)


# %% intervention: command-line entry point


def intervention_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Short interventions on UvA pretrained SO(2) MNIST, no training from scratch. Architecture and preprocessing are in the pretrained section. Transfer evaluation on torchvision MNIST; audit: artifacts/reports/mnist_split_audit.json."
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--val-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--focused", action="store_true")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--output", type=Path, default=RUNS_ROOT / "pretrained")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not 1 <= args.test_size <= 10000 or not 1 <= args.val_size <= 56000:
        raise ValueError("Invalid split sizes")
    for seed in args.seeds:
        destination = args.output / f"seed_{seed}" if len(args.seeds) > 1 else args.output
        intervention_run(
            destination,
            args.steps,
            args.test_size,
            ablation_select_device(args.device),
            seed,
            args.val_size,
            args.focused,
        )


# %% audit: consolidated from audit_mnist.py

# %% audit_digest


def audit_digest(image: np.ndarray) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


# %% audit_audit


def audit_audit(archive: Path, output: Path) -> None:
    original = {}
    for split in ("train", "test"):
        dataset = MNIST(".data", train=split == "train", download=True)
        original[split] = [
            (audit_digest(image), int(label))
            for image, label in zip(dataset.data.numpy(), dataset.targets.numpy(), strict=True)
        ]
    result: dict[str, Any] = {
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "source": "https://www.iro.umontreal.ca/~lisa/icml2007data/mnist.zip",
        "amat_scale": 256,
        "splits": {},
    }
    amat_sets = {}
    with zipfile.ZipFile(archive) as zipped:
        for split in ("train", "test"):
            print(f"Reading AMAT {split}", flush=True)
            with zipped.open(f"mnist_{split}.amat") as file:
                values = np.loadtxt(file, dtype=np.float64)
            scaled = values[:, :-1] * 256
            residual = float(np.abs(scaled - np.rint(scaled)).max())
            assert residual < 0.0001 and scaled.min() >= 0 and (scaled.max() <= 255.0001)
            pixels = np.rint(scaled).astype(np.uint8).reshape(-1, 28, 28)
            hashes = {
                audit_digest(image): int(label)
                for image, label in zip(pixels, values[:, -1], strict=True)
            }
            transposed = {
                audit_digest(image.T): int(label)
                for image, label in zip(pixels, values[:, -1], strict=True)
            }
            counts = {}
            for name, entries in original.items():
                counts[name] = {
                    "matched_images": sum((key in hashes for key, _ in entries)),
                    "label_mismatches": sum(
                        (key in hashes and hashes[key] != label for key, label in entries)
                    ),
                    "transposed_matches": sum((key in transposed for key, _ in entries)),
                }
            amat_sets[split] = set(hashes)
            result["splits"][split] = {
                "rows": len(values),
                "unique_images": len(hashes),
                "quantization_residual": residual,
                "torchvision_overlap": counts,
            }
    result["amat_train_test_shared_hashes"] = len(amat_sets["train"] & amat_sets["test"])
    result["calibration_overlap"] = {}
    for seed in (42, 43, 44):
        indices = np.random.default_rng(seed).permutation(60000)
        calibration = {original["train"][i][0] for i in indices[1000:5000]}
        validation = {original["train"][i][0] for i in indices[:1000]}
        test = {key for key, _ in original["test"]}
        result["calibration_overlap"][seed] = {
            "calibration_test_shared_hashes": len(calibration & test),
            "validation_test_shared_hashes": len(validation & test),
            "calibration_validation_shared_hashes": len(calibration & validation),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


# %% audit: command-line entry point


def audit_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Compare UvA AMAT MNIST with torchvision splits using exact uint8 pixel hashes.\n\nRun: uv run python main.py audit --archive /tmp/opencode/mnist-amat.zip\nAMAT stores uint8 pixels divided by 256, not 255. Validate quantization before\nhashing; compare both row-major and transposed layout without conflating them."
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=REPORTS_ROOT / "mnist_split_audit.json")
    args = parser.parse_args()
    audit_audit(args.archive, args.output)


# %% verify: consolidated from verify_pretrained.py

# %% verify_run


def verify_run(output: Path, samples: int, steps: int, seeds: list[int]) -> None:
    output.mkdir(parents=True, exist_ok=False)
    device = ablation_select_device("cuda")
    train = MNIST(".data", train=True, download=True)
    test = MNIST(".data", train=False, download=True)
    angles = (0, 15, 30, 60, 90, 120, 150, 225)
    test_views = intervention_views(test, list(range(samples)), angles)
    test_y = test.targets[:samples]
    (output / "config.json").write_text(
        json.dumps(
            {
                "samples": samples,
                "steps": steps,
                "seeds": seeds,
                "angles": angles,
                "preprocessing": "AMAT-compatible pixels / 256, pad to29, resize87 rotate resize29",
                "selection": "min validation TV subject to accuracy loss <=0.5 percentage point",
                "control_lr_grid": [1e-05, 0.0001, 0.0005],
                "notes": "One pretrained checkpoint; 1000 validation, 4000 calibration from train. No test tuning.",
            },
            indent=2,
        )
    )
    for seed in seeds:
        folder = output / f"seed_{seed}"
        folder.mkdir()
        teacher = pretrained_load_model(device)
        ids = np.random.default_rng(seed).permutation(len(train)).tolist()
        val_ids, train_ids = (ids[:1000], ids[1000:5000])
        validation = intervention_views(train, val_ids, (0, 37, 90))
        val_y = train.targets[val_ids]
        reference = intervention_evaluate(teacher, validation, val_y, device)
        rows = []
        for name in (
            "pretrained",
            "fixed_selected",
            "cutoff",
            "cutoff_no_penalty",
            "radial",
            "finetune_selected",
        ):
            print(f"Seed {seed}: {name}", flush=True)
            model = copy.deepcopy(teacher)
            histories: Any = []
            selection: Any = None
            match name:
                case "cutoff" | "cutoff_no_penalty" | "radial":
                    mode = "radial" if name == "radial" else "gate"
                    intervention_adapt(model, mode)
                    model, histories = intervention_tune(
                        model,
                        teacher,
                        train,
                        train_ids,
                        mode,
                        steps,
                        device,
                        validation,
                        val_y,
                        seed,
                        penalty=0.0 if name == "cutoff_no_penalty" else 0.02,
                        consistent_selection=True,
                    )
                case "fixed_selected":
                    best_tv = reference["tv"]
                    for maximum in (1, 2, 3):
                        candidate = copy.deepcopy(teacher)
                        for module in candidate.modules():
                            if isinstance(module, enn.R2Conv):
                                keep = module.weights.new_tensor(
                                    [
                                        a["irrep:frequency"] <= maximum
                                        for a in module.basisexpansion.get_basis_info()
                                    ]
                                )
                                module.weights.data.mul_(keep)
                        candidate.train()
                        result = intervention_evaluate(candidate, validation, val_y, device)
                        histories.append({"cutoff": maximum, **result})
                        if (
                            result["accuracy"] >= reference["accuracy"] - 0.005
                            and result["tv"] < best_tv
                        ):
                            model, best_tv, selection = (candidate, result["tv"], maximum)
                case "finetune_selected":
                    best_tv = reference["tv"]
                    for lr in (1e-05, 0.0001, 0.0005):
                        candidate, history = intervention_tune(
                            copy.deepcopy(teacher),
                            teacher,
                            train,
                            train_ids,
                            "finetune",
                            steps,
                            device,
                            validation,
                            val_y,
                            seed,
                            learning_rate=lr,
                            consistent_selection=True,
                        )
                        result = intervention_evaluate(candidate, validation, val_y, device)
                        histories.append({"lr": lr, "history": history, "result": result})
                        if (
                            result["accuracy"] >= reference["accuracy"] - 0.005
                            and result["tv"] < best_tv
                        ):
                            model, best_tv, selection = (candidate, result["tv"], lr)
            result = intervention_evaluate(
                model, test_views, test_y, device, save=folder / f"{name}.npz"
            )
            rows.append({"model": name, "selection": selection, **result})
            (folder / f"{name}_history.json").write_text(json.dumps(histories, indent=2))
            torch.save(model.state_dict(), folder / f"{name}.pt")
            (folder / "results.json").write_text(json.dumps(rows, indent=2))
            print(rows[-1], flush=True)
    verify_summarize(output)


# %% verify_per_image


def verify_per_image(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        p = data["probabilities"].astype(np.float64)
        labels = data["labels"]
        angles = data["angles"]
    correct = (p.argmax(-1) == labels).mean(0)
    tv = (np.abs(p[angles % 90 != 0] - p[0]).sum(-1) / 2).mean(0)
    probability = np.take_along_axis(p, labels[None, :, None], axis=-1).squeeze(-1)
    return {
        "accuracy": correct,
        "tv": tv,
        "nll": -np.log(probability.clip(1e-12)).mean(0),
        "entropy": -(p * np.log(p.clip(1e-12))).sum(-1).mean(0),
    }


# %% verify_summarize


def verify_summarize(output: Path) -> None:
    folders = sorted(output.glob("seed_*"))
    methods = (
        "pretrained",
        "fixed_selected",
        "cutoff",
        "cutoff_no_penalty",
        "radial",
        "finetune_selected",
    )
    values = {
        name: [verify_per_image(folder / f"{name}.npz") for folder in folders] for name in methods
    }
    aggregate = {
        name: {metric: np.stack([v[metric] for v in rows]).mean(0) for metric in rows[0]}
        for name, rows in values.items()
    }
    summary: dict[str, Any] = {
        "methods": {},
        "paired_comparisons": {},
        "ci_note": "95% percentile bootstrap over images, 2000 draws. Rotations/seeds stay paired; single pretrained checkpoint.",
    }
    for name in methods:
        summary["methods"][name] = {
            metric: float(v.mean()) for metric, v in aggregate[name].items()
        }
    for candidate, reference in [
        ("cutoff", "pretrained"),
        ("radial", "pretrained"),
        ("cutoff", "cutoff_no_penalty"),
        ("cutoff", "fixed_selected"),
        ("cutoff", "finetune_selected"),
        ("radial", "finetune_selected"),
    ]:
        deltas = np.stack(
            [aggregate[candidate][m] - aggregate[reference][m] for m in ("accuracy", "tv")]
        )
        generator = np.random.default_rng(2026)
        draws = np.empty((2000, 2))
        for i in range(2000):
            indices = generator.integers(0, deltas.shape[1], size=deltas.shape[1])
            draws[i] = deltas[:, indices].mean(1)
        low, high = np.quantile(draws, [0.025, 0.975], axis=0)
        summary["paired_comparisons"][f"{candidate} minus {reference}"] = {
            "accuracy_delta_pp": float(deltas[0].mean() * 100),
            "accuracy_ci_pp": [float(low[0] * 100), float(high[0] * 100)],
            "tv_delta": float(deltas[1].mean()),
            "tv_ci": [float(low[1]), float(high[1])],
        }
    (output / "bootstrap.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


# %% verify: command-line entry point


def verify_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Final paired checks: audited preprocessing, controls, saved predictions, image bootstrap.\n\nRun on GPU: python main.py verify run --output artifacts/ablation_runs/verification\nBootstrap locally: python main.py verify summarize --output artifacts/ablation_runs/verification\nCI resamples images, keeping all rotations and calibration seeds together.\nIt is conditional on one pretrained checkpoint and the observed calibration seeds."
    )
    parser.add_argument("command", choices=["run", "summarize"])
    parser.add_argument("--output", type=Path, default=RUNS_ROOT / "verification")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(2)
    match args.command:
        case "run":
            verify_run(args.output, args.samples, args.steps, args.seeds)
        case "summarize":
            verify_summarize(args.output)


# %% benchmark: consolidated from benchmark_cutoff.py

# %% benchmark_worker


def benchmark_worker(mode: str, batch: int, repeat: int, output: Path) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(42 + repeat)
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = pretrained_load_model(device)
    if mode == "cutoff":
        teacher = source
        for p in teacher.parameters():
            p.requires_grad_(False)
        model = copy.deepcopy(teacher)
        intervention_adapt(model, "gate")
        for name, p in model.named_parameters():
            p.requires_grad_(name.endswith(".cutoff"))
    else:
        model, teacher = (source, None)
    model.train()
    for module in model.modules():
        if isinstance(module, (enn.IIDBatchNorm2d, torch.nn.BatchNorm1d)):
            module.eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=0.01 if mode == "cutoff" else 0.0001)
    dataset = MNIST(".data", train=True, download=True)
    ids = np.random.default_rng(42 + repeat).choice(len(dataset), 512, replace=False)
    x = torch.stack(
        [pretrained_transform(dataset.data[int(i)], float(j % 360)) for j, i in enumerate(ids)]
    ).to(device)
    y = dataset.targets[ids].to(device)

    def step(index: int) -> None:
        indices = torch.arange(index * batch, (index + 1) * batch, device=device) % len(x)
        inputs, labels = (x[indices], y[indices])
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = functional.cross_entropy(logits, labels)
        if teacher is not None:
            with torch.no_grad():
                target = teacher(inputs)
            loss = loss + 0.2 * functional.mse_loss(logits, target)
            penalty = torch.stack(
                [
                    ((m.cutoff - m.freq) / 0.4).sigmoid().mean()
                    for m in model.modules()
                    if isinstance(m, InterventionAdaptedConv)
                ]
            ).mean()
            loss = loss + 0.02 * penalty
        loss.backward()
        optimizer.step()

    for i in range(10):
        step(i)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for i in range(100):
        step(i)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    result = {
        "mode": mode,
        "batch": batch,
        "repeat": repeat,
        "seconds_100_steps": seconds,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "step_extra_mib": (torch.cuda.max_memory_allocated() - allocated_before) / 2**20,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "precision": "FP32, TF32 disabled",
        "teacher_forward_included": teacher is not None,
    }
    output.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


# %% benchmark_run


def benchmark_run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for batch in (16, 64):
        for repeat in range(3):
            modes = ("full", "cutoff") if repeat % 2 == 0 else ("cutoff", "full")
            for mode in modes:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "benchmark",
                        "--worker",
                        "--mode",
                        mode,
                        "--batch",
                        str(batch),
                        "--repeat",
                        str(repeat),
                        "--output",
                        str(output / f"{mode}_{batch}_{repeat}.json"),
                    ],
                    check=True,
                )
    summary: dict[str, Any] = {}
    for batch in (16, 64):
        for mode in ("full", "cutoff"):
            rows = [json.loads((output / f"{mode}_{batch}_{r}.json").read_text()) for r in range(3)]
            summary[f"{mode}_{batch}"] = {
                k: float(np.median([r[k] for r in rows]))
                for k in (
                    "seconds_100_steps",
                    "peak_allocated_mib",
                    "step_extra_mib",
                    "trainable_parameters",
                )
            }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


# %% benchmark: command-line entry point


def benchmark_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Fresh-process FP32 CUDA benchmark of the actual two adaptation objectives.\n\npython main.py benchmark --output artifacts/ablation_runs/cost\n100 timed steps after 10 warmup steps; 3 independent processes per mode/batch.\nData preparation, checkpoint loading and validation excluded from training time.\nPeak allocated includes model, optimizer and cached input; reserved also reported."
    )
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode", choices=["full", "cutoff"], default="full")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--output", type=Path, default=RUNS_ROOT / "cost")
    args = parser.parse_args()
    if args.worker:
        benchmark_worker(args.mode, args.batch, args.repeat, args.output)
    else:
        benchmark_run(args.output)


# %% optimized: consolidated from optimize_cutoff.py

OPTIMIZED_METHODS = (
    "pretrained",
    "cutoff_teacher",
    "cutoff_no_teacher",
    "cutoff_last2",
    "cutoff_last1",
    "finetune",
)

# %% optimized_options


def optimized_options(name: str) -> tuple[bool, int]:
    match name:
        case "cutoff_teacher":
            return (True, 1)
        case "cutoff_no_teacher" | "finetune":
            return (False, 1)
        case "cutoff_last2":
            return (False, 5)
        case "cutoff_last1":
            return (False, 6)
        case _:
            raise ValueError(name)


# %% optimized_quality


def optimized_quality(output: Path) -> None:
    device = torch.device("cuda")
    train, test = (
        MNIST(".data", train=True, download=True),
        MNIST(".data", train=False, download=True),
    )
    test_views = intervention_views(test, list(range(10000)), (0, 15, 30, 60, 90, 120, 150, 225))
    for seed in (42, 43, 44):
        folder = output / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        torch.manual_seed(seed)
        teacher = pretrained_load_model(device)
        ids = np.random.default_rng(seed).permutation(len(train)).tolist()
        val_ids, train_ids = (ids[:1000], ids[1000:5000])
        val, val_y = (intervention_views(train, val_ids, (0, 37, 90)), train.targets[val_ids])
        reference = intervention_evaluate(teacher, val, val_y, device)
        results_path = folder / "results.json"
        rows = json.loads(results_path.read_text()) if results_path.exists() else []
        for name in OPTIMIZED_METHODS:
            if any(row["model"] == name for row in rows):
                continue
            print(f"QUALITY seed={seed} {name}", flush=True)
            model = copy.deepcopy(teacher)
            history: Any = []
            selected = None
            if name == "finetune":
                best_tv = reference["tv"]
                for lr in (1e-05, 0.0001, 0.0005):
                    candidate, trace = intervention_tune(
                        copy.deepcopy(teacher),
                        teacher,
                        train,
                        train_ids,
                        "finetune",
                        100,
                        device,
                        val,
                        val_y,
                        seed,
                        learning_rate=lr,
                        consistent_selection=True,
                    )
                    score = intervention_evaluate(candidate, val, val_y, device)
                    history.append({"lr": lr, "trace": trace})
                    if score["accuracy"] >= reference["accuracy"] - 0.005 and score["tv"] < best_tv:
                        model, best_tv, selected = (candidate, score["tv"], lr)
            elif name != "pretrained":
                use_teacher, start = optimized_options(name)
                intervention_adapt(model, "gate", start)
                model, history = intervention_tune(
                    model,
                    teacher,
                    train,
                    train_ids,
                    "gate",
                    100,
                    device,
                    val,
                    val_y,
                    seed,
                    consistent_selection=True,
                    use_teacher=use_teacher,
                    start_block=start,
                )
            result = intervention_evaluate(
                model, test_views, test.targets, device, save=folder / f"{name}.npz"
            )
            rows.append({"model": name, "selected_lr": selected, **result})
            (folder / f"{name}_history.json").write_text(json.dumps(history, indent=2))
            torch.save(model.state_dict(), folder / f"{name}.pt")
            (folder / "results.json").write_text(json.dumps(rows, indent=2))
            print(rows[-1], flush=True)


# %% optimized_cost


def optimized_cost(name: str, batch: int, repeat: int, output: Path) -> None:
    torch.manual_seed(42 + repeat)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    model = pretrained_load_model(device)
    use_teacher, start = optimized_options(name)
    teacher = copy.deepcopy(model) if use_teacher else None
    if name != "finetune":
        intervention_adapt(model, "gate", start)
        for n, p in model.named_parameters():
            p.requires_grad_(n.endswith(".cutoff"))
    model.train()
    for i in range(1, start):
        getattr(model, f"block{i}").eval()
    for m in model.modules():
        if isinstance(m, (enn.IIDBatchNorm2d, torch.nn.BatchNorm1d)):
            m.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=0.0001 if name == "finetune" else 0.01)
    dataset = MNIST(".data", train=True, download=True)
    ids = np.random.default_rng(42 + repeat).choice(len(dataset), 512, replace=False)
    x = torch.stack(
        [pretrained_transform(dataset.data[int(i)], float(j % 360)) for j, i in enumerate(ids)]
    ).to(device)
    y = dataset.targets[ids].to(device)

    def step(i: int) -> None:
        indices = torch.arange(i * batch, (i + 1) * batch, device=device) % len(x)
        inputs, labels = (x[indices], y[indices])
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits, labels)
        if teacher is not None:
            with torch.no_grad():
                target = teacher(inputs)
            loss = loss + 0.2 * F.mse_loss(logits, target)
        if name != "finetune":
            loss = (
                loss
                + 0.02
                * torch.stack(
                    [
                        ((m.cutoff - m.freq) / 0.4).sigmoid().mean()
                        for m in model.modules()
                        if isinstance(m, InterventionAdaptedConv)
                    ]
                ).mean()
            )
        loss.backward()
        if i == 0:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
            if name != "finetune":
                assert sum(p.numel() for p in params) == 7 - start
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        optimizer.step()

    for i in range(10):
        step(i)
    optimizer.zero_grad(set_to_none=True)
    ablation_synchronize(device)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for i in range(100):
        step(i)
    ablation_synchronize(device)
    result = {
        "model": name,
        "batch": batch,
        "repeat": repeat,
        "seconds": time.perf_counter() - started,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "trainable": sum(p.numel() for p in params),
    }
    output.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


# %% optimized_summary


def optimized_summary(output: Path) -> None:
    aggregate = {
        name: {
            metric: np.mean(
                [
                    verify_per_image(output / f"seed_{seed}/{name}.npz")[metric]
                    for seed in (42, 43, 44)
                ],
                axis=0,
            )
            for metric in ("accuracy", "tv", "nll", "entropy")
        }
        for name in OPTIMIZED_METHODS
    }
    report: dict[str, Any] = {
        "quality": {n: {k: float(v.mean()) for k, v in a.items()} for n, a in aggregate.items()},
        "cost": {},
        "paired_ci": {},
        "note": "CI over images; rotations and calibration seeds stay paired. Single pretrained model.",
    }
    for name in OPTIMIZED_METHODS[1:]:
        for batch in (16, 64):
            rows = [
                json.loads((output / f"cost_{name}_{batch}_{r}.json").read_text()) for r in range(3)
            ]
            report["cost"][f"{name}_{batch}"] = {
                k: float(np.median([r[k] for r in rows]))
                for k in ("seconds", "peak_mib", "trainable")
            }
        for reference in ("pretrained", "finetune", "cutoff_teacher"):
            if reference == name:
                continue
            deltas = np.stack(
                [aggregate[name][k] - aggregate[reference][k] for k in ("accuracy", "tv")]
            )
            rng = np.random.default_rng(2026)
            draws = np.stack(
                [deltas[:, rng.integers(0, 10000, 10000)].mean(1) for _ in range(2000)]
            )
            ci = np.quantile(draws, [0.025, 0.975], axis=0)
            report["paired_ci"][f"{name} minus {reference}"] = {
                "accuracy_pp": float(deltas[0].mean() * 100),
                "accuracy_ci_pp": (ci[:, 0] * 100).tolist(),
                "tv_delta": float(deltas[1].mean()),
                "tv_ci": ci[:, 1].tolist(),
            }
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


# %% optimized: command-line entry point


def optimized_cli() -> None:
    p = argparse.ArgumentParser(
        description="Teacher ablation and frozen-prefix cutoff, with quality and fresh-process cost tests.\n\npython main.py optimized run --output artifacts/ablation_runs/cutoff_optimized\nReuses the audited /256 MNIST preprocessing. One pretrained checkpoint, three\ncalibration seeds; no training from scratch. Costs exclude I/O and validation."
    )
    p.add_argument("command", choices=["run", "resume", "cost", "summary"])
    p.add_argument("--output", type=Path, default=RUNS_ROOT / "cutoff_optimized")
    p.add_argument("--method", choices=OPTIMIZED_METHODS[1:], default="finetune")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--repeat", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(2)
    match args.command:
        case "run" | "resume":
            args.output.mkdir(parents=True, exist_ok=args.command == "resume")
            (args.output / "protocol.json").write_text(
                json.dumps(
                    {
                        "seeds": [42, 43, 44],
                        "steps": 100,
                        "validation": 1000,
                        "calibration_pool": 4000,
                        "test": 10000,
                        "quality_batch": 16,
                        "cost_batches": [16, 64],
                        "warmup_steps": 10,
                        "cost_repeats": 3,
                        "precision": "FP32 TF32 disabled for timing",
                        "teacher_loss": "0.2 MSE",
                        "cutoff_penalty": 0.02,
                    },
                    indent=2,
                )
            )
            optimized_quality(args.output)
            for batch in (16, 64):
                for repeat in range(3):
                    names = OPTIMIZED_METHODS[1:] if repeat % 2 == 0 else OPTIMIZED_METHODS[:0:-1]
                    for name in names:
                        if (args.output / f"cost_{name}_{batch}_{repeat}.json").exists():
                            continue
                        subprocess.run(
                            [
                                sys.executable,
                                __file__,
                                "optimized",
                                "cost",
                                "--method",
                                name,
                                "--batch",
                                str(batch),
                                "--repeat",
                                str(repeat),
                                "--output",
                                str(args.output / f"cost_{name}_{batch}_{repeat}.json"),
                            ],
                            check=True,
                        )
            optimized_summary(args.output)
        case "cost":
            optimized_cost(args.method, args.batch, args.repeat, args.output)
        case "summary":
            optimized_summary(args.output)


# %% Unified CLI
def main() -> None:
    commands = {
        "synthetic": synthetic_cli,
        "learned": learned_cli,
        "ablation": ablation_cli,
        "pretrained": pretrained_cli,
        "intervention": intervention_cli,
        "audit": audit_cli,
        "verify": verify_cli,
        "benchmark": benchmark_cli,
        "optimized": optimized_cli,
    }
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        print("Commands: " + ", ".join(commands))
        print("Use: uv run python main.py COMMAND --help")
        return
    command = sys.argv.pop(1)
    if command not in commands:
        raise SystemExit(f"Unknown command: {command}")
    commands[command]()


if __name__ == "__main__":
    main()
