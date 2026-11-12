"""Воспроизводимый baseline для статьи об инвариантных нейронных сетях.

Файл можно запускать целиком из командной строки или выполнять по блокам
``# %%`` в редакторе с поддержкой notebook cells.

Примеры:
    python main.py smoke
    python main.py train
    python main.py figures
    python main.py all
    python main.py check
"""

# %% Imports
from __future__ import annotations

import argparse
import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

try:
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ModuleNotFoundError as error:
    raise SystemExit(
        "Missing research dependency. Install NumPy and PyTorch before running: "
        "`python -m pip install numpy torch`."
    ) from error


# %% Paths and configuration
RESULTS_PATH: Final = Path("results.csv")
ACCURACY_FIGURE_PATH: Final = Path("figure_accuracy.pdf")
INVARIANCE_FIGURE_PATH: Final = Path("figure_invariance_error.pdf")


@dataclass(frozen=True)
class Config:
    seed: int = 42
    image_size: int = 28
    number_of_classes: int = 4
    train_samples: int = 4_000
    test_samples: int = 2_000
    batch_size: int = 128
    epochs: int = 15
    learning_rate: float = 1e-3
    noise_std: float = 0.12
    translation_jitter: int = 2


SMOKE_CONFIG: Final = Config(
    train_samples=256,
    test_samples=128,
    batch_size=64,
    epochs=1,
)
FULL_CONFIG: Final = Config()


class ResultRow(TypedDict):
    model: str
    seed: int
    rotation_degrees: int
    accuracy: float
    invariance_error: float
    parameters: int
    train_seconds: float


# %% Reproducibility
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# %% Synthetic shape data
def canonical_shape(label: int, size: int) -> np.ndarray:
    """Создаёт каноническое бинарное изображение одного из четырёх классов."""
    image = np.zeros((size, size), dtype=np.float32)
    center = size // 2

    match label:
        case 0:  # Полоса
            image[center - 2 : center + 2, 5 : size - 5] = 1.0
        case 1:  # L
            image[5 : size - 5, 6:10] = 1.0
            image[size - 9 : size - 5, 6 : size - 6] = 1.0
        case 2:  # T
            image[5:9, 5 : size - 5] = 1.0
            image[5 : size - 5, center - 2 : center + 2] = 1.0
        case 3:  # Ступенька
            image[5:9, 5 : size - 9] = 1.0
            image[5 : center + 2, size - 13 : size - 9] = 1.0
            image[center - 2 : center + 2, 9 : size - 9] = 1.0
            image[center - 2 : size - 5, 9:13] = 1.0
            image[size - 9 : size - 5, 9 : size - 5] = 1.0
        case _:
            raise ValueError(f"Unknown shape label: {label}")

    return image


def translate_without_wrap(
    image: np.ndarray,
    shift_y: int,
    shift_x: int,
) -> np.ndarray:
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
        source_y_start:source_y_end,
        source_x_start:source_x_end,
    ]
    return output


def generate_dataset(
    sample_count: int,
    config: Config,
    *,
    rotations: tuple[int, ...],
    seed_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Генерирует фигуры, метки классов и номера поворотов из группы C4."""
    rng = np.random.default_rng(config.seed + seed_offset)
    images = np.empty(
        (sample_count, 1, config.image_size, config.image_size),
        dtype=np.float32,
    )
    labels = np.empty(sample_count, dtype=np.int64)
    rotation_ids = np.empty(sample_count, dtype=np.int64)

    for index in range(sample_count):
        label = int(rng.integers(config.number_of_classes))
        rotation_id = int(rotations[index % len(rotations)])
        image = canonical_shape(label, config.image_size)

        shift_y = int(rng.integers(-config.translation_jitter, config.translation_jitter + 1))
        shift_x = int(rng.integers(-config.translation_jitter, config.translation_jitter + 1))
        image = translate_without_wrap(image, shift_y, shift_x)
        image = np.rot90(image, k=rotation_id).copy()

        intensity = float(rng.uniform(0.75, 1.25))
        noise = rng.normal(0.0, config.noise_std, image.shape).astype(np.float32)
        image = np.clip(intensity * image + noise, 0.0, 1.0)

        images[index, 0] = image
        labels[index] = label
        rotation_ids[index] = rotation_id

    permutation = rng.permutation(sample_count)
    return images[permutation], labels[permutation], rotation_ids[permutation]


def make_loaders(
    config: Config,
) -> tuple[DataLoader, DataLoader]:
    """Обучение использует одну ориентацию, тест использует всю группу C4."""
    train_x, train_y, train_r = generate_dataset(
        config.train_samples,
        config,
        rotations=(0,),
        seed_offset=0,
    )
    test_x, test_y, test_r = generate_dataset(
        config.test_samples,
        config,
        rotations=(0, 1, 2, 3),
        seed_offset=1,
    )

    train_dataset = TensorDataset(
        torch.from_numpy(train_x),
        torch.from_numpy(train_y),
        torch.from_numpy(train_r),
    )
    test_dataset = TensorDataset(
        torch.from_numpy(test_x),
        torch.from_numpy(test_y),
        torch.from_numpy(test_r),
    )

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )
    return train_loader, test_loader


# %% Models
class SmallCNN(nn.Module):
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


class C4InvariantCNN(nn.Module):
    """Инвариантная модель, полученная усреднением предсказаний по C4.

    Для любого поворота ``h`` из C4 выполняется

        F(h x) = 1/|C4| sum_g backbone(g h x) = F(x).

    Эта конструкция служит первым проверяемым baseline. В дальнейшем её можно
    заменить внутренними C4- или SE(2)-эквивариантными слоями.
    """

    def __init__(self, number_of_classes: int) -> None:
        super().__init__()
        self.backbone = SmallCNN(number_of_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        orbit_logits = [
            self.backbone(torch.rot90(inputs, k=rotation_id, dims=(-2, -1)))
            for rotation_id in range(4)
        ]
        return torch.stack(orbit_logits, dim=0).mean(dim=0)


def make_model(model_name: str, config: Config) -> nn.Module:
    match model_name:
        case "cnn":
            return SmallCNN(config.number_of_classes)
        case "c4_invariant":
            return C4InvariantCNN(config.number_of_classes)
        case _:
            raise ValueError(f"Unknown model: {model_name}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# %% Training and evaluation
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    config: Config,
    device: torch.device,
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


@torch.no_grad()
def invariance_error(
    model: nn.Module,
    inputs: torch.Tensor,
) -> float:
    """Средняя относительная ошибка F(gx) = F(x) по ненулевым g из C4."""
    reference = model(inputs)
    denominator = reference.norm(dim=1).clamp_min(1e-8)
    errors: list[torch.Tensor] = []

    for rotation_id in range(1, 4):
        transformed = torch.rot90(inputs, k=rotation_id, dims=(-2, -1))
        transformed_logits = model(transformed)
        relative_error = (transformed_logits - reference).norm(dim=1) / denominator
        errors.append(relative_error)

    return float(torch.cat(errors).mean().item())


@torch.no_grad()
def evaluate_by_rotation(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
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

        error_sum += invariance_error(model, inputs)
        batch_count += 1

    accuracy = {
        rotation_id: correct[rotation_id] / max(totals[rotation_id], 1) for rotation_id in range(4)
    }
    return accuracy, error_sum / max(batch_count, 1)


def run_single_model(
    model_name: str,
    config: Config,
    device: torch.device,
) -> list[ResultRow]:
    print(f"\nmodel={model_name} device={device}")
    seed_everything(config.seed)
    train_loader, test_loader = make_loaders(config)
    model = make_model(model_name, config)
    train_seconds = train_model(model, train_loader, config, device)
    accuracy, error = evaluate_by_rotation(model, test_loader, device)
    parameter_count = count_parameters(model)

    return [
        ResultRow(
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


def run_suite(config: Config) -> list[ResultRow]:
    seed_everything(config.seed)
    device = select_device()
    rows: list[ResultRow] = []

    for model_name in ("cnn", "c4_invariant"):
        rows.extend(
            run_single_model(
                model_name,
                config,
                device,
            )
        )

    write_results(rows, RESULTS_PATH)
    return rows


# %% Result serialization
def write_results(rows: list[ResultRow], path: Path) -> None:
    fieldnames = list(ResultRow.__annotations__.keys())
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}")


def read_results(path: Path) -> list[ResultRow]:
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run `python main.py train` first")

    rows: list[ResultRow] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        for raw_row in csv.DictReader(file):
            rows.append(
                ResultRow(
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


# %% Figures
def make_figures(rows: list[ResultRow]) -> None:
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
        angles = np.asarray(
            [row["rotation_degrees"] for row in model_rows],
            dtype=np.int64,
        )
        accuracy = np.asarray(
            [row["accuracy"] for row in model_rows],
            dtype=np.float64,
        )
        plt.plot(angles, accuracy, marker="o", label=model_name)

    plt.xlabel("Rotation, degrees")
    plt.ylabel("Accuracy")
    plt.xticks([0, 90, 180, 270])
    plt.ylim(0.0, 1.02)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ACCURACY_FIGURE_PATH, bbox_inches="tight")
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
    plt.savefig(INVARIANCE_FIGURE_PATH, bbox_inches="tight")
    plt.close()

    print(f"saved {ACCURACY_FIGURE_PATH}")
    print(f"saved {INVARIANCE_FIGURE_PATH}")


# %% Internal checks
def run_checks() -> None:
    config = SMOKE_CONFIG
    seed_everything(config.seed)

    for label in range(config.number_of_classes):
        shape = canonical_shape(label, config.image_size)
        assert shape.shape == (config.image_size, config.image_size)
        assert shape.dtype == np.float32
        assert 0.0 <= float(shape.min()) <= float(shape.max()) <= 1.0

    inputs = torch.randn(3, 1, config.image_size, config.image_size)
    for model_name in ("cnn", "c4_invariant"):
        model = make_model(model_name, config)
        output = model(inputs)
        assert output.shape == (3, config.number_of_classes)
        assert torch.isfinite(output).all()

    invariant_model = make_model("c4_invariant", config).eval()
    error = invariance_error(invariant_model, inputs)
    assert error < 1e-5, error
    print(f"checks passed; C4 invariance error={error:.3e}")


# %% Command-line interface
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="smoke",
        choices=("smoke", "train", "figures", "all", "check"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    match args.command:
        case "smoke":
            rows = run_suite(SMOKE_CONFIG)
            make_figures(rows)
        case "train":
            run_suite(FULL_CONFIG)
        case "figures":
            make_figures(read_results(RESULTS_PATH))
        case "all":
            rows = run_suite(FULL_CONFIG)
            make_figures(rows)
        case "check":
            run_checks()
        case _:
            raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
