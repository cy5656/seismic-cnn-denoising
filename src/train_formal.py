"""Train the fixed residual 1D denoiser on the formal file split."""

import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import ResidualDenoiser1D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SEISMIC_DATA_ROOT", str(PROJECT_ROOT / "data/Forward_RTM"))).expanduser().resolve()
LATEST_CHECKPOINT = PROJECT_ROOT / "checkpoints/day12_formal_latest.pt"
BEST_CHECKPOINT = PROJECT_ROOT / "checkpoints/day12_formal_best.pt"
LOG_PATH = PROJECT_ROOT / "results/logs/day12_formal_training.csv"

SEED = 20260920
SHAPE = (501, 20_000)
DTYPE = np.dtype("<f4")
EXPECTED_BYTES = int(np.prod(SHAPE) * DTYPE.itemsize)
WINDOW_SIZE = 1024
TARGET_SNR = 20.0
TRAIN_SAMPLES = 6000
VAL_SAMPLES = 1000
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
DEVICE = "cpu"

TRAIN_IDS = tuple(range(1, 25))
VAL_IDS = tuple(range(25, 30))
TEST_IDS = tuple(range(30, 35))
PREFIXES = ("D17", "D17r")


def record_path(prefix: str, number: int) -> Path:
    return (
        DATA_ROOT
        / f"forward_output_{prefix}_{number}_model"
        / "1source_seismogram.bin"
    )


def paths_for(numbers: tuple[int, ...]) -> list[Path]:
    return [record_path(prefix, number) for number in numbers for prefix in PREFIXES]


def validate_paths(paths: list[Path]) -> None:
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"原始炮集不存在: {path}")
        if path.stat().st_size != EXPECTED_BYTES:
            raise ValueError(
                f"原始炮集大小错误: {path}, "
                f"实际{path.stat().st_size}, 预期{EXPECTED_BYTES}"
            )


class FixedNoisyWindowDataset(Dataset):
    """Read fixed clean windows and create reproducible Gaussian noise."""

    def __init__(
        self,
        paths: list[Path],
        sample_count: int,
        seed: int,
    ) -> None:
        validate_paths(paths)
        rng = np.random.default_rng(seed)
        self.paths = paths
        self._records: dict[int, np.memmap] = {}
        self.rejected_zero_windows = 0
        self.record_indices = rng.integers(0, len(paths), size=sample_count)
        self.trace_indices = rng.integers(0, SHAPE[0], size=sample_count)
        self.start_indices = rng.integers(
            0,
            SHAPE[1] - WINDOW_SIZE + 1,
            size=sample_count,
        )
        self.noise_seeds = rng.integers(
            0,
            np.iinfo(np.int64).max,
            size=sample_count,
            dtype=np.int64,
        )
        self._replace_invalid_windows(rng)

    def __len__(self) -> int:
        return len(self.record_indices)

    def _record(self, record_index: int) -> np.memmap:
        if record_index not in self._records:
            self._records[record_index] = np.memmap(
                self.paths[record_index],
                dtype=DTYPE,
                mode="r",
                shape=SHAPE,
            )
        return self._records[record_index]

    def _signal_power(self, index: int) -> float:
        record_index = int(self.record_indices[index])
        trace_index = int(self.trace_indices[index])
        start = int(self.start_indices[index])
        stop = start + WINDOW_SIZE
        signal = np.asarray(
            self._record(record_index)[trace_index, start:stop],
            dtype=np.float64,
        )
        return float(np.mean(signal**2))

    def _replace_invalid_windows(self, rng: np.random.Generator) -> None:
        for index in range(len(self.record_indices)):
            for _ in range(10_000):
                signal_power = self._signal_power(index)
                if signal_power > 0.0 and math.isfinite(signal_power):
                    break
                self.rejected_zero_windows += 1
                self.record_indices[index] = rng.integers(0, len(self.paths))
                self.trace_indices[index] = rng.integers(0, SHAPE[0])
                self.start_indices[index] = rng.integers(
                    0,
                    SHAPE[1] - WINDOW_SIZE + 1,
                )
            else:
                raise RuntimeError(
                    f"第{index}个样本连续10000次未找到非零信号窗口"
                )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record_index = int(self.record_indices[index])
        trace_index = int(self.trace_indices[index])
        start = int(self.start_indices[index])
        stop = start + WINDOW_SIZE

        signal = np.asarray(
            self._record(record_index)[trace_index, start:stop],
            dtype=np.float32,
        ).copy()
        signal_power = float(np.mean(signal.astype(np.float64) ** 2))
        if signal_power <= 0.0 or not math.isfinite(signal_power):
            raise ValueError(f"第{index}个窗口的信号功率无效: {signal_power}")

        rng = np.random.default_rng(int(self.noise_seeds[index]))
        noise0 = rng.normal(0.0, 1.0, WINDOW_SIZE).astype(np.float32)
        noise0_power = float(np.mean(noise0.astype(np.float64) ** 2))
        alpha = math.sqrt(
            signal_power / (noise0_power * 10.0 ** (TARGET_SNR / 10.0))
        )
        noise = (alpha * noise0).astype(np.float32)
        noisy = (signal + noise).astype(np.float32)

        noisy_tensor = torch.from_numpy(noisy).unsqueeze(0)
        noise_tensor = torch.from_numpy(noise).unsqueeze(0)
        return noisy_tensor, noise_tensor


def make_loader(
    dataset: Dataset,
    shuffle: bool,
    seed: int | None = None,
) -> DataLoader:
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for noisy_batch, noise_batch in loader:
            noisy_batch = noisy_batch.to(DEVICE)
            noise_batch = noise_batch.to(DEVICE)
            loss = loss_fn(model(noisy_batch), noise_batch)
            batch_samples = noisy_batch.shape[0]
            total_loss += loss.item() * batch_samples
            total_samples += batch_samples
    return total_loss / total_samples


def config() -> dict[str, object]:
    return {
        "window_size": WINDOW_SIZE,
        "target_snr_db": TARGET_SNR,
        "train_samples": TRAIN_SAMPLES,
        "val_samples": VAL_SAMPLES,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "device": DEVICE,
        "train_ids": list(TRAIN_IDS),
        "val_ids": list(VAL_IDS),
        "test_ids": list(TEST_IDS),
    }


def save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    best_val_mse: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_mse": best_val_mse,
            "config": config(),
        },
        temporary_path,
    )
    temporary_path.replace(path)


def save_history(history: list[tuple[int, float, float, float]]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = LOG_PATH.with_suffix(LOG_PATH.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_mse", "val_mse", "elapsed_seconds"])
        writer.writerows(history)
    temporary_path.replace(LOG_PATH)


def load_history() -> list[tuple[int, float, float, float]]:
    if not LOG_PATH.is_file():
        return []
    with LOG_PATH.open("r", newline="", encoding="utf-8") as file:
        return [
            (
                int(row["epoch"]),
                float(row["train_mse"]),
                float(row["val_mse"]),
                float(row["elapsed_seconds"]),
            )
            for row in csv.DictReader(file)
        ]


def inspect_setup(
    train_dataset: FixedNoisyWindowDataset,
    val_dataset: FixedNoisyWindowDataset,
) -> None:
    check_loader = make_loader(train_dataset, shuffle=False)
    noisy_batch, noise_batch = next(iter(check_loader))
    signal_batch = noisy_batch - noise_batch
    signal_power = torch.mean(signal_batch.double() ** 2).item()
    noise_power = torch.mean(noise_batch.double() ** 2).item()
    actual_snr = 10.0 * math.log10(signal_power / noise_power)

    print("设备:", DEVICE)
    print("训练编号: 1-24; 炮集文件数:", len(train_dataset.paths))
    print("验证编号: 25-29; 炮集文件数:", len(val_dataset.paths))
    print("保留测试编号: 30-34; 炮集文件数:", len(paths_for(TEST_IDS)))
    print("训练窗口数:", len(train_dataset))
    print("验证窗口数:", len(val_dataset))
    print("训练集跳过的零功率候选窗口:", train_dataset.rejected_zero_windows)
    print("验证集跳过的零功率候选窗口:", val_dataset.rejected_zero_windows)
    print("每轮训练批次数:", math.ceil(len(train_dataset) / BATCH_SIZE))
    print("每轮验证批次数:", math.ceil(len(val_dataset) / BATCH_SIZE))
    print("首批含噪输入形状和类型:", tuple(noisy_batch.shape), noisy_batch.dtype)
    print("首批真实噪声形状和类型:", tuple(noise_batch.shape), noise_batch.dtype)
    print("首批实际SNR(dB):", actual_snr)
    print("数据交集检查: 训练、验证、测试编号互不重叠")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="只检查正式配置和首批数据，不训练或写入结果",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从最新正式检查点继续训练",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.check_only and args.resume:
        raise ValueError("--check-only 与 --resume 不能同时使用")

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train_dataset = FixedNoisyWindowDataset(
        paths_for(TRAIN_IDS), TRAIN_SAMPLES, SEED
    )
    val_dataset = FixedNoisyWindowDataset(
        paths_for(VAL_IDS), VAL_SAMPLES, SEED + 1
    )
    validate_paths(paths_for(TEST_IDS))
    inspect_setup(train_dataset, val_dataset)

    if args.check_only:
        print("正式训练配置检查: 全部通过；未训练、未写入结果")
        return

    if not args.resume and any(path.exists() for path in (LATEST_CHECKPOINT, BEST_CHECKPOINT, LOG_PATH)):
        raise FileExistsError(
            "已有模型或训练产物。请使用 run_coursework.py retrain 新建工作目录；恢复训练才使用 --resume，"
            "脚本不会自动覆盖已有正式结果。"
        )

    model = ResidualDenoiser1D().to(DEVICE)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    start_epoch = 1
    best_val_mse = math.inf
    history: list[tuple[int, float, float, float]] = []

    if args.resume:
        if not LATEST_CHECKPOINT.is_file():
            raise FileNotFoundError(f"没有可恢复的检查点: {LATEST_CHECKPOINT}")
        checkpoint = torch.load(
            LATEST_CHECKPOINT,
            map_location=DEVICE,
            weights_only=True,
        )
        if checkpoint["config"] != config():
            raise ValueError("检查点配置与当前固定正式配置不一致")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_mse = float(checkpoint["best_val_mse"])
        history = load_history()
        if len(history) != start_epoch - 1:
            raise ValueError("CSV轮数与检查点轮数不一致，停止恢复训练")

    if start_epoch > EPOCHS:
        print(f"正式训练已经完成{EPOCHS}轮，无需继续。")
        return

    val_loader = make_loader(val_dataset, shuffle=False)
    training_start = time.perf_counter()
    for epoch in range(start_epoch, EPOCHS + 1):
        train_loader = make_loader(
            train_dataset,
            shuffle=True,
            seed=SEED + epoch,
        )
        model.train()
        total_train_loss = 0.0
        total_train_samples = 0

        for noisy_batch, noise_batch in train_loader:
            noisy_batch = noisy_batch.to(DEVICE)
            noise_batch = noise_batch.to(DEVICE)
            optimizer.zero_grad()
            predicted_noise = model(noisy_batch)
            loss = loss_fn(predicted_noise, noise_batch)
            loss.backward()
            optimizer.step()

            batch_samples = noisy_batch.shape[0]
            total_train_loss += loss.item() * batch_samples
            total_train_samples += batch_samples

        train_mse = total_train_loss / total_train_samples
        val_mse = evaluate(model, val_loader, loss_fn)
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise RuntimeError("训练或验证损失出现nan/inf，训练停止")

        elapsed = time.perf_counter() - training_start
        history.append((epoch, train_mse, val_mse, elapsed))
        improved = val_mse < best_val_mse
        if improved:
            best_val_mse = val_mse

        save_checkpoint(
            LATEST_CHECKPOINT,
            epoch,
            model,
            optimizer,
            best_val_mse,
        )
        if improved:
            save_checkpoint(
                BEST_CHECKPOINT,
                epoch,
                model,
                optimizer,
                best_val_mse,
            )
        save_history(history)
        print(
            f"Epoch {epoch}/{EPOCHS}: train_MSE={train_mse:.10g}, "
            f"val_MSE={val_mse:.10g}, elapsed={elapsed:.1f}s"
        )

    print("最新检查点:", LATEST_CHECKPOINT)
    print("最佳检查点:", BEST_CHECKPOINT)
    print("损失日志:", LOG_PATH)
    print("正式训练完成；测试集尚未使用。")


if __name__ == "__main__":
    main()
