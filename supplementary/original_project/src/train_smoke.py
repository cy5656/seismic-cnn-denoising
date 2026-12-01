"""Run a two-epoch smoke test for the residual 1D denoiser."""

import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import ResidualDenoiser1D


INPUT_PATH = Path("results/noisy_D17_1_full_snr20.npz")
CHECKPOINT_PATH = Path("checkpoints/day10_smoke_model.pt")
LOG_PATH = Path("results/logs/day10_smoke_training.csv")

SEED = 20260920
WINDOW_SIZE = 1024
TRAIN_SAMPLES = 256
VAL_SAMPLES = 64
BATCH_SIZE = 32
EPOCHS = 2
LEARNING_RATE = 0.001
TRAIN_TRACE_STOP = 400
DEVICE = "cpu"


class FixedWindowDataset(Dataset):
    """Return reproducible noisy/noise window pairs."""

    def __init__(
        self,
        noisy: np.ndarray,
        noise: np.ndarray,
        trace_indices: np.ndarray,
        sample_count: int,
        window_size: int,
        seed: int,
    ) -> None:
        if noisy.shape != noise.shape:
            raise ValueError("noisy 和 noise 的形状必须一致")
        if noisy.ndim != 2:
            raise ValueError(f"输入必须是二维炮集，实际形状为 {noisy.shape}")
        if window_size > noisy.shape[1]:
            raise ValueError("window_size 不能超过单道采样点数")

        rng = np.random.default_rng(seed)
        self.noisy = noisy
        self.noise = noise
        self.window_size = window_size
        self.trace_indices = rng.choice(
            trace_indices,
            size=sample_count,
            replace=True,
        )
        self.start_indices = rng.integers(
            0,
            noisy.shape[1] - window_size + 1,
            size=sample_count,
        )

    def __len__(self) -> int:
        return len(self.trace_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        trace_index = int(self.trace_indices[index])
        start = int(self.start_indices[index])
        stop = start + self.window_size

        noisy_window = self.noisy[trace_index, start:stop].copy()
        noise_window = self.noise[trace_index, start:stop].copy()

        noisy_tensor = torch.from_numpy(noisy_window).float().unsqueeze(0)
        noise_tensor = torch.from_numpy(noise_window).float().unsqueeze(0)
        return noisy_tensor, noise_tensor


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for noisy_batch, noise_batch in loader:
            noisy_batch = noisy_batch.to(DEVICE)
            noise_batch = noise_batch.to(DEVICE)
            predicted_noise = model(noisy_batch)
            loss = loss_fn(predicted_noise, noise_batch)
            batch_samples = noisy_batch.shape[0]
            total_loss += loss.item() * batch_samples
            total_samples += batch_samples

    return total_loss / total_samples


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    with np.load(INPUT_PATH, allow_pickle=False) as data:
        noisy = data["noisy"]
        noise = data["noise"]

    if noisy.shape[0] <= TRAIN_TRACE_STOP:
        raise ValueError("炮集道数不足，无法建立冒烟训练和验证道段")

    train_dataset = FixedWindowDataset(
        noisy=noisy,
        noise=noise,
        trace_indices=np.arange(0, TRAIN_TRACE_STOP),
        sample_count=TRAIN_SAMPLES,
        window_size=WINDOW_SIZE,
        seed=SEED,
    )
    val_dataset = FixedWindowDataset(
        noisy=noisy,
        noise=noise,
        trace_indices=np.arange(TRAIN_TRACE_STOP, noisy.shape[0]),
        sample_count=VAL_SAMPLES,
        window_size=WINDOW_SIZE,
        seed=SEED + 1,
    )

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = ResidualDenoiser1D().to(DEVICE)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    first_noisy, first_noise = next(iter(train_loader))
    print("设备:", DEVICE)
    print("训练样本数:", len(train_dataset))
    print("验证样本数:", len(val_dataset))
    print("每轮训练批次数:", len(train_loader))
    print("首批含噪输入形状:", tuple(first_noisy.shape))
    print("首批真实噪声形状:", tuple(first_noise.shape))

    history: list[tuple[int, float, float]] = []
    for epoch in range(1, EPOCHS + 1):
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

        train_loss = total_train_loss / total_train_samples
        val_loss = evaluate(model, val_loader, loss_fn)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError("训练或验证损失出现 nan/inf")

        history.append((epoch, train_loss, val_loss))
        print(
            f"Epoch {epoch}/{EPOCHS}: "
            f"train_MSE={train_loss:.10g}, val_MSE={val_loss:.10g}"
        )

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": EPOCHS,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": {
                "window_size": WINDOW_SIZE,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "seed": SEED,
            },
        },
        CHECKPOINT_PATH,
    )

    with LOG_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_mse", "val_mse"])
        writer.writerows(history)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    reloaded_model = ResidualDenoiser1D().to(DEVICE)
    reloaded_model.load_state_dict(checkpoint["model_state_dict"])
    reloaded_model.eval()
    model.eval()

    with torch.no_grad():
        original_prediction = model(first_noisy.to(DEVICE))
        reloaded_prediction = reloaded_model(first_noisy.to(DEVICE))
    reload_difference = torch.max(
        torch.abs(original_prediction - reloaded_prediction)
    ).item()

    print("检查点文件:", CHECKPOINT_PATH)
    print("损失日志:", LOG_PATH)
    print("重新加载后的最大预测差异:", reload_difference)
    print("提醒: 这是流程冒烟测试，不能作为正式去噪结果。")


if __name__ == "__main__":
    main()
