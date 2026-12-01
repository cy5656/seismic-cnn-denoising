"""Validate Day 10 data, checkpoint, and loss-log artifacts."""

import csv
import math
from pathlib import Path

import numpy as np
import torch

from model import ResidualDenoiser1D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "results/noisy_D17_1_full_snr20.npz"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/day10_smoke_model.pt"
LOG_PATH = PROJECT_ROOT / "results/logs/day10_smoke_training.csv"

EXPECTED_KEYS = {"signal", "noise", "noisy", "target_snr", "actual_snr", "seed"}
EXPECTED_SHAPE = (501, 20_000)
EXPECTED_DTYPE = np.dtype("float32")
WINDOW_SIZE = 1024
DEVICE = "cpu"


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"文件为空: {path}")


def check_input() -> torch.Tensor:
    require_file(INPUT_PATH)
    with np.load(INPUT_PATH, allow_pickle=False) as data:
        keys = set(data.files)
        missing_keys = EXPECTED_KEYS - keys
        if missing_keys:
            raise KeyError(f"NPZ缺少键: {sorted(missing_keys)}")

        signal = data["signal"]
        noise = data["noise"]
        noisy = data["noisy"]

    for name, array in {"signal": signal, "noise": noise, "noisy": noisy}.items():
        if array.shape != EXPECTED_SHAPE:
            raise ValueError(f"{name}形状错误: {array.shape}")
        if array.dtype != EXPECTED_DTYPE:
            raise TypeError(f"{name}类型错误: {array.dtype}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name}包含nan或inf")

    noisy_window = noisy[250, :WINDOW_SIZE]
    input_tensor = torch.from_numpy(noisy_window.copy()).unsqueeze(0).unsqueeze(0)
    if input_tensor.shape != (1, 1, WINDOW_SIZE):
        raise ValueError(f"CNN输入形状错误: {tuple(input_tensor.shape)}")
    if input_tensor.dtype != torch.float32:
        raise TypeError(f"CNN输入类型错误: {input_tensor.dtype}")

    print("[通过] 输入文件:", INPUT_PATH)
    print("[通过] NPZ键名:", sorted(keys))
    print("[通过] signal/noise/noisy形状:", signal.shape)
    print("[通过] signal/noise/noisy类型:", signal.dtype)
    print("[通过] CNN窗口形状和类型:", tuple(input_tensor.shape), input_tensor.dtype)
    return input_tensor


def check_checkpoint(input_tensor: torch.Tensor) -> None:
    require_file(CHECKPOINT_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    required_keys = {"epoch", "model_state_dict", "optimizer_state_dict", "config"}
    missing_keys = required_keys - set(checkpoint)
    if missing_keys:
        raise KeyError(f"检查点缺少键: {sorted(missing_keys)}")

    model = ResidualDenoiser1D().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        predicted_noise = model(input_tensor.to(DEVICE))

    if predicted_noise.shape != input_tensor.shape:
        raise ValueError(f"模型输出形状错误: {tuple(predicted_noise.shape)}")
    if not torch.isfinite(predicted_noise).all():
        raise ValueError("模型输出包含nan或inf")

    print("[通过] 检查点文件:", CHECKPOINT_PATH)
    print("[通过] 检查点轮数:", checkpoint["epoch"])
    print("[通过] 检查点配置:", checkpoint["config"])
    print("[通过] 模型重新加载及输出形状:", tuple(predicted_noise.shape))


def check_log() -> None:
    require_file(LOG_PATH)
    with LOG_PATH.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 2:
        raise ValueError(f"损失日志应有2轮记录，实际为{len(rows)}轮")
    for row in rows:
        train_mse = float(row["train_mse"])
        val_mse = float(row["val_mse"])
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise ValueError(f"第{row['epoch']}轮损失包含nan或inf")

    print("[通过] 损失日志:", LOG_PATH)
    print("[通过] 损失记录轮数:", len(rows))
    print("[通过] 最后一轮MSE:", rows[-1]["train_mse"], rows[-1]["val_mse"])


def main() -> None:
    print("项目根目录:", PROJECT_ROOT)
    input_tensor = check_input()
    check_checkpoint(input_tensor)
    check_log()
    print("第11天训练产物检查: 全部通过")


if __name__ == "__main__":
    main()
