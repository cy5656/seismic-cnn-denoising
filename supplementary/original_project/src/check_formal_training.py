"""Validate the completed formal-training artifacts without retraining."""

import csv
import math
from pathlib import Path

import torch

from model import ResidualDenoiser1D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LATEST_PATH = PROJECT_ROOT / "checkpoints/day12_formal_latest.pt"
BEST_PATH = PROJECT_ROOT / "checkpoints/day12_formal_best.pt"
LOG_PATH = PROJECT_ROOT / "results/logs/day12_formal_training.csv"
EXPECTED_EPOCHS = 15
EXPECTED_WINDOW_SIZE = 1024
DEVICE = "cpu"


def require_nonempty(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"文件为空: {path}")


def load_history() -> list[dict[str, float]]:
    require_nonempty(LOG_PATH)
    with LOG_PATH.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != EXPECTED_EPOCHS:
        raise ValueError(
            f"CSV应记录{EXPECTED_EPOCHS}轮，实际记录{len(rows)}轮"
        )

    history: list[dict[str, float]] = []
    for expected_epoch, row in enumerate(rows, start=1):
        epoch = int(row["epoch"])
        if epoch != expected_epoch:
            raise ValueError(
                f"CSV轮次不连续: 预期{expected_epoch}，实际{epoch}"
            )
        values = {
            "epoch": float(epoch),
            "train_mse": float(row["train_mse"]),
            "val_mse": float(row["val_mse"]),
            "elapsed_seconds": float(row["elapsed_seconds"]),
        }
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"第{epoch}轮包含nan或inf")
        history.append(values)
    return history


def load_checkpoint(path: Path) -> dict:
    require_nonempty(path)
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    required_keys = {
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "best_val_mse",
        "config",
    }
    missing_keys = required_keys - set(checkpoint)
    if missing_keys:
        raise KeyError(f"{path.name}缺少字段: {sorted(missing_keys)}")
    return checkpoint


def main() -> None:
    history = load_history()
    latest = load_checkpoint(LATEST_PATH)
    best = load_checkpoint(BEST_PATH)

    latest_epoch = int(latest["epoch"])
    best_epoch = int(best["epoch"])
    best_row = min(history, key=lambda row: row["val_mse"])
    csv_best_epoch = int(best_row["epoch"])
    csv_best_val = best_row["val_mse"]

    if latest_epoch != EXPECTED_EPOCHS:
        raise ValueError(f"最新检查点轮次错误: {latest_epoch}")
    if best_epoch != csv_best_epoch:
        raise ValueError(
            f"最佳检查点轮次{best_epoch}与CSV最佳轮次{csv_best_epoch}不一致"
        )
    if not math.isclose(
        float(best["best_val_mse"]),
        csv_best_val,
        rel_tol=1e-7,
        abs_tol=0.0,
    ):
        raise ValueError("最佳检查点记录的验证MSE与CSV不一致")
    if latest["config"] != best["config"]:
        raise ValueError("最新检查点与最佳检查点的配置不一致")

    model = ResidualDenoiser1D().to(DEVICE)
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    test_input = torch.zeros(1, 1, EXPECTED_WINDOW_SIZE, dtype=torch.float32)
    with torch.no_grad():
        predicted_noise = model(test_input)
    if predicted_noise.shape != test_input.shape:
        raise ValueError(f"模型输出形状错误: {tuple(predicted_noise.shape)}")
    if not torch.isfinite(predicted_noise).all():
        raise ValueError("模型输出包含nan或inf")

    first = history[0]
    last = history[-1]
    train_reduction = first["train_mse"] / last["train_mse"]
    val_reduction = first["val_mse"] / last["val_mse"]

    print("[通过] CSV记录轮数:", len(history))
    print("[通过] 最新检查点轮数:", latest_epoch)
    print("[通过] 最佳检查点轮数:", best_epoch)
    print("[通过] 最佳验证MSE:", csv_best_val)
    print("[通过] 最终训练MSE:", last["train_mse"])
    print("[通过] 最终验证MSE:", last["val_mse"])
    print("[通过] 训练MSE相对第1轮下降倍数:", train_reduction)
    print("[通过] 验证MSE相对第1轮下降倍数:", val_reduction)
    print("[通过] 总训练时间(秒):", last["elapsed_seconds"])
    print("[通过] 最佳模型加载后的输出形状:", tuple(predicted_noise.shape))
    print("[通过] 固定配置:", best["config"])
    print("第13天正式训练产物验收: 全部通过")


if __name__ == "__main__":
    main()
