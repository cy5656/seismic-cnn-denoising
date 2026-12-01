"""Run learning-rate experiments with the formal training split and seeds."""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_formal as formal
from model import ResidualDenoiser1D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_CHECKPOINT = PROJECT_ROOT / "checkpoints/day12_formal_best.pt"
RATES = {"0.01": 0.01, "0.0001": 0.0001}


def experiment_paths(rate_name: str) -> tuple[Path, Path, Path]:
    label = rate_name.replace(".", "p")
    return (
        PROJECT_ROOT / f"checkpoints/lr_{label}_latest.pt",
        PROJECT_ROOT / f"checkpoints/lr_{label}_best.pt",
        PROJECT_ROOT / f"results/logs/lr_{label}_training.csv",
    )


def save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    best_val_mse: float,
    experiment_config: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_mse": best_val_mse,
            "config": experiment_config,
        },
        temporary,
    )
    temporary.replace(path)


def save_history(path: Path, history: list[tuple[int, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_mse", "val_mse", "elapsed_seconds"])
        writer.writerows(history)
    temporary.replace(path)


def load_history(path: Path) -> list[tuple[int, float, float, float]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return [
            (
                int(row["epoch"]),
                float(row["train_mse"]),
                float(row["val_mse"]),
                float(row["elapsed_seconds"]),
            )
            for row in csv.DictReader(file)
        ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--learning-rate", choices=RATES, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.check_only and args.resume:
        parser.error("--check-only 与 --resume 不能同时使用")

    rate = RATES[args.learning_rate]
    latest_path, best_path, log_path = experiment_paths(args.learning_rate)
    baseline = torch.load(BASELINE_CHECKPOINT, map_location="cpu", weights_only=True)
    baseline_config = formal.config()
    if baseline["config"] != baseline_config:
        raise ValueError("正式基准检查点配置与当前代码不一致")
    experiment_config = {**baseline_config, "learning_rate": rate}

    np.random.seed(formal.SEED)
    torch.manual_seed(formal.SEED)
    train_dataset = formal.FixedNoisyWindowDataset(
        formal.paths_for(formal.TRAIN_IDS), formal.TRAIN_SAMPLES, formal.SEED
    )
    val_dataset = formal.FixedNoisyWindowDataset(
        formal.paths_for(formal.VAL_IDS), formal.VAL_SAMPLES, formal.SEED + 1
    )
    formal.inspect_setup(train_dataset, val_dataset)
    print("基准学习率:", baseline_config["learning_rate"])
    print("本次学习率:", rate)
    print("其余配置与基准检查点一致:", True)
    print("本次损失日志路径:", log_path)
    if args.check_only:
        print("配置检查通过；没有训练或写入实验结果。")
        return

    if not args.resume and any(
        path.exists() for path in (latest_path, best_path, log_path)
    ):
        raise FileExistsError("该学习率已有产物；请核对并使用 --resume")

    model = ResidualDenoiser1D().to(formal.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    loss_fn = nn.MSELoss()
    history: list[tuple[int, float, float, float]] = []
    start_epoch = 1
    best_val_mse = math.inf
    if args.resume:
        if not latest_path.is_file() or not log_path.is_file():
            raise FileNotFoundError("恢复训练需要最新检查点和损失日志")
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != experiment_config:
            raise ValueError("检查点配置与当前实验不一致")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_mse = float(checkpoint["best_val_mse"])
        history = load_history(log_path)
        if len(history) != start_epoch - 1 or any(
            row[0] != index for index, row in enumerate(history, start=1)
        ):
            raise ValueError("CSV轮次与最新检查点不一致")

    if start_epoch > formal.EPOCHS:
        print(f"该学习率已完成{formal.EPOCHS}轮，无需继续。")
        return

    elapsed_before = history[-1][3] if history else 0.0
    training_start = time.perf_counter()
    val_loader = formal.make_loader(val_dataset, shuffle=False)
    for epoch in range(start_epoch, formal.EPOCHS + 1):
        train_loader = formal.make_loader(
            train_dataset, shuffle=True, seed=formal.SEED + epoch
        )
        model.train()
        total_train_loss = 0.0
        total_train_samples = 0
        for noisy_batch, noise_batch in train_loader:
            noisy_batch = noisy_batch.to(formal.DEVICE)
            noise_batch = noise_batch.to(formal.DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(noisy_batch), noise_batch)
            loss.backward()
            optimizer.step()
            batch_samples = noisy_batch.shape[0]
            total_train_loss += loss.item() * batch_samples
            total_train_samples += batch_samples

        train_mse = total_train_loss / total_train_samples
        val_mse = formal.evaluate(model, val_loader, loss_fn)
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise RuntimeError("训练或验证损失出现nan/inf，训练停止")
        elapsed = elapsed_before + time.perf_counter() - training_start
        history.append((epoch, train_mse, val_mse, elapsed))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            improved = True
        else:
            improved = False
        save_checkpoint(
            latest_path, epoch, model, optimizer, best_val_mse, experiment_config
        )
        if improved:
            save_checkpoint(
                best_path, epoch, model, optimizer, best_val_mse, experiment_config
            )
        save_history(log_path, history)
        print(
            f"Epoch {epoch}/{formal.EPOCHS}: train_MSE={train_mse:.10g}, "
            f"val_MSE={val_mse:.10g}, elapsed={elapsed:.1f}s",
            flush=True,
        )

    print("最佳验证MSE:", best_val_mse)
    print("最新检查点:", latest_path)
    print("最佳检查点:", best_path)
    print("损失日志:", log_path)
    print("本实验仅使用训练和验证集。")


if __name__ == "__main__":
    main()
