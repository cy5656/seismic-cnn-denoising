"""Plot formal-training curves and one fixed validation denoising example."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from model import ResidualDenoiser1D
from train_formal import (
    SEED,
    VAL_IDS,
    VAL_SAMPLES,
    FixedNoisyWindowDataset,
    paths_for,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/day12_formal_best.pt"
LOG_PATH = PROJECT_ROOT / "results/logs/day12_formal_training.csv"
FIGURE_DIR = PROJECT_ROOT / "results/figures"
TABLE_DIR = PROJECT_ROOT / "results/tables"
CURVE_PATH = FIGURE_DIR / "day14_training_curve.png"
EXAMPLE_PATH = FIGURE_DIR / "day14_cnn_validation_example.png"
METRICS_PATH = TABLE_DIR / "day14_validation_example_metrics.csv"

DT_SECONDS = 0.0001
VALIDATION_SAMPLE_INDEX = 0
DEVICE = "cpu"


def require_nonempty(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"文件为空: {path}")


def load_history() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    require_nonempty(LOG_PATH)
    with LOG_PATH.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("训练日志没有数据")

    epochs = np.array([int(row["epoch"]) for row in rows])
    train_mse = np.array([float(row["train_mse"]) for row in rows])
    val_mse = np.array([float(row["val_mse"]) for row in rows])
    if not np.isfinite(train_mse).all() or not np.isfinite(val_mse).all():
        raise ValueError("训练日志包含nan或inf")
    return epochs, train_mse, val_mse


def mse(reference: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean((prediction.astype(np.float64) - reference) ** 2))


def snr_db(reference: np.ndarray, prediction: np.ndarray) -> float:
    signal_power = float(np.mean(reference.astype(np.float64) ** 2))
    error_power = mse(reference, prediction)
    if signal_power <= 0.0 or error_power <= 0.0:
        raise ValueError("信号功率和误差功率必须大于0")
    return 10.0 * math.log10(signal_power / error_power)


def main() -> None:
    epochs, train_mse, val_mse = load_history()
    require_nonempty(CHECKPOINT_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model = ResidualDenoiser1D().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    val_dataset = FixedNoisyWindowDataset(
        paths_for(VAL_IDS),
        VAL_SAMPLES,
        SEED + 1,
    )
    noisy_tensor, true_noise_tensor = val_dataset[VALIDATION_SAMPLE_INDEX]
    input_batch = noisy_tensor.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        predicted_noise_tensor = model(input_batch).squeeze(0).cpu()

    noisy = noisy_tensor.squeeze(0).numpy()
    true_noise = true_noise_tensor.squeeze(0).numpy()
    predicted_noise = predicted_noise_tensor.squeeze(0).numpy()
    signal = noisy - true_noise
    denoised = noisy - predicted_noise

    arrays = {
        "signal": signal,
        "noisy": noisy,
        "true_noise": true_noise,
        "predicted_noise": predicted_noise,
        "denoised": denoised,
    }
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("验证样本或模型输出包含nan/inf")

    input_mse = mse(signal, noisy)
    output_mse = mse(signal, denoised)
    input_rmse = math.sqrt(input_mse)
    output_rmse = math.sqrt(output_mse)
    input_snr = snr_db(signal, noisy)
    output_snr = snr_db(signal, denoised)
    snr_improvement = output_snr - input_snr

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.semilogy(epochs, train_mse, marker="o", label="Training MSE")
    axis.semilogy(epochs, val_mse, marker="s", label="Validation MSE")
    best_position = int(np.argmin(val_mse))
    axis.scatter(
        epochs[best_position],
        val_mse[best_position],
        color="crimson",
        zorder=3,
        label=f"Best validation: epoch {epochs[best_position]}",
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE (log scale)")
    axis.set_title("Formal training and validation loss")
    axis.set_xticks(epochs)
    axis.grid(alpha=0.3, which="both")
    axis.legend()
    fig.tight_layout()
    fig.savefig(CURVE_PATH, dpi=180)
    plt.close(fig)

    time_ms = np.arange(signal.size) * DT_SECONDS * 1000.0
    signal_limit = 1.05 * max(
        float(np.max(np.abs(signal))),
        float(np.max(np.abs(noisy))),
        float(np.max(np.abs(denoised))),
    )
    noise_limit = 1.05 * max(
        float(np.max(np.abs(true_noise))),
        float(np.max(np.abs(predicted_noise))),
    )
    records = [
        ("Clean signal", signal, signal_limit),
        (f"Noisy input (SNR = {input_snr:.2f} dB)", noisy, signal_limit),
        (f"CNN denoised (SNR = {output_snr:.2f} dB)", denoised, signal_limit),
        ("True noise", true_noise, noise_limit),
        ("Predicted noise", predicted_noise, noise_limit),
    ]

    fig, axes = plt.subplots(5, 1, figsize=(12, 12))
    for axis, (title, values, amplitude_limit) in zip(axes, records):
        axis.plot(time_ms, values, linewidth=0.8)
        axis.set_title(title)
        axis.set_xlabel("Time (ms)")
        axis.set_ylabel("Amplitude")
        axis.set_xlim(float(time_ms[0]), float(time_ms[-1]))
        if amplitude_limit > 0.0:
            axis.set_ylim(-amplitude_limit, amplitude_limit)
        axis.grid(alpha=0.25)
    fig.suptitle("Fixed validation window: residual CNN denoising", y=0.995)
    fig.tight_layout()
    fig.savefig(EXAMPLE_PATH, dpi=180)
    plt.close(fig)

    record_index = int(val_dataset.record_indices[VALIDATION_SAMPLE_INDEX])
    trace_index = int(val_dataset.trace_indices[VALIDATION_SAMPLE_INDEX])
    start = int(val_dataset.start_indices[VALIDATION_SAMPLE_INDEX])
    source_path = val_dataset.paths[record_index]
    with METRICS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["item", "value"])
        writer.writerow(["checkpoint_epoch", checkpoint["epoch"]])
        writer.writerow(["source", source_path])
        writer.writerow(["trace_index", trace_index])
        writer.writerow(["start_index", start])
        writer.writerow(["stop_index", start + signal.size])
        writer.writerow(["input_mse", input_mse])
        writer.writerow(["output_mse", output_mse])
        writer.writerow(["input_rmse", input_rmse])
        writer.writerow(["output_rmse", output_rmse])
        writer.writerow(["input_snr_db", input_snr])
        writer.writerow(["output_snr_db", output_snr])
        writer.writerow(["snr_improvement_db", snr_improvement])

    print("最佳检查点轮数:", checkpoint["epoch"])
    print("验证样本来源:", source_path)
    print("验证样本道索引:", trace_index)
    print("验证样本采样范围:", start, "到", start + signal.size - 1)
    print("输入MSE:", input_mse)
    print("输出MSE:", output_mse)
    print("输入SNR(dB):", input_snr)
    print("输出SNR(dB):", output_snr)
    print("SNR提升量(dB):", snr_improvement)
    print("损失曲线:", CURVE_PATH)
    print("CNN验证结果图:", EXAMPLE_PATH)
    print("验证样本指标表:", METRICS_PATH)
    print("提醒: 这是验证样本结果，不是最终测试集结论。")


if __name__ == "__main__":
    main()
