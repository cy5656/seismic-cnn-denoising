"""Evaluate the frozen CNN once on the held-out test windows."""

import csv
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model import ResidualDenoiser1D
from train_formal import (
    BATCH_SIZE,
    SEED,
    TEST_IDS,
    VAL_SAMPLES,
    FixedNoisyWindowDataset,
    paths_for,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/day12_formal_best.pt"
OUTPUT_PATH = PROJECT_ROOT / "results/tables/day19_test_metrics.csv"
DEVICE = "cpu"


def main() -> None:
    if not CHECKPOINT_PATH.is_file() or CHECKPOINT_PATH.stat().st_size == 0:
        raise FileNotFoundError(f"冻结检查点不存在或为空: {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    if int(checkpoint["epoch"]) != 15 or checkpoint["config"]["learning_rate"] != 0.001:
        raise ValueError("检查点不是第18天冻结的 learning_rate=0.001, epoch=15 配置")

    model = ResidualDenoiser1D().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dataset = FixedNoisyWindowDataset(paths_for(TEST_IDS), VAL_SAMPLES, SEED + 2)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    point_count = 0
    signal_square_sum = 0.0
    true_noise_square_sum = 0.0
    output_error_square_sum = 0.0
    predicted_noise_square_sum = 0.0
    predicted_true_product_sum = 0.0
    predicted_noise_sum = 0.0
    true_noise_sum = 0.0
    inference_start = time.perf_counter()
    with torch.no_grad():
        for noisy, true_noise in loader:
            noisy = noisy.to(DEVICE)
            true_noise = true_noise.to(DEVICE)
            signal = noisy - true_noise
            predicted_noise = model(noisy)
            output_error = true_noise - predicted_noise
            point_count += noisy.numel()
            signal_square_sum += torch.sum(signal.double() ** 2).item()
            true_noise_square_sum += torch.sum(true_noise.double() ** 2).item()
            output_error_square_sum += torch.sum(output_error.double() ** 2).item()
            predicted_noise_square_sum += torch.sum(predicted_noise.double() ** 2).item()
            predicted_true_product_sum += torch.sum(
                predicted_noise.double() * true_noise.double()
            ).item()
            predicted_noise_sum += torch.sum(predicted_noise.double()).item()
            true_noise_sum += torch.sum(true_noise.double()).item()
    inference_seconds = time.perf_counter() - inference_start

    input_mse = true_noise_square_sum / point_count
    output_mse = output_error_square_sum / point_count
    signal_power = signal_square_sum / point_count
    input_snr = 10.0 * math.log10(signal_power / input_mse)
    output_snr = 10.0 * math.log10(signal_power / output_mse)
    centered_product = predicted_true_product_sum - predicted_noise_sum * true_noise_sum / point_count
    predicted_centered_square_sum = predicted_noise_square_sum - predicted_noise_sum**2 / point_count
    true_centered_square_sum = true_noise_square_sum - true_noise_sum**2 / point_count
    correlation = centered_product / math.sqrt(
        predicted_centered_square_sum * true_centered_square_sum
    )
    metrics = {
        "test_ids": "30-34",
        "test_windows": len(dataset),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "learning_rate": checkpoint["config"]["learning_rate"],
        "zero_prediction_baseline_mse": input_mse,
        "cnn_output_mse": output_mse,
        "rmse": math.sqrt(output_mse),
        "mse_reduction_percent": 100.0 * (input_mse - output_mse) / input_mse,
        "input_snr_db": input_snr,
        "output_snr_db": output_snr,
        "snr_improvement_db": output_snr - input_snr,
        "predicted_noise_rms": math.sqrt(predicted_noise_square_sum / point_count),
        "predicted_true_noise_correlation": correlation,
        "inference_seconds": inference_seconds,
        "inference_ms_per_window": 1000.0 * inference_seconds / len(dataset),
    }
    if not all(math.isfinite(float(value)) for key, value in metrics.items() if key not in {"test_ids"}):
        raise ValueError("测试指标包含nan或inf")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerows(metrics.items())
    print("测试编号:", metrics["test_ids"])
    print("测试窗口数:", metrics["test_windows"])
    print("冻结检查点轮数:", metrics["checkpoint_epoch"])
    print("学习率:", metrics["learning_rate"])
    print("零输出基线MSE:", input_mse)
    print("CNN输出MSE:", output_mse)
    print("RMSE:", metrics["rmse"])
    print("MSE降低百分比:", metrics["mse_reduction_percent"])
    print("输入SNR(dB):", input_snr)
    print("输出SNR(dB):", output_snr)
    print("SNR提升量(dB):", metrics["snr_improvement_db"])
    print("预测噪声RMS:", metrics["predicted_noise_rms"])
    print("预测与真实噪声相关系数:", correlation)
    print("推理总时间(秒):", inference_seconds)
    print("每个窗口推理时间(毫秒):", metrics["inference_ms_per_window"])
    print("测试指标表:", OUTPUT_PATH)
    print("提醒: 测试集结果已生成；不应据此调整配置。")


if __name__ == "__main__":
    main()
