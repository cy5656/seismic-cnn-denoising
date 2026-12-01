"""Evaluate the best CNN on all fixed validation windows."""

import csv
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model import ResidualDenoiser1D
from train_formal import (
    BATCH_SIZE,
    SEED,
    VAL_IDS,
    VAL_SAMPLES,
    FixedNoisyWindowDataset,
    paths_for,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/day12_formal_best.pt"
OUTPUT_PATH = PROJECT_ROOT / "results/tables/day14_validation_metrics.csv"
DEVICE = "cpu"


def main() -> None:
    if not CHECKPOINT_PATH.is_file() or CHECKPOINT_PATH.stat().st_size == 0:
        raise FileNotFoundError(f"最佳检查点不存在或为空: {CHECKPOINT_PATH}")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    model = ResidualDenoiser1D().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = FixedNoisyWindowDataset(
        paths_for(VAL_IDS),
        VAL_SAMPLES,
        SEED + 1,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    point_count = 0
    signal_square_sum = 0.0
    true_noise_square_sum = 0.0
    output_error_square_sum = 0.0
    predicted_noise_square_sum = 0.0
    predicted_true_product_sum = 0.0
    predicted_noise_sum = 0.0
    true_noise_sum = 0.0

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
            predicted_noise_square_sum += torch.sum(
                predicted_noise.double() ** 2
            ).item()
            predicted_true_product_sum += torch.sum(
                predicted_noise.double() * true_noise.double()
            ).item()
            predicted_noise_sum += torch.sum(predicted_noise.double()).item()
            true_noise_sum += torch.sum(true_noise.double()).item()

    input_mse = true_noise_square_sum / point_count
    output_mse = output_error_square_sum / point_count
    signal_power = signal_square_sum / point_count
    predicted_noise_power = predicted_noise_square_sum / point_count
    input_snr = 10.0 * math.log10(signal_power / input_mse)
    output_snr = 10.0 * math.log10(signal_power / output_mse)
    snr_improvement = output_snr - input_snr
    mse_reduction_percent = 100.0 * (input_mse - output_mse) / input_mse
    true_noise_rms = math.sqrt(input_mse)
    predicted_noise_rms = math.sqrt(predicted_noise_power)
    centered_product = (
        predicted_true_product_sum
        - predicted_noise_sum * true_noise_sum / point_count
    )
    predicted_centered_square_sum = (
        predicted_noise_square_sum - predicted_noise_sum**2 / point_count
    )
    true_centered_square_sum = (
        true_noise_square_sum - true_noise_sum**2 / point_count
    )
    if predicted_centered_square_sum <= 0 or true_centered_square_sum <= 0:
        raise ValueError("预测噪声或真实噪声方差为零，无法计算相关系数")
    correlation = centered_product / math.sqrt(
        predicted_centered_square_sum * true_centered_square_sum
    )

    metrics = {
        "validation_windows": len(dataset),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "zero_prediction_baseline_mse": input_mse,
        "cnn_output_mse": output_mse,
        "mse_reduction_percent": mse_reduction_percent,
        "input_snr_db": input_snr,
        "output_snr_db": output_snr,
        "snr_improvement_db": snr_improvement,
        "true_noise_rms": true_noise_rms,
        "predicted_noise_rms": predicted_noise_rms,
        "predicted_true_noise_correlation": correlation,
    }
    if not all(math.isfinite(float(value)) for value in metrics.values()):
        raise ValueError("验证汇总指标包含nan或inf")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerows(metrics.items())

    print("验证窗口数:", len(dataset))
    print("最佳检查点轮数:", checkpoint["epoch"])
    print("零输出基线MSE:", input_mse)
    print("CNN输出MSE:", output_mse)
    print("MSE降低百分比:", mse_reduction_percent)
    print("输入SNR(dB):", input_snr)
    print("输出SNR(dB):", output_snr)
    print("SNR提升量(dB):", snr_improvement)
    print("真实噪声RMS:", true_noise_rms)
    print("预测噪声RMS:", predicted_noise_rms)
    print("预测与真实噪声相关系数:", correlation)
    print("全验证集指标表:", OUTPUT_PATH)
    print("提醒: 这是验证集汇总，不是最终测试集结论。")


if __name__ == "__main__":
    main()
