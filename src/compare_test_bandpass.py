"""Compare fixed bandpass and frozen CNN metrics on identical test windows."""

import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from torch.utils.data import DataLoader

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
CHECKPOINT_SHA256 = "b595b1425af412f0f77339908f90130617a9bb64c40abb282c4064e4dd30ba50"
CNN_METRICS_PATH = PROJECT_ROOT / "results/tables/day19_test_metrics.csv"
OUTPUT_PATH = PROJECT_ROOT / "results/tables/test_method_comparison.csv"
SAMPLE_RATE_HZ = 10_000.0
LOW_HZ = 5.0
HIGH_HZ = 60.0
FILTER_ORDER = 4


def read_cnn_metrics() -> dict[str, str]:
    with CNN_METRICS_PATH.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    metrics = {row["metric"]: row["value"] for row in rows}
    if metrics.get("test_ids") != "30-34" or int(metrics["test_windows"]) != VAL_SAMPLES:
        raise ValueError("冻结CNN指标的测试编号或窗口数不符")
    if int(metrics["checkpoint_epoch"]) != 15 or float(metrics["learning_rate"]) != 0.001:
        raise ValueError("冻结CNN指标的模型配置不符")
    return metrics


def main() -> None:
    digest = hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("冻结模型指纹与第18天记录不一致")
    cnn = read_cnn_metrics()
    dataset = FixedNoisyWindowDataset(paths_for(TEST_IDS), VAL_SAMPLES, SEED + 2)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    sos = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos")

    point_count = 0
    signal_square_sum = 0.0
    input_error_square_sum = 0.0
    bandpass_error_square_sum = 0.0
    for noisy_batch, noise_batch in loader:
        noisy = noisy_batch.numpy().astype(np.float64)
        true_noise = noise_batch.numpy().astype(np.float64)
        clean = noisy - true_noise
        filtered = sosfiltfilt(sos, noisy, axis=-1)
        point_count += noisy.size
        signal_square_sum += np.sum(clean**2)
        input_error_square_sum += np.sum(true_noise**2)
        bandpass_error_square_sum += np.sum((filtered - clean) ** 2)

    input_mse = input_error_square_sum / point_count
    stored_input_mse = float(cnn["zero_prediction_baseline_mse"])
    if not math.isclose(input_mse, stored_input_mse, rel_tol=1e-10):
        raise ValueError("当前窗口与第19天CNN测试窗口不一致")
    signal_power = signal_square_sum / point_count
    bandpass_mse = bandpass_error_square_sum / point_count
    cnn_mse = float(cnn["cnn_output_mse"])
    rows = []
    for method, mse in (
        ("noisy_input", input_mse),
        ("5-60Hz_bandpass_windowed", bandpass_mse),
        ("frozen_CNN", cnn_mse),
    ):
        rows.append({
            "method": method,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "snr_db": 10.0 * math.log10(signal_power / mse),
            "snr_change_vs_noisy_db": 10.0 * math.log10(input_mse / mse),
            "test_windows": len(dataset),
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("同一测试窗口数:", len(dataset))
    print("测试编号: 30-34; 带通: 4阶Butterworth, 5-60Hz, sosfiltfilt")
    for row in rows:
        print(
            f"{row['method']}: MSE={row['mse']:.10g}, "
            f"RMSE={row['rmse']:.10g}, SNR={row['snr_db']:.8f} dB, "
            f"SNR变化={row['snr_change_vs_noisy_db']:.8f} dB"
        )
    print("比较表:", OUTPUT_PATH)
    print("注意: 带通逐个处理1024点窗口，5Hz低截止频率可能受窗口边缘效应影响。")
    print("CNN指标来自第19天冻结结果；本脚本未重新训练或调整模型。")


if __name__ == "__main__":
    main()
