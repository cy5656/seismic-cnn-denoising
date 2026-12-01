"""Score full-trace bandpass on the frozen CNN's exact test windows."""

import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from compare_test_bandpass import (
    CHECKPOINT_PATH,
    CHECKPOINT_SHA256,
    FILTER_ORDER,
    HIGH_HZ,
    LOW_HZ,
    SAMPLE_RATE_HZ,
    read_cnn_metrics,
)
from train_formal import (
    DTYPE,
    SEED,
    SHAPE,
    TEST_IDS,
    VAL_SAMPLES,
    WINDOW_SIZE,
    FixedNoisyWindowDataset,
    paths_for,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "results/tables/test_method_comparison_fulltrace.csv"


def main() -> None:
    if hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("冻结模型指纹与第18天记录不一致")
    cnn = read_cnn_metrics()
    dataset = FixedNoisyWindowDataset(paths_for(TEST_IDS), VAL_SAMPLES, SEED + 2)
    sos = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos")
    records: dict[int, np.memmap] = {}
    point_count = 0
    signal_square_sum = 0.0
    input_error_square_sum = 0.0
    bandpass_error_square_sum = 0.0

    for index in range(len(dataset)):
        record_index = int(dataset.record_indices[index])
        trace_index = int(dataset.trace_indices[index])
        start = int(dataset.start_indices[index])
        stop = start + WINDOW_SIZE
        if record_index not in records:
            records[record_index] = np.memmap(
                dataset.paths[record_index], dtype=DTYPE, mode="r", shape=SHAPE
            )
        noisy_tensor, noise_tensor = dataset[index]
        noisy = noisy_tensor.squeeze(0).numpy()
        true_noise = noise_tensor.squeeze(0).numpy()
        clean = (noisy - true_noise).astype(np.float64)

        # Extend only the noise context; the scored window stays bit-for-bit identical.
        rng = np.random.default_rng(np.random.SeedSequence([SEED, index, 932]))
        context_noise = rng.normal(0.0, 1.0, SHAPE[1]).astype(np.float32)
        noise_rms = math.sqrt(float(np.mean(true_noise.astype(np.float64) ** 2)))
        context_rms = math.sqrt(float(np.mean(context_noise.astype(np.float64) ** 2)))
        context_noise *= noise_rms / context_rms
        noisy_trace = np.asarray(records[record_index][trace_index], dtype=np.float32).copy()
        noisy_trace += context_noise
        noisy_trace[start:stop] = noisy
        filtered = sosfiltfilt(sos, noisy_trace.astype(np.float64))[start:stop]

        point_count += WINDOW_SIZE
        signal_square_sum += np.sum(clean**2)
        input_error_square_sum += np.sum(true_noise.astype(np.float64) ** 2)
        bandpass_error_square_sum += np.sum((filtered - clean) ** 2)

    input_mse = input_error_square_sum / point_count
    if not math.isclose(input_mse, float(cnn["zero_prediction_baseline_mse"]), rel_tol=1e-10):
        raise ValueError("当前窗口与第19天CNN测试窗口不一致")
    signal_power = signal_square_sum / point_count
    methods = (
        ("noisy_input", input_mse),
        ("5-60Hz_bandpass_fulltrace_context", bandpass_error_square_sum / point_count),
        ("frozen_CNN", float(cnn["cnn_output_mse"])),
    )
    rows = [
        {
            "method": name,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "snr_db": 10.0 * math.log10(signal_power / mse),
            "snr_change_vs_noisy_db": 10.0 * math.log10(input_mse / mse),
            "test_windows": len(dataset),
        }
        for name, mse in methods
    ]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("同一测试窗口数:", len(dataset))
    print("带通沿完整20000点地震道处理；仅在原1024点测试窗口计分。")
    print("窗口外人工噪声固定生成，RMS与该窗口一致；窗口内含噪输入与第19天相同。")
    for row in rows:
        print(
            f"{row['method']}: MSE={row['mse']:.10g}, "
            f"RMSE={row['rmse']:.10g}, SNR={row['snr_db']:.8f} dB, "
            f"SNR变化={row['snr_change_vs_noisy_db']:.8f} dB"
        )
    print("比较表:", OUTPUT_PATH)
    print("CNN指标来自冻结结果；整道上下文是补充构造，不据此调参。")


if __name__ == "__main__":
    main()
