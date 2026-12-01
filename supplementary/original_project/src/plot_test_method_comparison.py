"""Plot fixed-test-window signals and removed components for the report."""

import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from compare_test_bandpass import (
    CHECKPOINT_PATH,
    CHECKPOINT_SHA256,
    FILTER_ORDER,
    HIGH_HZ,
    LOW_HZ,
    SAMPLE_RATE_HZ,
)
from model import ResidualDenoiser1D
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
FIGURE_PATH = PROJECT_ROOT / "results/figures/test_method_event_comparison.png"
WINDOW_INDEX = 0
EVENT_TIME_MS = (60.0, 95.0)


def main() -> None:
    if hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("冻结模型指纹不一致")
    dataset = FixedNoisyWindowDataset(paths_for(TEST_IDS), VAL_SAMPLES, SEED + 2)
    record_index = int(dataset.record_indices[WINDOW_INDEX])
    trace_index = int(dataset.trace_indices[WINDOW_INDEX])
    start = int(dataset.start_indices[WINDOW_INDEX])
    stop = start + WINDOW_SIZE
    noisy_tensor, noise_tensor = dataset[WINDOW_INDEX]
    noisy = noisy_tensor.squeeze(0).numpy()
    true_noise = noise_tensor.squeeze(0).numpy()
    clean = noisy - true_noise

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if int(checkpoint["epoch"]) != 15 or checkpoint["config"]["learning_rate"] != 0.001:
        raise ValueError("冻结检查点的轮次或学习率不符")
    model = ResidualDenoiser1D().eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        predicted_noise = model(noisy_tensor.unsqueeze(0)).squeeze().numpy()
    cnn_output = noisy - predicted_noise

    record = np.memmap(dataset.paths[record_index], dtype=DTYPE, mode="r", shape=SHAPE)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, WINDOW_INDEX, 932]))
    context_noise = rng.normal(0.0, 1.0, SHAPE[1]).astype(np.float32)
    noise_rms = np.sqrt(np.mean(true_noise.astype(np.float64) ** 2))
    context_rms = np.sqrt(np.mean(context_noise.astype(np.float64) ** 2))
    context_noise *= noise_rms / context_rms
    noisy_trace = np.asarray(record[trace_index], dtype=np.float32).copy()
    noisy_trace += context_noise
    noisy_trace[start:stop] = noisy
    sos = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos")
    bandpass_output = sosfiltfilt(sos, noisy_trace.astype(np.float64))[start:stop]

    time_ms = np.arange(WINDOW_SIZE) * 1000.0 / SAMPLE_RATE_HZ
    event = (time_ms >= EVENT_TIME_MS[0]) & (time_ms <= EVENT_TIME_MS[1])
    signals = (
        ("Clean reference", clean),
        ("Noisy input", noisy),
        ("5-60 Hz bandpass", bandpass_output),
        ("Frozen CNN", cnn_output),
    )
    removed = (
        ("True noise", true_noise),
        ("Removed by bandpass", noisy - bandpass_output),
        ("Predicted by CNN", predicted_noise),
    )
    if not all(np.isfinite(values).all() for _, values in (*signals, *removed)):
        raise ValueError("比较波形包含nan或inf")
    fig, (signal_axis, removed_axis) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for label, values in signals:
        signal_axis.plot(time_ms[event], values[event], label=label, linewidth=1)
    signal_axis.set_title("Same test window: event detail")
    signal_axis.set_ylabel("Amplitude (data units)")
    signal_axis.legend()
    signal_axis.grid(alpha=0.25)
    for label, values in removed:
        removed_axis.plot(time_ms[event], values[event], label=label, linewidth=1)
    removed_axis.set_title("Noise and removed components")
    removed_axis.set_xlabel("Time within window (ms)")
    removed_axis.set_ylabel("Amplitude (data units)")
    removed_axis.set_xlim(*EVENT_TIME_MS)
    removed_axis.legend()
    removed_axis.grid(alpha=0.25)
    source = dataset.paths[record_index]
    fig.text(
        0.02, 0.01,
        f"Test source: {source.parent.name}/{source.name} | trace {trace_index} | "
        f"samples {start}-{stop - 1} | window {WINDOW_INDEX}; physical amplitude unit unspecified",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=180)
    plt.close(fig)
    print("测试样本来源:", dataset.paths[record_index])
    print("道索引:", trace_index, "采样范围:", start, "到", stop - 1)
    print("同样本四方法局部图:", FIGURE_PATH)
    print("带通使用固定人工噪声整道上下文；图件不用于调参。")


if __name__ == "__main__":
    main()
