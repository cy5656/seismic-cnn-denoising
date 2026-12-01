"""Plot one fixed held-out test window using the frozen CNN."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from model import ResidualDenoiser1D
from train_formal import (
    SEED,
    TEST_IDS,
    VAL_SAMPLES,
    FixedNoisyWindowDataset,
    paths_for,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/day12_formal_best.pt"
FIGURE_PATH = PROJECT_ROOT / "results/figures/day21_cnn_test_example.png"
ZOOM_PATH = PROJECT_ROOT / "results/figures/day21_cnn_test_event_zoom.png"
METRICS_PATH = PROJECT_ROOT / "results/tables/day21_test_example_metadata.csv"
DEVICE = "cpu"
DT_SECONDS = 0.0001
TEST_SAMPLE_INDEX = 0
EVENT_TIME_MS = (60.0, 95.0)


def main() -> None:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    if int(checkpoint["epoch"]) != 15 or checkpoint["config"]["learning_rate"] != 0.001:
        raise ValueError("检查点不是冻结的 learning_rate=0.001, epoch=15 配置")
    model = ResidualDenoiser1D().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = FixedNoisyWindowDataset(paths_for(TEST_IDS), VAL_SAMPLES, SEED + 2)
    noisy_tensor, true_noise_tensor = dataset[TEST_SAMPLE_INDEX]
    with torch.no_grad():
        predicted_noise_tensor = model(noisy_tensor.unsqueeze(0)).squeeze(0).cpu()

    noisy = noisy_tensor.squeeze(0).numpy()
    true_noise = true_noise_tensor.squeeze(0).numpy()
    predicted_noise = predicted_noise_tensor.squeeze(0).numpy()
    signal = noisy - true_noise
    denoised = noisy - predicted_noise
    arrays = (signal, noisy, true_noise, predicted_noise, denoised)
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("测试窗口或模型输出包含nan/inf")

    time_ms = np.arange(signal.size) * DT_SECONDS * 1000.0
    signal_limit = 1.05 * max(float(np.max(np.abs(signal))), float(np.max(np.abs(noisy))))
    noise_limit = 1.05 * max(
        float(np.max(np.abs(true_noise))), float(np.max(np.abs(predicted_noise)))
    )
    records = [
        ("Clean signal", signal, signal_limit),
        ("Noisy input", noisy, signal_limit),
        ("CNN denoised", denoised, signal_limit),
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
        axis.set_ylim(-amplitude_limit, amplitude_limit)
        axis.grid(alpha=0.25)
    fig.suptitle("Fixed test window: residual CNN denoising", y=0.995)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=180)
    plt.close(fig)

    event = (time_ms >= EVENT_TIME_MS[0]) & (time_ms <= EVENT_TIME_MS[1])
    event_limit = 1.05 * max(
        float(np.max(np.abs(values[event]))) for values in (signal, noisy, denoised)
    )
    noise_event_limit = 1.05 * max(
        float(np.max(np.abs(values[event]))) for values in (true_noise, predicted_noise)
    )
    zoom_fig, (event_axis, noise_axis) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for label, values in (
        ("Clean signal", signal),
        ("Noisy input", noisy),
        ("CNN denoised", denoised),
    ):
        event_axis.plot(time_ms[event], values[event], label=label, linewidth=1)
    event_axis.set_ylabel("Amplitude (data units)")
    event_axis.set_ylim(-event_limit, event_limit)
    event_axis.legend()
    event_axis.grid(alpha=0.25)
    for label, values in (("True noise", true_noise), ("Predicted noise", predicted_noise)):
        noise_axis.plot(time_ms[event], values[event], label=label, linewidth=1)
    noise_axis.set_xlabel("Time (ms)")
    noise_axis.set_ylabel("Amplitude (data units)")
    noise_axis.set_xlim(*EVENT_TIME_MS)
    noise_axis.set_ylim(-noise_event_limit, noise_event_limit)
    noise_axis.legend()
    noise_axis.grid(alpha=0.25)
    record_index = int(dataset.record_indices[TEST_SAMPLE_INDEX])
    trace_index = int(dataset.trace_indices[TEST_SAMPLE_INDEX])
    start = int(dataset.start_indices[TEST_SAMPLE_INDEX])
    source = dataset.paths[record_index]
    zoom_fig.suptitle("Fixed test window: event detail (60-95 ms)")
    zoom_fig.text(
        0.02, 0.01,
        f"Test source: {source.parent.name}/{source.name} | trace {trace_index} | "
        f"samples {start}-{start + signal.size - 1}; physical amplitude unit unspecified",
        fontsize=9,
    )
    zoom_fig.tight_layout(rect=(0, 0.045, 1, 1))
    zoom_fig.savefig(ZOOM_PATH, dpi=180)
    plt.close(zoom_fig)

    with METRICS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["item", "value"])
        writer.writerow(["checkpoint_epoch", checkpoint["epoch"]])
        writer.writerow(["test_ids", "30-34"])
        writer.writerow(["source", dataset.paths[record_index]])
        writer.writerow(["trace_index", trace_index])
        writer.writerow(["start_index", start])
        writer.writerow(["stop_index", start + signal.size])

    print("测试样本来源:", dataset.paths[record_index])
    print("测试样本道索引:", trace_index)
    print("测试样本采样范围:", start, "到", start + signal.size - 1)
    print("测试波形图:", FIGURE_PATH)
    print("事件局部对照图:", ZOOM_PATH)
    print("测试样本元数据:", METRICS_PATH)
    print("提醒: 图件用于解释已冻结的测试结论，不用于调参。")


if __name__ == "__main__":
    main()
