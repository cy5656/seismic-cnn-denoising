"""Plot clean, noisy, and bandpass D17_1 results with shared scales."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from shot_display import GATHER_CLIP, validate_figure_display


INPUT_PATH = Path("results/bandpass_D17_1_full_snr20.npz")
OUTPUT_DIR = Path("results/figures")
N_TRACES = 501
TRACE_INDEX = 250


def main() -> None:
    data = np.load(INPUT_PATH, allow_pickle=False)
    signal = data["signal"]
    noisy = data["noisy"]
    bandpass = data["bandpass"]
    dt = float(data["dt"])

    if signal.shape != (N_TRACES, 20_000):
        raise ValueError(f"数据形状不符合预期: {signal.shape}")
    if noisy.shape != signal.shape or bandpass.shape != signal.shape:
        raise ValueError("signal、noisy、bandpass 的形状必须完全一致")

    n_samples = signal.shape[1]
    time = np.arange(n_samples) * dt
    time_ms = time * 1000.0
    records = {
        "Clean reference": signal,
        "Noisy input": noisy,
        "5-60 Hz bandpass": bandpass,
    }
    vmax = GATHER_CLIP
    trace_ticks = [1, 101, 201, 301, 401, 501]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15, 6), constrained_layout=True)
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.08)
    axes = [fig.add_subplot(grid[0, 0])]
    axes.extend(
        fig.add_subplot(grid[0, index], sharex=axes[0], sharey=axes[0])
        for index in (1, 2)
    )
    colorbar_axis = fig.add_subplot(grid[0, 3])
    image = None
    for axis, (title, record) in zip(axes, records.items()):
        image = axis.imshow(
            record.T,
            cmap="seismic",
            aspect="auto",
            vmin=-vmax,
            vmax=vmax,
            extent=[1, N_TRACES, time_ms[-1], time_ms[0]],
        )
        axis.set_title(f"{title}\nclip: +/-{vmax:g}")
        axis.set_xlabel("Trace number")
        axis.set_xticks(trace_ticks)
        axis.set_ylabel("Two-way time (ms)")
    fig.colorbar(image, cax=colorbar_axis, label="Amplitude", extend="both")
    fig.suptitle("D17_1 noise and bandpass baseline")
    overview_path = OUTPUT_DIR / "noise_baseline_overview.png"
    validate_figure_display(fig)
    fig.savefig(overview_path, dpi=300,
                metadata={"clip_min": str(-vmax), "clip_max": str(vmax)})
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=False)
    trace_records = [signal, noisy, bandpass]
    trace_titles = ["Clean reference", "Noisy input", "5-60 Hz bandpass"]
    trace_number = TRACE_INDEX + 1
    trace_limits = max(float(np.max(np.abs(record[TRACE_INDEX]))) for record in trace_records)
    for axis, record, title in zip(axes, trace_records, trace_titles):
        axis.plot(time_ms, record[TRACE_INDEX], linewidth=0.7)
        axis.set_title(f"D17_1: {title}, trace {trace_number} (index {TRACE_INDEX})")
        axis.set_xlabel("Two-way time (ms)")
        axis.set_ylabel("Amplitude (data units)")
        axis.set_xlim(time_ms[0], time_ms[-1])
        axis.set_ylim(-trace_limits, trace_limits)
        axis.grid(alpha=0.25)
    fig.tight_layout()
    trace_path = OUTPUT_DIR / "noise_baseline_trace250.png"
    fig.savefig(trace_path, dpi=160)
    plt.close(fig)

    print(f"炮集对比图: {overview_path}")
    print(f"单道对比图: {trace_path}")
    print(f"统一炮集显示范围: +/-{vmax:.8g}")
    print(f"代表道索引: {TRACE_INDEX}")
    print(f"时间范围: 0 到 {time_ms[-1]:.8g} ms ({time[-1]:.8g} s)")


if __name__ == "__main__":
    main()
