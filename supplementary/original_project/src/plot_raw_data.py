"""Plot one raw D17 shot gather without modifying the source binary file."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shot_display import GATHER_CLIP, validate_figure_display


DATA_PATH = Path(
    "/home/cy/test/Forward_RTM/forward_output_D17_1_model/"
    "1source_seismogram.bin"
)
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"
N_TRACES = 501
N_SAMPLES = 20_000
DT = 0.0001


def main() -> None:
    record = np.memmap(
        DATA_PATH, dtype="<f4", mode="r", shape=(N_TRACES, N_SAMPLES)
    )
    time = np.arange(N_SAMPLES) * DT
    extent = [0, N_TRACES - 1, time[-1], time[0]]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    vmax = GATHER_CLIP
    clipped = 100 * np.count_nonzero(np.abs(record) > vmax) / record.size
    image = ax.imshow(
        record.T,
        cmap="seismic",
        aspect="auto",
        extent=extent,
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_xlabel("Trace number")
    ax.set_ylabel("Two-way time (s)")
    ax.set_title(f"D17_1 raw synthetic shot gather\nclip: +/-{vmax:g}")
    fig.colorbar(image, ax=ax, label="Amplitude (data units)", extend="both")
    validate_figure_display(fig)
    fig.savefig(OUTPUT_DIR / "raw_D17_1_overview.png", dpi=300)
    plt.close(fig)

    trace_index = 250
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    ax.plot(time, record[trace_index], linewidth=0.6, color="black")
    ax.set_xlabel("Two-way time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"D17_1 trace {trace_index}")
    ax.grid(alpha=0.25)
    fig.savefig(OUTPUT_DIR / "raw_D17_1_trace_250.png", dpi=160)
    plt.close(fig)

    print(f"炮集图: {OUTPUT_DIR / 'raw_D17_1_overview.png'}")
    print(f"单道图: {OUTPUT_DIR / 'raw_D17_1_trace_250.png'}")
    print(f"时间范围: 0 到 {time[-1]:.4f} s")
    print(f"统一显示振幅裁剪: +/-{vmax:.8g}; clipped: {clipped:.2f}%")


if __name__ == "__main__":
    main()
