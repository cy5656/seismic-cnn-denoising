"""Supplementary full-gather comparison using the frozen model and fixed filter."""

import csv
import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from compare_test_bandpass import CHECKPOINT_SHA256, FILTER_ORDER, HIGH_HZ, LOW_HZ
from model import ResidualDenoiser1D
from shot_display import GATHER_CLIP, validate_figure_display
from train_formal import (
    BEST_CHECKPOINT,
    DATA_ROOT,
    SEED,
    SHAPE,
    TARGET_SNR,
    WINDOW_SIZE,
)


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = DATA_ROOT / "forward_output_D17r_33_model/1source_seismogram.bin"
METHOD_FIGURE = PROJECT / "results/figures/full_gather_test_D17r_33_methods.png"
NOISE_FIGURE = PROJECT / "results/figures/full_gather_test_D17r_33_noise.png"
METRICS = PROJECT / "results/tables/full_gather_test_D17r_33_metrics.csv"
OVERLAP_STEP = WINDOW_SIZE // 2
PLOT_SAMPLE_STEP = 4
DT_SECONDS = 0.0001


def predict_full_gather(model: ResidualDenoiser1D, noisy: np.ndarray) -> np.ndarray:
    starts = list(range(0, SHAPE[1] - WINDOW_SIZE + 1, OVERLAP_STEP))
    if starts[-1] != SHAPE[1] - WINDOW_SIZE:
        starts.append(SHAPE[1] - WINDOW_SIZE)
    taper = np.maximum(np.hanning(WINDOW_SIZE).astype(np.float32), 1e-3)
    weights = np.zeros(SHAPE[1], dtype=np.float32)
    for start in starts:
        weights[start:start + WINDOW_SIZE] += taper
    predicted = np.empty_like(noisy)
    model.eval()
    with torch.no_grad():
        for trace_index in range(SHAPE[0]):
            windows = np.stack(
                [noisy[trace_index, start:start + WINDOW_SIZE] for start in starts]
            )
            batches = []
            for offset in range(0, len(starts), 32):
                batch = torch.from_numpy(windows[offset:offset + 32, None, :])
                batches.append(model(batch).squeeze(1).numpy())
            outputs = np.concatenate(batches, axis=0)
            trace_prediction = np.zeros(SHAPE[1], dtype=np.float32)
            for start, values in zip(starts, outputs):
                trace_prediction[start:start + WINDOW_SIZE] += values * taper
            predicted[trace_index] = trace_prediction / weights
    return predicted


def mse(reference: np.ndarray, result: np.ndarray) -> float:
    return float(np.mean((reference.astype(np.float64) - result.astype(np.float64)) ** 2))


def snr(reference: np.ndarray, result: np.ndarray) -> float:
    signal_power = float(np.mean(reference.astype(np.float64) ** 2))
    return 10.0 * math.log10(signal_power / mse(reference, result))


def plot_panels(path: Path, title: str, panels: list[tuple[str, np.ndarray]],
                limit: float, footer: str) -> None:
    assert limit == GATHER_CLIP
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 10), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.87, bottom=0.15, top=0.91, wspace=0.08)
    image = None
    for axis, (label, values) in zip(axes, panels):
        image = axis.imshow(
            values[:, ::PLOT_SAMPLE_STEP].T,
            cmap="seismic", vmin=-limit, vmax=limit,
            extent=[1, SHAPE[0], (SHAPE[1] - 1) * DT_SECONDS, 0],
            aspect="auto", interpolation="nearest",
        )
        axis.set_title(f"{label}\nclip: +/-{limit:g}")
        axis.set_xlabel("Trace number")
    axes[0].set_ylabel("Two-way time (s)")
    colorbar_axis = fig.add_axes((0.90, 0.24, 0.018, 0.55))
    fig.colorbar(image, cax=colorbar_axis, label="Amplitude (data units)", extend="both")
    fig.suptitle(title)
    fig.text(0.06, 0.045, footer, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_figure_display(fig)
    fig.savefig(path, dpi=300,
                metadata={"clip_min": str(-limit), "clip_max": str(limit)})
    plt.close(fig)


def redraw_saved() -> None:
    """Use the verified saved version of the same D17r_33 experiment."""
    folder = PROJECT / "results/full_gather_comparison/test/D17r_33"
    meta = json.loads((folder / "manifest.json").read_text())
    assert meta["noise_seed"] == SEED + 30033
    arrays = {}
    for key in ("clean", "noisy", "bandpass_output", "cnn_output",
                "true_noise", "bandpass_removed", "predicted_noise"):
        info = meta["files"][key]
        path = folder / info["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"], path
        arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)
    footer = ("D17r_33; 501 traces x 20000 samples; synthetic 20 dB noise scaled per trace.\n"
              f"Fixed clip +/-{GATHER_CLIP:g}, shared across all gathers and methods; saved experiment arrays.")
    plot_panels(METHOD_FIGURE, "Full test gather: four matched records", [
        ("Clean reference", arrays["clean"]), ("Noisy input", arrays["noisy"]),
        ("5-60 Hz bandpass", arrays["bandpass_output"]), ("Frozen CNN", arrays["cnn_output"]),
    ], GATHER_CLIP, footer)
    plot_panels(NOISE_FIGURE, "Full test gather: added and removed components", [
        ("True added noise", arrays["true_noise"]),
        ("Removed by bandpass", arrays["bandpass_removed"]),
        ("Predicted by CNN", arrays["predicted_noise"]),
    ], GATHER_CLIP, footer)
    print(f"REDRAW D17r_33: clip +/-{GATHER_CLIP:g}; saved arrays and metrics unchanged.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", action="store_true",
                        help="Redraw verified saved arrays; skip inference and metric writes.")
    if parser.parse_args().plots_only:
        redraw_saved()
        return
    if hashlib.sha256(BEST_CHECKPOINT.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("冻结检查点指纹不一致")
    checkpoint = torch.load(BEST_CHECKPOINT, map_location="cpu", weights_only=True)
    if int(checkpoint["epoch"]) != 15 or checkpoint["config"]["learning_rate"] != 0.001:
        raise ValueError("冻结检查点配置不一致")
    if SOURCE.stat().st_size != np.prod(SHAPE) * 4:
        raise ValueError("原始炮集大小不符合501x20000 float32")
    clean = np.asarray(np.memmap(SOURCE, dtype="<f4", mode="r", shape=SHAPE)).copy()
    rng = np.random.default_rng(SEED + 30033)
    noise0 = rng.normal(0.0, 1.0, SHAPE).astype(np.float32)
    signal_power = np.mean(clean.astype(np.float64) ** 2, axis=1)
    noise0_power = np.mean(noise0.astype(np.float64) ** 2, axis=1)
    scale = np.sqrt(signal_power / (noise0_power * 10.0 ** (TARGET_SNR / 10.0)))
    true_noise = (noise0 * scale[:, None]).astype(np.float32)
    noisy = (clean + true_noise).astype(np.float32)
    sos = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="bandpass",
                 fs=1.0 / DT_SECONDS, output="sos")
    bandpass = sosfiltfilt(sos, noisy.astype(np.float64), axis=1).astype(np.float32)
    model = ResidualDenoiser1D()
    model.load_state_dict(checkpoint["model_state_dict"])
    predicted_noise = predict_full_gather(model, noisy)
    cnn_output = noisy - predicted_noise
    if not all(np.isfinite(values).all() for values in
               (clean, true_noise, noisy, bandpass, predicted_noise, cnn_output)):
        raise ValueError("炮集比较包含nan或inf")

    method_limit = GATHER_CLIP
    removed_by_bandpass = noisy - bandpass
    noise_limit = GATHER_CLIP
    footer = ("D17r_33 / 1source_seismogram.bin; 501 traces x 20000 samples; synthetic 20 dB noise scaled per trace.\n"
              "Frozen CNN: 1024-point windows with 50% overlap. Supplementary full-gather example, separate from the fixed 1000 test windows.")
    plot_panels(METHOD_FIGURE, "Full test gather: four matched records", [
        ("Clean reference", clean), ("Noisy input", noisy),
        ("5-60 Hz bandpass", bandpass), ("Frozen CNN", cnn_output),
    ], method_limit, footer)
    plot_panels(NOISE_FIGURE, "Full test gather: added and removed components", [
        ("True added noise", true_noise),
        ("Removed by bandpass", removed_by_bandpass),
        ("Predicted by CNN", predicted_noise),
    ], noise_limit, footer + "\nShared color scale across all panels.")

    METRICS.parent.mkdir(parents=True, exist_ok=True)
    with METRICS.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "mse", "snr_db"])
        for label, values in (("noisy_input", noisy), ("5-60Hz_bandpass", bandpass),
                              ("frozen_CNN_overlap", cnn_output)):
            writer.writerow([label, mse(clean, values), snr(clean, values)])
    print("炮集来源:", SOURCE)
    print("四记录炮集图:", METHOD_FIGURE)
    print("噪声与去除成分图:", NOISE_FIGURE)
    print("补充炮集指标:", METRICS)
    print("补充实验与固定1000测试窗口不同；不用于调参。")


if __name__ == "__main__":
    main()
