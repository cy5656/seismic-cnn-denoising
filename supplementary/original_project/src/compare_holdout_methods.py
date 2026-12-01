"""Compare noisy input, fixed bandpass and frozen CNN on validation and test windows."""

import csv
import hashlib
import math
from collections import defaultdict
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
    VAL_IDS,
    VAL_SAMPLES,
    WINDOW_SIZE,
    FixedNoisyWindowDataset,
    paths_for,
)


PROJECT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT / "results/tables"
FIGURE_DIR = PROJECT / "results/figures"
SUMMARY_PATH = TABLE_DIR / "holdout_method_metrics.csv"
FILE_PATH = TABLE_DIR / "holdout_method_metrics_by_file.csv"
SUMMARY_FIGURE = FIGURE_DIR / "holdout_method_comparison_summary.png"
FILE_FIGURE = FIGURE_DIR / "holdout_method_comparison_by_file.png"
METHODS = ("noisy_input", "5-60Hz_bandpass_fulltrace_context", "frozen_CNN")
SPLITS = (("validation", VAL_IDS, 1), ("test", TEST_IDS, 2))
DEVICE = "cpu"
WINDOW_INDEX = 0


def create_accumulator() -> dict[str, float]:
    return {"windows": 0, "signal_sq": 0.0, "error_sq": 0.0}


def update(accumulator: dict[str, float], clean: np.ndarray,
           estimate: np.ndarray) -> None:
    accumulator["windows"] += 1
    accumulator["signal_sq"] += float(np.sum(clean.astype(np.float64) ** 2))
    accumulator["error_sq"] += float(
        np.sum((clean.astype(np.float64) - estimate.astype(np.float64)) ** 2)
    )


def metric_row(split: str, source_file: str, method: str,
               accumulator: dict[str, float], noisy_mse: float) -> dict[str, object]:
    point_count = int(accumulator["windows"]) * WINDOW_SIZE
    mse = accumulator["error_sq"] / point_count
    signal_power = accumulator["signal_sq"] / point_count
    return {
        "split": split,
        "source_file": source_file,
        "method": method,
        "windows": int(accumulator["windows"]),
        "points": point_count,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "snr_db": 10.0 * math.log10(signal_power / mse),
        "snr_change_vs_noisy_db": 10.0 * math.log10(noisy_mse / mse),
    }


def build_representative_figure(path: Path, split: str, source_file: str,
                                trace_index: int, start: int,
                                clean: np.ndarray, noisy: np.ndarray,
                                bandpass: np.ndarray, cnn: np.ndarray,
                                true_noise: np.ndarray,
                                predicted_noise: np.ndarray) -> None:
    outputs = (
        ("Clean reference", clean),
        ("Noisy input", noisy),
        ("5-60 Hz bandpass", bandpass),
        ("Frozen CNN", cnn),
    )
    removed = (
        ("True added noise", true_noise),
        ("Removed by bandpass", noisy - bandpass),
        ("Predicted noise by CNN", predicted_noise),
    )
    time_ms = (start + np.arange(WINDOW_SIZE)) * 1000.0 / SAMPLE_RATE_HZ
    output_limit = max(float(np.max(np.abs(values))) for _, values in outputs) * 1.05
    removed_limit = max(float(np.max(np.abs(values))) for _, values in removed) * 1.05
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for label, values in outputs:
        axes[0].plot(time_ms, values, label=label, linewidth=0.9)
    axes[0].set_title(f"{split.capitalize()} fixed window: matched outputs")
    axes[0].set_ylabel("Amplitude (data units)")
    axes[0].set_ylim(-output_limit, output_limit)
    axes[0].legend(ncol=2)
    axes[0].grid(alpha=0.25)
    for label, values in removed:
        axes[1].plot(time_ms, values, label=label, linewidth=0.9)
    axes[1].set_title("Reference noise and removed components")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("Amplitude (data units)")
    axes[1].set_ylim(-removed_limit, removed_limit)
    axes[1].legend(ncol=3)
    axes[1].grid(alpha=0.25)
    fig.suptitle(
        f"{split.capitalize()} example: {source_file}, trace {trace_index}, "
        f"samples {start}-{start + WINDOW_SIZE - 1}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    digest = hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("冻结模型指纹与正式记录不一致")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    if int(checkpoint["epoch"]) != 15 or checkpoint["config"]["learning_rate"] != 0.001:
        raise ValueError("冻结检查点配置不符")
    model = ResidualDenoiser1D().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    sos = butter(
        FILTER_ORDER,
        [LOW_HZ, HIGH_HZ],
        btype="bandpass",
        fs=SAMPLE_RATE_HZ,
        output="sos",
    )

    summary_rows: list[dict[str, object]] = []
    file_rows: list[dict[str, object]] = []
    for split, ids, seed_offset in SPLITS:
        dataset = FixedNoisyWindowDataset(
            paths_for(ids), VAL_SAMPLES, SEED + seed_offset
        )
        aggregate = {method: create_accumulator() for method in METHODS}
        by_file: dict[str, dict[str, dict[str, float]]] = defaultdict(
            lambda: {method: create_accumulator() for method in METHODS}
        )
        records: dict[int, np.memmap] = {}
        representative = None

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
            clean = noisy - true_noise
            with torch.no_grad():
                predicted_noise = model(noisy_tensor.unsqueeze(0)).squeeze(0).squeeze(0).numpy()
            cnn_output = noisy - predicted_noise

            rng = np.random.default_rng(np.random.SeedSequence([SEED, index, 932]))
            context_noise = rng.normal(0.0, 1.0, SHAPE[1]).astype(np.float32)
            noise_rms = math.sqrt(float(np.mean(true_noise.astype(np.float64) ** 2)))
            context_rms = math.sqrt(float(np.mean(context_noise.astype(np.float64) ** 2)))
            context_noise *= noise_rms / context_rms
            noisy_trace = np.asarray(records[record_index][trace_index], dtype=np.float32).copy()
            noisy_trace += context_noise
            noisy_trace[start:stop] = noisy
            filtered_trace = sosfiltfilt(sos, noisy_trace.astype(np.float64))
            bandpass_output = filtered_trace[start:stop].astype(np.float32)

            estimates = {
                "noisy_input": noisy,
                "5-60Hz_bandpass_fulltrace_context": bandpass_output,
                "frozen_CNN": cnn_output,
            }
            source_file = dataset.paths[record_index].parent.name
            for method, estimate in estimates.items():
                update(aggregate[method], clean, estimate)
                update(by_file[source_file][method], clean, estimate)

            if index == WINDOW_INDEX:
                representative = (
                    source_file, trace_index, start, clean.copy(), noisy.copy(),
                    bandpass_output.copy(), cnn_output.copy(), true_noise.copy(),
                    predicted_noise.copy(),
                )

        noisy_mse = aggregate["noisy_input"]["error_sq"] / (
            int(aggregate["noisy_input"]["windows"]) * WINDOW_SIZE
        )
        for method in METHODS:
            summary_rows.append(metric_row(split, "ALL_FILES", method, aggregate[method], noisy_mse))
        for source_file, method_accumulators in sorted(by_file.items()):
            noisy_file_mse = method_accumulators["noisy_input"]["error_sq"] / (
                int(method_accumulators["noisy_input"]["windows"]) * WINDOW_SIZE
            )
            for method in METHODS:
                file_rows.append(
                    metric_row(split, source_file, method, method_accumulators[method], noisy_file_mse)
                )

        assert representative is not None
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        build_representative_figure(
            FIGURE_DIR / f"{split}_holdout_window_comparison.png",
            split,
            *representative,
        )

    test_rows = {row["method"]: row for row in summary_rows if row["split"] == "test"}
    with (PROJECT / "results/tables/test_method_comparison_fulltrace.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        old_rows = {row["method"]: row for row in csv.DictReader(file)}
    for method in METHODS:
        if not math.isclose(
            float(test_rows[method]["mse"]), float(old_rows[method]["mse"]),
            rel_tol=2e-6, abs_tol=1e-15,
        ):
            raise ValueError(f"测试集{method}指标与既有冻结结果不一致")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with FILE_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(file_rows[0]))
        writer.writeheader()
        writer.writerows(file_rows)

    plot_summary(summary_rows)
    plot_by_file(file_rows)
    print("固定检查点: epoch 15, learning rate 0.001")
    print("每个划分窗口数: 1000; 带通沿整道滤波，窗口外噪声上下文固定构造。")
    for row in summary_rows:
        if row["source_file"] == "ALL_FILES":
            print(
                f"{row['split']} / {row['method']}: windows={row['windows']}, "
                f"MSE={row['mse']:.10g}, SNR={row['snr_db']:.6f} dB, "
                f"SNR变化={row['snr_change_vs_noisy_db']:.6f} dB"
            )
    print("按划分汇总指标:", SUMMARY_PATH)
    print("按来源文件指标:", FILE_PATH)
    print("汇总对比图:", SUMMARY_FIGURE)
    print("逐文件对比图:", FILE_FIGURE)
    print("验证集代表窗口图:", FIGURE_DIR / "validation_holdout_window_comparison.png")
    print("测试集代表窗口图:", FIGURE_DIR / "test_holdout_window_comparison.png")
    print("验证集用于模型选择；最终泛化判断以测试集为准。未训练或调参。")


def plot_summary(rows: list[dict[str, object]]) -> None:
    splits = ("validation", "test")
    labels = ("Noisy input", "5-60 Hz bandpass", "Frozen CNN")
    colors = ("#70777f", "#d49a25", "#247a68")
    method_keys = METHODS
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    width = 0.24
    positions = np.arange(len(splits))
    for method_index, (method, label, color) in enumerate(zip(method_keys, labels, colors)):
        values = [
            float(next(row for row in rows if row["split"] == split and row["method"] == method)["snr_db"])
            for split in splits
        ]
        axes[0].bar(positions + (method_index - 1) * width, values, width, label=label, color=color)
    axes[0].set_title("Reconstruction SNR by split")
    axes[0].set_ylabel("SNR (dB; higher is better)")
    axes[0].set_xticks(positions, ("Validation", "Test"))
    axes[0].grid(axis="y", alpha=0.25)

    delta_methods = METHODS[1:]
    delta_labels = labels[1:]
    delta_colors = colors[1:]
    for method_index, (method, label, color) in enumerate(zip(delta_methods, delta_labels, delta_colors)):
        values = [
            float(next(row for row in rows if row["split"] == split and row["method"] == method)["snr_change_vs_noisy_db"])
            for split in splits
        ]
        bars = axes[1].bar(
            positions + (method_index - 0.5) * 0.32, values, 0.32,
            label=label, color=color,
        )
        axes[1].bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    axes[1].axhline(0.0, color="#333333", linewidth=0.8)
    axes[1].set_title("SNR change from noisy input")
    axes[1].set_ylabel("SNR change (dB; positive is better)")
    axes[1].set_xticks(positions, ("Validation", "Test"))
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Matched fixed windows across validation and held-out test")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    fig.savefig(SUMMARY_FIGURE, dpi=180)
    plt.close(fig)


def plot_by_file(rows: list[dict[str, object]]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
    colors = {"5-60Hz_bandpass_fulltrace_context": "#d49a25", "frozen_CNN": "#247a68"}
    labels = {"5-60Hz_bandpass_fulltrace_context": "5-60 Hz bandpass", "frozen_CNN": "Frozen CNN"}
    for axis, split in zip(axes, ("validation", "test")):
        subset = [row for row in rows if row["split"] == split and row["method"] != "noisy_input"]
        files = sorted({str(row["source_file"]) for row in subset})
        positions = np.arange(len(files))
        for method_index, method in enumerate(colors):
            values = [
                float(next(row for row in subset if row["source_file"] == source and row["method"] == method)["snr_change_vs_noisy_db"])
                for source in files
            ]
            axis.bar(
                positions + (method_index - 0.5) * 0.36,
                values,
                0.36,
                color=colors[method],
            )
        axis.axhline(0.0, color="#333333", linewidth=0.8)
        axis.set_title(f"{split.capitalize()}: per-source-file SNR change")
        axis.set_ylabel("SNR change vs noisy input (dB)")
        axis.set_xticks(positions, [name.replace("forward_output_", "").replace("_model", "") for name in files], rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Per-file pooled results; validation is not an independent test")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[method]) for method in colors]
    fig.legend(handles, [labels[method] for method in colors], loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(FILE_FIGURE, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
