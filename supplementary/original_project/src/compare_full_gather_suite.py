"""Save complete holdout gathers, matched panels and auditable error metrics.

This supplementary protocol extends plot_full_gather_comparison.py. It does
not replace the fixed-window evaluation or update the checkpoint.
"""

import argparse
import csv
import hashlib
import json
import math
import time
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
from plot_full_gather_comparison import DT_SECONDS, OVERLAP_STEP, predict_full_gather
from train_formal import BEST_CHECKPOINT, DTYPE, SEED, SHAPE, TARGET_SNR, WINDOW_SIZE, VAL_IDS, TEST_IDS, paths_for

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "results/full_gather_comparison"
METHODS = ("noisy_input", "frozen_CNN_overlap", "5-60Hz_bandpass")
ARRAY_DESCRIPTIONS = {
    "clean": "Original synthetic clean reference x (exact float32 copy).",
    "noisy": "Shared noisy input y = float32(x + true_noise).",
    "cnn_output": "CNN output xc = float32(y - predicted_noise).",
    "bandpass_output": "Bandpass output xb from the same full noisy traces.",
    "cnn_removed": "Removed component y - xc; not remaining output error.",
    "bandpass_removed": "Removed component y - xb; may include lost signal.",
    "true_noise": "Generated Gaussian noise before float32 input addition.",
    "predicted_noise": "CNN noise prediction after overlap-add, before subtraction.",
    "cnn_error": "Remaining reconstruction error xc - x, not pure noise.",
    "bandpass_error": "Remaining reconstruction error xb - x, not pure noise.",
}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)

def save_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)

def squared_sum(values):
    return sum(float(np.sum(values[start:start + 32].astype(np.float64) ** 2))
               for start in range(0, SHAPE[0], 32))

def error_sum(reference, output):
    return sum(float(np.sum((output[start:start + 32].astype(np.float64) -
                             reference[start:start + 32].astype(np.float64)) ** 2))
               for start in range(0, SHAPE[0], 32))

def metric_row(split, gather, method, points, signal_sum, sse, noisy_sse):
    return {
        "split": split, "gather": gather, "method": method, "points": int(points),
        "signal_square_sum": signal_sum, "error_square_sum": sse,
        "mse": sse / points, "rmse": math.sqrt(sse / points),
        "snr_db": 10 * math.log10(signal_sum / sse),
        "snr_change_vs_noisy_db": 10 * math.log10(noisy_sse / sse),
    }

def six_panel(path, gather, panels, limit, subtitle, layout=(2, 3)):
    clipped_counts = [int(np.count_nonzero(np.abs(values) > limit)) for _, values in panels]
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("The shared color scale must be finite and positive.")
    portrait = layout == (3, 2)
    fig, axes = plt.subplots(*layout, figsize=(12, 11.6) if portrait else (12, 10), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07 if portrait else 0.065, right=0.89,
                        bottom=0.12 if portrait else 0.18, top=0.92 if portrait else 0.89,
                        wspace=0.16 if portrait else 0.13, hspace=0.36 if portrait else 0.22)
    for index, (axis, (label, values)) in enumerate(zip(axes.ravel(), panels)):
        im = axis.imshow(values[:, ::4].T, cmap="seismic", vmin=-limit, vmax=limit,
                         extent=[0.5, SHAPE[0] + 0.5, (SHAPE[1] - 1) * DT_SECONDS, 0],
                         aspect="auto", interpolation="nearest")
        axis.set_title(f"{label}\nclip: +/-{limit:g}", fontsize=11)
        if not portrait or index // layout[1] == layout[0] - 1:
            axis.set_xlabel("Trace number (1-based)")
        axis.set_ylabel("Record time (s)")
    cax = fig.add_axes((0.915, 0.20, 0.018, 0.57))
    fig.colorbar(im, cax=cax, label="Amplitude (source-data units)", extend="both" if any(clipped_counts) else "neither")
    fig.suptitle(f"{gather}: full gather comparison", fontsize=16)
    fig.text(0.065, 0.035, subtitle +
             "\n501 traces x 20000 samples; display every 4th time sample only; metrics use ALL samples." +
             "\nOne shared amplitude scale for all six panels; no per-panel gain or normalization.", fontsize=9)
    validate_figure_display(fig)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return clipped_counts

def render_gather_figures(folder, split, gather, arrays, sixth):
    sixth_key = "bandpass_error" if sixth == "error" else "bandpass_removed"
    sixth_label = "6. Bandpass output - clean" if sixth == "error" else "6. Input - bandpass output"
    panels = [
        ("1. Clean reference", arrays["clean"]), ("2. Noisy input", arrays["noisy"]),
        ("3. CNN denoised output", arrays["cnn_output"]),
        ("4. CNN estimated noise (input - output)", arrays["cnn_removed"]),
        ("5. 5-60 Hz bandpass output", arrays["bandpass_output"]), (sixth_label, arrays[sixth_key]),
    ]
    limit = GATHER_CLIP
    counts = six_panel(folder / "six_panel.png", gather, panels, limit,
                       f"{split}; per-trace 20 dB noise; frozen CNN with 50% overlap; fixed clip +/-{limit:g} across all gathers and methods.",
                       layout=(3, 2))
    residual_panels = [
        ("True added noise", arrays["true_noise"]), ("CNN removed component", arrays["cnn_removed"]),
        ("Bandpass removed component", arrays["bandpass_removed"]),
        ("Input - clean", arrays["noisy"] - arrays["clean"]),
        ("CNN output - clean", arrays["cnn_error"]), ("Bandpass output - clean", arrays["bandpass_error"]),
    ]
    error_limit = GATHER_CLIP
    error_counts = six_panel(folder / "noise_error_panel.png", gather, residual_panels, error_limit,
                             f"Removed components differ from remaining output errors. Fixed clip +/-{error_limit:g} across all gathers and methods.")
    return {"sixth_panel": sixth_key, "six_panel_limit": limit, "noise_error_limit": error_limit,
            "six_panel_layout": [3, 2],
            "six_panel_array_order": ["clean", "noisy", "cnn_output", "cnn_removed", "bandpass_output", sixth_key],
            "noise_error_layout": [2, 3],
            "color_scale_mode": "fixed_absolute_shared_across_gathers_and_methods",
            "noise_error_color_scale_mode": "fixed_absolute_shared_across_gathers_and_methods",
            "saturation_percentage_displayed": False,
            "six_panel_clipped_sample_counts": counts, "noise_error_clipped_sample_counts": error_counts}

def redraw_saved_split(split):
    folder = OUTPUT / split
    suite_path = folder / "suite_manifest.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    if suite["status"] != "complete" or suite["split"] != split:
        raise ValueError("A complete saved suite is required for --plots-only")
    for gather in suite["gathers"]:
        gather_folder = folder / gather
        manifest_path = gather_folder / "manifest.json"
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        if metadata["status"] != "complete":
            raise ValueError(f"Incomplete saved gather: {gather}")
        arrays = {}
        for key, info in metadata["files"].items():
            path = gather_folder / info["path"]
            if digest(path) != info["sha256"]:
                raise ValueError(f"Saved array hash mismatch: {path}")
            arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)
            if arrays[key].shape != SHAPE or not np.isfinite(arrays[key]).all():
                raise ValueError(f"Invalid saved array: {path}")
        sixth = "error" if metadata["sixth_panel"] == "bandpass_error" else "removed"
        metadata.update(render_gather_figures(gather_folder, split, gather, arrays, sixth))
        save_json(manifest_path, metadata)
        rates = [100 * n / np.prod(SHAPE) for n in metadata["six_panel_clipped_sample_counts"]]
        print(f"REDRAW {gather}: 3 x 2; clipped (%) = " + ", ".join(f"{p:.4f}" for p in rates) +
              f"; fixed clip +/-{GATHER_CLIP:g}; statistics in metadata only; arrays and metrics unchanged.", flush=True)
        del arrays
    suite["color_scale_mode"] = "fixed_absolute_shared_across_gathers_and_methods"
    suite["six_panel_layout"] = [3, 2]
    save_json(suite_path, suite)

def run_gather(split, source, model, sos, sixth):
    gather = source.parent.name.removeprefix("forward_output_").removesuffix("_model")
    folder = OUTPUT / split / gather
    folder.mkdir(parents=True, exist_ok=True)
    old_manifest = folder / "manifest.json"
    if old_manifest.exists():
        old_manifest.unlink()  # A failed rerun must not leave a success marker.
    source_hash = digest(source)
    if source.stat().st_size != int(np.prod(SHAPE)) * DTYPE.itemsize:
        raise ValueError(f"Unexpected source size: {source}")
    prefix, number = gather.rsplit("_", 1)
    # D17r_33 retains exactly the earlier single-gather noise seed.
    noise_seed = SEED + (30000 if prefix == "D17r" else 20000) + int(number)
    clean = np.asarray(np.memmap(source, dtype=DTYPE, mode="r", shape=SHAPE)).copy()
    noise0 = np.random.default_rng(noise_seed).normal(0.0, 1.0, SHAPE).astype(np.float32)
    power = np.mean(clean.astype(np.float64) ** 2, axis=1)
    noise_power = np.mean(noise0.astype(np.float64) ** 2, axis=1)
    scale = np.sqrt(power / (noise_power * 10 ** (TARGET_SNR / 10)))
    true_noise = (noise0 * scale[:, None]).astype(np.float32)
    noisy = (clean + true_noise).astype(np.float32)
    del noise0
    bandpass = sosfiltfilt(sos, noisy.astype(np.float64), axis=1).astype(np.float32)
    predicted = predict_full_gather(model, noisy)
    cnn = (noisy - predicted).astype(np.float32)
    arrays = {
        "clean": clean, "noisy": noisy, "cnn_output": cnn, "bandpass_output": bandpass,
        "cnn_removed": noisy - cnn, "bandpass_removed": noisy - bandpass,
        "true_noise": true_noise, "predicted_noise": predicted,
        "cnn_error": cnn - clean, "bandpass_error": bandpass - clean,
    }
    for name, array in arrays.items():
        if array.shape != SHAPE or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Invalid array: {gather}/{name}")
    signal_sum = squared_sum(clean)
    noisy_sse = error_sum(clean, noisy)
    rows = [metric_row(split, gather, method, clean.size, signal_sum, error_sum(clean, output), noisy_sse)
            for method, output in zip(METHODS, (noisy, cnn, bandpass))]
    if not math.isclose(rows[0]["snr_db"], TARGET_SNR, abs_tol=1e-4):
        raise ValueError("Unexpected full-gather input SNR")
    if gather == "D17r_33":
        with (PROJECT / "results/tables/full_gather_test_D17r_33_metrics.csv").open() as stream:
            earlier = {r["method"]: r for r in csv.DictReader(stream)}
        for row in rows:
            if not math.isclose(row["mse"], float(earlier[row["method"]]["mse"]), rel_tol=2e-6):
                raise ValueError("D17r_33 does not reproduce earlier supplementary result")
    files = {}
    for name, array in arrays.items():
        path = folder / f"{name}.npy"
        tmp = path.with_suffix(".npy.tmp")
        with tmp.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        tmp.replace(path)
        saved = np.load(path, mmap_mode="r", allow_pickle=False)
        if not np.array_equal(saved, array):
            raise ValueError(f"Saved data mismatch: {path}")
        files[name] = {"path": path.name, "bytes": path.stat().st_size, "sha256": digest(path),
                       "description": ARRAY_DESCRIPTIONS[name]}
        del saved
    figure_metadata = render_gather_figures(folder, split, gather, arrays, sixth)
    save_csv(folder / "metrics.csv", rows)
    if digest(source) != source_hash:
        raise ValueError("Source hash changed during processing")
    save_json(old_manifest, {
        "status": "complete", "split": split, "gather": gather, "source": str(source),
        "source_sha256": source_hash, "checkpoint": str(BEST_CHECKPOINT),
        "checkpoint_sha256": CHECKPOINT_SHA256, "shape": list(SHAPE), "axis_order": ["trace", "time"],
        "dtype": "float32", "dt_seconds": DT_SECONDS, "noise_seed": noise_seed,
        "noise_target_snr_db": TARGET_SNR, "noise_scaling": "per trace; zero-power traces receive zero noise",
        "zero_power_traces": int(np.sum(power == 0)), "cnn_window": WINDOW_SIZE,
        "cnn_step": OVERLAP_STEP, "cnn_taper": "Hann, minimum weight 1e-3",
        "filter": {"order": FILTER_ORDER, "low_hz": LOW_HZ, "high_hz": HIGH_HZ, "mode": "sosfiltfilt, full trace"},
        **figure_metadata,
        "files": files, "note": "Supplementary full-gather protocol; distinct from fixed 1000-window main evaluation.",
    })
    return rows

def plot_summary(folder, rows, split):
    labels = list(dict.fromkeys(row["gather"] for row in rows))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    x = np.arange(len(labels))
    for offset, method, title, color in [(-0.23, METHODS[0], "Noisy input", "#70777f"),
                                        (0, METHODS[1], "CNN", "#247a68"),
                                        (0.23, METHODS[2], "5-60 Hz bandpass", "#d49a25")]:
        chosen = [next(row for row in rows if row["gather"] == g and row["method"] == method) for g in labels]
        axes[0].bar(x + offset, [r["snr_db"] for r in chosen], 0.23, label=title, color=color)
        if method != METHODS[0]:
            axes[1].plot(x, [r["snr_change_vs_noisy_db"] for r in chosen], "o-", label=title, color=color)
    for axis in axes:
        axis.axhline(0, color="black", linewidth=0.7)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Full-gather SNR (dB)")
    axes[1].set_ylabel("SNR change vs input (dB)")
    axes[1].set_xticks(x, labels, rotation=30, ha="right")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{split.capitalize()}: ALL {len(labels)} full gathers (all samples scored)")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(folder / "summary.png", dpi=180)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "validation", "all"), required=True)
    parser.add_argument("--sixth", choices=("removed", "error"), default="removed")
    parser.add_argument("--plots-only", action="store_true",
                        help="Redraw saved arrays with the global fixed clip; skip inference and metric writes.")
    args = parser.parse_args()
    if args.plots_only:
        for split in (("validation", "test") if args.split == "all" else (args.split,)):
            redraw_saved_split(split)
        return
    if digest(BEST_CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("Frozen checkpoint hash mismatch")
    checkpoint = torch.load(BEST_CHECKPOINT, map_location="cpu", weights_only=True)
    if int(checkpoint["epoch"]) != 15 or checkpoint["config"]["learning_rate"] != 0.001:
        raise ValueError("Frozen checkpoint configuration mismatch")
    model = ResidualDenoiser1D().eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    sos = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=1 / DT_SECONDS, output="sos")
    splits = ("validation", "test") if args.split == "all" else (args.split,)
    for split in splits:
        sources = paths_for(VAL_IDS if split == "validation" else TEST_IDS)
        folder = OUTPUT / split
        folder.mkdir(parents=True, exist_ok=True)
        completion = folder / "suite_manifest.json"
        if completion.exists():
            completion.unlink()
        all_rows = []
        for index, source in enumerate(sources, 1):
            start = time.perf_counter()
            print(f"[{split} {index}/{len(sources)}] {source.parent.name}: processing full 501 x 20000 gather", flush=True)
            rows = run_gather(split, source, model, sos, args.sixth)
            all_rows.extend(rows)
            print("  " + "; ".join(f"{r['method']}: {r['snr_db']:.6f} dB" for r in rows) +
                  f"; saved and checked ({time.perf_counter()-start:.1f} s)", flush=True)
        summary = []
        noisy_sse = sum(r["error_square_sum"] for r in all_rows if r["method"] == METHODS[0])
        for method in METHODS:
            selected = [r for r in all_rows if r["method"] == method]
            summary.append(metric_row(split, "ALL_FULL_GATHERS", method, sum(r["points"] for r in selected),
                                      sum(r["signal_square_sum"] for r in selected),
                                      sum(r["error_square_sum"] for r in selected), noisy_sse))
        save_csv(folder / "metrics_by_gather.csv", all_rows)
        save_csv(folder / "metrics_summary.csv", summary)
        plot_summary(folder, all_rows, split)
        if digest(BEST_CHECKPOINT) != CHECKPOINT_SHA256:
            raise ValueError("Checkpoint changed during evaluation")
        save_json(completion, {"status": "complete", "split": split, "gather_count": len(sources),
                               "gathers": list(dict.fromkeys(r["gather"] for r in all_rows)),
                               "points_per_method": summary[0]["points"], "sixth_panel": args.sixth,
                               "six_panel_layout": [3, 2], "color_scale_mode": "fixed_absolute_shared_across_gathers_and_methods",
                               "checkpoint_sha256": CHECKPOINT_SHA256, "metrics": summary})
        print(f"COMPLETE: {folder}; {len(sources)} FULL gathers, {summary[0]['points']} scored points per method", flush=True)

if __name__ == "__main__":
    main()
