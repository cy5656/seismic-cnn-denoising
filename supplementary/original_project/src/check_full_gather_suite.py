"""Read-only verification of all saved full-gather data and pooled metrics."""

import argparse
import csv
import json
import math

import numpy as np
from scipy.signal import butter, sosfiltfilt

from compare_full_gather_suite import (
    OUTPUT, METHODS, ARRAY_DESCRIPTIONS, digest, error_sum, squared_sum,
)
from compare_test_bandpass import CHECKPOINT_SHA256, FILTER_ORDER, LOW_HZ, HIGH_HZ, SAMPLE_RATE_HZ
from train_formal import BEST_CHECKPOINT, DTYPE, SHAPE, TEST_IDS, VAL_IDS, paths_for


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "validation"), required=True)
    args = parser.parse_args()
    folder = OUTPUT / args.split
    suite = json.loads((folder / "suite_manifest.json").read_text())
    expected = paths_for(TEST_IDS if args.split == "test" else VAL_IDS)
    assert suite["status"] == "complete" and suite["gather_count"] == len(expected) == 10
    assert suite["points_per_method"] == int(np.prod(SHAPE)) * 10
    assert digest(BEST_CHECKPOINT) == suite["checkpoint_sha256"] == CHECKPOINT_SHA256
    sos = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos")
    rows = read_rows(folder / "metrics_by_gather.csv")
    assert len(rows) == 30
    for source in expected:
        name = source.parent.name.removeprefix("forward_output_").removesuffix("_model")
        path = folder / name
        m = json.loads((path / "manifest.json").read_text())
        assert m["status"] == "complete" and m["source"] == str(source)
        assert m["checkpoint_sha256"] == CHECKPOINT_SHA256
        assert digest(source) == m["source_sha256"]
        assert set(m["files"]) == set(ARRAY_DESCRIPTIONS)
        a = {}
        for key, info in m["files"].items():
            array_path = path / info["path"]
            assert array_path.stat().st_size == info["bytes"]
            assert digest(array_path) == info["sha256"]
            a[key] = np.load(array_path, mmap_mode="r", allow_pickle=False)
            assert a[key].shape == SHAPE and a[key].dtype == np.float32
            assert np.isfinite(a[key]).all()
        original = np.memmap(source, dtype=DTYPE, mode="r", shape=SHAPE)
        assert np.array_equal(a["clean"], original)
        identities = {
            "noisy": ("clean", "true_noise", 1),
            "cnn_output": ("noisy", "predicted_noise", -1),
            "cnn_removed": ("noisy", "cnn_output", -1),
            "bandpass_removed": ("noisy", "bandpass_output", -1),
            "cnn_error": ("cnn_output", "clean", -1),
            "bandpass_error": ("bandpass_output", "clean", -1),
        }
        for result, (left, right, sign) in identities.items():
            assert np.array_equal(a[result], a[left] + sign * a[right]), (name, result)
        recomputed_bandpass = sosfiltfilt(sos, a["noisy"].astype(np.float64), axis=1).astype(np.float32)
        assert np.array_equal(recomputed_bandpass, a["bandpass_output"])
        signal_energy = squared_sum(a["clean"])
        for method, key in zip(METHODS, ("noisy", "cnn_output", "bandpass_output")):
            row = next(r for r in rows if r["gather"] == name and r["method"] == method)
            sse = error_sum(a["clean"], a[key])
            assert int(row["points"]) == int(np.prod(SHAPE))
            assert math.isclose(float(row["mse"]), sse / np.prod(SHAPE), rel_tol=1e-12)
            assert math.isclose(float(row["snr_db"]), 10 * math.log10(signal_energy / sse), abs_tol=1e-10)
        for figure in ("six_panel.png", "noise_error_panel.png"):
            with (path / figure).open("rb") as stream:
                assert stream.read(8) == b"\x89PNG\r\n\x1a\n"
        print(f"PASS {name}: 10 full arrays, source/array hashes, subtraction identities, bandpass recomputation, metrics", flush=True)
        del a, original, recomputed_bandpass
    summary = read_rows(folder / "metrics_summary.csv")
    assert len(summary) == 3
    for total in summary:
        selected = [r for r in rows if r["method"] == total["method"]]
        n = sum(int(r["points"]) for r in selected)
        sse = sum(float(r["error_square_sum"]) for r in selected)
        signal = sum(float(r["signal_square_sum"]) for r in selected)
        assert int(total["points"]) == n == suite["points_per_method"]
        assert math.isclose(float(total["mse"]), sse / n, rel_tol=1e-12)
        assert math.isclose(float(total["snr_db"]), 10 * math.log10(signal / sse), abs_tol=1e-10)
    print("PASS: 10 complete gathers, 100 saved arrays, 100200000 scored points per method; read-only verification.")


if __name__ == "__main__":
    main()
