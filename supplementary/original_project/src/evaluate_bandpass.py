"""Evaluate noisy and bandpass D17_1 results against the clean reference."""

import csv
from pathlib import Path

import numpy as np


INPUT_PATH = Path("results/bandpass_D17_1_full_snr20.npz")
OUTPUT_PATH = Path("results/tables/bandpass_metrics.csv")


def mse(reference: np.ndarray, prediction: np.ndarray) -> float:
    error = prediction - reference
    return float(np.mean(error**2))


def snr_db(reference: np.ndarray, error: np.ndarray) -> float:
    signal_power = np.mean(reference**2)
    noise_power = np.mean(error**2)
    return float(10.0 * np.log10(signal_power / noise_power))


def main() -> None:
    data = np.load(INPUT_PATH, allow_pickle=False)
    reference = data["signal"].astype(np.float64)
    noisy = data["noisy"].astype(np.float64)
    bandpass = data["bandpass"].astype(np.float64)

    if noisy.shape != reference.shape or bandpass.shape != reference.shape:
        raise ValueError("signal、noisy、bandpass 的形状必须完全一致")

    input_error = noisy - reference
    bandpass_error = bandpass - reference
    input_snr = snr_db(reference, input_error)
    bandpass_snr = snr_db(reference, bandpass_error)

    rows = [
        {
            "method": "noisy_input",
            "mse": mse(reference, noisy),
            "rmse": float(np.sqrt(mse(reference, noisy))),
            "snr_db": input_snr,
        },
        {
            "method": "5-60Hz_bandpass",
            "mse": mse(reference, bandpass),
            "rmse": float(np.sqrt(mse(reference, bandpass))),
            "snr_db": bandpass_snr,
        },
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "mse", "rmse", "snr_db"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"参考数据形状: {reference.shape}")
    for row in rows:
        print(
            f"{row['method']}: MSE={row['mse']:.8g}, "
            f"RMSE={row['rmse']:.8g}, SNR={row['snr_db']:.8f} dB"
        )
    print(f"SNR提升量(带通-输入): {bandpass_snr - input_snr:.8f} dB")
    print(f"指标表: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
