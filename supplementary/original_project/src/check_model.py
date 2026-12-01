"""Check the output relationship of the residual denoising model."""

from pathlib import Path

import numpy as np
import torch

from model import ResidualDenoiser1D


INPUT_PATH = Path("results/noisy_D17_1_full_snr20.npz")
TRACE_INDEX = 250
WINDOW_LENGTH = 1024
RANDOM_SEED = 20260920


def main() -> None:
    torch.manual_seed(RANDOM_SEED)

    data = np.load(INPUT_PATH, allow_pickle=False)
    noisy_window = data["noisy"][TRACE_INDEX, :WINDOW_LENGTH]
    noisy = torch.from_numpy(noisy_window).float().unsqueeze(0).unsqueeze(0)

    model = ResidualDenoiser1D()
    model.eval()

    with torch.no_grad():
        predicted_noise = model(noisy)
        denoised = model.denoise(noisy)
        manual_denoised = noisy - predicted_noise

    max_difference = torch.max(torch.abs(denoised - manual_denoised)).item()

    print("含噪输入形状:", tuple(noisy.shape))
    print("预测噪声形状:", tuple(predicted_noise.shape))
    print("去噪结果形状:", tuple(denoised.shape))
    print("手工相减结果形状:", tuple(manual_denoised.shape))
    print("denoise与手工相减的最大差异:", max_difference)
    print("注意: 当前模型尚未训练，本步只验证输出形状和残差相减关系。")


if __name__ == "__main__":
    main()
