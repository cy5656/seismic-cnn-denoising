"""Lightweight residual 1D CNN for seismic random-noise prediction."""

import torch
from torch import nn


class ResidualDenoiser1D(nn.Module):
    """Predict noise from a tensor shaped [batch, 1, time]."""

    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        if base_channels <= 0:
            raise ValueError("base_channels must be positive")

        expanded_channels = base_channels * 2
        self.network = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.Conv1d(
                base_channels,
                expanded_channels,
                kernel_size=7,
                padding=3,
            ),
            nn.ReLU(),
            nn.Conv1d(
                expanded_channels,
                expanded_channels,
                kernel_size=5,
                padding=2,
            ),
            nn.ReLU(),
            nn.Conv1d(
                expanded_channels,
                base_channels,
                kernel_size=7,
                padding=3,
            ),
            nn.ReLU(),
            nn.Conv1d(base_channels, 1, kernel_size=9, padding=4),
        )

    @staticmethod
    def _validate_input(noisy: torch.Tensor) -> None:
        if noisy.ndim != 3:
            raise ValueError(
                "Expected input shape [batch, channel, time], "
                f"got {tuple(noisy.shape)}"
            )
        if noisy.shape[1] != 1:
            raise ValueError(
                f"Expected one input channel, got {noisy.shape[1]}"
            )

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        """Return the predicted noise."""
        self._validate_input(noisy)
        return self.network(noisy)

    def denoise(self, noisy: torch.Tensor) -> torch.Tensor:
        """Subtract predicted noise from the noisy input."""
        return noisy - self(noisy)
