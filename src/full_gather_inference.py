"""Full-gather CNN inference; original windowing and overlap-add calculation."""
import numpy as np
import torch

from model import ResidualDenoiser1D
from train_formal import SHAPE, WINDOW_SIZE

OVERLAP_STEP = WINDOW_SIZE // 2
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
