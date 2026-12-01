"""Numerical removed-component diagnostics recovered from the original project."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ROWS = [
    ('Reference', 'clean', 'true_noise', 'Added random noise'),
    ('CNN', 'cnn_output', 'cnn_removed', 'Removed by CNN'),
    ('5-60 Hz', 'bandpass_output', 'bandpass_removed', 'Removed by 5-60 Hz'),
    ('5-100 Hz', 'wide_bandpass_output', 'wide_bandpass_removed', 'Removed by 5-100 Hz'),
    ('2-100 Hz', 'low_bandpass_output', 'low_bandpass_removed', 'Removed by 2-100 Hz'),
]
METHOD_KEYS = ['frozen_CNN_overlap', '5-60Hz_bandpass', '5-100Hz_bandpass', '2-100Hz_bandpass']


def load_true_noise(gather):
    folder = ROOT / 'results/full_gather_comparison/test' / gather
    info = json.loads((folder / 'manifest.json').read_text())['files']['true_noise']
    path = folder / info['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256']
    return np.load(path, mmap_mode='r', allow_pickle=False)


def components(arrays, true_noise):
    """Use the stored injected noise and float32 input-minus-output components."""
    result = {'noisy': arrays['noisy_input'], 'clean': arrays['clean'], 'true_noise': true_noise}
    assert np.array_equal(result['noisy'], result['clean'] + true_noise)
    for (_, output, removed, _), method in zip(ROWS[1:], METHOD_KEYS):
        result[output] = arrays[method]
        result[removed] = result['noisy'] - result[output]
    for a in result.values():
        assert a.shape == (501, 20000) and a.dtype == np.float32 and np.isfinite(a).all()
    return result




def noise_diagnostics(gather, data):
    """Diagnostics relative to known added noise, not a signal/noise separation."""
    n = data['true_noise'].astype(np.float64)
    n2 = float(np.sum(n*n))
    records = []
    for (_, _, removed, _), method in zip(ROWS[1:], METHOD_KEYS):
        r = data[removed].astype(np.float64)
        r2 = float(np.sum(r*r))
        records.append(dict(gather=gather, method=method,
                            removed_energy_to_added_noise=r2/n2,
                            removed_noise_cosine=float(np.sum(r*n)/np.sqrt(r2*n2)) if r2 else 0.,
                            removed_noise_relative_rmse=float(np.sqrt(np.sum((r-n)**2)/n2))))
    return records
