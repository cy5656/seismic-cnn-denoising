"""Shared five-row input/output/removed-component display and diagnostics."""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shot_display import GATHER_CLIP, validate_figure_display

ROOT = Path(__file__).resolve().parents[1]
ROWS = [
    ('Reference', 'clean', 'true_noise', 'Added random noise'),
    ('CNN', 'cnn_output', 'cnn_removed', 'Removed by CNN'),
    ('5-60 Hz', 'bandpass_output', 'bandpass_removed', 'Removed by 5-60 Hz'),
    ('5-100 Hz', 'wide_bandpass_output', 'wide_bandpass_removed', 'Removed by 5-100 Hz'),
    ('2-100 Hz', 'low_bandpass_output', 'low_bandpass_removed', 'Removed by 2-100 Hz'),
]
METHOD_KEYS = ['frozen_CNN_overlap', '5-60Hz_bandpass', '5-100Hz_bandpass', '2-100Hz_bandpass']
PANEL_ORDER = [key for _, output, removed, _ in ROWS for key in ('noisy', output, removed)]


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


def comparison_figure(gather, data, metrics):
    fig, axes = plt.subplots(5, 3, figsize=(15, 17), sharex=True, sharey=True)
    fig.subplots_adjust(left=.065, right=.865, bottom=.10, top=.915, hspace=.38, wspace=.13)
    stats = {r['method']: r['snr_db'] for r in metrics}
    order = []
    for row, (name, output, removed, removed_label) in enumerate(ROWS):
        middle = 'Clean reference' if row == 0 else f'{name} output; SNR {stats[METHOD_KEYS[row-1]]:.3f} dB'
        for col, (key, label) in enumerate(zip(['noisy', output, removed], ['Noisy input (same data)', middle, removed_label])):
            ax = axes[row, col]
            im = ax.imshow(data[key][:, ::4].T, cmap='seismic', vmin=-GATHER_CLIP, vmax=GATHER_CLIP,
                           extent=[.5, 501.5, 1.9999, 0], aspect='auto', interpolation='nearest')
            ax.set_title(label, fontsize=12)
            ax.tick_params(labelsize=10)
            if col == 0:
                ax.set_ylabel(f'{name}\nRecord time (s)', fontsize=12)
            if row == 4:
                ax.set_xlabel('Trace number (1-based)', fontsize=11)
            order.append(key)
    colorbar = fig.colorbar(im, cax=fig.add_axes((.89, .20, .012, .60)), extend='both')
    colorbar.set_label('Amplitude (source-data units)', fontsize=10)
    colorbar.ax.tick_params(labelsize=9)
    fig.suptitle(f'Test / {gather}: input, reference or output, and removed component\n'
                 f'All 15 panels: fixed clip +/-{GATHER_CLIP:g}', fontsize=17)
    fig.text(.065, .018, 'Row 1: noisy = clean + stored added random noise (float32 addition).\n'
             'Rows 2-5: removed component = noisy - output; it may include lost signal.\n'
             '501 traces x 20000 samples; every 4th time sample displayed; metrics use all samples.', fontsize=11)
    validate_figure_display(fig)
    return fig, {'layout': [5, 3], 'panel_order': order,
                 'row_order': [r[0] for r in ROWS],
                 'column_order': ['noisy_input', 'reference_or_output', 'added_noise_or_removed_component'],
                 'removed_definition': 'float32(noisy_input - output)',
                 'first_row_noise': 'stored true_noise; noisy == float32(clean + true_noise)',
                 'saturation_percentage_displayed': False}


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
