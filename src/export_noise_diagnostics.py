"""Export the report's 40 removed-component diagnostics without drawing figures."""
import json

import numpy as np

from compare_full_gather_suite import digest, save_csv
from gather_decomposition import ROOT, METHOD_KEYS, components, load_true_noise, noise_diagnostics


def main():
    records = []
    sources = {}
    for family in ('D17', 'D17r'):
        for number in range(30, 35):
            gather = f'{family}_{number}'
            folder = ROOT / 'results/bandpass_sensitivity/test' / gather
            meta = json.loads((folder / 'manifest.json').read_text())
            if meta['status'] != 'complete' or set(meta['files']) != {'clean', 'noisy_input', *METHOD_KEYS}:
                raise ValueError(f'Incomplete numerical inputs: {gather}')
            arrays = {}
            for key, info in meta['files'].items():
                path = ROOT / info['path']
                if digest(path) != info['sha256']:
                    raise ValueError(f'Array fingerprint mismatch: {path}')
                sources[path] = info['sha256']
                arrays[key] = np.load(path, mmap_mode='r', allow_pickle=False)
            data = components(arrays, load_true_noise(gather))
            records.extend(noise_diagnostics(gather, data))
            del data, arrays
            print('DIAGNOSTICS', gather, flush=True)
    if len(records) != 40:
        raise ValueError('Expected 10 gathers x 4 methods.')
    for path, expected in sources.items():
        if digest(path) != expected:
            raise ValueError(f'Input changed during calculation: {path}')
    output = ROOT / 'results/tables/test_removed_noise_diagnostics.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    save_csv(output, records)
    print('Saved:', output, flush=True)


if __name__ == '__main__':
    main()
