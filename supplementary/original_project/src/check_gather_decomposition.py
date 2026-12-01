"""Verify the ten five-row figures and independently check their noise diagnostics."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    figures = ROOT / 'results/figures'
    export = json.loads((figures / 'HD_export_manifest.json').read_text())
    assert export['images'] == len(export['figures']) == 194
    records = {r['file']: r for r in export['figures']}
    assert len(records) == 194
    for path, expected in export['sources'].items():
        assert digest(ROOT / path) == expected, path
    with (ROOT / 'results/tables/test_removed_noise_diagnostics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 40
    stats = {(r['gather'], r['method']): r for r in rows}
    methods = ['frozen_CNN_overlap', '5-60Hz_bandpass', '5-100Hz_bandpass', '2-100Hz_bandpass']
    expected_order = ['noisy', 'clean', 'true_noise', 'noisy', 'cnn_output', 'cnn_removed',
                      'noisy', 'bandpass_output', 'bandpass_removed',
                      'noisy', 'wide_bandpass_output', 'wide_bandpass_removed',
                      'noisy', 'low_bandpass_output', 'low_bandpass_removed']
    max_noise_rounding = 0.
    for family in ('D17', 'D17r'):
        for number in range(30, 35):
            gather = f'{family}_{number}'
            name = f'HD_test_{gather}_input_output_removed_comparison.png'
            r = records[name]
            assert r['layout'] == [5, 3] and r['panel_order'] == expected_order
            assert r['verified_panel_limits'] == [[-.001, .001]] * 15
            assert not r['saturation_percentage_displayed']
            with Image.open(figures / name) as im:
                im.load()
                assert im.size == (4500, 5100)
                assert all(abs(d - 300) < 1 for d in im.info['dpi'])
            for suffix in ('bandpass_comparison', 'bandpass_comparison_visible', 'six_types_comparison'):
                assert digest(figures / f'HD_test_{gather}_{suffix}.png') == digest(figures / name)
            meta = json.loads((ROOT / f'results/bandpass_sensitivity/test/{gather}/manifest.json').read_text())
            arrays = {k: np.load(ROOT / v['path'], mmap_mode='r') for k, v in meta['files'].items()}
            original_folder = ROOT / f'results/full_gather_comparison/test/{gather}'
            original = json.loads((original_folder / 'manifest.json').read_text())
            noise = np.load(original_folder / original['files']['true_noise']['path'], mmap_mode='r')
            assert np.array_equal(arrays['noisy_input'], arrays['clean'] + noise)
            original_stats = {r['method']: r for r in meta['metrics']}
            for method in methods:
                n2 = r2 = dot = err2 = 0.
                for start in range(0, 501, 32):
                    sl = slice(start, start + 32)
                    n = noise[sl].astype(np.float64)
                    removed = (arrays['noisy_input'][sl] - arrays[method][sl]).astype(np.float64)
                    rounding = arrays['noisy_input'][sl].astype(np.float64) - arrays['clean'][sl].astype(np.float64) - n
                    max_noise_rounding = max(max_noise_rounding, float(np.max(np.abs(rounding))))
                    n2 += float(np.sum(n*n)); r2 += float(np.sum(removed*removed))
                    dot += float(np.sum(n*removed)); err2 += float(np.sum((removed-n)**2))
                expected = {'removed_energy_to_added_noise': r2/n2,
                            'removed_noise_cosine': dot/math.sqrt(n2*r2),
                            'removed_noise_relative_rmse': math.sqrt(err2/n2)}
                for key, value in expected.items():
                    assert math.isclose(value, float(stats[gather, method][key]), rel_tol=1e-10)
                # r-n = -(output-clean), up to the recorded float32 rounding.
                expected_r2 = 10 ** ((original_stats['noisy_input']['snr_db'] - original_stats[method]['snr_db']) / 10)
                assert math.isclose(err2/n2, expected_r2, rel_tol=1e-5)
            print('PASS', gather, '15 panels, shared input, saved added noise, 4 removed components and diagnostics', flush=True)
    for r in records.values():
        with Image.open(figures / r['file']) as im:
            im.load()
            assert im.size == (r['width'], r['height'])
            assert all(abs(d - 300) < 1 for d in im.info['dpi'])
    result = dict(status='passed',test_gathers=10,layout=[5,3],panels_per_gather=15,
                  hd_images_checked=194,independent_component_images=110,
                  source_arrays_checked=len(export['sources']),source_arrays_unchanged=True,
                  diagnostics_checked=40,clip=[-.001,.001],saturation_percentage_displayed=False,
                  max_float32_noise_addition_rounding=max_noise_rounding)
    (figures / '五行三列对比核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
