"""Export existing full-gather experiments as 300 dpi comparison/individual PNGs.

Reads verified saved arrays only; does not train, infer, or change experiment data.
"""
import csv
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import butter, sosfreqz
from shot_display import GATHER_CLIP, validate_figure_display
from gather_decomposition import components, comparison_figure, noise_diagnostics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/figures'
EXP = ROOT / 'results/bandpass_sensitivity'
FULL = ROOT / 'results/full_gather_comparison/test'
DPI = 300
SCALE_MODE = 'fixed_absolute_shared_across_gathers_and_methods'
METHODS = ['noisy_input', 'frozen_CNN_overlap', '5-60Hz_bandpass',
           '5-100Hz_bandpass', '2-100Hz_bandpass']
LABELS = ['Noisy input', 'Frozen CNN', '5-60 Hz bandpass',
          '5-100 Hz bandpass', '2-100 Hz bandpass']
SIX = [('clean', 'Clean reference'), ('noisy', 'Noisy input'),
       ('cnn_output', 'CNN denoised output'),
       ('cnn_removed', 'CNN removed component (input - output)'),
       ('bandpass_output', '5-60 Hz bandpass output'),
       ('bandpass_removed', '5-60 Hz removed component (input - output)')]
records = []
sources = {}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_array(path, expected):
    key = str(path.relative_to(ROOT))
    if key not in sources:
        actual = digest(path)
        if actual != expected:
            raise ValueError(f'Array hash mismatch: {path}')
        sources[key] = actual
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.shape != (501, 20000) or a.dtype != np.float32 or not np.isfinite(a).all():
        raise ValueError(f'Invalid array: {path}')
    return a


def save(fig, name, **metadata):
    path = OUT / name
    validate_figure_display(fig)
    metadata['saturation_percentage_displayed'] = False
    images = [im for ax in fig.axes for im in ax.images]
    png_metadata = {}
    if images:
        assert all(im.get_clim() == (-GATHER_CLIP, GATHER_CLIP) for im in images)
        assert all(im.get_cmap().name == 'seismic' for im in images)
        metadata.update(scale_mode=SCALE_MODE, amplitude_limit=GATHER_CLIP,
                        vmin=-GATHER_CLIP, vmax=GATHER_CLIP, cmap='seismic',
                        verified_panel_limits=[list(im.get_clim()) for im in images])
        png_metadata = {'clip_min': str(-GATHER_CLIP), 'clip_max': str(GATHER_CLIP),
                        'scale_mode': SCALE_MODE}
    fig.savefig(path, dpi=DPI, facecolor='white', metadata=png_metadata)
    plt.close(fig)
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
        assert min(width, height) >= 1500
        assert all(abs(value - DPI) < 1 for value in image.info['dpi'])
    records.append(dict(file=name, width=width, height=height, dpi=DPI, **metadata))


def panel(ax, a, label):
    limit = GATHER_CLIP
    count = int(np.count_nonzero(np.abs(a) > limit))
    # Same display sampling as the report; full arrays determine saturation counts.
    im = ax.imshow(a[:, ::4].T, cmap='seismic', vmin=-limit, vmax=limit,
                   extent=[.5, 501.5, 1.9999, 0], aspect='auto', interpolation='nearest')
    ax.set_title(f'{label}\nclip: +/-{limit:g}', fontsize=11)
    ax.set_xlabel('Trace number (1-based)')
    ax.set_ylabel('Record time (s)')
    return im, count


def gather_plot(name, panels, title, **metadata):
    fig, axes = plt.subplots(3, 2, figsize=(14, 13), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.88, bottom=.105, top=.92, hspace=.34, wspace=.18)
    counts = []
    for ax, (label, a) in zip(axes.ravel(), panels):
        im, count = panel(ax, a, label)
        counts.append(count)
    fig.colorbar(im, cax=fig.add_axes((.915, .20, .018, .57)),
                 label='Amplitude (source-data units)', extend='both' if any(counts) else 'neither')
    fig.suptitle(title, fontsize=16)
    fig.text(.07, .025, f'Fixed clip: +/-{GATHER_CLIP:g} across ALL gathers, methods and individual images.\n'
             '501 traces x 20000 samples; display every 4th time sample; metrics use all samples.\n'
             'Removed component = noisy input - output; it may contain lost signal.', fontsize=10)
    save(fig, name, clipped_counts=counts, **metadata)


def single_plot(name, a, label, gather, source):
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.subplots_adjust(left=.10, right=.86, bottom=.14, top=.86)
    im, count = panel(ax, a, label)
    fig.colorbar(im, cax=fig.add_axes((.89, .20, .023, .59)),
                 label='Amplitude (source-data units)', extend='both' if count else 'neither')
    fig.suptitle(f'Test / {gather}', fontsize=16)
    fig.text(.10, .025, f'Fixed clip: +/-{GATHER_CLIP:g} across ALL gathers, methods and comparison images.\n'
             '501 traces x 20000 samples; display every 4th time sample.\n'
             'Removed component = input - output; may include lost signal.', fontsize=9)
    save(fig, name, kind='individual', split='test', gather=gather, source=source,
         clipped_counts=[count])


def trace_plot(split, gather, arrays):
    t = np.arange(20000) / 10000
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for key, label in zip(['clean'] + METHODS, ['Clean reference'] + LABELS):
        axes[0].plot(t, arrays[key][250], label=label, lw=.8)
    for key, label in zip(METHODS, LABELS):
        axes[1].plot(t, arrays[key][250] - arrays['clean'][250], label=label, lw=.7)
    for ax in axes:
        ax.legend(ncol=3, fontsize=9)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Amplitude')
    axes[1].set_ylabel('Output - clean')
    axes[1].set_xlabel('Record time (s)')
    fig.suptitle(f'{split.capitalize()} / {gather}: fixed trace 251 (zero-based index 250)')
    fig.tight_layout()
    save(fig, f'HD_{split}_{gather}_trace_comparison.png', kind='trace_comparison',
         split=split, gather=gather)


def summaries():
    for split in ['validation', 'test']:
        with (EXP / split / 'metrics_by_gather.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        gathers = list(dict.fromkeys(r['gather'] for r in rows))
        fig, ax = plt.subplots(figsize=(14, 6))
        for method, label in zip(METHODS, LABELS):
            ax.plot(gathers, [float(next(r['snr_db'] for r in rows
                    if r['gather'] == g and r['method'] == method)) for g in gathers], 'o-', label=label)
        ax.set_ylabel('Full-gather SNR (dB)')
        ax.tick_params(axis='x', rotation=30)
        ax.legend(ncol=3)
        ax.grid(alpha=.2)
        ax.set_title(f'{split.capitalize()}: all 10 complete gathers')
        fig.tight_layout()
        save(fig, f'HD_{split}_bandpass_snr_summary.png', kind='snr_summary', split=split)
    with (EXP / 'metrics_summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(METHODS))
    for offset, split in [(-.2, 'validation'), (.2, 'test')]:
        values = [float(next(r['snr_db'] for r in rows if r['split'] == split
                             and r['method'] == key)) for key in METHODS]
        bars = ax.bar(x + offset, values, width=.38, label=split.capitalize())
        ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set_xticks(x, LABELS)
    ax.set(ylabel='SNR from total signal/error energy (dB)', ylim=(0, 34),
           title='Complete-gather supplementary comparison (10 gathers per split)')
    ax.legend()
    fig.tight_layout()
    save(fig, 'HD_validation_test_overall_snr.png', kind='overall_summary')
    fig, ax = plt.subplots(figsize=(12, 6))
    f = np.linspace(.1, 150, 2000)
    for lo, hi in [(5, 60), (5, 100), (2, 100)]:
        sos = butter(4, [lo, hi], btype='bandpass', fs=10000, output='sos')
        _, h = sosfreqz(sos, worN=f, fs=10000)
        ax.plot(f, abs(h) ** 2, label=f'{lo}-{hi} Hz')
    ax.set(xlabel='Frequency (Hz)', ylabel='Forward-backward amplitude response |H|²',
           xlim=(0, 150), ylim=(0, 1.05), title='Fixed bandpass filter responses (not data spectra)')
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    save(fig, 'HD_bandpass_frequency_response.png', kind='filter_response')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-comparisons-only', action='store_true',
                        help='Refresh the 10 five-row figures and their aliases after a full export.')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.test_comparisons_only:
        previous = json.loads((OUT / 'HD_export_manifest.json').read_text())
        replaced = {'input_output_removed_comparison', 'bandpass_comparison',
                    'bandpass_comparison_visible', 'six_types_comparison'}
        records.extend(r for r in previous['figures'] if not (r.get('split') == 'test' and r['kind'] in replaced))
        sources.update(previous['sources'])
    diagnostics = []
    for split in ['validation', 'test']:
        if args.test_comparisons_only and split != 'test':
            continue
        manifests = sorted((EXP / split).glob('*/manifest.json'))
        assert len(manifests) == 10
        for path in manifests:
            meta = json.loads(path.read_text())
            assert meta['status'] == 'complete'
            gather = meta['gather']
            arrays = {key: read_array(ROOT / info['path'], info['sha256'])
                      for key, info in meta['files'].items()}
            stats = {r['method']: r['snr_db'] for r in meta['metrics']}
            panels = [('Clean reference', arrays['clean'])] + [
                (f'{label}; SNR {stats[key]:.3f} dB', arrays[key])
                for key, label in zip(METHODS, LABELS)]
            if split == 'validation':
                gather_plot(f'HD_{split}_{gather}_bandpass_comparison.png', panels,
                            f'{split.capitalize()} / {gather}: CNN and three fixed bandpasses',
                            kind='bandpass_comparison', split=split, gather=gather)
                visible = f'HD_{split}_{gather}_bandpass_comparison_visible.png'
                shutil.copyfile(OUT / records[-1]['file'], OUT / visible)
                records.append(dict(records[-1], file=visible, kind='bandpass_comparison_visible',
                                    alias_of=records[-1]['file']))
            else:
                old = json.loads((FULL / gather / 'manifest.json').read_text())
                originals = {key: read_array(FULL / gather / old['files'][key]['path'],
                             old['files'][key]['sha256']) for key in [k for k, _ in SIX] + ['true_noise']}
                data = components(arrays, originals['true_noise'])
                assert np.array_equal(data['cnn_removed'], originals['cnn_removed'])
                assert np.array_equal(data['bandpass_removed'], originals['bandpass_removed'])
                fig, layout = comparison_figure(gather, data, meta['metrics'])
                canonical = f'HD_test_{gather}_input_output_removed_comparison.png'
                save(fig, canonical, kind='input_output_removed_comparison', split=split, gather=gather,
                     **layout)
                main_record = records[-1]
                for suffix in ['bandpass_comparison', 'bandpass_comparison_visible', 'six_types_comparison']:
                    name = f'HD_test_{gather}_{suffix}.png'
                    shutil.copyfile(OUT / canonical, OUT / name)
                    records.append(dict(main_record, file=name, kind=suffix, alias_of=canonical))
                shutil.copyfile(OUT / canonical, EXP / 'test' / gather / 'input_output_removed.png')
                shutil.copyfile(OUT / canonical, EXP / 'test' / gather / 'six_panel.png')
                meta['comparison_display'] = dict(layout, file='input_output_removed.png', clip=GATHER_CLIP)
                meta['panel_order'] = layout['panel_order']
                meta['panel_layout'] = layout['layout']
                path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
                diagnostics.extend(noise_diagnostics(gather, data))
                if args.test_comparisons_only:
                    del originals, data, arrays, panels
                    print(f'REDRAW test/{gather}: five rows x three columns', flush=True)
                    continue
                for i, (key, label) in enumerate(SIX, 1):
                    single_plot(f'HD_test_{gather}_{i:02d}_{key}.png', originals[key],
                                label, gather,
                                str((FULL / gather / old['files'][key]['path']).relative_to(ROOT)))
                for i, key in enumerate(METHODS[-2:], 7):
                    single_plot(f'HD_test_{gather}_{i:02d}_{key}.png', arrays[key],
                                key.replace('_', ' '), gather, meta['files'][key]['path'])
                for i, key, label, source in [
                    (9, 'true_noise', 'Added random noise', str((FULL / gather / old['files']['true_noise']['path']).relative_to(ROOT))),
                    (10, 'wide_bandpass_removed', '5-100 Hz removed component (input - output)', 'noisy_input - 5-100Hz_bandpass'),
                    (11, 'low_bandpass_removed', '2-100 Hz removed component (input - output)', 'noisy_input - 2-100Hz_bandpass')]:
                    single_plot(f'HD_test_{gather}_{i:02d}_{key}.png', data[key], label, gather, source)
                del originals, data
            trace_plot(split, gather, arrays)
            del arrays, panels
            print(f'EXPORTED {split}/{gather}: {len(records)} images so far', flush=True)
    if not args.test_comparisons_only:
        summaries()
    assert len(records) == 194 and sum(r['kind'] == 'individual' for r in records) == 110
    with (ROOT / 'results/tables/test_removed_noise_diagnostics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    gather_records = [r for r in records if 'amplitude_limit' in r]
    assert len(gather_records) == 170
    assert {r['amplitude_limit'] for r in gather_records} == {GATHER_CLIP}
    # Recheck every source array after export, so image production is auditable.
    for path, expected in sources.items():
        assert digest(ROOT / path) == expected, path
    manifest = dict(status='passed', dpi=DPI, images=len(records), source_arrays=len(sources),
                    sources_unchanged=True, sources=sources, figures=records,
                    display_time_stride=4, full_shape=[501, 20000],
                    unified_clip=GATHER_CLIP, color_scale_mode=SCALE_MODE,
                    unified_clip_images=len(gather_records))
    (OUT / 'HD_export_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (OUT / '高清实验图_使用说明.md').write_text('''# 高清实验对比图

本次导出194张300 dpi PNG，均直接保存在本目录，以`HD_`开头，由已保存的实验数组重新绘制。

优先查看`HD_test_{炮名}_input_output_removed_comparison.png`：10个测试炮集各一张五行三列对比图，4500×5100像素。

| 行 | 第1列 | 第2列 | 第3列 |
| --- | --- | --- | --- |
| 1 | 相同noisy输入 | clean干净参考 | 当时实际加入的随机噪声true_noise |
| 2 | 相同noisy输入 | CNN输出 | noisy−CNN输出 |
| 3 | 相同noisy输入 | 5–60 Hz输出 | noisy−5–60 Hz输出 |
| 4 | 相同noisy输入 | 5–100 Hz输出 | noisy−5–100 Hz输出 |
| 5 | 相同noisy输入 | 2–100 Hz输出 | noisy−2–100 Hz输出 |

测试炮为D17_30—D17_34、D17r_30—D17r_34，共10炮。全部15个面板共用固定clip=±CLIP_VALUE；5次noisy完全相同。第1行验证noisy=float32(clean+true_noise)；float32相加有舍入，因此noisy−clean与保存的true_noise可能存在微小舍入差异。第2—5行第三列是去除成分，可能包含有效信号，不称为纯噪声，也不是输出中仍残留的误差。

旧文件名`HD_test_{炮名}_bandpass_comparison.png`、`..._bandpass_comparison_visible.png`、`..._six_types_comparison.png`保留为新五行三列图的相同副本（30张），避免继续看到旧布局。验证集20张组合图维持六面板布局。

单独图共110张，均3000×2400像素：每炮原01—08号图保留，新增09_true_noise、10_wide_bandpass_removed、11_low_bandpass_removed。包括此前10炮×6类型的60张独立图，以及新增频带输出和各去除成分。

20张单道对比图、4张SNR/频响汇总图保留。194张合计：10张新主图+30张兼容副本+20张验证组合图+110张独立图+20张单道图+4张汇总图。

所有炮集显示完整501道和约0—2秒；每4个时间采样显示1个，数据及指标仍使用全部20000点。全部170张炮集色彩图使用相同seismic红蓝色标，不做逐图/逐道增益。
所有当前及后续图片均不显示saturated samples、clipped %或饱和采样点百分比，统计只保存于核验文件。
20张单道折线图展示完整波形，4张SNR/频响统计图使用相应物理坐标，不属于炮集振幅色彩图，无颜色clip参数。
去除成分可能包含被误删信号，不能视作纯噪声；它与“输出−干净参考”的重建误差含义不同。

数组路径、SHA-256、图片尺寸、色标及截断点数见`HD_export_manifest.json`。导出前后已核对所有读取数组的指纹。
复现：在项目目录使用seismic-ai环境运行`python src/export_experiment_figures_hd.py`。
本次为助手按用户要求导出，不表示用户已经亲自复现或审阅图件。
'''.replace('CLIP_VALUE', f'{GATHER_CLIP:g}'), encoding='utf-8')
    print(f'COMPLETE: {len(records)} images; {len(sources)} source arrays unchanged; {OUT}', flush=True)


if __name__ == '__main__':
    main()
