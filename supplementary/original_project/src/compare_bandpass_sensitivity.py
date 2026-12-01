"""Fixed three-band supplementary comparison; no fitting or parameter selection."""
import csv
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_full_gather_suite import digest, save_json, save_csv, metric_row, squared_sum, error_sum
from compare_test_bandpass import CHECKPOINT_SHA256
from train_formal import BEST_CHECKPOINT, SEED, SHAPE, DTYPE, paths_for, VAL_IDS, TEST_IDS
from model import ResidualDenoiser1D
from plot_full_gather_comparison import predict_full_gather
from shot_display import GATHER_CLIP, clipping_metadata, validate_figure_display
from gather_decomposition import components, comparison_figure, load_true_noise, PANEL_ORDER

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/bandpass_sensitivity'
BANDS = ((5, 60), (5, 100), (2, 100))
METHODS = ('noisy_input', 'frozen_CNN_overlap', '5-60Hz_bandpass', '5-100Hz_bandpass', '2-100Hz_bandpass')
LABELS = ('Noisy input', 'Frozen CNN', '5-60 Hz', '5-100 Hz', '2-100 Hz')

def plot_gather(folder, split, gather, arrays, rows, *, draw_trace=True):
    panels = [('Clean reference', arrays['clean'])] + [(label, arrays[key]) for key, label in zip(METHODS, LABELS)]
    limit = GATHER_CLIP
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.85, bottom=.10, top=.92, hspace=.24, wspace=.16)
    stats = {r['method']: r for r in rows}
    for i, (ax, (name, a)) in enumerate(zip(axes.ravel(), panels)):
        im = ax.imshow(a[:, ::4].T, cmap='seismic', vmin=-limit, vmax=limit,
                       extent=[1, 501, 1.9999, 0], aspect='auto', interpolation='nearest')
        value = '' if i == 0 else f"; SNR {stats[METHODS[i-1]]['snr_db']:.3f} dB"
        ax.set_title(f'{i+1}. {name}{value}\nclip: +/-{limit:g}', fontsize=11)
        ax.set_ylabel('Record time (s)')
        if i >= 4: ax.set_xlabel('Trace number (1-based)')
    colorbar = fig.colorbar(im, cax=fig.add_axes((.885,.20,.018,.57)), extend='both')
    colorbar.set_label('Amplitude (source-data units)', fontsize=9, labelpad=5)
    colorbar.ax.tick_params(labelsize=8)
    fig.suptitle(f'{split.capitalize()} / {gather}: fixed bandpass sensitivity', fontsize=16)
    fig.text(.07,.025,'Same noisy input; per-trace 20 dB; frozen CNN; full-trace forward-backward filters.\n'
             f'All gathers/methods: fixed clip +/-{limit:g}; no per-panel gain. Every 4th sample displayed; ALL samples scored.',fontsize=9)
    validate_figure_display(fig)
    if split == 'test':
        plt.close(fig)
        data = components(arrays, load_true_noise(gather))
        fig, _ = comparison_figure(gather, data, rows)
        fig.savefig(folder/'input_output_removed.png', dpi=300)
    fig.savefig(folder/'six_panel.png', dpi=300); plt.close(fig)
    if not draw_trace:
        return limit
    # Fixed middle trace, chosen without examining results. Full record, common units.
    t=np.arange(SHAPE[1])/10000
    fig, axes=plt.subplots(2,1,figsize=(12,6),sharex=True)
    for name,a in panels: axes[0].plot(t,a[250],label=name,linewidth=.8)
    for key,label in zip(METHODS,LABELS): axes[1].plot(t, arrays[key][250]-arrays['clean'][250],label=label,linewidth=.6)
    axes[0].set_ylabel('Amplitude'); axes[1].set_ylabel('Output - clean'); axes[1].set_xlabel('Record time (s)')
    axes[0].legend(ncol=3,fontsize=8); axes[1].legend(ncol=3,fontsize=8)
    fig.suptitle(f'{split}/{gather}: fixed trace index 250; full record')
    fig.tight_layout(); fig.savefig(folder/'trace_comparison.png',dpi=160); plt.close(fig)
    return limit

def plot_summary(split, rows):
    gathers=list(dict.fromkeys(r['gather'] for r in rows))
    fig,ax=plt.subplots(figsize=(12,5))
    for method,label in zip(METHODS,LABELS):
        ax.plot(gathers,[next(r['snr_db'] for r in rows if r['gather']==g and r['method']==method) for g in gathers],'o-',label=label)
    ax.set_ylabel('Full-gather SNR (dB)'); ax.tick_params(axis='x',rotation=30); ax.grid(alpha=.2)
    ax.legend(ncol=5,fontsize=9); ax.set_title(f'{split.capitalize()}: 10 complete gathers; all samples scored')
    fig.tight_layout(); fig.savefig(OUT/split/'summary.png',dpi=180); plt.close(fig)

def redraw_saved_gathers():
    """Update display assets only, verifying arrays and metric CSVs unchanged."""
    csv_paths = sorted(OUT.rglob('*.csv'))
    csv_hashes = {p: digest(p) for p in csv_paths}
    count = 0
    for split in ('validation', 'test'):
        paths = sorted((OUT / split).glob('*/manifest.json'))
        assert len(paths) == 10
        for path in paths:
            meta = json.loads(path.read_text())
            assert meta['status'] == 'complete'
            arrays = {}
            for key, info in meta['files'].items():
                source = ROOT / info['path']
                assert digest(source) == info['sha256'], source
                arrays[key] = np.load(source, mmap_mode='r', allow_pickle=False)
            plot_gather(path.parent, split, meta['gather'], arrays, meta['metrics'], draw_trace=False)
            meta.update(clipping_metadata(arrays))
            if split == 'test':
                meta.update(panel_order=PANEL_ORDER, panel_layout=[5, 3])
            save_json(path, meta)
            for info in meta['files'].values():
                assert digest(ROOT / info['path']) == info['sha256']
            count += 1
            print('REDRAW', split, meta['gather'], 'clip', GATHER_CLIP, flush=True)
    assert all(digest(p) == value for p, value in csv_hashes.items())
    save_json(OUT / 'display_verification.json', {
        'status': 'passed', 'gathers_checked': count, 'arrays_checked': count * 6,
        'display_amplitude_limit': GATHER_CLIP, 'arrays_unchanged': True,
        'metric_csvs_unchanged': True, 'metric_csvs_checked': len(csv_hashes),
        'selection_reference': 'Validation D17_25 and D17r_25; visual display only',
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--redraw-only', action='store_true',
                        help='Redraw saved gathers with the common display clip; no inference or metric writes.')
    if parser.parse_args().redraw_only:
        redraw_saved_gathers()
        return
    torch.set_num_threads(2)
    assert digest(BEST_CHECKPOINT)==CHECKPOINT_SHA256
    ck=torch.load(BEST_CHECKPOINT,map_location='cpu',weights_only=True)
    assert ck['epoch']==15 and ck['config']['learning_rate']==.001
    model=ResidualDenoiser1D().eval(); model.load_state_dict(ck['model_state_dict'])
    OUT.mkdir(parents=True,exist_ok=True)
    save_json(OUT/'protocol.json',{'bands_hz':BANDS,'filter_design_N':4,'realized_bandpass_order':8,
        'application':'sosfiltfilt, complete 20000-sample traces','sample_rate_hz':10000,
        'checkpoint_sha256':CHECKPOINT_SHA256,'splits':{'validation':list(VAL_IDS),'test':list(TEST_IDS)},
        'purpose':'Post-hoc supplementary sensitivity analysis. No parameter selection, training, or replacement of the original window test.',
        'noise':'Same existing full-gather protocol and seeds; per-trace 20 dB; zero-power traces get zero noise.'})
    summaries=[]
    for split,ids in [('validation',VAL_IDS),('test',TEST_IDS)]:
        all_rows=[]
        for source in paths_for(ids):
            start=time.perf_counter(); gather=source.parent.name.removeprefix('forward_output_').removesuffix('_model')
            folder=OUT/split/gather; folder.mkdir(parents=True,exist_ok=True)
            manifest_path=folder/'manifest.json'
            if manifest_path.exists():
                meta=json.loads(manifest_path.read_text())
                if meta['status']=='complete':
                    assert meta['source_sha256']==digest(source)
                    assert meta['checkpoint_sha256']==CHECKPOINT_SHA256
                    for info in meta['files'].values(): assert digest(ROOT/info['path'])==info['sha256']
                    all_rows.extend(meta['metrics']); print('REUSE',split,gather,flush=True); continue
            print('START',split,gather,flush=True)
            original_hash=digest(source); files={}; arrays={}
            old=ROOT/'results/full_gather_comparison/test'/gather
            if split=='test':
                oldmeta=json.loads((old/'manifest.json').read_text())
                assert oldmeta['checkpoint_sha256']==CHECKPOINT_SHA256 and oldmeta['source_sha256']==original_hash
                for key,oldkey in [('clean','clean'),('noisy_input','noisy'),('frozen_CNN_overlap','cnn_output'),('5-60Hz_bandpass','bandpass_output')]:
                    info=oldmeta['files'][oldkey]; path=old/info['path']
                    assert digest(path)==info['sha256']
                    arrays[key]=np.load(path,mmap_mode='r',allow_pickle=False)
                    files[key]={'path':str(path.relative_to(ROOT)),'sha256':info['sha256'],'reused':True}
            else:
                clean=np.array(np.memmap(source,dtype=DTYPE,mode='r',shape=SHAPE))
                prefix,num=gather.rsplit('_',1); seed=SEED+(30000 if prefix=='D17r' else 20000)+int(num)
                z=np.random.default_rng(seed).normal(0,1,SHAPE).astype(np.float32)
                scale=np.sqrt(np.mean(clean.astype(np.float64)**2,axis=1)/(np.mean(z.astype(np.float64)**2,axis=1)*100))
                noisy=(clean+(z*scale[:,None]).astype(np.float32)).astype(np.float32); del z
                arrays={'clean':clean,'noisy_input':noisy,'frozen_CNN_overlap':(noisy-predict_full_gather(model,noisy)).astype(np.float32)}
            for low,high in BANDS:
                key=f'{low}-{high}Hz_bandpass'
                if key not in arrays:
                    sos=butter(4,[low,high],btype='bandpass',fs=10000,output='sos')
                    arrays[key]=sosfiltfilt(sos,arrays['noisy_input'].astype(np.float64),axis=1).astype(np.float32)
            assert np.array_equal(arrays['clean'],np.memmap(source,dtype=DTYPE,mode='r',shape=SHAPE))
            for key,a in arrays.items():
                assert a.shape==SHAPE and a.dtype==np.float32 and np.isfinite(a).all()
                if key not in files:
                    path=folder/f'{key}.npy'; np.save(path,a,allow_pickle=False)
                    files[key]={'path':str(path.relative_to(ROOT)),'sha256':digest(path),'reused':False}
            sig=squared_sum(arrays['clean']); inp=error_sum(arrays['clean'],arrays['noisy_input'])
            rows=[metric_row(split,gather,k,arrays['clean'].size,sig,error_sum(arrays['clean'],arrays[k]),inp) for k in METHODS]
            assert abs(rows[0]['snr_db']-20)<1e-4
            save_csv(folder/'metrics.csv',rows)
            limit=plot_gather(folder,split,gather,arrays,rows)
            assert digest(source)==original_hash
            save_json(manifest_path,{'status':'complete','split':split,'gather':gather,'source':str(source),
                'source_sha256':original_hash,'checkpoint_sha256':CHECKPOINT_SHA256,'files':files,'metrics':rows,
                'panel_order':PANEL_ORDER if split == 'test' else ['clean',*METHODS],
                'panel_layout':[5, 3] if split == 'test' else [3, 2],
                'shared_max_abs':max(float(np.max(np.abs(a))) for a in arrays.values()),
                **clipping_metadata(arrays)})
            all_rows.extend(rows)
            print('DONE',gather,'; '.join(f"{r['method']}={r['snr_db']:.6f}" for r in rows),f'{time.perf_counter()-start:.1f}s',flush=True)
            del arrays
        summary=[]; inp=sum(r['error_square_sum'] for r in all_rows if r['method']=='noisy_input')
        for key in METHODS:
            selected=[r for r in all_rows if r['method']==key]
            summary.append(metric_row(split,'ALL_FULL_GATHERS',key,sum(r['points'] for r in selected),
                sum(r['signal_square_sum'] for r in selected),sum(r['error_square_sum'] for r in selected),inp))
        save_csv(OUT/split/'metrics_by_gather.csv',all_rows); save_csv(OUT/split/'metrics_summary.csv',summary)
        plot_summary(split,all_rows); summaries.extend(summary)
    save_csv(OUT/'metrics_summary.csv',summaries)
    assert digest(BEST_CHECKPOINT)==CHECKPOINT_SHA256
    save_json(OUT/'complete.json',{'status':'complete','gathers':20,'methods':5,'points_per_split_method':100200000,
        'checkpoint_sha256':CHECKPOINT_SHA256,'metrics':summaries})
    print('COMPLETE',OUT,flush=True)

if __name__=='__main__': main()
