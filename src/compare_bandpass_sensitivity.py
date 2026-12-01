"""Fixed three-band supplementary comparison; no fitting or parameter selection."""
import csv
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from compare_full_gather_suite import digest, save_json, save_csv, metric_row, squared_sum, error_sum
from compare_test_bandpass import CHECKPOINT_SHA256
from train_formal import BEST_CHECKPOINT, SEED, SHAPE, DTYPE, paths_for, VAL_IDS, TEST_IDS
from model import ResidualDenoiser1D
from full_gather_inference import predict_full_gather

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/bandpass_sensitivity'
BANDS = ((5, 60), (5, 100), (2, 100))
METHODS = ('noisy_input', 'frozen_CNN_overlap', '5-60Hz_bandpass', '5-100Hz_bandpass', '2-100Hz_bandpass')





def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(2)
    assert digest(BEST_CHECKPOINT)==CHECKPOINT_SHA256
    ck=torch.load(BEST_CHECKPOINT,map_location='cpu',weights_only=True)
    assert ck['epoch']==15 and ck['config']['learning_rate']==.001
    model=ResidualDenoiser1D().eval(); model.load_state_dict(ck['model_state_dict'])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'complete.json').unlink(missing_ok=True)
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
            assert digest(source)==original_hash
            save_json(manifest_path,{'status':'complete','split':split,'gather':gather,'source':str(source),
                'source_sha256':original_hash,'checkpoint_sha256':CHECKPOINT_SHA256,'files':files,'metrics':rows,
                'output_mode':'numerical'})
            all_rows.extend(rows)
            print('DONE',gather,'; '.join(f"{r['method']}={r['snr_db']:.6f}" for r in rows),f'{time.perf_counter()-start:.1f}s',flush=True)
            del arrays
        summary=[]; inp=sum(r['error_square_sum'] for r in all_rows if r['method']=='noisy_input')
        for key in METHODS:
            selected=[r for r in all_rows if r['method']==key]
            summary.append(metric_row(split,'ALL_FULL_GATHERS',key,sum(r['points'] for r in selected),
                sum(r['signal_square_sum'] for r in selected),sum(r['error_square_sum'] for r in selected),inp))
        save_csv(OUT/split/'metrics_by_gather.csv',all_rows); save_csv(OUT/split/'metrics_summary.csv',summary)
        summaries.extend(summary)
    save_csv(OUT/'metrics_summary.csv',summaries)
    assert digest(BEST_CHECKPOINT)==CHECKPOINT_SHA256
    save_json(OUT/'complete.json',{'status':'complete','gathers':20,'methods':5,'points_per_split_method':100200000,
        'checkpoint_sha256':CHECKPOINT_SHA256,'metrics':summaries})
    print('COMPLETE',OUT,flush=True)

if __name__=='__main__': main()
