"""Independently recompute all full-gather metrics and filter outputs, read only."""
import json, math, csv
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from compare_full_gather_suite import digest
from compare_bandpass_sensitivity import ROOT, OUT, METHODS, BANDS
from compare_test_bandpass import CHECKPOINT_SHA256
from train_formal import BEST_CHECKPOINT, SHAPE, DTYPE, SEED
from shot_display import GATHER_CLIP, clipping_metadata

def main():
    assert digest(BEST_CHECKPOINT)==CHECKPOINT_SHA256
    records=[]; counts=0
    for split, ids in [('validation', range(25,30)), ('test',range(30,35))]:
        totals={k:[0.,0.,0] for k in METHODS}
        for num in ids:
            for prefix in ('D17','D17r'):
                g=f'{prefix}_{num}';folder=OUT/split/g
                meta=json.loads((folder/'manifest.json').read_text())
                assert meta['status']=='complete' and digest(meta['source'])==meta['source_sha256']
                a={}
                for k,info in meta['files'].items():
                    p=ROOT/info['path'];assert digest(p)==info['sha256']
                    a[k]=np.load(p,mmap_mode='r');assert a[k].shape==SHAPE and a[k].dtype==np.float32
                    assert np.isfinite(a[k]).all()
                assert np.array_equal(a['clean'],np.memmap(meta['source'],dtype=DTYPE,mode='r',shape=SHAPE))
                if 'display_amplitude_limit' in meta:
                    assert meta['display_amplitude_limit'] == GATHER_CLIP
                    for key, value in clipping_metadata(a).items():
                        assert meta[key] == value, (g, key)
                z=np.random.default_rng(SEED+(30000 if prefix=='D17r' else 20000)+num).normal(0,1,SHAPE).astype(np.float32)
                scale=np.sqrt(np.mean(a['clean'].astype(np.float64)**2,axis=1)/(np.mean(z.astype(np.float64)**2,axis=1)*100))
                expected=(a['clean']+(z*scale[:,None]).astype(np.float32)).astype(np.float32)
                assert np.array_equal(expected,a['noisy_input']);del z,expected
                for low,high in BANDS:
                    sos=butter(4,[low,high],btype='bandpass',fs=10000,output='sos')
                    check=sosfiltfilt(sos,a['noisy_input'].astype(np.float64),axis=1).astype(np.float32)
                    assert np.array_equal(check,a[f'{low}-{high}Hz_bandpass'])
                rows={r['method']:r for r in meta['metrics']}
                x=a['clean'].astype(np.float64);power=float(np.sum(x*x))
                for key in METHODS:
                    err=a[key].astype(np.float64)-x;sse=float(np.sum(err*err))
                    snr=10*math.log10(power/sse);mse=sse/x.size
                    assert math.isclose(mse,rows[key]['mse'],rel_tol=1e-12)
                    assert math.isclose(snr,rows[key]['snr_db'],abs_tol=1e-10)
                    totals[key][0]+=power;totals[key][1]+=sse;totals[key][2]+=x.size
                    assert np.count_nonzero(np.abs(a[key])>meta['shared_max_abs'])==0
                if split=='test':
                    with (ROOT/'results/full_gather_comparison/test'/g/'metrics.csv').open() as f:old={r['method']:r for r in csv.DictReader(f)}
                    for k in ['noisy_input','frozen_CNN_overlap','5-60Hz_bandpass']:
                        assert float(old[k]['mse'])==rows[k]['mse']
                counts+=1;print('PASS',split,g,flush=True)
        with (OUT/split/'metrics_summary.csv').open() as f:summary={r['method']:r for r in csv.DictReader(f)}
        for k,(sig,sse,n) in totals.items():
            assert n==100200000
            assert math.isclose(sse/n,float(summary[k]['mse']),rel_tol=1e-12)
            assert math.isclose(10*math.log10(sig/sse),float(summary[k]['snr_db']),abs_tol=1e-10)
    assert counts==20 and digest(BEST_CHECKPOINT)==CHECKPOINT_SHA256
    result={'status':'passed','gathers_checked':counts,'arrays_checked':120,'filter_outputs_recomputed':60,'main_test_unchanged':True,'checkpoint_unchanged':True,'shared_noisy_inputs_verified':True}
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':main()
