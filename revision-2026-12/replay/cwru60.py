"""Training-only 60 dB pilot. Input directory holds 40 CWRU numbered MAT files."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
from scipy.signal import stft
from sklearn.metrics import f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'source/papers/dsge-spectral/experiments'))
import run_cwru as cw
import rev2_experiments as r
from h2_equal_budget import spectral_statistics_extended

def frame_features(frames):
    _,_,Z=stft(frames,fs=cw.FS,nperseg=256,noverlap=128,return_onesided=False,boundary=None,padded=False)
    P=np.log(abs(Z[:,1:,0])**2+1e-12)
    return spectral_statistics_extended(P-P.mean(1,keepdims=True))

def main(folder,output):
    cw._CWRU=Path(folder)
    seeds=np.random.SeedSequence(20261205).spawn(6)
    subset,estimate,check_est,check,test_draw,train_draw=map(np.random.default_rng,seeds)
    frames=[];labels=[];groups=[];noise_sd=[];test=[];training=[];hashes={}
    for n,(_,c) in sorted(cw.FILE_MAP.items()):
        sig=cw._load_de(n)
        hashes[n]=hashlib.sha256((cw._CWRU/f'{n}.mat').read_bytes()).hexdigest()
        starts=np.arange(0,1+(len(sig)-256)//128-11,14)
        keep=(starts[:,None]+np.arange(12)).ravel()
        def windows(s):
            return np.lib.stride_tricks.sliding_window_view(s,256)[keep*128]
        sd=.001*np.sqrt(np.mean(sig**2))
        frames.append(windows(sig));noise_sd.extend([sd]*len(keep))
        labels.extend([c]*len(keep));offset=groups[-1]+1 if groups else 0
        groups.extend(np.repeat(offset+np.arange(len(starts)),12))
        for rng,out in [(test_draw,test),(train_draw,training)]:
            out.append(frame_features(windows(sig+sd*rng.standard_normal(len(sig)))))
    X=np.concatenate(frames);y=np.array(labels);g=np.array(groups);sd=np.array(noise_sd)
    S=np.vstack([frame_features(x) for x in np.array_split(X,40)])
    tr,te=r.grouped_split(len(y),groups=g,test_size=.3,random_state=r.SEED)
    assert not set(g[tr])&set(g[te])
    m=r.Metric(S[tr],y[tr]);zt=m.z(S[tr]);zn=m.z(np.vstack(test)[te])
    def evaluate(metric,train):
        head=r.Head(r._log(metric.d2_from_z(train)),y[tr])
        return float(f1_score(y[te],head.predict(r._log(metric.d2_from_z(zn))),average='macro'))
    def draws(ids,rng):
        return np.stack([m.z(frame_features(X[ids]+sd[ids,None]*rng.standard_normal(X[ids].shape))) for _ in range(50)])
    train_ids=subset.choice(tr,500,replace=False);test_ids=subset.choice(te,500,replace=False)
    d=draws(train_ids,estimate);d-=d.mean(0)
    U=np.einsum('mni,mnj->ij',d,d)/(49*500)
    corrected=r._MetricZ(zt,y[tr]);corrected.Finvs=[np.linalg.inv(np.linalg.inv(A)+U) for A in corrected.Finvs]
    floor=r._MetricZ(zt,y[tr],ridge=max(.01,np.trace(U)/U.shape[0]))
    noisytrain=m.z(np.vstack(training)[tr])
    expected=draws(test_ids,check_est);actual=draws(test_ids,check)
    mu=m.mus[0];A=m.Finvs[0]
    def q(v):return np.einsum('...i,ij,...j->...',v-mu,A,v-mu)
    base=q(m.z(S[test_ids]))
    observed=(q(actual).mean(0)-base).sum()
    centered=expected-expected.mean(0)
    trace=np.einsum('mni,ij,mnj->',centered,A,centered)/49
    aware=(q(expected.mean(0))-base).sum()+trace
    res=dict(seed=20261205,n_train=len(tr),n_test=len(te),n_groups=len(set(g)),file_sha256=hashes,
             train_budget_rows=train_ids.tolist(),test_check_rows=test_ids.tolist(),clean=evaluate(m,zt),
             full_cov=evaluate(corrected,zt),isotropic=evaluate(floor,zt),matched=evaluate(r._MetricZ(noisytrain,y[tr]),noisytrain),
             class0_trace_ratio=observed/trace,class0_shift_ratio=observed/aware)
    Path(output).write_text(json.dumps(res,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
