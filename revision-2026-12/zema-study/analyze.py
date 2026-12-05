"""Run on a Zenodo HDF5 path, or --binary against the two extracted X-axis slices."""
import argparse, json, csv, hashlib
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def descriptors(x):
    z=x-x.mean(axis=-1,keepdims=True)
    z=z/np.maximum(z.std(axis=-1,keepdims=True),1e-12)
    q05,q25,q75,q95=np.quantile(z,[.05,.25,.75,.95],axis=-1)
    lo,hi=z.min(-1),z.max(-1)
    return np.stack([(z**3).mean(-1),(z**4).mean(-1)-3,lo,hi,q05,q95,q75-q25,
                     np.abs(np.diff(z)).mean(-1),((z[...,1:]>0)!=(z[...,:-1]>0)).mean(-1),
                     (z[...,1:]*z[...,:-1]).mean(-1),hi-lo],axis=-1)

def distances(x,means,precision):
    d=x[:,None,:]-means
    return np.einsum('nci,cij,ncj->nc',d,precision,d)

def load(args):
    keys=['value','uncertainty']
    if args.binary:
        return [np.fromfile(Path(args.input)/(k+'.bin'),'<f8').reshape(1000,4766).T for k in keys]
    import h5py
    with h5py.File(args.input) as h:
        g=h['PTB_SUU/BMA_280/Acceleration']
        return [g[k][0,:,:].T for k in ['qudt:value','qudt:standardUncertainty']]

def run(args):
    x,u=load(args)
    assert x.shape==u.shape==(4766,1000)
    hashes=[hashlib.sha256(np.ascontiguousarray(a.T).tobytes()).hexdigest() for a in [x,u]]
    n=len(x); q=n//4
    valid=np.isfinite(x).all(1)&np.isfinite(u).all(1)&(u>=0).all(1)&(np.nanstd(x,axis=1)>0)
    stages=[np.arange(q),np.arange(n-q,n)]
    blocks=[np.array_split(idx,4) for idx in stages]
    label=(np.arange(n)>=n-q).astype(int)
    feats=np.full((n,11),np.nan)
    for ids in np.array_split(np.flatnonzero(valid),20):feats[ids]=descriptors(x[ids])
    rows=[]; percycle=[]
    rng=np.random.default_rng(20261205)
    for k in range(4):
        testparts=[b[k][valid[b[k]]] for b in blocks]
        test=np.concatenate(testparts)
        train=np.concatenate([idx[valid[idx]&((idx<bl[k][0]-10)|(idx>bl[k][-1]+10))] for idx,bl in zip(stages,blocks)])
        scale=StandardScaler().fit(feats[train]); tr=scale.transform(feats[train])
        groups=[tr[label[train]==c] for c in (0,1)]
        means=np.array([g.mean(0) for g in groups])
        cov=np.array([np.cov(g.T)+.01*np.eye(11) for g in groups])
        A=np.linalg.inv(cov)
        head=LogisticRegression(max_iter=2000).fit(np.log(distances(tr,means,A)+1e-9),label[train])
        def score(z):return head.decision_function(np.log(distances(z,means,A)+1e-9))
        z=scale.transform(feats[test]); logits=score(z)
        gauss=(distances(z,means,A)+np.linalg.slogdet(cov)[1]-2*np.log([len(g)/len(tr) for g in groups])).argmin(1)
        rows.extend(zip(test,[k]*len(test),label[test],(logits>0).astype(int),gauss,logits))
        sample=np.concatenate([p[np.linspace(0,len(p)-1,24).round().astype(int)] for p in testparts])
        for i in sample:
            baseline=scale.transform(feats[[i]])
            initial=score(baseline)[0]
            for scenario in ['independent','ar09','shared']:
                noise=rng.normal(size=(128,1 if scenario=='shared' else x.shape[1]))
                if scenario=='ar09':
                    noise[:,1:]*=np.sqrt(1-.9**2)
                    noise=lfilter([1],[1,-.9],noise,axis=1)
                perturbed=scale.transform(descriptors(x[i]+u[i]*noise))
                pred=score(perturbed)>0
                # Predict mean change in the target-class score using the first half.
                c=label[i]; delta=perturbed[:64]-baseline
                m=delta.mean(0); U=np.cov(delta.T)
                trace=np.trace(A[c]@U); v=baseline[0]-means[c]
                expected=2*v@A[c]@m+m@A[c]@m+(1-1/64)*trace
                measured=(distances(perturbed[64:],means,A)[:,c]-distances(baseline,means,A)[0,c]).mean()
                percycle.append([i,k,c,scenario,float(initial),int(pred.sum()),int((pred!=(initial>0)).sum()),expected,measured,trace])
    import pandas as pd
    out=Path(args.out);out.mkdir(exist_ok=True)
    a=pd.DataFrame(rows,columns='cycle fold stage db gaussian logit'.split())
    b=pd.DataFrame(percycle,columns='cycle fold stage scenario logit positive flips expected_shift check_shift trace_only'.split())
    a.to_csv(out/'predictions.csv',index=False);b.to_csv(out/'sensitivity.csv',index=False)
    summary={'shape':x.shape,'sha256':hashes,'invalid_total':int((~valid).sum()),'uncertainty_quantiles':np.nanquantile(u,[0,.25,.5,.75,1]).tolist(),
             'stages':a.stage.value_counts().to_dict(),'macro_f1':{name:f1_score(a.stage,a[name],average='macro') for name in ['db','gaussian']},
             'fold_f1':[f1_score(d.stage,d.db,average='macro') for _,d in a.groupby('fold')],
             'confusion_db':confusion_matrix(a.stage,a.db).tolist(),'sensitivity':{}}
    for name,d in b.groupby('scenario'):
        cut=d.logit.abs().quantile(.25); low=d.logit.abs()<=cut
        c=d.stage.values;p=d.positive.values;tp=p[c==1].sum();fp=p[c==0].sum();fn=128*sum(c==1)-tp;tn=128*sum(c==0)-fp
        summary['sensitivity'][name]={'n_cycles':len(d),'flip_rate':d.flips.sum()/(128*len(d)),'low_margin':d[low].flips.mean()/128,'other_margin':d[~low].flips.mean()/128,
          'sample_nominal_f1':f1_score(c,d.logit>0,average='macro'),'pooled_draw_f1':tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn),
          'mean_score_shift':d[['expected_shift','check_shift','trace_only']].mean().to_dict()}
    (out/'results.json').write_text(json.dumps(summary,indent=2,default=float))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--binary',action='store_true');p.add_argument('--out',default='results');run(p.parse_args())
