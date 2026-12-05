"""Rebuild HAR and select both methods' regularizers within subject-grouped folds."""
from pathlib import Path
import json,sys
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'source/papers/dsge-spectral/experiments'))
import rev2_experiments as r
import run_har
RIDGES=[.001,.01,.1,1.,10.]
SHRINK=[.001,.01,.05,.1,.5,.9]

def candidates(S,y,tr,te):
    """Project once per class. In this basis regularization changes eigenvalues only."""
    scale=StandardScaler().fit(S[tr])
    Z=scale.transform(S[tr]);T=scale.transform(S[te]);classes=np.unique(y[tr])
    spectra=[];priors=[]
    for c in classes:
        X=Z[y[tr]==c];mu=X.mean(0);eig,V=np.linalg.eigh(np.cov(X.T))
        spectra.append((eig,((Z-mu)@V)**2,((T-mu)@V)**2));priors.append(len(X)/len(Z))
    scores={}
    for is_shrink,grid in [(False,RIDGES),(True,SHRINK)]:
        for k in grid:
            training=[];testing=[];offset=[]
            for eig,train_sq,test_sq in spectra:
                ev=(1-k)*eig+k if is_shrink else eig+k
                training.append(train_sq@(1/ev));testing.append(test_sq@(1/ev));offset.append(np.log(ev).sum())
            D=np.array(testing).T
            gaussian=classes[np.argmin(D+offset-2*np.log(priors),axis=1)]
            scores['shrink' if is_shrink else 'ridge',k]=r._f1(y[te],gaussian)
            if not is_shrink:
                head=r.Head(r._log(np.array(training).T),y[tr])
                scores['db',k]=r._f1(y[te],head.predict(r._log(D)))
    return scores

def main(folder,output):
    run_har._HAR=Path(folder)
    S,y,g=run_har.build_har();out={}
    for n in [100,200,400,800]:
        rng=np.random.default_rng(r.SEED+n);rows=[]
        for i in range(5):
            tr,te=r.grouped_split(len(g),groups=g,test_size=.3,random_state=r.SEED+i)
            parts=[tr[y[tr]==c] for c in np.unique(y)]
            tr=np.concatenate([rng.choice(p,n,replace=False) if len(p)>n else p for p in parts])
            assert not set(g[tr])&set(g[te])
            inner=[];held=[]
            for a,b in GroupKFold(3).split(S[tr],y[tr],g[tr]):
                inner.append(candidates(S,y,tr[a],tr[b]))
                held.append(np.unique(g[tr[b]]).tolist())
            outer=candidates(S,y,tr,te)
            row=dict(split=i,outer_test_subjects=np.unique(g[te]).tolist(),inner_held_subjects=held,train_rows=tr.tolist(),
                     fixed_db=outer['db',.01],fixed_gauss=outer['shrink',.05])
            for name,grid in [('db',RIDGES),('ridge',RIDGES),('shrink',SHRINK)]:
                means=[np.mean([fold[name,k] for fold in inner]) for k in grid]
                k=grid[np.argmax(means)]
                row[name]=dict(grid=grid,inner_means=means,selected=k,outer=outer[name,k])
            rows.append(row)
        means={k:np.mean([v[k] if k.startswith('fixed') else v[k]['outer'] for v in rows]) for k in ['fixed_db','fixed_gauss','db','ridge','shrink']}
        out[n]=dict(means=means,splits=rows);Path(output).write_text(json.dumps(out,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
