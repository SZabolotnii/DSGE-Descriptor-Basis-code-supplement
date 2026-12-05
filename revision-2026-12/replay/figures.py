"""Create all three article figures from archived numerical outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
root=Path(__file__).resolve().parents[1]
data=root/'source/papers/dsge-spectral/results'
out=root/'article/figures'
out.mkdir(parents=True,exist_ok=True)
def read(path):return json.loads((data/path).read_text())
def save(fig,name):
    fig.tight_layout()
    fig.savefig(out/(name+'.pdf'))
    plt.close(fig)
rows=read('stats_basis/theory_refine.json')['experiment_B_HAR']['n_c_sweep']
fig,ax=plt.subplots(figsize=(6.4,2.9))
x=np.arange(len(rows))
for key,label,marker in [('c2_f1','DB-MSED','o'),('lr_f1','LR','s'),('qda_f1','QDA','^')]:
    ax.plot(x,[np.nan if r[key] is None else r[key] for r in rows],marker=marker,label=label)
ax.set(xticks=x,xticklabels=[r['n_c'] for r in rows],xlabel='Training windows per class (HAR)',ylabel='Macro-F1')
ax.legend(frameon=False);save(fig,'fig_nc_crossover')
rows=[read('stats_basis/cv_'+k+'.json')['mean'] for k in ['rf_2g','rf_5g','cwru','har']]
fig,ax=plt.subplots(figsize=(7.2,3.1));x=np.arange(4)
for i,(k,l) in enumerate([('LR','LR'),('QDA','QDA'),('Ghosh_GAM','GAM'),('C2','DB-MSED'),('C1','cw')]):
    ax.bar(x+(i-2)*.16,[r[k] for r in rows],width=.16,label=l)
ax.set(xticks=x,xticklabels=['DroneRF 2G','DroneRF 5G','CWRU-10','UCI HAR'],ylim=(0,1),ylabel='Macro-F1');ax.legend(ncol=5,frameon=False)
save(fig,'fig_cross_domain')
rows=list(read('ghosh18/results.json')['rows'].values())
x=np.array([r['log2_nc_d'] for r in rows]); y=np.array([r['LMD']-r['C2'] for r in rows])
fig,ax=plt.subplots(figsize=(7,2.9))
for mask,marker,lab in [(x<0,'^','HDLSS'),(x>=0,'o','Other')]:
    ax.scatter(x[mask],y[mask],marker=marker,label=lab)
ax.axhline(0,color='.6',lw=.7);ax.legend(frameon=False);ax.set(xlabel='Sample richness, log₂(nc/d)',ylabel='LMD − DB-MSED error (pp)')
save(fig,'fig_ghosh18')
