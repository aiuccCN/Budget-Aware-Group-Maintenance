"""Aggregate training-design and held-out diagnostics from generated windows.

The operating-margin split is an exploratory check, not a new primary analysis.
No extra exclusion used in the two main contrasts.
"""
import os,sys
sys.dont_write_bytecode=True
if os.name=='nt':
    import ctypes
    hw=ctypes.WinDLL('kernel32',use_last_error=True)
    hw.GetCurrentProcess.restype=ctypes.c_void_p
    hw.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    assert hw.SetPriorityClass(hw.GetCurrentProcess(),0x00004000)!=0
from verify_motif import *
from collections import Counter
from itertools import product
def table(name,rows):
    with (BASE/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def run():
    with np.load(BASE/'synthetic_windows.npz',allow_pickle=False) as f:
        data=dict(f)
    with (BASE/'folds.csv').open(encoding='utf8') as f:
        folds=list(csv.DictReader(f))
    summaries=[]
    for m,b in product(MODES, BLOCKS):
        indices=[r for r in folds if r['mode']==m and int(r['block'])==b]
        valid=[r for r in indices if int(r['scored'])]
        assert len(indices)==120*7
        base=dict(mode=m,block=b,possible_folds=len(indices),scored_folds=len(valid),
                  possible_points=sum(int(r['potential']) for r in indices),
                  scored_points=sum(int(r['scored']) for r in valid))
        for lab in ('joint','single'):
            ranks=np.array([int(r['rank_'+lab]) for r in valid])
            base[lab+'_rank_range']=f'{ranks.min()}-{ranks.max()}'
            base[lab+'_full']=int((ranks==(26 if lab=='joint' else 14)).sum())
            base[lab+'_median_kappa']=float(np.median([float(r['cond_'+lab]) for r in valid]))
        for lab in NAMES[:3]:
            base[lab+'_budget_exhausted']=sum(r[lab+'_stop']=='budget_exhausted' for r in valid)
        summaries.append(base)
    table('design_diagnostics',summaries)
    s=point_scores(data)['clean']
    m=np.nanmean(s,axis=(2,3))
    state=m.mean(axis=1)
    full=[]
    for i,seed in enumerate(data['seed']):
        row={'seed':int(seed),'load_MW':float(data['load'][i]),'loss_band':('low','high')[int(data['stratum'][i])%2],
             'min_margin':float(data['g_min'][i])}
        for j,name in enumerate(NAMES):
            row[name]=state[i,j]
            for k,mode in enumerate(MODES):
                row[name+'_'+mode]=m[i,k,j]
        full.append(row)
    table('state_means',full)
    rows=[]
    groups=[('all',np.ones(120,bool)),('margin_nonnegative',data['g_min']>=0),('margin_negative',data['g_min']<0)]
    groups.extend([('cell_'+str(i),data['stratum']==i) for i in range(6)])
    for name,ix in groups:
        if not np.any(ix):continue
        for h,method in enumerate(NAMES[1:],1):
            delta=state[ix,h]-state[ix,0]
            rows.append(dict(group=name,comparator=method,n=len(delta),shared=state[ix,0].mean(),alternative=state[ix,h].mean(),
                             difference=delta.mean(),lo_quantile=np.quantile(delta,.05),median=np.median(delta),
                             hi_quantile=np.quantile(delta,.95),positive=int((delta>1e-10).sum()),
                             negative=int((delta< -1e-10).sum())))
    table('diagnostic_cells',rows)
    print('Nonnegative operating margins',int(np.sum(data['g_min']>=0)))
    print('Rank of scaled shared design',Counter(int(r['rank_joint']) for r in folds if int(r['scored'])))
    print('Rank of scaled single design',Counter(int(r['rank_single']) for r in folds if int(r['scored'])))
    print('Native optimizer at 12 iterations',[(lab,sum(r[lab+'_stop']=='budget_exhausted' for r in folds if int(r['scored']))) for lab in NAMES[:3]])
if __name__=='__main__':run()
