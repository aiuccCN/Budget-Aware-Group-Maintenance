from pathlib import Path
import os,sys,json,gzip
for name in ['OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import numpy as np, pandas as pd
import analyze_b as a
def rows():
 files=D/'phase_records.jsonl.gz'
 if files.exists():
    with gzip.open(files,'rt',encoding='utf8') as f:
        for line in f:yield json.loads(line)
 else:
    groups=list((D/'data').glob('*.jsonl'))+list((D.parent/'extra_b').glob('stride_G_145000_10_*.jsonl'))
    assert len(groups)==180
    for p in sorted(groups):
        for raw in p.read_text('utf8').splitlines():yield json.loads(raw)
def run():
 out=[]
 for r in rows():
    start=r.get('phase',10)
    assert r['stride']==10 and r['profile'] in ('S','H') and r['arm']=='G' and r['budget_max']==16 and r['setup']==1.45
    slots={0,*range(start,48,10)}
    assert len(slots)==5
    obs=r['observed_mw']
    for j,v in enumerate(obs):
        assert (v is not None)==(j==0 or (j in slots and r['trace'][j-1][1]=='in_service'))
        if v is not None and j:assert abs(v-r['trace'][j-1][5])<1e-6
    # The core auditor checks the original equal-grid schedule. Only its window
    # assertion changes because the phase test uses the shifted observation set.
    import inspect
    if not hasattr(run,'audit'):
        src=inspect.getsource(a.audit)
        assert src.count("i%r['stride']==0")==1
        src=src.replace("i%r['stride']==0","i in range(r.get('phase',10),48,10)")
        env=dict(vars(a));exec(src,env);run.audit=env['audit']
    r=run.audit(r)
    out.append(dict(seed=r['seed'],stratum=r['scenario'],start=start,profile=r['profile'],hours=r['hours'],cost=r['cost'],windows=r['windows'],exc=r['exc'],trip=r['trip']))
 data=pd.DataFrame(out)
 assert len(data)==1440 and not data.duplicated(['profile','start','seed']).any()
 results=[];weights=a.wts(240)
 for p in ['S','H']:
    z=data[data.profile==p].sort_values(['stratum','seed'])
    base=z[z.start==10]
    for st in (8,9,10):
        h=z[z.start==st]
        assert h.groupby('stratum').size().tolist()==[60]*4 and np.array_equal(base.seed,h.seed)
        v=h.cost.to_numpy()-base.cost.to_numpy()
        lo,hi=np.quantile(weights@v,[.025,.975])
        results.append(dict(profile=p,start=st,n=len(h),cost=h.cost.mean(),hours=h.hours.mean(),windows=h.windows.mean(),exc=h.exc.sum(),trips=h.trip.sum(),paired_cost_vs_10=v.mean(),lo=lo,hi=hi))
 s=pd.DataFrame(results);print(s.round(3).to_string(index=False))
 target=D/'sensitivity.csv'
 if target.exists():pd.testing.assert_frame_equal(s,pd.read_csv(target),check_exact=False,atol=1e-8)
 else:s.to_csv(target,index=False)
if __name__=='__main__':run()
