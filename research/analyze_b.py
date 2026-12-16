"""V14 paired-cycle reanalysis. Raw schedules are read only; do not mix V13 panels."""
from pathlib import Path
import json,sys,math,io,gzip,os,hashlib,time,datetime,collections
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_b'
COST=['direct_cost','interlock_cost','downtime_cost','derate_cost','op_degrad_cost']
ARM={'A':'Periodic','B':'Corrective','C':'Default fixed','D':'Reliability rule','E':'Lifetime grouping','F':'Prior fixed','K':'Tuned fixed','G':'Proposed','N':'No load reduction','U':'No grouping','I':'Interpolation','Q':'PPO weights','T':'Terminal only','W':'Expenditure only','V':'No recovery variance','J':'Restricted actions','O':'Original timing and stress','X':'Original stress','Y':'Original timing','Z':'Revised timing and stress'}
def audit(r):
    t=r.pop('trace')
    o=r.pop('observed_mw')
    led=r.pop('ledger')
    k=r['arm']
    assert len(t)==len(o)==len(led)==48 and [x[0] for x in t]==list(range(48))
    assert r['seed']==(32901000 if r['study']=='diagnostics' else 32131000)+10000*r['block']+31*r['index']+7
    assert abs(r['econ_cost']-sum(r[j] for j in COST))<1e-6
    assert r['budget_rem_end']>=-1e-7 and r['budget_ledger_abs_err']<1e-6 and r['budget_overrun_attempts']==0
    assert abs(r['budget_max']-r['direct_cost']-r['budget_rem_end'])<1e-6
    funds=r['budget_max'];r['stride']=r.get('stride',1)
    assert o[0] is not None
    old=k in ('O','Y')
    for i,(x,w,l) in enumerate(zip(t,o,led)):
        assert not (x[2]==1 and x[3]>=2)
        price=(0,.85,4.2,8.8)[x[2]]+(0,0,5.6,11.2)[x[3]]+.35*x[4]+r['setup']*(x[1]=='planned_outage_start')
        assert abs(l[0]-price)<1e-6
        funds-=price
        assert abs(funds-x[7])<.0001 and abs(x[6]-sum(l))<1.e-6,(x,l,r['seed'],k)
        if i>0 and not old:
            assert (w is not None)==(t[i-1][1]=='in_service' and i%r['stride']==0),(t[i-1],x,w,r['seed'])
            if w is not None:assert abs(w-t[i-1][5])<1e-6
        if x[1] in ('protection_interlock_trip','hardware_interlock_trip','in_service_end_interlock'):assert abs(l[1]-16.)<1e-6
        elif x[1] in ('hardware_standby_continue','forced_standby_continue'):assert abs(l[1]-3.5)<1e-6
        else:assert l[1]==0.
    for col,vals in zip(COST,zip(*led)):assert abs(r[col]-sum(vals))<1e-6
    r['windows']=sum(x is not None for x in o)
    active=[q for q in t if q[9]>0]
    assert len(active)==r['in_service_steps']
    assert r['in_service_steps']+r['planned_outage_batches']+r['forced_standby_batches']==48
    r['exc']=r['phys_viol_steps']-r['blocked']
    assert r['exc']==sum(q[8] for q in active)
    r['trip']=r['hardware_interlock_trips']
    assert r['trip']==sum(q[1] in ('hardware_interlock_trip','in_service_end_interlock') for q in t)
    assert r['proactive_shutdowns']==sum(q[1]=='protection_interlock_trip' for q in t)
    r['any_trip']=int(r['trip']>0);r['any_exc']=int(r['exc']>0)
    r['any_standby']=int(r['forced_standby_hours']>0)
    r['hours']=r['planned_outage_hours']+r['forced_standby_hours']
    assert r['hours']==72*(48-len(active))
    r['incomplete']=sum(max(0,i+max((0,0,1,2)[q[2]],(0,0,2,3)[q[3]])-48) for i,q in enumerate(t) if q[1]=='planned_outage_start')
    r['cost']=r['econ_cost']
    r['half_protection']=r['cost']-.5*r['interlock_cost']
    r['net']=r['cost']-r['interlock_cost']
    r['load_lost']=r['scheduled_load_h']-r['delivered_load_h']
    r['jobkey']=hashlib.sha256(str([x[2:4] for x in t]).encode()).hexdigest()[:20]
    r['tracekey']=hashlib.sha256(str([x[1:6] for x in t]).encode()).hexdigest()[:20]
    st=r.pop('status')
    r.update(solves=sum(st),timeout=st[1],infeasible=st[2],error=sum(st[3:]))
    assert r['grouped_outage_starts']==sum(q[1]=='planned_outage_start' and q[2]>=2 and q[3]>=2 for q in t)
    if k in ('A','B','D','E','J'):assert sum(r[j] for j in ['rh_l1','lp_l3','rh_l3','sen_cal','derate_batches'])==0
    if k=='N':assert r['derate_batches']==0
    if k=='U':assert r['grouped_outage_starts']==0
    return r
def records():
    if (ROOT/'audit_records.jsonl.gz').exists():
        with gzip.open(ROOT/'audit_records.jsonl.gz','rt',encoding='utf8') as f:
            for l in f:yield l
    else:
        for d in ('runs_b','extra_b','diag_b','pressure_b'):
            for path in sorted((ROOT/d).glob('*.jsonl')):
                with path.open(encoding='utf8') as f:
                    yield from f
def read_records():
    rows=[]
    for l in records():
        r=json.loads(l)
        try:rows.append(audit(r))
        except Exception:
            print('audit failure',r['study'],r['arm'],r['profile'],r['seed'],flush=True)
            raise
    return pd.DataFrame(rows)
def ready(d):
    key=['profile','setup','budget_max','stride','arm']
    assert not d.duplicated(key+['seed']).any()
    # Only complete forecast conditions are used for formal comparisons.
    entries=d.groupby(key).size().rename('n').reset_index()
    entries['expected']=np.where(entries.arm.isin(list('OXYZ')),80,240)
    assert (entries.n<=entries.expected).all()
    entries.to_csv(OUT/'progress.csv',index=False)
    done=entries[entries.n==entries.expected][key]
    d=d.merge(done,on=key,validate='many_to_one')
    for ident,s in d.groupby(key):
        assert s.groupby('scenario').size().nunique()==1 and s.scenario.nunique()==4
        assert s.groupby('block').size().eq(20).all()
    print('audited rows',entries.n.sum(),'complete',len(d),'cells',len(done),flush=True)
    return d
KEY=['budget_max','setup','stride','profile','arm']
TOTAL=['exc','trip','any_trip','any_exc','any_standby','proactive_shutdowns','planned_outage_starts','grouped_outage_starts','in_service_steps','solves','timeout','infeasible','error','incomplete','derate_batches','actual_derate_pct_sum','windows','forced_standby_batches']
MEAN=['cost','hours','planned_outage_hours','forced_standby_hours','load_delivery_pct','half_protection','net','derate_batches','load_lost','mean_solve_ms','any_standby','trip','exc','budget_rem_end','grouped_outage_starts','rh_l1','rh_l2','rh_l3','lp_l2','lp_l3','sen_cal','proactive_shutdowns','windows']+COST
def aggregate(d):
    out=[]
    for ident,s in d.groupby(KEY,sort=True):
        sem=dict(zip(KEY,ident));sem.update(n=len(s),cost_sd=s.cost.std(),cost_block_sd=s.groupby('block').cost.mean().std(),median_cost=s.cost.median(),p90_cost=s.cost.quantile(.9))
        sem.update(s[MEAN].mean().to_dict())
        sem.update({k+'_total':s[k].sum() for k in TOTAL})
        out.append(sem)
    return pd.DataFrame(out)
def wts(n):
    gen=np.random.default_rng(41417);m=n//4
    return np.hstack([gen.multinomial(m,np.full(m,1./m),20000) for _ in range(4)])/n
def differences(d):
    out=[];cache={}
    cols=['cost','hours','forced_standby_hours','planned_outage_hours','net','half_protection','interlock_cost','load_delivery_pct','derate_batches','trip','exc','any_standby']
    for (b,f),group in d[d.stride==1].groupby(['budget_max','setup']):
        for prof,pr in [('SH',['S','H']),('S',['S']),('H',['H']),('H2',['H2']),('H1R',['H1R']),('H2R',['H2R'])]:
            sub=group[group.profile.isin(pr)]
            if sub.empty:continue
            arms={a:ss.groupby(['scenario','seed'])[cols].mean().sort_index() for a,ss in sub.groupby('arm') if ss.profile.nunique()==len(pr)}
            for a,g in [(a,'G') for a in arms if a not in ('G','X','Y','O','Z')]+[('J','D'),('J','E'),('C','K'),('F','K'),('O','Z'),('X','Z'),('Y','Z'),('O','X'),('O','Y')]:
                if a not in arms or g not in arms:continue
                sa=arms[a];sg=arms[g];assert sa.index.equals(sg.index)
                n=len(sa)
                if n not in cache:cache[n]=wts(n)
                x=(sa-sg).to_numpy();lo,hi=np.quantile(cache[n]@x,[.025,.975],axis=0)
                for j,col in enumerate(cols):
                    v=x[:,j]
                    out.append(dict(budget=b,fee=f,profile=prof,first=a,second=g,metric=col,n=n,mean=v.mean(),lo=lo[j],hi=hi[j],median=np.median(v),wins=int((v>1e-8).sum()),ties=int((abs(v)<=1e-8).sum()),losses=int((v< -1e-8).sum())))
    return pd.DataFrame(out)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    d=read_records()
    if '--audit' in sys.argv:
        print('validated',len(d));sys.exit()
    df=ready(d)
    if df.empty:sys.exit()
    df.to_csv(OUT/'cycles.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    aggregate(df).to_csv(OUT/'summary.csv',index=False)
    df.groupby(KEY+['scenario'])[MEAN].mean().reset_index().to_csv(OUT/'stratified.csv',index=False)
    delta=differences(df)
    delta.to_csv(OUT/'paired.csv',index=False)
    if len(delta):
        print(delta.query('budget==16 and fee==1.45 and profile=="SH" and metric=="cost"').round(3).to_string(index=False))