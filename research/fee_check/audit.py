"""Offline audit. Python 3.10+ and NumPy only. No external model files or network."""
from pathlib import Path
from collections import Counter,defaultdict
import os,csv,hashlib,gzip,json,math
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
D=Path(__file__).resolve().parent
OUT=D/'tables'
SC=('independent','coupled','sensor_bias','corrupted_unknown')
SEEDS={36170000+10000*b+7+31*(j+off):(s,b,j+off)
       for s,off in zip(SC,(0,30,75,105)) for b in range(12) for j in range(5)}
SCH='SH'
ARMS='DEGK'
START='planned_outage_start'
PLAN={START,'planned_outage_continue'}
ON={'in_service','in_service_end_interlock'}
TRIP={'hardware_interlock_trip','protection_interlock_trip','in_service_end_interlock'}
CONT={'hardware_standby_continue','forced_standby_continue'}
OFF=(TRIP|CONT)-ON
ORDER={(2,0,0):'R',(0,2,0):'L',(2,2,0):'B'}
BASE=('econ_cost','direct_cost','downtime_cost','derate_cost','op_degrad_cost','interlock_cost')
MET=BASE+('planned_cost','forced_cost','trip_cost','continuation_cost','planned_outage_starts',
          'grouped_outage_starts','rh_l2','lp_l2','rh_l1','rh_l3','lp_l3','sen_cal','work_periods',
          'planned_outage_hours','forced_standby_hours','offline_hours','hardware_interlock_trips',
          'proactive_shutdowns','all_trips','continuations','derate_batches','phys_viol_steps',
          'budget_rem_end','load_delivery_pct','at_least_three_starts')
EVENTS=('drop3','gain3','low_RRL','blocked3','blocked3_drop','blocked3_substitute',
        'low_RRL_earlier_change','work_changed','start_changed','physical_changed',
        'lower_realized_cost','higher_realized_cost','lower_after_repricing')
GROUPS=('blocked3_drop','blocked3_substitute','low_RRL_earlier_change','other_drop','other_gain',
        'other_physical_change','same_execution')
CONTRIB=('econ_cost','direct_cost','planned_cost','forced_cost','interlock_cost','derate_cost',
         'op_degrad_cost','planned_outage_hours','forced_standby_hours','all_trips')
B=20000
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def near(x,y,tol=1e-7):
    assert math.isfinite(x) and abs(x-y)<tol,(x,y,tol)
def writer(name,rows):
    assert rows
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
def check(r):
    a,seed,sch,fee=(r[k] for k in ('arm','seed','profile','setup'))
    assert a in ARMS and seed in SEEDS and sch in SCH and fee in (.66,.67)
    assert r['study']=='threshold' and r['budget_max']==16 and r['budget_overrun_attempts']==0
    assert (r['scenario'],r['block'],r['index'])==SEEDS[seed]
    T,L,O=r['trace'],r['ledger'],r['observed_mw']
    assert len(T)==len(L)==len(O)==48
    wallet=1600
    starts=[]
    work=[]
    modes=Counter()
    for t,(x,y,v) in enumerate(zip(T,L,O)):
        assert len(x)==10 and x[0]==t and len(y)==5
        m,h,l,b=x[1:5]
        assert m in PLAN|OFF|ON and h in (0,1,2,3) and l in (0,2,3) and b in (0,1)
        assert (m==START)==(h>=2 or l>=2) and not (h==1 and l>=2)
        assert x[9]==72*(m in ON)
        if t:
            assert (v is not None)==(T[t-1][1]=='in_service')
            if v is not None:near(v,T[t-1][5])
        modes[m]+=1
        if m==START:starts.append((t,h,l,b))
        if any((h,l,b)):work.append((t,h,l,b))
        cost=(0,85,420,880)[h]+(0,0,560,1120)[l]+35*b+int(m==START)*round(100*fee)
        near(cost/100,y[0])
        wallet-=cost
        assert wallet>=0
        near(wallet/100,x[7])
        near(y[1],16.0 if m in TRIP else 3.5 if m in CONT else 0.0)
        if m in ON:near(y[2],0.)
        else:near(y[3]+y[4],0.)
        near(sum(y),x[6],1e-6)
    for k,j in zip(('direct_cost','interlock_cost','downtime_cost','derate_cost','op_degrad_cost'),range(5)):
        near(r[k],math.fsum(z[j] for z in L),3e-7)
    near(r['econ_cost'],math.fsum(r[k] for k in BASE[1:]))
    near(wallet/100,r['budget_rem_end'])
    near(r['budget_ledger_abs_err'],0)
    for k,col,q in (('rh_l1',2,1),('rh_l2',2,2),('rh_l3',2,3),('lp_l2',3,2),('lp_l3',3,3),('sen_cal',4,1)):
        assert r[k]==sum(x[col]==q for x in T)
    assert len(starts)==r['planned_outage_starts']
    assert sum(h>=2 and l>=2 for t,h,l,b in starts)==r['grouped_outage_starts']
    assert sum(x[8] for x in T)==r['phys_viol_steps']
    assert 72*sum(modes[m] for m in PLAN)==r['planned_outage_hours']
    assert 72*sum(modes[m] for m in OFF)==r['forced_standby_hours']
    assert sum(modes[m] for m in ON)==r['in_service_steps']
    assert modes['protection_interlock_trip']==r['proactive_shutdowns']
    assert modes['hardware_interlock_trip']+modes['in_service_end_interlock']==r['hardware_interlock_trips']
    trips=sum(modes[m] for m in TRIP)
    cont=sum(modes[m] for m in CONT)
    r.update(planned_cost=math.fsum(y[2] for x,y in zip(T,L) if x[1] in PLAN),
             forced_cost=math.fsum(y[2] for x,y in zip(T,L) if x[1] in OFF),
             trip_cost=16*trips,continuation_cost=3.5*cont,all_trips=trips,continuations=cont,
             offline_hours=r['forced_standby_hours']+r['planned_outage_hours'],
             at_least_three_starts=int(len(starts)>=3),work_periods=len(work),starts=starts,work=work)
    near(r['planned_cost']+r['forced_cost'],r['downtime_cost'],3e-7)
    near(r['trip_cost']+r['continuation_cost'],r['interlock_cost'])
    if a in 'DE':assert work==starts and all(item[1:] in ORDER for item in starts)
    return a,seed,sch,round(fee*100)
def label(x):return ORDER.get(tuple(x),''.join(map(str,x)))
def signature(w):return '/'.join(str(t)+'-'+label((h,l,b)) for t,h,l,b in w) or 'none'
def series(w):return '/'.join(label((h,l,b)) for t,h,l,b in w) or 'none'
def pair(lo,hi):
    a,seed,sch=(lo[k] for k in ('arm','seed','profile'))
    assert all(lo[k]==hi[k] for k in ('arm','seed','profile','block','index','scenario'))
    assert (lo['setup'],hi['setup'])==(.66,.67)
    L,H=lo['starts'],hi['starts']
    n,m=len(L),len(H)
    x,y=lo['trace'],hi['trace']
    t=next((u for u in range(48) if x[u][1:6]!=y[u][1:6]),None)
    strict=(n==3 and L==lo['work'] and sorted(item[1:] for item in L)==[(0,2,0),(2,0,0),(2,0,0)])
    delta={k:hi[k]-lo[k] for k in MET}
    direct=.01*n
    resid=delta['econ_cost']-direct
    if t is None:near(resid,0)
    drop=n>=3>m
    gain=n<3<=m
    audit=dict(low_third_t='',low_third_job='',wallet_low_before='',wallet_high_before='',
               low_cost_same_job='',high_cost_same_job='',high_shortfall='',high_mode_at_low_third='',
               high_followup_work='')
    match=False
    if strict:
        u=L[2][0]
        assert t is not None and t<=u
        near(lo['direct_cost'],15.98)
        before_lo=x[u-1][7]
        before_hi=y[u-1][7]
        job=4.2 if L[2][1]==2 else 5.6
        audit.update(low_third_t=u,low_third_job=label(L[2][1:]),wallet_low_before=before_lo,
                     wallet_high_before=before_hi,low_cost_same_job=job+.66,high_cost_same_job=job+.67,
                     high_shortfall=job+.67-before_hi,high_mode_at_low_third=y[u][1],
                     high_followup_work=signature([q for q in hi['work'] if q[0]>=u]))
        near(before_lo-job-.66,.02)
        if t==u:
            assert H[:2]==L[:2]
            near(job+.67-before_hi,.01)
            match=True
    if strict:group=('blocked3_drop' if drop else 'blocked3_substitute') if match else 'low_RRL_earlier_change'
    elif drop:group='other_drop'
    elif gain:group='other_gain'
    else:group='same_execution' if t is None else 'other_physical_change'
    flags=dict(drop3=drop,gain3=gain,low_RRL=strict,blocked3=match,blocked3_drop=match and drop,
               blocked3_substitute=match and not drop,low_RRL_earlier_change=strict and not match,
               work_changed=lo['work']!=hi['work'],start_changed=L!=H,physical_changed=t is not None,
               lower_realized_cost=delta['econ_cost'] < -1e-7,higher_realized_cost=delta['econ_cost']>1e-7,
               lower_after_repricing=resid < -1e-7)
    assert tuple(flags)==EVENTS and group in GROUPS
    out=dict(arm=a,seed=seed,profile=sch,scenario=lo['scenario'],category=group,
             starts_low=n,starts_high=m,series_low=series(L),series_high=series(H),
             work_low=signature(lo['work']),work_high=signature(hi['work']),
             first_difference_t='' if t is None else t,
             first_mode_low='' if t is None else x[t][1],first_mode_high='' if t is None else y[t][1],
             **audit,**{k:int(z) for k,z in flags.items()},
             cost_low=lo['econ_cost'],cost_high=hi['econ_cost'],fee_only=direct,residual=resid,
             **{'d_'+k:v for k,v in delta.items()})
    return out
def resamples():
    rng=np.random.default_rng(41417)
    return np.hstack([rng.multinomial(60,np.full(60,1/60),size=B) for _ in SC]).astype(float)
def ci(values,weights):
    assert values.ndim==2 and values.shape[0]==weights.shape[1]
    sample=(weights@values)/weights.shape[1]
    return np.percentile(sample,[2.5,97.5],axis=0)
def analyze(db,pairs,arms=ARMS):
    W=resamples()
    assert np.all(W.sum(axis=1)==240)
    seeds=list(SEEDS)
    means=[];rates=[];groups=[];transitions=[];scen=[];overview=[];paths=[]
    for arm in arms:
        pool=[pairs[arm,s,h] for s in seeds for h in SCH]
        for scope in ('SH','S','H'):
            sample=[pairs[arm,s,h] for s in seeds for h in scope]
            def reshape(v):
                return np.asarray(v,dtype=float).reshape(240,len(scope),-1).mean(axis=1)
            low=reshape([[db[arm,s,h,66][k] for k in MET] for s in seeds for h in scope])
            high=reshape([[db[arm,s,h,67][k] for k in MET] for s in seeds for h in scope])
            ad=reshape([[p['fee_only'],p['residual']] for p in sample])
            vals=np.column_stack([high-low,ad])
            flags=reshape([[p[k] for k in EVENTS] for p in sample])
            intervals=ci(np.column_stack([vals,flags]),W)
            meta=dict(arm=arm,schedules=scope,seeds=240,price_pairs=len(sample))
            for j,k in enumerate(MET+('fee_only','residual')):
                means.append(dict(**meta,metric=k,level_066=low[:,j].mean() if j<len(MET) else '',
                                  level_067=high[:,j].mean() if j<len(MET) else '',change=vals[:,j].mean(),
                                  lo95=intervals[0,j],hi95=intervals[1,j]))
            for j,k in enumerate(EVENTS):
                rates.append(dict(**meta,event=k,count=sum(p[k] for p in sample),fraction=flags[:,j].mean(),
                                  lo95=intervals[0,vals.shape[1]+j],hi95=intervals[1,vals.shape[1]+j]))
            overview.append(dict(**meta,cost_066=low[:,0].mean(),cost_067=high[:,0].mean(),
                         change=vals[:,0].mean(),lo95=intervals[0,0],hi95=intervals[1,0],
                         fewer_cost_seeds=int(sum(vals[:,0]<-1e-7)),equal_cost_seeds=int(sum(abs(vals[:,0])<=1e-7)),
                         higher_cost_seeds=int(sum(vals[:,0]>1e-7)),
                         **{k:sum(p[k] for p in sample) for k in EVENTS[:10]},
                         **{'d_'+k:vals[:,MET.index(k)].mean() for k in
                            ('planned_outage_starts','rh_l2','lp_l2','planned_outage_hours',
                             'forced_standby_hours','offline_hours','direct_cost','planned_cost','forced_cost',
                             'interlock_cost','derate_cost','op_degrad_cost','all_trips')},
                         fee_only=ad[:,0].mean(),residual=ad[:,1].mean()))
            for k,sn in enumerate(SC):
                rows=slice(k*60,(k+1)*60)
                scvals=vals[rows,0:1]
                scbounds=ci(scvals,W[:,rows])
                subset=[p for p in sample if p['scenario']==sn]
                scen.append(dict(arm=arm,schedules=scope,scenario=sn,seeds=60,price_pairs=len(subset),
                                 cost_066=low[rows,0].mean(),cost_067=high[rows,0].mean(),
                                 change=scvals.mean(),lo95=scbounds[0,0],hi95=scbounds[1,0],
                                 **{q:sum(p[q] for p in subset) for q in EVENTS[:8]}))
            group_total=0.
            for g in GROUPS:
                items=[u for u in sample if u['category']==g]
                v=reshape([[u['d_econ_cost']*int(u['category']==g)] for u in sample])
                bounds=ci(v,W)
                z=dict(**meta,category=g,n=len(items),fraction=len(items)/len(sample),
                       conditional_mean_change=v.mean()*len(sample)/len(items) if items else '',
                       cost_contribution=v.mean(),lo95=bounds[0,0],hi95=bounds[1,0],
                       fee_only_contribution=sum(u['fee_only'] for u in items)/len(sample),
                       residual_contribution=sum(u['residual'] for u in items)/len(sample),
                       **{k+'_contribution':sum(u['d_'+k] for u in items)/len(sample) for k in CONTRIB[1:]})
                groups.append(z)
                group_total+=v.mean()
            near(group_total,vals[:,0].mean())
        for dims,sink in ((('category','series_low','series_high'),transitions),
                          (('category','low_third_job','high_mode_at_low_third'),paths)):
            by=defaultdict(list)
            for u in pool:
                if sink is paths and not u['blocked3']:continue
                by[tuple(u[k] for k in dims)].append(u)
            for key,items in sorted(by.items()):
                sink.append(dict(arm=arm,**dict(zip(dims,key)),n=len(items),
                                 low_cost=sum(u['cost_low'] for u in items)/len(items),
                                 high_cost=sum(u['cost_high'] for u in items)/len(items),
                                 **{'mean_change_'+k:sum(u['d_'+k] for u in items)/len(items) for k in CONTRIB},
                                 unconditional_contribution=sum(u['d_econ_cost'] for u in items)/480))
    for title,rows in (('overview',overview),('metrics',means),('events',rates),('categories',groups),
                       ('by_scenario',scen),('work_transitions',transitions),('blocked_paths',paths)):
        if rows:writer(title,rows)
    return overview
def seed_audit():
    panel={32131000+10000*b+7+31*i for s,b,i in SEEDS.values()}
    tuning={base+7+31*(o+j) for base in (34170000,34180000) for j in range(10) for o in (0,30,75,105)}
    assert len(panel)==240 and len(tuning)==80
    assert not set(SEEDS).intersection(panel|tuning)
    # Standalone signal-reconstruction tests use spawned children, not cycle RNGs.
    overlap=sorted(set(SEEDS).intersection(range(36170000,36170120)))
    assert len(overlap)==4
    def state(seed):
        return json.dumps(np.random.PCG64(seed).state,sort_keys=True)
    cycles={state(s) for s in SEEDS}
    windows={state(q) for s in range(36170000,36170120) for q in np.random.SeedSequence(s).spawn(2)}
    assert len(cycles)==len(windows)==240 and cycles.isdisjoint(windows)
    return dict(main_panel_seed_overlap=0,weight_fit_or_validation_seed_overlap=0,
                motif_signal_test_shared_integer_labels=overlap,motif_signal_test_shared_PCG64_initial_states=0)
def load():
    assert __debug__ and len(SEEDS)==240
    lock=json.loads((D/'cycles.json').read_text('utf8'))
    for k,v in lock['hashes'].items():assert sha(D/k)==v,k
    db={}
    with gzip.open(D/'records.jsonl.gz','rt',encoding='utf8') as src:
        for line in src:
            r=json.loads(line)
            key=check(r)
            assert key not in db
            db[key]=r
    assert len(db)==lock['n']==3840
    return db
def pair_all(db,arms=ARMS):
    return {(a,s,h):pair(db[a,s,h,66],db[a,s,h,67]) for a in arms for s in SEEDS for h in SCH}
def main():
    db=load()
    pairs=pair_all(db)
    OUT.mkdir(exist_ok=True)
    writer('pair_audit',list(pairs.values()))
    overview=analyze(db,pairs)
    for z in overview:
        if z['schedules']=='SH':
            print('%s   %.5f to %.5f   change %+.5f   [%.5f, %.5f]   losses %d   blocked omissions %d   substitutions %d'%(
                z['arm'],z['cost_066'],z['cost_067'],z['change'],z['lo95'],z['hi95'],
                z['drop3'],z['blocked3_drop'],z['blocked3_substitute']))
    checks=dict(seed_check=seed_audit(),cycles=len(db),periods=len(db)*48,pairs=len(pairs),seeds=len(SEEDS),
                scenario_seeds=dict(Counter(v[0] for v in SEEDS.values())),bootstrap_draws=B,rng_seed=41417,
                max_budget_error=max(r['budget_ledger_abs_err'] for r in db.values()),
                budget_overrun_attempts=sum(r['budget_overrun_attempts'] for r in db.values()),
                max_cycle_cost_discrepancy=max(abs(sum(sum(z) for z in r['ledger'])-r['econ_cost']) for r in db.values()),
                solver_status_vectors={a:np.sum([r['status'] for r in db.values() if r['arm']==a],axis=0).tolist() for a in ARMS},
                raw_sha256=sha(D/'records.jsonl.gz'),audit_sha256=sha(D/'audit.py'))
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n','utf8')
    print('Verified',len(db),'cycles,',len(pairs),'paired contrasts and all 184320 period ledgers.')
if __name__=='__main__':main()
