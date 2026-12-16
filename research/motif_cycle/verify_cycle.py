"""Audit all paired 48-period trajectories and reproduce the result tables using NumPy."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
TOL=1.e-8
SCENARIOS={'independent':0,'coupled':30,'sensor_bias':75,'corrupted_unknown':105}
COST=['direct_cost','interlock_cost','downtime_cost','derate_cost','op_degrad_cost']
JOBS=['rh_l1','rh_l2','rh_l3','lp_l2','lp_l3']
METRICS=['cost','downtime_h','in_service_excursions','any_excursion','operating_periods',
         'blocked_starts','equipment_trips','any_trip','planned_outage_h','standby_h',
         'planned_starts','joint_starts','work_orders','sensor_calibrations','derated_periods',
         'delivered_load_pct','ending_balance']+JOBS+COST
FLAGS=['cost','downtime_h','in_service_excursions','any_excursion','equipment_trips',
       'planned_starts','joint_starts','work_orders','component_counts','job_schedule',
       'timing_only','job_schedule_or_calibration','action_or_load','excursion_schedule',
       'offline_schedule','soot_blowing_schedule','joint_schedule','offline_same_counts']
def read(name):return json.loads((HERE/name).read_text('utf8'))
def sha(data):return hashlib.sha256(data).hexdigest()
def check(value,target,tol=1e-6):
    assert abs(value-target)<=tol,(value,target)

def audit(r):
    t,o,l=r['trace'],r['observed_mw'],r['ledger']
    assert len(t)==len(o)==len(l)==48 and r['budget_max']==16 and r['setup']==1.45
    assert r['study']=='ref' and r['profile'] in ('S','H')
    status=r['status']
    assert len(status)==5 and status[1]+sum(status[3:])==0
    assert 0<=r['block']<12 and r['index']-SCENARIOS[r['scenario']] in range(5)
    assert r['seed']==32131000+10000*r['block']+31*r['index']+7
    balance=16.
    counts={k:0 for k in JOBS}
    for i,(q,w,v) in enumerate(zip(t,o,l)):
        step,mode,rh,lp,cal,load,cost,after,unsafe,active=q
        assert i==step and (rh,lp) not in ((1,2),(1,3))
        assert rh in (0,1,2,3) and lp in (0,2,3) and cal in (0,1)
        if rh:counts[f'rh_l{rh}']+=1
        if lp:counts[f'lp_l{lp}']+=1
        direct=(0,.85,4.2,8.8)[rh]+(0,0,5.6,11.2)[lp]+.35*cal+1.45*(mode=='planned_outage_start')
        check(v[0],direct)
        balance-=direct
        check(after,balance,1.e-4)
        assert balance>=-1.e-7
        check(cost,sum(v))
        if mode in ('protection_interlock_trip','hardware_interlock_trip','in_service_end_interlock'):check(v[1],16.)
        elif mode in ('hardware_standby_continue','forced_standby_continue'):check(v[1],3.5)
        else:check(v[1],0.)
        assert (w is not None)==(i==0 or t[i-1][1]=='in_service')
        if i and w is not None:check(w,t[i-1][5])
    assert not r['budget_overrun_attempts'] and r['budget_ledger_abs_err']<1.e-6
    for label,v in zip(COST,zip(*l)):check(r[label],sum(v))
    check(balance,r['budget_rem_end'])
    check(r['econ_cost'],sum(r[k] for k in COST))
    check(r['scheduled_load_h']*r['load_delivery_pct']/100,r['delivered_load_h'])
    n=sum(q[9]>0 for q in t)
    exc=sum(q[8] for q in t if q[9]>0)
    blocked=sum(q[8] for q in t if q[9]==0)
    assert exc==r['phys_viol_steps']-r['blocked'] and blocked==r['blocked']
    assert n==r['in_service_steps'] and n+r['planned_outage_batches']+r['forced_standby_batches']==48
    assert sum(q[1]=='planned_outage_start' for q in t)==r['planned_outage_starts']
    assert sum(q[1]=='planned_outage_start' and min(q[2:4])>=2 for q in t)==r['grouped_outage_starts']
    assert sum(q[1] in ('hardware_interlock_trip','in_service_end_interlock') for q in t)==r['hardware_interlock_trips']
    assert all(r[k]==v for k,v in counts.items()) and r['sen_cal']==sum(q[4] for q in t)
    assert r['planned_outage_hours']==72*r['planned_outage_batches']
    assert r['forced_standby_hours']==72*r['forced_standby_batches']
    if r['arm']=='separate':
        f=r['motif_fit']
        assert f['windows']==sum(w is not None for w in o)
        assert f['windows']<=f['iterations']<=f['windows']*12
        assert 0<=f['capped']<=f['windows'] and 20*f['windows']<=f['rows']<=707*f['windows']
    return dict(cost=r['econ_cost'],downtime_h=72*(48-n),in_service_excursions=exc,
        any_excursion=int(exc>0),operating_periods=n,blocked_starts=blocked,
        equipment_trips=r['hardware_interlock_trips'],any_trip=int(r['hardware_interlock_trips']>0),
        planned_outage_h=r['planned_outage_hours'],standby_h=r['forced_standby_hours'],
        planned_starts=r['planned_outage_starts'],joint_starts=r['grouped_outage_starts'],
        work_orders=sum(counts.values()),sensor_calibrations=r['sen_cal'],derated_periods=r['derate_batches'],
        delivered_load_pct=r['load_delivery_pct'],ending_balance=balance,**counts,**{k:r[k] for k in COST})

def load_pairs():
    raw=gzip.decompress((HERE/'pairs.jsonl.gz').read_bytes()).splitlines()
    assert len(raw)==960
    lock=read('design.json')['settings']['hashes']
    for name in ('protocol.md','generate.py'):
        assert sha((HERE/name).read_bytes())==lock['motif_cycle/'+name]
    ref=sorted(k for k in lock if k.endswith('.jsonl'))
    assert len(ref)==60
    for i,key in enumerate(ref):
        rows=raw[i*16:(i+1)*16:2]
        assert any(sha(end.join(rows)+end)==lock[key] for end in (b'\r\n',b'\n'))
    out={}
    for i in range(0,len(raw),2):
        a,b=(json.loads(x) for x in raw[i:i+2])
        assert a['arm']=='G' and b['arm']=='separate'
        assert all(a[k]==b[k] for k in ['seed','block','index','profile','scenario','scheduled_load_h'])
        key=(a['scenario'],a['seed'],a['profile'])
        assert key not in out
        out[key]=(a,b)
    keys=sorted({(s,k) for s,k,p in out})
    assert len(keys)==240 and all(sum(t==s for t,k in keys)==60 for s in SCENARIOS)
    assert all((s,k,p) in out for s,k in keys for p in 'SH')
    tests=read('shared_replay.json')['settings']
    assert len(tests)==8
    for e in tests:
        r=out[e['scenario'],e['seed'],e['profile']][0]
        assert r['block']==0 and r['index']==SCENARIOS[e['scenario']]
        assert e['matched'] and e['max_gap']<=1.e-7
        check(r['econ_cost'],e['cost'],1.e-7)
    return keys,out

def changes(a,b,x,y):
    t,u=a['trace'],b['trace']
    different=lambda f:any(f(q)!=f(v) for q,v in zip(t,u))
    mix=any(x[k]!=y[k] for k in JOBS)
    jobs=different(lambda q:q[2:4])
    flags={k:abs(x[k]-y[k])>TOL for k in FLAGS if k in x}
    flags.update(component_counts=mix,job_schedule=jobs,timing_only=jobs and not mix,
                 job_schedule_or_calibration=different(lambda q:q[2:5]),
                 action_or_load=different(lambda q:q[2:6]),
                 excursion_schedule=different(lambda q:q[8] and q[9]>0))
    # Post hoc breakdown of schedule differences by offline versus online work.
    offline=different(lambda q:(q[2] if q[2]>=2 else 0,q[3]))
    flags.update(offline_schedule=offline,soot_blowing_schedule=different(lambda q:q[2]==1),
                 joint_schedule=different(lambda q:min(q[2:4])>=2),
                 offline_same_counts=offline and all(x[k]==y[k] for k in JOBS if k!='rh_l1'))
    assert flags['job_schedule']==(flags['offline_schedule'] or flags['soot_blowing_schedule'])
    assert not flags['joint_schedule'] or flags['offline_schedule']
    assert not mix or jobs
    return flags

def draw_weights():
    rng=np.random.default_rng(41417)
    return np.hstack([rng.multinomial(60,np.full(60,1./60),20000) for _ in range(4)])/240

def summarize(keys,pairs):
    vals=np.zeros((240,2,2,len(METRICS)))
    flags=np.zeros((240,2,len(FLAGS)))
    detail=[]
    for i,(s,seed) in enumerate(keys):
        for j,p in enumerate('SH'):
            a,b=pairs[s,seed,p]
            x,y=audit(a),audit(b)
            vals[i,j]=[[d[k] for k in METRICS] for d in (x,y)]
            change=changes(a,b,x,y)
            flags[i,j]=[change[k] for k in FLAGS]
            pos=[m+1 for m,(q,v) in enumerate(zip(a['trace'],b['trace'])) if q[2:4]!=v[2:4]]
            detail.append(dict(seed=seed,scenario=s,profile='H1' if p=='H' else p,
                shared_cost=x['cost'],separate_cost=y['cost'],cost_delta=y['cost']-x['cost'],
                shared_hours=x['downtime_h'],separate_hours=y['downtime_h'],
                shared_excursions=x['in_service_excursions'],separate_excursions=y['in_service_excursions'],
                shared_exposure=x['operating_periods'],separate_exposure=y['operating_periods'],
                changed_work_periods=len(pos),first_work_difference=pos[0] if pos else 0,
                changed_types_or_counts=int(change['component_counts'])))
    w=draw_weights()
    main=[];events=[];strata=[];run=[]
    for label,ids in [('S+H1',[0,1]),('S',[0]),('H1',[1])]:
        v=vals[:,ids].mean(axis=1)
        d=v[:,1]-v[:,0]
        lo,hi=np.quantile(w @ d,[.025,.975],axis=0)
        for k,name in enumerate(METRICS):
            delta=d[:,k]
            main.append(dict(profile=label,metric=name,seeds=240,cycles=240*len(ids),
                shared=v[:,0,k].mean(),separate=v[:,1,k].mean(),delta=delta.mean(),lo=lo[k],hi=hi[k],
                seed_median=np.median(delta),positive=int((delta>TOL).sum()),negative=int((delta< -TOL).sum()),
                tied=int((abs(delta)<=TOL).sum())))
        ex=v[:,:,METRICS.index('in_service_excursions')]
        op=v[:,:,METRICS.index('operating_periods')]
        rate=100*ex.sum(axis=0)/op.sum(axis=0)
        boot=100*(w @ ex)/(w @ op)
        a,b=np.quantile(boot[:,1]-boot[:,0],[.025,.975])
        main.append(dict(profile=label,metric='pooled_excursions_pct',seeds=240,cycles=240*len(ids),
                         shared=rate[0],separate=rate[1],delta=rate[1]-rate[0],lo=a,hi=b,
                         seed_median='',positive='',negative='',tied=''))
        f=flags[:,ids]
        lo,hi=np.quantile(w @ f.mean(axis=1),[.025,.975],axis=0)
        for k,name in enumerate(FLAGS):
            events.append(dict(profile=label,metric=name,seeds=240,cycles=240*len(ids),
                changed_cycles=int(f[:,:,k].sum()),share=f[:,:,k].mean(),lo=lo[k],hi=hi[k],
                affected_seeds=int(f[:,:,k].any(axis=1).sum())))
        for s in sorted(SCENARIOS):
            take=np.array([st==s for st,_ in keys])
            for name in ('cost','downtime_h','in_service_excursions','joint_starts','work_orders'):
                k=METRICS.index(name)
                strata.append(dict(profile=label,scenario=s,metric=name,seeds=int(sum(take)),
                    shared=v[take,0,k].mean(),separate=v[take,1,k].mean(),delta=d[take,k].mean()))
        for h,arm in enumerate(('shared','separate')):
            raw=[pairs[s,k,'SH'[j]][h] for s,k in keys for j in ids]
            st=np.sum([r['status'] for r in raw],axis=0)
            nwin=sum(sum(w is not None for w in r['observed_mw']) for r in raw)
            run.append(dict(profile=label,arm=arm,cycles=len(raw),observed_windows=nwin,
                fits_at_cap=sum(r['motif_fit']['capped'] for r in raw) if h else '',
                fits_iterations=sum(r['motif_fit']['iterations'] for r in raw) if h else '',
                solver_calls=int(sum(st)),optimal=int(st[0]),timeout=int(st[1]),infeasible=int(st[2]),
                solver_errors=int(sum(st[3:])),excursions=int(ex[:,h].sum()*len(ids)),
                in_service_periods=int(op[:,h].sum()*len(ids))))
    return dict(contrasts=main,changes=events,scenario_means=strata,cycle_checks=detail,execution=run)

def verify_table(name,rows,create):
    p=HERE/(name+'.csv')
    if create:
        with p.open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    with p.open(encoding='utf8',newline='') as f:
        ref=list(csv.DictReader(f))
    assert len(ref)==len(rows)
    for a,b in zip(ref,rows):
        assert set(a)==set(b)
        for k,v in b.items():
            if isinstance(v,str):assert a[k]==v
            else:check(float(a[k]),v,1.e-8)

def basis_check(path):
    matrix=read('design_matrix.json')['settings']
    with np.load(path,allow_pickle=False) as data:
        D,fit=data['D'],data['fit']
    assert list(D.shape)==matrix['shared'] and sha(D.tobytes())==matrix['shared_hash']
    assert sha(fit.tobytes())==matrix['rows']['fit_rows']
    X=np.zeros((151,7,98))
    X[:,:,:14]=D[:,:,:14]
    for j in range(7):
        X[:,j,14+12*j:26+12*j]=D[:,j,14:]
    assert list(X.shape)==matrix['separate'] and sha(X.tobytes())==matrix['separate_hash']
    z=np.random.default_rng(7703).normal(size=26)
    np.testing.assert_allclose(D @ z,X @ np.r_[z[:14],np.tile(z[14:],7)],atol=1.e-9)

def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true',help='Write derived result tables before checking.')
    p.add_argument('--basis',type=Path,help='Optional synthetic_windows.npz from the reconstruction diagnostic.')
    args=p.parse_args()
    if args.basis:basis_check(args.basis)
    keys,pairs=load_pairs()
    tables=summarize(keys,pairs)
    for name,rows in tables.items():verify_table(name,rows,args.write)
    for t in tables['contrasts']:
        if t['profile']=='S+H1' and t['metric'] in ('cost','downtime_h','in_service_excursions','pooled_excursions_pct'):
            print(t['metric'],*[round(float(t[k]),6) for k in ('shared','separate','delta','lo','hi')])
    print('480 complete paired cycles. All checks passed.')

if __name__=='__main__':
    main()
