"""V14 prospective paired replays of a group-maintenance decision.

See protocol.md and README.md. Only the six files copied from the shared engine
run the process model. This wrapper instruments their unmodified public calls.
"""
import os,sys,time,inspect,hashlib,copy,json,csv,subprocess
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
OUT=HERE/'records'
LOCK=HERE/'protocol_lock.json'
BASES=tuple(37170000+100000*j for j in range(6))
STRATA=['independent']*30+['coupled']*45+['sensor_bias']*30+['corrupted_unknown']*15
NWORK=8
MODES=('observed1','observed2')
OPTIONAL=()
ENGINE=('c5_v004_domain_and_physics.py','c5_v004_env_and_inheritance.py','c5_v004_equipment_actions.py',
        'c5_v004_metrics_and_baselines.py','c5_v004_static_planner_milp.py','guard_c5_v004.py')
CONFIG=('predictor_4d_frozen.json','init_terminal_cost_frozen.json','fixed_rules.json','observed1.csv','observed2.csv')
CRITICAL=ENGINE+CONFIG+('protocol.md','run_budget14.py','design.csv')
EPS=1.e-7
STANDBY=('protection_interlock_trip','forced_standby_continue','hardware_interlock_trip','hardware_standby_continue')
ACTIVE=('in_service','in_service_end_interlock')
OFF=('planned_outage_start','planned_outage_continue')
COLS='t mode rh lp sensor ledger_after period_cost lp_completed rh_completed online_margin raw_physical_flag planner_balance next_window active_h effective_mw lp_recovery3 lp_recovery4 penalty'.split()
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():
    return datetime.now(timezone.utc).isoformat()
def read(p):
    return json.loads(Path(p).read_text('utf8'))
def freeze():
    assert not LOCK.exists() and not OUT.exists()
    for p in ENGINE:
        assert digest(HERE/p)==digest(HERE.parent/'engine_b'/p),p
    import guard_c5_v004 as guard
    inputs=guard.verify_upstream_assets()
    with (HERE/'design.csv').open('w',encoding='utf8',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['block','base','i','seed','stratum'])
        for k,base in enumerate(BASES,1):
            for i,st in enumerate(STRATA): w.writerow([k,base,i,base+31*i+7,st])
    freeze=dict(locked_at_utc=utc(),n=720,modes=MODES,workers=NWORK,offsets=BASES,
                files={p:digest(HERE/p) for p in CRITICAL},
                input_sha256={k:v['sha256'] for k,v in inputs.items()})
    LOCK.write_text(json.dumps(freeze,indent=2),encoding='utf8')
    print('Frozen',freeze['locked_at_utc'],digest(LOCK))
def verify():
    lock=read(LOCK)
    assert set(lock['files'])==set(CRITICAL)
    for k,h in lock['files'].items():assert digest(HERE/k)==h,k
    return lock
def suite(base):
    import c5_v004_env_and_inheritance as sim
    generator=sim.generate_episode_suite_v4
    source=inspect.getsource(generator)
    assert source.count('(70000,')==1
    scope=generator.__globals__.copy()
    exec('from __future__ import annotations\n'+source.replace('(70000,',f'({base},'),scope)
    episodes=scope[generator.__name__]('test_v004_fresh')
    assert len(episodes)==120 and all(ep.seed==base+31*i+7 and ep.scenario_type==STRATA[i] for i,ep in enumerate(episodes))
    return episodes
def init():
    import numpy as np
    import c5_v004_metrics_and_baselines as m
    import c5_v004_static_planner_milp as milp
    m.torch.set_num_threads(1)
    return np,m,milp,read(HERE/CONFIG[0]),read(HERE/CONFIG[1])['params'],read(HERE/CONFIG[2])
def simulate(ep,mode,ctx):
    np,m,planner,pred,params,rules=ctx
    from scipy.optimize import Bounds
    rawmilp=planner.milp
    rawsolve=m.RollingPhysicalCVaRMILPV4.solve
    rawcompute=m.InitTerminalCostCoordinatorV4.compute
    rawpredict=m.MGDIP4DFilterV4.predict_multi_step
    rawstep=m.ThermalMaintEnvV4.step
    def optimize(*a,**kw):
        nonlocal last_model
        assert not a
        kw['options']=dict(kw['options'],time_limit=3.)
        res=rawmilp(**kw)
        statuses[int(res.status)]+=1
        last_model=kw
        return res
    def alternate(model,now_joint):
        # Never relax any bounds. Fix opposite first action in the same
        # optimization problem, retaining all other first-period obligations.
        assert model is not None
        bounds=model['bounds']
        lo,hi=bounds.lb.copy(),bounds.ub.copy()
        want=np.array([0,int(not now_joint),0,1,0],float)
        if (want<lo[:5]-1.e-10).any() or (want>hi[:5]+1.e-10).any(): return -1
        lo[:5]=hi[:5]=want
        alt=rawmilp(**dict(model,bounds=Bounds(lo,hi),options=dict(model['options'])))
        if alt.status==0: assert alt.success and alt.x is not None and np.max(np.abs(alt.x[:5]-want))<=1.e-6
        return int(alt.status)
    def compute(obj,d_hat,budget_rem,rem_steps):
        nonlocal coordinator_budget
        coordinator_budget=effective_budget(budget_rem,48-rem_steps)
        if mode=='fixed':return 0.,None
        return rawcompute(obj,d_hat,coordinator_budget,rem_steps)
    def effective_budget(bal,t):
        if arm=='L' and trigger is not None and t>trigger['s']:
            assert bal>=4.2-EPS
            return max(0.,float(bal)-4.2)
        return float(bal)
    def predict(obj,*a,**kw):
        nonlocal flt
        flt=obj
        return rawpredict(obj,*a,**kw)
    def get_decision(kw,solver,action,t,b):
        # Copy filter to compute the optional diagnostic rule from the
        # published horizon. No observed recovery or future state is read.
        assert np.allclose(flt.level,kw['d_now'])
        n=46-t
        f=copy.deepcopy(flt)
        d=[float(v) for v in kw['d_now']]
        u=float(max(kw['u_plan_mw'][:min(5,48-t)]))
        f.propagate_after_step(0,2,0.,u)
        projected=rawpredict(f,np.full(n,u),horizon_H=n)[0]
        margins=solver.op.predict_steady_physical_and_jacobian(projected[-1],u,d_hp_unk=0.)['g_margins']
        er,el=float(min(margins[:3])),float(min(margins[3:6]))
        dec=dict(s=t,N=n,B=b,d1=d[0],d2=d[1],d3=d[2],d4=d[3],RH=max(d[:2]),peak=u,
                 endRH=er,endLP=el,M=er-el,Natural=int(action['rh_level']==0),sensor=int(action['a_sen']))
        for name in ['Time','Reheater','Difference']:
            rule=rules[name]
            dec[name]=int(rule['sign']*dec[rule['var']]<=rule['cut'])
        dec['Both']=dec['Time']*dec['Reheater']
        return dec
    def solve(solver,**kw):
        nonlocal trigger,last_model
        t=48-int(kw['env_state']['remaining_steps'])
        assert t==len(events)
        kw['budget_rem']=effective_budget(kw['budget_rem'],t)
        assert abs(kw['budget_rem']-coordinator_budget)<EPS
        plan_budget.append(kw['budget_rem'])
        # Saved first actions avoid repeated solves on the identical prefix.
        # All state estimates and forecasts are recalculated and checked.
        h=hashlib.sha256()
        for k in ('d_now','var_now','d_f','var_f','u_plan_mw','budget_rem','lambda_B','w_term'):
            if kw[k] is not None:h.update(np.asarray(kw[k],dtype=float).tobytes())
        gates=kw['c4_info']
        h.update(str(tuple(bool(gates[k]) for k in ('allow_lp_offline','allow_rh_offline','unknown_flagged','sensor_bias_detected'))).encode())
        h.update(repr(sorted(kw['env_state'].items())).encode())
        if arm!='natural' and t<=trigger['s']:
            assert fingerprint[t]==h.digest()
            original=copy.deepcopy(orders[t])
            if t==trigger['s']:
                assert original['lp_level']==2 and original['rh_level'] in (0,2)
                original.update(rh_level=2 if arm=='G' else 0,solver_status='paired_first_action')
            return original
        last_model=None
        action=rawsolve(solver,**kw)
        if arm=='natural' and trigger is None:
            fingerprint.append(h.digest())
            orders.append(copy.deepcopy(action))
            if action['lp_level']==2 and action['rh_level'] in (0,2):
                b=kw['budget_rem']-.35*int(action['a_sen'])
                joint=bool(action['rh_level']==2)
                outcome='passed'
                status=None
                if mode=='fixed' and not joint:outcome='fixed_not_joint'
                elif not gates['allow_lp_offline'] or gates['unknown_flagged']:outcome='lp_or_anomaly_gate'
                elif not(14.10-1.e-8<=b<18.30-1.e-8 and t<=44):outcome='balance_or_time'
                elif not (gates['allow_rh_offline'] or max(kw['d_now'][:2])>=.35):outcome='rh_gate'
                elif action.get('solver_status')!='milp_nonlinear_verified':outcome='not_verified_plan'
                else:
                    assert not action['interlock_trip'] and int(action['derate_idx'])==0
                    status=alternate(last_model,joint)
                    if status!=0:outcome='alternate_unavailable'
                screening.append(dict(t=t,rh=int(action['rh_level']),N=46-t,B=b,outcome=outcome,alt_status=status))
                if outcome=='passed':
                    trigger=get_decision(kw,solver,action,t,b)
        return action
    def step(env,action):
        obs,info,done=rawstep(env,action)
        t=int(info['step'])
        assert len(events)==t
        mode_name=info['mode']
        online=mode_name in ACTIVE
        next_window=int(obs['window'] is not None) if obs is not None else -1
        if mode_name in STANDBY and not done:assert next_window==0
        events.append([t,mode_name,int(info['exec_rh_level']),int(info['exec_lp_level']),int(info['exec_sen']),
            float(info['budget_rem_after']),float(info['econ_step_cost']),int(info['completed_lp_level']),
            int(info['completed_rh_level']),float(info['g_min']) if online else None,int(info['physical_violated']),
            plan_budget[t],next_window,float(info['active_hours']),float(info['u_eff_mw']),
            float(info['eta_realized'][2]),float(info['eta_realized'][3]),float(info['interlock_cost'])])
        return obs,info,done
    last_model=None
    coordinator_budget=None
    trigger=None
    flt=None
    screening=[]
    fingerprint=[]
    orders=[]
    result={}
    try:
        m.RollingPhysicalCVaRMILPV4.solve=solve
        m.ThermalMaintEnvV4.step=step
        m.InitTerminalCostCoordinatorV4.compute=compute
        m.MGDIP4DFilterV4.predict_multi_step=predict
        planner.milp=optimize
        for arm in ('natural','G','D','L'):
            if arm!='natural':
                if trigger is None:break
                if (arm=='G' and trigger['Natural']==0) or (arm=='D' and trigger['Natural']==1):continue
            events=[]
            plan_budget=[]
            statuses=Counter()
            data=m._rollout_worker(dict(ep=ep,budget_max=16.,method='Init-Terminal-Cost',
                       pred_cfg=pred,coord_spec=dict(init_params=params),ablation=dict(enable_derating=True)))
            z=data['metrics']
            s=trigger['s'] if trigger else -1
            label=arm if arm!='natural' else ('D' if trigger and trigger['Natural'] else 'G')
            assert label not in result and ep.scenario_type==data['scenario_type']
            assert len(plan_budget)==len(events)==48
            online=[r for r in events if r[1] in ACTIVE]
            planned=[r for r in events if r[1] in OFF]
            standby=[r for r in events if r[1] in STANDBY]
            assert len(planned)+len(standby)+len(online)==48
            assert len(online)==z['in_service_steps'] and len(standby)==z['forced_standby_batches'] and len(planned)==z['planned_outage_batches']
            assert abs(sum(r[6] for r in events)-z['econ_cost'])<EPS
            assert abs(sum(z[a] for a in ('direct_cost','downtime_cost','op_degrad_cost','derate_cost','interlock_cost'))-z['econ_cost'])<EPS
            assert abs(z['direct_cost']+z['budget_rem_end']-16.)<EPS
            assert not z['budget_overrun_attempts'] and z['budget_ledger_abs_err']<EPS
            exc=sum(r[9]<0 for r in online)
            blocked=sum(r[1].startswith('hardware') for r in standby)
            assert exc==sum(r[10] for r in online)==z['phys_viol_steps']-blocked
            assert bool(exc)==(z['min_g_in_service']<0)
            assert abs(min(r[9] for r in online)-z['min_g_in_service'])<EPS
            err=max(abs(r[11]-(events[t-1][5] if t else 16.)+(4.2 if arm=='L' and t>s else 0.)) for t,r in enumerate(events))
            assert err<EPS
            z.update(trigger=s,stratum=ep.scenario_type,online_exc=exc,blocked_starts=blocked,planner_budget_error=err,
                later_lp_completed=sum(r[7]==2 for r in events[s+2:]) if trigger else -1,
                later_rh_starts=sum(r[2]>=2 for r in events[s+2:]) if trigger else -1,
                locked_calls=47-s if label=='L' else 0,
                hours=72*(len(planned)+len(standby)),net=z['econ_cost']-z['interlock_cost'],
                **{'status_'+str(i):statuses[i] for i in range(5)})
            result[label]=dict(metrics=z,trace=events)
            if trigger:
                assert events[s][2:4]==([2,2] if label=='G' else [0,2])
                assert events[s+1][7]==2 and events[s][1]=='planned_outage_start' and events[s+1][1]=='planned_outage_continue'
                assert abs(events[s][5]-trigger['B']+(11.25 if label=='G' else 7.05))<EPS
                assert abs(events[s+2][11]-trigger['B']+(7.05 if label=='D' else 11.25))<EPS
        if trigger:
            s=trigger['s']
            j,d,l=(result[k]['trace'] for k in 'GDL')
            assert j[:s]==d[:s]==l[:s]
            assert j[s+1][15:17]==d[s+1][15:17]==l[s+1][15:17]
            assert all(a[:11]+a[12:]==b[:11]+b[12:] for a,b in zip(d[:s+2],l[:s+2]))
            assert min(r[5] for r in l[s:])>=4.20-EPS
    finally:
        m.RollingPhysicalCVaRMILPV4.solve=rawsolve
        m.ThermalMaintEnvV4.step=rawstep
        m.InitTerminalCostCoordinatorV4.compute=rawcompute
        m.MGDIP4DFilterV4.predict_multi_step=rawpredict
        planner.milp=rawmilp
    result['decision']=trigger
    result['screen']=screening
    return result
def tojson(x):
    return json.dumps(x,default=lambda v:v.item(),allow_nan=False,separators=(',',':'))
def context_check():
    import guard_c5_v004 as guard
    assert {k:v['sha256'] for k,v in guard.verify_upstream_assets().items()}==verify()['input_sha256']
def worker(k,optional=False):
    context_check()
    context=init()
    lock=digest(LOCK)
    for block,base in enumerate(BASES,1):
        ep_list=suite(base)
        for i in range(k,120,NWORK):
            ep=ep_list[i]
            for mode in (OPTIONAL if optional else MODES):
                if mode in MODES:
                    np=context[0]
                    with (HERE/(mode+'.csv')).open(encoding='utf-8-sig') as f:cmd=np.array([float(r['u_mw_sim']) for r in csv.DictReader(f)])
                    assert len(cmd)==48 and np.all((cmd>=1.080)&(cmd<=1.210))
                    ep=copy.deepcopy(ep_list[i])
                    ep.load_schedule_mw=np.pad(cmd,(0,len(ep.load_schedule_mw)-48),mode='edge')
                target=OUT/mode/f'block{block}'
                target.mkdir(exist_ok=True,parents=True)
                file=target/f'{i:03}.json'
                if file.exists():
                    old=read(file)
                    assert old['seed']==ep.seed and old['lock_sha256']==lock and old['mode']==mode
                    continue
                start=time.perf_counter()
                record=dict(block=block,i=i,seed=ep.seed,stratum=ep.scenario_type,lock_sha256=lock,mode=mode)
                record.update(simulate(ep,mode,context))
                tmp=file.with_suffix('.tmp')
                tmp.write_text(tojson(record),encoding='utf8')
                tmp.replace(file)
                print(utc(),mode,block,i,ep.seed,round(time.perf_counter()-start,2),flush=True)
def progress():
    verify()
    for mode in MODES+OPTIONAL:
        counts=[len(list((OUT/mode/f'block{b}').glob('*.json'))) for b in range(1,7)]
        print('Progress',utc(),mode,counts,sum(counts),'of',720,flush=True)
def smoke():
    assert not LOCK.exists()
    context=init()
    episodes=suite(33160000)
    for idx in (0,30,75,105):
        for mode in MODES:
            start=time.perf_counter()
            r=simulate(episodes[idx],mode,context)
            tojson(r)
            print('Pilot',idx,mode,'checked',len(r)-2,'trajectory records',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    os.chdir(HERE)
    assert __debug__
    command=sys.argv[1] if len(sys.argv)>1 else 'progress'
    if command=='freeze':freeze()
    elif command=='progress':progress()
    elif command=='smoke':smoke()
    elif command in ('worker','workerH'):worker(int(sys.argv[2]),command=='workerH')
    elif command in ('run','runH'):
        verify()
        OUT.mkdir(exist_ok=True)
        extra=command=="runH"
        if extra:assert all(len(list((OUT/mode).glob("block*/*.json")))==720 for mode in MODES)
        jobs=[]
        print('Starting',utc(),flush=True)
        for k in range(NWORK):
            with (OUT/f'{command}_worker{k}.log').open('a',encoding='utf8') as log:
                jobs.append(subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(Path(__file__).resolve()),'workerH' if extra else 'worker',str(k)],
                    cwd=HERE,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)))
        codes=[job.wait() for job in jobs]
        progress()
        assert not any(codes),codes
        assert all(len(list((OUT/mode).glob('block*/*.json')))==720 for mode in (OPTIONAL if extra else MODES))
        print('Complete',utc(),flush=True)
    else:raise ValueError(command)
