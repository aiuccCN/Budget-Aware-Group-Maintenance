"""Pre-committed expansion of the static policy grid under the V14 engine.
python -B run_tuning.py freeze, followed by python -B local_workers.py
Archives support audit_tuning.py without the operator assets.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import copy, datetime as dt, hashlib, inspect, json, math, os, sys, time

sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
BASE=Path(__file__).resolve().parent
CORE=BASE.parent/'engine_b'
os.chdir(BASE)
NWORKERS=4
START=(34170000,34180000)
SCENARIOS=('independent','coupled','sensor_bias','corrupted_unknown')
IDX=tuple(i+off for i in range(10) for off in (0,30,75,105))
FEE=1.45
BUDGET=16.
def now():return dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dumps(x):return json.dumps(x,allow_nan=False,default=lambda v:v.item(),ensure_ascii=False,sort_keys=True,separators=(',',':'))
def read(f):return json.loads((BASE/f).read_text(encoding='utf8'))
def locked_write(f,txt):
    f=BASE/f
    if f.exists():
        if f.read_bytes()!=txt.encode('utf8'):raise RuntimeError('Immutable record changed: '+str(f))
        return
    tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_bytes(txt.encode('utf8'))
    tmp.replace(f)
def save(f,obj):locked_write(f,dumps(obj)+'\n')
def jsonl(f,rows):locked_write(f,''.join(dumps(x)+'\n' for x in rows))

def grid():
    out=[]
    for n,(price,scale,tilt) in enumerate(product([0.,.3,1.5,3.,4.5,6.,9.],[.2,.6,1.],[False,True]),1):
        mult=[.65,.65,1.1,1.1] if tilt else [1.]*4
        w=[z*scale*v for z,v in zip([10.,10.,11.,12.],mult)]
        out.append(dict(candidate=n,price=price,scale=scale,tilt=tilt,terminal=w))
    assert len(out)==42 and out[4]['price']==0 and out[22]['price']==3
    assert out[4]['terminal']==out[22]['terminal']==[10.,10.,11.,12.]
    return out

SOURCE=('run_tuning.py','protocol.md','local_workers.py','reconcile.py','audit_tuning.py')
MODEL=('replay.py','c5_v004_domain_and_physics.py','c5_v004_env_and_inheritance.py',
       'c5_v004_metrics_and_baselines.py','c5_v004_equipment_actions.py','c5_v004_static_planner_milp.py',
       'guard_c5_v004.py','init_terminal_cost_frozen.json','predictor_4d_frozen.json')
def fingerprint():
    return {key:sha(CORE/key) for key in MODEL}

def freeze():
    seeds=[[b+7+31*i for i in IDX] for b in START]
    assert len(set(seeds[0]+seeds[1]))==80
    cfg=dict(source={name:sha(BASE/name) for name in SOURCE},engine=fingerprint(),
             candidates=grid(),training=seeds[0],validation=seeds[1],indices=list(IDX),
             scenarios=list(SCENARIOS),budget=BUDGET,fee=FEE,workers=NWORKERS)
    if (BASE/'freeze.json').exists():
        cfg['created']=read('freeze.json')['created']
    else:
        assert not (BASE/'selection.json').exists() and not (BASE/'checkpoints').exists()
        cfg['created']=now().isoformat()
    save('freeze.json',cfg)
    return cfg

def suite(generator,base):
    src=inspect.getsource(generator)
    assert src.count('(70000,')==1
    scope=generator.__globals__.copy()
    exec('from __future__ import annotations\n'+src.replace('(70000,',f'({base},'),scope)
    items=scope['generate_episode_suite_v4']('test_v004_fresh')
    assert all(items[i].seed==base+7+31*i and items[i].scenario_type==SCENARIOS[j%4] for j,i in enumerate(IDX))
    return items

def prepare(smoke=False):
    global R,np,solver,original_step,cache
    if not smoke:assert fingerprint()==read('freeze.json')['engine']
    sys.path.insert(0,str(CORE))
    os.chdir(CORE)
    import numpy as np, replay as R
    os.chdir(BASE)
    R.m.torch.set_num_threads(1)
    R.m.SYSTEM_SPEC_V4['shutdown_fixed_direct_cost']=FEE
    R.planner.SYSTEM_SPEC_V4['shutdown_fixed_direct_cost']=FEE
    R.m._init_worker_objects()[2].c_shut=FEE
    solver=R.planner.RollingPhysicalCVaRMILPV4.solve
    original_step=R.m.ThermalMaintEnvV4.step
    cache={}

def run_one(key):
    stage,n,idx=key
    if (BASE/'pause.request').is_file():raise RuntimeError('Paused at checkpoint')
    cfg=grid()[n-1]
    raw=stage=='control'
    base=34190000 if stage=='smoke' else START[int(stage=='validation')]
    if base not in cache:
        cache[base]=suite(R.generate_episode_suite_v4,base)
    ep=cache[base][idx]
    meta=dict(stage=stage,seed=int(ep.seed),index=idx,scenario=ep.scenario_type,
              profile='S',setup=FEE,**cfg)
    file=BASE/'checkpoints'/f'{stage}_{n:02d}_{ep.seed}.json'
    if file.exists():
        row=read(file)
        assert all(row[k]==v for k,v in meta.items())
        return row
    start=time.monotonic()
    w=np.array(cfg['terminal'],dtype=float)
    trace=[]
    calls=[0,0]
    def fixed(obj,*args,**kw):
        assert not raw
        calls[0]+=1
        return cfg['price'],w.copy()
    def checked(obj,*args,**kw):
        assert kw['lambda_B']==cfg['price']
        if raw:assert kw['w_term'] is None
        else:assert np.array_equal(kw['w_term'],w)
        assert kw['enable_grouping'] and kw['enable_derating']
        calls[1]+=1
        return solver(obj,*args,**kw)
    def logged(env,action):
        result=original_step(env,action)
        obs,info,done=result
        trace.append([int(info['step']),str(info['mode']),int(info['exec_rh_level']),
            int(info['exec_lp_level']),int(info['exec_sen']),float(info['u_eff_mw']),
            float(info['econ_step_cost']),float(info['budget_rem_after']),
            int(info['physical_violated']),float(info['active_hours']),
            int(obs is not None and obs['window'] is not None)])
        return result
    R.m.InitTerminalCostCoordinatorV4.compute=fixed
    R.planner.RollingPhysicalCVaRMILPV4.solve=checked
    R.m.ThermalMaintEnvV4.step=logged
    R.stat=np.zeros(5,dtype=int)
    task=dict(ep=copy.deepcopy(ep),budget_max=BUDGET,
              method='Static-RH-MILP' if raw else 'Init-Terminal-Cost',
              pred_cfg=R.pred,coord_spec={'init_params':R.pars},
              ablation={'enable_derating':True,'enable_grouping':True,'recon_mode':'motif'})
    z=R.m._rollout_worker(task)['metrics']
    assert calls[1]>0 and calls[0]==(0 if raw else calls[1])
    assert z['budget_ledger_abs_err']<1.e-6 and not z['budget_overrun_attempts']
    assert len(trace)==48 and abs(math.fsum(x[6] for x in trace)-z['econ_cost'])<1e-7
    row=dict(**meta,**z,trace=trace,status=R.stat.tolist(),
             verified_solver_calls=calls[1],coordinator_calls=calls[0],
             wall_seconds=round(time.monotonic()-start,4))
    if stage=='smoke': return json.loads(dumps(row))
    save(file,row)
    return read(file)

def verify_cycle(record):
    trace=record['trace']
    assert len(trace)==48 and [x[0] for x in trace]==list(range(48))
    assert record['budget_max']==BUDGET and not record['budget_overrun_attempts']
    assert abs(math.fsum(record[k] for k in ['direct_cost','downtime_cost','op_degrad_cost','derate_cost','interlock_cost']) - record['econ_cost'])<1e-6
    assert abs(math.fsum(x[6] for x in trace)-record['econ_cost'])<1e-6
    funds=BUDGET
    for x in trace:
        funds-=[0.,.85,4.2,8.8][x[2]]+[0.,0.,5.6,11.2][x[3]]+.35*x[4]+FEE*(x[1]=='planned_outage_start')
        assert abs(x[7]-funds)<1e-6 and funds>=-1e-7
        assert x[10]==int(x[1]=='in_service' and x[0]<47)
        assert not (x[2]==1 and x[3]>=2)
    assert abs(funds-record['budget_rem_end'])<1e-6
    assert record['in_service_steps']+record['planned_outage_batches']+record['forced_standby_batches']==48
    assert record['verified_solver_calls']>0 and record['coordinator_calls']==(0 if record['stage']=='control' else record['verified_solver_calls'])

def mark(phase,done,total,start):
    dt_run=time.monotonic()-start
    info=dict(phase=phase,done=done,total=total,at=now().isoformat(),elapsed=round(dt_run,2),
              estimated_minutes_remaining=round(dt_run/max(1,done)*(total-done)/60,2))
    tmp=BASE/'progress.tmp'
    tmp.write_text(dumps(info)+'\n',encoding='utf8')
    tmp.replace(BASE/'progress.json')
    print(dumps(info),flush=True)

def batch(pool,keys,phase):
    records=[]
    start=time.monotonic()
    for k,row in enumerate(pool.map(run_one,keys,chunksize=1),1):
        verify_cycle(row)
        records.append(row)
        if k in (1,len(keys)) or k%40==0:mark(phase,k,len(keys),start)
    return records

def fit(pool):
    checks=batch(pool,[(stage,5,i) for i in IDX for stage in ['control','train']],'control')
    native=checks[::2]
    refs=checks[1::2]
    for a,b in zip(native,refs):
        assert a['seed']==b['seed'] and a['trace']==b['trace'],a['seed']
        assert abs(a['econ_cost']-b['econ_cost'])<1.e-8
    jsonl('default_control.jsonl',native)
    print('Native vs explicit defaults matched all 40 histories',flush=True)
    rest=batch(pool,[('train',j,i) for j in range(1,43) if j!=5 for i in IDX],'training')
    rows=sorted(refs+rest,key=lambda r:(r['candidate'],r['index']))
    assert len(rows)==len({(r['candidate'],r['seed']) for r in rows})==1680
    jsonl('train.jsonl',rows)
    ranking=[]
    for cfg in grid():
        sub=[r for r in rows if r['candidate']==cfg['candidate']]
        assert len(sub)==40 and {r['seed'] for r in sub}==set(read('freeze.json')['training'])
        ranking.append(dict(**cfg,mean=math.fsum(r['econ_cost'] for r in sub)/40.))
    ranking.sort(key=lambda r:(r['mean'],r['candidate']))
    chosen=grid()[ranking[0]['candidate']-1]
    lock=dict(freeze=sha('freeze.json'),training=sha('train.jsonl'),native=sha('default_control.jsonl'),
              ranking=ranking,chosen=chosen)
    lock['selected_at']=read('selection.json')['selected_at'] if Path('selection.json').exists() else now().isoformat()
    freeze()
    import reconcile
    reconcile.match_training(rows,native)
    lock['reconciliation']=sha('reconciliation.csv')
    save('selection.json',lock)
    print('Selection locked',dumps(chosen),flush=True)
    return lock

def validate(pool,lock):
    assert read('selection.json')==lock and lock['training']==sha('train.jsonl')
    ids=sorted({5,23,lock['chosen']['candidate']})
    rows=batch(pool,[('validation',n,i) for n in ids for i in IDX],'validation')
    assert len(rows)==len({(r['candidate'],r['seed']) for r in rows})==40*len(ids)
    assert {r['seed'] for r in rows}==set(read('freeze.json')['validation'])
    jsonl('validation.jsonl',rows)
    freeze()
    return dict(selection=sha('selection.json'),validation=sha('validation.jsonl'),settings=ids)


if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('smoke','freeze'):
        raise SystemExit('Use python -B local_workers.py to run the complete corrected experiment.')
    if sys.argv[1]=='smoke':
        prepare(True)
        record=run_one(('smoke',23,30))
        verify_cycle(record)
        print('Smoke pass',record['seed'],record['econ_cost'])
    else:
        print('Frozen',freeze()['created'],sha('freeze.json'))
