"""Collect the unchanged V14 policy trajectory before calculating shadow predictions."""
from pathlib import Path
import os,sys,hashlib,json,datetime as dt,inspect,time,copy
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
engine=root.parent/'engine_b'
sys.path.insert(0,str(engine))
os.chdir(root)
import numpy as np
os.chdir(engine)
import replay as R
os.chdir(root)
from c5_v004_equipment_actions import effective_load_in_domain
m=R.m
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def frozen():
    sources=[root/'protocol.md',root/'record14.py',engine/'replay.py',engine/'guard_c5_v004.py',*engine.glob('c5_v004*.py'),*engine.glob('*_frozen.json')]
    checks={str(p.relative_to(root.parent)).replace('\\','/'):digest(p) for p in sources}
    p=root/'coverage_lock.json'
    if not p.exists():
        assert not list((root/'raw').glob('*.json'))
        p.write_text(json.dumps({'at':dt.datetime.now().astimezone().isoformat(),'sha256':checks},indent=2),'utf8')
    assert json.loads(p.read_text('utf8'))['sha256']==checks

def make_suite(smoke=False):
    base=35179000 if smoke else 35170000
    f=R.generate_episode_suite_v4
    s=inspect.getsource(f)
    key='"test_v004_fresh": (70000, {"independent": 30, "coupled": 45, "sensor_bias": 30, "corrupted_unknown": 15}),'
    assert s.count(key)==1
    s=s.replace(key, '"test_v004_fresh": ('+str(base)+', {"independent": 30, "coupled": 30, "sensor_bias": 30, "corrupted_unknown": 30}),')
    ns=f.__globals__.copy()
    exec('from __future__ import annotations\n'+s,ns)
    suite=ns[f.__name__]('test_v004_fresh')
    for i,ep in enumerate(suite):
        assert ep.seed==base+7+31*i
        assert ep.scenario_type==('independent','coupled','sensor_bias','corrupted_unknown')[i//30]
    return suite

def encode(v):
    if isinstance(v,np.ndarray):return v.tolist()
    return v.item()

def run_one(ep):
    recs=[]
    f=m.MGDIP4DFilterV4
    en=m.ThermalMaintEnvV4
    upd=f.update_with_observation
    prop=f.propagate_after_step
    step=en.step
    obs=en._current_observation
    current={}
    def observed(obj):
        v=obs(obj)
        t=v['step']
        assert t==len(recs)
        if t==0:
            assert v['window'] is not None
        recs.append(dict(step=t,obs_load=v['obs_load']))
        return v
    def update(obj,x,var,u):
        row=recs[-1]
        assert row['obs_load']==u and 'x' not in row
        row.update(x=x.copy(),variance=np.diag(var).copy())
        return upd(obj,x,var,u)
    def execute(obj,action):
        row=recs[-1]
        assert ('x' in row)==(row['obs_load'] is not None)
        v,q,done=step(obj,action)
        assert q['step']==row['step']
        assert not q['budget_overrun_attempted']
        assert not (q['exec_rh_level']==1 and q['exec_lp_level']>=2)
        row.update(mode=q['mode'],rh=int(q['exec_rh_level']),lp=int(q['exec_lp_level']),crh=int(q['completed_rh_level']),
            clp=int(q['completed_lp_level']),hours=float(q['active_hours']),load=float(q['u_eff_mw']),command=float(q['u_cmd_mw']),
            derate=int(q['exec_derate_idx']),before=q['d_before'].copy(),after=q['d_after'].copy(),cost=float(q['econ_step_cost']))
        if row['hours']>0:
            assert row['hours']==72 and abs(effective_load_in_domain(row['command'],row['derate'])-row['load'])<1e-10
        current['row']=row
        return v,q,done
    def propagate(obj,*args):
        row=current.pop('row')
        row.update(level=obj.level.copy(),P=obj.P.copy(),drift=obj.drift.copy())
        ans=prop(obj,*args)
        row.update(level_after=obj.level.copy(),P_after=obj.P.copy(),drift_after=obj.drift.copy())
        return ans
    en._current_observation=observed
    f.update_with_observation=update
    en.step=execute
    f.propagate_after_step=propagate
    try:
        summary=R.run((copy.deepcopy(ep),16.,'full'))
    finally:
        en._current_observation=obs
        f.update_with_observation=upd
        en.step=step
        f.propagate_after_step=prop
    assert summary['budget_ledger_abs_err']<1e-7 and summary['budget_overrun_attempts']==0
    assert len(recs)==48 and abs(sum(t['cost'] for t in recs)-summary['econ_cost'])<1e-7
    for i,row in enumerate(recs):
        if i>0:
            prev=recs[i-1]
            assert ('x' in row)==(prev['hours']>0 and prev['mode']!='in_service_end_interlock')
            if row['obs_load'] is not None:assert abs(row['obs_load']-prev['load'])<1e-10
            assert np.array_equal(prev['after'],row['before'])
            if 'x' not in row:
                assert np.array_equal(prev['P_after'],row['P'])
                assert np.array_equal(prev['level_after'],row['level'])
    return {'seed':ep.seed,'scenario':ep.scenario_type,'summary':summary,'trace':recs}

def main():
    smoke='--smoke' in sys.argv
    if not smoke:frozen()
    dst=root/('smoke' if smoke else 'raw')
    dst.mkdir(exist_ok=True)
    suite=make_suite(smoke)
    started=time.time()
    for k,ep in enumerate(suite):
        if smoke and k not in (0,30,60,90):continue
        f=dst/(str(ep.seed)+'.json')
        if f.exists() and not smoke:
            val=json.loads(f.read_text('utf8'))
            assert val['seed']==ep.seed and len(val['trace'])==48
            continue
        report=run_one(ep)
        tmp=f.with_suffix('.part')
        tmp.write_text(json.dumps(report,default=encode,separators=(',',':'),allow_nan=False),'utf8')
        tmp.replace(f)
        print(dt.datetime.now().isoformat(),k+1,ep.seed,ep.scenario_type,round(time.time()-started,1),flush=True)
    if not smoke:
        assert len(list(dst.glob('*.json')))==120
        frozen()
        print('PASS: complete 120-history independent cohort.')
if __name__=='__main__':main()