"""Frozen K on the complete validation design. Run python -B run_k.py freeze, then launch."""
from pathlib import Path
import csv,os,sys,subprocess,time,hashlib,copy,json,inspect,datetime as dt,gzip
sys.dont_write_bytecode=True
assert __debug__
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ENG=ROOT/'engine_b'
REF=ROOT/'holdout'
OUT=HERE/'records'
LOCK=HERE/'protocol_lock.json'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
for k in ('TMP','TEMP','TMPDIR','TORCH_HOME','NUMBA_CACHE_DIR'):os.environ[k]=str(HERE)
sys.path[:0]=[str(ROOT),str(ENG)]
def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,z):
    with p.open('x',encoding='utf8') as f:json.dump(z,f,indent=2)
def text(p):return json.loads(p.read_text('utf8'))
def inputs():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in [HERE/'protocol.md',HERE/'run_k.py',ROOT/'panel_b.py',REF/'protocol.md',REF/'run_budget14.py',REF/'design.csv',*[x for x in sorted(ENG.iterdir()) if x.suffix in {'.py','.csv','.npz','.json'}]]}
def upstream():
    import guard_c5_v004 as guard
    return {k:v['sha256'] for k,v in guard.verify_upstream_assets().items()}
def verify():
    m=text(LOCK)
    assert m['sha256']==inputs()
    return sha(LOCK)
def design():
    expected=['independent']*30+['coupled']*45+['sensor_bias']*30+['corrupted_unknown']*15
    with (REF/'design.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
    assert len(r)==720
    for n,row in enumerate(r):
        j,i=divmod(n,120);b=37170000+100000*j
        assert row==dict(block=str(j+1),base=str(b),i=str(i),seed=str(b+31*i+7),stratum=expected[i])
    return r
def freeze():
    assert not LOCK.exists() and not OUT.exists()
    design()
    save(LOCK,dict(utc=utc(),sha256=inputs(),upstream=upstream(),profiles=['S','H'],cycles=1440,budget=16.,fee=1.45,surcharge=3.,terminal=[10.,10.,11.,12.],arm='K',workers=4))
    print('Frozen',utc(),verify(),flush=True)
def file(block,i,p):return OUT/f'{block}_{i:03d}_{p}.json.gz'
def worker(k):
    locked=verify()
    assert 0<=k<4 and upstream()==text(LOCK)['upstream']
    table=design()
    os.chdir(ENG)  # replay.py reads the frozen JSON files by relative path.
    import panel_b as panel
    def key():return dict(price=3.,terminal=[10.,10.,11.,12.])
    panel.check_key=key
    proc=panel.Process()
    os.chdir(HERE)
    assert len(proc.u)==48
    original=proc.full
    step0=proc.env.ThermalMaintEnvV4.step
    def call(obj,**kw):
        assert kw['lambda_B']==3. and list(kw['w_term'])==[10.,10.,11.,12.]
        assert kw['enable_derating'] and kw['enable_grouping']
        assert kw['env_state']['remaining_steps']==48-len(trace)
        action=original(obj,**kw)
        decisions.append([float(kw['budget_rem']),str(action['solver_status'])])
        return action
    proc.full=call
    def step(obj,action):
        ob,info,done=step0(obj,action)
        assert len(trace)==info['step'] and len(decisions)==len(trace)+1
        keys='step mode u_cmd_mw u_eff_mw active_hours downtime_h exec_rh_level exec_lp_level exec_sen exec_derate_idx completed_rh_level completed_lp_level budget_rem_after direct_cost interlock_cost downtime_cost derate_cost op_degrad_cost econ_step_cost physical_violated g_min interlock_trip'.split()
        x={a:info[a] for a in keys}
        x.update(planner_balance=decisions[-1][0],solver=decisions[-1][1],obs_mw=proc.obs[len(trace)])
        trace.append(x)
        return ob,info,done
    proc.env.ThermalMaintEnvV4.step=step
    fn=proc.R.generate_episode_suite_v4
    src=inspect.getsource(fn)
    assert src.count('(70000,')==1
    for j in range(6):
        base=37170000+j*100000;group=fn.__globals__.copy()
        exec('from __future__ import annotations\n'+src.replace('(70000,',f'({base},'),group)
        eps=group[fn.__name__]('test_v004_fresh')
        for i in range(k,120,4):
            row=table[j*120+i]
            for p in ('S','H'):
                path=file(j+1,i,p)
                if path.exists():
                    with gzip.open(path,'rt',encoding='utf8') as f:old=json.load(f)
                    assert old['lock']==locked and old['profile']==p and old['seed']==int(row['seed']) and len(old['periods'])==48
                    continue
                t0=time.monotonic()
                trace=[];decisions=[]
                ep=copy.deepcopy(eps[i])
                assert ep.seed==int(row['seed']) and ep.scenario_type==row['stratum']
                z=proc.one(ep,p,'K',16.,1.45,j+1,i,'fixed')
                assert len(trace)==len(decisions)==48 and z['arm']=='K'
                assert all(h['u_cmd_mw']==ep.load_schedule_mw[h['step']] for h in trace)
                for q in ('trace','ledger','observed_mw','mean_solve_ms'):z.pop(q,None)
                z.update(lock=locked,periods=trace,input_hashes={a:hashlib.sha256(v.tobytes()).hexdigest() for a,v in vars(ep).items() if isinstance(v,proc.np.ndarray)})
                payload=json.dumps(z,default=lambda x:x.item(),allow_nan=False,separators=(',',':')).encode()
                tmp=path.with_suffix('.tmp')
                tmp.write_bytes(gzip.compress(payload,compresslevel=4,mtime=0));tmp.replace(path)
                print(utc(),j+1,i,p,round(time.monotonic()-t0,3),flush=True)
def launch(ks):
    verify(); OUT.mkdir(exist_ok=True)
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    jobs=[]
    for k in ks:
        with (HERE/f'worker{k}.log').open('a',encoding='utf8') as f:
            obj=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(HERE/'run_k.py'),'worker',str(k)],cwd=HERE,stdout=f,stderr=subprocess.STDOUT,creationflags=flags)
        print(utc(),k,obj.pid,flush=True)
        jobs.append(obj);time.sleep(.15)
    rc=[o.wait() for o in jobs];print('Exit',rc,utc(),flush=True)
    assert not any(rc)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='freeze':freeze()
    elif cmd=='launch':launch([int(k) for k in sys.argv[2:]] or range(4))
    elif cmd=='worker':worker(int(sys.argv[2]))
    else:raise ValueError(cmd)
