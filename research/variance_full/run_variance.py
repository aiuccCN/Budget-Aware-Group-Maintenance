"""Generate only the missing cells in memory. Original sources are never written."""
import sys,os,datetime as dt,csv,copy,hashlib,inspect,subprocess,time,json,textwrap,gzip
from pathlib import Path
assert __debug__
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ENG=ROOT/'engine_b'
OLD=ROOT/'runs_b'
OUT=HERE/'records'
LOCK=HERE/'protocol_lock.json'
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
for k in ('TMP','TEMP','TMPDIR','NUMBA_CACHE_DIR','TORCH_HOME'):os.environ[k]=str(HERE)
sys.path[:0]=[str(ROOT),str(ENG)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):return json.loads(p.read_text('utf8'))
def source(b,j,kind):return OLD/f'ref_{kind}_14500_160_{b:02d}_{j}.jsonl'
def rows():
    for b in range(12):
        for j in range(5):
            for start,name in zip([0,30,75,105],['independent','coupled','sensor_bias','corrupted_unknown']):
                yield dict(block=b,worker=j,index=start+j,seed=32131007+10000*b+31*(start+j),scenario=name)
def hashes():
    old=read(OLD/'lock.json')['hashes']
    files=[HERE/'protocol.md',HERE/'design.csv',HERE/'run_variance.py',OLD/'lock.json',ROOT/'panel_b.py']
    files+=[x for x in sorted(ENG.iterdir()) if x.suffix in {'.py','.csv','.npz','.json'}]
    files+=[source(b,j,k) for k in 'GV' for b in range(12) for j in range(5)]
    for p in files:
        if p.parent==ENG or p.name=='panel_b.py':assert sha(p)==old[str(p.relative_to(ROOT))],p.name
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}
def upstream():
    import guard_c5_v004 as g
    return {k:v['sha256'] for k,v in g.verify_upstream_assets().items()}
def freeze():
    assert not LOCK.exists() and not OUT.exists()
    design=list(rows())
    assert len({r['seed'] for r in design})==240
    with (HERE/'design.csv').open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(design[0]));w.writeheader();w.writerows(design)
    with LOCK.open('x',encoding='utf8') as f:
        json.dump(dict(utc=utc(),sha256=hashes(),upstream=upstream(),nseed=240,profiles=['S','H'],original=['G','V'],additional=['P','Z'],workers=5,replication_block=0,reps=20000,bootstrap_seed=32131817),f,indent=2)
    print(utc(),sha(LOCK),flush=True)
def verify():
    m=read(LOCK)
    assert m['sha256']==hashes() and m['upstream']==upstream()
    return sha(LOCK)
def jsonbytes(obj):return json.dumps(obj,default=lambda x:x.item(),allow_nan=False,separators=(',',':')).encode()
def modified(fn,term):
    code=textwrap.dedent(inspect.getsource(fn))
    assert code.count(term)==1
    src=code.replace(term,'')
    assert '(r_m ** 2) * old_v' in src or '(rm ** 2) * old_v' in src
    ns=dict(fn.__globals__)
    exec('from __future__ import annotations\n'+src,ns)
    return ns[fn.__name__]
def job(worker):
    assert 0<=worker<5
    lock=verify()
    os.chdir(ENG)
    import panel_b
    proc=panel_b.Process()
    os.chdir(HERE)
    cls=proc.cls
    original=proc.full
    check=cls._nonlinear_verify_first_step
    alt_check=modified(check,' + r_v * (old_m ** 2 + old_v)')
    alt_solve=modified(original,' + rv * (old_m ** 2 + old_v)')
    for row in rows():
        if row['worker']!=worker:continue
        b,i=row['block'],row['index']
        ep=proc.suite(b)[i]
        assert row['seed']==ep.seed and row['scenario']==ep.scenario_type
        refs={}
        for k in 'GV':
            for line in source(b,worker,k).read_text('utf8').splitlines():
                z=json.loads(line)
                if z['seed']==ep.seed:refs[k,z['profile']]=z
        assert len(refs)==4
        for p in 'SH':
            for kind in ('GVPZ' if b==0 else 'PZ'):
                dest=OUT/f'{ep.seed}_{p}_{kind}.json.gz'
                if dest.exists():
                    z=json.loads(gzip.decompress(dest.read_bytes()))
                    assert z['lock']==lock and z['cell']==kind and z['seed']==ep.seed and z['profile']==p
                    continue
                ts=time.monotonic()
                parent='G' if kind in 'GP' else 'V'
                cls._nonlinear_verify_first_step=alt_check if kind in 'PZ' else check
                proc.full=alt_solve if kind in 'PZ' else original
                item=copy.deepcopy(ep)
                z=proc.one(item,p,parent,16.,1.45,b,i,'ref')
                assert proc.R.planner.ACTUAL_LOAD_STRESS and proc.env.OBS_TIMING=='previous_service'
                assert len(z['trace'])==len(z['ledger'])==len(z['observed_mw'])==48
                assert proc.np.array_equal(item.repair_z_shocks,ep.repair_z_shocks)
                z=json.loads(jsonbytes(z))
                ref=refs[parent,p]
                for q in ('arm','profile','study','scenario','seed','index','block','setup','budget_max'):assert z[q]==ref[q]
                z['lock']=lock;z['cell']=kind;z['source']=parent
                z['command']=item.load_schedule_mw[:48].tolist()
                z['recovery_hash']=hashlib.sha256(item.repair_z_shocks.tobytes()).hexdigest()
                z['process_hash']=hashlib.sha256(item.process_shocks.tobytes()).hexdigest()
                if kind in 'GV':
                    z['mismatch']=[q for q in ref if q!='mean_solve_ms' and z[q]!=ref[q]]
                tmp=dest.with_suffix('.tmp')
                tmp.write_bytes(gzip.compress(jsonbytes(z),compresslevel=3,mtime=0));tmp.replace(dest)
                print(utc(),b,i,p,kind,round(time.monotonic()-ts,3),flush=True)
def launch(ks):
    verify()
    OUT.mkdir(exist_ok=True)
    jobs=[]
    for k in ks:
        with (HERE/f'worker{k}.log').open('a',encoding='utf8') as f:
            q=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(HERE/'run_variance.py'),'worker',str(k)],cwd=HERE,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        jobs.append(q);print(utc(),k,q.pid,flush=True);time.sleep(.12)
    rc=[q.wait() for q in jobs];print('Exit',rc,utc(),flush=True);assert not any(rc)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='worker':job(int(sys.argv[2]))
    elif sys.argv[1]=='launch':launch([int(x) for x in sys.argv[2:]] or range(5))
    else:raise ValueError(sys.argv[1])
