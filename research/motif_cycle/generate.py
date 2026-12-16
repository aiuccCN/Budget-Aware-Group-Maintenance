"""One exploratory arm on the archived V14b paired seeds. Local upstream assets required."""
from pathlib import Path
import collections, copy, csv, datetime, hashlib, json, os, sys, time
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[v]='1'
sys.dont_write_bytecode=True
if os.name=='nt':
    import ctypes as c
    win=c.WinDLL('kernel32',use_last_error=True)
    win.GetCurrentProcess.restype=c.c_void_p
    win.SetPriorityClass.argtypes=[c.c_void_p,c.c_uint]
    assert win.SetPriorityClass(win.GetCurrentProcess(),0x00004000)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUN=ROOT/'runs_b'
sys.path.insert(0,str(ROOT))
import panel_b as panel
import numpy as np

def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def write(p,v):
    p.write_text(json.dumps(v,sort_keys=True,indent=2,ensure_ascii=False),encoding='utf8')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def fingerprint(x):
    return hashlib.sha256(x.tobytes(order='C')).hexdigest()
def require_lock(p,v):
    if p.exists():
        assert read(p)['settings']==v
    else:
        write(p,dict(created=now(),settings=v))

def samples():
    for b in range(12):
        for j in range(5):
            yield b,j,f'ref_G_14500_160_{b:02}_{j}.jsonl'

def records(p):
    return [json.loads(x) for x in p.read_text('utf8').splitlines()]

def reference():
    rows={}
    for b,j,name in samples():
        cases=records(RUN/name)
        assert len(cases)==8
        for r in cases:
            key=(r['block'],r['index'],r['profile'])
            assert r['block']==b and r['index']-j in (0,30,75,105)
            assert r['seed']==32131000+10000*b+31*r['index']+7
            assert key not in rows and r['profile'] in ('S','H')
            assert r['study']=='ref' and r['arm']=='G' and r['setup']==1.45 and r['budget_max']==16.
            rows[key]=r
    assert len(rows)==480
    return rows

def lock_inputs():
    lock=read(RUN/'lock.json')
    for name,val in lock['hashes'].items():
        assert digest(ROOT/name)==val,name
    paths=[HERE/'protocol.md',HERE/'generate.py',RUN/'lock.json',ROOT/'motif'/'frozen.json',
           ROOT/'motif'/'synthetic_windows.npz']+[RUN/p for _,_,p in samples()]
    require_lock(HERE/'design.json',dict(hashes={p.relative_to(ROOT).as_posix():digest(p) for p in paths},
        engine=lock['hashes'],sample={'profiles':['S','H'],'seeds':240,'cycles':480,'periods':48,
        'budget':16,'setup':1.45,'new_arm':'separate','contrast':'separate minus shared',
        'bootstrap_seed':41417,'resamples':20000}))

def separate_design(D):
    assert D.shape==(151,7,26)
    X=np.zeros((151,7,98),dtype=D.dtype)
    X[:,:,:14]=D[:,:,:14]
    for j in range(7):
        assert np.count_nonzero(D[:,j,[k for k in range(14) if k not in (j,j+7)]])==0
        X[:,j,14+j*12:26+j*12]=D[:,j,14:]
    collapse=np.zeros((98,26))
    collapse[:14,:14]=np.eye(14)
    collapse[14:,14:]=np.tile(np.eye(12),(7,1))
    assert np.array_equal(X@collapse,D)
    return X

def compare(x,y):
    if isinstance(x,list):
        assert len(x)==len(y)
        return max((compare(i,j) for i,j in zip(x,y)),default=0.)
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        return max(compare(x[k],y[k]) for k in x if k!='mean_solve_ms')
    if isinstance(x,(float,int)):
        assert abs(x-y)<=1e-7,(x,y)
        return float(abs(x-y))
    assert x==y,(x,y)
    return 0.

class Cycle:
    def __init__(self):
        self.proc=panel.Process()
        self.proc.R.m.torch.set_num_threads(1)
        self.rec=self.proc.R.m._init_worker_objects()[1].recon
        rec=self.rec
        fit=self.proc.env.Fit
        from guard_c5_v004 import UPSTREAM_FROZEN_ASSETS as assets
        origin=read(ROOT/'motif'/'frozen.json')['hashes']
        assert digest(Path(fit.__file__))==origin['c4v011_fit.py']
        for key,p in assets.items():
            if key.startswith(('ch2','ch4')):
                assert digest(p)==origin[key],key
        self.shared=rec.D_const
        self.separate=separate_design(self.shared)
        with np.load(ROOT/'motif'/'synthetic_windows.npz',allow_pickle=False) as f:
            assert np.array_equal(self.shared,f['D'])
            assert np.array_equal(rec.fit_rows,f['fit'])
        self.signature={k:fingerprint(getattr(rec,k)) for k in ('fit_rows','sel_rows','chk_rows','B_sp')}
        require_lock(HERE/'design_matrix.json',dict(shared=list(self.shared.shape),separate=list(self.separate.shape),
                 shared_hash=fingerprint(self.shared),separate_hash=fingerprint(self.separate),
                 rows=self.signature,spline_shape=list(rec.B_sp.shape),fit_rows=int(rec.fit_rows.sum()),
                 fit_module=origin['c4v011_fit.py'],source_basis=origin['ch2_closed_loop_basis_npz'],
                 multiplier=.05,soft_l1=1.5,cap=12,stop=1e-8))
        original=fit.solve_soft_l1_irls
        def audited(x,y,reg,*a,**kw):
            co,info=original(x,y,reg,*a,**kw)
            if x.shape[1] in (26,98):
                assert x.shape[1]==rec.D_const.shape[2]
                assert np.all(reg[:14]==0.) and np.all(reg[14:]==.05)
                assert not a and kw.get('f_scale',1.5)==1.5 and kw.get('legacy12')
                assert 1<=info['iters']<=12
                self.fit_counts['windows']+=1
                self.fit_counts['rows']+=int(x.shape[0])
                self.fit_counts['iterations']+=int(info['iters'])
                self.fit_counts['capped']+=int(info['reason']=='budget_exhausted')
            return co,info
        fit.solve_soft_l1_irls=audited

    def one(self,b,i,profile,shared):
        self.fit_counts=collections.Counter()
        self.rec.D_const=self.shared if shared else self.separate
        ep=copy.deepcopy(self.proc.suite(b)[i])
        row=self.proc.one(ep,profile,'G',16,1.45,b,i,'ref')
        row=json.loads(self.proc.A.output_json(row))
        assert self.fit_counts['windows']==sum(v is not None for v in row['observed_mw'])
        assert all(self.signature[k]==fingerprint(getattr(self.rec,k)) for k in self.signature)
        assert not any(x[2]==1 and x[3]>=2 for x in row['trace'])
        assert row['status'][1]==0 and sum(row['status'][3:])==0
        assert abs(row['econ_cost']-sum(sum(z) for z in row['ledger']))<=1e-5
        return row,dict(self.fit_counts)

def main():
    if not __debug__:
        raise RuntimeError('Assertions are required.')
    lock_inputs()
    source=reference()
    proc=Cycle()
    tests=[]
    print(now(),'Inputs locked. Replaying production shared cycles.',flush=True)
    for i in (0,30,75,105):
        for p in ('S','H'):
            row,fc=proc.one(0,i,p,True)
            diff=compare(source[0,i,p],row)
            tests.append(dict(seed=row['seed'],profile=p,scenario=row['scenario'],matched=True,
                              cost=row['econ_cost'],max_gap=diff,fit=fc))
    require_lock(HERE/'shared_replay.json',tests)
    print(now(),'Eight reference checks passed. Maximum discrepancy',max(x['max_gap'] for x in tests),flush=True)
    work=HERE/'scratch'
    work.mkdir(exist_ok=True)
    for b,j,name in samples():
        out=work/name.replace('ref_G','separate')
        if out.is_file():
            assert len(records(out))==8
            continue
        t0=time.perf_counter()
        temp=out.with_suffix('.part')
        with temp.open('w',encoding='utf8') as f:
            for i in (j,30+j,75+j,105+j):
                for p in ('S','H'):
                    row,fc=proc.one(b,i,p,False)
                    ref=source[b,i,p]
                    assert all(row[k]==ref[k] for k in ('seed','profile','scenario','index','block','setup','budget_max'))
                    row['arm']='separate'
                    row['motif_fit']=fc
                    f.write(json.dumps(row,separators=(',',':'))+'\n')
                    f.flush()
        temp.replace(out)
        print(now(),f'{5*b+j+1:02}/60',out.name,round(time.perf_counter()-t0,1),'s',flush=True)
    lock_inputs()
    assert len(list(work.glob('separate*.jsonl')))==60
    print(now(),'All 480 exploratory cycles completed.',flush=True)

if __name__=='__main__':
    main()
