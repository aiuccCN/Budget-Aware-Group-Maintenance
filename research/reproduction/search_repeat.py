"""Optional independent repeats of all short-horizon stochastic calls in parallel.

From the archive root run python -B reproduction/search_repeat.py --workers 4
The default one-worker version is slower. No input files are modified.
"""
from pathlib import Path
import sys,os,zipfile,time,argparse
import subprocess
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/'solver'))
import check as c
def initialize():
    global z
    if os.name=='nt':
        import ctypes
        proc=ctypes.windll.kernel32
        proc.SetPriorityClass(proc.GetCurrentProcess(),0x00004000)
    z=zipfile.ZipFile(c.D/'inputs.zip')
def verify(work):
    st,fee,score,logs,calls=work
    key=f'{st}_f{c.F.index(fee)}'
    model,_,_=c.update(c.load(z,key))
    model['cert']=score
    tr=c.tree.build(model)
    V,rule=c.dp(tr)
    assert abs(V[0]-score)<1.e-7
    plans=issued=transitions=0
    for rep in range(1,6):
        for method in c.SOLVERS:
            seed=logs[(rep,method,'replan')][0]
            ans=c.strategy(tr,method,seed,V,rule)
            for mode in ('replan','frozen'):
                stored_seed,cost,plan=logs[(rep,method,mode)]
                observed=' '.join(c.ACTIONS[v] for v in ans[mode]['a'])
                assert stored_seed==seed and abs(cost-ans[mode]['J'])<1.e-8 and observed==plan,(st,fee,rep,method,mode)
                plans+=1
            for call in ans['calls']:
                ck=(rep,method,call['h'])
                wanted=calls.pop(ck)
                actual=(call['optimizer_seed'],call['steps'],' '.join(c.ACTIONS[j] for j in call['plan']))
                assert actual==wanted,(st,fee,ck,actual,wanted)
                issued+=1;transitions+=call['steps']
    assert not calls
    return plans,issued,transitions
def worklist():
    c.screening()
    scores=c.read('exact').set_index(['id','fee']).min_milp.to_dict()
    calls={}
    for a in c.read('solver_calls').itertuples():
        ds=calls.setdefault((a.id,a.fee),{})
        k=(a.rep,a.method,a.h)
        assert k not in ds
        ds[k]=(int(a.call_seed),int(a.steps),a.issued)
    work=[]
    for (st,fee),group in c.read('verified_paths').groupby(['id','fee'],sort=False):
        logs={(r.rep,r.method,r.mode):(int(r.optimizer_seed),float(r.J),r.plan) for r in group.itertuples()}
        assert len(logs)==40
        work.append((st,fee,scores[(st,fee)],logs,calls.pop((st,fee))))
    assert len(work)==160 and not calls
    return work
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--part',type=int,default=None,help=argparse.SUPPRESS)
    args=p.parse_args()
    n=args.workers
    if not __debug__:raise SystemExit('Enable Python assertions')
    assert 0<n<=32
    start=time.monotonic()
    total=[0,0,0]
    if args.part is not None:
        initialize()
        part=args.part
        assert 0<=part<n
        jobs=worklist()[part::n]
        for j,item in enumerate(jobs,1):
            total=[a+b for a,b in zip(total,verify(item))]
        print('finished',*total,flush=True)
        sys.exit(0)
    # Workers return three integer counters and never create log files in the archive.
    jobs=[]
    for k in range(n):
        jobs.append(subprocess.Popen([sys.executable,'-B','-u','-X','utf8',__file__,'--workers',str(n),'--part',str(k)],
                stdout=subprocess.PIPE,encoding='utf8',
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)))
    while any(job.poll() is None for job in jobs):
        try:
            next(job for job in jobs if job.poll() is None).wait(timeout=15)
        except StopIteration:
            break
        except subprocess.TimeoutExpired:
            pass
        print('elapsed',round(time.monotonic()-start),'s, completed',sum(job.poll()==0 for job in jobs),'of',n,flush=True)
    for job in jobs:
        msg,_=job.communicate()
        if job.returncode:raise RuntimeError(f'Search worker failed, exit code {job.returncode}')
        summary=msg.splitlines()[-1].split()
        assert summary[0]=='finished'
        total=[a+int(b) for a,b in zip(total,summary[1:])]
    assert total==[6400,9565,191296800]
    print('All synthetic initial paths, revised actions and complete issued suffixes matched.',total)
