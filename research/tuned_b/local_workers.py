"""Checkpointed replay after the fallback action correction."""
import sys,json,time,subprocess,os,msvcrt
from pathlib import Path
import run_tuning as r
root=r.BASE
def assignment(keys,k):
    # The two controls for each history use the same worker.
    factor=2 if keys[0][0]=='control' else 1
    return [key for j,key in enumerate(keys) if (j//factor)%r.NWORKERS==k]
def stamp():
    return {'launcher':r.sha(__file__),'design':r.sha('freeze.json')}

class LocalPool:
    def map(self,fn,keys,chunksize):
        assert fn is r.run_one and chunksize==1
        phase=keys[0][0]
        schedule=f'jobs_{phase}.json'
        r.save(schedule,keys)
        jobs=[]
        for k in range(r.NWORKERS):
            with (root/f'{phase}_{k}.log').open('a',encoding='utf8') as stream:
                jobs.append(subprocess.Popen([sys.executable,'-B','-X','utf8','-u',__file__,schedule,str(k)],
                    cwd=root, stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW))
        try:
            for stage,n,idx in keys:
                seed=r.START[int(stage=='validation')]+7+31*idx
                path=root/'checkpoints'/f'{stage}_{n:02d}_{seed}.json'
                while not path.exists():
                    if any(j.poll() not in (None,0) for j in jobs) or all(j.poll()!=None for j in jobs):
                        if path.exists():break
                        raise RuntimeError(f'Worker stopped, see {phase}_*.log')
                    time.sleep(.5)
                yield r.read(path)
        finally:
            results=[j.wait() for j in jobs]
            print('Exit codes',results,flush=True)
            assert results==[0]*r.NWORKERS

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    if len(sys.argv)==1:
        with (root/'worker.lock').open('a+b') as guard:
            guard.seek(0);msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
            r.freeze()
            r.save('launcher.json',stamp())
            import reconcile, audit_tuning
            (root/'checkpoints').mkdir(exist_ok=True)
            reconcile.initialize()
            pool=LocalPool()
            chosen=r.fit(pool)
            proof=r.validate(pool,chosen)
            reconcile.match_validation()
            audit_tuning.main(write=True,pending=proof)
            r.save('validated.json',proof)
            print('Validation and audit complete',r.now().isoformat(),flush=True)
    else:
        assert stamp()==r.read('launcher.json')
        keys=r.read(sys.argv[1])
        mine=assignment(keys,int(sys.argv[2]))
        print('Started',r.now().isoformat(),len(mine),flush=True)
        r.prepare()
        for j,key in enumerate(mine,1):
            rec=r.run_one(key)
            r.verify_cycle(rec)
            if j==1 or j%10==0 or j==len(mine): print(r.now().isoformat(),j,'/',len(mine),flush=True)
