"""Locked full-cycle rerun. Place this folder alongside the frozen panel_b.py."""
from pathlib import Path
import os,sys,subprocess,inspect,copy,time,json
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
B=D.parent
os.chdir(D)
sys.path.insert(0,str(B))
import panel_b as p
assert __debug__
def frozen():
    prior=B/'runs_b/lock.json'
    for k,v in p.read(prior)['hashes'].items():
        assert p.digest(B/Path(k.replace('\\','/')))==v,k
    sel=B/'tuned_b/selection.json'
    assert p.digest(sel)==(B/'runs_b/fixed_selection.sha256').read_text().strip()==p.read(B/'tuned_b/validated.json')['selection']
    cfg=p.read(sel)['chosen']
    assert cfg['price']==3 and cfg['terminal']==[10,10,11,12]
    p.check_key=lambda:copy.deepcopy(cfg)
    m={u.name:p.digest(u) for u in (D/'protocol.md',D/'run.py',prior,sel,B/'tuned_b/validated.json')}
    lock=D/'freeze.json'
    if not lock.exists():
        assert len(sys.argv)==1 and not list((D/'raw').glob('*.json'))
        with lock.open('x',encoding='utf8') as out:
            json.dump(dict(time_beijing=p.now().isoformat(),hashes=m,engine=p.read(prior)['hashes'],scheduled_cycles=3840,weights=cfg),out,indent=2)
    assert p.read(lock)['hashes']==m
def work(k):
    print(p.now().isoformat(),'start',k,flush=True)
    proc=p.Process()
    def suite(blk):
        base=36170000+10000*blk
        if base not in proc.suites:
            f=proc.R.generate_episode_suite_v4
            src=inspect.getsource(f)
            assert src.count('(70000,')==1
            ns=dict(f.__globals__)
            exec('from __future__ import annotations\n'+src.replace('(70000,',f'({base},'),ns)
            eps=ns[f.__name__]('test_v004_fresh')
            assert all(e.seed==base+7+31*i for i,e in enumerate(eps))
            proc.suites[base]=eps
        return proc.suites[base]
    for arms in ('DEG','K'):
        for job in range(k,60,4):
            blk,j=divmod(job,5)
            start=time.time()
            for offset in (0,30,75,105):
                i=j+offset
                ep=suite(blk)[i]
                for sched in 'SH':
                    for arm in arms:
                        for c in (66,67):
                            dest=D/'raw'/f'{arm}_{ep.seed}_{sched}_{c}.json'
                            if dest.exists():
                                r=p.read(dest)
                                assert (r['arm'],r['seed'],r['profile'],r['setup'],len(r['trace']))==(arm,ep.seed,sched,c/100,48)
                                continue
                            r=proc.one(copy.deepcopy(ep),sched,arm,16,c/100,blk,i,'threshold')
                            tmp=dest.with_suffix('.tmp')
                            tmp.write_text(proc.A.output_json(r)+'\n','utf8')
                            tmp.replace(dest)
            print(p.now().isoformat(),arms,job,round(time.time()-start,2),flush=True)
    print(p.now().isoformat(),'done',k,flush=True)
if __name__=='__main__':
    frozen()
    if len(sys.argv)>1:
        work(int(sys.argv[1]))
    else:
        (D/'raw').mkdir(exist_ok=True)
        jobs=[]
        for k in range(4):
            with (D/f'w{k}.log').open('a',encoding='utf8') as out:
                flags=(subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name=='nt' else 0
                jobs.append(subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(D/'run.py'),str(k)],cwd=D,stdout=out,stderr=subprocess.STDOUT,creationflags=flags))
        print(p.now().isoformat(),'workers',*[j.pid for j in jobs])
        results=[j.wait() for j in jobs]
        print(p.now().isoformat(),'exit',results)
        assert not any(results)
