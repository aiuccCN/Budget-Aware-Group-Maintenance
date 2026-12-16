from pathlib import Path
import os,sys,copy,json,time,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import panel_b as P
from datetime import datetime
tgt=D/'data';tgt.mkdir(exist_ok=True)
def lock():
 P.freeze()
 p=D/'lock.json'
 keys={a.name:P.digest(a) for a in [Path(__file__),D/'scope.md',P.RUN/'lock.json']}
 if not p.exists():p.write_text(json.dumps(dict(at=P.now().isoformat(),hashes=keys),indent=2),'utf8')
 assert P.read(p)['hashes']==keys
def run(worker):
 q=P.Process()
 old=q.env.ThermalMaintEnvV4._current_observation
 def window(ob):
    r=old(ob)
    if ob.s not in slots:
        q.obs[-1]=None;r.update(window=None,obs_load=None)
    return r
 q.env.ThermalMaintEnvV4._current_observation=window
 for block in range(worker,12,2):
    for j in range(5):
        for start in (8,9):
            slots={0,*range(start,48,10)}
            assert len(slots)==5
            path=tgt/f'P{start}_{block:02}_{j}.jsonl'
            if path.exists():continue
            tmp=path.with_suffix('.tmp')
            with tmp.open('w',encoding='utf8') as w:
                for i in [j,j+30,j+75,j+105]:
                    for p in ['S','H']:
                        r=q.one(copy.deepcopy(q.suite(block)[i]),p,'G',16,1.45,block,i,'phase')
                        r.update(stride=10,phase=start)
                        for s,v in enumerate(r['observed_mw']):
                            assert (v is not None)==(s==0 or (s in slots and r['trace'][s-1][1]=='in_service'))
                        w.write(q.A.output_json(r)+'\n')
            tmp.replace(path)
            print(P.now(),path.name,flush=True)
if __name__=='__main__':
 lock()
 if sys.argv[1]!='lock':run(int(sys.argv[1]))
