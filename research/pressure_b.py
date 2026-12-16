"""Independent check on ordinal mapping, outside the core experiment."""
import panel_b as P
from pathlib import Path
import os,sys,csv,copy,time,json
D=P.BASE/'pressure_b'
ranks=P.BASE/'field'/'field_ordinals.csv'
def check():
    P.freeze()
    h={str(p.relative_to(P.BASE)):P.digest(p) for p in (Path(__file__).resolve(),ranks,P.RUN/'lock.json',D/'scope.md')}
    lk=D/'lock.json'
    if not lk.exists():
        lk.write_text(json.dumps(dict(at=P.now().isoformat(),hashes=h),indent=2),'utf8')
    assert P.read(lk)['hashes']==h
def run():
    P.check_key()
    proc=P.Process()
    with ranks.open(encoding='utf-8-sig') as f:data=list(csv.DictReader(f))
    for segment in ('H1','H2'):
        d=[r for r in data if r['segment']==segment]
        assert len(d)==48
        u=proc.np.array([1.080+0.130*(int(r['observed_hp'])/int(os.environ['BGM_REFERENCE_COUNT'])) for r in d])
        assert 1.080<=min(u)<=max(u)<=1.21000001
        proc.u=u
        for b in range(12):
            for j in range(5):
                dest=D/f'obs_{segment}_{b:02}_{j}.jsonl'
                if dest.exists():continue
                t=time.time()
                tmp=dest.with_suffix('.tmp')
                with tmp.open('w',encoding='utf8') as fp:
                    for i in [j,j+30,j+75,j+105]:
                        for a in ['G','K']:
                            m=proc.one(copy.deepcopy(proc.suite(b)[i]),'H',a,16.,1.45,b,i,'ordinal')
                            m['profile']=segment+'R'
                            fp.write(proc.A.output_json(m)+'\n')
                tmp.replace(dest)
                print(P.now(),dest.name,round(time.time()-t,1),flush=True)
if __name__=='__main__':
    check()
    if '--only-lock' not in sys.argv:run()
