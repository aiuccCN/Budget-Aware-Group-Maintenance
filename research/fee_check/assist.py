"""Resource-only supplement. Two low-priority workers precompute K jobs 59..28.
Unaltered run.py workers skip already published records after validating their IDs.
The supplemental workers stop assigning work when any main worker enters K.
"""
import sys,os,subprocess,inspect
from pathlib import Path
import run
D=Path(__file__).resolve().parent
def extra(k):
    assert k in (0,1)
    def late_jobs():
        for i in range(59-k,27,-2):
            if any(' K ' in (D/f'w{w}.log').read_text('utf8') for w in range(4)):
                print(run.p.now().isoformat(),'stop assigning extra jobs at',i)
                break
            yield i
    source=inspect.getsource(run.work)
    assert source.count("for arms in ('DEG','K'):")==1
    assert source.count("for job in range(k,60,4):")==1
    source=source.replace("for arms in ('DEG','K'):","for arms in ('K',):")
    source=source.replace('for job in range(k,60,4):','for job in late_jobs():')
    ns={**vars(run),'late_jobs':late_jobs}
    exec(source,ns)
    ns['work'](k)
if __name__=='__main__':
    assert (D/'freeze.json').is_file()
    run.frozen()
    if len(sys.argv)>1:extra(int(sys.argv[1]))
    else:
        jobs=[]
        for k in range(2):
            with (D/f'late{k}.log').open('x',encoding='utf8') as out:
                flags=(subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name=='nt' else 0
                jobs.append(subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(D/'assist.py'),str(k)],cwd=D,stdout=out,stderr=subprocess.STDOUT,creationflags=flags))
        print(run.p.now().isoformat(),'extra workers',*[j.pid for j in jobs])
        results=[j.wait() for j in jobs]
        print(run.p.now().isoformat(),'exit',results)
        assert not any(results)
