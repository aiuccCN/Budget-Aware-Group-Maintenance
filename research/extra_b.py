# Additional profiles. The frozen engine and each primary observation trace remain untouched.
import panel_b as P
from pathlib import Path
import os,sys,time,csv,json,datetime as dt,subprocess,copy
D=P.BASE/'extra_b'
H2=P.BASE/'field'/'profile_H2.csv'
def lock():
    P.freeze()
    sig={p.name:P.digest(p) for p in [D/'scope.md',P.BASE/'extra_b.py',P.RUN/'lock.json',H2]}
    f=D/'lock.json'
    if not f.exists():f.write_text(json.dumps(dict(hashes=sig,at=P.now().isoformat()),indent=2),'utf8')
    assert P.read(f)['hashes']==sig
def pieces():
    series=[('h2','G',1.45,1),('h2','K',1.45,1),('h2','CDE',1.45,1),('h2','NU',1.45,1)]
    series+=[('stride','G',1.45,s) for s in (10,2,5,3,4,6,7,8,9)]
    series+=[('fee','G',1.45*j/8,1) for j in (1,3,5,7)]
    for src,arms,f,s in series:
        if 'K' in arms and not (P.BASE/'tuned_b/selection.json').is_file():continue
        for b in range(12):
            for j in range(5):
                yield f'{src}_{arms}_{int(round(f*1e5))}_{s:02}_{b:02}_{j}',(src,arms,f,s,b,j)
def work(k):
    lock()
    q=P.Process()
    h1=q.u.copy()
    u=q.np.array([float(a['u_mw_sim']) for a in csv.DictReader(H2.open(encoding='utf-8-sig'))])
    assert len(u)==48 and (u>=1.08).all() and (u<=1.21).all()
    orig=q.env.ThermalMaintEnvV4._current_observation
    def monitor(ob):
        v=orig(ob)
        if ob.s%stride!=0:
            q.obs[-1]=None
            v.update(window=None,obs_load=None)
        return v
    q.env.ThermalMaintEnvV4._current_observation=monitor
    while True:
        cfg=P.read(D/'settings.json')
        if k>=cfg['workers'] or P.now()>=dt.datetime.fromisoformat(cfg['stop']):return
        finished={x.stem for x in D.glob('*.jsonl')}
        for key,opts in pieces():
            if key in finished:continue
            mutex=D/(key+'.lck')
            try:
                with mutex.open('x') as w:w.write(str(os.getpid()))
            except FileExistsError:continue
            try:
                out=D/(key+'.jsonl')
                if out.exists():continue
                start=time.time()
                src,arms,fee,stride,blk,j=opts
                q.u=u if src=='h2' else h1
                fresh=out.with_suffix('.tmp')
                with fresh.open('w',encoding='utf8') as w:
                    for i in [j,30+j,75+j,105+j]:
                        for prof in ('H' if src=='h2' else 'SH'):
                            for a in arms:
                                r=q.one(copy.deepcopy(q.suite(blk)[i]),prof,a,16.,fee,blk,i,src)
                                if src=='h2':r['profile']='H2'
                                r['stride']=stride
                                assert all(obs is None or t%stride==0 for t,obs in enumerate(r['observed_mw']))
                                w.write(q.A.output_json(r)+'\n')
                fresh.replace(out)
                print(P.now(),key,round(time.time()-start,2),flush=True)
            finally:mutex.unlink()
            break
        else:return
if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    elif sys.argv[1]=='worker':work(int(sys.argv[2]))
    else:
        lock()
        jobs=[]
        for k in range(int(sys.argv[1]),int(sys.argv[2])):
            with (D/f'worker{k:02}.log').open('a',encoding='utf8') as f:
                jobs.append(subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(P.BASE/'extra_b.py'),'worker',str(k)],stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)))
            print(k,jobs[-1].pid,flush=True)
            time.sleep(.5)
        codes=[j.wait() for j in jobs];print('exit codes',codes);assert not any(codes)