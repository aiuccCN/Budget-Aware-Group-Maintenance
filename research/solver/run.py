"""Single-worker, resumable short-horizon optimizer diagnostic."""
from prepare import *
import datetime
from kernel import strategy,forward
def stamp():return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat()
def dump(path,data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,default=lambda x:x.item(),ensure_ascii=False,allow_nan=False,separators=(',',':')),'utf8')
    tmp.replace(path)
def signatures():
    return {p:sha(D/p) for p in ('README.md','prepare.py','run.py','forecast_tree.py','kernel.py','policy.py','inputs.zip','selected.csv','exact.csv')}
def check_lock():
    fp=D/'run_lock.json'
    if not fp.exists():
        assert not (D/'tasks').is_dir()
        dump(fp,dict(start=stamp(),source=signatures(),numpy=np.__version__,python=sys.version))
    assert json.loads(fp.read_text('utf8'))['source']==signatures()
def seed_for(u,j,k):
    return 30000000+100000*u['stratum']+500*u['r']+100*j+10*k
def trial(u,j,k,tr,v,rule):
    start=time.perf_counter()
    seed=seed_for(u,j,k)
    order=['PPO','PSO','PSO_R']
    pos=(k+j+u['r'])%3
    methods=['DP']+order[pos:]+order[:pos]
    alg={name:strategy(tr,name,seed,v,rule) for name in methods}
    assert abs(alg['DP']['replan']['J']-v[0])<1e-7
    assert all(vv['replan']['gap']>=-1e-7 for vv in alg.values())
    return dict(id=u['id'],seed=u['seed'],fee_idx=j,fee=FEES[j],rep=k+1,optimizer_seed=seed,arms=alg,exact=float(v[0]),wall=time.perf_counter()-start)
def system(z,u,j,certs):
    key=f"{u['id']}_f{j}"
    m,_,_=update(load(z,key))
    exact=certs[(u['id'],j)]
    m['cert']=float(exact['min_milp'])
    tr=tree.build(m)
    v,rule=dp(tr)
    assert abs(v[0]-float(exact['optimum']))<1e-7
    assert int(exact['npaths'])==len(tr['path'])
    assert np.count_nonzero(tr['child'][0]>=0)>=2
    return m,tr,v,rule
def main():
    check_lock()
    out=D/'tasks';out.mkdir(exist_ok=True)
    certs={(a['id'],int(a['fee_idx'])):a for a in read_table('exact.csv')}
    assert len(certs)==160
    n=0;t=time.perf_counter()
    with zipfile.ZipFile(D/'inputs.zip') as z:
        for u in bank():
            for j,fee in enumerate(FEES):
                m,tr,v,rule=system(z,u,j,certs)
                for k in range(5):
                    path=out/f"{u['id']}_f{j}_o{k+1}.json";n+=1
                    if path.exists():
                        prior=json.loads(path.read_text('utf8'))
                        assert prior['id']==u['id'] and prior['optimizer_seed']==seed_for(u,j,k)
                        continue
                    row=trial(u,j,k,tr,v,rule)
                    dump(path,row)
                    if n<5 or n%10==0:print(stamp(),n,path.name,round(row['wall'],3),round(time.perf_counter()-t,1),flush=True)
    assert n==800
    print(stamp(),'Finished',n)
if __name__=='__main__':
    try:
        import psutil
        if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:pass
    main()
