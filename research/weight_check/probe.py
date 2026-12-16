"""Read-only instrumented replay. Run only within the original workspace."""
import os,sys,json,csv,copy,hashlib,math,time
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode=True
out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root))
import panel_b as panel
import numpy as np
from hashlib import sha256
from scipy.optimize import LinearConstraint
with_gaps='--gaps' in sys.argv

read=lambda p:json.loads(p.read_text(encoding='utf8'))
digest=lambda p:sha256(p.read_bytes()).hexdigest()
for key,expected in read(root/'runs_b/lock.json')['hashes'].items():
    assert digest(root/key)==expected,key
selection=root/'tuned_b/selection.json'
assert digest(selection)==(root/'runs_b/fixed_selection.sha256').read_text().strip()
assert digest(selection)==read(root/'tuned_b/validated.json')['selection']
cfg=read(selection)['chosen']
assert cfg['price']==3 and cfg['terminal']==[10,10,11,12]
# Avoid any write attempt outside this directory in panel.check_key.
def readonly_selector():
    assert digest(selection)==(root/'runs_b/fixed_selection.sha256').read_text().strip()
    return read(selection)['chosen']
panel.check_key=readonly_selector
proc=panel.Process()
os.chdir(out)
solver=proc.full
milp=proc.R.planner.milp
def observed_milp(*args,**kw):
    z=milp(*args,**kw)
    assert abs(float(kw['c'][0])-.85*(1+row['surcharge']))<1e-9
    assert abs(float(kw['c'][5])-1.45*(1+row['surcharge'])-1.65)<1e-9
    row['jobs0']=float(kw['c'][0])
    row['setup0']=float(kw['c'][5])
    for i,x in enumerate(kw['c'][-4:]):row['endpoint'+str(i+1)]=float(x)
    if with_gaps and z.status==0:
        # Exclude the full original first binary action (no-good cut).
        # Only this diagnostic call uses the tighter tolerance. No result feeds back.
        mask=np.rint(z.x[:9]).astype(int)
        assert np.all(kw['integrality'][:9]==1)
        extra=np.zeros(len(z.x));extra[:9]=1-2*mask
        cons=kw['constraints']
        new=LinearConstraint(np.vstack([cons.A,extra]),np.r_[cons.lb,1-mask.sum()],np.r_[cons.ub,np.inf])
        spec={**kw,'constraints':new,'options':{'time_limit':3.,'threads':1,'mip_rel_gap':1e-8}}
        alt=proc.R.rawmilp(**spec)
        row['alt_status']=int(alt.status)
        if alt.status==0:
            assert np.any(np.rint(alt.x[:9]).astype(int)!=mask)
            row['alt_gap_bound']=float(alt.mip_dual_bound-z.fun)
            row['alt_gap_found']=float(alt.fun-z.fun)
    row['status']=z.status
    row['milp_cost']=z.fun
    row['obj_hash']=sha256(np.array(kw['c'],dtype='<f8').tobytes()).hexdigest()[:14]
    for field,a in (('bounds_lo',kw['bounds'].lb),('bounds_hi',kw['bounds'].ub),('mat',kw['constraints'].A),
                    ('cons_lo',kw['constraints'].lb),('cons_hi',kw['constraints'].ub)):
        inputhash.update(np.array(a,dtype='<f8').tobytes())
    if z.x is not None:
        row['schedule']=','.join(map(str,np.rint(z.x[:int(min(5,48-row['step']))*18].reshape((-1,18))[:,:9]).astype(int).ravel()))
    return z
proc.R.planner.milp=observed_milp
def observed_solve(obj,*args,**kw):
    global row,inputhash
    step=48-kw['env_state']['remaining_steps']
    rem=48-step
    u=kw['budget_rem']
    d=np.array(kw['d_now'])
    lam=float(kw['lambda_B'])
    v=np.array(kw['w_term'])
    k=rem/48.
    demand=35*k*(.65+.35*sum(np.clip(d,0.,1.)))
    lv=min(6.,.3+5.5*max(demand-u,0.)/(u+2.5))
    wv=np.array([10*.65,10*.65,11*1.1,12*1.1])*.8*k*min(1.,rem/4)*(1+.3*min(u/26.,1.2))
    expected=[lv,*wv] if arm=='G' else [3.,10.,10.,11.,12.]
    delta=np.max(abs(np.array([lam,*v])-expected))
    assert delta<1.e-11,(step,arm,lam,v,expected)
    row=dict(seed=seed,index=idx,scenario=ep.scenario_type,profile=p,arm=arm,step=step,balance=u,
             d1=d[0],d2=d[1],d3=d[2],d4=d[3],surcharge=lam,w1=v[0],w2=v[1],w3=v[2],w4=v[3],
             max_err=delta,allow_R=int(kw['c4_info'].get('allow_rh_offline',False)),
             allow_L=int(kw['c4_info'].get('allow_lp_offline',False)),
             status=-1,milp_cost=None,obj_hash='',schedule='',jobs0='',setup0='',endpoint1='',endpoint2='',endpoint3='',endpoint4='',alt_status=-1,alt_gap_bound='',alt_gap_found='')
    inputhash=sha256()
    act=solver(obj,*args,**kw)
    row.update(problem_hash=inputhash.hexdigest()[:14],solver=act.get('solver_status'),
               requested_rh=act.get('rh_level'),requested_lp=act.get('lp_level'),
               requested_sensor=act.get('a_sen'),requested_cut=act.get('derate_idx'),
               requested_standby=int(act.get('interlock_trip',False)))
    rows.append(row)
    return act
proc.full=observed_solve
start=time.monotonic()
with (out/('solver_inputs_with_gaps.csv' if with_gaps else 'solver_inputs.csv')).open('w',encoding='utf-8-sig',newline='') as f:
    writer=None
    for idx in (0,1,30,31,75,76,105,106):
        ep=proc.suite(0)[idx]
        seed=int(ep.seed)
        for p in ('S','H'):
            for arm in ('G','K'):
                rows=[]
                study='ref' if arm=='G' else 'fixed'
                record=proc.one(copy.deepcopy(ep),p,arm,16,1.45,0,idx,study)
                source=root/'runs_b'/f'{study}_{arm}_14500_160_00_{idx%5}.jsonl'
                archived,=[x for x in map(json.loads,source.read_text('utf8').splitlines()) if x['seed']==seed and x['profile']==p]
                assert len(rows)==48
                assert [r['step'] for r in rows]==list(range(48))
                for k in ('trace','observed_mw','ledger','status','econ_cost'):
                    assert archived[k]==record[k],(idx,p,arm,k,record[k],archived[k])
                for s,row in enumerate(rows):
                    a=record['trace'][s]
                    row.update(mode=a[1],rh=a[2],lp=a[3],sensor=a[4],mw=a[5],cost=a[6])
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
                print(idx,p,arm,round(record['econ_cost'],6),round(time.monotonic()-start,2),flush=True)
print('Verified 32 full cycles, 1,536 calls.',flush=True)
