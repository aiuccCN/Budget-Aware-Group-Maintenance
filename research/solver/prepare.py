"""Update Eq. (9), merge duplicate outputs and certify the fixed five-period test bank."""
from pathlib import Path
from io import BytesIO
import os,sys,json,csv,hashlib,time,warnings,zipfile
for var in ('MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[var]='1'
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
import numpy as np
import forecast_tree as tree
from kernel import dp
FEES=(.3625,.725,1.0875,1.45)
TYPES=('independent','coupled','sensor_bias','corrupted_unknown')
ACTIONS=tree.ACTIONS
def read_table(name):
    with (D/name).open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))
def csv_write(name,rows):
    assert rows
    f=D/name
    t=f.with_suffix('.scratch')
    with t.open('w',encoding='utf8',newline='') as w:
        wr=csv.DictWriter(w,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
    t.replace(f)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(z,key):
    with np.load(BytesIO(z.read(key+'.npz')),allow_pickle=False) as row:return dict(row)
def scal(u):
    return .86+.30*(max(0.,float(u)-1.06)/.14)**1.25
def update(m):
    """Update 20 rows of the transition matrix and eliminate duplicate actions only."""
    alt={k:v.copy() for k,v in m.items()}
    alt['cert']=np.nan
    alt['cert_sec']=np.nan
    alt['reduction']=np.empty((5,2))
    same=removed=0
    for h,u in enumerate(m['u']):
        u5=max(1.08,.95*u);u10=max(1.08,.90*u)
        alt['reduction'][h]=[1.-scal(u5)/scal(u),1.-scal(u10)/scal(u)]
        assert 0.<=alt['reduction'][h,0]<=alt['reduction'][h,1]<1.
        start=18*h+7;sub=slice(start,start+2)
        # Matrix includes 114 variables. The 20 equalities for d[h+1]-d[h]
        # are identified by the pair of consecutive state coefficients.
        for p in range(4):
            ix=90+4*h+p
            r,=np.flatnonzero((m['A'][:,ix]==-1.)&(m['A'][:,ix+4]==1.))
            assert abs(m['lo'][r]-m['hi'][r])<1.e-12
            assert abs(m['lo'][r]-m['inc'][h,p])<1.e-12
            np.testing.assert_allclose(m['A'][r,sub],m['inc'][h,p]*np.array([.08,.16]),atol=1e-13,rtol=0)
            alt['A'][r,sub]=m['inc'][h,p]*alt['reduction'][h]
        if abs(u5-u10)<1e-10:
            assert abs(m['c'][start]-m['c'][start+1])<1e-10
            assert abs(alt['reduction'][h,0]-alt['reduction'][h,1])<1.e-12
            same+=1
            removed+=int(alt['ub'][start+1]>0)
            alt['ub'][start+1]=0.
    return alt,same,removed
def certificate(m):
    from scipy.optimize import milp,Bounds,LinearConstraint
    binary=np.zeros(114,dtype=int)
    for h in range(5):binary[18*h:18*h+9]=1
    t=time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options.*')
        res=milp(c=m['c'],integrality=binary,bounds=Bounds(m['lb'],m['ub']),
            constraints=LinearConstraint(m['A'],m['lo'],m['hi']),
            options=dict(mip_rel_gap=0.,threads=1,time_limit=30.))
    assert res.success,(m['spec'],res.message)
    return float(res.fun),time.perf_counter()-t
def root_data(key,u,j,m,same,removed,old):
    tr=tree.build(m)
    assert tr is not None,(key,'no remaining feasible plans')
    v,rule=dp(tr)
    costs=tr['loss'][tr['path']].sum(axis=1)
    arg=np.argsort(costs)
    allowed=np.flatnonzero(tr['child'][0]>=0)
    assert len(allowed)>=1
    best=tr['code'][arg[0]]
    assert abs(m['cert']-min(costs))<1.e-7
    assert len(np.unique(tr['code'],axis=0))==len(costs)
    for h,cmd in enumerate(m['u']):
        if max(1.08,cmd*.95)==max(1.08,cmd*.90):
            assert not (tr['code'][:,h]==2).any()
    prior=tree.build(old)
    assert prior is not None
    priorval=prior['loss'][prior['path']].sum(axis=1)
    oldplans=set(map(tuple,prior['code'][priorval<=priorval.min()+1e-7]))
    newplans=set(map(tuple,tr['code'][costs<=costs.min()+1e-7]))
    def canonical(path):
        return tuple((1 if a==2 and m['u'][h]*.95<=1.08 else int(a)) for h,a in enumerate(path))
    oldphysical={canonical(p) for p in oldplans}
    nphysical=len({canonical(p) for p in prior['code']})
    assert v[0]>=0
    data={k:u[k] for k in ('id','stratum','scenario','r','profile','seed','s')}
    data.update(fee=FEES[j],fee_idx=j,optimum=v[0],exact_plan=' '.join(ACTIONS[i] for i in best),
                exact_first=ACTIONS[best[0]],joint_exact=int(best[0]==7),npaths=len(costs),nnode=len(tr['depth']),
                min_milp=m['cert'],milp_error=abs(v[0]-m['cert']),n_first=len(allowed),
                joint_feasible=int(7 in allowed),available_first=' '.join(ACTIONS[x] for x in allowed),
                old_npaths=len(priorval),old_physical_npaths=nphysical,
                old_min=float(old['cert']),equal_floor_slots=same,duplicates_bounded=removed,
                changed_optimal_path=int(oldphysical.isdisjoint(newplans)),
                changed_first_action=int({x[0] for x in oldphysical}.isdisjoint({x[0] for x in newplans})),
                ties=len(newplans),gap_next=(float(costs[arg[1]]-v[0]) if len(costs)>1 else None),
                milp_seconds=m['cert_sec'])
    return data
def bank():
    rows=read_table('selected.csv')
    assert len({r['id'] for r in rows})==len(rows)==40
    assert len({r['seed'] for r in rows})==40
    for row in rows:
        for key in ('stratum','r','seed','s'):row[key]=int(row[key])
        assert row['profile']=='S' and row['scenario']==TYPES[row['stratum']]
    return rows
def prep():
    start=time.perf_counter()
    results=[]
    with zipfile.ZipFile(D/'inputs.zip') as z:
        assert len(z.namelist())==160
        for i,u in enumerate(bank()):
            for j,fee in enumerate(FEES):
                name=f"{u['id']}_f{j}"
                old=load(z,name);old['reduction']=np.tile([.08,.16],(5,1))
                np.testing.assert_array_equal(old['spec'][:5],[u['r'],u['seed'],u['s'],j,fee])
                m,same,n=update(old)
                m['cert'],m['cert_sec']=certificate(m)
                results.append(root_data(name,u,j,m,same,n,old))
            if (i+1)%10==0:print(i+1,'states',round(time.perf_counter()-start,1),'s',flush=True)
    assert len(results)==160
    csv_write('exact.csv',results)
    print('Max MILP-DP residual',max(r['milp_error'] for r in results))
    print('Feasible path count range',min(r['npaths'] for r in results),max(r['npaths'] for r in results))
    print('Smallest number of first actions',min(r['n_first'] for r in results))
    for c in ['joint_feasible','joint_exact','changed_optimal_path','changed_first_action','npaths','old_npaths','old_physical_npaths','equal_floor_slots','duplicates_bounded']:
        print(c,sum(r[c] for r in results),sum(r[c] for r in results if r['fee_idx']==3))
if __name__=='__main__':prep()
