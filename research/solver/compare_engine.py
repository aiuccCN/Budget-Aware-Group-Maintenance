"""Optional, local-only matrix provenance check. Requires source snapshots, the
planning module and original physical operator resources. No histories are simulated.
"""
from prepare import *
if not os.environ.get('SYNTHETIC_SNAPSHOTS') or not os.environ.get('SYNTHETIC_ENGINE'):
    raise SystemExit('Set SYNTHETIC_SNAPSHOTS and SYNTHETIC_ENGINE to local source directories')
sys.path.insert(0,os.environ['SYNTHETIC_ENGINE'])
import c5_v004_static_planner_milp as P
import warnings
from scipy.optimize import Bounds,LinearConstraint,milp
assert P.ACTUAL_LOAD_STRESS
class Matrix(Exception):pass
def capture_matrix(model,kw):
    old=P.milp
    def inspect_matrix(**k):raise Matrix(k)
    P.milp=inspect_matrix
    try:model.solve(**kw)
    except Matrix as e:return e.args[0]
    finally:P.milp=old
    raise AssertionError('missing planner matrix')
def freeze(rec,j,final=False):
    kw=dict(rec['kw'])
    for key in ('d_now','var_now','d_f','var_f','u_plan_mw'):kw[key]=np.array(kw[key],float)
    model=P.RollingPhysicalCVaRMILPV4()
    spec=P.SYSTEM_SPEC_V4;fh=kw['c4_info'];env=kw['env_state']
    assert not fh['unknown_flagged'] and not env['outage_rem']
    arg=[kw[x] for x in ['d_now','var_now','d_f','var_f']]+[kw['u_plan_mw'][0],spec['cvar_normal_multiplier'],spec['safety_margin_buffer'],0.]
    ok0=[model._nonlinear_verify_first_step(dict(rh_level=0,lp_level=0,a_sen=rec['cal'],derate_idx=l),*arg)[0] for l in (0,1,2)]
    budget=kw['budget_rem']-.35*int(fh['sensor_bias_detected'])
    assert abs(budget-rec['net_budget'])<1.e-7
    tr=np.clip(np.vstack((kw['d_now'],kw['d_f'][:5])),0,P.D_MAX_VALID)
    inc=np.maximum(0,np.diff(tr,axis=0))
    dur=np.array([x['outage_batches'] for x in P.MAINT_CATALOG],int)
    cash=np.array([x['direct_cost'] for x in P.MAINT_CATALOG],float)
    fee=FEES[j];model.c_shut=fee
    mat=capture_matrix(model,kw)
    b=mat['bounds'];con=mat['constraints']
    ub=b.ub.copy()
    for h in range(5):
        ub[h*18]=0
        for k in range(1,5):
            if h+dur[k]>5:ub[h*18+k]=0
    extra=[];lower=[]
    for l,ok in enumerate(ok0):
        if ok:continue
        a=np.zeros_like(ub)
        if l==0:a[6:9]=1;lower.append(1)
        else:a[6+l]=-1;lower.append(0)
        extra.append(a)
    A=np.vstack([con.A]+extra);lo=np.r_[con.lb,lower];hi=np.r_[con.ub,[np.inf]*len(lower)]
    cert=np.nan;certsec=0.
    if final:
        t0=time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options.*')
            res=milp(c=mat['c'],integrality=mat['integrality'],bounds=Bounds(b.lb,ub),
                     constraints=LinearConstraint(A,lo,hi),options={'mip_rel_gap':0.,'threads':1,'time_limit':30.})
        assert res.success,(rec['seed'],fee,res.message)
        cert=res.fun;certsec=time.perf_counter()-t0
    return dict(A=A,lo=lo,hi=hi,ub=ub,lb=b.lb,c=mat['c'],ini=tr[0],inc=inc,
                spec=np.array([rec['r'],rec['seed'],rec['s'],j,fee,budget,env['consec_derate'],env['total_derate']]),
                cash=cash,dur=dur,resid=P.R_MEAN_CAT,u=kw['u_plan_mw'][:5],sd=np.sqrt(kw['var_now']),fore=tr[1:],
                gate=[fh['allow_rh_offline'],fh['allow_lp_offline']],cert=cert,cert_sec=certsec)

def main():
    records=[]
    with zipfile.ZipFile(D/'inputs.zip') as z:
        for row in bank():
            f=Path(os.environ['SYNTHETIC_SNAPSHOTS'])/(row['id']+'.json')
            assert sha(f)==row['snapshot_hash']
            info=json.loads(f.read_text('utf8'))
            for j,fee in enumerate(FEES):
                fresh=freeze(info,j)
                via,_,_=update(load(z,row['id']+f'_f{j}'))
                record=dict(id=row['id'],fee=fee)
                for tag in sorted(set(fresh)-{'cert','cert_sec'}):
                    x,y=np.array(fresh[tag]),np.array(via[tag])
                    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10,err_msg=f"{row['id']} {j} {tag}")
                    valid=np.isfinite(x)
                    record[tag]=float(abs(x[valid].astype(float)-y[valid]).max())
                records.append(record)
    csv_write('matrix_check.csv',records)
    print(len(records),'matrix sets matched. Maximum absolute error',max(max(list(v.values())[2:]) for v in records))
if __name__=='__main__':main()
