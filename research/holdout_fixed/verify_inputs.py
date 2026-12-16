"""Optional NumPy check of the exogenous array fingerprints, without a solver."""
import os
for q in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[q]='1'
import hashlib,sys
import numpy as np
from audit_k import checks,workers,published
assert __debug__
def build(seed,stratum,h,profile):
    g=np.random.default_rng(seed)
    phases=g.uniform(0.,2.*np.pi,2)
    t=np.arange(55,dtype=float)
    commands=np.clip(1.145+.042*np.sin(2.*np.pi*t/6.+phases[0])+.022*np.sin(2.*np.pi*t/24.+phases[1])+g.normal(0.,.008,55),1.080,1.210)
    d=g.uniform(.05,.20,4)
    age=g.uniform(350.,1000.,4)
    drift=g.uniform(.0055,.0115,4)
    a,b=g.choice(4,size=2,replace=False)
    drift[a]=g.uniform(.0135,.0205);drift[b]=g.uniform(.0110,.0165)
    K=np.zeros((4,4),float)
    if stratum!='independent':
        w=1. if stratum=='coupled' else .60
        for r,c,x in [(3,0,.011),(2,1,.010),(3,2,.009),(0,3,.005),(1,0,.006)]:K[r,c]=x*w
    shocks=g.normal(0.,.0038,(48,4))
    repairs=g.normal(0.,1.,(48,5))
    corrupt=np.zeros(48,dtype=bool)
    # Match the draw order of the scenario-specific injections prior to per-window seeds.
    if stratum=='sensor_bias':
        g.integers(7,15);g.integers(24,35)
        for _ in range(2):g.choice([-1.,-1.,1.]);g.uniform(4.5,8.5)
    if stratum=='corrupted_unknown':
        corrupt[g.choice(48,14,replace=False)]=True
        g.uniform(5.,8.5);g.integers(10,20);g.uniform(.25,.40);g.integers(28,38)
    windows=g.integers(100000,9999999,size=48,dtype=np.int64)
    if profile=='H':commands=np.pad(np.array(h),(0,7),mode='edge')
    return dict(load_schedule_mw=commands,init_d=d,init_v_age=age,base_drift=drift,coupling_mat=K,
                process_shocks=shocks,repair_z_shocks=repairs,corrupt_windows=corrupt,obs_seed_per_step=windows)
def run(partial=False):
    expected,h,lock=checks()
    records=workers(expected,True) if partial else published()
    seen=set();near=[]
    for z in records:
        key=z['seed'],z['profile']
        assert key not in seen and z['lock']==lock
        seen.add(key)
        _,_,stratum=expected[key]
        src=build(key[0],stratum,h,key[1])
        assert set(src)==set(z['input_hashes'])
        for name,arr in src.items():
            if hashlib.sha256(arr.tobytes()).hexdigest()!=z['input_hashes'][name]:
                # Across platforms sin() can differ at the last bit. Check all archived requests separately.
                assert name=='load_schedule_mw' and key[1]=='S',(key,name)
                near.append(key)
        np.testing.assert_allclose(src['load_schedule_mw'][:48],[x['u_cmd_mw'] for x in z['periods']],rtol=0,atol=2e-15)
    if not partial:assert seen==set(expected)
    print('Checked',len(seen),'input sets. Nonidentical floating-point sine fingerprints:',len(near))
if __name__=='__main__':run('--current' in sys.argv)
