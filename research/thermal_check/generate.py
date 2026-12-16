"""Export synthetic input/output tests from the original thermal response model.
Generation requires the original model, the reference property data and their matching hashes.
"""
import os,sys,json,hashlib
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'engine_b'))
import guard_c5_v004 as guard
guard.verify_upstream_assets()
import c5_v004_domain_and_physics as physical
physical.torch.set_num_threads(1)
model=physical.get_shared_operator_v4()
loads=np.linspace(1.080,1.210,27)
step=1.e-5
assert np.allclose(loads[::2],model.u_grid)
def run(d,u):
    q=model.predict_steady_physical_and_jacobian(d,float(u),d_hp_unk=0.)
    return q
inputs=np.array([[.28,.39,.56,.31],[.65,.59,.30,.78],[.52,.43,.70,.65],[.75,.60,.55,.70]])
mask=np.array([[1 if c&(1<<i) else 0 for i in range(4)] for c in range(16)])
subsets=mask*inputs[0]
full=np.array([run(d,u)['y_steady'] for u in loads for d in subsets]).reshape(len(loads),16,10)
ops=[]
for u in loads:
    for d in inputs:
        a=run(d,u)
        fd=np.stack([[run(d+sg*step*dir,u)['g_margins'] for sg in [-1.,1.]] for dir in np.eye(4)])
        ops.append(dict(u=u,d=d,y=a['y_steady'],healthy=a['y0_steady'],drop=a['dp_rh_pa'],g=a['g_margins'],jac=a['dg_dd'],tests=fd))
values={k:np.stack([item[k] for item in ops]) for k in ops[0]}
np.savez_compressed(here/'examples.npz',**values,step=step,mask=mask,subsets=subsets,full=full,loads=loads)
print('Synthetic states',len(ops),'subset outputs',full.shape)
