"""Check margin definitions, superposition, midpoint interpolation and local derivatives."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
r=Path(__file__).resolve().parent
a=np.load(r/'examples.npz',allow_pickle=False)
u=a['loads'];x=a['full']
assert len(u)==27 and x.shape==(27,16,10)
np.testing.assert_allclose(u[::2],np.linspace(1.08,1.21,14))
np.testing.assert_allclose(a['u'],np.repeat(u,4))
np.testing.assert_allclose(a['healthy'],np.repeat(x[:,0],4,axis=0),atol=1.e-7,rtol=0)
np.testing.assert_allclose(a['y'][::4],x[:,15],atol=1.e-7,rtol=0)
np.testing.assert_allclose(x[1::2],(x[:-2:2]+x[2::2])/2,atol=1.e-7,rtol=0)
baseline=x[:,0]
offsets=x[:,[1,2,4,8]]-baseline[:,None,:]
def singles(code):
    return baseline+(offsets*a['mask'][code,:,None]).sum(1)
interaction={key:x[:,key]-singles(key) for key in (9,12)}
assert min(np.abs(z).max() for z in interaction.values())>1.e-3
for j in range(16):
    expected=singles(j)
    for k,delta in interaction.items():
        if (k&j)==k:expected=expected+delta
    np.testing.assert_allclose(x[:,j],expected,rtol=0.,atol=1.e-7)
v=a['y'];h=a['healthy']
margins=np.column_stack(((v[:,1]-652)/26.5,(702-v[:,1])/23.5,(2400-a['drop'])/625,
                         (1280000-v[:,2])/322000,(v[:,8]-h[:,8]+175000)/175000,
                         (65000-v[:,5])/19000))
np.testing.assert_allclose(margins,a['g'],rtol=0,atol=1.e-10)
difference=(a['tests'][:,:,1]-a['tests'][:,:,0])/(2*float(a['step']))
jac=np.transpose(difference,(0,2,1))
err=abs(a['jac']-jac)
assert np.max(err)<1.e-6 and err.shape==(108,6,4)
q=pd.DataFrame(np.column_stack([a['u'],a['d'],v[:,1],a['drop'],v[:,2],v[:,8]-h[:,8],v[:,5],margins,margins.min(axis=1),np.max(err,axis=(1,2))]),
               columns=['request_mw','rh_heat','rh_resistance','lp_flow','lp_efficiency','rh_outlet_K','rh_pressure_drop_Pa','lp_inlet_Pa','lp_power_change_W','backpressure_Pa','g1','g2','g3','g4','g5','g6','min_margin','max_derivative_error'])
target=r/'synthetic_examples.csv'
if '--write' in sys.argv:q.to_csv(target,index=False,float_format='%.15g',lineterminator='\n')
pd.testing.assert_frame_equal(q,pd.read_csv(target),check_dtype=False,check_exact=False,rtol=1.e-11,atol=1.e-10)
print('Checked 14 nodes, 13 midpoints, all 16 subsets, 648 margins, 2592 partial derivatives, maximum absolute derivative error',np.max(err))
