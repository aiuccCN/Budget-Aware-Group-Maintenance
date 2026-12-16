"""Account for the immediate RH payment separately from subsequent costs.
The same 20,000 block-by-scenario bootstrap cohorts are used for each contrast.
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,json,itertools
from analyse_budget14 import weights,estimate,NBOOT,SEED,MODES
R=Path(__file__).resolve().parent
def run(mode):
 root=R/mode
 dec=pd.read_csv(root/'decision_records.csv').sort_values(['block','i'])
 assert len(dec)==720
 t=pd.read_csv(root/'executed_periods.csv.gz',float_precision='round_trip')
 assert ((t.rh==1)&(t.lp>=2)).sum()==0
 dec=dec[dec.eligible==1].reset_index(drop=True)
 ts=t.merge(dec[['seed','s']],on='seed')
 score={}
 for arm in ('G','L','D'):
    z=ts[ts.arm==arm]
    assert len(z)==48*len(dec)
    def add(v):return v.groupby('seed').period_cost.sum().reindex(dec.seed,fill_value=0).to_numpy()
    score[arm]=(add(z[z.t<z.s]),add(z[(z.t>=z.s)&(z.t<z.s+2)]),add(z[z.t>=z.s+2]),add(z))
 for j in range(4):
    assert np.isfinite(score['G'][j]).all()
 g,l,d=[score[k] for k in 'GLD']
 for x in (l,d):
    np.testing.assert_allclose(g[0],x[0],atol=1e-7,rtol=0.)
    np.testing.assert_allclose(g[1]-x[1],4.20,atol=1e-7,rtol=0.)
 assert (ts[ts.t==ts.s+2].pivot(index='seed',columns='arm',values='planner_balance').eval('abs(G-L)')<1.e-6).all()
 gain=l[2]-g[2]
 opt=l[2]-d[2]
 direct=g[3]-d[3]
 np.testing.assert_allclose(direct,4.20+opt-gain,atol=1.e-7,rtol=0.)
 out=pd.DataFrame(dict(seed=dec.seed,block=dec.block,stratum=dec.stratum,review=dec.s,
  downstream_joint=g[2],downstream_withheld=l[2],downstream_available=d[2],
  joint_payment=4.2,recovery_saving=gain,spending_access_saving=opt,joint_minus_available=direct,
  natural_is_defer=dec.Natural,forced_joint_minus_natural=dec.Natural*direct))
 out.to_csv(root/'cost_components.csv',index=False,float_format='%.12g',lineterminator='\n')
 rng=np.random.default_rng(SEED+1);w=weights(dec,rng)
 summaries=[]
 for name in ['recovery_saving','spending_access_saving','joint_minus_available','forced_joint_minus_natural']:
    v=out[name].values
    summaries.append(dict(conditional_on_eligibility=True,n=len(v),component=name,**estimate(v,w@v/len(v))))
 sd=pd.DataFrame(summaries)
 sd.to_csv(root/'cost_component_means.csv',index=False,float_format='%.10g',lineterminator='\n')
 print(mode,len(dec),'maximum identity error',float(np.max(np.abs(direct-4.20-opt+gain))))
if __name__=='__main__':
 for m in MODES:run(m)
