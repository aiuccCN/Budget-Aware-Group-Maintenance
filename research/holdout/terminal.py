"""Retrospective terminal-period accounting.
This is a descriptive check of post-cycle liabilities, with no future trajectory simulated.
A last-period protective standby is not evidence of a trip in the next period.
"""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd
import score
root=Path(__file__).resolve().parent
design=pd.read_csv(root/'design.csv')
w=score.seed_weights(design)
measures=[];tests=[];rows=[]
groups={}
for profile,folder in [('S','adaptive'),('H1','adaptiveH')]:
    x,e=score.get(root/folder,profile,design)
    t=pd.read_csv(root/folder/'executed_periods.csv.gz',float_precision='round_trip')
    d=pd.read_csv(root/folder/'decision_records.csv',float_precision='round_trip').set_index('seed').reindex(design.seed)
    assert len(d)==720
    valid=d.eligible==1
    j=(d.N<25)&(d.RH>0.5554141678056632)
    alt={'Native':d.Natural==1,'Candidate':~j,'Reheater':d.Reheater==1,'Time':d.Time==1,'Either':d.Both==1,'Joint':np.zeros(720,bool),'LP':np.ones(720,bool)}
    l=t[t.t==47]
    for rule,df in alt.items():
        sel=pd.DataFrame({'seed':design.seed.to_numpy(),'arm':np.where(valid&df,'D','G')})
        f=sel.merge(l,on=['seed','arm'],how='left',validate='1:1')
        assert (f.t==47).all()
        op=f['mode'].isin(['in_service','in_service_end_interlock'])
        planned=f['mode'].isin(['planned_outage_start','planned_outage_continue'])
        sb=f['mode'].isin(['forced_standby_continue','protection_interlock_trip','hardware_standby_continue','hardware_interlock_trip'])
        assert (op.astype(int)+planned.astype(int)+sb.astype(int)==1).all()
        complete=planned&((f.lp_completed>0)|(f.rh_completed>0))
        unmatched=planned&~complete
        assert not (unmatched&(f.lp<2)&(f.rh<2)).any()
        metrics=pd.DataFrame(dict(cost=x[rule if rule!='Either' else 'Intersection'].cost.to_numpy(),
            terminal_standby=sb.astype(int),last_period_active=op.astype(int),completed_in_last_period=complete.astype(int),
            unfinished=unmatched.astype(int)))
        g=t.merge(sel,on=['seed','arm'],how='inner')
        computed=g.groupby('seed').period_cost.sum().reindex(design.seed)
        np.testing.assert_allclose(computed.to_numpy(),metrics.cost,atol=1.e-7,rtol=0.)
        obs=metrics.drop(columns=['cost']).sum().to_dict()
        measures.append(dict(profile=profile,policy=rule,starts=len(metrics),**obs))
        groups[profile,rule]=metrics
        for idx in f.index[unmatched]:
            rows.append(dict(profile=profile,policy=rule,seed=int(f.seed.iat[idx]),rh=int(f.rh.iat[idx]),lp=int(f.lp.iat[idx]),paid_in_cycle=f.period_cost.iat[idx]))
for rule in ['Native','Time','Reheater','LP','Joint','Either']:
    other=sum((groups[p,rule]-groups[p,'Candidate'])/2 for p in ('S','H1'))
    for variable in other.columns:
        y=other[variable].to_numpy();low,high=np.quantile(w@y,[.025,.975])
        tests.append(dict(other=rule,metric=variable,estimate=y.mean(),low95=low,high95=high))
score.store('closing_counts',measures)
score.store('closing_differences',tests)
score.store('closing_unfinished',rows)
print(pd.DataFrame(measures).groupby('policy').sum(numeric_only=True).to_string())
print(pd.DataFrame(tests).query("other=='Native'").round(5).to_string(index=False))
