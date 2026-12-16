"""Explanatory post-analysis of validated first choices.
No branch or seed is reselected. Weighted summaries are diagnostic.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import pandas as pd,numpy as np,score
r=Path(__file__).resolve().parent
des=pd.read_csv(r/'design.csv')
w=score.seed_weights(des)
branches=[];means=[]
for lab,folder in [('S','adaptive'),('H','adaptiveH')]:
    x,dec=score.get(r/folder,lab,des)
    z=pd.read_csv(r/folder/'arm_records.csv',float_precision='round_trip')
    led=pd.read_csv(r/folder/'executed_periods.csv.gz',float_precision='round_trip')
    z=z[z.eligible==1]
    de=dec.query("eligible==1").copy()
    l=led.merge(de[['seed','s']],on='seed')
    assert len(l)==len(de)*3*48
    total=lambda f:f.groupby(['seed','arm']).period_cost.sum().unstack('arm').reindex(de.seed,fill_value=0)
    prej=total(l[l.t<l.s]);im=total(l[(l.t>=l.s)&(l.t<l.s+2)]);rest=total(l[l.t>=l.s+2])
    for k in ['L','D']:
        np.testing.assert_allclose(im.G-im[k],4.20,atol=1e-7,rtol=0)
        np.testing.assert_allclose(prej.G,prej[k],atol=1e-7,rtol=0)
    assert (l[l.t==l.s+2].pivot(index='seed',columns='arm',values='planner_balance').eval('abs(G-L)')<1.e-6).all()
    core=z.pivot(index='seed',columns='arm',values='cost').reindex(de.seed)
    np.testing.assert_allclose(core,prej+im+rest,atol=1e-7,rtol=0)
    de=de.set_index('seed')
    de['gain']=rest.L-rest.G
    de['funds']=rest.L-rest.D
    de['net']=core.D-core.G
    np.testing.assert_allclose(de.net,de.gain-de.funds-4.2,atol=1e-7,rtol=0.)
    de['later_lp_full']=z[z.arm=='D'].set_index('seed').later_lp
    de['later_rh_full']=z[z.arm=='D'].set_index('seed').later_rh
    sign=de.added_joint-de.removed_joint
    np.testing.assert_allclose(de.native_minus_candidate,sign*de.net,atol=1.e-7,rtol=0.)
    f=pd.DataFrame(index=des.seed)
    for col in ['gain','funds','net']:
        f[col]=(sign*de[col]).reindex(des.seed,fill_value=0)
    f['price']=4.2*sign.reindex(des.seed,fill_value=0)
    f['switch']=sign.abs().reindex(des.seed,fill_value=0)
    f['plan']=x['Native'].planned_h-x['Candidate'].planned_h
    f['standby']=x['Native'].standby_h-x['Candidate'].standby_h
    f['off']=f.plan+f.standby
    f['trips']=x['Native'].trips-x['Candidate'].trips
    f['exc']=x['Native'].online_exc-x['Candidate'].online_exc
    f['net_no_charges']=x['Native'].net_cost-x['Candidate'].net_cost
    f['delivery_pct']=x['Candidate'].load_delivery_pct-x['Native'].load_delivery_pct
    f['later_lp']=de.later_lp_full.reindex(des.seed,fill_value=0)*f.switch
    f['later_rh']=de.later_rh_full.reindex(des.seed,fill_value=0)*f.switch
    assert not f.isna().any().any()
    branches.append(f)
    for group in ['short_high','short_low','long_high','long_low','changed','all_eligible']:
        z=de if group=='all_eligible' else de[sign!=0] if group=='changed' else de[de.group==group]
        means.append(dict(profile=lab,group=group,eligible=len(z),benefit_after=z.gain.mean(),availability_value=z.funds.mean(),payment=4.2,lp_alone_minus_joint=z.net.mean(),less_expensive_joint=(z.net>1.e-7).sum(),more_expensive_joint=(z.net< -1.e-7).sum(),later_lp=z.later_lp_full.sum(),later_rh=z.later_rh_full.sum()))
score.store('mechanism',means)
agg=sum(branches)/2
np.testing.assert_allclose(agg.net,agg.gain-agg.funds-agg.price,rtol=0.,atol=1.e-7)
out=[]
for i in ['original','equal_scenarios',*sorted(des.stratum.unique())]:
    m=np.ones(len(des))
    if i=='equal_scenarios':m=180/des.groupby('stratum').seed.transform('size').to_numpy()
    elif i!='original':m=(des.stratum==i).astype(float).to_numpy()
    m=m*len(des)/m.sum()
    y=agg.to_numpy()*m[:,None]
    l,h=np.quantile(w@y,[.025,.975],axis=0)
    for j,col in enumerate(agg):
        out.append(dict(weight=i,metric=col,estimate=y[:,j].mean(),low95=l[j],high95=h[j]))
score.store('contributions',out)
delta=agg.net.to_numpy()
score.store('blocks',[dict(block=k,n=len(t),original_minus_rule=t.net.mean(),positive=(t.net>1.e-7).sum(),zero=(abs(t.net)<=1.e-7).sum(),negative=(t.net< -1.e-7).sum()) for k,t in agg.groupby(des.block.to_numpy())])
print(pd.DataFrame(means).query("group=='changed'").round(3).to_string(index=False))
print(pd.DataFrame(out).query("metric=='net' or weight=='original' and metric in ['gain','funds','price']").round(4).to_string(index=False))