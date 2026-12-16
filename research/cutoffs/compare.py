"""Secondary diagnostics. Does not modify the primary outcomes or rule."""
import os,sys
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import pandas as pd,numpy as np,json
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent/'holdout'))
import score
def store(name,rows):
    df=pd.DataFrame(rows)
    file=p/(name+'.csv')
    if file.exists():
        pd.testing.assert_frame_equal(df,pd.read_csv(file),check_exact=False,check_dtype=False,rtol=1e-7,atol=1e-7)
    else:df.to_csv(file,float_format='%.13g',index=False,lineterminator='\n')
des=pd.read_csv(p.parent/'holdout/design.csv')
w=score.seed_weights(des)
def stats(y,mask=None):
    if mask is None:mask=np.ones(len(des),bool)
    n=int(np.sum(mask));assert n>0
    obs=y[mask]
    val=(w @ np.where(mask,y,0.))/(w @ mask.astype(float))
    assert np.all(np.isfinite(val))
    lo,hi=np.quantile(val,[.025,.975])
    return dict(n=n,estimate=np.mean(obs),low95=lo,high95=hi,median=np.median(obs),positive=np.sum(obs>1.e-7),zero=np.sum(np.abs(obs)<=1.e-7),negative=np.sum(obs< -1.e-7))
q=pd.read_csv(p/'legacy_inputs.csv').query("eligible==1")
x=q[['d1','d2']].max(axis=1).to_numpy()
u=np.unique(x);cuts=(u[:-1]+u[1:])/2
v=(x[:,None]<=cuts).T @ (q.Gplanned+q.Gstandby-q.Dplanned-q.Dstandby).to_numpy()
cut,tied=cuts[v==v.max()]
assert cut==0.5554141678056632
levels=[('fixed',25,cut),('tie',25,tied),('shorter',23,cut),('longer',27,cut),('lower',25,cut-.025),('higher',25,cut+.025)]
groups=['short_high','short_low','long_high','long_low']
x={};d={};cells=[];robust=[];saves={};adj=[];counts=[];means=[]
h1=p.parent/'holdout'
for profile,folder in [('S',h1/'adaptive'),('H1',h1/'adaptiveH'),('H2',p.parent/'futureH2/adaptiveH')]:
    z,e=score.get(folder,profile,des)
    x[profile]=z;d[profile]=e
    for name,m in z.items():
        t=m.mean().to_dict()
        for k in ['online_periods','online_exc','trips','proactive']:t[k+'_total']=m[k].sum()
        means.append(dict(profile=profile,policy=name,**t))
    for group in groups+['no_opportunity']:
        a=e.group==group
        counts.append(dict(profile=profile,group=group,starts=a.sum(),joint=e.loc[a,'selected_joint'].sum(),added=e.loc[a,'added_joint'].sum(),removed=e.loc[a,'removed_joint'].sum()))
    for group in groups:
        a=(e.group==group).to_numpy()
        for metric in ['cost','planned_h','standby_h','downtime_h','charge','net_cost']:
            y=(z['Joint'][metric]-z['LP'][metric]).to_numpy()
            cells.append(dict(profile=profile,group=group,metric=metric,**stats(y,a)))
    for name,N,L in levels:
        group=(e.eligible==1)&(e.N<N)&(e.RH>L)
        vals=np.where(group,z['Joint'].cost,z['LP'].cost)
        if name=='fixed':np.testing.assert_allclose(vals,z['Candidate'].cost,rtol=0,atol=1e-8)
        saves[profile,name]=z['Native'].cost.to_numpy()-vals
        robust.append(dict(profile=profile,variant=name,periods=N,loss=L,joint_starts=sum(group),**stats(saves[profile,name])))
    for other in score.pairs:
        # Profile differences and increments between alternative single conditions.
        for metric in score.fmt:
            y=(z[other][metric]-z['Candidate'][metric]).to_numpy()
            adj.append(dict(profile=profile,reference=other,metric=metric,**stats(y)))
for name,N,L in levels:
    y=(saves['S',name]+saves['H1',name])/2
    a=sum(t['joint_starts'] for t in robust if t['variant']==name and t['profile'] in ('S','H1'))
    robust.append(dict(profile='SH',variant=name,periods=N,loss=L,joint_starts=a,**stats(y)))
for k in score.fmt:
    gap=lambda a:(x[a]['Native'][k]-x[a]['Candidate'][k]).to_numpy()
    adj.append(dict(profile='H2 minus H1',reference='Native',metric=k,**stats(gap('H2')-gap('H1'))))
store('cell_outcomes',cells)
store('profile_means',means)
store('group_counts',counts)
store('sensitivity',robust)
store('profile_differences',adj)
base=pd.read_csv(h1/'effects.csv').query("profile=='SH' and reference=='Native' and metric=='cost'").iloc[0]
record=pd.DataFrame(robust).query("profile=='SH' and variant=='fixed'").iloc[0]
for k in ['estimate','low95','high95','positive','negative','zero']:
    assert abs(base[k]-record[k])<1.e-7,k
print('Matched primary estimate and verified paired contrasts with H2, group contrasts and local sensitivity.')
print(pd.DataFrame(robust).query("profile=='SH' or variant=='fixed'").round(4).to_string(index=False))