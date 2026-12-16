"""Prospective internal validation and secondary paired contrasts.
Run with --base before the additional constant-weight control is available.
"""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import pandas as pd,numpy as np, json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
fmt=['cost','downtime_h','standby_h','planned_h','net_cost','charge','online_exc','online_periods','trips','proactive','load_delivery_pct','ending_budget']
pairs=['Native','Joint','LP','Time','Reheater','Intersection','Difference']
def store(name,y):
 p=R/(name+'.csv')
 df=pd.DataFrame(y)
 if p.exists():
    pd.testing.assert_frame_equal(df,pd.read_csv(p),check_dtype=False,check_exact=False,atol=1.e-7,rtol=1.e-7)
 else:df.to_csv(p,index=False,float_format='%.12g',lineterminator='\n')
def seed_weights(des):
 rng=np.random.default_rng(37174201)
 w=np.zeros((20000,len(des)),dtype=np.float64)
 for _,ix in sorted(des.groupby(['block','stratum']).indices.items()):
    m=len(ix)
    w[:,ix]=rng.multinomial(m,np.full(m,1./m),len(w))
 assert np.all(w.sum(axis=1)==len(des))
 return w/len(des)
def get(folder,profile,des):
 dec=pd.read_csv(folder/'decision_records.csv',float_precision='round_trip').set_index('seed').reindex(des.seed)
 ar=pd.read_csv(folder/'arm_records.csv',float_precision='round_trip')
 assert len(dec)==720 and np.array_equal(dec.index,des.seed)
 valid=dec.eligible==1
 assert len(ar)==len(dec)+2*valid.sum()
 assert (dec.loc[valid,'N']==46-dec.loc[valid,'s']).all()
 assert (dec.loc[valid,'RH']==dec.loc[valid,['d1','d2']].max(axis=1)).all()
 late=(dec.N<25)
 high=(dec.RH>0.5554141678056632)
 gate=late&high&valid
 assert (dec.loc[valid,'Time']==(~late)[valid].astype(int)).all()
 assert (dec.loc[valid,'Reheater']==(~high)[valid].astype(int)).all()
 assert (gate[valid]==~((dec.loc[valid,'Time']==1)|(dec.loc[valid,'Reheater']==1))).all()
 assert (dec.loc[valid,'Both']==((~late)&(~high))[valid]).all()
 assert not (ar.overruns>0).any()
 # spent_at_end is checked against the 16-unit balance and direct job charges below.
 ar['ending_budget']=16-ar.direct
 g=ar[ar.arm=='G'].set_index('seed').reindex(des.seed)
 d=ar[ar.arm=='D'].set_index('seed').reindex(des.seed)
 assert g.cost.notna().all() and d.cost.notna().equals(valid)
 native=ar[ar.native==1].set_index('seed').reindex(des.seed)
 assert native.cost.notna().all()
 def apply(mask):
    z=g[fmt].copy();z.loc[mask]=d.loc[mask,fmt];return z
 out={'Native':native[fmt],'Joint':g[fmt],'LP':apply(valid),'Candidate':apply(valid&~gate)}
 for name,field in [('Time','Time'),('Reheater','Reheater'),('Intersection','Both'),('Difference','Difference')]:
    out[name]=apply(valid&(dec[field]==1))
 np.testing.assert_allclose(out['Native'],apply(valid&(dec.Natural==1)),atol=1.e-8,rtol=0.)
 z=dec[['eligible','s','N','RH','B','Natural']].copy()
 z['profile']=profile;z['selected_joint']=gate.astype(int)
 z['added_joint']=(gate&(dec.Natural==1)).astype(int)
 z['removed_joint']=(valid&~gate&(dec.Natural==0)).astype(int)
 z['group']=np.where(valid,np.where(late,np.where(high,'short_high','short_low'),np.where(high,'long_high','long_low')),'no_opportunity')
 z['native_cost']=out['Native'].cost;z['candidate_cost']=out['Candidate'].cost
 z['native_minus_candidate']=z.native_cost-z.candidate_cost
 z['candidate_hours']=out['Candidate'].downtime_h
 z['native_hours']=out['Native'].downtime_h
 assert np.max(np.abs(z.loc[(z.added_joint+z.removed_joint)==0,'native_minus_candidate']))<1.e-7
 return out,z.reset_index()
def format_fixed(des,p):
 z=pd.read_csv(R.parent/'holdout_fixed'/'cycle.csv',float_precision='round_trip')
 z=z[z.profile==p].set_index('seed').reindex(des.seed)
 assert len(z)==720 and z.cost.notna().all()
 if 'downtime_h' not in z:z['downtime_h']=z.hours
 if 'ending_budget' not in z:z['ending_budget']=z.budget_rem_end if 'budget_rem_end' in z else 16-z.direct
 return z[fmt]
def run(fixed):
 des=pd.read_csv(R/'design.csv')
 assert len(des)==720 and des.seed.nunique()==720 and (des.seed==37170000+100000*(des.block-1)+31*des.i+7).all()
 weights=seed_weights(des)
 x={};b=[];labels=list(pairs)
 for p,mode in [('S','adaptive'),('H','adaptiveH')]:
    x[p],e=get(R/mode,p,des);b.append(e)
    if fixed:x[p]['K']=format_fixed(des,p)
 if fixed:labels.append('K')
 z=pd.concat(b,ignore_index=True)
 store('decisions',z)
 x['SH']={k:(x['S'][k]+x['H'][k])/2 for k in x['S']}
 means=[];effects=[]
 for profile,y in x.items():
    for pol,frame in y.items():
        m=frame.mean().to_dict()
        if profile!='SH':
            for key in ['online_exc','online_periods','trips','proactive']:
                m[key+'_total']=frame[key].sum()
        means.append(dict(profile=profile,policy=pol,**m))
    for alt in labels:
        dif=y[alt]-y['Candidate']
        boot=weights @ dif.to_numpy()
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j,k in enumerate(fmt):
            v=dif[k].to_numpy()
            if np.isnan(v).all():continue
            effects.append(dict(profile=profile,reference=alt,metric=k,estimate=np.mean(v),low95=lo[j],high95=hi[j],median=np.median(v),positive=sum(v>1.e-7),zero=sum(np.abs(v)<=1.e-7),negative=sum(v< -1.e-7)))
 suffix='' if fixed else '_base'
 store('means'+suffix,means)
 store('effects'+suffix,effects)
 print(z.groupby(['profile','group'])[['eligible','selected_joint','added_joint','removed_joint']].agg(['size','sum']).to_string())
 print(pd.DataFrame(effects).query("profile=='SH' and metric=='cost'").round(4).to_string(index=False))
if __name__=='__main__':run('--base' not in sys.argv)
