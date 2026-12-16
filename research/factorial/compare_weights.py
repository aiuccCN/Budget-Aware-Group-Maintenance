"""Check the additional 2 by 2 extension without reselecting any weights."""
import os,sys,json
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import pandas as pd,numpy as np
r=Path(__file__).resolve().parent
h=r.parent/'holdout'
sys.path.insert(0,str(h))
import score
def store(name,rows):
    df=pd.DataFrame(rows)
    file=r/(name+'.csv')
    if file.exists():
        pd.testing.assert_frame_equal(df,pd.read_csv(file),check_exact=False,check_dtype=False,rtol=1e-7,atol=1e-7)
    else:df.to_csv(file,float_format='%.13g',index=False,lineterminator='\n')
des=pd.read_csv(r/'design.csv')
pd.testing.assert_frame_equal(des,pd.read_csv(h/'design.csv'))
w=score.seed_weights(des)
data={};out=[];support=[];measures=[];saved=[]
for profile,mode,other in [('S','tuned','adaptive'),('H','tunedH','adaptiveH')]:
    k,t=score.get(r/mode,profile,des)
    g,u=score.get(h/other,profile,des)
    control=score.format_fixed(des,profile)
    assert list(control.columns)==score.fmt and not control.isna().any().any()
    for key in score.fmt:
        np.testing.assert_allclose(k['Native'][key],control[key],atol=1e-7,rtol=1e-8,err_msg=key)
    data[profile]={'G':g['Native'],'K':k['Native'],'Grule':g['Candidate'],'Krule':k['Candidate']}
    for key,d in [('G',u),('K',t)]:
        for name,part in d.groupby('group'):
            support.append(dict(profile=profile,weights=key,cell=name,count=len(part),selected=part.selected_joint.sum(),added=part.added_joint.sum(),removed=part.removed_joint.sum()))
        for a in d.itertuples():
            saved.append(dict(profile=profile,weights=key,seed=a.seed,group=a.group,added=a.added_joint,removed=a.removed_joint,native=a.native_cost,rule=a.candidate_cost,saving=a.native_minus_candidate))
data['SH']={k:(data['S'][k]+data['H'][k])/2 for k in data['S']}
for pr,y in data.items():
    for name,f in y.items():
        m=f.mean().to_dict()
        if pr!='SH':
            for key in ['online_exc','online_periods','trips','proactive']:m[key+'_total']=f[key].sum()
        measures.append(dict(profile=pr,policy=name,**m))
    dg=y['G']-y['Grule'];dk=y['K']-y['Krule'];r1=y['Krule']-y['Grule'];r0=y['K']-y['G']
    np.testing.assert_allclose(r1-r0,dg-dk,atol=1e-8)
    for label,frame in [('adaptive_gain',dg),('fixed_gain',dk),('constant_minus_adaptive_rule',r1),('interaction',dg-dk),('constant_minus_adaptive_native',r0)]:
        samples=frame.to_numpy().astype(float)
        bs=w@samples
        lo,hi=np.quantile(bs,[.025,.975],axis=0)
        for j,key in enumerate(score.fmt):
            a=samples[:,j];assert np.isfinite(a).all()
            out.append(dict(profile=pr,contrast=label,metric=key,estimate=a.mean(),low95=lo[j],high95=hi[j],median=np.median(a),positive=sum(a>1.e-7),zero=sum(abs(a)<=1.e-7),negative=sum(a< -1.e-7)))
effects=pd.DataFrame(out)
obs=effects.query("contrast=='adaptive_gain'").sort_values(['profile','metric'])
orig=pd.read_csv(h/'effects.csv').query("reference=='Native'").sort_values(['profile','metric'])
fields=['estimate','low95','high95','positive','zero','negative']
np.testing.assert_allclose(obs[fields],orig[fields],atol=1.e-7,rtol=1.e-7)
store('paired_effects',out)
store('outcomes',measures)
store('support',support)
store('cycle_contrasts',saved)
print('Independent constant-weight control checked for both profiles on all seeds.')
print(effects.query("metric=='cost' and profile=='SH'").round(4).to_string(index=False))