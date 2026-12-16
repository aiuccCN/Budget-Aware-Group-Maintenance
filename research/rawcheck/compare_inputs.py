"""Paired raw-reading rank check for two archived sequences."""
import os,sys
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
od=pd.read_csv(r.parent/'field/field_ordinals.csv')
out=[];measures=[];changes=[]
for k,orig in [(1,h/'adaptiveH'),(2,r.parent/'futureH2/adaptiveH')]:
    label='H'+str(k)
    chk=od[od.segment==label]
    check=pd.read_csv(r/f'observed{k}.csv',float_precision='round_trip')
    assert len(check)==48
    np.testing.assert_array_equal(chk.period_idx,check.period_idx)
    np.testing.assert_array_equal(chk.observed_hp,check['rank'])
    np.testing.assert_allclose(1.080+0.130*(chk.observed_hp/int(os.environ['BGM_REFERENCE_COUNT'])),check.u_mw_sim,atol=1e-14,rtol=0.)
    for folder,col in [(orig,'grid_hp'),(r/f'observed{k}','observed_hp')]:
        if col=='grid_hp':
            np.testing.assert_allclose(1.080+0.130*(chk[col]/int(os.environ['BGM_REFERENCE_COUNT'])),pd.read_csv(folder.parent/'profile.csv').u_mw_sim,atol=1e-12,rtol=0.)
    g,a=score.get(orig,label,des)
    b,c=score.get(r/f'observed{k}',label+'R',des)
    for inp,records,req in [('grid',g,a),('direct',b,c)]:
        for pol in ['Native','Candidate','Joint','LP','Time','Reheater']:
            m=records[pol].mean().to_dict()
            for key in ['online_exc','online_periods','trips','proactive']:m[key+'_total']=records[pol][key].sum()
            measures.append(dict(profile=label,source=inp,policy=pol,eligible=req.eligible.sum(),chosen=req.selected_joint.sum(),**m))
    changes.append(dict(profile=label,eligibility_changes=(a.eligible!=c.eligible).sum(),joint_decision_incidence_changes=(a.selected_joint!=c.selected_joint).sum(),qualified_both=((a.eligible==1)&(c.eligible==1)).sum()))
    dg=g['Native']-g['Candidate'];db=b['Native']-b['Candidate']
    for kind,df in [('grid_saving',dg),('direct_saving',db),('direct_minus_grid_saving',db-dg)]:
        y=df.to_numpy().astype(float)
        lo,hi=np.quantile(w@y,[.025,.975],axis=0)
        for j,m in enumerate(score.fmt):
            q=y[:,j];assert np.isfinite(q).all()
            out.append(dict(profile=label,contrast=kind,metric=m,estimate=q.mean(),low95=lo[j],high95=hi[j],median=np.median(q),positive=(q>1.e-7).sum(),zero=(np.abs(q)<=1.e-7).sum(),negative=(q< -1.e-7).sum()))
store('differences',out)
store('policy_means',measures)
store('changes',changes)
print('Confirmed both original sequences and both observed-reading rank reconstructions.')
print(pd.DataFrame(out).query("metric=='cost'").round(4).to_string(index=False))