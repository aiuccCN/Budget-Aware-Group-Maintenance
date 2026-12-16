"""Retrospective accounting for changes in the ordering of the three continuations.

This script never modifies the original rule or simulates a new trajectory.
It uses per-period ledgers. The validation observations retain the original
seed and profile. Rows are counts of simulated opportunities, not plants or
independent sampling units. Call without options to audit the supplied CSVs.
"""
from pathlib import Path
import sys
import score
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
eps=1.e-7
def read(p):
    return pd.read_csv(p,float_precision='round_trip')

def save(key,data):
    p=base/(key+'.csv')
    if '--write' in sys.argv and not p.exists():
        data.to_csv(p,index=False,float_format='%.17g',lineterminator='\n')
    pd.testing.assert_frame_equal(data.reset_index(drop=True),read(p),check_exact=False,check_dtype=False,rtol=1.e-9,atol=1.e-8)

def get(folder,profile,cohort):
    meta=read(folder/'decision_records.csv')
    assert len(meta)==meta.seed.nunique()==720
    periods=read(folder/'executed_periods.csv.gz')
    x=meta[meta.eligible==1].copy()
    y=periods.merge(x[['seed','s']],on='seed',validate='many_to_one')
    assert (y.groupby(['seed','arm']).size()==48).all()
    assert len(y)==len(x)*3*48
    def aggregate(mask):
        return y[mask].groupby(['seed','arm']).period_cost.sum().unstack().reindex(x.seed,fill_value=0).rename(columns={'G':'J','D':'A','L':'W'})
    total=aggregate(y.t>=0)
    prior=aggregate(y.t<y.s)
    job=aggregate((y.t>=y.s)&(y.t<y.s+2))
    after=aggregate(y.t>=y.s+2)
    for k in ('A','W'):
        np.testing.assert_allclose(prior.J,prior[k],atol=eps,rtol=0)
        np.testing.assert_allclose(job.J-job[k],4.2,atol=eps,rtol=0)
    np.testing.assert_allclose(total,prior+job+after,atol=eps,rtol=0)
    funds=y[y.t==y.s+2].pivot(index='seed',columns='arm',values='planner_balance')
    np.testing.assert_allclose(funds.G,funds.L,atol=eps,rtol=0)
    np.testing.assert_allclose(funds.D-funds.L,4.2,atol=eps,rtol=0)
    x=x.set_index('seed')
    out=total[['J','W','A']].copy()
    out.insert(0,'profile',profile)
    out.insert(0,'cohort',cohort)
    out['extra_joint']=((x.Natural==1)&(x.RH>0.5554141678056632)&(x.N<25)).astype(int)
    out['subsequent_benefit']=after.W-after.J
    out['retaining_funds']=after.W-after.A
    out['excess_joint_cost']=total.J-total.A
    out['gross_increase']=out.excess_joint_cost.clip(lower=0)
    out['extra_maintenance_price']=4.20
    np.testing.assert_allclose(out.excess_joint_cost,4.2+out.retaining_funds-out.subsequent_benefit,rtol=0,atol=eps)
    assert ((out.J-out.W).abs()>eps).all() and ((out.J-out.A).abs()>eps).all()
    out['joint_cheaper_than_W']=(out.J<out.W).astype(int)
    out['joint_cheaper_than_A']=(out.J<out.A).astype(int)
    return out.reset_index().rename_axis(None,axis='columns')

def describe(t):
    rows=[]
    for (cohort,profile),part in t.groupby(['cohort','profile'],sort=False):
        for sample,s in [('eligible',part),('added',part[part.extra_joint==1])]:
            for (first,second),r in s.groupby(['joint_cheaper_than_W','joint_cheaper_than_A'],sort=True):
                rows.append(dict(cohort=cohort,profile=profile,sample=sample,J_less_than_W=first,J_less_than_A=second,
                    n=len(r),opportunities=len(s),seeds=r.seed.nunique(),mean_J_minus_A=r.excess_joint_cost.mean(),
                    sum_increases=r.gross_increase.sum(),share_of_increases=r.gross_increase.sum()/s.gross_increase.sum()))
    return pd.DataFrame(rows)

def report(t):
    summary=describe(pd.concat([t,t.assign(profile='pooled')],ignore_index=True))
    save('reversal_ledger',t)
    save('reversal',summary)
    v=t.query("cohort=='validation' and extra_joint==1")
    assert len(v)==492 and (v.gross_increase>0).sum()==200
    match=read(base/'decisions.csv').query("added_joint==1")[['seed','profile','native_minus_candidate']].copy()
    match['profile']=match.profile.replace({'H':'H1'})
    d=v.merge(match,on=['seed','profile'],validate='1:1')
    assert len(d)==492
    np.testing.assert_allclose(d.native_minus_candidate,-d.excess_joint_cost,atol=eps,rtol=0)
    # Preserve both profiles when deleting a seed. This is an influence check,
    # not a confidence interval or a replacement for the prespecified analysis.
    u=v.assign(reverse_increase=v.gross_increase*v.joint_cheaper_than_W).groupby('seed')[['gross_increase','reverse_increase']].sum()
    left=u.sum()-u
    f=left.reverse_increase/left.gross_increase
    save('reversal_influence',left.assign(fraction=f).reset_index().rename(columns={'seed':'omitted_seed'}))
    # A descriptive ratio conditional on a positive increase. Resample all
    # 720 seed rows jointly across profiles, including zero contributions.
    des=read(base/'design.csv')
    w=score.seed_weights(des)
    totals=w @ u.reindex(des.seed,fill_value=0).to_numpy()
    assert np.all(totals[:,0]>0)
    lower,upper=np.quantile(totals[:,1]/totals[:,0],[.025,.975])
    part=v.query('joint_cheaper_than_W==1 and joint_cheaper_than_A==0').copy()
    for profile,mode in [('S','adaptive'),('H1','adaptiveH')]:
        records=read(base/mode/'executed_periods.csv.gz')
        charges=records.groupby(['seed','arm']).penalty.sum().unstack()
        chk=read(base/mode/'arm_records.csv').pivot(index='seed',columns='arm',values='charge')
        for arm in ['G','D','L']:
            np.testing.assert_allclose(charges[arm],chk[arm],rtol=0,atol=eps,equal_nan=True)
        ii=part.profile==profile
        part.loc[ii,'extra_charges']=part.loc[ii,'seed'].map(charges.G-charges.D)
    part['difference_without_charges']=part.excess_joint_cost-part.extra_charges
    assert len(part)==19 and part.seed.nunique()==17 and not part.extra_charges.isna().any()
    save('reversal_charges',part)
    summary_row=dict(gross=v.gross_increase.sum(),subset=part.gross_increase.sum(),fraction=part.gross_increase.sum()/v.gross_increase.sum(),
        low95=lower,high95=upper,leave_one_out_min=f.min(),leave_one_out_max=f.max(),charge_difference=part.extra_charges.sum(),
        still_higher_ignoring_charges=(part.difference_without_charges>eps).sum())
    save('reversal_share',pd.DataFrame([summary_row]))
    print(summary_row)
    print(summary.query("profile=='pooled'").to_string(index=False))
    print('Omitting one affected seed, both profiles at once, min and max share:',f.min(),f.max())
if __name__=='__main__':
    tables=[get(root/k,profile,cohort)
        for root,cohort in [(base.parent/'replay_clean','development'),(base,'validation')]
        for k,profile in [('adaptive','S'),('adaptiveH','H1')]]
    report(pd.concat(tables,ignore_index=True))
