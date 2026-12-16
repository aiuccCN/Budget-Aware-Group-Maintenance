"""Paired resampling by physical history. Never resample optimizer restarts as equipment histories."""
from prepare import *
import pandas as pd
N=20000
ALG=['DP','PPO','PSO','PSO_R']
def setup_weights(x):
    assert x.id.is_unique and len(x)==40
    rng=np.random.default_rng(687421)
    counts=np.zeros((N,len(x)),np.int8)
    for k in range(4):
        g=x[x.stratum==k]
        assert len(g)==10 and set(g.profile)=={'S'} and g.seed.is_unique
        counts[:,g.index]=rng.multinomial(10,np.full(10,.1),size=N)
    assert np.all(counts.sum(1)==40)
    return counts
def ci(z,weights):
    draws=weights@z
    q=np.quantile(draws,[.025,.975],axis=0)
    return q
def summarize(write=True):
    df=pd.read_csv(D/'verified_paths.csv')
    x=pd.read_csv(D/'selected.csv').sort_values(['stratum','r','profile']).reset_index(drop=True)
    assert len(df)==6400
    df['joint_at_first']=(df['first']=='R2L2').astype(float)
    df['full_time']=df.wall_s
    counts=setup_weights(x)

    collapsed=df.groupby(['id','mode','fee','method'])[['J','gap','hit','first_gap','first_hit','remaining_gap','joint_at_first','wall_s']].mean().reset_index()
    if write:collapsed.to_csv(D/'state_means.csv',index=False)
    order=['J','gap','hit','first_gap','first_hit','remaining_gap','joint_at_first']
    selected=[];contrasts=[];loo=[];raw=[]
    for mode in ['replan','frozen']:
        data=collapsed[collapsed['mode']==mode]
        for fee in [None,*FEES]:
            use=data if fee is None else data[data.fee==fee]
            sub=use.groupby(['id','method'])[order].mean()
            cube={arm:sub.xs(arm,level='method').loc[x.id].to_numpy() for arm in ALG}
            full=np.column_stack([cube[a] for a in ALG])
            paired=np.column_stack([cube[a]-cube[b] for a,b in [('PPO','PSO'),('PPO','PSO_R'),('PSO_R','PSO')]])
            out=np.column_stack((full,paired))
            combos=[('all',np.ones(len(x),bool))]+[(p,(x.profile==p).to_numpy()) for p in ['S']]+[(TYPES[k],(x.stratum==k).to_numpy()) for k in range(4)]
            for frame,mask in combos:
                cc=counts[:,mask].astype(float);cc/=cc.sum(1,keepdims=True)
                ans=out[mask];avg=ans.mean(0);z=ci(ans,cc)
                head=dict(mode=mode,fee='all' if fee is None else str(fee),frame=frame,states=mask.sum(),seeds=x.loc[mask].seed.nunique())
                d=0
                for method in ALG+['PPO-PSO','PPO-PSO_R','PSO_R-PSO']:
                    row=dict(**head,method=method)
                    for key in order:
                        row[key]=avg[d];row[key+'_lo']=z[0,d];row[key+'_hi']=z[1,d];d+=1
                    if method in ALG:selected.append(row)
                    else:contrasts.append(row)
            d=cube['PPO'][:,0]-cube['PSO'][:,0]
            for omit in np.sort(x.seed.unique()):
                keep=x.seed.to_numpy()!=omit
                vals=[d[keep&(x.stratum.to_numpy()==k)&(x.profile.to_numpy()==p)].mean() for k in range(4) for p in ['S']]
                mean=float(np.mean(vals))
                loo.append(dict(mode=mode,fee=fee if fee is not None else 'all',seed=omit,delta=mean,reverse=int(mean*d.mean()<0)))
            rawgroup=df[df['mode']==mode]
            if fee is not None:rawgroup=rawgroup[rawgroup.fee==fee]
            f=rawgroup.pivot(index=['id','fee','rep'],columns='method',values='J')
            for a,b in [('PPO','PSO'),('PPO','PSO_R'),('PSO_R','PSO')]:
                dif=(f[a]-f[b]).to_numpy()
                raw.append(dict(mode=mode,fee='all' if fee is None else fee,contrast=a+'-'+b,lower=sum(dif<-1.e-7),
                                tied=sum(abs(dif)<=1.e-7),higher=sum(dif>1.e-7),n=len(dif)))
    est=pd.DataFrame(selected);ct=pd.DataFrame(contrasts)
    if write:est.to_csv(D/'estimates.csv',index=False);ct.to_csv(D/'contrasts.csv',index=False)
    if write:pd.DataFrame(loo).to_csv(D/'omit_history.csv',index=False);pd.DataFrame(raw).to_csv(D/'paired_counts.csv',index=False)
    agg=dict(n=('id','size'),J=('J','mean'),mean_gap=('gap','mean'),hits=('hit','sum'),first_hits=('first_hit','sum'),
             first_gap=('first_gap','mean'),subsequent_gap=('remaining_gap','mean'),p95=('gap',lambda s:s.quantile(.95)),
             max_gap=('gap','max'),calls=('n_search','sum'),steps=('transitions','sum'),wall_per_path=('wall_s','mean'),
             avg_cpu_per_path=('cpu_s','mean'),C_agree=('joint_at_first','mean'))
    out=df.groupby(['mode','method']).agg(**agg).reset_index()
    result=dict(estimates=est,contrasts=ct,overall=out)
    for name,key in [('by_fee','fee'),('by_profile','profile')]:
        result[name]=df.groupby(['mode','method',key]).agg(**agg).reset_index()
    if not write:return result
    for name in ('overall','by_fee','by_profile'):
        result[name].to_csv(D/(name+'.csv'),index=False)
    calls=pd.read_csv(D/'solver_calls.csv')
    timing=calls.groupby(['method','h']).agg(n=('steps','size'),steps=('steps','sum'),wall=('wall_s','mean'),
                median_wall=('wall_s','median'),cpu=('cpu_s','mean'),p95_wall=('wall_s',lambda v:v.quantile(.95)))
    timing.to_csv(D/'timing.csv')
    print(out.to_string(index=False))
    print(ct[(ct['mode']=='replan')&(ct.method=='PPO-PSO')&((ct.fee=='all')|(ct.frame=='all'))][['frame','fee','J','J_lo','J_hi']].to_string(index=False))
    assert abs(float(ct.iloc[0].J)-(df[(df['mode']=='replan')&(df.method=='PPO')].J.mean()-df[(df['mode']=='replan')&(df.method=='PSO')].J.mean()))<1.e-8
if __name__=='__main__':summarize()

