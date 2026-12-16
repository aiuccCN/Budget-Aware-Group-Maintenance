"""Recheck all 160 deterministic forecasts, serialized search decisions, summaries and intervals.

By default use Python 3.11+, NumPy and pandas. --milp reruns the MILP solver
for every problem (SciPy). --example reruns one set of PPO and PSO calls.
--rerun-all repeats the entire stochastic search, potentially taking over an hour.
"""
from run import *
from audit import verify as scalar_verify
import pandas as pd
import argparse
SOLVERS=['DP','PPO','PSO','PSO_R']
GROUPS=['all','S',*TYPES]
F=FEES
def check(a,b,atol=1.e-8):
    np.testing.assert_allclose(a,b,atol=atol,rtol=0)
def read(name):
    return pd.read_csv(D/(name+'.csv'))
def screening():
    sub=read('selected')
    assert len(sub)==40 and sub.id.is_unique and sub.seed.is_unique
    assert set(sub.profile)=={'S'} and set(sub.scenario)==set(TYPES)
    assert sub.groupby('stratum').size().eq(10).all()
    assert len(bank())==40 and sub.id.str.endswith('_S').all()
    print('Synthetic subset: 40 distinct states, 10 per stratum.')
    return sub
def calls(d):
    c=read('solver_calls')
    assert len(c)==9565 and c.steps.sum()==191296800 and set(c.profile)=={'S'}
    assert not c.duplicated(['id','fee_idx','rep','method','h']).any()
    assert (c.optimizer_seed==30000000+100000*c.stratum+500*c.r+100*c.fee_idx+10*(c.rep-1)).all()
    assert (c.call_seed==c.optimizer_seed+c.h).all()
    rem=5-c.h
    assert (c.steps==np.where(c.method=='PPO',20000,rem*(20000//rem))).all()
    key=['id','fee_idx','rep','method']
    sums=c.groupby(key).steps.agg(['sum','size'])
    planned=d.query("mode=='replan' and method!='DP'").set_index(key)
    assert len(sums)==len(planned)==2400
    check(sums['sum'],planned.loc[sums.index].transitions)
    check(sums['size'],planned.loc[sums.index].n_search)
    print('Call budget and key checks:',len(c),'searches.')
    return {(row.id,row.fee_idx,row.rep,row.method,row.h):row for row in c.itertuples(index=False)}
def replay(log,lookup,z,opt):
    cert=read('exact').set_index(['id','fee'])
    assert set(log.profile)=={'S'} and set(read('exact').profile)=={'S'}
    assert len(log)==6400 and set(log.method)==set(SOLVERS)
    assert not log.duplicated(['id','fee','rep','method','mode']).any()
    assert log.groupby(['id','fee','method','mode']).size().eq(5).all()
    assert len(cert)==160 and cert.milp_error.abs().max()<1e-7
    assert np.all(log.optimizer_seed==30000000+100000*log.stratum+500*log.r+100*log.fee_idx+10*(log.rep-1))

    totals=[]
    ran=0
    for (st,fee),rows in log.groupby(['id','fee'],sort=False):
        key=f'{st}_f{F.index(fee)}'
        ref=cert.loc[(st,fee)]
        old=load(z,key)
        m,same,removed=update(old)
        m['cert']=ref.min_milp
        if opt.milp:
            val,sec=certificate(m)
            check(val,m['cert'],1.e-7)
        tr=tree.build(m);V,rule=dp(tr)
        assert same==ref.equal_floor_slots and removed==ref.duplicates_bounded
        assert len(tr['path'])==ref.npaths and len(tr['child'])==ref.nnode
        check(tr['spec'][4],fee)
        check(V[0],ref.min_milp)
        assert rows.seed.nunique()==1 and int(tr['spec'][1])==rows.seed.iloc[0]
        scores=tr['loss'][tr['path']].sum(axis=1)
        optimal=np.flatnonzero(abs(scores-V[0])<1e-7)
        assert len(optimal)==1
        first=tr['code'][optimal[0]]
        plan=' '.join(ACTIONS[k] for k in first)
        assert plan==ref.exact_plan
        totals.append((st,fee,plan,V[0]))
        for r in rows.itertuples():
            path=[ACTIONS.index(name) for name in r.plan.split()]
            res=forward(tr,path,V,rule)
            scalar_verify(m,res)
            assert abs(res['J']-r.J)<1.e-8 and abs(res['gap']-r.gap)<1.e-8
            assert abs(res['stage_gap'][0]-r.first_gap)<1.e-8
            assert int(abs(res['gap'])<1.e-7)==r.hit
            assert int(abs(res['stage_gap'][0])<1.e-7)==r.first_hit
            assert abs(sum(res['paid'])-r.cash_paid)<1.e-8
            if r.method=='DP':
                assert r.n_search==0 and r.hit==1
                continue
            if r.mode=='frozen':continue
            for h,node in enumerate(res['nodes'][:-1]):
                if (tr['child'][node]>=0).sum()==1:continue
                call=lookup.pop((r.id,r.fee_idx,r.rep,r.method,h))
                issued=[ACTIONS.index(s) for s in call.issued.split()]
                assert len(issued)==5-h and issued[0]==path[h] and call.action==ACTIONS[path[h]]
                if h==0:
                    fr=rows[(rows['mode']=='frozen')&(rows['rep']==r.rep)&(rows['method']==r.method)].iloc[0]
                    assert call.issued==fr.plan
                n=node
                for act in issued:
                    n=tr['child'][n,act]
                    assert n>=0
                assert tr['depth'][n]==5
        if opt.rerun_all or (opt.example and not ran):
            for rep,group in rows.groupby('rep'):
                if opt.example and not opt.rerun_all and ran:break
                seed=int(group.optimizer_seed.iloc[0])
                for method in SOLVERS:
                    got=strategy(tr,method,seed,V,rule)
                    for r in group[group.method==method].itertuples():
                        check(got[r.mode]['J'],r.J)
                        assert ' '.join(ACTIONS[v] for v in got[r.mode]['a'])==r.plan
                ran+=1
    assert not lookup
    solutions=pd.DataFrame(totals,columns=['state','fee','plan','score'])
    print('Five-period plans invariant to setup charges:',(solutions.groupby('state').plan.nunique()==1).sum(), 'of 40.')
    print('All 160 minima, 6,400 paths and all issued searches checked. Repeated stochastic trials:',ran)

def inference(d,sub):
    sub=sub.sort_values(['stratum','r','profile']).reset_index(drop=True)
    rng=np.random.default_rng(687421)
    weights=np.empty((20000,40),float)
    for i in range(4):
        q=sub[sub.stratum==i]
        ids=np.sort(q.seed.unique())
        w=rng.multinomial(10,np.full(10,.1),size=20000)
        weights[:,q.index]=w[:,np.searchsorted(ids,q.seed)]
    assert np.all(weights.sum(axis=1)==40)
    from summarize import summarize
    results=summarize(write=False)
    src=pd.concat([results['estimates'],results['contrasts']]).set_index(['mode','fee','frame','method'])
    targets=['J','gap','hit','first_gap','first_hit','remaining_gap','joint_at_first']
    d=d.copy()
    d['joint_at_first']=(d['first']=='R2L2').astype(float)
    bystate=d.groupby(['id','mode','fee','method'])[targets].mean().reset_index()
    count=0
    keys=[(a,a) for a in SOLVERS]+[('PPO','PSO'),('PPO','PSO_R'),('PSO_R','PSO')]
    for mode in ['replan','frozen']:
        m=bystate[bystate['mode']==mode]
        for fee in ['all',*F]:
            part=m if fee=='all' else m[m.fee==fee]
            mat=part.groupby(['id','method'])[targets].mean()
            z={a:mat.xs(a,level='method').loc[sub.id].to_numpy() for a in SOLVERS}
            vals=np.column_stack([z[a] if a==b else z[a]-z[b] for a,b in keys])
            for label in GROUPS:
                mask=np.ones(len(sub),bool) if label=='all' else (sub.profile==label if label in ('S',) else sub.scenario==label).to_numpy()
                w=weights[:,mask]; w=w/w.sum(axis=1,keepdims=True)
                cuts=np.quantile(w@vals[mask],[.025,.975],axis=0)
                means=vals[mask].mean(axis=0)
                for n,(a,b) in enumerate(keys):
                    method=a if a==b else a+'-'+b
                    row=src.loc[(mode,str(fee),label,method)]
                    band=slice(n*len(targets),(n+1)*len(targets))
                    for suffix,arr in [('',means),('_lo',cuts[0]),('_hi',cuts[1])]:
                        check(row[[k+suffix for k in targets]].to_numpy(float),arr[band])
                    count+=1
    assert count==len(src)
    for mode in ['frozen','replan']:
        for name,extra in [('overall',[]),('by_fee',['fee']),('by_profile',['profile'])]:
            key=['method']+extra
            target=results[name].query("mode==@mode").set_index(key)
            ag=d.query("mode==@mode").groupby(key)
            for k,v in [('J',ag.J.mean()),('hits',ag.hit.sum()),('mean_gap',ag.gap.mean()),('n',ag.size())]:
                check(target[k],v.loc[target.index])
    print('All',count,'solver and contrast rows checked with 20,000 paired bootstrap samples.')
    print('Mean paired difference PPO minus PSO: %.6f [%.6f, %.6f]' %tuple(src.loc[('replan','all','all','PPO-PSO')][['J','J_lo','J_hi']]))
def main():
    if not __debug__:raise SystemExit('Enable Python assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example',action='store_true')
    parser.add_argument('--rerun-all',action='store_true')
    parser.add_argument('--milp',action='store_true')
    opt=parser.parse_args()
    sub=screening()
    d=read('verified_paths')
    assert set(d.id)==set(sub.id)
    lookup=calls(d)
    with zipfile.ZipFile(D/'inputs.zip') as z:
        assert len(z.namelist())==160 and not z.testzip()
        assert set(z.namelist())=={f'{st}_f{j}.npz' for st in sub.id for j in range(4)}
        replay(d,lookup,z,opt)

    inference(d,sub)
    print('PASS: independent five-period solver diagnostics.')
if __name__=='__main__': main()
