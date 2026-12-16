"""Fixed-window enumeration checks, backward induction, random-key PSO and receding searches."""
import numpy as np
from forecast_tree import ACTIONS
def dp(tr):
    ch,loss=tr['child'],tr['loss']
    V=np.zeros(len(ch));best=np.full(len(ch),-1,np.int32)
    for h in range(4,-1,-1):
        r=np.where(tr['depth']==h)[0]
        q=ch[r]
        obj=np.where(q>=0,loss[q]+V[q],np.inf)
        V[r]=obj.min(1);best[r]=obj.argmin(1)
    assert abs(V[0]-float(tr['cert']))<1.e-7
    assert abs(V[0]-loss[tr['path']].sum(1).min())<1.e-7
    return V,best
def pso(tr,start,seed,full=False,subbudget=None):
    ch=tr['child'];loss=tr['loss']
    rem=5-int(tr['depth'][start]);pop=40
    budget=(20000 if full else 20000//rem) if subbudget is None else subbudget
    g=np.random.default_rng(seed)
    valid=ch>=0;n=valid.sum(1)
    key=np.argsort(~valid,axis=1,kind='stable')
    x=g.random((pop,rem));velocity=(g.random((pop,rem))-.5)*.4
    best=x.copy();val=np.full(pop,np.inf);plan=np.empty((pop,rem),int)
    mx=np.nextafter(1.,0.)
    for i in range(0,budget,pop):
        nn=min(pop,budget-i)
        q=np.full(nn,start,int);cost=np.zeros(nn)
        a=np.empty((nn,rem),int)
        for h in range(rem):
            idx=np.minimum((x[:nn,h]*n[q]).astype(int),n[q]-1)
            a[:,h]=key[q,idx]
            q=ch[q,a[:,h]]
            if (q<0).any():raise ValueError('PSO infeasible transition')
            cost+=loss[q]
        j=np.flatnonzero(cost<val[:nn])
        best[j]=x[j];val[j]=cost[j];plan[j]=a[j]
        lead=best[np.argmin(val)]
        velocity=.7298*velocity+1.49618*g.random(x.shape)*(best-x)+1.49618*g.random(x.shape)*(lead-x)
        x=np.clip(x+velocity,0,mx)
    winner=int(np.argmin(val))
    return plan[winner].tolist() if subbudget is None else (float(val[winner]),plan[winner].tolist())
def forward(tr,codes,V,best):
    assert len(codes)==5
    s=0;cost=0.;bad=[];balances=[];ids=[];payments=[];states=[]
    for a in codes:
        ids.append(int(s));states.append(tr['obs'][s,:4].tolist())
        q=tr['child'][s,a]
        assert q>=0 and tr['balance'][q]>=-1.e-8
        assert (tr['timer'][s]>0)==(a==11)
        payments.append(float(tr['balance'][s]-tr['balance'][q]))
        balances.append(float(tr['balance'][q]))
        value=tr['loss'][q]+V[q]-V[s]
        assert value>=-1.e-7
        bad.append(float(value));cost+=float(tr['loss'][q]);s=q
    ids.append(int(s));states.append(tr['obs'][s,:4].tolist())
    assert tr['depth'][s]==5 and abs(cost-V[0]-sum(bad))<1.e-7
    assert abs(sum(payments)+balances[-1]-tr['balance'][0])<1.e-7
    return dict(a=codes,nodes=ids,J=float(cost),gap=float(cost-V[0]),stage_gap=bad,
                paid=payments,cash=balances,d=states)


import time
from policy import multistep
def dispatch(tr,s,h,arm,seed):
    rem=5-h;limit=20000//rem;probs=[]
    wall=time.perf_counter();cpu=time.process_time()
    if arm=='PPO':
        path,probs=multistep(tr,s,seed)
        trans=20000
    elif arm=='PSO':
        path=pso(tr,s,seed)
        trans=rem*limit
    elif arm=='PSO_R':
        # The first restart shares the seed with ordinary PSO. Select the best
        # of ten personal bests. Re-reading a path score uses cached edges only.
        split=[limit//10+int(j<limit%10) for j in range(10)]
        plans=[pso(tr,s,seed+300000000*j,subbudget=count) for j,count in enumerate(split)]
        path=min(plans,key=lambda v:v[0])[1]
        trans=rem*sum(split)
    else:raise ValueError(arm)
    cpu=time.process_time()-cpu;wall=time.perf_counter()-wall
    assert len(path)==rem and trans<=20000 and trans>=20000-rem+1
    return dict(h=h,node=int(s),optimizer_seed=int(seed),steps=trans,plan=path,probs=probs,wall=wall,cpu=cpu)
def strategy(tr,arm,seed,V,rule):
    ch=tr['child'];s=0;first=None;path=[];calls=[]
    for h in range(5):
        live=np.flatnonzero(ch[s]>=0)
        if len(live)==1:a=int(live[0])
        elif arm=='DP':a=int(rule[s])
        else:
            ans=dispatch(tr,s,h,arm,seed+h)
            calls.append(ans);a=ans['plan'][0]
            if h==0:first=ans['plan']
        path.append(a);s=ch[s,a]
        assert s>=0
    return dict(frozen=forward(tr,first or path,V,rule),replan=forward(tr,path,V,rule),calls=calls)
