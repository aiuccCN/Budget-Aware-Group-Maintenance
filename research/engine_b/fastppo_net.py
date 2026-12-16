"""Fast, fresh one-state neural categorical PPO maximizer.
Input order is preserved. Non-finite scores are masked, no invalid action is returned.
Do not interpret this as the neural PPO run in solve.py or as a learned policy
carried across decisions. Every decision has its own actor with 64 tanh units and scalar critic.
"""
import math
import numpy as np
from numba import njit

@njit(cache=True,nogil=True,fastmath=True)
def _fit(scores,seed):
    np.random.seed(seed)
    n=scores.size
    # The feature of the single state is the scalar one. First-layer
    # weights are free parameters, one for each hidden unit.
    H=64
    hidden_w=np.random.normal(0.,.65,H)
    hidden=np.tanh(hidden_w)
    wh=np.random.normal(0.,.01*math.sqrt(2./(H+n)),(n,H))
    hm=np.zeros(H);hv=np.zeros(H);wm=np.zeros((n,H));wv=np.zeros((n,H))
    dh=np.empty(H);bias=np.zeros(n)
    z=np.zeros(n);m=np.zeros(n);v=np.zeros(n)
    for i in range(n):
        for k in range(H):z[i]+=wh[i,k]*hidden[k]
    old=np.empty(n);p=np.empty(n);cum=np.empty(n);cnt=np.empty(n)
    dl=np.empty(n);adv=np.empty(n);draws=np.empty(2048,np.int64)
    value=0.;vm=0.;vv=0.;b1=1.;b2=1.;t=0;steps=0
    while steps<20000:
        size=min(2048,20000-steps)
        norm=0.;top=z.max()
        for i in range(n):
            old[i]=math.exp(z[i]-top)
            norm+=old[i]
        s=0.
        for i in range(n):
            old[i]/=norm;s+=old[i];cum[i]=s
            # Terminal one-step transitions. Gamma=.99, GAE lambda=.95
            # both multiply zero, so the exact advantage is r - V_old.
            adv[i]=scores[i]-value
        cum[n-1]=1.
        for j in range(size):
            u=np.random.random()
            lo=0;hi=n-1
            while lo<hi:
                mid=(lo+hi)//2
                if u<cum[mid]:hi=mid
                else:lo=mid+1
            draws[j]=lo
        for epoch in range(10):
            # Fisher-Yates permutation of the same rollout at each epoch.
            for j in range(size-1,0,-1):
                k=int(np.random.random()*(j+1))
                draws[j],draws[k]=draws[k],draws[j]
            for left in range(0,size,512):
                right=min(size,left+512);inv=1./(right-left)
                cnt[:]=0.
                for j in range(left,right):cnt[draws[j]]+=1.
                mean=0.;total=0.;top=z.max()
                for i in range(n):
                    cnt[i]*=inv
                    mean+=cnt[i]*adv[i]
                    p[i]=math.exp(z[i]-top);total+=p[i]
                var=0.
                for i in range(n):
                    var+=cnt[i]*(adv[i]-mean)**2
                sd=math.sqrt(var)+1e-8
                ds=0.
                for i in range(n):
                    p[i]/=total
                    a=(adv[i]-mean)/sd
                    ratio=p[i]/old[i]
                    if (a>=0 and ratio<=1.2) or (a<0 and ratio>=.8):
                        dl[i]=-cnt[i]*ratio*a
                    else:dl[i]=0.
                    ds+=dl[i]
                b1*=.9;b2*=.999;t+=1
                lr=3.e-4*math.sqrt(1.-b2)/(1.-b1)
                eps=1.e-8*math.sqrt(1.-b2)
                dh[:]=0.
                for i in range(n):
                    grad=dl[i]-p[i]*ds
                    m[i]=.9*m[i]+.1*grad
                    v[i]=.999*v[i]+.001*grad*grad
                    bias[i]-=lr*m[i]/(math.sqrt(v[i])+eps)
                    for k in range(H):
                        dh[k]+=grad*wh[i,k]
                        g=grad*hidden[k]
                        wm[i,k]=.9*wm[i,k]+.1*g
                        wv[i,k]=.999*wv[i,k]+.001*g*g
                        wh[i,k]-=lr*wm[i,k]/(math.sqrt(wv[i,k])+eps)
                for k in range(H):
                    g=dh[k]*(1.-hidden[k]*hidden[k])
                    hm[k]=.9*hm[k]+.1*g
                    hv[k]=.999*hv[k]+.001*g*g
                    hidden_w[k]-=lr*hm[k]/(math.sqrt(hv[k])+eps)
                    hidden[k]=math.tanh(hidden_w[k])
                for i in range(n):
                    logit=bias[i]
                    for k in range(H):logit+=wh[i,k]*hidden[k]
                    z[i]=logit
                # Value loss cV=.5 times mean squared prediction error.
                dv=0.
                for i in range(n):dv+=cnt[i]*(value-scores[i])
                vm=.9*vm+.1*dv;vv=.999*vv+.001*dv*dv
                value-=lr*vm/(math.sqrt(vv)+eps)
        steps+=size
    assert steps==20000 and t==400
    return np.argmax(z)

def pick(scores:np.ndarray,seed:int)->int:
    """Return the original index of the most probable action after 20,000 draws."""
    a=np.asarray(scores,dtype=np.float64)
    if a.ndim!=1:raise ValueError('Expected one scalar score per action')
    keep=np.flatnonzero(np.isfinite(a))
    if not keep.size:raise ValueError('No finite action scores')
    return int(keep[_fit(a[keep],int(seed)&0xffffffff)])

if __name__=='__main__':
    import time
    rng=np.random.default_rng(192)
    start=time.perf_counter()
    print('First call',pick(np.array([0.,2.,-.1]),42),time.perf_counter()-start,flush=True)
    for n in (8,32,128,256):
        x=rng.normal(size=(60,n))
        t=time.perf_counter()
        y=np.array([pick(a,9870+i) for i,a in enumerate(x)])
        dt=(time.perf_counter()-t)/len(x)
        print(n,'actions',round(dt*1000,3),'ms each,',round(dt*10000,1),'s/10000,',int((x.argmax(1)==y).sum()),'hits/60',flush=True)
    assert pick(np.array([np.nan,-1.,4.,0.]),4)==2
    assert pick(np.array([-np.inf,0.]),4)==1

