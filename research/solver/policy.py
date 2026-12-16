"""Categorical PPO with exact episode boundaries, GAE and fresh independent actor/critic."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
GAMMA=.99;LAMBDA=.95;PLAN=.96;CLIP=.2;LR=.0003;SCALE=30.;N=64
def gae(rewards,values,bootstrap):
    # Arrays are time-major. Truncated rows retain their own bootstrap,
    # whereas terminal rows use zero. No recursion links independent resets.
    a=np.empty_like(rewards);vnext=bootstrap;carry=0.
    for j in range(len(rewards)-1,-1,-1):
        delta=rewards[j]+GAMMA*vnext-values[j]
        carry=delta+GAMMA*LAMBDA*carry
        a[j]=carry;vnext=values[j]
    return a
class Net:
    def __init__(self,ni,no,g,gain):
        self.p=[g.normal(size=(ni,N))*np.sqrt(2/(ni+N)),np.zeros(N),g.normal(size=(N,no))*gain*np.sqrt(2/(N+no)),np.zeros(no)]
        self.m=[np.zeros_like(x) for x in self.p];self.v=[np.zeros_like(x) for x in self.p]
        self.t=0
    def f(self,x):
        a,b,c,d=self.p
        h=np.tanh(x@a+b)
        return h,h@c+d
    def step(self,x,h,dz):
        dh=(dz@self.p[2].T)*(1.-h*h)
        grads=[x.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]
        self.t+=1
        corr=np.sqrt(1.-.999**self.t)
        lr=LR*corr/(1.-.9**self.t);eps=1.e-8*corr
        for w,m,v,g in zip(self.p,self.m,self.v,grads):
            m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
            w-=lr*m/(np.sqrt(v)+eps)
def policy(actor,obs,mask):
    h,z=actor.f(obs)
    z[~mask]=-np.inf
    z-=z.max(axis=1,keepdims=True)
    np.exp(z,out=z);z/=z.sum(1,keepdims=True)
    return h,z
def collect(actor,critic,obs,mask,ch,loss,g,start,rem,size):
    h0=5-rem
    # Complete trajectories, then the exact truncated suffix of one trajectory.
    records=[]
    for T,ne in ((rem,size//rem),(size%rem,1)):
        if not T or not ne:continue
        r=np.full(ne,start,dtype=int)
        hist=[];rew=[];vs=[]
        for j in range(T):
            unique,inverse=np.unique(r,return_inverse=True)
            pr=policy(actor,obs[unique],mask[unique])[1][inverse]
            v=critic.f(obs[unique])[1][inverse,0]
            cdf=pr.cumsum(1)
            y=np.minimum(g.random(ne),np.nextafter(1.,0.))*cdf[:,-1]
            act=(cdf<=y[:,None]).sum(1)
            old=pr[np.arange(ne),act]
            hist.append((r,act,old))
            q=ch[r,act]
            if (q<0).any():raise ValueError('invalid action')
            # loss includes the absolute planning discount. Convert to the
            # present subproblem and compensate PPO's distinct discount.
            rew.append(-loss[q]/(PLAN**h0*GAMMA**j*SCALE))
            vs.append(v)
            r=q
        boot=0. if T==rem else critic.f(obs[r])[1][:,0]
        val=np.array(vs);adv=gae(np.array(rew),val,boot)
        rows=[np.concatenate([h[k] for h in hist]) for k in range(3)]
        records.append(rows+[adv.ravel(),(adv+val).ravel()])
    return tuple(np.concatenate(u) for u in zip(*records))
def update(actor,critic,obs,mask,data,g):
    states,acts,old,advantages,ret=data
    size=len(states);actions=mask.shape[1]
    # Aggregating repeated states after computing individual advantage
    # estimates gives the exact minibatch gradient for this finite tree.
    for _ in range(10):
        perm=g.permutation(size)
        for i in range(0,size,512):
            j=perm[i:i+512]
            u,z=np.unique(states[j],return_inverse=True)
            x=obs[u]
            h,p=policy(actor,x,mask[u])
            hc,v=critic.f(x)
            a=advantages[j]
            a=(a-a.mean())/(a.std()+1.e-8)
            ratio=p[z,acts[j]]/old[j]
            active=((a>=0.)&(ratio<=1.+CLIP))|((a<0.)&(ratio>=1.-CLIP))
            dr=-a*ratio*active/len(j)
            dl=np.bincount(z*actions+acts[j],weights=dr,minlength=len(u)*actions).reshape(len(u),actions)
            dz=dl-p*dl.sum(1,keepdims=True)
            dv=np.bincount(z,weights=(v[z,0]-ret[j])/len(j),minlength=len(u))[:,None]
            actor.step(x,h,dz);critic.step(x,hc,dv)
def multistep(tree,start,seed):
    obs,ch,loss=tree['obs'],tree['child'],tree['loss']
    rem=5-int(tree['depth'][start]);mask=ch>=0
    g=np.random.default_rng(seed)
    actor=Net(obs.shape[1],ch.shape[1],g,.01)
    critic=Net(obs.shape[1],1,g,1.)
    for i in range(0,20000,2048):
        d=collect(actor,critic,obs,mask,ch,loss,g,start,rem,min(2048,20000-i))
        update(actor,critic,obs,mask,d,g)
    assert actor.t==critic.t==400
    q=start;path=[];probs=[]
    for _ in range(rem):
        p=policy(actor,obs[q:q+1],mask[q:q+1])[1][0]
        a=int(np.argmax(p));path.append(a);probs.append(float(p[a]))
        q=ch[q,a];assert q>=0
    return path,probs
def flat(tree,seed):
    # The action is now an entire five-batch schedule. This solver receives
    # no intermediate state or intermediate rewards. Outcomes are scored only
    # for sampled paths. The learner does not see any unqueried costs.
    x=tree['obs'][:1];paths=tree['path'];n=len(paths)
    g=np.random.default_rng(seed)
    actor=Net(x.shape[1],n,g,.01);critic=Net(x.shape[1],1,g,1.)
    mask=np.ones((1,n),bool);ans={}
    # The two budgets have distinct final partial rollouts. Train two cold
    # starts with identical random seeds and separate optimizer state.
    for budget in (4000,20000):
        g=np.random.default_rng(seed)
        actor=Net(x.shape[1],n,g,.01);critic=Net(x.shape[1],1,g,1.)
        for i in range(0,budget,2048):
            m=min(budget-i,2048)
            p=policy(actor,x,mask)[1][0]
            v=critic.f(x)[1][0,0]
            a=g.choice(n,size=m,p=p)
            r=-tree['loss'][paths[a]].sum(1)/SCALE
            d=(np.zeros(m,dtype=np.int32),a,p[a],r-v,r)
            update(actor,critic,x,mask,d,g)
        ix=int(np.argmax(policy(actor,x,mask)[1]))
        ans[budget]=tree['code'][ix].tolist()
    return ans

