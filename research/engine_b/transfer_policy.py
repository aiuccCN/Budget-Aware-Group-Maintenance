"""Steam-system transfer of group timing rules. F and P are conditional one-state searches."""
import os,sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr, log_ndtr
from transfer_base import pso
from fastppo_net import pick
PARAM=np.loadtxt(Path(__file__).with_name('wiener.csv'),delimiter=',',skiprows=1)
nodes,weights=np.polynomial.hermite.hermgauss(9)
weights/=np.sqrt(np.pi)
times=np.arange(241)*.2
cost=np.array([4.2,5.6])
def score_curve(x,t,start,global_s,acc=1.,literal=False):
    th,v0,tau2,s2=PARAM.T
    a=t**th
    v=(tau2*(x-start)+v0*s2)/(s2+tau2*a)
    post=s2*tau2/(s2+tau2*a)
    z=((t[:,None]+times[None,:])**th[:,None]-a[:,None])[:,1:]
    assert np.all(z>0)
    sd=np.sqrt(s2[:,None]*z)
    safe=x<.5
    gap=np.where(safe,.5-x,1.)
    vq=v[:,None,None]+np.sqrt(2*post)[:,None,None]*nodes[None,:,None]
    tt=z[:,None,:];sg=sd[:,None,:];g=gap[:,None,None]
    c=ndtr((vq*tt-g)/sg)+np.exp(np.minimum(0,2*vq*g/s2[:,None,None]+log_ndtr(-(vq*tt+g)/sg)))
    raw=np.sum(c*weights[None,:,None],axis=1)
    F=np.column_stack((np.zeros(2),np.minimum(1,np.maximum.accumulate(acc*raw,axis=1))))
    F[~safe,:]=1
    surv=1-F
    U=np.column_stack((np.zeros(2),np.cumsum(.1*(surv[:,1:]+surv[:,:-1]),axis=1)))
    E=cost[:,None]+16*F
    rates=E[:,1:]/np.maximum(1.e-14,U[:,1:])
    star=rates.argmin(axis=1)+1
    rho=rates.min(axis=1)
    star[~safe]=0;rho[~safe]=0
    G=E+rho[:,None]*(U-global_s) if literal else E-rho[:,None]*U
    G[~safe]=0
    if not literal:
        assert G.min()>-1e-7 and np.max(abs(G[np.arange(2),star]))<1.e-7
        G[np.arange(2),star]=0.
    return star,G,surv[:,5],U
class SteamTransfer:
    def __init__(self,kind,seed,fee):
        self.kind=kind;self.seed=seed;self.fee=fee
        self.t=np.zeros(2);self.start=np.zeros(2);self.reset=np.ones(2,dtype=bool)
        self.origin=None; self.book=None;self.hist=[];self.next=0
        self.calls=0;self.hits=0;self.regret=0.;self.events=0;self.extra=0;self.early=0
        self.due=0;self.checks=0;self.edge=0;self.due_unfunded=0;self.commit=0;self.cancel=0
        self.interval=5 if kind=='V' else 1
    def select(self,items,scores,s,label):
        if len(items)==1:return items[0]
        a=np.asarray(scores,float);i=int(np.argmax(a))
        seed=(self.seed*97+int(s)*127+119)%2**31
        if self.kind=='F':i=pick(a,seed)
        if self.kind=='P':i=pso(a,seed)
        gap=float(a.max()-a[i])
        self.calls+=1;self.hits+=int(gap<1.e-8);self.regret+=gap
        self.hist.append([int(s),label,len(items),i,int(a.argmax()),round(float(a.max()),7),round(gap,7)])
        return items[i]
    def act(self,obs,flt,prior):
        s=int(obs['step']);B=obs['budget_rem'];fee=self.fee
        nil=dict(rh_level=0,lp_level=0,a_sen=0,derate_idx=0,interlock_trip=False)
        if prior:
            self.t+=prior['active_hours']/72.
            for j,key in enumerate(('rh','lp')):
                if prior['completed_'+key+'_level']>0:
                    self.t[j]=0;self.reset[j]=True;self.next=s;self.book=None;self.origin=None
        if obs['outage_rem']>0:return nil
        x=np.asarray(flt.level).reshape(2,2).max(axis=1)
        self.start[self.reset]=x[self.reset];self.reset[:]=False
        def afford(js):return fee+sum(cost[j] for j in js)<=B+1e-8
        def job(js,reason):
            assert js and afford(js)
            self.book=None;self.next=s+1
            q=nil.copy();q.update(rh_level=2*int(0 in js),lp_level=2*int(1 in js))
            self.hist.append([s,reason,[int(j) for j in js],round(float(x[0]),5),round(float(x[1]),5)])
            return q
        event=prior is not None and prior['mode'] in ('hardware_interlock_trip','in_service_end_interlock')
        if event:
            self.events+=1;self.cancel+=int(self.book is not None);self.book=None;self.next=s
            j=int(np.argmin(prior['g_margins'])>=3);k=1-j
            if not afford([j]):self.due_unfunded+=1;return nil
            if not afford([0,1]):return job([j],'trip')
            if x[k]>=.5:return job([0,1],'trip+due')
            if self.origin is None:
                snap=(x,self.t,self.start,s);elapsed=0
            else:
                snap=self.origin
                elapsed=max(0,s-int(snap[3])-int(prior['mode']=='hardware_interlock_trip'))
            star,G,S,U=score_curve(*snap,acc=1. if self.kind in 'DE' else 1.3,literal=self.kind=='R')
            if self.kind=='D':add=S[k]<.8
            elif star[k]<5*elapsed:self.early+=1;add=True
            else:add=self.select([False,True],[0.,fee-G[k,5*elapsed]],s,'option')
            self.extra+=int(add)
            return job([0,1] if add else [j],'opportunity' if add else 'trip')
        if s<self.next:
            if self.book and self.book[0]==s:
                self.commit+=1
                return job(self.book[1],'promised')
            return nil
        self.book=None;self.next=s+self.interval;self.checks+=1
        self.origin=(x.copy(),self.t.copy(),self.start.copy(),s)
        due=[int(j) for j in np.argsort(-x) if x[j]>=.5]
        if due:
            self.due+=1
            if afford(due):return job(due,'threshold')
            self.due_unfunded+=1
            for j in due:
                if afford([j]):return job([j],'partial')
            return nil
        if not afford([0]):return nil
        star,G,S,U=score_curve(*self.origin,literal=self.kind=='R')
        self.edge+=int((star==240).sum())
        if self.kind=='D':
            chosen=[];v=S.copy()
            while v.prod()<.80:
                free=[i for i in range(2) if i not in chosen and afford(chosen+[i])]
                if not free:break
                j=max(free,key=lambda j:(1-v[j])*v[1-j]/cost[j]);chosen.append(j);v[j]=1.
            return job(chosen,'reliability') if chosen else nil
        first=min([j for j in (0,1) if afford([j])],key=lambda j:star[j])
        base=(tuple([first]),int(star[first]))
        if self.kind=='E':
            js,delay=base
            if afford([0,1]):
                penalty=G.sum(axis=0);jj=int(penalty.argmin())
                if penalty[jj]<fee:js,delay=(0,1),jj
        else:
            opts=[base];values=[0.]
            for group in ((0,),(1,),(0,1)):
                if not afford(group):continue
                for step in range(6):
                    lag=step*self.interval
                    score=(len(group)-1)*fee-sum(G[j,lag] for j in group)
                    if (group,lag)==base and self.kind!='R':continue
                    opts.append((group,lag));values.append(score)
            js,delay=self.select(opts,values,s,'scheduled')
        if delay>=5*self.interval or delay>=5*(48-s):return nil
        ahead=int(delay//5)
        if ahead:
            self.book=(s+ahead,js)
            return nil
        return job(js,'advance' if delay else 'now')
