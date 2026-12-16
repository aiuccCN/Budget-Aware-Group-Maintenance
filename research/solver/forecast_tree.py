"""Enumerate a deterministic finite-horizon transition tree. Store feasible transitions only."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
ACTIONS=('nominal','reduce5','reduce10','R2','R3','L2','L3','R2L2','R2L3','R3L2','R3L3','carry')
K=((),(),(),(1,),(2,),(3,),(4,),(1,3),(1,4),(2,3),(2,4),())
H=5
def build(f):
    idx,seed,t,ii,fee,B,dc,dt=f['spec']
    duration=np.array([max([int(f['dur'][k]) for k in ks] or [0]) for ks in K])
    cash=np.array([sum(f['cash'][k] for k in ks)+(fee if ks else 0.) for ks in K])
    A=f['A'];lo=f['lo'];hi=f['hi'];c=f['c']
    # Determine the earliest point when each original constraint is evaluable.
    ends=np.max(np.where(A!=0,np.r_[np.repeat(np.arange(H),18),np.repeat(np.arange(-1,H),4)],-1),axis=1)
    par=[-1];act=[-1];cost=[0.];dep=[0];bal=[B];clock=[0]
    feats=[]
    def features(h,d,b,q,cc,tt):
        j=min(h,H-1)
        return np.c_[d,b/16,q/3,cc/3,tt/12,np.tile(np.r_[f['sd']*10,f['fore'][j],(f['u'][j]-1.145)/.065,fee/1.45,f['gate'],np.eye(6)[h]],(len(b),1))]
    X=np.zeros((1,len(c)));X[0,90:94]=f['ini']
    b=np.array([B]);q=np.array([0]);cc=np.array([dc]);tt=np.array([dt]);prev=np.array([0])
    feats.append(features(0,X[:,90:94],b,q,cc,tt))
    for h in range(H):
        s=h*18;u=90+h*4
        r,a=np.nonzero((q[:,None]>0)==(np.arange(12)[None,:]==11))
        ok=(cash[a]<=b[r]+1.e-8)&(duration[a]+h<=H)
        r=r[ok];a=a[ok]
        x=X[r].copy();v=x[:,s:s+18]
        off=a>=3;start=off&(a!=11)
        v[:,5]=start;v[:,6]=off;v[:,7]=a==1;v[:,8]=a==2
        d=x[:,u:u+4];d1=x[:,u+4:u+8]
        r5,r10=f['reduction'][h]
        d1[:]=d+(1.-off.astype(float)-r5*(a==1)-r10*(a==2))[:,None]*f['inc'][h]
        for i,ks in enumerate(K):
            if not ks:continue
            m=a==i
            for k in ks:
                p=0 if k<=2 else 2
                v[m,k]=1.
                v[m,8+2*k:10+2*k]=d[m,p:p+2]
                d1[m,p:p+2]=d[m,p:p+2]*f['resid'][k]
        live=ends==h
        val=x@A[live].T
        ok=np.all((x<=f['ub']+1.e-8)&(x>=f['lb']-1.e-8),axis=1)
        ok&=np.all((val<=hi[live]+1.e-8)&(val>=lo[live]-1.e-8),axis=1)
        X=x[ok];r=r[ok];a=a[ok]
        b=b[r]-cash[a];q=np.where(a==11,q[r]-1,np.maximum(0,duration[a]-1))
        reduced=(a==1)|(a==2);cc=(cc[r]+1)*reduced;tt=tt[r]+reduced
        if not len(a):return None
        assert min(b)>=-1.e-8 and min(q)>=0
        par.extend(prev[r].tolist());act.extend(a.tolist());dep.extend([h+1]*len(a))
        prev=np.arange(len(par)-len(a),len(par))
        cost.extend((X[:,s:s+18]@c[s:s+18]+X[:,u+4:u+8]@c[u+4:u+8]).tolist())
        bal.extend(b.tolist());clock.extend(q.tolist());feats.append(features(h+1,X[:,u+4:u+8],b,q,cc,tt))
    assert not q.any()
    par=np.asarray(par);act=np.asarray(act)
    # Exclude dead ends by reachability only. Objective data are unused here.
    path=np.empty((len(prev),H+1),np.int32);path[:,H]=prev
    for h in range(H,0,-1):path[:,h-1]=par[path[:,h]]
    valid=np.unique(path)
    remap=np.full(len(par),-1,np.int32);remap[valid]=np.arange(len(valid))
    path=remap[path]
    ch=np.full((len(valid),len(K)),-1,np.int32)
    ch[remap[par[valid[1:]]],act[valid[1:]]]=remap[valid[1:]]
    obs=np.vstack(feats)[valid];loss=np.array(cost)[valid];depth=np.array(dep)[valid]
    codes=act[valid][path[:,1:]]
    score=loss[path].sum(1)
    assert np.max(np.abs(score-X@c))<1.e-8
    assert np.all((X@A.T<=hi+1.e-8)&(X@A.T>=lo-1.e-8))
    assert np.allclose(B-cash[codes].sum(1),b)
    few=((codes>=3)&(codes<11)).sum(1)<=1
    ref=score[few].min() if np.any(few) else np.nan
    if np.isfinite(f['cert']):assert abs(score.min()-float(f['cert']))<1.e-7
    return dict(child=ch,obs=obs,loss=loss,depth=depth,path=path,code=codes,balance=np.array(bal)[valid],
                timer=np.array(clock)[valid],spec=f['spec'],cert=f['cert'],ref=ref)

