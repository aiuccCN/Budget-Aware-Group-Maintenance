"""Portable audit of simulated masked-head predictions; NumPy only.
Run directly with Python 3. All output is read from this file's directory.
No upstream simulator, optimizer, thermal database or fitting code is imported.
"""
from pathlib import Path
import os, json, csv, hashlib, math, time
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
BASE=Path(__file__).resolve().parent
BLOCKS=(0,7,14)
NAMES=('shared','untied','adjusted','interpolation')
MODES=('routine','severe')
CH=('pR','TR','pLPin','TLPin','pLPout','pC','LC')
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def holdout(times,fit,b):
    # 15 nominal blocks; last point belongs to block 14.
    pick=np.minimum(np.floor(times/1000+1e-12).astype(int),14)==b
    assert np.all(fit[pick]) and len(np.flatnonzero(pick))==(11 if b==14 else 10)
    return pick
def independent_solver(x,y,factor,n_unpenalized,iters=None):
    """A standalone IRLS check. Fixed iteration counts reproduce the global
    stopping rule when the block-separable 98-column fit is checked one
    head at a time. No held-out data are used in the solver."""
    p=x.shape[1]
    assert len(y)==len(x) and p-n_unpenalized==12
    reg=np.full(p,factor,dtype=float);reg[:n_unpenalized]=0.
    scale=1./(1.5**2)
    c=np.linalg.solve(x.T@x+np.diag(reg*reg+1.e-11),x.T@y)
    for i in range(1,1+(iters or 12)):
        r=x@c-y
        w=1./np.sqrt(1.+r*r*scale)
        q=reg*c
        wr=1./np.sqrt(1.+q*q*scale)
        gram=(x.T*w)@x
        gram.flat[::p+1]+=reg*reg*wr+1.e-11
        new=np.linalg.solve(gram,(x.T*w)@y)
        stop=np.max(np.abs(new-c))<1e-8
        c=new
        if iters is None and stop:break
    return c,i
def fold_values(D,signal,visible,head,block,scale,niter):
    """Fit shared and independent predictions from the supplied arrays.
    Omit all invalid observations and native check/selection rows.
    D is the native 151 x 7 x 26 design in physical units."""
    allowed=visible.copy()
    allowed[block,head]=False
    rv,cv=np.where(allowed)
    x=D[rv,cv]/scale[cv,None]
    y=signal[rv,cv]/scale[cv]
    shared,its=independent_solver(x,y,.05,14,int(niter[0]))
    pred1=D[block,head]@shared
    rr=np.flatnonzero(allowed[:,head])
    cols=[head,head+7,*range(14,26)]
    d=D[:,head][:,cols]
    xx=d[rr]/scale[head]
    yy=signal[rr,head]/scale[head]
    u,iu=independent_solver(xx,yy,.05,2,int(niter[1]))
    adj,ia=independent_solver(xx,yy,.05/np.sqrt(7.),2,int(niter[2]))
    pred2=d[block]@u
    pred3=d[block]@adj
    return np.stack([pred1,pred2,pred3])
def point_scores(data):
    """Element-wise score matrix: state x mode x time x head x fit."""
    target=data['visible'] & data['targets'][None,None,:,None]
    preds=data['pred']
    assert np.isfinite(preds).all(axis=-1).shape==target.shape
    assert np.array_equal(np.isfinite(preds).all(axis=-1),target)
    assert not np.any(np.isfinite(preds[~target]))
    assert preds.shape==(120,2,151,7,4)
    return {
       name:np.abs(preds-y[...,None])/data['scale'][None,None,None,:,None]
       for name,y in [('clean',data['clean'][:,None]),('observed',data['measured'])]
    }
def intervals(data):
    strata=data['stratum']
    rng=np.random.default_rng(36172931)
    weights=np.zeros((20000,120))
    for st in range(6):
        ix=np.flatnonzero(strata==st)
        assert len(ix)==20
        weights[:,ix]=rng.multinomial(20,np.full(20,.05),len(weights))
    assert (weights.sum(axis=1)==120).all()
    weights/=120
    return weights
def summarize(data):
    scores=point_scores(data)
    weights=intervals(data)
    all_rows=[]
    for target,s in scores.items():
        per_mode=np.nanmean(s,axis=(2,3))
        whole=per_mode.mean(axis=1)
        configs=[('all',whole,np.isfinite(s[...,0]).sum())]
        for j,mode in enumerate(MODES):
            configs.append((mode,per_mode[:,j],np.isfinite(s[:,j,:,:,0]).sum()))
        for b in BLOCKS:
            block=holdout(data['times'],data['fit'],b)
            sb=s[:,:,block]
            configs.append((f'block_{b}',np.nanmean(sb,axis=(2,3)).mean(axis=1),np.isfinite(sb[...,0]).sum()))
        for j,name in enumerate(CH):
            sc=s[:,:,:,j]
            configs.append((name,np.nanmean(sc,axis=2).mean(axis=1),np.isfinite(sc[...,0]).sum()))
        for group,vec,n in configs:
            assert vec.shape==(120,4) and np.isfinite(vec).all()
            for k in (1,2,3):
                x=vec[:,k]-vec[:,0]
                lo,hi=np.quantile(weights@x,[.025,.975])
                all_rows.append(dict(reference=target,group=group,comparator=NAMES[k],
                                     states=len(x),points=int(n),
                                     shared=vec[:,0].mean(),alternative=vec[:,k].mean(),
                                     difference=x.mean(),lo=lo,hi=hi,median=np.median(x),
                                     positive=int((x>1e-10).sum()),negative=int((x< -1e-10).sum()),
                                     tied=int((np.abs(x)<=1e-10).sum())))
    return all_rows
def validate(data):
    ss=data['seed']
    assert np.array_equal(ss,np.arange(36170000,36170120))
    np.testing.assert_allclose(data['load'],np.repeat([1.08,1.145,1.21],40))
    rr=np.arange(120)//20%2
    for r,seed in enumerate(ss):
        g=np.random.default_rng(np.random.SeedSequence(int(seed)).spawn(2)[0])
        expected=g.uniform(*[(.05,.2),(.35,.70)][rr[r]],size=4)
        np.testing.assert_allclose(expected,data['loss'][r],rtol=0,atol=1e-12)
    assert np.all(data['fit'][data['targets']]) and data['targets'].sum()==31
    assert np.array_equal(data['visible'],np.isfinite(data['measured']))
    assert not data['visible'][:,:,~data['fit'],:].any()
    maxgap=0.
    count=0
    for r in range(120):
        for m in range(2):
            y=data['measured'][r,m]
            residual=y-data['base'][r]
            eligible=data['visible'][r,m]
            for j in range(7):
                for i,b in enumerate(BLOCKS):
                    block=holdout(data['times'],data['fit'],b)
                    valid=eligible[:,j]&block
                    if not valid.any():continue
                    niter=data['iterations'][r,m,j,i]
                    assert ((niter>=1)&(niter<=12)).all()
                    pred=fold_values(data['D'],residual,eligible,j,block,data['scale'],niter)
                    rec=pred[:,valid[block]].T+data['base'][r,valid,j,None]
                    fit_points=np.flatnonzero(eligible[:,j]&~block)
                    assert len(fit_points)>=4
                    ip=np.interp(np.flatnonzero(valid),fit_points,y[fit_points,j])
                    gap=np.max(np.abs(np.c_[rec,ip]-data['pred'][r,m,valid,j,:])/data['scale'][j])
                    maxgap=max(maxgap,gap)
                    count+=1
    print('Scored folds:',count,'of',120*2*7*3,'; maximum scaled agreement error:',maxgap)
    assert maxgap<1e-6
    return count,maxgap
if __name__=='__main__':
    with np.load(BASE/'synthetic_windows.npz',allow_pickle=False) as f:
        z=dict(f)
    certificate=json.loads((BASE/'run.json').read_text('utf8'))
    assert digest(BASE/'synthetic_windows.npz')==certificate['sha256']
    count,err=validate(z)
    assert count==certificate['scored_folds']
    rows=summarize(z)
    with (BASE/'contrasts.csv').open(encoding='utf8') as f:
        stored=list(csv.DictReader(f))
    assert len(stored)==len(rows)
    for a,b in zip(rows,stored):
        for k,v in a.items():
            if isinstance(v,str):assert v==b[k]
            else:assert abs(v-float(b[k]))<1e-10,(k,v,b[k])
    for row in rows:
        if row['group']=='all' and row['reference']=='clean':
            print(row['comparator'],*[round(row[name],6) for name in ('difference','lo','hi')])
    print('All checks passed.')
