"""Numerical sensitivity only. Refit each primary design at the same penalty
with up to 500 IRLS steps, stopping on a maximum coefficient change < 1e-8.
This does not change any production estimate or any simulated policy."""
import os,sys
sys.dont_write_bytecode=True
if os.name=='nt':
    import ctypes as c
    hw=c.WinDLL('kernel32',use_last_error=True)
    hw.GetCurrentProcess.restype=c.c_void_p
    hw.SetPriorityClass.argtypes=[c.c_void_p,c.c_uint]
    assert hw.SetPriorityClass(hw.GetCurrentProcess(),0x00004000)!=0
from verify_motif import *
from summaries import table
def continue_irls(X,y):
    p=X.shape[1]
    assert p in (14,26)
    penalties=np.zeros(p);penalties[-12:]=.05
    ridge=penalties**2
    c=np.linalg.solve(X.T@X+np.diag(ridge+1.e-11),X.T@y)
    for it in range(1,501):
        w=1/np.sqrt(1+((X@c-y)/1.5)**2)
        wr=1/np.sqrt(1+((penalties*c)/1.5)**2)
        A=(X.T*w)@X
        A.flat[::p+1]+=wr*ridge+1.e-11
        b=np.linalg.solve(A,(X.T*w)@y)
        dx=np.max(np.abs(b-c))
        c=b
        if dx<1e-8:break
    return c,it,float(dx)
def run():
    with np.load(BASE/'synthetic_windows.npz',allow_pickle=False) as f:
        z=dict(f)
    D=z['D'];scale=z['scale']
    before=point_scores(z)['clean']
    weights=intervals(z)
    diagnostics=[]
    t0=time.monotonic()
    for r in range(120):
        for m in range(2):
            measured=z['measured'][r,m]-z['base'][r]
            for j in range(7):
                for i,b in enumerate(BLOCKS):
                    block=holdout(z['times'],z['fit'],b)
                    visible=z['visible'][r,m].copy()
                    valid=visible[:,j]&block
                    if not valid.any():continue
                    visible[block,j]=False
                    ri,ci=np.nonzero(visible)
                    x=D[ri,ci]/scale[ci,None]
                    y=measured[ri,ci]/scale[ci]
                    a,it,err=continue_irls(x,y)
                    dx=D[:,j][:,[j,j+7,*range(14,26)]]
                    xi=visible[:,j]
                    b1,it2,err2=continue_irls(dx[xi]/scale[j],measured[xi,j]/scale[j])
                    old=z['pred'][r,m,valid,j,:2].copy()
                    new=z['base'][r,valid,j,None]+np.c_[D[valid,j]@a,dx[valid]@b1]
                    z['pred'][r,m,valid,j,:2]=new
                    gap=np.max(abs(new-old)/scale[j],axis=0)
                    diagnostics.append(dict(seed=int(z['seed'][r]),mode=MODES[m],head=CH[j],block=b,
                                            shared_iterations=it,untied_iterations=it2,shared_dx=err,untied_dx=err2,
                                            shared_change=gap[0],untied_change=gap[1]))
        if (r+1)%20==0:print(r+1,'states',round(time.monotonic()-t0,1),flush=True)
    table('iterations',diagnostics)
    computed=summarize(z)
    compare=[r for r in computed if r['comparator']=='untied']
    table('convergence',compare)
    for k in ('shared','untied'):
        print(k,'not converged',sum(r[k+'_dx']>=1e-8 for r in diagnostics),'max iters',max(r[k+'_iterations'] for r in diagnostics))
    for row in compare[:6]:
        print(row['group'],*[round(row[name],6) for name in ['shared','alternative','difference','lo','hi']])
    # Exploratory check restricted to the same usable time points under both modes.
    # Compute state-level means retaining equal mode weights.
    robust=[]
    for fit,score in [('published12',before),('long500',point_scores(z)['clean'])]:
        for scope in ['native','common_points']:
            ok=np.isfinite(score[...,0])
            if scope=='common_points':
                ok=np.broadcast_to(np.all(ok,axis=1,keepdims=True),ok.shape)
            target=np.nanmean(np.where(ok[...,None],score,np.nan),axis=(2,3))
            assert np.isfinite(target).all()
            for group,v in [('both',target.mean(axis=1)),('routine',target[:,0]),('severe',target[:,1])]:
                delta=v[:,1]-v[:,0]
                low,high=np.quantile(weights@delta,[.025,.975])
                robust.append(dict(iteration=fit,points=scope,group=group,shared=v[:,0].mean(),
                                   untied=v[:,1].mean(),difference=delta.mean(),lo=low,hi=high))
    table('common_support',robust)
    print('Completed convergence and support checks.')
if __name__=='__main__':run()
