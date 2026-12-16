import numpy as np, math
def offline(R):
    """Pre-test fit of transformed Wiener increments over 24 operations, no maintenance."""
    from scipy.optimize import minimize_scalar
    from c5_v004_env_and_inheritance import load_stress_factor,virtual_age_accel_factor
    train=R.generate_episode_suite_v4('train')
    X=[]
    for ep in train:
        d=ep.init_d.copy();a=ep.init_v_age.copy();y=[np.max(d.reshape(2,2),axis=1)]
        for k in range(24):
            sf=load_stress_factor(ep.load_schedule_mw[k])
            d=np.minimum(1,d+np.maximum(0,sf*(ep.base_drift*virtual_age_accel_factor(a)+ep.coupling_mat@d)+ep.process_shocks[k]))
            a+=72*sf
            y.append(np.max(d.reshape(2,2),axis=1))
        X.append(y)
    DX=np.diff(np.array(X),axis=1)
    def mle(j):
        dx=DX[:,:,j];t=np.arange(25.)
        def obj(th,ret=False):
            dt=np.diff(t**th)
            v=dx.sum(axis=1)/dt.sum()
            sigma2=((dx-v[:,None]*dt)**2/dt).mean()
            return [th,v.mean(),v.var(ddof=1),sigma2] if ret else math.log(sigma2)+np.log(dt).mean()
        theta=minimize_scalar(obj,bounds=(.5,2.),method='bounded').x
        return obj(theta,True)
    return np.array([mle(0),mle(1)])
def pso(scores,seed):
    rng=np.random.default_rng(seed)
    m=len(scores)
    if m==1:return 0
    n=40;h=500
    x=rng.uniform(-.499,m-.501,n);vel=np.zeros(n);b=x.copy()
    idx=lambda x:np.rint(x).astype(int)
    val=scores[idx(x)]
    r=rng.random((h,2,n))
    for k in range(h-1):
        g=b[np.argmax(val)]
        vel=.7298*vel+1.49618*(r[k,0]*(b-x)+r[k,1]*(g-x))
        x=np.clip(x+vel,0,m-1)
        z=scores[idx(x)]
        mask=z>val;b[mask]=x[mask];val[mask]=z[mask]
    return int(np.rint(b[np.argmax(val)]))
