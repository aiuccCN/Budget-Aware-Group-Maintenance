"""Regenerate the controlled contrast. Requires V14 engine and local frozen assets."""
from __future__ import annotations
import os, sys
from pathlib import Path
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
sys.dont_write_bytecode=True
if os.name=='nt':
    import ctypes
    win=ctypes.WinDLL('kernel32',use_last_error=True)
    win.GetCurrentProcess.restype=ctypes.c_void_p
    win.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    assert win.SetPriorityClass(win.GetCurrentProcess(),0x00004000)!=0
from verify_motif import *
from datetime import datetime
ENG=BASE.parent/'engine'
sys.path.insert(0,str(ENG))
from guard_c5_v004 import V005_SNAP,UPSTREAM_FROZEN_ASSETS as A
from c5_v004_env_and_inheritance import Ch2FrozenMotifReconstructor as Reconstructor
from c5_v004_domain_and_physics import Fit,get_shared_operator_v4
import torch
torch.set_num_threads(1)
def read(p):
    return json.loads(p.read_text('utf8'))
def dump(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def tab(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def setup():
    origin=read(V005_SNAP.parents[1]/'execution_protocol.json')
    ids=read(V005_SNAP/'basis.json')['source_ids']
    assert ids==[f'{l}{i:02}' for l in 'AB' for i in range(1,9)]
    assert Path(Fit.V5_BASIS).resolve()==V005_SNAP.resolve()
    hashes={k:digest(v) for k,v in A.items() if k.startswith(('ch2','ch4'))}
    hashes.update({x.name:digest(x) for x in [Path(Fit.__file__),BASE/'protocol.md',BASE/'generate_motif.py',BASE/'verify_motif.py',V005_SNAP.parents[1]/'execution_protocol.json',ENG/'c5_v004_env_and_inheritance.py',ENG/'c5_v004_domain_and_physics.py']})
    m={'frozen':datetime.now().astimezone().isoformat(),'source_ids':ids,'source_role':origin['source_role'],
       'dictionary':'12 seven-channel cubic spline shapes, first 151 samples at 100 s from the native 20,000 s basis',
       'window_generator':'Frozen neural thermal operator, constant commands and steady four-loss snapshots',
       'hashes':hashes}
    if (BASE/'frozen.json').exists():
        assert read(BASE/'frozen.json')['hashes']==hashes
    else:
        dump(BASE/'frozen.json',m)
    rec=Reconstructor()
    D=rec.D_const
    assert D.shape==(151,7,26)
    split=np.zeros((151,7,98))
    split[:,:,:14]=D[:,:,:14]
    for j in range(7):
        split[:,j,14+12*j:26+12*j]=D[:,j,14:]
        assert np.array_equal(split[:,j,14+12*j:26+12*j],D[:,j,14:])
        # All nonzero constant and linear columns must be the two of this channel.
        assert np.count_nonzero(D[:,j,[c for c in range(14) if c not in (j,7+j)]])==0
    coeff=np.arange(26)/25
    np.testing.assert_allclose(D@coeff,split@np.r_[coeff[:14],np.tile(coeff[14:],7)],atol=1e-8)
    return rec,D,split
def classify(x):
    s=np.linalg.svd(x,compute_uv=False)
    rank=int(np.count_nonzero(s>s[0]*max(x.shape)*np.finfo(np.float64).eps))
    return rank, s[-1], float(s[0]/s[-1]) if s[-1]>0 else np.inf
def native(rec,design,y,mask,y0,scale):
    # Preserves the production implementation of the other three channels.
    rec.D_const=design
    calls=[]
    orig=Fit.solve_soft_l1_irls
    def track(x,obs,reg,*a,**kw):
        coeff,info=orig(x,obs,reg,*a,**kw)
        if x.shape[1]==design.shape[2]:
            assert (reg[:14]==0).all() and (reg[14:]==.05).all() and kw.get('legacy12')
            calls.append(info)
        return coeff,info
    Fit.solve_soft_l1_irls=track
    try:
        z=rec.reconstruct(y,mask,y0,scale,mode='motif')
    finally:
        Fit.solve_soft_l1_irls=orig
    assert len(calls)==1
    return z['y_rec'],calls[0]
def main():
    start=time.monotonic()
    rec,D,separate=setup()
    op=get_shared_operator_v4()
    times=Fit.T_151
    fit=rec.fit_rows
    scales=op.sc0.copy()
    assert scales.shape==(10,) and np.all(scales>0)
    # Each fold excludes a single channel's complete target block including any
    # naturally missing values. Selection/check rows are unavailable by construction.
    targets=np.any([holdout(times,fit,b) for b in BLOCKS],axis=0)
    assert np.count_nonzero(targets)==31
    z=dict(seed=np.arange(36170000,36170120),load=np.repeat([1.08,1.145,1.21],40),
           stratum=np.arange(120)//20,loss=np.empty((120,4)),g_min=np.empty(120),
           times=times,fit=fit,targets=targets,scale=scales[:7],D=D,
           base=np.empty((120,151,7)), clean=np.empty((120,151,7)),
           measured=np.full((120,2,151,7),np.nan), visible=np.zeros((120,2,151,7),bool),
           pred=np.full((120,2,151,7,4),np.nan),iterations=np.zeros((120,2,7,3,3),int))
    log=[]
    for r,seed in enumerate(z['seed']):
        seedloss,seedobs=np.random.SeedSequence(int(seed)).spawn(2)
        band=(r//20)%2
        u=float(z['load'][r])
        d=np.random.default_rng(seedloss).uniform(*[(.05,.20),(.35,.70)][band],size=4)
        z['loss'][r]=d
        z['g_min'][r]=op.predict_steady_physical_and_jacobian(d,u)['g_min']
        def synth(noise,corrupt):
            return op.synthesize_window_observations(u,d,0.,0.,noise,corrupt,np.random.default_rng(seedobs))
        ref=synth(0.,False)
        z['base'][r]=ref['y0'][:,:7]
        z['clean'][r]=ref['y_obs'][:,:7]
        for m,mode in enumerate(MODES):
            win=synth(.2,bool(m))
            assert np.array_equal(ref['y0'],win['y0']) and np.array_equal(scales,win['sc0'])
            obs=win['mask']&np.isfinite(win['y_obs'])&fit[:,None]
            z['measured'][r,m]=np.where(obs,win['y_obs'],np.nan)[:,:7]
            z['visible'][r,m]=obs[:,:7]
            for j in range(7):
                for k,b in enumerate(BLOCKS):
                    block=holdout(times,fit,b)
                    valid=block&obs[:,j]
                    meta=dict(seed=int(seed),load=u,band=band,mode=mode,channel=CH[j],block=b,
                              potential=int(block.sum()),scored=int(valid.sum()))
                    if not valid.any():
                        log.append(meta);continue
                    mask=obs.copy()
                    mask[block,j]=False
                    y=np.where(mask,win['y_obs'],np.nan)
                    assert np.isnan(y[block,j]).all() and not mask[~fit].any()
                    x0=win['y0']
                    # Exactly the same data, solver, horizon and readouts for the two main fits.
                    a,s1=native(rec,D,y,mask,x0,scales)
                    v,s2=native(rec,separate,y,mask,x0,scales)
                    assert np.allclose(a[:,8],v[:,8])
                    cols=[j,j+7,*range(14,26)]
                    d1=D[:,j][:,cols]
                    rv,cv=np.nonzero(mask[:,:7])
                    xx=D[rv,cv]/scales[cv,None]
                    seen=np.flatnonzero(mask[:,j])
                    assert len(seen)>=4
                    x=d1[seen]/scales[j]
                    ydiff=(y[seen,j]-x0[seen,j])/scales[j]
                    # Conditional independence makes this single-head solve exactly
                    # the corresponding block for converged unshared coefficients.
                    pars,info=Fit.solve_soft_l1_irls(x,ydiff,np.r_[0.,0.,np.full(12,.05/np.sqrt(7.))],legacy12=True)
                    c=x0[valid,j]+d1[valid]@pars
                    li=np.interp(np.flatnonzero(valid),seen,y[seen,j])
                    z['pred'][r,m,valid,j,:]=np.c_[a[valid,j],v[valid,j],c,li]
                    z['iterations'][r,m,j,k]=[s1['iters'],s2['iters'],info['iters']]
                    rank,smin,cond=classify(xx)
                    rank2,smin2,cond2=classify(x)
                    meta.update(visible_head=len(seen),visible_all=len(rv),
                                rank_joint=rank,smin_joint=smin,cond_joint=cond,
                                rank_single=rank2,smin_single=smin2,cond_single=cond2,
                                shared_stop=s1['reason'],untied_stop=s2['reason'],adjusted_stop=info['reason'],
                                signal_rms=np.sqrt(np.mean(((ref['y_obs'][valid,j]-x0[valid,j])/scales[j])**2)))
                    log.append(meta)
        if r==0 or (r+1)%10==0:print('states',r+1,'of 120','elapsed',round(time.monotonic()-start,1),flush=True)
    assert len(log)==5040
    assert len(log[0])==len(max(log,key=len))
    tab(BASE/'folds.csv',log)
    archive=BASE/'synthetic_windows.npz'
    np.savez_compressed(archive,**z)
    count,err=validate(z)
    rows=summarize(z)
    tab(BASE/'contrasts.csv',rows)
    cert={'sha256':digest(archive),'scored_folds':count,'max_scaled_check_error':float(err),
          'ranks_shared':sorted(set(x['rank_joint'] for x in log if x['scored'])),
          'ranks_single':sorted(set(x['rank_single'] for x in log if x['scored'])),
          'negative_operating_margin':int((z['g_min']<0).sum()),'points':int(rows[0]['points']),
          'elapsed_s':time.monotonic()-start,'finished':datetime.now().astimezone().isoformat()}
    dump(BASE/'run.json',cert)
    print(json.dumps(cert),flush=True)
    for zrow in rows:
        if zrow['group']=='all':print(zrow,flush=True)
if __name__=='__main__':main()
