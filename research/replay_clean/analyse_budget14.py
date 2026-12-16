"""Reproduce the whole-cohort V14 summaries from portable tables only.

The contrast name is first minus second. Equations use unrounded records.
The controller's natural first choice is stored in the decision table only.
"""
import os,sys,json
from pathlib import Path
for item in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[item]='1'
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
MODES=('fixed','adaptive','adaptiveH')
NBOOT=20000
SEED=12142026
OUTCOMES=['downtime_h','cost','standby_h','planned_h','net_cost','charge','direct','derate_cost','degradation_cost',
          'downtime_cost','online_exc','online_periods','exc_history','trips','proactive','blocked_periods',
          'load_delivery_pct','joint_starts','planned_starts','later_lp','later_rh']
RULES=['Natural','Time','Reheater','Both','Difference']
DEPLOY=['G','D']+RULES
PAIRS=[('G','Natural'),('D','Natural'),('Reheater','Time'),('G','Time'),('D','Time'),('Difference','Time'),
       ('Reheater','Difference'),('Natural','Both'),('Time','Both'),('Reheater','Both'),('G','Both'),
       ('D','Both'),('G','D'),('Time','Natural'),('Reheater','Natural')]
DECOMP=[('L','G'),('L','D'),('G','D')]
CELLS={(0,0):'short_high_RH',(0,1):'short_low_RH',(1,0):'long_high_RH',(1,1):'long_low_RH'}
def inputs(mode):
    src=ROOT/mode
    audit=json.loads((src/'execution_audit.json').read_text('utf8'))
    frame=pd.read_csv(src/'arm_records.csv',float_precision='round_trip')
    dec=pd.read_csv(src/'decision_records.csv',float_precision='round_trip').sort_values(['block','i']).reset_index(drop=True)
    assert len(dec)==dec.seed.nunique()==720 and len(frame)==720+2*dec.eligible.sum()
    assert len(frame)==audit['executed_cycles'] and dec.eligible.sum()==audit['eligible']
    assert np.allclose(frame.planned_h+frame.standby_h,frame.downtime_h) and np.allclose(frame.net_cost+frame.charge,frame.cost)
    assert np.allclose(frame.downtime_h/72+frame.online_periods,48)
    valid=dec.eligible.to_numpy()==1
    outcomes={}
    for code in 'GDL':
        a=frame[frame.arm==code].set_index('seed').reindex(dec.seed)
        assert np.array_equal(a.cost.notna(),np.ones(len(valid),dtype=bool) if code=='G' else valid)
        outcomes[code]=a[OUTCOMES].to_numpy(dtype=float)
    outcomes['D'][~valid]=outcomes['G'][~valid]
    for r in RULES:
        defer=dec[r].fillna(0).to_numpy()==1
        outcomes[r]=np.where(defer[:,None],outcomes['D'],outcomes['G'])
    native=frame[frame.native==1].set_index('seed').reindex(dec.seed)
    np.testing.assert_allclose(native[OUTCOMES],outcomes['Natural'],atol=1e-9,rtol=0.,equal_nan=True)
    g,d,l=[outcomes[k][valid] for k in 'GDL']
    np.testing.assert_allclose(g-d,(l-d)-(l-g),atol=1e-9,rtol=0.)
    return dec,outcomes
def weights(data,rng):
    w=np.zeros((NBOOT,len(data)),dtype=np.int16)
    for _,ix in sorted(data.groupby(['block','stratum']).indices.items()):
        r=rng.choice(ix,(NBOOT,len(ix)))
        np.add.at(w,(np.arange(NBOOT)[:,None],r),1)
    assert np.all(w.sum(1)==len(data))
    return w.astype(np.float64)
def quant(dist):
    finite=dist[np.isfinite(dist)]
    return [*map(float,np.quantile(finite,[.025,.975])),int(len(finite))] if len(finite) else [np.nan,np.nan,0]
def estimate(delta,dist):
    lo,hi,nvalid=quant(dist)
    if len(delta):
        assert np.isfinite(delta).all()
        return dict(estimate=float(delta.mean()),low95=lo,high95=hi,valid_draws=nvalid,
                    median=float(np.median(delta)),p05=float(np.quantile(delta,.05)),p95=float(np.quantile(delta,.95)),
                    positive=int((delta>1.e-8).sum()),zero=int((np.abs(delta)<=1.e-8).sum()),negative=int((delta< -1.e-8).sum()))
    return dict(estimate=np.nan,low95=lo,high95=hi,valid_draws=0,median=np.nan,p05=np.nan,p95=np.nan,positive=0,negative=0,zero=0)
def summarize(mode):
    dec,out=inputs(mode)
    valid=dec.eligible.to_numpy()==1
    rng=np.random.default_rng(SEED)
    comparisons=[];means=[];subsets=[];meta=[];interaction=[];profiles=[]
    traces={}
    for pop,mask in [('eligible',valid),('all_starts',np.ones(720,dtype=bool))]:
        grp=dec[mask].reset_index(drop=True); n=len(grp)
        use=OUTCOMES if pop=='eligible' else OUTCOMES[:-2]
        policies=DEPLOY+(['L'] if pop=='eligible' else [])
        pairs=PAIRS+([('L','G'),('L','D')] if pop=='eligible' else [])
        w=weights(grp,rng)
        payload={p:out[p][mask,:len(use)] for p in policies}
        sampled={p:w@payload[p]/n for p in policies}
        for p in policies:
            a=pd.DataFrame(payload[p],columns=use)
            assert np.isfinite(a).all().all()
            deferred=int(grp.eligible.sum()) if p in ('D','L') else 0 if p=='G' else int(grp[p].sum())
            counts=['online_exc','online_periods','exc_history','trips','proactive','blocked_periods','joint_starts','planned_starts']
            if pop=='eligible':counts+=['later_lp','later_rh']
            sums=a[counts].sum().astype(int).to_dict()
            means.append(dict(population=pop,n=n,policy=p,deferred=deferred,
                **a[[k for k in use if k not in counts]].mean().to_dict(),**sums,
                online_exc_pct=100*sums['online_exc']/sums['online_periods'],
                standby_cycles=int((a.standby_h>0).sum()),cost_median=float(a.cost.median()),
                downtime_median=float(a.downtime_h.median()),cost_p95=float(a.cost.quantile(.95)),
                downtime_p95=float(a.downtime_h.quantile(.95))))
        for a,b in pairs:
            for j,metric in enumerate(use):
                primary=(mode=='fixed' and pop=='eligible' and (a,b)==('Reheater','Time') and metric=='downtime_h') or (
                    mode=='adaptive' and pop=='all_starts' and (a,b)==('G','Natural') and metric=='cost')
                delta=payload[a][:,j]-payload[b][:,j]
                dist=sampled[a][:,j]-sampled[b][:,j]
                comparisons.append(dict(population=pop,n=n,contrast=a+'-'+b,metric=metric,primary=int(primary),**estimate(delta,dist)))
        for factor in ('block','stratum'):
            for level,idx in grp.groupby(factor).indices.items():
                z=dict(population=pop,factor=factor,level=level,n=len(idx),eligible=int(grp.loc[idx,'eligible'].sum()),
                       native_deferred=int(grp.loc[idx,'Natural'].sum()))
                for a,b in [('G','D'),('G','Natural'),('Natural','Both'),('Reheater','Time')]:
                    for j in range(4):
                        z[a+'-'+b+'_'+use[j]]=float((payload[a][idx,j]-payload[b][idx,j]).mean())
                meta.append(z)
        if pop=='eligible':
            groups={'N_ge_25':grp.N>=25,'N_lt_25':grp.N<25,'RH_low':grp.Reheater==1,'RH_high':grp.Reheater==0,
                    'natural_joint':grp.Natural==0,'natural_defer':grp.Natural==1}
            groups.update({lab:(grp.Time==t)&(grp.Reheater==rh) for (t,rh),lab in CELLS.items()})
            cells={}
            for name,selection in groups.items():
                select=selection.to_numpy(dtype=bool)
                count=int(select.sum()); wc=w[:,select]
                denom=wc.sum(1,keepdims=True); denom[denom==0]=np.nan
                profiles.append(dict(group=name,n=count,native_joint=int((grp.Natural[select]==0).sum()),
                    native_deferred=int((grp.Natural[select]==1).sum()),median_RH=float(grp.RH[select].median()) if count else None,
                    median_N=float(grp.N[select].median()) if count else None,
                    balance_min=float(grp.B[select].min()) if count else None,balance_max=float(grp.B[select].max()) if count else None))
                for a,b in DECOMP+[('G','Natural'),('Natural','Both')]:
                    arr=payload[a][select]-payload[b][select]
                    dist=wc@arr/denom
                    for j,k in enumerate(use):
                        result=estimate(arr[:,j],dist[:,j])
                        subsets.append(dict(group=name,n=count,contrast=a+'-'+b,metric=k,**result))
                        if a=='G' and b=='D' and k in ('cost','downtime_h'):
                            cells[name,k]=(result['estimate'],dist[:,j])
            for k in ('cost','downtime_h'):
                for effect,coef in [('long minus short',{'N_ge_25':1,'N_lt_25':-1}),
                                    ('long-low minus long-high',{'long_low_RH':1,'long_high_RH':-1}),
                                    ('short-low minus short-high',{'short_low_RH':1,'short_high_RH':-1}),
                                    ('time by reheater',{'long_low_RH':1,'long_high_RH':-1,'short_low_RH':-1,'short_high_RH':1})]:
                    val=sum(c*cells[key,k][0] for key,c in coef.items())
                    dist=sum(c*cells[key,k][1] for key,c in coef.items())
                    lo,hi,nvalid=quant(dist)
                    interaction.append(dict(metric=k,contrast='G-D',effect=effect,estimate=val,low95=lo,high95=hi,valid_draws=nvalid))
            detail=grp.copy()
            for a in ['G','D','L','Natural','Both']:
                for j in range(6):detail[a+'_'+use[j]]=payload[a][:,j]
            for a,b in [('G','D'),('G','Natural'),('Natural','Both')]:
                for j in (0,1):detail[a+'-'+b+'_'+use[j]]=payload[a][:,j]-payload[b][:,j]
            detail.to_csv(ROOT/mode/'paired_histories.csv',index=False,float_format='%.12g',lineterminator='\n')
        del w
    frame=pd.DataFrame(comparisons)
    assert frame.primary.sum()==(0 if mode=='adaptiveH' else 1)
    rr=ROOT/mode
    for file,rows in [('means',means),('contrasts',comparisons),('subgroup_contrasts',subsets),
                      ('subgroup_counts',profiles),('interaction',interaction),('strata',meta)]:
        pd.DataFrame(rows).to_csv(rr/(file+'.csv'),index=False,float_format='%.10g',lineterminator='\n')
    summary=dict(mode=mode,starts=len(dec),eligible=int(valid.sum()),native_deferred=int(dec.Natural.sum()),
         primary=frame[frame.primary==1].to_dict('records'),bootstrap_seed=SEED,draws=NBOOT)
    (rr/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1] in MODES
    summarize(sys.argv[1])
