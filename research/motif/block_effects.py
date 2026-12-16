"""Descriptive cross-tabulation of measurement mode by held-out block.
This table decomposes the main paired difference by non-overlapping blocks.
It does not change any fit, fold or state in the prespecified analysis.
"""
from summaries import table
from verify_motif import *

def run():
    with np.load(BASE/'synthetic_windows.npz',allow_pickle=False) as f:
        z=dict(f)
    s=point_scores(z)['clean']
    weights=intervals(z)
    rows=[]
    for m,mode in enumerate(MODES):
        all_points=np.isfinite(s[:,m,:,:,0]).sum(axis=(1,2))
        combined=np.nanmean(s[:,m],axis=(1,2))
        decomposition=np.zeros_like(combined)
        for b in BLOCKS:
            block=holdout(z['times'],z['fit'],b)
            selected=s[:,m][:,block]
            counts=np.isfinite(selected[...,0]).sum(axis=(1,2))
            assert np.min(counts)>0
            scores=np.nanmean(selected,axis=(1,2))
            term=scores*(counts/all_points)[:,None]
            decomposition+=term
            for k in [1,3]:
                delta=scores[:,k]-scores[:,0]
                lo,hi=np.quantile(weights@delta,[.025,.975])
                rows.append(dict(mode=mode,block=b,alternative=NAMES[k],states=len(delta),
                                points=int(counts.sum()),shared=scores[:,0].mean(),
                                comparator=scores[:,k].mean(),difference=delta.mean(),
                                lo=lo,hi=hi,positive=int((delta>1e-10).sum()),
                                contribution_to_overall=(term[:,k]-term[:,0]).mean()/2))
        np.testing.assert_allclose(decomposition,combined,rtol=0,atol=1e-10)
    for k in [1,3]:
        terms=[row['contribution_to_overall'] for row in rows if row['alternative']==NAMES[k]]
        all_scores=np.nanmean(s,axis=(2,3)).mean(axis=(0,1))
        assert abs(sum(terms)-(all_scores[k]-all_scores[0]))<1e-10
    table('block_effects',rows)

if __name__=='__main__':
    run()
