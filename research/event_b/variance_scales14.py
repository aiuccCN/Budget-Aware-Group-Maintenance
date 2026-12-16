"""Descriptive check of frozen forecast scales on stages B and C, with no refitting.

The one-step forecast variance is the propagated marginal variance multiplied
by the one-step scale and, during these two reviews, the post-repair factor.
Both positive factors are fixed. Divide their product out of the stored
variances while keeping all means, observations, targets and actions unchanged.
"""
from pathlib import Path
import json
import hashlib
from summarize14 import ROOT,COORDS,read,save,check,estimate

config=ROOT.parent/'engine_b'/'predictor_4d_frozen.json'
lock=json.loads((ROOT/'coverage_lock.json').read_text('utf8'))
assert hashlib.sha256(config.read_bytes()).hexdigest()==lock['sha256']['engine_b/'+config.name]
params=json.loads(config.read_text('utf-8-sig'))
one_step=params['var_scale_hp'][0]
post=params['post_repair_var_mult']
factors={c:a*b for c,a,b in zip(COORDS,one_step,post)}
assert all(v>0. for v in factors.values())


def unscale(r):
    assert r['stage'] in ('B','C')
    multiplier=factors[r['coordinate']]
    q=r.copy()
    for arm in ['full','shadow']:
        key='var_'+arm
        q[key]=float(q[key])/multiplier
    return q


def main():
    h,e,p=map(read,['histories','events','pairs'])
    idx=check(h,e,p)
    rows=[]
    save('multipliers',[dict(coordinate=k,one_step=a,post_repair=b,product=factors[k])
                        for k,a,b in zip(COORDS,one_step,post)])
    for s in ['B','C']:
        for group in ['all']+COORDS:
            scaled=[r for r in p if r['stage']==s and (group=='all' or r['coordinate']==group)]
            if not scaled:
                continue
            ordinary=estimate(scaled,'frozen',group,s,idx)
            unscaled=estimate([unscale(r) for r in scaled],'unscaled',group,s,idx)
            assert ordinary['mae_full']==unscaled['mae_full']
            assert ordinary['mae_shadow']==unscaled['mae_shadow']
            rows.extend([ordinary,unscaled])
            if group=='all':
                for r in [ordinary,unscaled]:
                    print(s,r['group_type'],r['coordinates'],
                          'coverage, width, score of full filter',
                          *[round(r[k+'_full'],6) for k in ['coverage','width','interval_score']])
    save('scaling_check',rows)


if __name__=='__main__':
    main()
