"""Recompute the interval audit from three CSVs using Python 3 and numpy.

The resampling unit is a complete history, including those with no eligible jobs.
A stage's estimand is the arithmetic mean over eligible repaired coordinates.
Every draw uses the same cluster weights for both filters and all outcomes.
"""
import csv
import os
from collections import Counter
from pathlib import Path
from statistics import NormalDist

for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np

ROOT = Path(__file__).resolve().parent
Z = NormalDist().inv_cdf(.975)
STAGES = 'ABC'
COORDS = ['RH_heat_transfer','RH_resistance','LP_flow_capacity','LP_efficiency']
STRATA = ['independent','coupled','sensor_bias','corrupted_unknown']
B = 20_000
RNG_SEED = 35171215


def read(kind):
    with (ROOT/('uncertainty_'+kind+'.csv')).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save(kind,rows):
    with (ROOT/('coverage_'+kind+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(histories,events,pairs):
    id_map = {str(35170007+i*31):i for i in range(120)}
    assert len(histories) == len(id_map) == len({e['seed'] for e in histories})
    for e in histories+events+pairs:
        assert e['scenario'] == STRATA[id_map[e['seed']]//30]
    for h in histories:
        h_jobs = [e for e in events if e['seed']==h['seed']]
        assert int(h['observed'])+int(h['unobserved'])==int(h['periods'])==48
        assert int(h['starts'])==len(h_jobs)
        for s in STAGES:
            assert int(h[s]) == sum(e[s]=='eligible' for e in h_jobs)
    jobs = {(e['seed'],e['start']):e for e in events}
    assert len(jobs)==len(events)
    expected = set()
    for e in events:
        coords = (COORDS[:2] if int(e['RH'])>=2 else []) + (COORDS[2:] if int(e['LP'])>=2 else [])
        assert len(coords) in (2,4)
        assert int(e['RH'])!=1
        at_risk = True
        for s in STAGES:
            assert (e[s]!='not_at_risk')==at_risk
            at_risk = e[s]=='eligible'
            if at_risk:
                for c in coords:
                    expected.add((e['seed'], e['start'],s,c))
                assert int(e['start'])<=int(e[s+'_period'])<=47
            else:
                assert e[s+'_period']==''
        if e['B']=='eligible':
            assert int(e['B_period'])==int(e['A_period'])+1+int(e['nonoperating_between_A_B'])
        if e['C']=='eligible':
            assert int(e['C_period'])==int(e['B_period'])+1
    actual = set()
    for r in pairs:
        e = jobs[(r['seed'],r['start'])]
        assert r['target']==e[r['stage']+'_period'] and r['completion']==e['A_period']
        actual.add((r['seed'],r['start'],r['stage'],r['coordinate']))
        assert float(r['var_full'])>=float(r['var_shadow'])>0.
        if r['stage'] in 'AB':
            assert r['mean_full']==r['mean_shadow']
    assert actual==expected and len(actual)==len(pairs)
    return id_map


def metrics(r,policy):
    y = float(r['truth'])
    err = abs(y-float(r['mean_'+policy]))
    rad = Z*np.sqrt(float(r['var_'+policy]))
    width = 2*rad
    return np.array([float(err<=rad),width,err,width+40*max(0.,err-rad)],float)


def estimate(rows,key,label,stage,idx,W=None):
    samples = np.zeros((120,9))
    for r in rows:
        samples[idx[r['seed']]] += np.r_[1.,metrics(r,'full'),metrics(r,'shadow')]
    n = len(rows)
    result = dict(stage=stage,group_type=key,group=label,histories=int((samples[:,0]>0).sum()),
                  jobs=len({(r['seed'],r['start']) for r in rows}), coordinates=n)
    assert samples[:,0].sum()==n
    totals = samples.sum(axis=0)
    if W is not None:
        draws = W @ samples
        den = draws[:,0]
        assert np.all(den>0)
    for k,name in enumerate(('coverage','width','mae','interval_score'),1):
        result[name+'_full'] = totals[k]/n if n else None
        result[name+'_shadow'] = totals[k+4]/n if n else None
        if k == 1:
            result['covered_full'] = int(totals[k])
            result['covered_shadow'] = int(totals[k+4])
        a,b = (k,k+4) if k<=2 else (k+4,k)
        tag = name+('_full_minus_shadow' if k<=2 else '_shadow_minus_full')
        result[tag] = (totals[a]-totals[b])/n if n else None
        if W is not None:
            low, high = np.quantile((draws[:,a]-draws[:,b])/den,[.025,.975])
            result[tag+'_lo95'], result[tag+'_hi95'] = low,high
            for pos,variant in [(k,'full'),(k+4,'shadow')]:
                limits = np.quantile(draws[:,pos]/den,[.025,.975])
                result[name+'_'+variant+'_lo95'],result[name+'_'+variant+'_hi95'] = limits
    return result


def main():
    h,e,p = map(read,['histories','events','pairs'])
    idx = check(h,e,p)
    rng = np.random.default_rng(RNG_SEED)
    W = np.hstack([rng.multinomial(30,np.ones(30)/30,size=B) for _ in STRATA]).astype(float)
    assert np.all(W.reshape(B,4,30).sum(axis=2)==30)
    primary,subgroup,flow = [],[],[]
    for s in STAGES:
        rows = [r for r in p if r['stage']==s]
        primary.append(estimate(rows,'all','all',s,idx,W))
        for key,names in [('coordinate',COORDS),('scenario',STRATA)]:
            for name in names:
                subgroup.append(estimate([r for r in rows if r[key]==name],key,name,s,idx))
        at_risk = [r for r in e if r[s]!='not_at_risk']
        for reason,count in sorted(Counter(r[s] for r in at_risk).items()):
            events = [r for r in at_risk if r[s]==reason]
            flow.append(dict(stage=s,jobs_at_risk=len(at_risk),disposition=reason,jobs=count,
                             histories=len({r['seed'] for r in events})))
    save('primary',primary)
    save('subgroups',subgroup)
    save('flow',flow)
    print('Policy histories:',len(h),'offline job starts:',len(e),'coordinate pairs:',len(p))
    print('Stages: counts / empirical coverage / width / absolute error / interval score (full vs shadow)')
    for out in primary:
        print(out['stage'],out['histories'],out['jobs'],out['coordinates'],
              *[f"{out[name+'_full']:.6f} vs {out[name+'_shadow']:.6f}" for name in ('coverage','width','mae','interval_score')])
        tag = 'interval_score_shadow_minus_full'
        print('Mean reduction in interval score and two-sided percentile interval:',
              *[round(out[tag+s],7) for s in ('','_lo95','_hi95')])
    for r in flow:
        print(r['stage'],r['jobs_at_risk'],r['disposition'],r['jobs'])
    print('All paired observations match the retained starting and completed jobs.')


if __name__ == '__main__':
    main()
