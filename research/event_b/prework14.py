"""Supplementary state diagnostic at the decision to start an offline job.

Separate from the frozen A/B/C analysis. These are conditional current states at
work selection, with the filter's unscaled level variance. A no-repair future or a
probability of a physical violation cannot be inferred from these values.
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, NormalDist
from math import sqrt

ROOT=Path(__file__).resolve().parent
NAMES=['RH_heat_transfer','RH_resistance','LP_flow_capacity','LP_efficiency']
Z=NormalDist().inv_cdf(.975)


def read(name):
    with (ROOT/name).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save(name,data):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def extract():
    records=[]
    jobs=read('uncertainty_events.csv')
    histories=read('uncertainty_histories.csv')
    for h in histories:
        f=ROOT/'raw'/(h['seed']+'.json')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h['source_sha256']
        tr=json.loads(f.read_text('utf8'))['trace']
        for e in jobs:
            if e['seed']!=h['seed']:
                continue
            row=tr[int(e['start'])]
            assert row['mode']=='planned_outage_start'
            dims=([0,1] if row['rh']>=2 else [])+([2,3] if row['lp']>=2 else [])
            for k in dims:
                records.append(dict(
                    seed=h['seed'],scenario=h['scenario'],start=e['start'],completed=int(e['A']=='eligible'),
                    coordinate=NAMES[k],new_observation=int('x' in row),
                    truth=row['before'][k],estimate=row['level'][k],variance=row['P'][k][0][0],
                ))
    save('prework_states.csv',records)


def summarize():
    records=read('prework_states.csv')
    expected={(e['seed'],e['start']) for e in read('uncertainty_events.csv')}
    assert expected=={(r['seed'],r['start']) for r in records}
    out=[]
    for r in records:
        err=abs(float(r['truth'])-float(r['estimate']))
        rad=Z*sqrt(float(r['variance']))
        r.update(absolute_error=err,width=2*rad,covered=int(err<=rad),score=2*rad+40*max(0.,err-rad))
    for c in ['all']+NAMES:
        rows=[r for r in records if c=='all' or r['coordinate']==c]
        out.append(dict(group=c,histories=len({r['seed'] for r in rows}),
                        starts=len({(r['seed'],r['start']) for r in rows}), coordinates=len(rows),
                        covered=sum(r['covered'] for r in rows),
                        **{key:mean(float(r[k]) for r in rows) if rows else None for key,k in [
                            ('coverage','covered'),('width','width'),('mae','absolute_error'),('interval_score','score')]}))
    save('coverage_prework.csv',out)
    print('Descriptive state intervals at job selection:',out[0])


if __name__=='__main__':
    if (ROOT/'raw').is_dir():
        extract()
    summarize()
