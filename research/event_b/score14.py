"""Replay one policy trajectory at a time and branch filters at offline job completion.

Run record14.py first. For each repair this script starts the shadow at the *same*
pre-completion filter state. No scores or states feed back into the policy.
See protocol.md, record14.py and summarize14.py for the design and inference.
"""
from pathlib import Path
from copy import deepcopy
import sys
import json
import csv

import record14 as rec
import numpy as np

Filter = rec.m.MGDIP4DFilterV4
lookup = rec.m.ACTION_LOOKUP
coordinates = ('RH_heat_transfer', 'RH_resistance', 'LP_flow_capacity', 'LP_efficiency')


def observed(f, row):
    assert ('x' in row) == (row['obs_load'] is not None)
    if 'x' in row:
        f.update_with_observation(np.asarray(row['x']), np.diag(row['variance']), row['obs_load'])


def advance(f, row):
    f.propagate_after_step(row['crh'], row['clp'], row['hours'], row['load'])


def verify(f, row, suffix=''):
    for attr in ('level', 'drift', 'P'):
        # A branch with the full update should recover the stored filter exactly.
        np.testing.assert_allclose(getattr(f, attr), row[attr + suffix], atol=1e-13, rtol=0.)


def estimates(f, stage, row):
    if stage == 'A':
        return (f.level, f.P[:, 0, 0])
    assert row['hours'] == 72 and row['crh'] == row['clp'] == 0
    load = rec.effective_load_in_domain(row['command'], row['derate'])
    assert abs(load-row['load']) < 1e-10
    means, variances = f.predict_multi_step(np.array([load]), horizon_H=1)
    return (means[0], variances[0])


def add_pairs(pairs, event, stage, row, full, shadow, dims):
    event[stage] = 'eligible'
    event[stage+'_period'] = row['step']
    mf, vf = estimates(full, stage, row)
    ms, vs = estimates(shadow, stage, row)
    if stage in ('A', 'B'):
        np.testing.assert_array_equal(mf, ms)
    np.testing.assert_array_equal(vf[[k for k in range(4) if k not in dims]],
                                  vs[[k for k in range(4) if k not in dims]])
    assert np.all(vf >= vs) and np.all(vs > 0)
    for k in dims:
        pairs.append(dict(
            seed=event['seed'], scenario=event['scenario'], start=event['start'],
            completion=event['A_period'], stage=stage, target=row['step'],
            coordinate=coordinates[k], truth=row['after'][k],
            mean_full=mf[k], mean_shadow=ms[k], var_full=vf[k], var_shadow=vs[k],
        ))


def branch(tr, row, event, state, pairs):
    """Compute all three landmarks for *one* completed offline job, then discard the branch."""
    assert (row['crh'], row['clp']) == (event['RH'], event['LP'])
    assert row['hours'] == 0
    dims = tuple(lookup['RH'][event['RH']]['affected_dims']) + tuple(lookup['LP'][event['LP']]['affected_dims'])
    assert len(dims) in (2,4)
    full, shadow = deepcopy(state), deepcopy(state)
    assert full.enable_post_repair_reset and full.enable_cov_jump
    shadow.enable_cov_jump = False
    advance(full, row)
    advance(shadow, row)
    verify(full, row, '_after')
    add_pairs(pairs, event, 'A', row, full, shadow, dims)
    restart = row['step'] + 1
    while restart < len(tr):
        first = tr[restart]
        assert 'x' not in first
        verify(full, first)
        if first['rh'] or first['lp']:
            event['B'] = 'intervening_work'
            return
        if first['hours'] > 0:
            break
        assert first['crh'] == first['clp'] == 0
        assert first['mode'] != 'planned_outage_continue'
        event['nonoperating_between_A_B'] += 1
        advance(full, first)
        advance(shadow, first)
        verify(full, first, '_after')
        restart += 1
    else:
        event['B'] = 'cycle_end_before_restart'
        return
    add_pairs(pairs, event, 'B', first, full, shadow, dims)
    advance(full, first)
    advance(shadow, first)
    verify(full, first, '_after')
    if restart + 1 == len(tr):
        event['C'] = 'cycle_end_before_review'
        return
    second = tr[restart+1]
    if 'x' not in second:
        event['C'] = 'no_new_observation'
        return
    assert abs(second['obs_load'] - first['load']) < 1e-10
    observed(full, second)
    observed(shadow, second)
    verify(full, second)
    if second['rh'] or second['lp']:
        event['C'] = 'intervening_work'
        return
    if second['hours'] == 0:
        event['C'] = 'not_operating_at_review'
        return
    add_pairs(pairs, event, 'C', second, full, shadow, dims)
    advance(full, second)
    verify(full, second, '_after')


def score(source):
    data = json.loads(source.read_text('utf8'))
    seed, scenario = data['seed'], data['scenario']
    tr = data['trace']
    assert len(tr) == 48 and source.stem == str(seed)
    assert data['summary']['budget_ledger_abs_err'] < 1e-7
    assert data['summary']['budget_overrun_attempts'] == 0
    f = Filter(calibrated_cfg=rec.R.pred)
    events, pairs = [], []
    pending = None
    for i, row in enumerate(tr):
        assert i == row['step']
        assert not (row['rh']==1 and row['lp']>=2)
        if i:
            prev = tr[i-1]
            assert ('x' in row) == (prev['hours'] > 0 and prev['mode'] != 'in_service_end_interlock')
            if 'x' in row:
                assert abs(prev['load']-row['obs_load']) < 1e-10
            np.testing.assert_array_equal(prev['after'],row['before'])
        observed(f, row)
        verify(f, row)
        if row['mode'] == 'planned_outage_start':
            assert pending is None
            assert max(row['rh'],row['lp']) >= 2
            pending = dict(seed=seed, scenario=scenario, start=i, RH=row['rh'], LP=row['lp'],
                           A='unfinished_by_cycle_end', B='not_at_risk', C='not_at_risk',
                           A_period=None, B_period=None, C_period=None, nonoperating_between_A_B=0)
            events.append(pending)
        if max(row['crh'],row['clp']) >= 2:
            assert pending is not None
            branch(tr,row,pending,f,pairs)
            pending = None
        advance(f,row)
        verify(f, row, '_after')
    counts = {stage: sum(e[stage]=='eligible' for e in events) for stage in ('A','B','C')}
    record = dict(seed=seed, scenario=scenario, periods=len(tr), starts=len(events), **counts,
                  observed=sum('x' in row for row in tr), unobserved=sum('x' not in row for row in tr),
                  operating_without_new_observation=sum('x' not in row and row['hours']>0 for row in tr),
                  status_0=data['summary']['status_0'], status_1=data['summary']['status_1'],
                  status_2=data['summary']['status_2'], status_3=data['summary']['status_3'],
                  status_4=data['summary']['status_4'], source_sha256=rec.digest(source))
    return record, events, pairs


def save(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    smoke = '--smoke' in sys.argv
    src = rec.root / ('smoke' if smoke else 'raw')
    dst = src if smoke else rec.root
    if not smoke:
        rec.frozen()
    inputs = sorted(src.glob('*.json'))
    expected = 4 if smoke else 120
    assert len(inputs) == expected
    histories,events,pairs = [],[],[]
    for k, source in enumerate(inputs):
        row, jobs, paired = score(source)
        assert row['seed'] == (35179007+930*k if smoke else 35170007+31*k)
        assert row['scenario'] == ('independent','coupled','sensor_bias','corrupted_unknown')[k//(expected//4)]
        histories.append(row)
        events.extend(jobs)
        pairs.extend(paired)
    for kind,rows in [('histories',histories),('events',events),('pairs',pairs)]:
        save(dst / ('uncertainty_'+kind+'.csv'), rows)
        print(kind,len(rows))
    print('Verified each pre- and post-step filter state. No shadow choice entered the trajectory.')


if __name__ == '__main__':
    main()
