"""Exploratory matched-recovery replay, confined to the period-18 work order.

For the first completed RH and LP level-2 jobs, both scheduling arms receive
the same equipment-specific recovery innovations. Cross all observed source
periods from history 71030. Hold other calendar-indexed random streams fixed.
Natural scheduling, the event illustration and the independent prediction
cohort remain unchanged. Simulated actions are never chosen with foreknowledge
of the recovery draws.
"""
from itertools import product
from pathlib import Path
import csv
import math
import run_event14 as ev
import c5_v004_env_and_inheritance as env
import numpy as np

ROOT = Path(__file__).resolve().parent
original_apply = env.apply_equipment_restoration
arms=('RH_required','RH_only')


def anchor_periods(records,arm):
    def period(unit):
        return next(int(r['step']) for r in records
                    if r['event']==arm and r['policy']=='full' and r[unit+'_completed']=='2')
    return period('rh'),period('lp')


def replay(branch,rh_t,lp_t):
    records = {}
    def matched(d,age,rh,lp,shocks,eta_shift=0.):
        z=shocks.copy()
        if rh==2 and 'rh' not in records:
            z[:2]=ev.ep.repair_z_shocks[rh_t,:2]
            records['rh']=z[:2].copy()
        if lp==2 and 'lp' not in records:
            z[2:4]=ev.ep.repair_z_shocks[lp_t,2:4]
            records['lp']=z[2:4].copy()
        return original_apply(d,age,rh,lp,z,eta_shift=eta_shift)
    env.apply_equipment_restoration=matched
    try:
        tr,_,summary=ev.run('full',branch)
    finally:
        env.apply_equipment_restoration=original_apply
    assert len(records)==2
    np.testing.assert_array_equal(records['rh'],ev.ep.repair_z_shocks[rh_t,:2])
    np.testing.assert_array_equal(records['lp'],ev.ep.repair_z_shocks[lp_t,2:4])
    assert not any(r['rh_started']==1 and r['lp_started']>=2 for r in tr)
    first_rh=next(r for r in tr if r['rh_completed']==2)
    first_lp=next(r for r in tr if r['lp_completed']==2)
    eta=[first_rh['eta_realized_'+str(i)] if i<=2 else first_lp['eta_realized_'+str(i)] for i in range(1,5)]
    row=dict(rh_draw_period=rh_t,lp_draw_period=lp_t,arm=branch,
             rh_first_completion=first_rh['step'],lp_first_completion=first_lp['step'],
             **{'recovery_'+str(i+1):v for i,v in enumerate(eta)},
             **{k:summary[k] for k in ('econ_cost','hours','planned_outage_hours','forced_standby_hours',
                       'direct_cost','downtime_cost','op_degrad_cost','derate_cost','interlock_cost')})
    return row,tr


def main():
    with (ROOT/'event_trace.csv').open('r',encoding='utf8') as f:
        prior=list(csv.DictReader(f))
    anchors={arm:anchor_periods(prior,arm) for arm in arms}
    assert anchors=={'RH_required':(19,19),'RH_only':(18,21)}
    rows,paths,contrasts=[],[],[]
    for rh_t,lp_t in product(sorted({v[0] for v in anchors.values()}),sorted({v[1] for v in anchors.values()})):
        for branch in arms:
            row,tr=replay(branch,rh_t,lp_t)
            if (rh_t,lp_t)==anchors[branch]:
                existing=[r for r in prior if r['event']==branch and r['policy']=='full']
                for a,b in zip(tr,existing):
                    for k in a:
                        if str(a[k])!=b[k]:
                            assert math.isclose(float(a[k]),float(b[k]),rel_tol=0.,abs_tol=1e-10)
            rows.append(row)
            paths.extend([dict(rh_draw_period=rh_t,lp_draw_period=lp_t,**a) for a in tr])
        a,b=rows[-2:]
        for i in range(4):
            assert a['recovery_'+str(i+1)]==b['recovery_'+str(i+1)]
        contrast=dict(rh_draw_period=rh_t,lp_draw_period=lp_t,
                      joint_cost=a['econ_cost'],split_cost=b['econ_cost'],
                      split_minus_joint_cost=b['econ_cost']-a['econ_cost'],
                      joint_hours=a['hours'],split_hours=b['hours'],
                      split_minus_joint_hours=b['hours']-a['hours'])
        contrasts.append(contrast)
        print(contrast,flush=True)
    ev.write('matched_recovery_summary.csv',rows)
    ev.write('matched_recovery_contrasts.csv',contrasts)
    ev.write('matched_recovery_trace.csv',paths)


if __name__=='__main__':
    main()
