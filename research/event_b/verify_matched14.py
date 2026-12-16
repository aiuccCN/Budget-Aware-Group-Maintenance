"""Audit the matched-recovery illustration from its CSVs alone."""
from math import isclose
from itertools import product
from verify_event14 import read, eq, common


def audit():
    rows=read('matched_recovery_summary')
    pairs=read('matched_recovery_contrasts')
    tr=read('matched_recovery_trace')
    control=read('event_trace')
    assert len(rows)==8 and len(pairs)==4 and len(tr)==8*48
    control={a:[r for r in control if r['event']==a and r['policy']=='full'] for a in ('RH_required','RH_only')}
    def subset(table,r,l):
        return [q for q in table if q['rh_draw_period']==str(r) and q['lp_draw_period']==str(l)]
    def anchor(coordinate,t):
        return next(float(q['eta_realized_'+str(coordinate)]) for path in control.values()
                    for q in path if q['step']==str(t) and float(q['eta_realized_'+str(coordinate)])>0.)
    for r,l in product([18,19],[19,21]):
        a,b=sorted(subset(rows,r,l),key=lambda x:x['arm']=='RH_only')
        assert a['arm']=='RH_required' and b['arm']=='RH_only'
        c,=subset(pairs,r,l)
        for k in range(1,5):
            key='recovery_'+str(k)
            eq(a[key],b[key])
            eq(a[key],anchor(k,r if k<=2 else l))
        for s,branch in [(a,'joint'),(b,'split')]:
            arm=s['arm']
            trace=[q for q in subset(tr,r,l) if q['event']==arm]
            assert [q['step'] for q in trace]==list(map(str,range(48)))
            for row,prior in zip(trace,control[arm]):
                assert not (row['rh_started']=='1' and int(row['lp_started'])>=2)
                eq(row['u_cmd_mw'],prior['u_cmd_mw'])
                if int(row['step'])<18 or (r,l)==({'RH_required':(19,19),'RH_only':(18,21)})[arm]:
                    assert all(row[k]==v or isclose(float(row[k]),float(v),rel_tol=0.,abs_tol=1.e-10)
                               for k,v in prior.items())
            for k in range(1,5):
                target=s[('rh' if k<=2 else 'lp')+'_first_completion']
                eq(trace[int(target)]['eta_realized_'+str(k)],s['recovery_'+str(k)])
            assert [int(q['step']) for q in trace if q['rh_started']=='2']==[18]
            assert [int(q['step']) for q in trace if q['lp_started']=='2']==([18] if branch=='joint' else [20])
            eq(s['hours'],sum(72-float(q['active_hours']) for q in trace))
            eq(s['econ_cost'],sum(float(q['econ_step_cost']) for q in trace))
            eq(s['hours'],c[branch+'_hours'])
            eq(s['econ_cost'],c[branch+'_cost'])
        for k in ['hours','cost']:
            eq(c['split_minus_joint_'+k],float(c['split_'+k])-float(c['joint_'+k]))
        print('Draws',r,l,'split minus joint',round(float(c['split_minus_joint_cost']),4),
              'cost units,',int(float(c['split_minus_joint_hours'])),'h.')
    print('All four matched-recovery contrasts agree with the original repair draws and eight ledgers.')


if __name__=='__main__':
    audit()
