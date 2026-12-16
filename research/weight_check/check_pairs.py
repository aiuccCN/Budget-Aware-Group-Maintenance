"""Read-only postprocessing of the fixed replays in probe.py --gaps."""
from pathlib import Path
import csv, math
from statistics import fmean,median
from collections import Counter
ROOT=Path(__file__).resolve().parent

def records(f):
    with (ROOT/f).open(encoding='utf-8-sig') as h:
        return list(csv.DictReader(h))
def load(f):
    return {(int(r['seed']),r['profile'],r['arm'],int(r['step'])):r for r in records(f)}
def main():
    all_rows=records('paths.csv')
    selected=[r for r in all_rows if int(r['block'])==0 and int(r['index'])%5<2]
    assert len(all_rows)==480 and len(selected)==16
    rows=load('solver_inputs_with_gaps.csv')
    assert len(rows)==1536
    old=ROOT/'solver_inputs.csv'
    if old.exists():
        previous=load(old)
        assert set(previous)==set(rows)
        for k,v in previous.items():
            assert all(x==rows[k][col] for col,x in v.items() if col not in ('jobs0','setup0','endpoint1','endpoint2','endpoint3','endpoint4','alt_status','alt_gap_bound','alt_gap_found'))
    print('Max coefficient mismatch:',max(float(r['max_err']) for r in rows.values()))
    for c in ('surcharge','w1','w2','w3','w4'):
        for arm in 'GK':
            vals=[float(r[c]) for r in rows.values() if r['arm']==arm]
            print(arm,c,min(vals),max(vals))
    table=[]
    first_events=[]
    for sub in selected:
        seed,p=int(sub['seed']),sub['profile']
        before=int(sub['first_period'] or 48)
        tally=Counter()
        for t in range(min(before+1,48)):
            g,k=[rows[seed,p,arm,t] for arm in 'GK']
            assert g['problem_hash']==k['problem_hash']
            for col in ('d1','d2','d3','d4','balance','allow_R','allow_L'):
                assert g[col]==k[col]
            if g['status']=='-1':
                assert g['solver']==k['solver']=='outage_continuation'
                tally['carry']+=1
                continue
            assert g['obj_hash']!=k['obj_hash']
            assert g['surcharge']!=k['surcharge'] or g['w1']!=k['w1']
            for i in range(1,5):
                actual=float(g[f'endpoint{i}'])-float(k[f'endpoint{i}'])
                expected=.96**min(48-t,5)*(float(g[f'w{i}'])-float(k[f'w{i}']))
                assert abs(actual-expected)<1e-9
            if t==before:
                first_events.append((seed,p,t,sub['first_type'],g['solver'],k['solver'],g['surcharge'],k['surcharge'],g['w1'],k['w1'],g['alt_gap_bound'],k['alt_gap_bound']))
                continue
            if g['solver']==k['solver']=='milp_nonlinear_verified':
                assert g['schedule'].split(',')[:9]==k['schedule'].split(',')[:9]
                tally['milp_same_first']+=1
                if g['schedule']==k['schedule']:tally['same_full_plan']+=1
                if g['alt_status']==k['alt_status']=='2':
                    tally['no_other_first']+=1
                elif g['alt_status']==k['alt_status']=='0':
                    if min(float(r['alt_gap_bound']) for r in (g,k))>1.e-7:tally['strictly_preferred']+=1
                    else:tally['gap_uncertain']+=1
                else:tally['gap_uncertain']+=1
            elif g['solver']==k['solver']=='nonlinear_fallback_verified':
                tally['fallback']+=1
            elif g['solver']==k['solver']=='protection_interlock_override':
                tally['protection']+=1
            else:tally['mixed']+=1
        assert tally['milp_same_first']+tally['carry']+tally['fallback']+tally['protection']+tally['mixed']==before
        keys=('carry','fallback','protection','mixed','milp_same_first','same_full_plan','no_other_first','strictly_preferred','gap_uncertain')
        table.append(dict(seed=seed,profile=p,scenario=sub['scenario'],same_prefix=before,first_change=sub['first_type'],
                          **{name:tally[name] for name in keys},K_minus_G=sub['K_minus_G']))
    with (ROOT/'sample_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for flag in ('identical','different'):
        cohort=[r for r in table if (r['same_prefix']==48)==(flag=='identical')]
        print(flag,len(cohort),{name:sum(r[name] for r in cohort) for name in ('same_prefix',*keys)})
    print('First changes:',first_events)
if __name__=='__main__':
    main()
