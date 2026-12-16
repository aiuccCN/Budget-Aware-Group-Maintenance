"""Describe every missed score, distinguishing new maintenance from lack of restart."""
from pathlib import Path
from collections import Counter
import hashlib
import csv
import json
import sys

ROOT=Path(__file__).resolve().parent


def read(name):
    with (ROOT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (ROOT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def extract():
    jobs=read('uncertainty_events')
    records=[]
    for h in read('uncertainty_histories'):
        src=ROOT/'raw'/(h['seed']+'.json')
        assert hashlib.sha256(src.read_bytes()).hexdigest()==h['source_sha256']
        trace=json.loads(src.read_text('utf8'))['trace']
        for e in jobs:
            if e['seed']!=h['seed']:
                continue
            for stage in 'ABC':
                failure=e[stage]
                if failure in ('eligible','not_at_risk'):
                    continue
                if stage=='A':
                    j=48
                    reason='work_incomplete'
                elif stage=='B':
                    j=int(e['A_period'])+1+int(e['nonoperating_between_A_B'])
                    reason='standby_to_cycle_end' if int(e['nonoperating_between_A_B']) else 'no_remaining_period'
                else:
                    j=int(e['B_period'])+1
                    reason='no_remaining_period'
                if j<48:
                    t=trace[j]
                    if failure=='intervening_work':
                        if t['hours']>0:
                            assert t['rh']==1 and t['lp']==0
                            reason='online_soot_blowing'
                        else:
                            assert max(t['rh'],t['lp'])>=2
                            reason='new_offline_job'
                    elif failure=='not_operating_at_review':
                        assert t['hours']==0
                        reason='standby_at_review'
                    else:
                        assert failure=='no_new_observation' and 'x' not in t
                        reason='no_new_observation'
                else:
                    assert j==48
                    t={}
                records.append(dict(seed=e['seed'],start=e['start'],stage=stage,
                                    disposition=failure,reason=reason,review=t.get('step',''),
                                    mode=t.get('mode',''),active_hours=t.get('hours',''),
                                    RH=t.get('rh',''),LP=t.get('lp','')))
    write('uncertainty_exits',records)


def verify():
    jobs=read('uncertainty_events')
    rec=read('uncertainty_exits')
    h=read('uncertainty_histories')
    expected={(j['seed'],j['start'],s,j[s]) for j in jobs for s in 'ABC'
              if j[s] not in ('eligible','not_at_risk')}
    actual={(t['seed'],t['start'],t['stage'],t['disposition']) for t in rec}
    assert len(rec)==len(actual)==len({(r['seed'],r['start']) for r in rec}) and actual==expected
    assert len(jobs)==len(actual)+sum(j['C']=='eligible' for j in jobs)
    summary=[]
    for s in 'ABC':
        den=sum(r[s]!='not_at_risk' for r in jobs)
        included=sum(r[s]=='eligible' for r in jobs)
        counts=Counter(r['reason'] for r in rec if r['stage']==s)
        assert den==included+sum(counts.values())
        summary.append(dict(stage=s,at_risk=den,reason='eligible',count=included))
        for reason,count in sorted(counts.items()):
            summary.append(dict(stage=s,at_risk=den,reason=reason,count=count))
        print(s,den,included,dict(counts))
    write('coverage_reasons',summary)
    print('No offline job:',sum(int(r['starts'])==0 for r in h))
    for k in ['unobserved','operating_without_new_observation','status_0','status_1','status_2','status_3','status_4']:
        print(k,sum(int(r[k]) for r in h))


if __name__=='__main__':
    if '--extract' in sys.argv:
        extract()
    verify()
