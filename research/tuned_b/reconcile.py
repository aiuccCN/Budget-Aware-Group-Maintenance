"""Resolve the fallback action-set correction before ranking candidates."""
from pathlib import Path
import csv,hashlib,io,json
import run_tuning as r
ROOT=r.BASE
OLD=ROOT.parent/'tuned'
A=ROOT.parent/'engine'
B=r.CORE
prior=ROOT/'prior'
planner='c5_v004_static_planner_milp.py'
pattern='                if rh_lv == 1 and lp_lv >= 2:\n                    continue  # online soot blowing cannot accompany an offline LP action\n'

def key(z):
    return (z['stage'],z['candidate'],z['seed'])
def conflicts(z):
    return sum(x[2]==1 and x[3]>=2 for x in z['trace'])
def reason(z):
    if z['stage']=='validation':return 'validation'
    if conflicts(z):return 'conflict'
    if z['status'][1] or sum(z['status'][3:]):return 'solver_status'
    if z['index'] in (0,30,75,105) and z['candidate'] in (5,11,17,23,29,35,41):
        return 'sentinel'
    return 'reuse'
def readlines(f):
    return [json.loads(x) for x in f.read_text(encoding='utf8').splitlines()]
def source():
    return readlines(prior/'default_control.jsonl')+readlines(prior/'train.jsonl')
def initialize():
    from shutil import copyfile
    assert r.fingerprint()==r.read('freeze.json')['engine']
    old=r.read(OLD/'freeze.json')
    new=r.read('freeze.json')
    for field in ('candidates','training','validation','indices','scenarios','fee','budget'):
        assert old[field]==new[field]
    assert set(old['engine'])==set(new['engine'])
    for name,sig in old['engine'].items():
        assert r.sha(A/name)==sig
        if name!=planner:assert sig==new['engine'][name]
    code=(B/planner).read_text(encoding='utf8')
    assert code.count(pattern)==1
    assert code.replace(pattern,'')==(A/planner).read_text(encoding='utf8')
    prior.mkdir(exist_ok=True)
    for name in ('default_control.jsonl','train.jsonl','selection.json','freeze.json','validation.jsonl','validated.json'):
        if not (prior/name).exists():
            copyfile(OLD/name,prior/name)
        assert r.sha(prior/name)==r.sha(OLD/name)
    orig=r.read(prior/'selection.json')
    assert orig['training']==r.sha(prior/'train.jsonl') and orig['native']==r.sha(prior/'default_control.jsonl')
    assert orig['freeze']==r.sha(prior/'freeze.json')
    initial=source()
    assert len(initial)==len({key(z) for z in initial})==1720
    for z in initial:
        if reason(z)=='reuse':
            r.verify_cycle(z)
            path=ROOT/'checkpoints'/f"{z['stage']}_{z['candidate']:02d}_{z['seed']}.json"
            r.save(path,z)
    print('Original histories checked',len(initial),'conflicts',sum(bool(conflicts(z)) for z in initial),flush=True)

def compare(old,new):
    if reason(old) in ('sentinel','reuse'):
        assert old['trace']==new['trace']
        assert abs(old['econ_cost']-new['econ_cost'])<1.e-8
        if reason(old)=='reuse':assert old==new
    assert not conflicts(new)
    return dict(stage=old['stage'],candidate=old['candidate'],seed=old['seed'],conflicting_periods=conflicts(old),
                disposition=reason(old),same_trace=int(old['trace']==new['trace']),
                original_cost=old['econ_cost'],corrected_cost=new['econ_cost'],
                delta_cost=new['econ_cost']-old['econ_cost'])

def match_training(training,controls):
    records={key(z):z for z in training+controls}
    start=source()
    assert len(records)==len(start)==1720
    audit=[compare(z,records[key(z)]) for z in start]
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=list(audit[0]))
    writer.writeheader()
    writer.writerows(audit)
    r.locked_write('reconciliation.csv',out.getvalue())
    print('Reused',sum(z['disposition']=='reuse' for z in audit),
          'rerun',sum(z['disposition']!='reuse' for z in audit),flush=True)
def match_validation():
    original=readlines(prior/'validation.jsonl')
    revised=readlines(ROOT/'validation.jsonl')
    assert not any(conflicts(z) for z in revised)
    earlier={key(z):z for z in original}
    current={key(z):z for z in revised}
    common=sorted(earlier.keys() & current.keys())
    shared=[compare(earlier[k],current[k]) for k in common]
    for z in shared:
        if not z['conflicting_periods']:
            assert z['same_trace']==1
    r.save('validation_reconciliation.json',dict(previous_records=len(original),new_records=len(revised),
        old_conflict_histories=sum(bool(conflicts(z)) for z in original),old_conflict_periods=sum(conflicts(z) for z in original),
        corrected_conflicts=0,shared_records=len(shared),shared_matching=sum(z['same_trace'] for z in shared),
        old_ids=sorted({z['candidate'] for z in original}),new_ids=sorted({z['candidate'] for z in revised})))
