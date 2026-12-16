"""Verify the static training experiment from its recorded histories.

Usage: python -B audit_tuning.py
No simulator calls. Select --export to regenerate the compact derived tables.
Only an exact copy of the locally frozen experiment is checked by this program.
"""
from pathlib import Path
import sys,os,json,hashlib,math,csv
from itertools import product
from collections import Counter

for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np

BASE=Path(__file__).resolve().parent
SHAPES=('independent','coupled','sensor_bias','corrupted_unknown')
OFFSETS=(0,30,75,105)
INDICES=tuple(i+offset for i in range(10) for offset in OFFSETS)
TRAIN,VALID=34170000,34180000

def sha(f):
    return hashlib.sha256((BASE/f).read_bytes()).hexdigest()
def read(f):
    return json.loads((BASE/f).read_text(encoding='utf8'))
def rows(f):
    return [json.loads(x) for x in (BASE/f).read_text(encoding='utf8').splitlines()]
def export(name,data):
    path=BASE/name
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)
def enumerate_settings():
    settings={}
    for n,(price,scale,tilt) in enumerate(product((0,.3,1.5,3,4.5,6,9),(.2,.6,1),(False,True)),1):
        factors=(.65,.65,1.1,1.1) if tilt else (1.,1.,1.,1.)
        w=[x*scale*y for x,y in zip((10,10,11,12),factors)]
        settings[n]=dict(candidate=n,price=price,scale=scale,tilt=tilt,terminal=w)
    return settings
def subset(base):
    return [base+7+31*i for i in INDICES]

def verify_cycle(r,stage,grid):
    assert r['stage']==stage and r['profile']=='S'
    n=r['candidate']
    assert all(r[k]==v for k,v in grid[n].items())
    i=r['index']
    assert i in INDICES and r['scenario']==SHAPES[INDICES.index(i)%4]
    assert r['seed']==(VALID if stage=='validation' else TRAIN)+7+31*i
    assert r['budget_max']==16. and r['setup']==1.45
    assert r['verified_solver_calls']==48
    assert r['coordinator_calls']==(0 if stage=='control' else 48)
    assert r['budget_overrun_attempts']==0 and r['budget_ledger_abs_err']<1.e-6
    assert len(r['status'])==5 and 0<sum(r['status'])<=48
    assert abs(math.fsum(r[k] for k in ('direct_cost','downtime_cost','op_degrad_cost','derate_cost','interlock_cost'))-r['econ_cost'])<1.e-6
    trace=r['trace']
    assert [x[0] for x in trace]==list(range(48))
    assert abs(math.fsum(x[6] for x in trace)-r['econ_cost'])<1.e-6
    funds=16.
    for t,mode,rh,lp,sen,mw,cost,balance,exc,h,next_data in trace:
        assert rh in (0,1,2,3) and lp in (0,2,3) and sen in (0,1)
        funds-=(0,.85,4.2,8.8)[rh]+(0,0,5.6,11.2)[lp]+.35*sen+1.45*(mode=='planned_outage_start')
        assert abs(funds-balance)<1.e-6 and funds>=-1.e-7
        assert h in (0,72) and ((h==0 and mw==0) or (h==72 and 1.08-1.e-8<=mw<=1.21+1.e-8))
        assert next_data==int(mode=='in_service' and t<47)
    assert abs(r['budget_rem_end']-funds)<1.e-6 and abs(16.-funds-r['direct_cost'])<1.e-6
    assert sum(x[9]>0 for x in trace)==r['in_service_steps']
    assert sum(x[8] for x in trace)==r['phys_viol_steps']
    assert sum(x[1]=='planned_outage_start' and x[2]>=2 and x[3]>=2 for x in trace)==r['grouped_outage_starts']
    assert r['in_service_steps']+r['planned_outage_batches']+r['forced_standby_batches']==48
    assert r['planned_outage_hours']+r['forced_standby_hours']==72*(48-r['in_service_steps'])
    assert sum(x[1] in ('hardware_interlock_trip','in_service_end_interlock') for x in trace)==r['hardware_interlock_trips']
    assert r['proactive_shutdowns']==sum(x[1]=='protection_interlock_trip' for x in trace)
    return r

def reduce_row(r):
    z={k:v for k,v in r.items() if k not in ('trace','terminal','status')}
    z.update({f'w{j+1}':v for j,v in enumerate(r['terminal'])})
    z.update({'optimal':r['status'][0],'timeout':r['status'][1],'infeasible':r['status'][2],
              'other_failure':sum(r['status'][3:]),'solves':sum(r['status'])})
    z['cost']=r['econ_cost']
    z['hours']=r['planned_outage_hours']+r['forced_standby_hours']
    z['in_service_excursions']=sum(x[8] for x in r['trace'] if x[9]>0)
    z['standby_seen']=int(r['forced_standby_batches']>0)
    return z

def phase(data,stage,expected,grid):
    sample=subset(VALID if stage=='validation' else TRAIN)
    checks={};wide=[]
    for r in data:
        verify_cycle(r,stage,grid)
        key=(r['candidate'],r['seed'])
        assert key not in checks
        checks[key]=r
        wide.append(reduce_row(r))
    assert set(checks)==set(product(expected,sample))
    return checks,wide

def bootstrap():
    rng=np.random.default_rng(41417)
    return np.hstack([rng.multinomial(10,np.full(10,.1),20000) for _ in range(4)])/40.

def summaries(stage,cs,raw,grid,weights):
    idx=sorted({k[1] for k in raw},key=lambda s:(raw[(23,s)]['scenario'],s))
    assert len(idx)==40
    assert all(len({raw[(23,s)]['scenario'] for s in idx[k:k+10]})==1 for k in range(0,40,10))
    ref=np.array([raw[23,s]['econ_cost'] for s in idx])
    summary=[]
    details=[]
    for n in cs:
        rr=[raw[n,s] for s in idx]
        vals=np.array([x['econ_cost'] for x in rr])
        diff=vals-ref
        lo,hi=np.quantile(weights@diff,[.025,.975])
        mean=math.fsum(vals)/40.
        stat=np.array([r['status'] for r in rr],dtype=int).sum(axis=0)
        entry={k:v for k,v in grid[n].items() if k!='terminal'}
        entry.update({f'w{k+1}':v for k,v in enumerate(grid[n]['terminal'])})
        entry.update(stage=stage,n=40,mean=mean,sd=vals.std(ddof=1),difference_23=diff.mean(),
                     low95=lo,high95=hi,median_difference=np.median(diff),
                     cheaper=int((diff< -1.e-8).sum()),tied=int((np.abs(diff)<=1.e-8).sum()),
                     dearer=int((diff>1.e-8).sum()),
                     solved=int(stat[0]),timeouts=int(stat[1]),infeasible=int(stat[2]),
                     other_failures=int(sum(stat[3:])))
        for v in ('planned_outage_hours','forced_standby_hours','derate_batches','load_delivery_pct','direct_cost','interlock_cost'):
            entry[v]=math.fsum(x[v] for x in rr)/40.
        for v in ('hardware_interlock_trips','planned_outage_starts','grouped_outage_starts'):
            entry[v+'_total']=sum(x[v] for x in rr)
        summary.append(entry)
        for sc in SHAPES:
            mask=np.array([x['scenario']==sc for x in rr])
            assert mask.sum()==10
            details.append(dict(stage=stage,scenario=sc,candidate=n,n=10,mean=vals[mask].mean(),
                                difference_23=diff[mask].mean()))
    summary.sort(key=lambda x:(x['mean'],x['candidate']))
    for i,entry in enumerate(summary,1):entry['rank']=i
    return summary,details


def check_reconciliation(design,sel,training,controls,validation):
    prior=read('prior/freeze.json')
    old_selection=read('prior/selection.json')
    old_completion=read('prior/validated.json')
    assert old_selection['freeze']==sha('prior/freeze.json')
    assert old_selection['training']==sha('prior/train.jsonl')
    assert old_selection['native']==sha('prior/default_control.jsonl')
    assert old_completion['validation']==sha('prior/validation.jsonl')
    assert old_completion['selection']==sha('prior/selection.json')
    assert sel['reconciliation']==sha('reconciliation.csv')
    for k in ('training','validation','candidates','fee','budget','scenarios','indices'):
        assert design[k]==prior[k]
    assert [f for f,s in design['engine'].items() if prior['engine'][f]!=s]==['c5_v004_static_planner_milp.py']
    def nc(r):
        return sum(v[2]==1 and v[3]>=2 for v in r['trace'])
    lookup={'train':training,'control':controls,'validation':validation}
    for phase in lookup.values():
        assert all(nc(r)==0 for r in phase.values())
    before=rows('prior/default_control.jsonl')+rows('prior/train.jsonl')
    with (BASE/'reconciliation.csv').open(encoding='utf8') as f:
        report=list(csv.DictReader(f))
    assert len(report)==len(before)==1720
    seen=set()
    for entry,z in zip(report,before):
        k=(z['candidate'],z['seed'])
        stage=z['stage']
        assert (stage,k) not in seen
        seen.add((stage,k))
        current=lookup[stage][k]
        assert (entry['stage'],int(entry['candidate']),int(entry['seed']))==(stage,*k)
        assert int(entry['conflicting_periods'])==nc(z)
        assert int(entry['same_trace'])==int(current['trace']==z['trace'])
        assert abs(current['econ_cost']-z['econ_cost']-float(entry['delta_cost']))<1e-8
        if nc(z):assert entry['disposition']=='conflict'
        elif z['status'][1] or sum(z['status'][3:]):assert entry['disposition']=='solver_status'
        elif z['candidate'] in (5,11,17,23,29,35,41) and z['index'] in OFFSETS:
            assert entry['disposition']=='sentinel' and entry['same_trace']=='1'
        else:
            assert entry['disposition']=='reuse' and current==z
    previous=rows('prior/validation.jsonl')
    iv=read('validation_reconciliation.json')
    assert iv['previous_records']==len(previous)
    assert iv['new_records']==len(validation) and iv['corrected_conflicts']==0
    assert iv['old_conflict_histories']==sum(nc(z)>0 for z in previous)
    assert iv['old_conflict_periods']==sum(nc(z) for z in previous)
    shared=matched=0
    for z in previous:
        current=validation.get((z['candidate'],z['seed']))
        if current is None:continue
        shared+=1
        matched+=int(z['trace']==current['trace'])
        if not nc(z):assert z['trace']==current['trace']
    assert iv['shared_records']==shared and iv['shared_matching']==matched
    print('Original training/control records by use:',dict(Counter(z['disposition'] for z in report)))
    print('Independent validation records rerun:',len(validation),'remaining conflicts: 0')

def main(write=False,pending=None):
    if not __debug__:raise RuntimeError('Assertions are required')
    grid=enumerate_settings()
    design=read('freeze.json')
    assert design['training']==subset(TRAIN) and design['validation']==subset(VALID)
    assert design['candidates']==list(grid.values())
    assert not set(design['training'])&set(design['validation'])
    assert design['fee']==1.45 and design['budget']==16.
    for k,v in design['source'].items():assert sha(k)==v
    launcher=read('launcher.json')
    assert sha('freeze.json')==launcher['design'] and sha('local_workers.py')==launcher['launcher']
    sel=read('selection.json')
    assert sel['freeze']==sha('freeze.json') and sel['native']==sha('default_control.jsonl')
    assert sel['training']==sha('train.jsonl')
    controls,_=phase(rows('default_control.jsonl'),'control',[5],grid)
    training,ct=phase(rows('train.jsonl'),'train',grid,grid)
    for k,record in controls.items():
        assert training[k]['trace']==record['trace']
        assert abs(training[k]['econ_cost']-record['econ_cost'])<1.e-8
    weights=bootstrap()
    ranking,details=summaries('train',grid,training,grid,weights)
    assert len(ranking)==len(sel['ranking'])==42
    for r,src in zip(ranking,sel['ranking']):
        assert all(src[k]==v for k,v in grid[r['candidate']].items()) and abs(r['mean']-src['mean'])<1e-12
    winner=grid[ranking[0]['candidate']]
    assert sel['chosen']==winner
    print('Training winner:',winner)
    for row in ranking:
        if row['candidate'] in (5,23,winner['candidate']):
            print('Training',row['candidate'],round(row['mean'],6),'rank',row['rank'],'minus 23',round(row['difference_23'],6))
    if write:
        export('ranking.csv',ranking)
        export('train_cycles.csv',ct)
    val=read('validated.json') if pending is None else pending
    assert val['selection']==sha('selection.json') and val['validation']==sha('validation.jsonl')
    ids=sorted({5,23,winner['candidate']})
    assert val['settings']==ids
    validation,cv=phase(rows('validation.jsonl'),'validation',ids,grid)
    check_reconciliation(design,sel,training,controls,validation)
    vs,vdetails=summaries('validation',ids,validation,grid,weights)
    for row in vs:
        print('Validation',row['candidate'],round(row['mean'],6),'minus 23',round(row['difference_23'],6),
              'interval',round(row['low95'],6),round(row['high95'],6))
    if write:
        export('validation_means.csv',vs)
        export('validation_cycles.csv',cv)
        export('scenario_means.csv',details+vdetails)
    print('Verified:',len(controls),'matched controls,',len(training),
          'training cycles,',len(validation),'independent validation cycles.')
    print('All transmitted weights, trajectories, next-window availability, and cost ledgers passed.')
if __name__=='__main__':
    main(write='--export' in sys.argv[1:])
