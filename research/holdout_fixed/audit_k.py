"""Offline audit. Requires Python 3.10+ only, no simulator or host data.

Run python -B audit_k.py to verify the release. The --current switch tests only
complete local worker outputs. --export builds the release from all worker outputs.
"""
from pathlib import Path
import csv,datetime as dt,json,hashlib,io,math,struct,gzip,sys,os,shutil
from collections import Counter
assert __debug__,"The audit requires assertions."
HERE=Path(__file__).resolve().parent
OUT=HERE/'records'
RELEASE=HERE/'cycles.jsonl.gz'
TABLE=HERE/'cycle.csv'
LOCK=HERE/'protocol_lock.json'
ACTIVE=('in_service','in_service_end_interlock')
PLANNED=('planned_outage_start','planned_outage_continue')
CONTROLLER=('protection_interlock_trip','forced_standby_continue')
BLOCKED=('hardware_interlock_trip','hardware_standby_continue')
STANDBY=CONTROLLER+BLOCKED
END='in_service_end_interlock'
PRICE_RH={0:0.,1:.85,2:4.2,3:8.8}
PRICE_LP={0:0.,2:5.6,3:11.2}
DUR_RH={0:0,1:0,2:1,3:2}
DUR_LP={0:0,2:2,3:3}
STATUSES=('milp_nonlinear_verified','nonlinear_fallback_verified','protection_interlock_override','outage_continuation')
STRATA=['independent']*30+['coupled']*45+['sensor_bias']*30+['corrupted_unknown']*15
HIDDEN_RATES=('in_service_viol_rate_pct','full_cycle_viol_rate_pct')
EPS=1e-8
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def close(actual,want,eps=EPS):
    assert math.isfinite(actual) and math.isfinite(want) and abs(actual-want)<eps,(actual,want,eps)
def csvrows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def locate(file,local):
    p=HERE/local
    if not p.exists():p=HERE.parent/file
    return p
def checks():
    lock=json.loads(LOCK.read_text('utf8'))
    assert lock['cycles']==1440 and lock['arm']=='K' and lock['workers']==4
    assert lock['profiles']==['S','H'] and lock['budget']==16. and lock['fee']==1.45
    assert lock['terminal']==[10.,10.,11.,12.] and lock['surcharge']==3.
    for external,name in [('holdout/design.csv','design.csv'),('engine_b/profile.csv','profile.csv'),
            ('holdout_fixed/protocol.md','protocol.md'),('holdout_fixed/run_k.py','run_k.py')]:
        assert digest(locate(external,name))==lock['sha256'][external]
    d=csvrows(locate('holdout/design.csv','design.csv'))
    assert len(d)==720
    expected={}
    for n,r in enumerate(d):
        j,i=divmod(n,120);base=37170000+100000*j;seed=base+31*i+7
        assert r==dict(block=str(j+1),base=str(base),i=str(i),seed=str(seed),stratum=STRATA[i])
        for profile in ('S','H'):expected[seed,profile]=(j+1,i,STRATA[i])
    assert len(expected)==1440
    h=[float(r['u_mw_sim']) for r in csvrows(locate('engine_b/profile.csv','profile.csv'))]
    assert len(h)==48 and all(1.080<=x<=1.210 for x in h)
    return expected,h,digest(LOCK)
def price_factor(u):return 1.35 if u>=1.175 else .70 if u<=1.115 else 1.
def validate(z,expected,h,lock):
    seed,p=z['seed'],z['profile']
    b,i,st=expected[seed,p]
    assert z['block']==b and z['index']==i and z['scenario']==st
    assert z['study']=='fixed' and z['arm']=='K' and z['setup']==1.45
    assert z['lock']==lock and z['budget_max']==16. and z['budget_overrun_attempts']==0
    assert z['budget_ledger_abs_err']<EPS and len(z['periods'])==48
    hashes=z['input_hashes']
    assert set(hashes)==set('load_schedule_mw init_d init_v_age base_drift coupling_mat process_shocks repair_z_shocks corrupt_windows obs_seed_per_step'.split())
    assert all(len(x)==64 and int(x,16)>0 for x in hashes.values())
    if p=='H':
        assert hashes['load_schedule_mw']==hashlib.sha256(struct.pack('<55d',*(h+[h[-1]]*7))).hexdigest()
    m=Counter()
    bal=16.;carry=0;prev=None;last_u=None;streak=0;min_g=10.
    for t,x in enumerate(z['periods']):
        mode=x['mode'];solver=x['solver']
        assert x['step']==t and mode in ACTIVE+PLANNED+STANDBY and solver in STATUSES
        online=mode in ACTIVE
        planned=mode in PLANNED
        waiting=mode in STANDBY
        blocked=mode in BLOCKED
        prior_trip=prev in STANDBY or prev==END
        assert int(online)+int(planned)+int(waiting)==1
        assert x['active_hours']==72*online and x['downtime_h']==72*(not online)
        cmd=x['u_cmd_mw'];u=x['u_eff_mw'];g=x['g_min']
        assert 1.080<=cmd<=1.210
        if p=='H':close(cmd,h[t],1e-12)
        if t==0:close(x['obs_mw'],cmd,6e-9)
        elif prev=='in_service':close(x['obs_mw'],last_u,6e-9)
        else:assert x['obs_mw'] is None
        rh,lp,sensor,der=[x['exec_'+key] for key in ('rh_level','lp_level','sen','derate_idx')]
        assert rh in PRICE_RH and lp in PRICE_LP and sensor in (0,1) and der in (0,1,2)
        if sensor:assert x['obs_mw'] is not None
        assert (solver=='outage_continuation')==(mode=='planned_outage_continue')==(carry>0)
        assert (solver=='protection_interlock_override')==(mode in CONTROLLER)
        if mode in CONTROLLER:assert not any((rh,lp,sensor,der))
        if mode in BLOCKED:assert (mode==BLOCKED[1])==prior_trip
        if mode in CONTROLLER:assert (mode==CONTROLLER[1])==prior_trip
        if planned:
            if carry:
                assert not any((rh,lp,sensor,der))
            else:
                assert mode=='planned_outage_start' and rh!=1 and (rh>=2 or lp>=2)
                pending=(rh,lp)
                carry=max(DUR_RH[rh],DUR_LP[lp])
                m['starts']+=1;m['grouped']+=int(rh>=2 and lp>=2)
            carry-=1
            finish=(carry==0)
            completion=pending if finish else (0,0)
        else:
            assert not carry and rh<2 and lp==0
            completion=(rh,lp);finish=False
        assert (x['completed_rh_level'],x['completed_lp_level'])==completion
        if online:
            close(u,max(1.080,cmd*(1.-.05*der)),1e-11)
            assert (g<-.12)==(mode==END)
            if der:
                assert cmd-u>1e-4
                if der==2:assert abs(max(1.080,.95*cmd)-u)>=1e-10
            min_g=min(min_g,g)
        else:
            assert der==0 and u==0
            if blocked:assert g<-.12
        violation=blocked or (online and g<0)
        assert bool(x['physical_violated'])==violation
        trip=mode in ('hardware_interlock_trip',END)
        proactive=mode=='protection_interlock_trip'
        assert bool(x['interlock_trip'])==(trip or proactive)
        streak=(streak+1) if der else 0
        m['max_consec']=max(streak,m['max_consec'])
        assert streak<=2
        action=PRICE_RH[rh]+PRICE_LP[lp]+.35*sensor+1.45*(mode=='planned_outage_start')
        close(x['planner_balance'],bal)
        bal-=action
        close(x['budget_rem_after'],bal)
        assert bal>=-EPS
        # End-of-period trips retain all completed operating hours and all generation.
        charge=16. if (trip or proactive) else 3.5 if waiting else 0.
        outage=(0. if online else 72*cmd*.08*price_factor(cmd))+1.65*finish
        curtailed=(72*(cmd-u)*.08*price_factor(cmd)*1.20 if online else 0.)
        op=x['op_degrad_cost']
        assert math.isfinite(op) and op>=0.
        if not online:close(op,0.)
        cost=action+charge+outage+curtailed+op
        for key,value in [('direct_cost',action),('downtime_cost',outage),('derate_cost',curtailed),('interlock_cost',charge),('econ_step_cost',cost)]:
            close(x[key],value)
        for key,value in dict(direct=action,charge=charge,downcost=outage,dercost=curtailed,op=op,
             cost=cost,online=online,planned=planned,standby=waiting,blocked=blocked,exc=online and g<0,
             trips=trip,proactive=proactive,der=der>0,requested=72.*cmd,actual=72.*u,cal=sensor,
             completed_rh=completion[0]>=2,completed_lp=completion[1]>=2,continuations=mode=='planned_outage_continue',
             solved=solver=='milp_nonlinear_verified',fallback=solver=='nonlinear_fallback_verified').items():
            m[key]+=value
        prev=mode;last_u=u
    assert m['der']<=10
    assert (m['online']+m['planned']+m['standby'])==48
    assert len(z['status'])==5 and all(v>=0 for v in z['status']) and sum(z['status'])==48-m['continuations']
    delivery=100.*m['actual']/m['requested']
    values=dict(econ_cost=m['cost'],direct_cost=m['direct'],interlock_cost=m['charge'],downtime_cost=m['downcost'],
        derate_cost=m['dercost'],op_degrad_cost=m['op'],hardware_interlock_trips=m['trips'],proactive_shutdowns=m['proactive'],
        phys_viol_steps=m['exc']+m['blocked'],blocked=m['blocked'],budget_rem_end=bal,load_delivery_pct=delivery,
        in_service_steps=m['online'],forced_standby_hours=72*m['standby'],planned_outage_hours=72*m['planned'],
        planned_outage_starts=m['starts'],grouped_outage_starts=m['grouped'],derate_batches=m['der'],
        scheduled_load_h=m['requested'],delivered_load_h=m['actual'],sen_cal=m['cal'],max_consec_derate=m['max_consec'],
        min_g_in_service=min_g if min_g<=9. else 1.)
    for name,value in values.items():close(z[name],value)
    close(m['direct']+bal,16.)
    # Retain exact recorded cycle sums once independently checked to floating-point tolerance.
    return dict(profile=p,seed=seed,block=b,i=i,stratum=st,arm='K',cost=z['econ_cost'],
        hours=72*(m['planned']+m['standby']),planned_h=72*m['planned'],standby_h=72*m['standby'],
        online_exc=m['exc'],online_periods=m['online'],trips=m['trips'],proactive=m['proactive'],
        load_delivery_pct=z['load_delivery_pct'],charge=z['interlock_cost'],net_cost=z['econ_cost']-z['interlock_cost'],
        budget_rem_end=z['budget_rem_end'],direct_cost=z['direct_cost'],downtime_cost=z['downtime_cost'],
        derate_cost=z['derate_cost'],op_degrad_cost=z['op_degrad_cost'],blocked_starts=m['blocked'],
        planned_starts=m['starts'],grouped_starts=m['grouped'],derate_periods=m['der'],
        lp_completions=m['completed_lp'],rh_completions=m['completed_rh'],calibrations=m['cal'],
        requested_mwh=z['scheduled_load_h'],delivered_mwh=z['delivered_load_h'],milp_success=z['status'][0],
        milp_limit=z['status'][1],milp_infeasible=z['status'][2],milp_other=sum(z['status'][3:]),
        fallback=m['fallback'],verified=m['solved'])
def workers(expected,partial=False):
    for (seed,p),(b,i,_) in expected.items():
        path=OUT/f'{b}_{i:03d}_{p}.json.gz'
        if partial and not path.exists():continue
        z=json.loads(gzip.decompress(path.read_bytes()))
        assert (seed,p)==(z['seed'],z['profile'])
        for key in HIDDEN_RATES:z.pop(key,None)
        yield z
def published():
    with gzip.open(RELEASE,'rt',encoding='utf8') as f:
        for line in f:yield json.loads(line)
def csv_bytes(rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return f.getvalue().encode()
def audit(mode='release'):
    assert mode in ('release','--current','--export')
    expected,h,lock=checks();partial=mode=='--current';export=mode=='--export'
    rows=[];seen=set();input_keys={}
    records=published() if mode=='release' else workers(expected,partial)
    if export:
        raw=RELEASE.with_suffix('.part').open('wb')
        dst=gzip.GzipFile(filename='',mode='wb',compresslevel=6,fileobj=raw,mtime=0)
    try:
        for z in records:
            seed=z['seed'];k=(seed,z['profile'])
            assert k not in seen
            seen.add(k)
            try:rows.append(validate(z,expected,h,lock))
            except Exception:
                print('Record with failed check',k,flush=True)
                raise
            a={q:v for q,v in z['input_hashes'].items() if q!='load_schedule_mw'}
            assert input_keys.setdefault(seed,a)==a
            if export:dst.write((json.dumps(z,allow_nan=False,separators=(',',':'))+'\n').encode())
    finally:
        if export:dst.close();raw.close()
    if partial:
        print('Checked',len(rows),'complete trajectories and',len(rows)*48,'periods, no outcome summary.')
        return
    assert seen==set(expected) and len(input_keys)==720 and len(rows)==1440
    assert list(expected)==[(r['seed'],r['profile']) for r in rows]
    if export:
        assert len(list(OUT.glob('*.json.gz')))==1440
        for src,dst in ((HERE.parent/'holdout'/'design.csv',HERE/'design.csv'),(HERE.parent/'engine_b'/'profile.csv',HERE/'profile.csv')):
            if dst.exists():assert digest(dst)==digest(src)
            else:shutil.copyfile(src,dst)
        tmp=TABLE.with_suffix('.tmp');tmp.write_bytes(csv_bytes(rows))
        RELEASE.with_suffix('.part').replace(RELEASE)
        tmp.replace(TABLE)
    else:
        assert TABLE.read_bytes()==csv_bytes(rows)
        if (HERE/'SHA256SUMS').exists():
            for item in (HERE/'SHA256SUMS').read_text('utf8').splitlines():
                sha,filename=item.split('  ',1);assert digest(HERE/filename)==sha,filename
    print('Verified 6 blocks, 720 paired seeds, 1440 cycles, 69120 periods.')
    print('SHA256 cycle.csv',digest(TABLE))
    print('SHA256 cycles.jsonl.gz',digest(RELEASE))
if __name__=='__main__':audit(sys.argv[1] if len(sys.argv)>1 else 'release')
