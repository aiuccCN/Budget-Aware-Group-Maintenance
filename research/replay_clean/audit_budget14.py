"""Independent trajectory and accounting checks for the paired V14 study.

Execution only after whole-cohort completion. 'compile' reads local simulation
records. 'verify' reads portable tables and the compressed period ledger only.
"""
from pathlib import Path
import csv, gzip, json, sys, hashlib, collections, math
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
MODES=('fixed','adaptive','adaptiveH')
EPS=1e-7
COLS='t mode rh lp sensor ledger_after period_cost lp_completed rh_completed online_margin raw_physical_flag planner_balance next_window active_h effective_mw lp_recovery3 lp_recovery4 penalty'.split()
SB=('protection_interlock_trip','forced_standby_continue','hardware_interlock_trip','hardware_standby_continue')
ON=('in_service','in_service_end_interlock')
OFF=('planned_outage_start','planned_outage_continue')

def load(f):return json.loads(f.read_text('utf8'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def close(a,b):return abs(float(a)-float(b))<EPS
def save(f,items):
    pd.DataFrame(items).to_csv(f,index=False,float_format='%.17g',lineterminator='\n')
def table(f):
    return pd.read_csv(f,float_precision='round_trip')

def check_design():
    d=table(ROOT/'design.csv')
    assert len(d)==d.seed.nunique()==720
    assert d.groupby('block').size().tolist()==[120]*6
    assert list(d.block.unique())==list(range(1,7))
    assert (d.seed==33170000+100000*(d.block-1)+31*d.i+7).all()
    assert d.stratum.tolist()==(['independent']*30+['coupled']*45+['sensor_bias']*30+['corrupted_unknown']*15)*6
    h=load(ROOT/'protocol_lock.json')
    for f,expected in h['files'].items():
        if f=='guard_c5_v004.py':
            changes=load(ROOT.parent/'portable/guard_manifest.json')
            assert expected==changes['original_sha256']
            assert sha(ROOT/f)==changes['portable_sha256']
        else:assert sha(ROOT/f)==expected,f
    return d

def compile_records(mode):
    d=check_design()
    rd=ROOT/'records'/mode
    if len(list(rd.glob('block*/*.json')))!=720:raise SystemExit(f'{mode} requires 720 complete starts')
    lock=sha(ROOT/'protocol_lock.json')
    rows=[];decisions=[];screen=[];events=[]
    for entry in d.itertuples(index=False):
        raw=load(rd/f'block{entry.block}'/f'{entry.i:03}.json')
        assert raw['lock_sha256']==lock and raw['mode']==mode
        key={k:raw[k] for k in ('block','i','seed','stratum')}
        assert all(getattr(entry,k)==v for k,v in key.items())
        dec=raw['decision'] or {}
        eligible=bool(dec)
        s=int(dec.get('s',-1))
        decisions.append(dict(**key,eligible=int(eligible),**dec))
        assert len([r for r in raw['screen'] if r['outcome']=='passed'])==int(eligible)
        for r in raw['screen']:screen.append(dict(**key,**r))
        if eligible:
            j,x,y=[raw[k]['trace'] for k in ('G','D','L')]
            assert j[:s]==x[:s]==y[:s]
            assert j[s+1][15:17]==x[s+1][15:17]==y[s+1][15:17]
            assert all(a[:11]+a[12:]==b[:11]+b[12:] for a,b in zip(x[:s+2],y[:s+2]))
            assert raw['screen'][-1]['t']==s and raw['screen'][-1]['outcome']=='passed'
        arms='GDL' if eligible else 'G'
        assert set(arms)==set(raw).intersection('GDL')
        for arm in arms:
            z=raw[arm]['metrics'];tr=raw[arm]['trace']
            assert z['stratum']==entry.stratum and z['trigger']==s and z['budget_max']==16
            assert len(tr)==48 and [t[0] for t in tr]==list(range(48))
            assert all(len(t)==len(COLS) for t in tr)
            for t in tr:events.append([entry.seed,arm,*t])
            if eligible:
                assert tr[s][2:5]==[2 if arm=='G' else 0,2,dec['sensor']]
                assert tr[s][1]=='planned_outage_start' and tr[s+1][1]=='planned_outage_continue'
                assert tr[s+1][7]==2 and tr[s+1][8]==(2 if arm=='G' else 0)
                assert close(tr[s][5],dec['B']-(11.25 if arm=='G' else 7.05))
                assert close(tr[s+2][11],dec['B']-(7.05 if arm=='D' else 11.25))
                assert z['later_lp_completed']==sum(t[7]==2 for t in tr[s+2:])
                assert z['later_rh_starts']==sum(t[2]>=2 for t in tr[s+2:])
            rows.append(dict(**key,eligible=int(eligible),arm=arm,
                native=int(not eligible or arm==('D' if dec['Natural'] else 'G')),
                planned_h=z['planned_outage_hours'],standby_h=z['forced_standby_hours'],downtime_h=z['hours'],
                cost=z['econ_cost'],net_cost=z['net'],charge=z['interlock_cost'],direct=z['direct_cost'],
                downtime_cost=z['downtime_cost'],derate_cost=z['derate_cost'],degradation_cost=z['op_degrad_cost'],
                online_exc=z['online_exc'],online_periods=z['in_service_steps'],exc_history=int(z['online_exc']>0),
                blocked_periods=z['blocked_starts'],min_online_margin=z['min_g_in_service'],trips=z['hardware_interlock_trips'],
                proactive=z['proactive_shutdowns'],load_delivery_pct=z['load_delivery_pct'],planned_starts=z['planned_outage_starts'],
                joint_starts=z['grouped_outage_starts'],later_lp=z['later_lp_completed'] if eligible else None,
                later_rh=z['later_rh_starts'] if eligible else None,
                spent_at_end=16.-tr[-1][5],min_ledger=min(t[5] for t in tr),
                planner_error=z['planner_budget_error'],locked_calls=z['locked_calls'],
                balance_at_restart=tr[s+2][11] if eligible else None,
                initial_ledger_after_action=tr[s][5] if eligible else None,
                ledgerr=z['budget_ledger_abs_err'],overruns=z['budget_overrun_attempts'],
                **{f'status_{i}':z[f'status_{i}'] for i in range(5)}))
    out=ROOT/mode
    out.mkdir(exist_ok=True)
    for name,items in [('arm_records',rows),('decision_records',decisions),('screening',screen)]:
        save(out/f'{name}.csv',items)
    with gzip.GzipFile(filename=str(out/'executed_periods.csv.gz'),mode='wb',mtime=0) as gz:
        import io
        with io.TextIOWrapper(gz,newline='',encoding='utf8') as fp:
            w=csv.writer(fp,lineterminator='\n');w.writerow(['seed','arm',*COLS]);w.writerows(events)
    return verify_tables(mode,save_report=True)

def verify_tables(mode,save_report=False):
    design=check_design();folder=ROOT/mode
    d=table(folder/'decision_records.csv');a=table(folder/'arm_records.csv');s=table(folder/'screening.csv')
    z=table(folder/'executed_periods.csv.gz')
    for f in ('block','i','seed','stratum'):
        assert np.array_equal(d[f],design[f])
    assert len(d)==720 and len(a)==720+2*d.eligible.sum() and len(z)==48*len(a)
    assert not s.duplicated(['seed','t']).any() and not a.duplicated(['seed','arm']).any()
    assert not z.duplicated(['seed','arm','t']).any()
    assert np.array_equal(z.t.to_numpy().reshape(-1,48),np.broadcast_to(np.arange(48),(len(a),48)))
    assert np.array_equal(z.seed.to_numpy(),np.repeat(a.seed.to_numpy(),48))
    assert np.array_equal(z.arm.to_numpy(),np.repeat(a.arm.to_numpy(),48))
    assert (a.groupby('seed').native.sum()==1).all()
    assert a.overruns.sum()==0 and a.planner_error.max()<EPS and a.ledgerr.max()<EPS
    assert (a.min_ledger>=-EPS).all() and (a.query('arm=="L"').min_ledger>=4.2-EPS).all()
    assert (a.downtime_h==a.planned_h+a.standby_h).all()
    assert (a.online_periods+a.downtime_h/72==48).all()
    assert (a.exc_history==(a.min_online_margin<0)).all()
    e=d[d.eligible==1].set_index('seed')
    passed=s[s.outcome=='passed'].set_index('seed')
    assert np.array_equal(e.index,passed.index)
    assert np.array_equal(e.s,passed.t) and np.array_equal(e.N,46-e.s)
    assert ((e.N>=2)&(e.s>=0)&(e.B>=14.10-1.e-8)&(e.B<18.30-1.e-8)).all()
    assert (passed.alt_status==0).all() and (e.Natural==(passed.rh==0)).all()
    assert (e.Time==(e.N>=25)).all() and (e.Reheater==(e[['d1','d2']].max(axis=1)<=.5554141678056632)).all()
    assert (e.Difference==(e.endRH-e.endLP>=.3903647077836985)).all()
    assert (e.Both==e.Time*e.Reheater).all()
    if mode=='fixed':assert e.Natural.sum()==0
    # Rebuild the full first-decision prefix, audit every arm without solver code.
    groups=z.groupby(['seed','arm'],sort=False).indices
    arr=z.to_numpy(dtype=object)
    vals=a.set_index(['seed','arm'])
    def ledger(seed,arm):return arr[groups[(seed,arm)],2:]
    for q,row in e.iterrows():
        h=int(row.s)
        j,x,y=(ledger(q,k) for k in 'GDL')
        for i in range(h):
            for ii in (x,y):
                assert all(l==r or (pd.isna(l) and pd.isna(r)) for l,r in zip(j[i],ii[i]))
        for i in (h,h+1):
            assert all(l==r or (pd.isna(l) and pd.isna(r)) for k,(l,r) in enumerate(zip(x[i],y[i])) if k!=11)
        assert np.array_equal(j[h+1,15:17],x[h+1,15:17]) and np.array_equal(j[h+1,15:17],y[h+1,15:17])
        for k,log in zip('GDL',(j,x,y)):
            assert log[h,2:5].tolist()==[2 if k=='G' else 0,2,int(row.sensor)]
            assert log[h,1]==OFF[0] and log[h+1,1]==OFF[1]
            assert log[h+1,7]==2 and log[h+1,8]==(2 if k=='G' else 0)
            v=vals.loc[(q,k)]
            assert v.native==int(k==('D' if row.Natural else 'G'))
            assert close(log[h,5],row.B-(11.25 if k=='G' else 7.05))
            assert close(log[h+2,11],row.B-(7.05 if k=='D' else 11.25))
            assert v.later_lp==sum(r[7]==2 for r in log[h+2:])
            assert v.later_rh==sum(r[2]>=2 for r in log[h+2:])
    # Vectorized period-by-period checks.
    def matrix(v):return np.asarray(v).reshape(-1,48)
    def counts(mask):return matrix(mask).sum(axis=1)
    def check(x,y):np.testing.assert_allclose(x,y,atol=EPS,rtol=0.)
    online=z['mode'].isin(ON);planned=z['mode'].isin(OFF);standby=z['mode'].isin(SB)
    assert (online|planned|standby).all()
    assert (z.loc[z.t==47,'next_window']==-1).all()
    active_window=(z['mode']=='in_service')&(z.t<47)
    mask=z.t<47
    assert (z.loc[mask,'next_window']==active_window[mask]).all()
    assert (z[online].active_h==72).all() and (z[~online].active_h==0.).all()
    assert (z[online].online_margin.notna()).all() and (z[~online].online_margin.isna()).all()
    assert (z[online].raw_physical_flag==(z[online].online_margin<0)).all()
    check(counts(online),a.online_periods);check(counts(planned)*72,a.planned_h);check(counts(standby)*72,a.standby_h)
    check(counts(z['mode'].isin(SB[2:])),a.blocked_periods)
    check(counts(z.online_margin<0),a.online_exc);check(np.nanmin(matrix(z.online_margin),axis=1),a.min_online_margin)
    check(counts(z['mode']=='protection_interlock_trip'),a.proactive)
    check(counts(z['mode'].isin(['hardware_interlock_trip','in_service_end_interlock'])),a.trips)
    check(counts((z.lp>=2)&(z.rh>=2)),a.joint_starts)
    check(counts(z['mode']=='planned_outage_start'),a.planned_starts)
    ledger_after=matrix(z.ledger_after)
    bal=np.c_[np.full(len(a),16.),ledger_after[:,:-1]]
    idx=d.set_index('seed').s.reindex(a.seed).to_numpy()
    locked=(a.arm.to_numpy()[:,None]=='L')&(np.arange(48)>idx[:,None])
    check(matrix(z.planner_balance),bal-4.2*locked)
    check(locked.sum(axis=1),a.locked_calls)
    check(a.min_ledger,ledger_after.min(axis=1))
    check(16.-ledger_after[:,-1],a.direct);check(a.direct,a.spent_at_end)
    direct=z.rh.map({0:0,1:.85,2:4.20,3:8.80})+z.lp.map({0:0,2:5.60,3:11.20})+.35*z.sensor+1.45*(z['mode']=='planned_outage_start')
    check(bal-ledger_after,matrix(direct))
    check(counts(z.period_cost),a.cost);check(counts(z.penalty),a.charge)
    check(a.direct+a.degradation_cost+a.derate_cost+a.downtime_cost,a.net_cost);check(a.net_cost+a.charge,a.cost)
    # Each candidate with original verified action is classified before
    # any outcome. Drop no case by realized cost or recovery.
    gate=s[~s.outcome.isin(['fixed_not_joint','lp_or_anomaly_gate','balance_or_time','rh_gate'])]
    skip=s[s.outcome=='alternate_unavailable']
    summary=dict(mode=mode,lock_sha256=sha(ROOT/'protocol_lock.json'),starts=len(d),eligible=len(e),
        native_joint_at_opportunity=int((e.Natural==0).sum()),native_defer_at_opportunity=int((e.Natural==1).sum()),
        screened_starts=int(s.seed.nunique()),screened_events=len(s),screened_counts=s.outcome.value_counts().sort_index().to_dict(),
        allowed_before_milp_events=len(gate),allowed_before_milp_starts=int(gate.seed.nunique()),
        alt_status_counts=skip.alt_status.value_counts().sort_index().to_dict(),executed_cycles=len(a),executed_periods=len(z),
        matched_prefixes=len(e),locked_calls_verified=int(a.locked_calls.sum()),max_balance_error=float(a.planner_error.max()),
        max_ledger_error=float(a.ledgerr.max()),negative_balance_count=int((a.min_ledger< -EPS).sum()),
        statuses=a[[f'status_{i}' for i in range(5)]].sum().to_dict(),overruns=int(a.overruns.sum()),
        no_window_after_offline=int(((~online)&(z.t<47)&(z.next_window==0)).sum()),
        nonterminal_offline=int(((~online)&(z.t<47)).sum()),
        no_window_after_standby=int((standby&(z.t<47)&(z.next_window==0)).sum()),
        nonterminal_standby=int((standby&(z.t<47)).sum()),
        passed='All prefixes, input gates, LP completion and recovery, balance, observation timing and cost checks passed.')
    if save_report:(folder/'execution_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))
    return summary
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[1] in ('compile','verify') and sys.argv[2] in MODES
    (compile_records if sys.argv[1]=='compile' else verify_tables)(sys.argv[2])
