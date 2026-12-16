"""Offline replay of accounting and contrasts. Python 3.10+ and NumPy, no simulator.

Run 'python -B audit.py' to check the full release. Use --export to regenerate
the small CSV tables from the two compressed archives. The original records
contain simulation aggregates and 48 period entries per trajectory.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import io,sys,os,hashlib,csv,gzip,json,math
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
assert __debug__,'Do not use python -O'
HERE=Path(__file__).resolve().parent
CELLS='GVPZ'
TOGGLES=dict(G=(1,1),V=(0,1),P=(1,0),Z=(0,0))
PROFILES='SH'
STRATA=['independent','coupled','sensor_bias','corrupted_unknown']
METRICS='cost hours planned_h standby_h online_exc online_periods blocked_starts trips proactive load_delivery_pct charge net_cost direct_cost exc_history'.split()
COUNT='online_exc online_periods blocked_starts trips proactive exc_history'.split()
STANDBY=('protection_interlock_trip','forced_standby_continue','hardware_interlock_trip','hardware_standby_continue')
ACTIVE=('in_service','in_service_end_interlock')
OFFLINE=('planned_outage_start','planned_outage_continue')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def near(a,b,tol=1.e-7):
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<tol,(a,b,tol)
def design():
    lock=json.loads((HERE/'protocol_lock.json').read_bytes())
    assert lock['nseed']==240 and lock['reps']==20000 and lock['bootstrap_seed']==32131817
    for name in ('protocol.md','run_variance.py','design.csv'):
        assert sha(HERE/name)==lock['sha256']['variance_full/'+name]
    assert sha(HERE/'profile.csv')==lock['sha256']['engine_b/profile.csv']
    rows={}
    with (HERE/'design.csv').open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            b,j,i,seed=[int(row[x]) for x in ('block','worker','index','seed')]
            assert 0<=b<12 and 0<=j<5 and i-j in (0,30,75,105)
            assert row['scenario']==STRATA[(0,30,75,105).index(i-j)]
            assert seed==32131007+10000*b+31*i and seed not in rows
            rows[seed]=(b,j,i,row['scenario'])
    assert len(rows)==240 and set(Counter(z[-1] for z in rows.values()).values())=={60}
    return rows,lock
def bank():
    rows,m=design()
    ref={};ret={}
    lockhash=sha(HERE/'protocol_lock.json')
    with gzip.open(HERE/'ledger.jsonl.gz','rb') as f:
        # Every original group of eight lines reproduces its frozen SHA-256 hash.
        for cell in 'GV':
            for b in range(12):
                for j in range(5):
                    lines=[f.readline() for _ in range(8)]
                    path=f'runs_b/ref_{cell}_14500_160_{b:02d}_{j}.jsonl'
                    assert hashlib.sha256(b''.join(lines)).hexdigest()==m['sha256'][path]
                    for line in lines:
                        x=json.loads(line)
                        assert x['arm']==cell and x['block']==b and x['index']%5==j
                        key=(x['seed'],x['profile'],cell);assert key not in ref
                        ref[key]=x
        assert len(ref)==960
        ret.update(ref)
        for line in f:
            x=json.loads(line);cell=x['cell']
            assert cell in 'PZ' and x['arm']==cell and x['lock']==lockhash
            assert x['source']==('G' if cell=='P' else 'V')
            key=(x['seed'],x['profile'],cell);assert key not in ret
            ret[key]=x
    assert set(ret)=={(s,p,c) for s in rows for p in PROFILES for c in CELLS}
    checks=[];seen=set()
    with gzip.open(HERE/'replication.jsonl.gz','rb') as f:
        for line in f:
            z=json.loads(line);key=z['seed'],z['profile'],z['cell']
            assert z['lock']==lockhash and key in ref and key not in seen
            seen.add(key)
            old=ref[key]
            mismatch=[q for q in old if q!='mean_solve_ms' and old[q]!=z[q]]
            assert mismatch==z['mismatch']
            new=ret[key[0],key[1],'P']
            for q in ('command','recovery_hash','process_hash'):assert z[q]==new[q]
            checks.append(dict(seed=key[0],profile=key[1],cell=key[2],same_trace=int(old['trace']==z['trace']),
               same_ledger=int(old['ledger']==z['ledger']),same_observations=int(old['observed_mw']==z['observed_mw']),
               same_status=int(old['status']==z['status']),mismatch='|'.join(mismatch)))
    assert seen=={(s,p,c) for s,r in rows.items() if r[0]==0 for p in PROFILES for c in 'GV'}
    print('Original 960 cycles verified against 120 source hashes. Repeated',len(checks),'cycles. Mismatches:',sum(bool(x['mismatch']) for x in checks))
    return rows,ret,checks
def validate(x,bji,commands):
    b,j,i,st=bji
    assert (x['block'],x['index'],x['scenario'])==(b,i,st)
    assert x['budget_max']==16. and x['setup']==1.45 and x['budget_overrun_attempts']==0
    assert len(x['trace'])==len(x['ledger'])==len(x['observed_mw'])==len(commands)==48
    prev=None;remaining=0;bal=16.;run=0;max_run=0
    s=Counter()
    for t,(a,ledger,obs,u) in enumerate(zip(x['trace'],x['ledger'],x['observed_mw'],commands)):
        idx,mode,r,l,cal,supply,cost,closing,violation,on=a
        direct,charge,outage,curtail,op=ledger
        assert idx==t and mode in ACTIVE+STANDBY+OFFLINE
        online=mode in ACTIVE;waiting=mode in STANDBY;planned=mode in OFFLINE
        blocked=mode in STANDBY[2:]
        start=mode=='planned_outage_start';continued=mode=='planned_outage_continue'
        assert continued==(remaining>0)
        assert on==72*online and 1.080<=u<=1.210
        if t==0:near(obs,u)
        elif prev=='in_service':near(obs,previous_output)
        else:assert obs is None
        if cal:assert obs is not None
        assert r in (0,1,2,3) and l in (0,2,3) and cal in (0,1)
        assert not (r==1 and planned)
        assert start==(r>=2 or l>=2)
        if continued or mode in STANDBY[:2]:assert r==l==cal==0
        if start:remaining=max((0,0,1,2)[r],l)
        if planned:remaining-=1
        restart=planned and remaining==0
        q=(0.,.85,4.2,8.8)[r]+{0:0.,2:5.6,3:11.2}[l]+.35*cal+1.45*start
        bal-=q
        near(q,direct);near(bal,closing);assert bal>=-1.e-7
        if waiting:assert (mode in ('forced_standby_continue','hardware_standby_continue'))==(prev in STANDBY or prev=='in_service_end_interlock')
        proactive=mode=='protection_interlock_trip'
        trip=mode in ('hardware_interlock_trip','in_service_end_interlock')
        near(charge,16. if trip or proactive else 3.5 if waiting else 0.)
        tariff=.08*(1.35 if u>=1.175 else .70 if u<=1.115 else 1.)
        near(outage,72*u*tariff*(not online)+1.65*restart)
        if online:
            effective=min([u,max(1.080,.95*u),max(1.080,.90*u)],key=lambda q:abs(q-supply))
            near(supply,effective)
            near(curtail,72*max(0.,u-effective)*tariff*1.20)
        else:
            near(supply,0.);near(op,0.);near(curtail,0.);effective=0.
            assert bool(violation)==blocked
        assert op>=0. and violation in (0,1)
        reduced=bool(online and u-effective>1.e-4)
        run=run+1 if reduced else 0;max_run=max(run,max_run)
        assert run<=2
        near(cost,sum(ledger),6.e-7)
        for key,value in dict(direct=direct,charge=charge,outage=outage,curtail=curtail,op=op,cost=sum(ledger),
             online=online,standby=waiting,planned=planned,exc=online and violation,blocked=blocked,
             trips=trip,proactive=proactive,demand=u*72,supply=effective*72,start=start,
             joint=r>=2 and l>=2,cal=cal,continued=continued,reduced=reduced).items():s[key]+=value
        prev=mode;previous_output=supply
    assert s['reduced']<=10 and sum(x['status'])==48-s['continued']
    actual=dict(econ_cost=s['cost'],direct_cost=s['direct'],downtime_cost=s['outage'],derate_cost=s['curtail'],op_degrad_cost=s['op'],
        interlock_cost=s['charge'],in_service_steps=s['online'],forced_standby_hours=s['standby']*72,planned_outage_hours=s['planned']*72,
        phys_viol_steps=s['exc']+s['blocked'],blocked=s['blocked'],hardware_interlock_trips=s['trips'],proactive_shutdowns=s['proactive'],
        planned_outage_starts=s['start'],grouped_outage_starts=s['joint'],sen_cal=s['cal'],derate_batches=s['reduced'],
        max_consec_derate=max_run,load_delivery_pct=100*s['supply']/s['demand'],budget_rem_end=bal)
    for q,value in actual.items():near(x[q],value,1.3e-6)
    near(x['budget_rem_end']+x['direct_cost'],16.)
    near(x['econ_cost'],sum(x[q] for q in ('direct_cost','interlock_cost','downtime_cost','derate_cost','op_degrad_cost')))
    assert (x['min_g_in_service']<0)==(s['exc']>0)
    return dict(cost=x['econ_cost'],hours=(s['planned']+s['standby'])*72,planned_h=s['planned']*72,
        standby_h=s['standby']*72,online_exc=s['exc'],online_periods=s['online'],blocked_starts=s['blocked'],trips=s['trips'],
        proactive=s['proactive'],load_delivery_pct=x['load_delivery_pct'],charge=x['interlock_cost'],
        net_cost=x['econ_cost']-x['interlock_cost'],direct_cost=x['direct_cost'],exc_history=int(s['exc']>0))

def export_or_verify(name,rows,export):
    content=io.StringIO(newline='')
    writer=csv.DictWriter(content,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for r in rows:
        writer.writerow({q:format(value,'.12g') if isinstance(value,(float,np.floating)) else value for q,value in r.items()})
    dest=HERE/name
    if export:dest.write_bytes(content.getvalue().encode())
    else:
        with dest.open(encoding='utf8') as f:
            archived=list(csv.DictReader(f))
        assert len(rows)==len(archived)
        for actual,stored in zip(rows,archived):
            assert list(actual)==list(stored)
            for q,u in actual.items():
                if isinstance(u,(int,float,np.number)):near(float(stored[q]),float(u),1.e-7)
                else:assert stored[q]==str(u)
def vectors():
    for i,j in combinations(range(4),2):
        w=np.zeros(4);w[i]=-1;w[j]=1
        yield CELLS[j]+'-'+CELLS[i],w
    yield 'filter omission',np.array([-.5,.5,-.5,.5])
    yield 'check omission',np.array([-.5,-.5,.5,.5])
    yield 'interaction',np.array([1.,-1.,-1.,1.])
def intervals(per_seed,indices):
    # All outputs and contrasts use the same 20,000 vectors of paired seed counts.
    rng=np.random.default_rng(32131817)
    weights=np.zeros((20000,240))
    for st in STRATA:
        ii=[j for j,s in enumerate(indices) if s==st]
        assert len(ii)==60
        weights[:,ii]=rng.multinomial(60,[1/60]*60,size=20000)
    assert np.all(weights.sum(axis=1)==240)
    draws=(weights@per_seed.reshape(240,-1)/240).reshape(20000,*per_seed.shape[1:])
    return np.quantile(draws,[.025,.975],axis=0)
def analyze(export=False):
    design_rows,raw,checks=bank()
    m=np.empty((240,2,4,len(METRICS)))
    paths=[];cycle=[];stats=[];effects=[];profile_effects=[]
    indices=[]
    with (HERE/'profile.csv').open(encoding='utf-8-sig') as f:
        hprofile=[float(r['u_mw_sim']) for r in csv.DictReader(f)]
    assert len(hprofile)==48
    for n,(seed,info) in enumerate(design_rows.items()):
        b,j,i,st=info;indices.append(st)
        process=raw[seed,'S','P']['process_hash'];recovery=raw[seed,'S','P']['recovery_hash']
        for ip,p in enumerate(PROFILES):
            u=raw[seed,p,'P']['command']
            if p=='S':
                gen=np.random.default_rng(seed);a,beta=gen.uniform(0.,2*np.pi,2);t=np.arange(55,dtype=float)
                request=np.clip(1.145+.042*np.sin(2.*np.pi*t/6.+a)+.022*np.sin(2.*np.pi*t/24.+beta)+gen.normal(0.,.008,55),1.080,1.210)
                np.testing.assert_allclose(request[:48],u,rtol=0.,atol=2e-15)
                gen.uniform(.05,.20,4)
                gen.uniform(350.,1000.,4)
                gen.uniform(.0055,.0115,4)
                gen.choice(4,2,replace=False)
                gen.uniform(.0135,.0205)
                gen.uniform(.0110,.0165)
                assert hashlib.sha256(gen.normal(0.,.0038,(48,4)).tobytes()).hexdigest()==process
                assert hashlib.sha256(gen.normal(0.,1.,(48,5)).tobytes()).hexdigest()==recovery
            else:assert hprofile==u
            for ic,c in enumerate(CELLS):
                x=raw[seed,p,c]
                if c in 'PZ':
                    assert x['command']==u and x['process_hash']==process and x['recovery_hash']==recovery
                z=validate(x,info,u)
                m[n,ip,ic]=[z[k] for k in METRICS]
                f,ch=TOGGLES[c]
                cycle.append(dict(seed=seed,block=b,index=i,scenario=st,profile=p,cell=c,filter_variance=f,check_variance=ch,
                     **z,budget_end=x['budget_rem_end'],milp_time_limit=x['status'][1],milp_infeasible=x['status'][2]))
            for c1,c2 in combinations(CELLS,2):
                x,y=raw[seed,p,c1],raw[seed,p,c2]
                earlier=next((t for t,(a,r) in enumerate(zip(x['trace'],y['trace'])) if a[1:6]!=r[1:6]),-1)
                if earlier<0:
                    assert x['trace']==y['trace'] and x['ledger']==y['ledger'] and x['observed_mw']==y['observed_mw']
                else:
                    assert x['trace'][:earlier]==y['trace'][:earlier] and x['observed_mw'][:earlier+1]==y['observed_mw'][:earlier+1]
                    if (c1,c2) in [('G','V'),('P','Z')]:
                        assert any(r[2]>0 or r[3]>0 for r in x['trace'][:earlier])
                paths.append(dict(profile=p,seed=seed,pair=c2+'-'+c1,first_change=earlier,
                     reference_action='' if earlier<0 else str(x['trace'][earlier][1:6]),
                     alternative_action='' if earlier<0 else str(y['trace'][earlier][1:6])))
    for label,part in [('S',m[:,0]),('H',m[:,1]),('SH',m.reshape(480,4,-1))]:
        for i,c in enumerate(CELLS):
            vals=part[:,i]
            av=dict(zip(METRICS,vals.mean(axis=0)))
            counts={q+'_total':int(vals[:,METRICS.index(q)].sum()) for q in COUNT}
            stats.append(dict(profile=label,cell=c,filter_variance=TOGGLES[c][0],check_variance=TOGGLES[c][1],
                  cycles=len(vals),**av,**counts,exc_per_1000=1000*counts['online_exc_total']/counts['online_periods_total']))
    names,w=zip(*vectors())
    contrasts=np.einsum('spcm,xc->spxm',m,np.asarray(w))
    avg=contrasts.mean(axis=1)
    ci=intervals(avg,indices)
    for j,name in enumerate(names):
        for q,metric in enumerate(METRICS):
            z=avg[:,j,q]
            effects.append(dict(contrast=name,metric=metric,estimate=z.mean(),low95=ci[0,j,q],high95=ci[1,j,q],
                median=np.median(z),positive=int(np.sum(z>1.e-8)),zero=int(np.sum(abs(z)<=1.e-8)),negative=int(np.sum(z< -1.e-8))))
            for i,p in enumerate(PROFILES):
                a=contrasts[:,i,j,q]
                profile_effects.append(dict(profile=p,contrast=name,metric=metric,estimate=a.mean(),
                    median=np.median(a),positive=int(np.sum(a>1.e-8)),zero=int(np.sum(abs(a)<=1.e-8)),negative=int(np.sum(a< -1.e-8))))
    for name,table in [('replication.csv',checks),('cycle.csv',cycle),('first_change.csv',paths),('means.csv',stats),
                       ('paired.csv',effects),('by_profile.csv',profile_effects)]:export_or_verify(name,table,export)
    print('Verified',len(cycle),'cycles and',len(cycle)*48,'periods, with',len(effects),'paired estimates and intervals.')
    if not export and (HERE/'SHA256SUMS').exists():
        for line in (HERE/'SHA256SUMS').read_text('utf8').splitlines():
            sig,name=line.split('  ',1)
            assert sha(HERE/name)==sig,name
        print('Verified all portable file hashes.')
if __name__=='__main__':analyze('--export' in sys.argv)
