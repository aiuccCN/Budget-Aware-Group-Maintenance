"""Replay three continuations through the archived validation controller.

Run python -B paired.py from any directory, with no private paths or thermal
software. Option --capture is for the original model custodian only. No
scheduled actions, realized states or costs are passed to the controller.
"""
from pathlib import Path
import argparse,hashlib,ast,copy,csv,gzip,json,os,sys,warnings
import cycle as c
from cycle import np,scipy_milp,require
import pandas as pd
H=c.HERE.parent/'holdout'
sys.path.insert(0,str(H))
import run_budget14 as study

def read(filename,**options):
    return pd.read_csv(filename,float_precision='round_trip',**options)

def select_cases():
    # First action switches in design order, conditional on a switch in BOTH
    # load sequences. No realized costs or other outcomes enter this screen.
    cases=read(H/'design.csv').set_index('seed')
    active=np.ones(len(cases),bool)
    for mode in study.MODES:
        x=read(H/mode/'decision_records.csv',usecols=['seed','eligible','N','RH','Natural']).set_index('seed').reindex(cases.index)
        active &= ((x.eligible==1)&(x.Natural==1)&(x.N<25)&(x.RH>0.5554141678056632)).to_numpy()
    cases=cases.loc[active].groupby('stratum',sort=False).head(1)
    require(cases.index.tolist()==[37170038,37171061,37172363,37173293],'Selection rule or input changed')
    return cases

def illustrative_reversal(profile):
    # Separate outcome-selected examples for the numerical illustration.
    # They are not part of the four matched cases above.
    x=read(H/'reversal_charges.csv')
    seed=int(x.loc[x.profile==profile,'seed'].min())
    require(seed=={'S':37173603,'H1':37271805}[profile],'Changed reversal example')
    return seed,read(H/'design.csv').set_index('seed').loc[seed]

def episodes(module,base):
    # Apply the very same substitution as suite() in holdout/run_budget14.py.
    p=H/'c5_v004_env_and_inheritance.py'
    data=p.read_text('utf-8-sig')
    g=next(node for node in ast.parse(data).body if isinstance(node,ast.FunctionDef) and node.name=='generate_episode_suite_v4')
    src=ast.get_source_segment(data,g)
    require(src.count('(70000,')==1,'Different generator')
    ns=vars(module).copy()
    exec('from __future__ import annotations\n'+src.replace('(70000,',f'({base},'),ns)
    return ns[g.name]('test_v004_fresh')

def solve(*a,**kw):
    kw['options']['threads']=1
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*')
        return scipy_milp(*a,**kw)

def run(module,episode,mode,adapter):
    module._W_OP=module._W_TRACER=adapter
    module._W_MILP=module.RollingPhysicalCVaRMILPV4(adapter)
    module.milp=solve
    episode=copy.deepcopy(episode)
    if mode=='adaptiveH':
        with (H/'profile.csv').open(encoding='utf-8-sig') as f:
            cmd=np.array([float(r['u_mw_sim']) for r in csv.DictReader(f)])
        require(len(cmd)==48 and np.all((cmd>=1.080)&(cmd<=1.210)),'Unrecognized load sequence')
        episode.load_schedule_mw=np.pad(cmd,(0,len(episode.load_schedule_mw)-48),mode='edge')
    ctx=(np,module,module,c.read(H/study.CONFIG[0]),c.read(H/study.CONFIG[1])['params'],c.read(H/study.CONFIG[2]))
    return study.simulate(episode,mode,ctx)

def verify(result,seed,mode,periods):
    # Read expected decisions, actions and costs only after completing the replay.
    g=read(H/mode/'decision_records.csv').set_index('seed').loc[seed]
    z=result['decision']
    require(z is not None and z['Natural']==1 and z['N']<25 and z['RH']>0.5554141678056632,'No switch')
    for k,v in z.items():
        require(abs(g[k]-v)<1.e-8,f'Incorrect decision input {k}')
    ts=periods[periods.seed==seed]
    require(len(ts)==144,'Three full paths expected')
    costs={}
    for arm in ('G','D','L'):
        expected=ts[ts.arm==arm].sort_values('t')[study.COLS].reset_index(drop=True)
        observed=pd.DataFrame(result[arm]['trace'],columns=study.COLS)
        for k in study.COLS:
            if k=='mode':
                require((observed[k]==expected[k]).all(),'Different operating mode')
            else:
                np.testing.assert_allclose(observed[k].astype(float),expected[k].astype(float),rtol=0.,atol=1.e-8,equal_nan=True,err_msg=f'{seed}, {mode}, {arm}, {k}')
        costs[arm]=float(result[arm]['metrics']['econ_cost'])
        require(abs(costs[arm]-expected.period_cost.sum())<1.e-8,'Cycle cost differs')
    return {'profile':'S' if mode=='adaptive' else 'H1','seed':int(seed),'t':int(z['s']),
        'N':int(z['N']),'RH':z['RH'],'B':z['B'],'J':costs['G'],'A':costs['D'],'W':costs['L'],
        'A_minus_J':costs['D']-costs['G']}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture',action='store_true',help='Regenerate query responses using the original author model')
    args=ap.parse_args()
    require(__debug__,'Python assertions must be enabled')
    c.verify(c.CORE,c.CATALOG['engine'],'engine')
    c.verify(H,c.CATALOG['engine'],'validation engine')
    lock=c.read(H/'protocol_lock.json')['files']
    c.verify(H,{n:v for n,v in lock.items() if n!='guard_c5_v004.py'},'validation protocol')
    if args.capture:
        study.context_check()
        op,tracer,_=study.init()[1]._init_worker_objects()
    else:
        op=tracer=None
    # Keep a distinct response even for inputs differing only in the last bit.
    # This mapping affects just this portable job. The independent 71030 check
    # uses its own query key and response archive.
    c.key=lambda values:hashlib.sha256(np.asarray(values,dtype='<f8').tobytes()).hexdigest()
    module=c.load_decision_code()
    cases=select_cases()
    outputs=[]
    for mode in study.MODES:
        collection={}
        periods=None
        special=illustrative_reversal('S' if mode=='adaptive' else 'H1')
        for seed,k in list(cases.iterrows())+[special]:
            if k.base not in collection:collection[k.base]=episodes(module,int(k.base))
            ep=collection[k.base][k.i]
            require(ep.seed==seed and ep.scenario_type==k.stratum,'History construction changed')
            p=c.HERE/f'{mode}_{seed}.json.gz'
            data={'limits':{},'loss':{},'observations':{}} if args.capture else json.loads(gzip.decompress(p.read_bytes()))
            a=c.Responses(data,op,tracer)
            result=run(module,ep,mode,a)
            require(all(a.used[k]==set(v.keys()) for k,v in data.items()),'Some supplied responses were not used')
            if periods is None:periods=read(H/mode/'executed_periods.csv.gz')
            row=verify(result,seed,mode,periods)
            row.update({k:len(v) for k,v in data.items()})
            if seed==special[0]:
                require(row['A']<row['J']<row['W'],'Expected ranking change')
            outputs.append(row)
            if args.capture:
                blob=gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':'),sort_keys=True).encode(),compresslevel=6,mtime=0)
                if p.exists():require(json.loads(gzip.decompress(p.read_bytes()))==data,'Different query responses')
                else:p.write_bytes(blob)
            print(f"PASS {mode:<10} {seed}  t={row['t']}  J={row['J']:.5f}  A={row['A']:.5f}  W={row['W']:.5f}  saving={row['A_minus_J']:.5f}",flush=True)
    rows=pd.DataFrame(outputs)
    mask=rows.seed.isin(cases.index)
    require(mask.sum()==8 and len(rows)==10,'Unexpected case count')
    for take,name in [(mask,'paired_examples.csv'),(~mask,'reversal_examples.csv')]:
        table=c.HERE/name
        selected=rows.loc[take].reset_index(drop=True)
        if args.capture and not table.exists():selected.to_csv(table,index=False,float_format='%.17g',lineterminator='\n')
        pd.testing.assert_frame_equal(read(table),selected,check_dtype=False,check_exact=False,rtol=0,atol=1e-8)
    print('Verified (4 histories x 2 profiles + 2 reversal examples) x 3 continuations x 48 periods and',rows[['limits','loss','observations']].sum().sum(),'response entries.')

if __name__=='__main__':
    main()
