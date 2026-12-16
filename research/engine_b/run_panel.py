from pathlib import Path
import os,sys,time,datetime,json,subprocess,csv,copy,hashlib,inspect,textwrap
root=Path(__file__).resolve().parent
os.chdir(root);sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
def data():
 return [(block,base+i) for block in range(12) for i in range(5) for base in [0,30,75,105]]
def suite_maker(R,block):
    b=12031000+10000*block
    src=inspect.getsource(R.generate_episode_suite_v4).replace('(70000,',f'({b},')
    gg=R.generate_episode_suite_v4.__globals__.copy()
    exec('from __future__ import annotations\n'+src,gg)
    eps=gg['generate_episode_suite_v4']('test_v004_fresh')
    assert all(ep.seed==b+7+31*k for k,ep in enumerate(eps))
    return eps
def setup(R,fee):
    R.m.SYSTEM_SPEC_V4['shutdown_fixed_direct_cost']=fee
    R.planner.SYSTEM_SPEC_V4['shutdown_fixed_direct_cost']=fee
    R.m._init_worker_objects()[2].c_shut=fee
def rule(kind,obs,prior,fee):
    r=l=0
    if not obs['outage_rem']:
        if kind=='A' and obs['step'] and obs['step']%10==0:r=l=2
        if kind=='B' and prior and prior['mode'] in ('hardware_interlock_trip','hardware_standby_continue','in_service_end_interlock'):
            if int(np.argmin(prior['g_margins']))<3:r=2
            else:l=2
        if r and l and obs['budget_rem']+1e-9<fee+9.8:r=0
        if obs['budget_rem']+1e-9<fee+4.2*int(r>0)+5.6*int(l>0):r=l=0
    return dict(rh_level=r,lp_level=l,a_sen=0,derate_idx=0,interlock_trip=False)
def prep(R):
    cls=R.planner.RollingPhysicalCVaRMILPV4
    src=textwrap.dedent(inspect.getsource(cls.solve))
    for x,y in [('a_sen_0 = 1 if (bias_det and budget_rem >= self.c_sen - 1e-9) else 0','a_sen_0 = 0'),('integrality[h * V_STEP : h * V_STEP + 9] = 1','integrality[h * V_STEP : h * V_STEP + 9] = 1\n        for item in (0,2,4):ub[ix(h,item)]=0.'),('for rh_lv in (0, 1, 2, 3):','for rh_lv in (0, 2):'),('for lp_lv in (0, 2, 3):','for lp_lv in (0, 2):')]:
        assert x in src,x
        src=src.replace(x,y)
    gs=dict(R.planner.__dict__);exec('from __future__ import annotations\n'+src,gs)
    full=cls.solve
    src=inspect.getsource(R.m._rollout_worker)
    src=src.replace('    done = False','    prior=None\n    blocked=0\n    done = False')
    src=src.replace('if obs["window"] is not None:', 'if obs["window"] is not None and kind not in ("A","B"):')
    src=src.replace('if method == "Periodic-TBM":','if kind in ("A","B"):\n            act=choose(kind,obs,prior,fee)\n        elif kind=="Transfer":\n            act=controller.act(obs,flt,prior)\n        elif method == "Periodic-TBM":')
    src=src.replace('obs_next, info, done = env.step(act)','''obs_next, info, done = env.step(act)
        prior=info
        if info['physical_violated'] and info['active_hours']==0:blocked+=1
        m['blocked']=blocked
        trace.append([int(s),str(info['mode']),int(info['exec_rh_level']),int(info['exec_lp_level']),int(info['exec_sen']),round(float(info['u_eff_mw']),7),round(float(info['econ_step_cost']),6),round(float(info['budget_rem']),4) if 'budget_rem' in info else round(float(obs['budget_rem'])-info['direct_cost'],4),int(info['physical_violated']),round(float(info['active_hours']),3)])
        if s==0:assert abs(milp_p.c_shut-fee)<1e-8''')
    gg=dict(R.m.__dict__);gg.update(choose=rule);exec('from __future__ import annotations\n'+src,gg)
    return gg,cls,full,gs['solve']
def output_json(x):
 return json.dumps(x,default=lambda z:z.item(),separators=(',',':'))
def work(k,n):
    global np
    import replay as R, numpy as np
    gg,cls,full,restricted=prep(R)
    def weights(self,*args):
        lam,w=R.original(self,*args)
        if kind=='T':return 0.,w
        if kind=='W':return lam,None
        return lam,w
    R.m.InitTerminalCostCoordinatorV4.compute=weights
    u=None
    if Path('profile.csv').is_file():
        with open('profile.csv',encoding='utf-8-sig') as f:u=np.array([float(r['u_mw_sim']) for r in csv.DictReader(f)])
    assert len(u)==48
    plans=[(1.45,'CG'),(1.45,'TWNUJABI')]+[(x,'CGABJ') for x in (.3625,.725,1.0875)]
    out=Path(f'panel_{k:02}.jsonl')
    already=set()
    if out.exists():
        already={tuple(r[i] for i in ['seed','profile','arm','setup']) for r in map(json.loads,out.open(encoding='utf8'))}
    with out.open('a',encoding='utf8') as f:
        t0=time.time();count=0
        for fee,arms in plans:
            book=-1
            for block,index in data()[k::n]:
                if block!=book:book=block;suite=suite_maker(R,block)
                ep=copy.deepcopy(suite[index])
                for p in ('SH' if u is not None else 'S'):
                    if p=='H' and u is None: raise FileNotFoundError('This mode requires private inputs in a separate local working copy')
                    if p=='H':ep.load_schedule_mw=np.pad(u,(0,len(ep.load_schedule_mw)-48),mode='edge')
                    for kind in arms:
                        if (ep.seed,p,kind,fee) in already:continue
                        if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime(2026,12,15,0,20,tzinfo=datetime.timezone.utc):return
                        setup(R,fee)
                        cls.solve=restricted if kind=='J' else full
                        trace=[];gg.update(kind=kind,trace=trace,fee=fee)
                        task=dict(ep=ep,budget_max=16.,method='Static-RH-MILP' if kind in 'CAB' else 'Init-Terminal-Cost',pred_cfg=R.pred,coord_spec={'init_params':R.pars},ablation={'enable_derating':kind not in 'NJ','enable_grouping':kind!='U','recon_mode':'linear_interp' if kind=='I' else 'motif'})
                        R.stat=np.zeros(5,dtype=int)
                        z=gg['_rollout_worker'](task)['metrics']
                        assert z['budget_ledger_abs_err']<1e-6 and len(trace)==48
                        assert abs(sum(x[6] for x in trace)-z['econ_cost'])<.001
                        if kind=='J':assert sum(z[x] for x in ('rh_l1','rh_l3','lp_l3','derate_batches','sen_cal'))==0
                        if kind=='U':assert z['grouped_outage_starts']==0
                        if kind=='N':assert z['derate_batches']==0
                        rec=dict(profile=p,block=block,index=index,seed=ep.seed,scenario=ep.scenario_type,arm=kind,setup=fee,**z,status=R.stat.tolist(),trace=trace)
                        f.write(output_json(rec)+'\n');f.flush()
                        count+=1
                        if count<4 or count%20==0:print(datetime.datetime.now(),count,ep.seed,p,kind,time.time()-t0,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:work(int(sys.argv[1]),int(sys.argv[2]))
    else:
        n=5
        fp=Path('panel_lock.json')
        sig={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('run_panel.py'),*Path('.').glob('profile.csv'),Path('replay.py'),*Path('.').glob('c5_v004*.py'),*Path('.').glob('*_frozen.json')]}
        if not fp.exists():fp.write_text(json.dumps(sig,indent=2),'utf8')
        assert sig==json.loads(fp.read_text('utf8'))
        jobs=[]
        for k in range(n):
            with open(f'panel_{k:02}.log','a',encoding='utf8') as f:
                jobs.append(subprocess.Popen([sys.executable,'-B','-u','-X','utf8','run_panel.py',str(k),str(n)],stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
        codes=[j.wait() for j in jobs];assert not any(codes),codes
        print('finished')
