"""Run paired full-cycle studies. One frozen seed block contains 4 x 5 histories."""
from pathlib import Path
import os,sys,datetime as dt,json,time,inspect,hashlib,copy,csv,subprocess,traceback
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[v]='1'
sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parent
RUN=BASE/'runs_b'
ENG=BASE/'engine_b'
sys.path.insert(0,str(ENG))
CN=dt.timezone(dt.timedelta(hours=8))
def now():return dt.datetime.now(CN)
def read(p):return json.loads(p.read_text('utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    files=sorted([*ENG.glob('*.py'),*ENG.glob('*.json'),*ENG.glob('*.npz'),*ENG.glob('*.csv'),BASE/'review/plan_b.md',BASE/'panel_b.py'])
    m={str(p.relative_to(BASE)):digest(p) for p in files}
    p=RUN/'lock.json'
    if not p.exists():
        assert not list(RUN.glob('*.jsonl'))
        p.write_text(json.dumps(dict(at=now().isoformat(),hashes=m),indent=2),'utf8')
    assert read(p)['hashes']==m

def jobs():
    # Within each 4-seed job all scenarios and both profiles are included.
    # Split jobs by code and condition. Requests are append-only across restarts.
    priority=[
        ('ref','G',1.45,16),('ref','C',1.45,16),('ref','F',1.45,16),
        ('ref','DEAB',1.45,16),('ref','NU',1.45,16),
        ('ref','IQ',1.45,16),('ref','J',1.45,16),
        ('ref','TW',1.45,16),('ref','V',1.45,16),
        *[('fees','G',f,16) for f in (.3625,.725,1.0875)],
        *[('fees','C',f,16) for f in (.3625,.725,1.0875)],
        *[('fees','DEAB',f,16) for f in (.3625,.725,1.0875)],
        *[('budgets','GCQ',1.45,b) for b in (9.5,26)],
        ('diagnostics','OXY',1.45,16)]
    chosen=[('fixed','K',1.45,16)]+[('fixed','K',f,16) for f in (.3625,.725,1.0875)]+[('fixed','K',1.45,b) for b in (9.5,26)]
    if (BASE/'tuned_b'/'selection.json').is_file():priority=chosen+priority
    for name,arms,fee,b in priority:
        for blk in range(12 if name!='diagnostics' else 4):
            for j in range(5):
                yield f'{name}_{arms}_{int(round(fee*10000)):05}_{int(b*10):03}_{blk:02}_{j}', (name,arms,fee,b,blk,j)

def check_key():
    p=BASE/'tuned_b'/'selection.json'
    sig=digest(p)
    target=RUN/'fixed_selection.sha256'
    try:
        with target.open('x') as t:t.write(sig)
    except FileExistsError:time.sleep(.02)
    assert target.read_text()==sig
    return read(p)['chosen']
class Process:
    def __init__(self):
        import run_panel as A, replay as R, numpy as np
        from transfer_policy import SteamTransfer
        import c5_v004_env_and_inheritance as env
        self.np=np;self.A=A;A.np=np;self.R=R;self.env=env;self.transfer=SteamTransfer
        self.attrs,self.cls,self.full,self.limited=A.prep(R)
        self.net={k:R.m.torch.from_numpy(v) for k,v in np.load(ENG/'frozen_coordinator.npz',allow_pickle=False).items()}
        self.u=np.array([float(r['u_mw_sim']) for r in csv.DictReader((ENG/'profile.csv').open(encoding='utf-8-sig'))])
        self.suites={}
        self.default_init=R.m.MGDIP4DFilterV4.__init__
        obs0=env.ThermalMaintEnvV4._current_observation
        def capture(ob):
            v=obs0(ob)
            if env.OBS_TIMING=='previous_service' and ob.s>0:
                assert (v['window'] is not None)==(self.prev_hours>1e-8 and not ob.in_protective_standby)
                if v['window'] is not None:assert abs(v['obs_load']-self.prev_load)<1e-9
            self.obs.append(None if v['window'] is None else round(float(v['obs_load']),8))
            return v
        advance0=env.ThermalMaintEnvV4._advance_clock
        def advance(ob,info):
            self.prev_hours=info['active_hours'];self.prev_load=info['u_eff_mw']
            self.ledger.append([round(float(info[q]),8) for q in ('direct_cost','interlock_cost','downtime_cost','derate_cost','op_degrad_cost')])
            return advance0(ob,info)
        env.ThermalMaintEnvV4._current_observation=capture
        env.ThermalMaintEnvV4._advance_clock=advance
    def suite(self,blk,diag=False):
        base=(32901000 if diag else 32131000)+10000*blk
        if base not in self.suites:
            f=self.R.generate_episode_suite_v4
            src=inspect.getsource(f);assert src.count('(70000,')==1
            ns=dict(f.__globals__)
            exec('from __future__ import annotations\n'+src.replace('(70000,',f'({base},'),ns)
            suite=ns[f.__name__]('test_v004_fresh')
            assert all(e.seed==base+7+31*i for i,e in enumerate(suite))
            self.suites[base]=suite
        return self.suites[base]
    def one(self,ep,p,kind,b,fee,blk,i,name):
        R=self.R;np=self.np;A=self.A
        if p=='H':ep.load_schedule_mw=np.pad(self.u,(0,len(ep.load_schedule_mw)-48),mode='edge')
        A.setup(R,fee)
        self.env.OBS_TIMING={'O':'original','Y':'original'}.get(kind,'previous_service')
        R.planner.ACTUAL_LOAD_STRESS=kind not in ('O','X')
        self.cls.solve=self.limited if kind=='J' else self.full
        cfg=check_key() if kind=='K' else dict(price=3.,terminal=[10.,10.,11.,12.])
        def weights(obj,*args):
            if kind in ('K','F'):return cfg['price'],np.array(cfg['terminal'])
            lam,w=R.original(obj,*args)
            if kind=='T':return 0.,w
            if kind=='W':return lam,None
            return lam,w
        R.m.InitTerminalCostCoordinatorV4.compute=weights
        def filter_init(obj,*a,**kw):
            self.default_init(obj,*a,**kw)
            if kind=='V':obj.enable_cov_jump=False
        R.m.MGDIP4DFilterV4.__init__=filter_init
        R.stat=np.zeros(5,dtype=int)
        is_tr=kind in ('D','E')
        self.obs=[];self.ledger=[];tr=[]
        self.attrs.update(kind='Transfer' if is_tr else kind,trace=tr,fee=fee)
        if is_tr:self.attrs['controller']=self.transfer(kind,ep.seed,fee)
        meth='Transfer' if is_tr else 'Static-RH-MILP' if kind in ('C','A','B') else 'MG-RCMD' if kind=='Q' else 'Init-Terminal-Cost'
        coord={'rl_state_dict':self.net} if kind=='Q' else {'init_params':R.pars}
        task=dict(ep=ep,budget_max=float(b),method=meth,pred_cfg=R.pred,coord_spec=coord,
                  ablation=dict(enable_derating=kind not in ('N','J'),enable_grouping=kind!='U',recon_mode='linear_interp' if kind=='I' else 'motif'))
        z=self.attrs['_rollout_worker'](task)['metrics']
        assert len(tr)==len(self.obs)==len(self.ledger)==48 and abs(sum(x[6] for x in tr)-z['econ_cost'])<.001
        assert z['budget_overrun_attempts']==0 and z['budget_ledger_abs_err']<1.e-6
        assert all(not (x[2]==1 and x[3]>=2) for x in tr),('online_offline',ep.seed)
        if kind=='U':assert z['grouped_outage_starts']==0
        if kind in ('N','J'):assert z['derate_batches']==0
        if kind=='J':assert not sum(z[x] for x in ('rh_l1','rh_l3','lp_l3','sen_cal'))
        return dict(study=name,profile=p,block=blk,index=i,seed=ep.seed,scenario=ep.scenario_type,arm=kind,setup=fee,**z,
                    status=R.stat.tolist(),trace=tr,observed_mw=self.obs,ledger=self.ledger)
    def run(self,key,params,smoke=False):
        name,arms,fee,b,blk,j=params
        dest=RUN/(key+'.jsonl');tmp=RUN/(key+'.tmp')
        assert not dest.exists()
        start=time.time()
        with tmp.open('w',encoding='utf8') as fp:
            for idx in ([j] if smoke else [j,j+30,j+75,j+105]):
                ep=self.suite(blk,name in ('diagnostics','smoke'))[idx]
                for p in ('SH' if not smoke else 'H'):
                    for kind in arms:
                        rec=self.one(copy.deepcopy(ep),p,kind,b,fee,blk,idx,name)
                        if smoke:print(kind,rec['econ_cost'],rec['proactive_shutdowns'],rec['status'],len([x for x in rec['observed_mw'] if x is None]),flush=True)
                        fp.write(self.A.output_json(rec)+'\n');fp.flush()
        tmp.replace(dest)
        print(now().isoformat(),key,round(time.time()-start,1),flush=True)

def worker(k):
    freeze();proc=Process();work=None
    try:
        while True:
            settings=read(RUN/'settings.json')
            if int(k)>=settings['workers'] or now()>=dt.datetime.fromisoformat(settings['stop']):break
            work=None
            done={p.stem for p in RUN.glob('*.jsonl')}
            for key,params in jobs():
                if key in done:continue
                lk=RUN/(key+'.lck')
                try:
                    with lk.open('x') as f:f.write(str(os.getpid()))
                except FileExistsError:continue
                if (RUN/(key+'.jsonl')).exists():
                    lk.unlink();continue
                work=key
                try:proc.run(key,params)
                finally:lk.unlink()
                break
            if work is None:break
    except Exception:
        print(now().isoformat(),'Failed chunk',work,flush=True);raise
    print(now().isoformat(),'worker finished',k,flush=True)

def launch(start,stop):
    freeze()
    steps=[]
    for k in range(start,stop):
        with (RUN/f'worker{k:02}.log').open('a',encoding='utf8') as f:
            steps.append(subprocess.Popen([sys.executable,'-X','utf8','-u','-B',str(BASE/'panel_b.py'),'worker',str(k)],stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)))
        print(now(),k,steps[-1].pid,flush=True);time.sleep(.5)
    codes=[x.wait() for x in steps]
    print('exit codes',codes,flush=True);assert not any(codes)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]))
    if sys.argv[1]=='start':launch(int(sys.argv[2]),int(sys.argv[3]))
    if sys.argv[1]=='smoke':Process().run('smoke_'+str(os.getpid()),('smoke',sys.argv[2],1.45,16,0,31),True)
