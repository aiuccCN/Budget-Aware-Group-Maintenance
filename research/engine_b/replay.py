"""Factorial replay, using the original project modules and frozen coefficients.
Place the five c5_v004 modules, guard_c5_v004 and the two frozen JSON files beside this script.
The original upstream operator and tracer assets must be accessible to guard_c5_v004.
"""
import os,sys,time,json,csv,concurrent.futures as cf
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import c5_v004_metrics_and_baselines as m
import c5_v004_static_planner_milp as planner
from c5_v004_env_and_inheritance import generate_episode_suite_v4
import numpy as np
m.torch.set_num_threads(1)
pred=json.loads(Path("predictor_4d_frozen.json").read_text(encoding='utf-8'))
pars=json.loads(Path("init_terminal_cost_frozen.json").read_text(encoding='utf-8'))['params']
original=m.InitTerminalCostCoordinatorV4.compute
rawmilp=planner.milp
def checked(*a,**kw):
    global stat
    kw['options']['time_limit']=3.0
    r=rawmilp(*a,**kw)
    stat[int(r.status)]+=1
    return r
planner.milp=checked
def run(x):
    global stat
    ep,b,policy=x
    stat=np.zeros(5,dtype=int)
    def get_weights(self,*args):
        lam,w=original(self,*args)
        if policy=='zero': return 0.,None
        if policy=='price': return lam,None
        if policy=='terminal': return 0.,w
        if policy=='base': return pars['lam_0'],w
        if policy=='full': return lam,w
        if policy=='no_derate': return lam,w
        if policy.startswith('const'): return float(policy[5:]),w
        raise KeyError(policy)
    m.InitTerminalCostCoordinatorV4.compute=get_weights
    sim=m._rollout_worker(dict(ep=ep,budget_max=b,method='Init-Terminal-Cost',pred_cfg=pred,coord_spec=dict(init_params=pars),ablation=dict(enable_derating=policy!='no_derate')))
    return dict(id=sim['episode_id'],stratum=sim['scenario_type'],policy=policy,**sim['metrics'],**{'status_'+str(i):n for i,n in enumerate(stat)})
if __name__=='__main__':
    episodes=generate_episode_suite_v4('test_v004_fresh')
    initial=[(e,b,p) for b in (16.,9.5,26.) for e in episodes for p in (['zero','full','price','terminal','base','no_derate'] if b==16 else ['zero','full'])]
    start=time.time()
    import subprocess
    size=10
    if len(sys.argv)==1:
        jobs=[]
        for k in range(size):
            with open(f'job{k}.log','w') as out:
                jobs.append(subprocess.Popen([sys.executable,'-B','-X','utf8','-u','replay.py',str(k)],stdout=out,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
        assert all(code==0 for code in [j.wait() for j in jobs])
        with open('factorial.csv','w',encoding='utf-8',newline='') as out:
            for k in range(size):
                with open(f'shard{k}.csv',encoding='utf-8',newline='') as inp:
                    if k:next(inp)
                    out.writelines(inp)
    else:
        k=int(sys.argv[1])
        with open(f'shard{k}.csv','w',newline='',encoding='utf-8') as f:
            for i,case in enumerate(initial[k::size],1):
                row=run(case)
                if i==1: w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader()
                w.writerow(row)
                f.flush()
                if i%5==0 or i==1: print(i,round(time.time()-start,1),row['id'],row['econ_cost'],flush=True)
