"""Replay a specified work requirement on coupled history 003. No tuning or retraining.

Launch with python -B -X utf8 run_event14.py. The sibling engine_b folder supplies
the unmodified v004 modules, frozen JSON settings and replay.py. Upstream
thermal and monitoring files are the same as those of the main experiment.
The event adds exactly one period-18 constraint to the first decision.
It does not modify the failure process, latent degradation or repairs.
"""
from pathlib import Path
import os,sys,csv,json,hashlib,copy
root=Path(__file__).resolve().parent
lib=root.parent/'engine_b'
if not (lib/'replay.py').exists(): lib=root
sys.dont_write_bytecode=True
sys.path.insert(0,str(lib))
os.chdir(lib)
import replay as R
import numpy as np
os.chdir(root)
m=R.m
ep=next(e for e in R.generate_episode_suite_v4('test_v004_fresh') if e.episode_id=='test_v004_fresh_coupled_003')
assert ep.seed==71030
S=18
oldsolve=m.RollingPhysicalCVaRMILPV4.solve
oldstep=m.ThermalMaintEnvV4.step
oldmilp=R.planner.milp

def sha(ep):
 return {key:hashlib.sha256(a.tobytes()).hexdigest() for key,a in vars(ep).items() if isinstance(a,np.ndarray)}
source=sha(ep)
def write(name,rows):
 with (root/name).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader()
  w.writerows(rows)

def run(policy,event):
 current={};trace=[];plans=[];drifts=[];last_obs={};obs_count=0
 cls=m.MGDIP4DFilterV4
 original_update=cls.update_with_observation
 original_prop=cls.propagate_after_step
 def update(flt,d_obs,cov_obs,u_now_mw):
  nonlocal obs_count
  assert not last_obs
  if trace:assert trace[-1]['active_hours']>0 and not trace[-1]['hardware_trip']
  obs_count+=1
  last_obs.update(x=d_obs.copy(),var=np.maximum(np.diag(cov_obs),4e-4),u=float(u_now_mw),md=flt.drift.copy(),vd=flt.P[:,1,1].copy())
  return original_update(flt,d_obs,cov_obs,u_now_mw)
 def prop(flt,completed_rh_level,completed_lp_level,active_hours,u_eff_mw):
  prev=trace[-1]
  t=prev['step']
  assert bool(last_obs)==(t==0 or (trace[-2]['active_hours']>0 and not trace[-2]['hardware_trip']))
  prev['obs_load']=last_obs.get('u','')
  md=flt.drift.copy()
  vd=flt.P[:,1,1].copy()
  lp=flt.level.copy()
  vp=flt.P.copy()
  ans=original_prop(flt,completed_rh_level,completed_lp_level,active_hours,u_eff_mw)
  for k,lab in enumerate(('RH heat transfer','RH flow resistance','LP flow capacity','LP isentropic efficiency')):
   assert abs(lp[k]-prev['estimate_'+str(1+k)])<1e-10
   drifts.append(dict(history=ep.episode_id,seed=ep.seed,policy=policy,budget=16,period=t,
      updated=int(bool(last_obs)),observation_number=obs_count,coordinate=k+1,parameter=lab,
      observation=last_obs['x'][k] if last_obs else '',observation_var=last_obs['var'][k] if last_obs else '',
      prior_drift=last_obs.get('md',md)[k],prior_drift_var=last_obs.get('vd',vd)[k],
      drift=md[k],drift_var=vd[k],variance_reduction=last_obs.get('vd',vd)[k]-vd[k],
      level=lp[k],level_var=vp[k,0,0],level_drift_cov=vp[k,0,1],end_drift=flt.drift[k],
      end_drift_var=flt.P[k,1,1],mode=prev['mode'],hours=active_hours,rh_started=prev['rh_started'],lp_started=prev['lp_started'],
      rh_completed=completed_rh_level,lp_completed=completed_lp_level))
  last_obs.clear()
  return ans
 cls.update_with_observation=update
 cls.propagate_after_step=prop
 def milp(*args,**kw):
  s=current['step']
  # At issue of the exogenous work order, set only the listed h=0 job bounds.
  # Job indices 1 and 3 denote RH and LP cleaning, respectively.
  if event!='none' and s==S:
   bounds=kw['bounds']
   assert bounds.ub[1]==1
   bounds.lb[1]=1
   if event=='RH_only':
    bounds.ub[3]=bounds.ub[4]=0
   elif event=='RH_LP':
    assert bounds.ub[3]==1
    bounds.lb[3]=1
   else: assert event=='RH_required'
  res=oldmilp(*args,**kw)
  current['milp_status']=int(res.status)
  if res.success and res.x is not None:
   H=(len(res.x)-4)//22
   assert 22*H+4==len(res.x)
   for h in range(H):
    x=res.x[h*18:h*18+9]>.5
    j=' + '.join(t for t,v in zip(['RH soot','RH clean','RH overhaul','LP clean','LP overhaul'],x[:5]) if v)
    if not j: j='carry' if x[6] else 'operate'
    plans.append(dict(policy=policy,event=event,review=s,step=s+h,delay_periods=h,
       plan=j,derating=int(x[7])+2*int(x[8]),outage=int(x[6]),start=int(x[5]),objective=float(res.fun)))
  return res
 def solve(self,**kw):
  current.clear()
  s=48-kw['env_state']['remaining_steps']
  wt=kw['w_term'] if kw['w_term'] is not None else [10,10,11,12]
  current.update(step=s,policy=policy,event=event,milp_status=-1,balance_before=float(kw['budget_rem']),
      lambda_B=float(kw['lambda_B']),w_term_mean=float(np.mean(wt)),rh_permitted=bool(kw['c4_info']['allow_rh_offline']),
      lp_permitted=bool(kw['c4_info']['allow_lp_offline']),unknown=bool(kw['c4_info']['unknown_flagged']))
  current.update({'estimate_'+str(i+1):float(v) for i,v in enumerate(kw['d_now'])})
  current.update({'sd_'+str(i+1):float(v)**.5 for i,v in enumerate(kw['var_now'])})
  ans=oldsolve(self,**kw)
  current['solver']=ans['solver_status']
  if event!='none' and s==S:
   assert ans['solver_status']=='milp_nonlinear_verified' and ans['rh_level']==2,ans
   if event=='RH_only': assert ans['lp_level']==0
   if event=='RH_LP': assert ans['lp_level']==2
  return ans
 def step(self,a):
  obs,info,done=oldstep(self,a)
  assert info['step']==current['step']
  assert not info['budget_overrun_attempted']
  assert not (info['exec_rh_level']==1 and info['exec_lp_level']>=2)
  mode=info['mode']
  row=dict(current,mode=mode,derate_idx=int(info['exec_derate_idx']),binding=str(info['binding_constraint']),
      budget_rem=float(info['budget_rem_after']),rh_started=int(info['exec_rh_level']),lp_started=int(info['exec_lp_level']),
      rh_completed=int(info['completed_rh_level']),lp_completed=int(info['completed_lp_level']),in_planned_outage=mode.startswith('planned_outage'),
      forced_standby=bool(info.get('forced_standby',False)),proactive_shutdown=mode=='protection_interlock_trip',
      hardware_trip=mode in ('hardware_interlock_trip','in_service_end_interlock'))
  for key in ('u_cmd_mw','u_eff_mw','g_min','direct_cost','econ_step_cost','active_hours','downtime_cost','op_degrad_cost','derate_cost','interlock_cost'):
   row[key]=float(info[key])
  row['cumulative_cost']=sum(x['econ_step_cost'] for x in trace)+row['econ_step_cost']
  for key in ['d_before','d_after','eta_realized']:
   row.update({key+'_'+str(i+1):float(v) for i,v in enumerate(info[key])})
  trace.append(row)
  return obs,info,done
 m.RollingPhysicalCVaRMILPV4.solve=solve
 m.ThermalMaintEnvV4.step=step
 R.planner.milp=milp
 e=copy.deepcopy(ep)
 try: z=R.run((e,16.,policy))
 finally:
  m.RollingPhysicalCVaRMILPV4.solve=oldsolve
  m.ThermalMaintEnvV4.step=oldstep
  R.planner.milp=oldmilp
  cls.update_with_observation=original_update
  cls.propagate_after_step=original_prop
 assert len(drifts)==192
 if event=='none' and policy=='full':
  write('FigFilter.csv',drifts)
  write('TableFilter.csv',[dict(coordinate=i+1,parameter=drifts[i]['parameter'],initial_drift_mean=R.pred['drift_prior_4d'][i],initial_drift_var=4e-5,persistence=R.pred['phi_4d'][i],level_innovation_var=R.pred['q_lvl_4d'][i],drift_innovation_var=R.pred['q_drf_4d'][i]) for i in range(4)])
 assert sha(e)==source and sha(ep)==source
 assert len(trace)==48 and z['budget_ledger_abs_err']<1e-7 and z['status_1']==0
 assert abs(trace[-1]['cumulative_cost']-z['econ_cost'])<1.e-7
 assert abs(z['econ_cost']-sum(z[c] for c in ('direct_cost','downtime_cost','op_degrad_cost','derate_cost','interlock_cost')))<1e-7
 return trace,plans,dict(policy=policy,event=event,seed=ep.seed,shock_period='' if event=='none' else S,
       hours=z['forced_standby_hours']+z['planned_outage_hours'],
       **{k:z[k] for k in ['econ_cost','budget_rem_end','direct_cost','planned_outage_hours','forced_standby_hours',
         'downtime_cost','op_degrad_cost','derate_cost','interlock_cost','phys_viol_steps','hardware_interlock_trips','status_0','status_1','status_2']})

def same(a,b):
 return all({k:v for k,v in x.items() if k!='event'}=={k:v for k,v in y.items() if k!='event'} for x,y in zip(a,b)) and len(a)==len(b)

def main():
 tt=[];pp=[];ss=[]
 for p in ('full','zero'):
  base=None
  for event in ('none','RH_required','RH_only','RH_LP'):
   t,u,z=run(p,event)
   print(p,event,'cost',z['econ_cost'],'hours',z['hours'],[(r['step'],r['rh_started'],r['lp_started'],round(r['budget_rem'],2)) for r in t if r['lp_started'] or r['rh_started']],flush=True)
   if event=='none':
    base=(t,u,z)
    print('At reviews 16-19, provisional jobs',[(r['review'],r['step'],r['plan']) for r in u if 16<=r['review']<=19 and r['start']],flush=True)
   t0,u0,z0=base
   assert same(t0[:S],t[:S])
   assert same([r for r in u0 if r['review']<S],[r for r in u if r['review']<S])
   for key in ['estimate_1','estimate_2','estimate_3','estimate_4','sd_1','sd_2','sd_3','sd_4','balance_before','u_cmd_mw']:
    assert t0[S][key]==t[S][key]
   z['delta_cost']=z['econ_cost']-z0['econ_cost']
   z['delta_hours']=z['hours']-z0['hours']
   tt+=t;pp+=u;ss.append(z)
   write('event_trace.csv',tt)
   write('event_plans.csv',pp)
   write('event_summary.csv',ss)
 (root/'event_checks.json').write_text(json.dumps(dict(seed=ep.seed,id=ep.episode_id,model='V14b',
  common_history='Identical through period 17 and common estimates at review 18',rng_arrays_sha256=source),indent=2),encoding='utf-8')
if __name__=='__main__': main()
