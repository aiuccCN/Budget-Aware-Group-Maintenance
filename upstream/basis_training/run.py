"""Fresh noiseless coupled run. Evaluation is gated by an explicit freeze file."""

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[1])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp

from pathlib import Path
import os,sys,json,time,gzip,hashlib,shutil,argparse,traceback
os.environ['PYTHONDONTWRITEBYTECODE']='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import scipy
import torch
import motif_core as mc
from dataclasses import replace
from coupled_readout import CoupledReadout,constants_from_native_parameters,OUTPUT_NAMES
from joint_coupled import OperatingReadout,JointProblem
from pack_native import ROOT as OUT,registry,source_scales,make_case,score_prediction
from threshold_optimizer import solve

def plain(x):
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    if hasattr(x,'tolist'):return x.tolist()
    return x
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(plain(x),f,ensure_ascii=False,indent=2,allow_nan=False)
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def setup(target=False):
    proto=read(OUT/'execution_protocol.json');plan=read(OUT/'data/registration.json')
    cfg=mc.TrainingConfig(**proto['training']);spec=mc.SplineSpec(**proto['spline'])
    if target:cfg=replace(cfg,device=proto.get('target_device','cpu'))
    pars=OUT/'data/native/pilot01/parameters.json';pd=read(pars)
    area=pd['resolved_known_original_parameters']['pipe_area_m2']
    native=CoupledReadout(OUT/'data/native/pilot01/original_eos_tables.json',constants_from_native_parameters(pars,resolved_pipe_area_m2=area),device=cfg.device)
    return proto,plan,cfg,spec,OperatingReadout(native),registry(plan)
def scale_cases(proto,plan):
    if not (OUT/'source_scales.json').exists():
        scale,details=source_scales(plan,proto['minimum_output_scale']);write(OUT/'source_scales.json',details)
    scale=np.asarray(read(OUT/'source_scales.json')['scale'])
    cases=[make_case(e,proto,scale)[0] for e in plan['cases'] if e['role']=='source']
    return scale,cases
def save_basis(problem,x,dest):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    net=problem.coefficients(mc._tensor(x,problem.device))[0].detach().cpu().numpy()
    shape,z,s,diag=mc.gram_svd(net,problem.spec.gram(),problem.spec)
    met,_,pred=problem.value(x,False)
    basis=mc.MotifBasis(problem.spec,shape,s,problem.scale.cpu().numpy(),problem.cases[0].latent_scale,
       problem.Ld0,problem.target_cref,tuple(c.case_id for c in problem.cases))
    mc._store_basis(dest,basis)
    np.savez_compressed(dest/'state.npz',parameters=x,theta=problem.readout.theta,coefficients=net,activation=z,**{'prediction_'+str(i):p for i,p in enumerate(pred)})
    write(dest/'decomposition.json',diag)
    write(dest/'model.json',dict(theta=problem.readout.theta,metrics=met,Ld0=problem.Ld0,integral_reference=problem.im_scale.cpu().numpy(),roles='AB only'))
    return basis
def source():
    proto,plan,cfg,spec,rd,splits=setup();scale,cases=scale_cases(proto,plan)
    splits.require(cases,'source');dest=OUT/'runs/source';dest.mkdir(parents=True,exist_ok=False)
    c=mc._initial_coefficients(cases,spec,cfg.initialization_ridge)
    shapes,z,_,_=mc.gram_svd(c,spec.gram(),spec);target_cref=max(float(np.mean(np.sum(abs(z),axis=1))),1e-12);shapes=shapes[:proto['candidate_capacity']];z=z[:,:len(shapes)]
    problem=JointProblem(cases,spec,rd,scale,cfg,capacity=len(shapes),alpha=proto['alpha'],window=proto['integral_window_s'],stride=proto['integral_stride_s'])
    problem.cref=max(float(np.mean(abs(z))),1e-12)
    problem.target_cref=target_cref
    x=np.r_[shapes.ravel(),mc.split_activation(z)];contractions=[]
    for i in range(cfg.initial_contractions+1):
        try:problem.establish(x);m,_,_=problem.value(x,False);break
        except (ValueError,RuntimeError) as ex:
            contractions.append({'attempt':i,'error':str(ex)})
            if i==cfg.initial_contractions:raise
            x[problem.offset:]*=.5
    write(dest/'initial.json',dict(metrics=m,contractions=contractions,Ld0=problem.Ld0,integral_reference=problem.im_scale.cpu().numpy(),theta=rd.theta,config=mc.asdict(cfg),source_ids=splits.source_ids,fit_counts=[len(c.fit_indices) for c in cases],physical_truth_used=False))
    np.savez_compressed(dest/'initial.npz',parameters=x,theta=rd.theta)
    print('SOURCE_INIT',m,'contractions',len(contractions),flush=True)
    value,grad,_=problem.value(x,True,False)
    direction=np.random.default_rng(20_261_102).normal(size=x.shape)
    direction[problem.offset:]=0
    direction/=np.linalg.norm(direction)
    eps=1e-6
    plus=problem.value(x+eps*direction,False,False)[0]['J']
    minus=problem.value(x-eps*direction,False,False)[0]['J']
    analytic=float(grad@direction);finite=(plus-minus)/(2*eps)
    relative=abs(analytic-finite)/max(abs(analytic),abs(finite),1e-8)
    write(dest/'gradient_check.json',dict(analytic=analytic,finite_difference=finite,relative_error=relative,passed=relative<1e-3))
    if relative>=1e-3:raise ValueError('Joint directional derivative check failed')
    inv,diag=problem.metric(x);np.savez_compressed(dest/'metric.npz',inverse=inv,diagonal=diag)
    snapshots={};accepted=0;attempted=0;refits=0
    with gzip.open(dest/'history.jsonl.gz','wt',encoding='utf8') as log:
        def journal(event):
            nonlocal accepted,attempted,refits
            log.write(json.dumps(event,ensure_ascii=False)+'\n');log.flush()
            if event['event']=='step':
                attempted=event['step'];accepted+=int(event['accepted'])
                if event['accepted']:
                    tr=next(t for t in event['trials'] if t['accepted'])
                    at=np.asarray(event['retained_before_x'])+tr['step_length']*np.asarray(event['search_direction']);at[problem.offset:]=np.maximum(at[problem.offset:],0)
                else:at=np.asarray(event['retained_before_x'])
            elif event['event']=='refit':refits+=1;at=problem.last_x.copy()
            else:return
            met=event.get('after',event.get('before'))
            for epsilon in proto['epsilon_candidates']:
                key=f'{epsilon:g}'
                if key not in snapshots and met['J']<=epsilon:
                    target=OUT/'snapshots'/('epsilon_'+key)
                    save_basis(problem,at,target)
                    snapshots[key]=dict(epsilon=epsilon,attempted_steps=attempted,accepted_steps=accepted,refit_calls=refits,J=met['J'],path=str(target))
                    write(target/'threshold.json',snapshots[key]);print('THRESHOLD',snapshots[key],flush=True)
            if event['event']=='step' and attempted%25==0:print('SOURCE_STEP',attempted,met['J'],'theta',rd.theta,flush=True)
        x,summary=solve(problem.optimize_value,x,epsilon=None,max_steps=cfg.source_steps,nonnegative_start=problem.offset,metric=inv,refit=problem.refit,refit_every=proto['relation_refit_every'],journal=journal)
    save_basis(problem,x,dest/'final')
    summary['snapshots']=snapshots;summary['unmet_epsilon']=[e for e in proto['epsilon_candidates'] if f'{e:g}' not in snapshots]
    write(dest/'completion.json',summary);print('SOURCE_DONE',summary['status'],summary['final'],flush=True)

def target_fit(basis,c,k,rd,cfg,dest,full=False,initial=None):
    if full:
        prob=mc._Problem([c],basis.spec,rd,basis.output_scale,cfg,full=True,jref=basis.jref,cref=basis.cref)
        fit=mc._optimize(prob,initial,dest,cfg.target_steps)
    else:
        prob=mc._target_problem(basis,c,k,rd,cfg,None)
        z=mc._initialize_activation(c,basis.spec,basis.shapes[:k],cfg.initialization_ridge)
        fit=mc._optimize(prob,mc.split_activation(z),dest,cfg.target_steps,slice(None))
    return fit,prob
def normalize_targets():
    proto,plan,cfg,spec,rd,splits=setup();scale,cases=scale_cases(proto,plan)
    initial=read(OUT/'runs/source/initial.json')
    coef=mc._initial_coefficients(cases,spec,cfg.initialization_ridge)
    _,z,_,_=mc.gram_svd(coef,spec.gram(),spec)
    refs=dict(jref=initial['Ld0'],cref=max(float(np.mean(np.sum(abs(z),axis=1))),1e-12),source='initial A/B event coefficients and feasible initial source Ld; fixed for every epsilon/K/control',C_D_read=False)
    changed=[]
    paths=list((OUT/'snapshots').glob('*/basis.json'))+list((OUT/'runs/source/final').glob('basis.json'))
    for path in paths:
        meta=read(path);changed.append(dict(path=str(path),old_jref=meta['jref'],old_cref=meta['cref']))
        meta['jref']=refs['jref'];meta['cref']=refs['cref'];path.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    write(OUT/'target_normalization.json',dict(**refs,corrected_metadata=changed,source_optimization_changed=False))
    print('FIXED_TARGET_NORMALIZATION',refs,flush=True)

def development():
    proto,plan,cfg,spec,rd,splits=setup(target=True)
    if (OUT/'runs/source/completion.json').exists():source_result=read(OUT/'runs/source/completion.json')
    else:
        snapshots={f'{e:g}':read(OUT/'snapshots'/f'epsilon_{e:g}'/'threshold.json') for e in proto['epsilon_candidates']}
        source_result=dict(snapshots=snapshots,source_calibration_running=True)
        write(OUT/'results'/f'development_start_{cfg.device}.json',dict(registered_thresholds_all_captured=True,source_calibration_running=True,source_trajectory_unaffected_by_C=True,time=time.strftime('%Y-%m-%dT%H:%M:%S')))
    if not (OUT/'target_normalization.json').exists():normalize_targets()
    records=[];means=[];snapshots=source_result['snapshots']
    for key,snapshot in snapshots.items():
        basepath=Path(snapshot['path']);basis=mc.load_basis(basepath);rd.theta=np.asarray(read(basepath/'model.json')['theta'])
        vals=[]
        for entry in plan['cases']:
            if entry['role']!='development':continue
            c,v,_=make_case(entry,proto,basis.output_scale)
            dest=OUT/'runs/epsilon_selection'/('epsilon_'+key)/c.case_id
            fit,_=target_fit(basis,c,basis.rank,rd,cfg,dest)
            value=v.score(c,fit.predictions[0],basis.output_scale) if fit.usable else None
            records.append(dict(epsilon=float(key),K=basis.rank,case_id=c.case_id,status=fit.status,NMSE=value));vals.append(value)
            print('EPS_C',key,c.case_id,value,flush=True)
        if all(v is not None for v in vals):means.append(dict(epsilon=float(key),mean=float(np.mean(vals)),source_path=str(basepath)))
    write(OUT/'results/epsilon_selection.json',dict(records=records,means=means,rule='minimum mean C NMSE using all source directions; tie larger epsilon'))
    if not means:raise ValueError('No epsilon reached and valid in all C cases')
    selected=min(means,key=lambda r:(r['mean'],-r['epsilon']));basepath=Path(selected['source_path']);basis=mc.load_basis(basepath);rd.theta=np.asarray(read(basepath/'model.json')['theta'])
    cpack=[make_case(e,proto,basis.output_scale) for e in plan['cases'] if e['role']=='development']
    frozen=mc.select_on_development(basis,[p[0] for p in cpack],[p[1] for p in cpack],splits,rd,OUT/'runs/dimension_selection',config=cfg)
    freeze=dict(status='frozen',time=time.strftime('%Y-%m-%dT%H:%M:%S'),protocol=proto,selected_epsilon=selected['epsilon'],selected_K=frozen.selected_k,rank=basis.rank,theta=rd.theta,source_path=str(basepath),source_ids=splits.source_ids,development_ids=splits.development_ids,evaluation_ids=splits.evaluation_ids,D_used_for_rules=False,source_sha256=hashlib.sha256((basepath/'state.npz').read_bytes()).hexdigest(),target_normalization=read(OUT/'target_normalization.json'),target_config=mc.asdict(cfg))
    freeze['basis_hashes']={name:hashlib.sha256((OUT/'runs/dimension_selection'/name).read_bytes()).hexdigest() for name in ['basis.npz','basis.json','freeze.json']}
    write(OUT/'freeze.json',freeze);print('FROZEN',freeze,flush=True)

def evaluate():
    freeze=read(OUT/'freeze.json');proto,plan,cfg,spec,rd,splits=setup(target=True)
    if freeze['protocol']!=proto:raise ValueError('Protocol changed after freeze')
    for name,expected in freeze['basis_hashes'].items():
        if hashlib.sha256((OUT/'runs/dimension_selection'/name).read_bytes()).hexdigest()!=expected:raise ValueError('Frozen basis changed: '+name)
    for name,expected in freeze.get('code_hashes',{}).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise ValueError('Frozen computational code changed: '+name)
    if mc.asdict(cfg)!=freeze['target_config']:raise ValueError('Target solver changed after freeze')
    if not (OUT/'evaluate.authorized').exists():raise PermissionError('Parent freeze review required before opening D')
    src=_sp.local('basis_evaluation')
    frozen=mc.load_frozen_selection(OUT/'runs/dimension_selection');rd.theta=np.asarray(freeze['theta'])
    rows=[]
    for e in plan['cases']:
        if e['role']!='evaluation':continue
        rel=Path('data/native/cases')/e['case_id']/'learning_monitoring.csv';target=OUT/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(src/rel,target)
        c,_,(truth,hold,gaps)=make_case(e,proto,frozen.basis.output_scale,permit_evaluation=True)
        fits=mc.reconstruct_evaluation(frozen,c,splits,rd,OUT/'runs/evaluation'/c.case_id)
        if frozen.selected_k<frozen.basis.rank:
            full=mc.FrozenSelection(frozen.basis,frozen.basis.rank,frozen.development_ids,cfg)
            fits['full_rank']=mc.reconstruct_evaluation(full,c,splits,rd,OUT/'runs/evaluation_full'/c.case_id,full_spline=False)['motif']
        else:fits['full_rank']=fits['motif']
        arrays={'time':c.time,'inputs':c.inputs,'baseline':c.baseline,'truth':truth,'fit_indices':c.fit_indices,'hold_indices':hold,'event_times':c.event_times}
        for arm,fit in fits.items():
            row=dict(case_id=c.case_id,arm=arm,status=fit.status,metrics=fit.metrics,completion=str(fit.directory/'completion.json'))
            if fit.usable:row.update(score_prediction(truth,fit.predictions[0],hold,frozen.basis.output_scale));arrays[arm]=fit.predictions[0]
            rows.append(row)
        (OUT/'curves').mkdir(exist_ok=True);np.savez_compressed(OUT/'curves'/f'{c.case_id}.npz',**arrays)
        write(OUT/'results'/f'{c.case_id}_scores.json',rows[-len(fits):]);print('D_FINISHED',c.case_id,rows[-len(fits):],flush=True)
    write(OUT/'results/evaluation_scores.json',rows)
    arms=sorted(set(r['arm'] for r in rows));expected=len(splits.evaluation_ids)
    coverage={a:dict(expected=expected,valid=sum(x['arm']==a and 'gap_NMSE' in x for x in rows),failed_cases=[x['case_id'] for x in rows if x['arm']==a and 'gap_NMSE' not in x]) for a in arms}
    means={a:(float(np.mean([x['gap_NMSE'] for x in rows if x['arm']==a])) if coverage[a]['valid']==expected else None) for a in arms}
    subset={a:(float(np.mean([x['gap_NMSE'] for x in rows if x['arm']==a and 'gap_NMSE' in x])) if coverage[a]['valid'] else None) for a in arms}
    result=dict(status='completed' if all(v['valid']==expected for v in coverage.values()) else 'completed_with_failures',freeze=freeze,evaluation=rows,mean_NMSE=means,coverage=coverage,successful_subset_mean_NMSE=subset,scope='fresh source and conditional fits; reused immutable native simulation trajectories; no measurement noise; coupled source joint refits only, no new crossbatch knowledge cycle')
    write(OUT/'result.json',result)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['check','source','development','evaluate']);args=ap.parse_args()
    start=time.time()
    try:
        if args.stage=='check':
            p,plan,cfg,spec,rd,s=setup();scale,c=scale_cases(p,plan);print('CHECK',len(c),sum(len(x.event_times) for x in c),scale,rd.upper,flush=True)
        else:globals()[args.stage]()
    except Exception:
        failure=dict(stage=args.stage,error=traceback.format_exc());write(OUT/'failures'/f'{args.stage}_{time.time_ns()}.json',failure);raise
    print('DONE',args.stage,time.time()-start,flush=True)
