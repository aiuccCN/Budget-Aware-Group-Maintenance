"""Verify one 48-period synthetic cycle, using query responses or the author's project."""
from __future__ import annotations
import ast, csv, gzip, hashlib, json, math, os, sys, time, types, warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Any

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp as scipy_milp

HERE = Path(__file__).resolve().parent
CATALOG = json.loads((HERE/'fingerprints.json').read_text('utf8'))
CORE = HERE.parent/'engine_b'
DATA = HERE/'responses.json.gz'
CHECKS = HERE/'expected.csv'


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def verify(root, entries, label):
    for name, digest in entries.items():
        file = root/name
        require(file.is_file(), f'Missing {label}/{name}')
        require(hashlib.sha256(file.read_bytes()).hexdigest()==digest,f'Hash mismatch in {label}/{name}')


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def load_decision_code():
    """Load selected unchanged definitions, without importing the experimental upstream modules."""
    module = types.ModuleType('_checked_cycle')
    sys.modules[module.__name__] = module
    ns = vars(module)
    ns.update(np=np, math=math, dataclass=dataclass, Bounds=Bounds, LinearConstraint=LinearConstraint,
              time=time, warnings=warnings, Any=Any)
    keep = {
        'domain_and_physics': {'dispatch_price_mult'},
        'equipment_actions': None,
        'env_and_inheritance': {'MGDIP4DFilterV4','EpisodeSpecV4','generate_episode_suite_v4','ThermalMaintEnvV4'},
        'static_planner_milp': {'RollingPhysicalCVaRMILPV4','SimpleRuleCBMV4'},
        'metrics_and_baselines': {'build_rl_state_v4','PeriodicTBMV4','InitTerminalCostCoordinatorV4',
                                  '_init_worker_objects','_rollout_worker'},
    }
    for suffix, names in keep.items():
        file = CORE/('c5_v004_'+suffix+'.py')
        tree = ast.parse(file.read_text('utf-8-sig'))
        selected = []
        for node in tree.body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and (names is None or node.name in names):
                selected.append(node)
            if isinstance(node,(ast.AnnAssign,ast.Assign)):
                target = node.target if isinstance(node,ast.AnnAssign) else node.targets[0]
                if not isinstance(target,ast.Name):
                    continue
                if suffix=='metrics_and_baselines' and target.id not in {
                        'STATE_DIM_V4','LAMBDA_B_MAX','W_TERM_MAX','_W_OP','_W_TRACER','_W_MILP'}:
                    continue
                selected.append(node)
        body = ast.Module(body=selected,type_ignores=[])
        exec(compile(body,file.name,'exec'),ns)
    return module


def key(values):
    # Round only for query matching. Never round a model output or solver input.
    return hashlib.sha256(np.round(np.asarray(values,dtype='float64'),10).astype('<f8').tobytes()).hexdigest()


class Responses:
    """A single-cycle, state-keyed operator and diagnostic adapter. Unseen inputs fail."""
    def __init__(self, table, op=None, tracer=None):
        self.table, self.op, self.tracer = table, op, tracer
        self.used = {name:set() for name in table}

    def get(self, kind, ident, generate):
        if self.op is not None:
            value = generate()
            require(ident not in self.table[kind] or value==self.table[kind][ident], 'Ambiguous query key')
            self.table[kind][ident] = value
        require(ident in self.table[kind], f'Unrecorded {kind} query. Check the solver and numerical versions.')
        self.used[kind].add(ident)
        return self.table[kind][ident]

    def predict_steady_physical_and_jacobian(self,d_vec,u_eff_mw,d_hp_unk=0.,use_exact_eos=False):
        require(not use_exact_eos,'This replay does not supply tabulated thermodynamic data')
        def generate():
            z=self.op.predict_steady_physical_and_jacobian(d_vec,u_eff_mw,d_hp_unk)
            return [z['g_margins'].tolist(),z['dg_dd'].tolist(),float(z['g_min']),int(z['binding_idx'])]
        a,b,c,d=self.get('limits',key([*d_vec,u_eff_mw,d_hp_unk]),generate)
        return dict(g_margins=np.asarray(a),dg_dd=np.asarray(b),g_min=c,binding_idx=d)

    def evaluate_physical_operating_loss(self,d_vec,u_eff_mw,active_frac=1.,d_hp_unk=0.):
        return self.get('loss',key([*d_vec,u_eff_mw,active_frac,d_hp_unk]),
            lambda: float(self.op.evaluate_physical_operating_loss(d_vec,u_eff_mw,active_frac,d_hp_unk)))

    def synthesize_window_observations(self,**kw):
        # The RNG state identifies the independent synthetic monitoring window.
        rng_id = json.dumps(kw['rng'].bit_generator.state,sort_keys=True)
        state_id = key([*kw['d_true'],kw['u_mw'],kw['b_tr_k'],kw['d_hp_unk'],kw['noise_level'],kw['corrupt_mode']])
        return (state_id+rng_id, None if self.op is None else self.op.synthesize_window_observations(**kw))

    def analyze_window(self,window,**params):
        require(params['recon_mode']=='motif' and params['enable_local_isolation'] and params['enable_bias_gate'],
                'Only the original observation rule is covered')
        prior=params['d_prior']
        ident=hashlib.sha256((window[0]+key([] if prior is None else prior)).encode()).hexdigest()
        flags=('sensor_bias_detected','unknown_flagged','allow_rh_offline','allow_lp_offline')
        def generate():
            z=self.tracer.analyze_window(window[1],**params)
            return [z['d_obs'].tolist(),z['cov_obs'].tolist(),*[bool(z[k]) for k in flags]]
        d,p,*v=self.get('observations',ident,generate)
        return dict(d_obs=np.asarray(d),cov_obs=np.asarray(p),**dict(zip(flags,v)))


def run(module,solver,op,tracer):
    """Exercise the original adaptive coordinator, MILP, fallback, environment and ledger."""
    rows, status = [], []
    def checked_milp(*a,**kw):
        kw['options']['time_limit']=3.
        kw['options']['threads']=1
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*')
            z=scipy_milp(*a,**kw)
        status.append(int(z.status))
        return z
    solver.milp=checked_milp
    module._W_OP, module._W_TRACER = op,tracer
    module._W_MILP = module.RollingPhysicalCVaRMILPV4(op)
    ep=next(e for e in module.generate_episode_suite_v4('test_v004_fresh') if e.seed==71030)
    env=module.ThermalMaintEnvV4
    original=env.step
    def record(self,action):
        result=original(self,action)
        z=result[1]
        require(not z['budget_overrun_attempted'],'A budget overrun was attempted')
        row=dict(step=z['step'],mode=z['mode'],rh_started=z['exec_rh_level'],lp_started=z['exec_lp_level'],
                 derate_idx=z['exec_derate_idx'],budget_rem=z['budget_rem_after'])
        for k in ['u_eff_mw','active_hours','econ_step_cost','direct_cost','downtime_cost','op_degrad_cost',
                  'derate_cost','interlock_cost']:
            row[k]=z[k]
        for j,x in enumerate(z['d_after'],1):
            row['d_after_'+str(j)]=x
        rows.append(row)
        return result
    env.step=record
    try:
        out=module._rollout_worker(dict(ep=ep,budget_max=16.,method='Init-Terminal-Cost',
            pred_cfg=read(CORE/'predictor_4d_frozen.json'),
            coord_spec={'init_params':read(CORE/'init_terminal_cost_frozen.json')['params']},
            ablation={'enable_derating':True}))['metrics']
    finally:
        env.step=original
    require(len(rows)==48 and out['budget_ledger_abs_err']<1e-8, 'Cycle or budget check failed')
    require(status.count(0)==42 and status.count(2)==4 and len(status)==46, 'Solver statuses differ')
    return rows,out


def compare(rows,out):
    # Expected costs and actions are parsed only after all decisions have been taken.
    with CHECKS.open('r',encoding='utf-8-sig',newline='') as f:
        expected=list(csv.DictReader(f))
    require(len(expected)==len(rows)==48,'Incomplete reference')
    for i,(got,want) in enumerate(zip(rows,expected)):
        require(set(got)==set(want),'Unexpected ledger fields')
        for k,x in got.items():
            ok=(x==want[k] if k=='mode' else math.isclose(float(x),float(want[k]),rel_tol=0.,abs_tol=1e-8))
            require(ok,f'Mismatch at period {i}, field {k}')
    require(abs(out['econ_cost']-75.59132639520462)<1e-8,'Total cost differs')
    print(f"PASS 71030 | {len(rows)} periods | cycle cost {out['econ_cost']:.8f} | closing balance {out['budget_rem_end']:.2f}")
    print(f"Planned outage {out['planned_outage_hours']:.0f} h | standby {out['forced_standby_hours']:.0f} h | 42 optimal and 4 infeasible solves")


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots',type=Path,help='Local map for a complete author-side rerun')
    parser.add_argument('--engine',type=Path,help='Directory with the checked engine files')
    parser.add_argument('--audit-responses',action='store_true',help='With --roots, check the reference query tables in memory')
    args=parser.parse_args()
    global CORE
    if args.audit_responses and not args.roots:
        parser.error('--audit-responses requires --roots')
    if args.engine:
        CORE=args.engine.resolve()
    verify(CORE,CATALOG['engine'],'engine')
    verify(HERE,CATALOG['checks'],'reference')
    if args.roots:
        sys.path.insert(0,str(HERE))
        from project import load_project
        if args.roots==Path('-'):
            data,base=json.load(sys.stdin),Path.cwd()
        else:
            data,base=read(args.roots),args.roots.resolve().parent
        roots={k:(base/v).resolve() for k,v in data.items()}
        module,solver=load_project(CORE,CATALOG,roots,verify)
        op,tracer,_=module._init_worker_objects()
        print('Full author rerun with the checked local operator and tracer')
        if args.audit_responses:
            adapter=Responses(dict(limits={},loss={},observations={}),op,tracer)
            rows,out=run(module,solver,adapter,adapter)
            reference=json.loads(gzip.decompress(DATA.read_bytes()))
            require(adapter.table==reference, 'Generated query responses differ from the recorded values')
            print('All query responses regenerated by the local operator and tracer match exactly.')
        else:
            rows,out=run(module,solver,op,tracer)
    else:
        module=load_decision_code()
        adapter=Responses(json.loads(gzip.decompress(DATA.read_bytes())))
        rows,out=run(module,module,adapter,adapter)
        require(all(len(adapter.used[k])==len(v) for k,v in adapter.table.items()),'Unused entries in query tables')
        print('Decision replay using recorded synthetic query responses')
        print({k:len(v) for k,v in adapter.used.items()})
    compare(rows,out)


if __name__=='__main__':
    main()
