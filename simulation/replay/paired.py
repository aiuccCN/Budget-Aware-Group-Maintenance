"""Replay matched current actions on a shared simulated prefix."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import hashlib, json, warnings, gzip, copy
import numpy as np
from scipy.optimize import milp as scipy_milp
import pandas as pd
from . import controller as engine

ROOT = Path(__file__).resolve().parents[1] / "data"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def key(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


class Responses:
    """A single-cycle, state-keyed operator and diagnostic adapter. Unseen inputs fail."""

    def __init__(self, table):
        self.table = table
        self.used = {name: set() for name in table}

    def get(self, kind, ident):
        require(
            ident in self.table[kind],
            f"Missing synthetic {kind} response. Check numerical versions and solver settings.",
        )
        self.used[kind].add(ident)
        return self.table[kind][ident]

    def predict_steady_physical_and_jacobian(
        self, d_vec, u_eff_mw, d_hp_unk=0.0, use_exact_eos=False
    ):
        require(not use_exact_eos, "An external property table is outside this replay")
        a, b, c, d = self.get("limits", key([*d_vec, u_eff_mw, d_hp_unk]))
        return dict(g_margins=np.asarray(a), dg_dd=np.asarray(b), g_min=c, binding_idx=d)

    def evaluate_physical_operating_loss(self, d_vec, u_eff_mw, active_frac=1.0, d_hp_unk=0.0):
        return self.get("loss", key([*d_vec, u_eff_mw, active_frac, d_hp_unk]))

    def synthesize_window_observations(self, **kw):
        rng_id = json.dumps(kw["rng"].bit_generator.state, sort_keys=True)
        return (
            key(
                [
                    *kw["d_true"],
                    kw["u_mw"],
                    kw["b_tr_k"],
                    kw["d_hp_unk"],
                    kw["noise_level"],
                    kw["corrupt_mode"],
                ]
            )
            + rng_id
        )

    def analyze_window(self, window, **params):
        require(
            params["recon_mode"] == "motif"
            and params["enable_local_isolation"]
            and params["enable_bias_gate"],
            "Observation rule changed",
        )
        prior = params["d_prior"]
        ident = hashlib.sha256((window + key([] if prior is None else prior)).encode()).hexdigest()
        flags = ("sensor_bias_detected", "unknown_flagged", "allow_rh_offline", "allow_lp_offline")
        d, p, *v = self.get("observations", ident)
        return dict(d_obs=np.asarray(d), cov_obs=np.asarray(p), **dict(zip(flags, v)))


EPS = 1.0e-7
STANDBY = (
    "protection_interlock_trip",
    "forced_standby_continue",
    "hardware_interlock_trip",
    "hardware_standby_continue",
)
ACTIVE = ("in_service", "in_service_end_interlock")
OFF = ("planned_outage_start", "planned_outage_continue")
COLS = "t mode rh lp sensor ledger_after period_cost lp_completed rh_completed online_margin raw_physical_flag planner_balance next_window active_h effective_mw lp_recovery3 lp_recovery4 penalty".split()


def simulate(ep, mode, ctx):
    np, m, planner, pred, params, rules = ctx
    from scipy.optimize import Bounds

    rawmilp = planner.milp
    rawsolve = m.RollingPhysicalCVaRMILPV4.solve
    rawcompute = m.InitTerminalCostCoordinatorV4.compute
    rawpredict = m.MGDIP4DFilterV4.predict_multi_step
    rawstep = m.ThermalMaintEnvV4.step

    def optimize(*a, **kw):
        nonlocal last_model
        assert not a
        kw["options"] = dict(kw["options"], time_limit=3.0)
        res = rawmilp(**kw)
        statuses[int(res.status)] += 1
        last_model = kw
        return res

    def alternate(model, now_joint):
        # Never relax any bounds. Fix opposite first action in the same
        # optimization problem, retaining all other first-period obligations.

        assert model is not None
        bounds = model["bounds"]
        lo, hi = bounds.lb.copy(), bounds.ub.copy()
        want = np.array([0, int(not now_joint), 0, 1, 0], float)
        if (want < lo[:5] - 1.0e-10).any() or (want > hi[:5] + 1.0e-10).any():
            return -1
        lo[:5] = hi[:5] = want
        alt = rawmilp(**dict(model, bounds=Bounds(lo, hi), options=dict(model["options"])))
        if alt.status == 0:
            assert alt.success and alt.x is not None and np.max(np.abs(alt.x[:5] - want)) <= 1.0e-6
        return int(alt.status)

    def compute(obj, d_hat, budget_rem, rem_steps):
        nonlocal coordinator_budget
        coordinator_budget = effective_budget(budget_rem, 48 - rem_steps)
        if mode == "fixed":
            return 0.0, None
        return rawcompute(obj, d_hat, coordinator_budget, rem_steps)

    def effective_budget(bal, t):
        if arm == "L" and trigger is not None and t > trigger["s"]:
            assert bal >= 4.2 - EPS
            return max(0.0, float(bal) - 4.2)
        return float(bal)

    def predict(obj, *a, **kw):
        nonlocal flt
        flt = obj
        return rawpredict(obj, *a, **kw)

    def get_decision(kw, solver, action, t, b):
        # Copy filter to compute the optional diagnostic rule from the
        # published horizon. No observed recovery or future state is read.

        assert np.allclose(flt.level, kw["d_now"])
        n = 46 - t
        f = copy.deepcopy(flt)
        d = [float(v) for v in kw["d_now"]]
        u = float(max(kw["u_plan_mw"][: min(5, 48 - t)]))
        f.propagate_after_step(0, 2, 0.0, u)
        projected = rawpredict(f, np.full(n, u), horizon_H=n)[0]
        margins = solver.op.predict_steady_physical_and_jacobian(projected[-1], u, d_hp_unk=0.0)[
            "g_margins"
        ]
        er, el = float(min(margins[:3])), float(min(margins[3:6]))
        dec = dict(
            s=t,
            N=n,
            B=b,
            d1=d[0],
            d2=d[1],
            d3=d[2],
            d4=d[3],
            RH=max(d[:2]),
            peak=u,
            endRH=er,
            endLP=el,
            M=er - el,
            Natural=int(action["rh_level"] == 0),
            sensor=int(action["a_sen"]),
        )
        for name in ["Time", "Reheater", "Difference"]:
            rule = rules[name]
            dec[name] = int(rule["sign"] * dec[rule["var"]] <= rule["cut"])
        dec["Both"] = dec["Time"] * dec["Reheater"]
        return dec

    def solve(solver, **kw):
        nonlocal trigger, last_model
        t = 48 - int(kw["env_state"]["remaining_steps"])
        assert t == len(events)
        kw["budget_rem"] = effective_budget(kw["budget_rem"], t)
        assert abs(kw["budget_rem"] - coordinator_budget) < EPS
        plan_budget.append(kw["budget_rem"])
        # Saved first actions avoid repeated solves on the identical prefix.
        # All state estimates and forecasts are recalculated and checked.

        h = hashlib.sha256()
        for k in (
            "d_now",
            "var_now",
            "d_f",
            "var_f",
            "u_plan_mw",
            "budget_rem",
            "lambda_B",
            "w_term",
        ):
            if kw[k] is not None:
                h.update(np.asarray(kw[k], dtype=float).tobytes())
        gates = kw["c4_info"]
        h.update(
            str(
                tuple(
                    bool(gates[k])
                    for k in (
                        "allow_lp_offline",
                        "allow_rh_offline",
                        "unknown_flagged",
                        "sensor_bias_detected",
                    )
                )
            ).encode()
        )
        h.update(repr(sorted(kw["env_state"].items())).encode())
        if arm != "natural" and t <= trigger["s"]:
            assert fingerprint[t] == h.digest()
            original = copy.deepcopy(orders[t])
            if t == trigger["s"]:
                assert original["lp_level"] == 2 and original["rh_level"] in (0, 2)
                original.update(rh_level=2 if arm == "G" else 0, solver_status="paired_first_action")
            return original
        last_model = None
        action = rawsolve(solver, **kw)
        if arm == "natural" and trigger is None:
            fingerprint.append(h.digest())
            orders.append(copy.deepcopy(action))
            if action["lp_level"] == 2 and action["rh_level"] in (0, 2):
                b = kw["budget_rem"] - 0.35 * int(action["a_sen"])
                joint = bool(action["rh_level"] == 2)
                outcome = "passed"
                status = None
                if mode == "fixed" and not joint:
                    outcome = "fixed_not_joint"
                elif not gates["allow_lp_offline"] or gates["unknown_flagged"]:
                    outcome = "lp_or_anomaly_gate"
                elif not (14.10 - 1.0e-8 <= b < 18.30 - 1.0e-8 and t <= 44):
                    outcome = "balance_or_time"
                elif not (gates["allow_rh_offline"] or max(kw["d_now"][:2]) >= 0.35):
                    outcome = "rh_gate"
                elif action.get("solver_status") != "milp_nonlinear_verified":
                    outcome = "not_verified_plan"
                else:
                    assert not action["interlock_trip"] and int(action["derate_idx"]) == 0
                    status = alternate(last_model, joint)
                    if status != 0:
                        outcome = "alternate_unavailable"
                screening.append(
                    dict(
                        t=t,
                        rh=int(action["rh_level"]),
                        N=46 - t,
                        B=b,
                        outcome=outcome,
                        alt_status=status,
                    )
                )
                if outcome == "passed":
                    trigger = get_decision(kw, solver, action, t, b)
        return action

    def step(env, action):
        obs, info, done = rawstep(env, action)
        t = int(info["step"])
        assert len(events) == t
        mode_name = info["mode"]
        online = mode_name in ACTIVE
        next_window = int(obs["window"] is not None) if obs is not None else -1
        if mode_name in STANDBY and not done:
            assert next_window == 0
        events.append(
            [
                t,
                mode_name,
                int(info["exec_rh_level"]),
                int(info["exec_lp_level"]),
                int(info["exec_sen"]),
                float(info["budget_rem_after"]),
                float(info["econ_step_cost"]),
                int(info["completed_lp_level"]),
                int(info["completed_rh_level"]),
                float(info["g_min"]) if online else None,
                int(info["physical_violated"]),
                plan_budget[t],
                next_window,
                float(info["active_hours"]),
                float(info["u_eff_mw"]),
                float(info["eta_realized"][2]),
                float(info["eta_realized"][3]),
                float(info["interlock_cost"]),
            ]
        )
        return obs, info, done

    last_model = None
    coordinator_budget = None
    trigger = None
    flt = None
    screening = []
    fingerprint = []
    orders = []
    result = {}
    try:
        m.RollingPhysicalCVaRMILPV4.solve = solve
        m.ThermalMaintEnvV4.step = step
        m.InitTerminalCostCoordinatorV4.compute = compute
        m.MGDIP4DFilterV4.predict_multi_step = predict
        planner.milp = optimize
        for arm in ("natural", "G", "D", "L"):
            if arm != "natural":
                if trigger is None:
                    break
                if (arm == "G" and trigger["Natural"] == 0) or (
                    arm == "D" and trigger["Natural"] == 1
                ):
                    continue
            events = []
            plan_budget = []
            statuses = Counter()
            data = m._rollout_worker(
                dict(
                    ep=ep,
                    budget_max=16.0,
                    method="Init-Terminal-Cost",
                    pred_cfg=pred,
                    coord_spec=dict(init_params=params),
                    ablation=dict(enable_derating=True),
                )
            )
            z = data["metrics"]
            s = trigger["s"] if trigger else -1
            label = arm if arm != "natural" else ("D" if trigger and trigger["Natural"] else "G")
            assert label not in result and ep.scenario_type == data["scenario_type"]
            assert len(plan_budget) == len(events) == 48
            online = [r for r in events if r[1] in ACTIVE]
            planned = [r for r in events if r[1] in OFF]
            standby = [r for r in events if r[1] in STANDBY]
            assert len(planned) + len(standby) + len(online) == 48
            assert (
                len(online) == z["in_service_steps"]
                and len(standby) == z["forced_standby_batches"]
                and len(planned) == z["planned_outage_batches"]
            )
            assert abs(sum(r[6] for r in events) - z["econ_cost"]) < EPS
            assert (
                abs(
                    sum(
                        z[a]
                        for a in (
                            "direct_cost",
                            "downtime_cost",
                            "op_degrad_cost",
                            "derate_cost",
                            "interlock_cost",
                        )
                    )
                    - z["econ_cost"]
                )
                < EPS
            )
            assert abs(z["direct_cost"] + z["budget_rem_end"] - 16.0) < EPS
            assert not z["budget_overrun_attempts"] and z["budget_ledger_abs_err"] < EPS
            exc = sum(r[9] < 0 for r in online)
            blocked = sum(r[1].startswith("hardware") for r in standby)
            assert exc == sum(r[10] for r in online) == z["phys_viol_steps"] - blocked
            assert bool(exc) == (z["min_g_in_service"] < 0)
            assert abs(min(r[9] for r in online) - z["min_g_in_service"]) < EPS
            err = max(
                abs(
                    r[11] - (events[t - 1][5] if t else 16.0) + (4.2 if arm == "L" and t > s else 0.0)
                )
                for t, r in enumerate(events)
            )
            assert err < EPS
            z.update(
                trigger=s,
                stratum=ep.scenario_type,
                online_exc=exc,
                blocked_starts=blocked,
                planner_budget_error=err,
                later_lp_completed=sum(r[7] == 2 for r in events[s + 2 :]) if trigger else -1,
                later_rh_starts=sum(r[2] >= 2 for r in events[s + 2 :]) if trigger else -1,
                locked_calls=47 - s if label == "L" else 0,
                hours=72 * (len(planned) + len(standby)),
                net=z["econ_cost"] - z["interlock_cost"],
                **{"status_" + str(i): statuses[i] for i in range(5)},
            )
            result[label] = dict(metrics=z, trace=events)
            if trigger:
                assert events[s][2:4] == ([2, 2] if label == "G" else [0, 2])
                assert (
                    events[s + 1][7] == 2
                    and events[s][1] == "planned_outage_start"
                    and events[s + 1][1] == "planned_outage_continue"
                )
                assert abs(events[s][5] - trigger["B"] + (11.25 if label == "G" else 7.05)) < EPS
                assert abs(events[s + 2][11] - trigger["B"] + (7.05 if label == "D" else 11.25)) < EPS
        if trigger:
            s = trigger["s"]
            j, d, l = (result[k]["trace"] for k in "GDL")
            assert j[:s] == d[:s] == l[:s]
            assert j[s + 1][15:17] == d[s + 1][15:17] == l[s + 1][15:17]
            assert all(a[:11] + a[12:] == b[:11] + b[12:] for a, b in zip(d[: s + 2], l[: s + 2]))
            assert min(r[5] for r in l[s:]) >= 4.20 - EPS
    finally:
        m.RollingPhysicalCVaRMILPV4.solve = rawsolve
        m.ThermalMaintEnvV4.step = rawstep
        m.InitTerminalCostCoordinatorV4.compute = rawcompute
        m.MGDIP4DFilterV4.predict_multi_step = rawpredict
        planner.milp = rawmilp
    result["decision"] = trigger
    result["screen"] = screening
    return result


def solve(*a, **kw):
    kw["options"]["threads"] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads.*")
        return scipy_milp(*a, **kw)


def replicate():
    """Resolve the simulator and three first-action continuations, then read reference outcomes."""
    settings = json.loads((ROOT / "responses/settings.json").read_text("utf8"))
    episodes = engine.generate_episode_suite_v4(37170000)
    by_seed = {ep.seed: ep for ep in episodes}
    for seed in (37170038, 37171061, 37172363, 37173293, 37173603):
        cache = json.loads(gzip.decompress((ROOT / "responses" / f"{seed}.json.gz").read_bytes()))
        adapter = Responses(cache)
        engine._W_OP = engine._W_TRACER = adapter
        engine._W_MILP = engine.RollingPhysicalCVaRMILPV4(adapter)
        engine.milp = solve
        result = simulate(
            by_seed[seed],
            "adaptive",
            (np, engine, engine, settings["predictor"], settings["coordinator"], settings["rules"]),
        )
        require(all(adapter.used[k] == set(v) for k, v in cache.items()), "Response usage changed")
        yield seed, result


def run():
    require(__debug__, "Enable Python assertions")
    results = list(replicate())
    # The scheduler receives no stored choices, costs, or realized paths.
    decisions = pd.read_csv(
        ROOT / "validation/decision_records.csv", float_precision="round_trip"
    ).set_index("seed")
    periods = pd.read_csv(ROOT / "validation/executed_periods.csv.gz", float_precision="round_trip")
    print("Synthetic replay. J = joint, A = LP with funds, W = LP with funds withheld")
    for seed, result in results:
        for item, value in result["decision"].items():
            require(
                abs(decisions.loc[seed, item] - value) < 1.0e-8,
                f"{seed}: decision input {item} differs",
            )
        costs = []
        for code in "GDL":
            computed = pd.DataFrame(result[code]["trace"], columns=COLS)
            actual = periods[(periods.seed == seed) & (periods.arm == code)].sort_values("t")
            require(len(actual) == len(computed) == 48, "Missing periods")
            for k in COLS:
                if k == "mode":
                    require(list(computed[k]) == list(actual[k]), "Operating modes differ")
                else:
                    np.testing.assert_allclose(
                        computed[k].to_numpy(float),
                        actual[k].to_numpy(float),
                        rtol=0,
                        atol=1e-8,
                        equal_nan=True,
                        err_msg=f"{seed} {code} {k}",
                    )
            cost = float(result[code]["metrics"]["econ_cost"])
            require(abs(cost - actual.period_cost.sum()) < 1.0e-8, "Cycle cost differs")
            costs.append(cost)
        print(f"  {seed}   J {costs[0]:.5f}   A {costs[1]:.5f}   W {costs[2]:.5f}")
    print("Verified 5 simulated examples, 15 branches and 720 period records.")
