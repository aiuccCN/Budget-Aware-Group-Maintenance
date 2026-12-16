"""Check numerical routines on generated inputs without loading external records."""
from pathlib import Path
import sys
import importlib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / folder) for folder in
                ("training", "relations", "fit", "operator/c4", "basis_training/src")]

def main():
    import c4v011_fit as fit
    import c4v014_operator as op
    from c5_v004_equipment_actions import equipment_action_accounting as account
    from c34.scenarios import command_schedule
    for name in ("c34.c4_relations", "c34.c4_collocation", "c34.full_protocol",
                 "c34.service_protocol", "c4v011_confirm", "c4v011_condB2",
                 "c4v011_relations_151", "c5_v004_metrics_and_baselines",
                 "c5_v004_exp1_predictor_4d", "c5_v004_stage4_train_coordinators",
                 "c5_v004_stage4_train_ppo_clean", "step1_train_and_select_dev",
                 "step2_freeze_protocol_v014", "pack_native", "joint_coupled",
                 "threshold_optimizer"):
        importlib.import_module(name)
    grid = np.linspace(-1, 1, 31)
    design = np.column_stack([np.ones_like(grid), grid])
    truth = np.array([0.25, -0.75])
    coeff, report = fit.solve_soft_l1_irls(design, design @ truth, np.zeros(2))
    np.testing.assert_allclose(coeff, truth, rtol=0, atol=1e-8)
    masks = fit.blocked_row_roles(fit.T_151)
    np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(len(fit.T_151)))
    # Evaluate an interior point of each polynomial interval.
    for d in (0.08, 0.27, 0.43, 0.65, 0.80):
        delta = 1e-6
        approx = (op.trunk_1d_horner(d+delta)[0]-op.trunk_1d_horner(d-delta)[0])/(2*delta)
        np.testing.assert_allclose(approx, op.trunk_1d_horner(d)[1], rtol=1e-7, atol=1e-8)
    left, right, both = [account(i,j,0,0) for i,j in ((2,0),(0,2),(2,2))]
    if not both["is_grouped_outage"]:
        raise AssertionError("Two coincident offline jobs must share one outage")
    if both["outage_batches"] != max(left["outage_batches"], right["outage_batches"]):
        raise AssertionError("Incorrect duration for concurrent maintenance")
    if both["direct_cost"] >= left["direct_cost"] + right["direct_cost"]:
        raise AssertionError("Setup was counted twice")
    from c5_v004_env_and_inheritance import generate_episode_suite_v4
    first = generate_episode_suite_v4("stage3_small")
    second = generate_episode_suite_v4("stage3_small")
    if len(first) != 16 or len({ep.seed for ep in first}) != len(first):
        raise AssertionError("Incorrect set of simulation seeds")
    for a,b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a.load_schedule_mw, b.load_schedule_mw)
        np.testing.assert_array_equal(a.process_shocks, b.process_shocks)
        np.testing.assert_array_equal(a.repair_z_shocks, b.repair_z_shocks)
    if not command_schedule(7200., family="variable", seed=17):
        raise AssertionError("Missing synthetic command")
    print("PASS | imports, robust fit, disjoint masks, derivatives, grouped jobs, synthetic command, 16 repeatable episodes")

if __name__ == "__main__":
    main()
