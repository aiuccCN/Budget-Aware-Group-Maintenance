"""Threshold-controlled projected L-BFGS for the new inner loop.

No files, data roles, or physical models are loaded here. ``value`` returns
``(metrics, gradient)``; metrics must contain the complete scalar objective J.
``refit`` owns a transactional mechanism update: it must restore its old model
if its proposal is rejected. Its returned record is logged without reinterpretation.
The optimizer reevaluates J and its gradient after every refit.

Only J <= epsilon is successful termination. An iteration cap, stationary
gradient, rejected line search, or pilot completion is never convergence.
"""
from __future__ import annotations

from copy import deepcopy
import time

import numpy as np


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite": str(value)}
    return value


def solve(value, x, *, epsilon, max_steps, nonnegative_start,
          metric=None, refit=None, refit_every=25, journal=None,
          checkpoint=None):
    """Return ``(retained_x, summary)`` with exact threshold stopping.

    x[nonnegative_start:] is constrained nonnegative. ``metric`` is a fixed
    positive inverse Hessian diagonal (one means unscaled). A refit is attempted
    every ``refit_every`` accepted data steps and after a failed data step, so
    a stationary data block does not prevent a mechanism update. Accepted
    mechanism changes clear L-BFGS history. Callbacks receive copies.

    epsilon=None runs a calibration pilot: even successful exhaustion is
    status ``pilot_complete`` and threshold_met=False. ``journal(event)`` gets
    initial, step (including every line-search rejection), refit, and finish
    events. Every step event stores retained_before_x and search_direction;
    each trial is exactly reconstructed as their sum times step_length, then
    projecting the recorded nonnegative tail. This retains rejected vectors
    without repeating the full vector for every backtracking trial.
    ``checkpoint(x, summary)`` is called at termination.
    """
    x = np.asarray(x, dtype=float).copy()
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("x must be a finite one-dimensional vector")
    if not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if not isinstance(nonnegative_start, int) or not 0 <= nonnegative_start <= len(x):
        raise ValueError("invalid nonnegative_start")
    if np.any(x[nonnegative_start:] < 0):
        raise ValueError("initial split activations must be nonnegative")
    if epsilon is not None and (not np.isfinite(epsilon) or epsilon < 0):
        raise ValueError("epsilon must be finite and nonnegative, or None for a pilot")
    if not isinstance(refit_every, int) or refit_every < 1:
        raise ValueError("refit_every must be a positive integer")
    inv = np.ones_like(x) if metric is None else np.asarray(metric, dtype=float).copy()
    if inv.shape != x.shape or not np.isfinite(inv).all() or np.any(inv <= 0):
        raise ValueError("metric must be a finite positive inverse diagonal matching x")

    started = time.perf_counter()
    count = dict(attempted_steps=0, accepted_steps=0, rejected_steps=0,
                 value_evaluations=0, gradient_evaluations=0, refit_calls=0)
    current = None
    initial = None
    failures = []

    def emit(event):
        if journal is not None:
            journal(_plain(deepcopy(event)))

    def evaluate(at, gradient):
        count["value_evaluations"] += 1
        count["gradient_evaluations"] += int(gradient)
        metrics, g = value(at.copy(), gradient=gradient)
        if not isinstance(metrics, dict) or "J" not in metrics:
            raise ValueError("value must return metrics containing J")
        metrics = deepcopy(metrics)
        if not np.isfinite(float(metrics["J"])):
            raise FloatingPointError("nonfinite complete joint objective")
        metrics["J"] = float(metrics["J"])
        if gradient:
            g = np.asarray(g, dtype=float)
            if g.shape != x.shape or not np.isfinite(g).all():
                raise FloatingPointError("invalid/nonfinite joint-objective gradient")
            g = g.copy()
        return metrics, g

    def threshold_met():
        return bool(epsilon is not None and current is not None and current["J"] <= epsilon)

    def finish(status, reason=None):
        summary = _plain(dict(status=status, threshold_met=threshold_met() and status == "inner_met",
                             epsilon=epsilon, max_steps=max_steps, initial=initial,
                             final=current, **count, failures=failures,
                             elapsed_seconds=time.perf_counter()-started,
                             convergence_proven=False,
                             termination_reason=reason or status))
        emit(dict(event="finish", **summary))
        if checkpoint is not None:
            checkpoint(x.copy(), deepcopy(summary))
        return x.copy(), summary

    try:
        # Re-entry may already satisfy the frozen threshold. Evaluating its
        # actual full loss is mandatory; a gradient is only needed to update.
        current, _ = evaluate(x, False)
        initial = deepcopy(current)
    except Exception as exc:
        failures.append(dict(stage="initial", error=f"{type(exc).__name__}: {exc}"))
        return finish("inner_failed", "invalid_initial_state")
    emit(dict(event="initial", metrics=current, epsilon=epsilon))
    if threshold_met():
        return finish("inner_met", "initial_joint_loss_meets_threshold")
    try:
        current, g = evaluate(x, True)
    except Exception as exc:
        failures.append(dict(stage="initial_gradient", error=f"{type(exc).__name__}: {exc}"))
        return finish("inner_failed", "invalid_initial_gradient")
    if threshold_met():
        return finish("inner_met", "evaluated_joint_loss_meets_threshold")

    pairs = []
    consecutive_failures = 0
    for step in range(1, max_steps+1):
        count["attempted_steps"] += 1
        pg = g.copy()
        tail = pg[nonnegative_start:]
        tail[(x[nonnegative_start:] <= 0) & (tail > 0)] = 0
        q = pg.copy()
        alphas = []
        for s, y in reversed(pairs):
            a = float(s@q/(s@y))
            alphas.append(a)
            q -= a*y
        direction = inv*q
        for (s, y), a in zip(pairs, reversed(alphas)):
            direction += s*(a-float(y@direction/(s@y)))
        direction *= -1
        tail = direction[nonnegative_start:]
        tail[(x[nonnegative_start:] <= 0) & (tail < 0)] = 0
        if not np.isfinite(direction).all() or g@direction >= 0:
            pairs = []
            direction = -inv*pg

        record = dict(event="step", step=step, before=deepcopy(current),
                      projected_gradient_l2=float(np.linalg.norm(pg)),
                      retained_before_x=x.copy(), search_direction=direction.copy(),
                      nonnegative_start=nonnegative_start,
                      accepted=False, trials=[])
        for trial_no in range(20):
            length = 2.**(-min(consecutive_failures, 20)-trial_no)
            trial = x+length*direction
            trial[nonnegative_start:] = np.maximum(trial[nonnegative_start:], 0.)
            gd = float(g@(trial-x))
            row = dict(trial=trial_no+1, step_length=length, accepted=False)
            if gd >= 0 or not np.isfinite(gd):
                row.update(reason="stationary_or_nondescent", directional_change=gd)
                record["trials"].append(row)
                break
            try:
                candidate, _ = evaluate(trial, False)
                row["metrics"] = candidate
                if candidate["J"] > current["J"]+1e-4*gd:
                    row["reason"] = "armijo_rejected"
                else:
                    candidate, new_g = evaluate(trial, True)
                    # Check again: stateful/stochastic value callbacks must not
                    # introduce an untested ascent during the gradient evaluation.
                    if candidate["J"] > current["J"]+1e-4*gd:
                        row.update(reason="gradient_evaluation_armijo_rejected", metrics=candidate)
                    else:
                        s, y = trial-x, new_g-g
                        if s@y > 1e-12*max(np.linalg.norm(s)*np.linalg.norm(y), 1e-30):
                            pairs = (pairs+[(s.copy(), y.copy())])[-20:]
                        x, g, current = trial, new_g, candidate
                        row.update(accepted=True, metrics=deepcopy(current))
                        record.update(accepted=True, after=deepcopy(current))
            except Exception as exc:
                row.update(reason="invalid_proposal", error=f"{type(exc).__name__}: {exc}")
            record["trials"].append(row)
            if row["accepted"]:
                break
        if record["accepted"]:
            count["accepted_steps"] += 1
            consecutive_failures = 0
        else:
            count["rejected_steps"] += 1
            consecutive_failures += 1
            pairs = []
            failures.append(dict(stage="data_step", step=step,
                                 reason=record["trials"][-1].get("reason", "line_search_failed")))
        emit(record)

        scheduled = count["accepted_steps"] % refit_every == 0
        if refit is not None and (not record["accepted"] or scheduled):
            before_refit = deepcopy(current)
            count["refit_calls"] += 1
            try:
                fitted = refit(x.copy())
                current, g = evaluate(x, True)
                pairs = []
                refit_record = dict(event="refit", step=step, result=fitted,
                                    before=before_refit, after=deepcopy(current))
                emit(refit_record)
                numerical_tolerance = 1e-12+1e-10*abs(before_refit["J"])
                if current["J"] > before_refit["J"]+numerical_tolerance:
                    failures.append(dict(stage="refit", step=step, reason="refit_increased_complete_J"))
                    return finish("inner_failed", "refit_callback_failed_transaction_contract")
                if current["J"] < before_refit["J"]-numerical_tolerance:
                    consecutive_failures = 0
            except Exception as exc:
                failure = dict(stage="refit", step=step, error=f"{type(exc).__name__}: {exc}")
                failures.append(failure)
                emit(dict(event="refit_failed", **failure))
                # The callback owns model rollback; do not pretend a partially
                # mutated physical model is the retained valid state.
                return finish("inner_failed", "refit_failed")
        if threshold_met():
            return finish("inner_met", "joint_loss_meets_threshold")
        if consecutive_failures >= 10:
            return finish("inner_stalled", "ten_consecutive_failed_data_steps")
    return finish("pilot_complete" if epsilon is None else "inner_not_met", "iteration_cap")
