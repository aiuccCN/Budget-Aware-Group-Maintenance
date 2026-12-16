"""Multivariate, event-shifted spline motifs with explicit data-split boundaries.

This module does not import or patch an earlier experiment and has no training
entry point. PyTorch supplies derivatives of spline/readout calculations; there
is no neural network. A readout is ``readout(case, shared_state[T,d]) -> [T,c]``;
it must retain autograd and reject physically invalid trajectories. An optional
``slacks(case, shared_state, prediction)`` returns dimensionless feasible slacks.

Source observations and target fit observations are the only labels in Case.
Held-out development labels live in a separate Validation object. Evaluation
cases require a FrozenSelection and cannot enter source fitting or K selection.
Every optimization directory is exclusive-create, with one complete attempt.
Rejected proposals are reconstructible from saved slot starts/directions and
the trial step log. No training is run on import.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Mapping, Sequence
import json
import time
import traceback

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
import torch


DTYPE = torch.float64
ROLES = ("source", "development", "evaluation")


def _tensor(a, device="cpu"):
    return torch.as_tensor(np.array(a, copy=True), dtype=DTYPE, device=device)


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_plain(v) for v in x]
    return x


def _write(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(_plain(obj), f, ensure_ascii=False, indent=2, allow_nan=False)


def _save(path, **arrays):
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **arrays)


def _readonly(a):
    a = np.array(a, dtype=float, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class SplitRegistry:
    source_ids: tuple[str, ...]
    development_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]

    def __post_init__(self):
        groups = [set(getattr(self, r + "_ids")) for r in ROLES]
        if any(len(g) != len(getattr(self, r + "_ids")) for g, r in zip(groups, ROLES)):
            raise ValueError("Duplicate case IDs within a split")
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Source/development/evaluation IDs must be disjoint")

    def require(self, cases, role):
        if role not in ROLES:
            raise ValueError("Unknown role")
        allowed = set(getattr(self, role + "_ids"))
        ids = [c.case_id for c in cases]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Empty or duplicate case batch")
        if any(c.role != role or c.case_id not in allowed for c in cases):
            raise ValueError(f"Only registered {role} cases are permitted here")


@dataclass(frozen=True)
class Case:
    case_id: str
    role: str
    time: np.ndarray
    inputs: np.ndarray
    baseline: np.ndarray  # [time, latent channel], physical units
    event_times: np.ndarray
    fit_indices: np.ndarray
    observed: np.ndarray  # [fit row, output channel], never withheld truth
    latent_scale: np.ndarray
    latent_columns: tuple[int, ...] | None = None  # directly observed shared coordinates
    metadata: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError("Case role must be source/development/evaluation")
        for key in ("time", "inputs", "baseline", "event_times", "observed", "latent_scale"):
            object.__setattr__(self, key, _readonly(getattr(self, key)))
        idx = np.array(self.fit_indices, dtype=np.int64, copy=True)
        idx.setflags(write=False)
        object.__setattr__(self, "fit_indices", idx)
        t, q = self.time, self.baseline
        if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("Time must be strictly increasing")
        if q.ndim != 2 or q.shape[0] != len(t) or q.shape[1] < 1:
            raise ValueError("Expected baseline[time,d]")
        if self.inputs.ndim != 2 or len(self.inputs) != len(t):
            raise ValueError("Expected inputs[time,input_channel]")
        if self.event_times.ndim != 1 or len(self.event_times) == 0:
            raise ValueError("At least one registered event is required")
        if np.any(np.diff(self.event_times) <= 0) or np.any(self.event_times < t[0]) or np.any(self.event_times > t[-1]):
            raise ValueError("Event times must be increasing and within the recorded trajectory")
        if idx.ndim != 1 or len(idx) == 0 or np.any(np.diff(idx) <= 0) or idx[0] < 0 or idx[-1] >= len(t):
            raise ValueError("Fit indices must be sorted, unique and in range")
        if self.observed.ndim != 2 or len(self.observed) != len(idx):
            raise ValueError("Only fit-row observations may be supplied")
        if self.latent_scale.shape != (q.shape[1],) or np.any(self.latent_scale <= 0):
            raise ValueError("Positive latent scales of dimension d are required")
        if self.latent_columns is not None:
            if len(self.latent_columns) != q.shape[1] or len(set(self.latent_columns)) != q.shape[1]:
                raise ValueError("One distinct observed output column per shared coordinate is required")
            if min(self.latent_columns) < 0 or max(self.latent_columns) >= self.observed.shape[1]:
                raise ValueError("Invalid directly observed shared-coordinate columns")
        if not all(np.isfinite(getattr(self, k)).all() for k in ("time", "inputs", "baseline", "event_times", "observed", "latent_scale")):
            raise ValueError("Case arrays must be finite")


@dataclass(frozen=True)
class Validation:
    case_id: str
    indices: np.ndarray
    observed: np.ndarray

    def score(self, case, prediction, scale):
        idx = np.asarray(self.indices, dtype=int)
        y = np.asarray(self.observed, dtype=float)
        if self.case_id != case.case_id or idx.ndim != 1 or len(idx) == 0:
            raise ValueError("Invalid validation identity/indices")
        if len(set(idx.tolist())) != len(idx) or idx.min() < 0 or idx.max() >= len(case.time):
            raise ValueError("Validation indices must be distinct and in range")
        if np.intersect1d(idx, case.fit_indices).size:
            raise ValueError("Validation and fitting observations must be disjoint")
        if y.shape != prediction[idx].shape or not np.isfinite(y).all():
            raise ValueError("Invalid validation observations")
        return float(np.mean(((prediction[idx] - y) / scale) ** 2))


@dataclass(frozen=True)
class SplineSpec:
    horizon: float
    interior_knots: tuple[float, ...]
    degree: int = 3

    def __post_init__(self):
        a = np.asarray(self.interior_knots, dtype=float)
        if self.degree < 1 or self.horizon <= 0 or not np.isfinite(self.horizon):
            raise ValueError("Invalid spline horizon/degree")
        if not np.isfinite(a).all() or np.any(np.diff(a) <= 0) or np.any(a <= 0) or np.any(a >= self.horizon):
            raise ValueError("Interior knots must be strictly inside the horizon")

    @property
    def knots(self):
        return np.r_[np.zeros(self.degree + 1), self.interior_knots, np.full(self.degree + 1, self.horizon)]

    @property
    def n_basis(self):
        return len(self.knots) - self.degree - 2

    def basis(self, lag):
        lag = np.asarray(lag, dtype=float)
        flat = lag.reshape(-1)
        b = BSpline.design_matrix(np.clip(flat, 0, self.horizon), self.knots, self.degree).toarray()[:, 1:]
        b[flat < 0] = 0  # first coefficient omitted: zero value at event onset
        return b.reshape(*lag.shape, self.n_basis)  # endpoint hold after horizon

    def gram(self, grid_size=1561):
        if grid_size <= self.n_basis:
            raise ValueError("Gram grid must resolve all spline coordinates")
        b = self.basis(np.linspace(0, self.horizon, grid_size))
        g = b.T @ b / len(b)
        np.linalg.cholesky(g)
        return g


@dataclass(frozen=True)
class TrainingConfig:
    source_steps: int = 1000
    target_steps: int = 300
    activation_weight: float = 0.1
    trajectory_ridge: float = 1e-6
    shape_gauge: float = 1e-4
    initialization_ridge: float = 1e-6
    line_search_trials: int = 20
    consecutive_failure_limit: int = 10
    initial_contractions: int = 20
    metric_probes: int = 32
    seed: int = 291029
    memory: int = 20
    device: str = "cpu"

    def __post_init__(self):
        if min(self.source_steps, self.target_steps, self.line_search_trials, self.consecutive_failure_limit, self.metric_probes, self.memory) < 1:
            raise ValueError("Training budgets must be positive")
        if min(self.activation_weight, self.trajectory_ridge, self.shape_gauge, self.initialization_ridge, self.initial_contractions) < 0:
            raise ValueError("Negative regularization or contraction budget")
        if not np.isfinite([self.activation_weight, self.trajectory_ridge, self.shape_gauge, self.initialization_ridge]).all():
            raise ValueError("Regularization coefficients must be finite")
        torch.device(self.device)


Readout = Callable[[Case, torch.Tensor], torch.Tensor]
Slacks = Callable[[Case, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class FitResult:
    status: str
    parameters: np.ndarray
    predictions: list[np.ndarray]
    metrics: dict
    directory: Path

    @property
    def usable(self):
        return self.status != "failed" and bool(self.predictions)


def estimate_output_scale(cases, splits, absolute_floor):
    """Refit scales from this source's fit rows; no inherited old-data scales."""
    splits.require(cases, "source")
    scale = np.sqrt(np.mean([np.var(c.observed, axis=0) for c in cases], axis=0))
    floor = np.broadcast_to(np.asarray(absolute_floor, dtype=float), scale.shape)
    if not np.isfinite(floor).all() or np.any(floor <= 0):
        raise ValueError("Provide a positive, declared output-scale floor")
    return np.maximum(scale, floor)


def split_activation(z):
    return np.r_[np.maximum(z, 0).ravel(), np.maximum(-z, 0).ravel()]


def gram_svd(coefficients, gram, spec):
    """Pure coefficient-space operation, generic d; retains numerical rank."""
    c = np.asarray(coefficients, dtype=float)
    if c.ndim != 3 or c.shape[1] != spec.n_basis or not np.isfinite(c).all():
        raise ValueError("Expected finite net event coefficients[event,basis,d]")
    d = c.shape[2]
    metric = np.kron(gram, np.eye(d))
    chol = np.linalg.cholesky(metric)
    u, s, vh = np.linalg.svd(c.reshape(len(c), -1) @ chol, full_matrices=False)
    tol = np.finfo(float).eps * max(c.shape[0], spec.n_basis * d) * (s[0] if len(s) else 0)
    rank = int(np.sum(s > tol))
    if rank == 0:
        raise ValueError("Source events contain no nonzero response direction")
    shape = np.linalg.solve(chol.T, vh[:rank].T).T.reshape(rank, spec.n_basis, d)
    z = u[:, :rank] * s[:rank]
    b = spec.basis(np.linspace(0, spec.horizon, 1561))
    for k in range(rank):
        response = b @ shape[k]
        if response.ravel()[np.argmax(abs(response))] < 0:
            shape[k] *= -1
            z[:, k] *= -1
    reconstructed = np.einsum("ek,kld->eld", z, shape)
    diagnostic = dict(numerical_rank=rank, singular_values=s,
        relative_coefficient_replay_error=float(np.linalg.norm(c - reconstructed) / max(np.linalg.norm(c), 1e-30)),
        orthogonality_max=float(np.max(abs(shape.reshape(rank, -1) @ metric @ shape.reshape(rank, -1).T - np.eye(rank)))),
        cumulative_squared_norm_fraction=np.cumsum(s[:rank] ** 2) / np.sum(s ** 2))
    return shape, z, s, diagnostic


def one_se_select(scores: Mapping[int, Sequence[float]]):
    """Whole-development-case, equal-weight one-SE rule, never a CI claim."""
    rows = []
    sizes = {len(v) for v in scores.values()}
    if len(sizes) != 1 or not sizes or min(sizes) < 2:
        raise ValueError("At least two equally represented development cases are required")
    for k, values in sorted(scores.items()):
        x = np.asarray(values, dtype=float)
        if k < 1 or x.ndim != 1 or not np.isfinite(x).all():
            continue
        rows.append(dict(K=int(k), mean=float(x.mean()), SE=float(x.std(ddof=1) / np.sqrt(len(x))), cases=x))
    if not rows:
        raise ValueError("No candidate has finite results for every development case")
    best = min(rows, key=lambda r: (r["mean"], r["K"]))
    threshold = best["mean"] + best["SE"]
    selected = min(r["K"] for r in rows if r["mean"] <= threshold)
    return dict(selected_K=selected, best_K=best["K"], threshold=threshold, candidates=rows,
                rule="minimum K within best mean plus sample SE across whole development cases")


class _Problem:
    def __init__(self, cases, spec, readout, output_scale, config, *, shape=None,
                 capacity=None, full=False, jref=1., cref=1., slacks=None):
        self.cases, self.spec, self.readout, self.config = list(cases), spec, readout, config
        self.device = torch.device(config.device)
        self.scale = _tensor(output_scale, self.device)
        self.device = self.scale.device
        self.shape, self.full, self.slack_callback = shape, full, slacks
        self.source = shape is None and not full
        self.K = int(capacity if self.source else (len(shape) if shape is not None else 0))
        self.d = cases[0].baseline.shape[1]
        if any(c.baseline.shape[1] != self.d or c.observed.shape[1] != len(self.scale) for c in cases):
            raise ValueError("All cases must share latent/output dimensions")
        if any(not np.array_equal(c.latent_scale, cases[0].latent_scale) for c in cases):
            raise ValueError("Latent scales must be fixed across the run")
        if not torch.isfinite(self.scale).all() or torch.any(self.scale <= 0):
            raise ValueError("Positive finite output scales required")
        self.gram = _tensor(spec.gram(), self.device)
        self.B = [_tensor(spec.basis(c.time[:, None] - c.event_times[None, :]), self.device) for c in cases]
        self.baselines = [_tensor(c.baseline, self.device) for c in cases]
        self.latent_scales = [_tensor(c.latent_scale, self.device) for c in cases]
        self.observations = [_tensor(c.observed, self.device) for c in cases]
        self.fit_indices = [torch.as_tensor(np.array(c.fit_indices), device=self.device) for c in cases]
        self.fixed_shape = None if shape is None else _tensor(shape, self.device)
        self.E = sum(len(c.event_times) for c in cases)
        self.jref, self.cref = float(jref), float(cref)
        if min(self.jref, self.cref) <= 0 or not np.isfinite([self.jref, self.cref]).all():
            raise ValueError("Fixed positive objective references required")
        self.offset = self.K * spec.n_basis * self.d if self.source else 0

    def coefficients(self, x):
        if self.full:
            return x.reshape(self.E, self.spec.n_basis, self.d), x[:0]
        if self.source:
            raw = x[:self.offset].reshape(self.K, self.spec.n_basis, self.d)
            norms = torch.sqrt(torch.einsum("kld,lm,kmd->k", raw, self.gram, raw).clamp(min=1e-24))
            shape = raw / norms[:, None, None]
            gauge = torch.sqrt(x.new_tensor(self.config.shape_gauge / self.K)) * (norms - 1)
        else:
            shape, gauge = self.fixed_shape, x[:0]
        n = self.E * self.K
        z = (x[self.offset:self.offset+n] - x[self.offset+n:self.offset+2*n]).reshape(self.E, self.K)
        return torch.einsum("ek,kld->eld", z, shape), gauge

    def compose(self, x):
        coef, gauge = self.coefficients(x)
        output, latent, shared = [], [], []
        start = 0
        for c, b, baseline, scale in zip(self.cases, self.B, self.baselines, self.latent_scales):
            count = len(c.event_times)
            a = torch.einsum("tel,eld->td", b, coef[start:start+count])
            q = baseline + scale * a
            y = self.readout(c, q)
            if not torch.is_tensor(y) or y.dtype != DTYPE or y.device != self.device or y.shape != (len(c.time), len(self.scale)):
                raise ValueError("readout must return float64 prediction[time,output_channel] on the configured device")
            if not bool(torch.isfinite(y).all()):
                raise ValueError("Nonfinite readout")
            output.append(y); latent.append(a); shared.append(q)
            start += count
        return output, latent, shared, gauge

    def residuals(self, x):
        predictions, latent, shared, gauge = self.compose(x)
        rd = torch.cat([((p[ix] - obs) / self.scale).flatten()
                        / np.sqrt(len(self.cases) * c.observed.size)
                        for c, p, ix, obs in zip(self.cases, predictions, self.fit_indices, self.observations)])
        rr = torch.cat([a.flatten() * np.sqrt(self.config.trajectory_ridge / (len(latent) * a.numel())) for a in latent])
        return rd, rr, gauge, predictions, shared

    def value(self, x, gradient=True, return_predictions=True):
        xt = _tensor(x, self.device).requires_grad_(gradient)
        rd, rr, gauge, predictions, _ = self.residuals(xt)
        ld, ridge, g = rd.square().sum(), rr.square().sum(), gauge.square().sum()
        cost = xt[:0].sum() if self.full else xt[self.offset:].sum() / (self.E * self.K if self.source else self.E)
        penalty = (0. if self.full else self.config.activation_weight) * cost / self.cref
        loss = (ld + ridge + g) / self.jref + penalty
        grad = torch.autograd.grad(loss, xt)[0].detach().cpu().numpy() if gradient else None
        metrics = {"J": float(loss.detach()), "Ld": float(ld.detach()), "trajectory_ridge": float(ridge.detach()),
                   "shape_gauge": float(g.detach()), "activation_cost": float(cost.detach()), "activation_penalty": float(penalty.detach())}
        if not np.isfinite(list(metrics.values())).all() or (gradient and not np.isfinite(grad).all()):
            raise ValueError("Nonfinite objective or gradient")
        return metrics, grad, [p.detach().cpu().numpy() for p in predictions] if return_predictions else []

    def metric(self, x):
        xt = _tensor(x, self.device).requires_grad_(True)
        rd, rr, rg, _, _ = self.residuals(xt)
        r = torch.cat((rd, rr, rg)) / np.sqrt(self.jref)
        rng = np.random.default_rng(self.config.seed)
        diagonal = np.zeros(len(x))
        for i in range(self.config.metric_probes):
            signs = _tensor(rng.integers(0, 2, size=len(r)) * 2 - 1, self.device)
            g = torch.autograd.grad((r * signs).sum(), xt, retain_graph=i+1 < self.config.metric_probes)[0].detach().cpu().numpy()
            diagonal += 2 * g * g / self.config.metric_probes
        floor = max(float(diagonal.max()) * 1e-6, 1e-12)
        return 1 / np.maximum(diagonal, floor), diagonal

    def direction(self, x, proposed, inv):
        start = len(x) if self.full else self.offset
        lower = np.full(len(x), -np.inf)
        lower[start:] = -x[start:]
        lower[start:][x[start:] <= 1e-12] = 0
        d = np.maximum(proposed, lower)
        if self.slack_callback is None:
            return d, {"projection": "activation_box_only; readout checks every finite trial"}
        xt = _tensor(x, self.device).requires_grad_(True)
        pred, _, shared, _ = self.compose(xt)
        slack = torch.cat([self.slack_callback(c, q, y).flatten() for c, q, y in zip(self.cases, shared, pred)])
        if not bool(torch.isfinite(slack).all()) or float(slack.detach().min()) < -1e-10:
            raise ValueError("Current physical state violates supplied slacks")
        active = torch.nonzero(slack.detach() <= 1e-6).flatten().tolist()
        if len(active) > 256:
            raise ValueError("Physical active-set budget exceeded; no constraints discarded")
        if not active:
            return d, {"projection": "activation_box", "active": 0}
        rows = [torch.autograd.grad(slack[j], xt, retain_graph=i+1 < len(active))[0].detach().cpu().numpy() for i, j in enumerate(active)]
        G = np.asarray(rows)
        root = np.sqrt(inv)
        norms = np.linalg.norm(G * root, axis=1)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise ValueError("Unresolved active physical gradient")
        required = 1e-4 + np.maximum(-slack.detach().cpu().numpy()[active], 0)
        A, rhs = G * root / norms[:, None], (required + 1e-10) / norms
        z0, lo = proposed / root, lower / root

        def dual(lam):
            z = np.maximum(z0 + A.T @ lam, lo)
            gr = A @ z - rhs
            return -.5 * float((z-z0) @ (z-z0)) + float(lam @ gr), gr

        solved = minimize(dual, np.zeros(len(active)), jac=True, method="L-BFGS-B", bounds=[(0, None)]*len(active),
                          options={"maxiter": 500, "maxls": 50, "ftol": 1e-14, "gtol": 1e-10})
        d = np.maximum(root * np.maximum(z0 + A.T @ solved.x, lo), lower)
        if not solved.success or np.any(G @ d < required):
            raise ValueError("Feasible-direction QP did not satisfy all active constraints")
        return d, {"projection": "physical_and_activation", "active": len(active), "qp_iterations": int(solved.nit)}


def _initial_coefficients(cases, spec, ridge):
    result = []
    for c in cases:
        if c.latent_columns is None:
            raise ValueError("Provide latent_columns or explicit initial event coefficients")
        b = spec.basis(c.time[c.fit_indices, None] - c.event_times[None, :]).reshape(len(c.fit_indices), -1)
        y = (c.observed[:, c.latent_columns] - c.baseline[c.fit_indices]) / c.latent_scale
        aug = np.vstack((b, np.sqrt(ridge) * np.eye(b.shape[1])))
        coef = np.linalg.lstsq(aug, np.vstack((y, np.zeros((b.shape[1], y.shape[1])))), rcond=1e-10)[0]
        result.append(coef.reshape(len(c.event_times), spec.n_basis, c.baseline.shape[1]))
    return np.concatenate(result)


def _initialize_activation(case, spec, shape, ridge):
    if case.latent_columns is None:
        return np.zeros((len(case.event_times), len(shape)))
    b = spec.basis(case.time[case.fit_indices, None] - case.event_times[None, :])
    h = np.einsum("tel,kld->tedk", b, shape).transpose(0, 2, 1, 3).reshape(len(case.fit_indices)*shape.shape[2], -1)
    y = ((case.observed[:, case.latent_columns] - case.baseline[case.fit_indices]) / case.latent_scale).ravel()
    z = np.linalg.lstsq(np.vstack((h, np.sqrt(ridge)*np.eye(h.shape[1]))), np.r_[y, np.zeros(h.shape[1])], rcond=1e-10)[0]
    return z.reshape(len(case.event_times), len(shape))


def _optimize(problem, initial, directory, slots, contraction_slice=None, normalize_initial=False):
    """Fixed-budget, diagonally scaled projected L-BFGS, Armijo + rollback."""
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "slots").mkdir()
    _write(dest / "attempt.json", dict(attempt=1, requested_slots=slots, config=asdict(problem.config),
        case_ids=[c.case_id for c in problem.cases], mode="source" if problem.source else ("full_event_spline" if problem.full else "frozen_motif")))
    x = np.array(initial, dtype=float, copy=True)
    _save(dest / "initial_proposal.npz", parameters=x)
    contractions, initial_metrics, current, predictions, error = [], None, {}, [], None
    accepted = rolled_back = fail = step_index = 0
    pairs = []
    status = "failed"
    started = time.monotonic()
    try:
        for j in range(problem.config.initial_contractions + 1):
            try:
                current, g, predictions = problem.value(x)
                break
            except (ValueError, RuntimeError, OverflowError) as exc:
                contractions.append({"attempt": j, "error": str(exc)})
                if contraction_slice is None or j == problem.config.initial_contractions:
                    raise
                x[contraction_slice] *= .5
        if normalize_initial:
            problem.jref = max(current["Ld"] + current["trajectory_ridge"] + current["shape_gauge"], 1e-12)
            current, g, predictions = problem.value(x)
        initial_metrics = dict(current)
        _save(dest / "initial_feasible.npz", parameters=x)
        inv, diagonal = problem.metric(x)
        _save(dest / "metric.npz", inverse_diagonal=inv, diagonal=diagonal)
        status = "completed_budget"
        with (dest / "history.jsonl").open("x", encoding="utf-8", buffering=1) as log:
            for step_index in range(1, slots + 1):
                pos = len(x) if problem.full else problem.offset
                pg = g.copy()
                pg[pos:][(x[pos:] <= 0) & (g[pos:] > 0)] = 0
                q, aa = pg.copy(), []
                for s, y in reversed(pairs):
                    a = float(s @ q / (s @ y)); aa.append(a); q -= a*y
                v = inv*q
                for (s, y), a in zip(pairs, reversed(aa)):
                    v += s*(a - float(y @ v / (s @ y)))
                rec = dict(slot=step_index, before=current, accepted=False, trials=[], fail_streak_before=fail)
                direction = np.zeros_like(x)
                try:
                    direction, diag = problem.direction(x, -v, inv)
                    if not np.isfinite(direction).all() or g @ direction >= 0:
                        pairs = []
                        direction, diag = problem.direction(x, -inv*pg, inv)
                        diag["steepest_fallback"] = True
                    rec["direction"] = diag
                    if not np.isfinite(direction).all() or g @ direction >= 0:
                        raise ValueError("No feasible descent direction")
                    _save(dest / "slots" / f"{step_index:04d}.npz", start=x, direction=direction)
                    for trial_index in range(problem.config.line_search_trials):
                        step = 2. ** (-min(fail, 20)-trial_index)
                        trial = x + step*direction
                        trial[pos:] = np.maximum(trial[pos:], 0.)
                        gd = float(g @ (trial-x))
                        try:
                            val, _, _ = problem.value(trial, False, return_predictions=False)
                            ok = gd < 0 and val["J"] <= current["J"] + 1e-4*gd
                            rec["trials"].append(dict(step=step, valid=True, accepted=ok, metrics=val))
                            if ok:
                                val, gn, new_predictions = problem.value(trial)
                                ss, yy = trial-x, gn-g
                                if ss @ yy > 1e-12*max(np.linalg.norm(ss)*np.linalg.norm(yy), 1e-30):
                                    pairs = (pairs+[(ss, yy)])[-problem.config.memory:]
                                x, g, current, predictions = trial, gn, val, new_predictions
                                accepted += 1; fail = 0
                                rec.update(accepted=True, after=current)
                                break
                        except (ValueError, RuntimeError, OverflowError) as exc:
                            rec["trials"].append(dict(step=step, valid=False, accepted=False, error=str(exc)))
                except (ValueError, RuntimeError) as exc:
                    rec["direction_failure"] = str(exc)
                    if not (dest / "slots" / f"{step_index:04d}.npz").exists():
                        _save(dest / "slots" / f"{step_index:04d}.npz", start=x, direction=direction)
                if not rec["accepted"]:
                    rolled_back += 1; fail += 1; pairs = []
                log.write(json.dumps(_plain(rec), ensure_ascii=False, allow_nan=False) + "\n")
                if fail >= problem.config.consecutive_failure_limit:
                    status = "stopped_stalled"
                    break
        current, _, predictions = problem.value(x, False)
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        status = "failed"
    finally:
        _save(dest / "final_state.npz", parameters=x, **{f"prediction_{i}": p for i, p in enumerate(predictions)})
        _write(dest / "completion.json", dict(status=status, initial=initial_metrics, final=current, contractions=contractions,
            requested_slots=slots, attempted_slots=step_index, accepted_steps=accepted, rolled_back=rolled_back,
            elapsed_seconds=time.monotonic()-started, error=error, full_training_attempts=1,
            jref=problem.jref, cref=problem.cref, device=str(problem.device),
            convergence_claim=False, formal_admission=False))
    return FitResult(status, x, predictions, current, dest)


@dataclass(frozen=True)
class MotifBasis:
    spec: SplineSpec
    shapes: np.ndarray
    singular_values: np.ndarray
    output_scale: np.ndarray
    latent_scale: np.ndarray
    jref: float
    cref: float
    source_ids: tuple[str, ...]

    def __post_init__(self):
        for key in ("shapes", "singular_values", "output_scale", "latent_scale"):
            object.__setattr__(self, key, _readonly(getattr(self, key)))
        if self.shapes.ndim != 3 or self.shapes.shape[1] != self.spec.n_basis or self.shapes.shape[0] < 1:
            raise ValueError("Expected retained shapes[K,basis,d]")
        if self.latent_scale.shape != (self.shapes.shape[2],) or self.output_scale.ndim != 1:
            raise ValueError("Basis scales do not match channel dimensions")
        if not all(np.isfinite(getattr(self, k)).all() for k in ("shapes", "singular_values", "output_scale", "latent_scale")):
            raise ValueError("Nonfinite frozen basis")
        if np.any(self.output_scale <= 0) or np.any(self.latent_scale <= 0) or min(self.jref, self.cref) <= 0:
            raise ValueError("Basis references and scales must be positive")

    @property
    def rank(self):
        return len(self.shapes)


@dataclass(frozen=True)
class FrozenSelection:
    basis: MotifBasis
    selected_k: int
    development_ids: tuple[str, ...]
    config: TrainingConfig

    def __post_init__(self):
        if not 1 <= self.selected_k <= self.basis.rank or len(set(self.development_ids)) < 2:
            raise ValueError("Frozen selection requires a supported K and >=2 development cases")
        if set(self.basis.source_ids) & set(self.development_ids):
            raise ValueError("Frozen source and development IDs overlap")


def _store_basis(directory, basis):
    _save(Path(directory) / "basis.npz", shapes=basis.shapes, singular_values=basis.singular_values,
          output_scale=basis.output_scale, latent_scale=basis.latent_scale)
    _write(Path(directory) / "basis.json", dict(spec=asdict(basis.spec), jref=basis.jref, cref=basis.cref, source_ids=basis.source_ids))


def load_basis(directory):
    p = Path(directory)
    meta = json.loads((p / "basis.json").read_text(encoding="utf-8"))
    with np.load(p / "basis.npz", allow_pickle=False) as a:
        return MotifBasis(SplineSpec(**meta["spec"]), a["shapes"], a["singular_values"], a["output_scale"],
                          a["latent_scale"], meta["jref"], meta["cref"], tuple(meta["source_ids"]))


def load_frozen_selection(directory):
    p = Path(directory)
    meta = json.loads((p / "freeze.json").read_text(encoding="utf-8"))
    if meta["status"] != "frozen":
        raise ValueError("Selection is not frozen")
    return FrozenSelection(load_basis(p), meta["selected_K"], tuple(meta["development_ids"]), TrainingConfig(**meta["config"]))


def fit_source(cases, splits, spec, readout, output_scale, directory, *, candidate_capacity,
               config=TrainingConfig(), initial_coefficients=None, slacks=None):
    """One source attempt; candidate capacity is explicit, final K is not fixed."""
    splits.require(cases, "source")
    if not isinstance(candidate_capacity, int) or candidate_capacity < 1:
        raise ValueError("Supply an explicit positive initial candidate capacity")
    initial_c = (_initial_coefficients(cases, spec, config.initialization_ridge)
                 if initial_coefficients is None else np.asarray(initial_coefficients, dtype=float))
    if initial_c.shape != (sum(len(c.event_times) for c in cases), spec.n_basis, cases[0].baseline.shape[1]):
        raise ValueError("Initial coefficients must follow the concatenated source-event order")
    shape, z, _, _ = gram_svd(initial_c, spec.gram(), spec)
    capacity = min(candidate_capacity, len(shape))
    shape, z = shape[:capacity], z[:, :capacity]
    problem = _Problem(cases, spec, readout, output_scale, config, capacity=capacity, slacks=slacks)
    x = np.r_[shape.ravel(), split_activation(z)]
    problem.cref = max(float(np.mean(abs(z))), 1e-12)
    # Establish initial contribution scales from source observations only.
    # Domain contraction below belongs to this single attempt and is logged.
    result = _optimize(problem, x, directory, config.source_steps, slice(problem.offset, None), normalize_initial=True)
    if not result.usable:
        raise RuntimeError(f"Source attempt failed; retained at {directory}")
    xt = _tensor(result.parameters, problem.device)
    net = problem.coefficients(xt)[0].detach().cpu().numpy()
    shape, activation, singular, diagnostics = gram_svd(net, spec.gram(), spec)
    basis = MotifBasis(spec, shape, singular, np.asarray(output_scale), cases[0].latent_scale,
        max(result.metrics["Ld"]+result.metrics["trajectory_ridge"], 1e-12),
        max(float(np.mean(np.sum(abs(activation), axis=1))), 1e-12), tuple(c.case_id for c in cases))
    _store_basis(directory, basis)
    _save(Path(directory) / "source_net_events.npz", coefficients=net, activation=activation)
    _write(Path(directory) / "decomposition.json", diagnostics)
    return basis, result


def _target_problem(basis, case, k, readout, config, slacks):
    if not np.array_equal(case.latent_scale, basis.latent_scale):
        raise ValueError("Target changed the frozen latent scales")
    return _Problem([case], basis.spec, readout, basis.output_scale, config,
                    shape=basis.shapes[:k], jref=basis.jref, cref=basis.cref, slacks=slacks)


def select_on_development(basis, cases, validations, splits, readout, directory, *,
                          k_candidates=None, config=TrainingConfig(), slacks=None):
    """Fit each registered development/K config once, then freeze one-SE K."""
    splits.require(cases, "development")
    if len(cases) < 2 or set(basis.source_ids) - set(splits.source_ids):
        raise ValueError("Need >=2 development cases and the registered source basis")
    ks = tuple(range(1, basis.rank+1)) if k_candidates is None else tuple(sorted(set(k_candidates)))
    if not ks or any(not isinstance(k, int) or not 1 <= k <= basis.rank for k in ks):
        raise ValueError("Invalid candidate dimensions")
    targets = {v.case_id: v for v in validations}
    if len(targets) != len(validations) or set(targets) != {c.case_id for c in cases}:
        raise ValueError("Validation labels must match development cases exactly")
    for c in cases:
        targets[c.case_id].score(c, np.zeros((len(c.time), len(basis.output_scale))), basis.output_scale)
    dest = Path(directory); dest.mkdir(parents=True, exist_ok=False)
    _write(dest / "protocol.json", dict(split_registry=asdict(splits), K_candidates=ks, config=asdict(config),
        validation_role="development only; observations excluded from fit", source_ids=basis.source_ids))
    scores, records = {}, []
    for k in ks:
        values = []
        for c in cases:
            problem = _target_problem(basis, c, k, readout, config, slacks)
            z = _initialize_activation(c, basis.spec, basis.shapes[:k], config.initialization_ridge)
            fit = _optimize(problem, split_activation(z), dest/f"K{k:02d}"/c.case_id, config.target_steps, slice(None))
            value = targets[c.case_id].score(c, fit.predictions[0], basis.output_scale) if fit.usable else None
            records.append(dict(K=k, case_id=c.case_id, status=fit.status, validation_NMSE=value))
            values.append(float("nan") if value is None else value)
        scores[k] = values
    _write(dest / "development_results.json", records)
    selection = one_se_select(scores)
    _store_basis(dest, basis)
    _write(dest / "freeze.json", dict(status="frozen", **selection, development_ids=[c.case_id for c in cases],
        config=asdict(config), selection_only_from="registered development validation observations", formal_admission=False))
    return FrozenSelection(basis, selection["selected_K"], tuple(c.case_id for c in cases), config)


def reconstruct_evaluation(frozen, case, splits, readout, directory, *, slacks=None, full_spline=True):
    """D conditional reconstruction and same-budget full-spline control.

    Both arms start with the same feasible shared trajectory. The full-spline
    arm has trajectory ridge but no motif activation penalty, as in the current
    method. This is a matched-budget representation comparison, not isolation
    of every individual regularizer. No evaluation truth enters this function.
    """
    if not isinstance(frozen, FrozenSelection):
        raise TypeError("Evaluation requires a development-frozen selection")
    splits.require([case], "evaluation")
    if set(frozen.development_ids) - set(splits.development_ids) or set(frozen.basis.source_ids) - set(splits.source_ids):
        raise ValueError("Frozen selection does not belong to these data splits")
    basis, k, config = frozen.basis, frozen.selected_k, frozen.config
    dest = Path(directory); dest.mkdir(parents=True, exist_ok=False)
    problem = _target_problem(basis, case, k, readout, config, slacks)
    z = _initialize_activation(case, basis.spec, basis.shapes[:k], config.initialization_ridge)
    fit = _optimize(problem, split_activation(z), dest/"motif", config.target_steps, slice(None))
    results = {"motif": fit}
    if full_spline:
        # Use the stored common FEASIBLE START, not the motif's final fit.
        init_path = dest / "motif" / "initial_feasible.npz"
        if init_path.exists():
            with np.load(init_path, allow_pickle=False) as a:
                initial = problem.coefficients(_tensor(a["parameters"], problem.device))[0].detach().cpu().numpy().ravel()
        else:
            # If no feasible start exists, preserve a failed full-control attempt.
            initial = np.einsum("ek,kld->eld", z, basis.shapes[:k]).ravel()
        full = _Problem([case], basis.spec, readout, basis.output_scale, config, full=True,
                        jref=basis.jref, cref=basis.cref, slacks=slacks)
        results["full_event_spline"] = _optimize(full, initial, dest/"full_event_spline", config.target_steps)
    _write(dest / "comparison.json", dict(case_id=case.case_id, role=case.role, selected_K=k,
        same_requested_steps=config.target_steps, same_initial_trajectory=True,
        source_or_development_refit=False, full_control_has_activation_penalty=False,
        statuses={key: value.status for key, value in results.items()}))
    return results
