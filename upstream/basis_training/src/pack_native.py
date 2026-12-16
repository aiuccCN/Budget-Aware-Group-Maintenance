"""Role-aware native monitoring adapter. No internal simulator states become inputs."""
from pathlib import Path
import json
import numpy as np
import scipy
import pandas as pd
from motif_core import Case, SplitRegistry, Validation
from coupled_readout import HEAD_NAMES, OUTPUT_NAMES, HEAD_UNITS, OUTPUT_UNITS

from workspace import runtime_workspace
ROOT = runtime_workspace()


def event_starts(times, levels):
    times, levels = np.asarray(times, float), np.asarray(levels, float)
    assert len(times) == len(levels) and np.all(np.diff(times) > 0)
    # Every nonconstant registered ramp is an event; no output-based changepoints.
    return times[:-1][np.abs(np.diff(levels)) > 1e-12]


def registry(plan):
    return SplitRegistry(*(tuple(c['case_id'] for c in plan['cases'] if c['role'] == r)
                           for r in ('source', 'development', 'evaluation')))


def read_monitoring(entry):
    path = ROOT / 'data' / 'native' / 'cases' / entry['case_id'] / 'learning_monitoring.csv'
    df = pd.read_csv(path)
    missing = set(('t', 'power_demand_MW') + OUTPUT_NAMES) - set(df.columns)
    if missing:
        raise ValueError(f'{entry["case_id"]}: missing {missing}')
    a = df[['t', 'power_demand_MW']+list(OUTPUT_NAMES)].to_numpy(float)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite monitoring signal')
    t = df.t.to_numpy(float)
    if len(t)<2 or np.any(np.diff(t)<=0) or not np.isclose(t[0],0):
        raise ValueError('Monitoring time must be increasing and relative to this case start')
    if not np.isclose(t[-1],entry['duration_s']):
        raise ValueError('Monitoring case duration differs from the registered duration')
    return df


def source_scales(plan, minimum_floors):
    """Use only within-source-case dynamics, never between-case operating levels."""
    entries = [e for e in plan['cases'] if e['role'] == 'source']
    arrays = [read_monitoring(e)[list(OUTPUT_NAMES)].to_numpy(float) for e in entries]
    dynamic = np.sqrt(np.mean([a.var(axis=0) for a in arrays], axis=0))
    level = np.median(np.abs(np.concatenate(arrays)), axis=0)
    floors = np.maximum(np.asarray(minimum_floors, float), 1e-5 * level)
    scale = np.maximum(dynamic, floors)
    return scale, dict(source_ids=[e['case_id'] for e in entries],
                       channel_names=OUTPUT_NAMES, within_case_std=dynamic.tolist(),
                       level_floor=(1e-5*level).tolist(), minimum_floor=list(minimum_floors),
                       effective_floor=floors.tolist(), scale=scale.tolist())


def masks(t, protocol, role):
    t = np.asarray(t)
    gaps = np.zeros(len(t), bool)
    for lo, hi in protocol['gap_intervals_s']:
        gaps |= (t >= lo) & (t <= hi)
    if role == 'source':
        return np.arange(len(t)), np.empty(0, int), gaps
    # Monitoring is allowed in a common initial prefix and sparse later samples.
    sparse = np.isclose(np.mod(t-t[0], protocol['target_monitor_stride_s']), 0,
                        atol=1e-7)
    prefix = t <= protocol['baseline_prefix_s']
    fit = (sparse | prefix) & ~gaps
    return np.flatnonzero(fit), np.flatnonzero(gaps), gaps


def make_case(entry, protocol, output_scale, *, permit_evaluation=False):
    role = entry['role']
    if role == 'evaluation' and not permit_evaluation:
        raise PermissionError('Evaluation observations cannot be opened before freeze')
    if role == 'evaluation':
        frozen_path=ROOT/'freeze.json'
        if not frozen_path.is_file():
            raise PermissionError('No development freeze exists; evaluation cannot be opened')
        frozen=json.loads(frozen_path.read_text(encoding='utf-8'))
        if frozen.get('status')!='frozen' or frozen.get('protocol')!=protocol:
            raise PermissionError('Evaluation settings differ from the development freeze')
        if entry['case_id'] not in frozen.get('evaluation_ids',[]):
            raise PermissionError('Evaluation case was not registered in the development freeze')
    df = read_monitoring(entry)
    t = df.t.to_numpy(float)
    y = df[list(OUTPUT_NAMES)].to_numpy(float)
    prefix = t <= protocol['baseline_prefix_s']
    if prefix.sum() < 3:
        raise ValueError('Insufficient initial monitoring prefix')
    start = event_starts(entry['demand_time_s'], entry['demand_MW'])
    if len(start)==0 or start.min() <= protocol['baseline_prefix_s']:
        raise ValueError('An event precedes the end of the declared baseline prefix')
    fit, hold, gaps = masks(t, protocol, role)
    baseline = np.broadcast_to(y[prefix, :len(HEAD_NAMES)].mean(axis=0),
                               (len(t), len(HEAD_NAMES))).copy()
    case = Case(entry['case_id'], role, t,
                df[['power_demand_MW']].to_numpy(float), baseline, start, fit,
                y[fit], np.asarray(output_scale[:len(HEAD_NAMES)]),
                latent_columns=tuple(range(len(HEAD_NAMES))),
                metadata={'head_names': HEAD_NAMES, 'input_names': ['power_demand_MW'],
                          'head_units':HEAD_UNITS, 'output_names':OUTPUT_NAMES,
                          'output_units':OUTPUT_UNITS, 'input_units':['MW'],
                          'source': 'original full Rankine closed loop',
                          'baseline_source': 'allowed initial monitoring prefix',
                          'label_scope': 'fit rows only'})
    validation = Validation(entry['case_id'], hold, y[hold]) if role == 'development' else None
    # D truth stays outside Case and is returned only to the scoring caller.
    return case, validation, (y, hold, gaps)


def score_prediction(y, prediction, hold, output_scale):
    y, prediction, hold = np.asarray(y),np.asarray(prediction),np.asarray(hold,dtype=int)
    scale = np.asarray(output_scale)
    if len(hold)==0 or y.shape!=prediction.shape or scale.shape!=(len(OUTPUT_NAMES),):
        raise ValueError('Invalid held-out scoring arrays or scales')
    if not np.isfinite(prediction).all() or not np.isfinite(scale).all() or np.any(scale<=0):
        raise ValueError('Invalid prediction or output scale')
    err = prediction[hold] - y[hold]
    return dict(gap_NMSE=float(np.mean((err/scale)**2)),
                gap_RMSE=np.sqrt(np.mean(err**2, axis=0)).tolist(),
                gap_channel_NMSE=np.mean((err/scale)**2, axis=0).tolist(),
                channels=OUTPUT_NAMES, RMSE_units=OUTPUT_UNITS, heldout_points=len(hold))
