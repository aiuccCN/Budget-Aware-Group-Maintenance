"""Windowed local laws with separate fitted coefficients and validation gates."""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[2])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp


from copy import deepcopy
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear

from .data import json_read, sha256
from .native_estimation import _fingerprint
from .rep_assets import source_module

CORE_SOURCES = ('RH_heat', 'RH_resistance', 'RH_res_in', 'RH_res_out', 'LP_eta', 'LP_flow')
BASE_CHANNELS = ('R_p_I', 'R_T_I', 'R_A_p', 'R_B_p', 'R_mdot_A', 'R_mdot_B',
                 'LP_A_p', 'LP_T_A', 'LP_B_p', 'LP_mdot_A', 'LP_fluid_power', 'C_p_I', 'C_L')
CHANNELS = BASE_CHANNELS[:6] + ('R_wall_T', 'R_Q_H') + BASE_CHANNELS[6:]
OBSERVABLE_CHANNELS = BASE_CHANNELS + ('R_T_A', 'R_T_B', 'R_T_F')
OBSERVABLE_ZP_CHANNELS = tuple(c for c in OBSERVABLE_CHANNELS if c != 'LP_fluid_power') + ('Z_P',)
DIFF_PRESSURE_CHANNELS = ('R_dp_in', 'R_dp_out')
ZP_RAW_CHANNELS = ('Super_p_I', 'Super_T_I', 'HP_A_p', 'HP_B_p', 'HP_mdot_A', 'load_power_MW')
FORBIDDEN = {'truth', 'theta_true', 'ground_truth', 'source_label', 'degradation', 'y_clean'}


def _settings(config):
    config = config or {}
    settings = dict(config.get('c4', {}).get('relations', {}))
    for key in ('monitor_mode', 'relation_window_s', 'maximum_gap_steps', 'fit_fraction',
                'threshold_quantile', 'minimum_relative_gate', 'active_fraction', 'power_origin'):
        if key in config:
            settings[key] = config[key]
    return settings


_READOUT_CACHE = {}


def _readout(config):
    assets = config.get('assets_manifest', _sp.local('relations','configs','c2_assets.json'))
    registry = json_read(assets) if isinstance(assets, (str, Path)) else assets
    entry = registry['assets']['coupled']
    cache_key = (str(entry['eos']), str(entry['native_parameters']), str(entry['decoder_module']))
    if cache_key in _READOUT_CACHE:
        return _READOUT_CACHE[cache_key]
    for key in ('eos', 'decoder_module', 'native_parameters'):
        expected = entry.get('sha256', {}).get(entry[key])
        if expected and sha256(entry[key]) != expected:
            raise ValueError('Coupled native asset hash changed: ' + key)
    mod = source_module(entry['decoder_module'])
    pars = json_read(entry['native_parameters'])
    constants = mod.constants_from_native_parameters(entry['native_parameters'],
        resolved_pipe_area_m2=pars['resolved_known_original_parameters']['pipe_area_m2'])
    ro = mod.CoupledReadout(entry['eos'], constants, device='cpu')
    _READOUT_CACHE[cache_key] = ro
    return ro


def _volume(config):
    assets = config.get('assets_manifest', _sp.local('relations','configs','c2_assets.json'))
    registry = json_read(assets) if isinstance(assets, (str, Path)) else assets
    data = json_read(registry['assets']['coupled']['native_parameters'])
    return float(data['resolved_known_original_parameters']['reheater_volume_m3'])


def _lp_relation_terms(readout, pressure_in, temperature_in, pressure_out):
    """Evaluate the registered LP laws without unrelated condenser states."""
    import torch
    pA,TA,pB=(torch.as_tensor(value,dtype=torch.float64)
              for value in (pressure_in,temperature_in,pressure_out))
    if not bool(torch.all((pA>pB)&(pB>0))):
        raise ValueError('LP_forward_pressure_ratio_required')
    inlet=readout.eos.vapor_from_pT(pA,TA)
    c=readout.constants
    k2=(c.mdot_nominal**2*c.v_A_nominal/c.p_A_nominal /
        (1-(c.p_B_nominal/c.p_A_nominal)**c.efficiency_exponent))
    kt2=k2*(1-c.reversal_pressure_ratio**c.efficiency_exponent)
    a=kt2*pA/inlet['v']
    b=k2*(1-(pB/pA)**c.efficiency_exponent)*pA/inlet['v']
    flow=torch.sqrt(2*b.square()/(torch.sqrt(a.square()+4*b.square())+a))
    zisen=readout.eos.inverse(pB,inlet['s'],'s')
    uisen=readout.eos.energy_from_normalized(pB,zisen)
    visen=readout.eos.lookup(pB,zisen,'v')
    static=flow*c.isentropic_efficiency*(inlet['u']+pA*inlet['v']-uisen-pB*visen)
    kinetic=flow*c.isentropic_efficiency*.5*((inlet['v']*flow/c.area_A).square()
        -(visen*flow/c.area_B).square())
    return {name:value.detach().numpy() for name,value in
            dict(mLPin=flow,power_static=static,power_kinetic=kinetic).items()}


def relation_design(observation, config=None, *, readout=None):
    """Produce window-average relation rows without filling missing sensors.

    The observable mode recovers heat by the integral energy balance. Registered
    simulation heat/temperature sensors are an explicitly separate comparator.
    Every relation row spans original adjacent samples in a complete window.
    """
    config = config or {}
    settings = _settings(config)
    mode = settings.get('monitor_mode', 'simulation_registered')
    if mode not in ('simulation_registered', 'observable', 'observable_zp'):
        raise ValueError('Unknown local monitoring mode')
    if FORBIDDEN & observation.keys():
        raise ValueError('Private truth is forbidden at the relation interface')
    names = list(observation['output_names'])
    required = (CHANNELS if mode == 'simulation_registered'
                else OBSERVABLE_ZP_CHANNELS if mode == 'observable_zp'
                else OBSERVABLE_CHANNELS)
    use_diff_taps = mode in ('observable', 'observable_zp') and set(DIFF_PRESSURE_CHANNELS) <= set(names)
    if use_diff_taps:
        required = tuple(dict.fromkeys((*required, *DIFF_PRESSURE_CHANNELS)))
    missing = set(required) - set(names)
    if missing:
        raise ValueError('Missing registered local channels: ' + str(sorted(missing)))
    times = np.asarray(observation['t'], float)
    y = np.asarray(observation['y'], float)
    mask = np.asarray(observation.get('mask', np.isfinite(y)), bool)
    positions = [names.index(name) for name in required]
    valid = mask[:, positions].all(axis=1) & np.isfinite(y[:, positions]).all(axis=1)
    if valid.sum() < 4 or np.any(np.diff(times) <= 0):
        raise ValueError('Four finite local observations on an increasing grid required')
    v = {name: y[:, names.index(name)] for name in required}
    readout = readout or _readout(config)
    import torch
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float64)
    ids = np.flatnonzero(valid)
    with torch.no_grad():
        d = _lp_relation_terms(readout,v['LP_A_p'][ids],v['LP_T_A'][ids],v['LP_B_p'][ids])
        internal = readout.eos.vapor_from_pT(tensor(v['R_p_I'][ids]), tensor(v['R_T_I'][ids]))
        specific_volume = internal['v'].numpy()
        if mode in ('observable', 'observable_zp'):
            inlet = readout.eos.vapor_from_pT(tensor(v['R_A_p'][ids]), tensor(v['R_T_A'][ids]))
            outlet = readout.eos.vapor_from_pT(tensor(v['R_B_p'][ids]), tensor(v['R_T_B'][ids]))
            enthalpy_in = inlet['u'].numpy() + v['R_A_p'][ids] * inlet['v'].numpy()
            enthalpy_out = outlet['u'].numpy() + v['R_B_p'][ids] * outlet['v'].numpy()
            storage = _volume(config) * internal['u'].numpy() / specific_volume
    mi, mo = v['R_mdot_A'][ids], v['R_mdot_B'][ids]
    flow = (np.abs(mi) + np.abs(mo)) / 2
    delta_temperature = ((v['R_wall_T'] if mode == 'simulation_registered' else v['R_T_F'])[ids]
                         - v['R_T_I'][ids])
    heat_features = np.column_stack((delta_temperature, delta_temperature * np.maximum(flow, 1e-12)**.8))
    resistance_in = np.column_stack((mi * specific_volume, mi * np.abs(mi) * specific_volume))
    resistance_out = np.column_stack((mo * specific_volume, mo * np.abs(mo) * specific_volume))
    gain = np.divide(v['LP_mdot_A'][ids], d['mLPin'])
    power = gain * d['power_static'] + gain**3 * d['power_kinetic']
    instantaneous_features = dict(RH_heat=heat_features, RH_res_in=resistance_in,
        RH_res_out=resistance_out, RH_resistance=resistance_in + resistance_out,
        LP_flow=d['mLPin'][:, None], LP_eta=power[:, None], temperature_consistency=np.ones((len(ids), 1)))
    dp_in = v['R_dp_in'][ids] if use_diff_taps else (v['R_A_p'][ids] - v['R_p_I'][ids])
    dp_out = v['R_dp_out'][ids] if use_diff_taps else (v['R_p_I'][ids] - v['R_B_p'][ids])
    power_target = v['Z_P'][ids] if mode == 'observable_zp' else v['LP_fluid_power'][ids]
    instantaneous_targets = dict(RH_res_in=dp_in,
        RH_res_out=dp_out,
        RH_resistance=dp_in + dp_out,
        LP_flow=v['LP_mdot_A'][ids], LP_eta=power_target,
        temperature_consistency=v['R_T_I'][ids]-v['LP_T_A'][ids])
    if mode == 'simulation_registered':
        instantaneous_targets['RH_heat'] = v['R_Q_H'][ids]
    window = float(settings.get('relation_window_s', 500.))
    max_gap = float(settings.get('maximum_gap_steps', 2.)) * float(np.median(np.diff(times)))
    if window <= 0 or max_gap <= 0:
        raise ValueError('Positive relation window and gap limit required')
    endings = np.arange(times[0] + window, times[-1] + 1e-9, window)
    if not len(endings):
        endings = np.array([times[-1]])
    result = dict(t=[], start_s=[], features={k: [] for k in instantaneous_features},
        targets={k: [] for k in instantaneous_features}, monitor_mode=mode,
        differential_pressure_origin='registered_differential_pressure_transmitters' if use_diff_taps else 'absolute_pressure_subtraction',
        heat_target_origin='registered_simulation_heat_sensor' if mode == 'simulation_registered'
        else 'integral_energy_balance_from_registered_sensors',
        power_target_origin=('gross_shaft_minus_healthy_HP_contrast_Z_P' if mode == 'observable_zp'
                             else settings.get('power_origin', 'registered_simulation_fluid_power')))
    for end in endings:
        use = np.flatnonzero((times[ids] >= max(times[0], end-window)) & (times[ids] <= end))
        if len(use) < 2 or np.any(np.diff(times[ids[use]]) > max_gap):
            continue
        t = times[ids[use]]
        duration = float(t[-1]-t[0])
        if duration <= 0:
            continue
        result['t'].append(float(t[-1])); result['start_s'].append(float(t[0]))
        for key, values in instantaneous_features.items():
            result['features'][key].append(np.trapezoid(values[use], t, axis=0)/duration)
            if key == 'RH_heat' and mode in ('observable', 'observable_zp'):
                flux = mo[use]*enthalpy_out[use]-mi[use]*enthalpy_in[use]
                target = (storage[use[-1]]-storage[use[0]]+np.trapezoid(flux, t))/duration
            else:
                target = np.trapezoid(instantaneous_targets[key][use], t)/duration
            result['targets'][key].append(target)
    if not result['t']:
        raise ValueError('No complete local relation windows')
    result['t'] = np.asarray(result['t'])
    result['start_s'] = np.asarray(result['start_s'])
    result['features'] = {k: np.asarray(v) for k, v in result['features'].items()}
    result['targets'] = {k: np.asarray(v) for k, v in result['targets'].items()}
    return result


def _fit(x, y, *, positive=True):
    scale = np.sqrt(np.mean(x*x, axis=0))
    if np.any(scale <= 0):
        raise ValueError('Unexcited relation design')
    xs = x / scale
    rank, condition = int(np.linalg.matrix_rank(xs)), float(np.linalg.cond(xs))
    if rank < x.shape[1] or condition > 1e8:
        raise ValueError('Healthy coupled calibration lacks load excitation')
    fit = lsq_linear(xs, y, bounds=(0, np.inf) if positive else (-np.inf, np.inf))
    if not fit.success:
        raise RuntimeError('Healthy relation fit did not converge')
    return fit.x/scale, dict(rank=rank, condition_number=condition, n_rows=len(y))


def calibrate_relations(healthy_observations, config=None):
    """Fit coefficients on healthy training observations; keep provisional gates."""
    config = dict(config or {})
    observations = list(healthy_observations)
    if not observations:
        raise ValueError('Healthy coupled calibration required')
    for observation in observations:
        if observation.get('role', 'train') != 'train':
            raise ValueError('Coefficient calibration requires training observations')
    readout = _readout(config)
    designs = [relation_design(obs, config, readout=readout) for obs in observations]
    result = dict(schema_version=2, plant='coupled', calibration_source='healthy_training',
        config=config, monitor_mode=designs[0]['monitor_mode'], relations={}, threshold_source='training_provisional',
        training_fingerprints=[_fingerprint({'t':obs['t'], 'y':np.where(obs['mask'],obs['y'],0)}) for obs in observations])
    result['monitor_scales'] = {}
    for name in observations[0]['output_names']:
        values = np.concatenate([np.asarray(obs['y'])[:,obs['output_names'].index(name)]
                                 [np.asarray(obs['mask'])[:,obs['output_names'].index(name)]]
                                 for obs in observations])
        floor_scale = max(float(np.mean(np.abs(values)))*1e-6, 1e-9)
        result['monitor_scales'][name] = max(float(np.std(values)), floor_scale)
    floor = float(_settings(config).get('minimum_relative_gate', .02))
    for source in designs[0]['features']:
        x = np.vstack([d['features'][source] for d in designs])
        y = np.concatenate([d['targets'][source] for d in designs])
        coefficients, quality = _fit(x, y, positive=source != 'temperature_consistency')
        scale = max(float(np.sqrt(np.mean(y*y))), 1. if source == 'temperature_consistency' else 1e-12)
        residual = (y-x@coefficients)/scale
        result['relations'][source] = dict(coefficients=coefficients.tolist(), scale=scale,
            threshold=max(float(np.quantile(np.abs(residual), .99)), floor),
            training_rmse=float(np.sqrt(np.mean(residual**2))), **quality)
    result['fingerprint'] = _fingerprint(result)
    return result


def calibrate_relation_thresholds(calibration, validation_observations, *, quantile=.99, noise_fraction=None):
    """Freeze noise-matched gates using healthy validation windows only."""
    observations = list(validation_observations)
    if not observations or not .5 < quantile < 1:
        raise ValueError('Healthy validation observations and a valid quantile required')
    for obs in observations:
        if obs.get('role') != 'validation' or obs.get('healthy') is not True:
            raise ValueError('Local gates require explicitly healthy validation observations')
    out = deepcopy(calibration)
    residuals = {source: [] for source in calibration['relations']}
    for obs in observations:
        design = relation_design(obs, calibration['config'])
        for source, relation in calibration['relations'].items():
            residual = (design['targets'][source]-design['features'][source]@relation['coefficients'])/relation['scale']
            residuals[source].extend(np.abs(residual).tolist())
    floor = float(_settings(calibration['config']).get('minimum_relative_gate', .02))
    for source, values in residuals.items():
        out['relations'][source]['threshold'] = max(float(np.quantile(values, quantile, method='higher')), floor)
        out['relations'][source]['validation_windows'] = len(values)
    out.update(threshold_source='healthy_validation', noise_fraction=noise_fraction,
               threshold_quantile=quantile, validation_histories=len(observations),
               threshold_probability_guarantee=False)
    out.pop('fingerprint', None)
    out['fingerprint'] = _fingerprint(out)
    return out


def evaluate_relations(observation, calibration):
    design = relation_design(observation, calibration['config'])
    series, scores = {}, {}
    fraction = float(_settings(calibration['config']).get('active_fraction', .25))
    for source, relation in calibration['relations'].items():
        prediction = design['features'][source] @ relation['coefficients']
        residual = (design['targets'][source]-prediction)/relation['scale']
        active = np.abs(residual) > relation['threshold']
        denominator = np.maximum(np.abs(prediction), relation['scale']*1e-6)
        series[source] = dict(t=design['t'], start_s=design['start_s'], normalized_residual=residual,
            relative_relation_change=(design['targets'][source]-prediction)/denominator, active=active)
        scores[source] = dict(rms=float(np.sqrt(np.mean(residual**2))), active_fraction=float(np.mean(active)),
            threshold=relation['threshold'], local_failure=bool(np.mean(active) >= fraction))
    rh = any(scores[s]['local_failure'] for s in ('RH_heat', 'RH_res_in', 'RH_res_out'))
    lp = any(scores[s]['local_failure'] for s in ('LP_eta', 'LP_flow'))
    diagnosis = ('RH_local_and_LP_local' if rh and lp else 'RH_local_LP_relations_retained' if rh else
                 'LP_local_RH_relations_retained' if lp else 'local_relations_retained')
    return dict(series=series, scores=scores, relation_diagnosis=diagnosis,
        monitor_mode=design['monitor_mode'], heat_target_origin=design['heat_target_origin'],
        power_target_origin=design['power_target_origin'], calibration_fingerprint=calibration['fingerprint'],
        threshold_source=calibration.get('threshold_source'), source_confirmed=False)


def candidate_relation_penalty(sources, diagnostic):
    """Penalty for observed local failures outside a candidate's declared support."""
    support = dict(RH_heat={'RH_heat'}, RH_resistance={'RH_res_in','RH_res_out','RH_resistance'},
        RH_res_in={'RH_res_in','RH_resistance'}, RH_res_out={'RH_res_out','RH_resistance'},
        LP_flow={'LP_flow'}, LP_eta={'LP_eta'},
        TR={'RH_heat','RH_res_in','RH_res_out','RH_resistance','temperature_consistency'},
        TLPin={'LP_flow','LP_eta','temperature_consistency'})
    if diagnostic.get('monitor_mode') == 'observable_zp':
        support['HP_eta'] = {'LP_eta'}
    allowed = set().union(*(support.get(source, {source}) for source in sources)) if sources else set()
    penalties = []
    for source, value in diagnostic['scores'].items():
        if source not in allowed:
            excess = max(0., value['rms']/max(value['threshold'],1e-12)-1.)
            penalties.append(excess**2)
    return float(np.mean(penalties)) if penalties else 0.


def hp_isentropic_work(super_p, super_T, hp_p_in, hp_p_out, hp_mdot, config=None, *, readout=None):
    """Observable HP isentropic power (W) via adiabatic isenthalpic throttle enthalpy."""
    import torch
    ro = readout or _readout(config or {})
    eos = ro.eos
    with torch.no_grad():
        ps = torch.as_tensor(super_p, dtype=torch.float64).flatten()
        Ts = torch.as_tensor(super_T, dtype=torch.float64).flatten()
        pA = torch.as_tensor(hp_p_in, dtype=torch.float64).flatten()
        pB = torch.as_tensor(hp_p_out, dtype=torch.float64).flatten()
        mdot = np.asarray(hp_mdot, dtype=float).reshape(-1)
        # Clamp noisy sensor perturbations safely inside superheated EOS domain
        p_min = float(eos.p[0]) * 1.0001
        p_max = float(eos.p[-1]) * 0.9999
        ps = ps.clamp(p_min, p_max)
        pA = pA.clamp(p_min, p_max)
        pB = pB.clamp(p_min, p_max)
        sat_s = eos.lookup(ps, torch.ones_like(ps), 'T')
        Ts = torch.maximum(Ts, sat_s + 0.5)
        sup = eos.vapor_from_pT(ps, Ts)
        h_in = sup['u'] + ps * sup['v']
        v_prof = eos._profile(pA, 'v')
        u_prof = eos.energy_from_normalized(pA[:, None], eos.z[None, :])
        h_prof = u_prof + pA[:, None] * v_prof
        h_in_clamped = torch.minimum(torch.maximum(h_in, h_prof[:, 0] + 1.0), h_prof[:, -1] - 1.0)
        idx = ((h_prof <= h_in_clamped[:, None]).sum(1) - 1).clamp(0, len(eos.z) - 2)
        lo = h_prof.gather(1, idx[:, None]).squeeze(1)
        hi = h_prof.gather(1, (idx + 1)[:, None]).squeeze(1)
        zA = eos.z[idx] + (h_in_clamped - lo) / torch.clamp(hi - lo, min=1e-12) * (eos.z[idx + 1] - eos.z[idx])
        sA = eos.lookup(pA, zA, 's')
        s_prof_B = eos._profile(pB, 's')
        sA_clamped = torch.minimum(torch.maximum(sA, s_prof_B[:, 0] + 1e-6), s_prof_B[:, -1] - 1e-6)
        zB = eos.inverse(pB, sA_clamped, 's')
        hB = eos.energy_from_normalized(pB, zB) + pB * eos.lookup(pB, zB, 'v')
        dh_isen = (h_in - hB).numpy()
    return mdot * dh_isen


def compute_zp_series(values_by_name, eta_hp_nominal, config=None, *, readout=None):
    """Gross shaft power minus nominal healthy HP mechanical power (in W)."""
    w_hp = hp_isentropic_work(
        values_by_name['Super_p_I'],
        values_by_name['Super_T_I'],
        values_by_name['HP_A_p'],
        values_by_name['HP_B_p'],
        values_by_name['HP_mdot_A'],
        config=config,
        readout=readout,
    )
    return 1e6 * np.asarray(values_by_name['load_power_MW'], dtype=float).reshape(-1) - float(eta_hp_nominal) * w_hp


def calibrate_healthy_hp_efficiency(healthy_observations, config=None):
    """Fit nominal HP efficiency from observable simulator channels on healthy training histories."""
    config = dict(config or {})
    observations = list(healthy_observations)
    if not observations:
        raise ValueError('Healthy training observations required for Z_P calibration')
    ro = _readout(config)
    req = (*ZP_RAW_CHANNELS, 'LP_A_p', 'LP_T_A', 'LP_B_p', 'LP_mdot_A')
    xs, ys = [], []
    for obs in observations:
        if obs.get('role', 'train') != 'train':
            raise ValueError('Z_P nominal HP efficiency calibration requires training observations only')
        names = list(obs['output_names'])
        missing = set(req) - set(names)
        if missing:
            raise ValueError('Missing observable simulation channels for Z_P calibration: ' + str(sorted(missing)))
        y = np.asarray(obs['y'], float)
        mask = np.asarray(obs.get('mask', np.isfinite(y)), bool)
        pos = [names.index(c) for c in req]
        valid = mask[:, pos].all(axis=1) & np.isfinite(y[:, pos]).all(axis=1)
        if valid.sum() < 10:
            raise ValueError('Insufficient valid rows in healthy training observation for Z_P calibration')
        v = {c: y[valid, names.index(c)] for c in req}
        w_hp = hp_isentropic_work(v['Super_p_I'], v['Super_T_I'], v['HP_A_p'], v['HP_B_p'], v['HP_mdot_A'], config, readout=ro)
        d = _lp_relation_terms(ro, v['LP_A_p'], v['LP_T_A'], v['LP_B_p'])
        gain = np.divide(v['LP_mdot_A'], d['mLPin'])
        w_lp_nom = gain * d['power_static'] + gain ** 3 * d['power_kinetic']
        xs.append(np.column_stack([w_hp, w_lp_nom]))
        ys.append(1e6 * v['load_power_MW'])
    X = np.vstack(xs)
    Y = np.concatenate(ys)
    coef, quality = _fit(X, Y, positive=True)
    pred = X @ coef
    nrmse = float(np.sqrt(np.mean((Y - pred) ** 2)) / max(float(np.std(Y)), 1e-9))
    return dict(
        schema_version=1,
        calibration_source='healthy_training_pure_dcs_power_balance',
        eta_hp_nominal=float(coef[0]),
        lp_mech_factor_nominal=float(coef[1]),
        training_power_balance_nrmse=nrmse,
        pure_observable_dcs_calibration=True,
        unmeasured_shaft_split_used=False,
        **quality,
    )

