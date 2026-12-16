"""Differentiable native algebraic readout for coupled Rankine monitoring.

The seven heads are jointly reconstructed monitoring coordinates, NOT a
minimal ODE state. In particular turbine port pressures are not replaced by
the reheater/chamber internal pressures. No observed target is read here.

Native equations: +RankineCycle/Turbine.ssc (smoothed Stodola, isentropic
enthalpy drop) and SaturatedFluidChamber.ssc (saturated temperature/mass).
Property interpolation is the original Simscape linear normalized-u table.
All public arrays use SI: Pa, K, kg/s, W, kg, J/kg, J/(kg K).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Mapping
import json

import torch
from torch import nn


HEAD_NAMES = ("pR", "TR", "pLPin", "TLPin", "pLPout", "pC", "LC")
OUTPUT_NAMES = HEAD_NAMES + ("mLPin", "PfluidLP", "TC")
HEAD_UNITS = ("Pa", "K", "Pa", "K", "Pa", "Pa", "1")
OUTPUT_UNITS = HEAD_UNITS + ("kg/s", "W", "K")


@dataclass(frozen=True)
class ReadoutConstants:
    p_A_nominal: float
    p_B_nominal: float
    mdot_nominal: float
    v_A_nominal: float
    isentropic_efficiency: float
    mechanical_efficiency: float
    area_A: float
    area_B: float
    condenser_volume: float
    # These are fixed private constants of the original Turbine.ssc.
    reversal_pressure_ratio: float = 0.999
    efficiency_exponent: float = 2.0

    def __post_init__(self):
        if not (0 < self.p_B_nominal < self.p_A_nominal):
            raise ValueError("Invalid native nominal pressure ratio")
        if not (0 < self.reversal_pressure_ratio < 1):
            raise ValueError("Invalid native reversal smoothing threshold")
        if any(v <= 0 for v in asdict(self).values()):
            raise ValueError("Readout constants must be positive")


def constants_from_native_parameters(path, *, resolved_pipe_area_m2):
    """Read original mask parameters; the exported workspace pipe_area is explicit.

    Expressions are not eval'ed and no experimental trajectory is used to
    calibrate constants. Unsupported native units/expressions fail visibly.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    lp = doc["low_pressure_turbine"]["dialog_parameters"]
    con = doc["condenser"]["dialog_parameters"]

    def numeric(name, unit, scale=1.0):
        if lp.get(name + "_unit", unit) != unit:
            raise ValueError("Unexpected native unit for " + name)
        return float(lp[name]) * scale

    def area(name):
        expr = lp[name].replace(" ", "")
        if lp[name + "_unit"] != "m^2":
            raise ValueError("Area must be exported in m^2")
        if expr == "pipe_area":
            return float(resolved_pipe_area_m2)
        if expr == "pipe_area*2":
            return 2 * float(resolved_pipe_area_m2)
        return float(expr)

    return ReadoutConstants(
        p_A_nominal=numeric("p_A_nominal", "MPa", 1e6),
        p_B_nominal=numeric("p_B_nominal", "MPa", 1e6),
        mdot_nominal=numeric("mdot_nominal", "kg/s"),
        v_A_nominal=numeric("v_A_nominal", "m^3/kg"),
        isentropic_efficiency=numeric("isentropic_efficiency", "1"),
        mechanical_efficiency=numeric("mechanical_efficiency", "1"),
        area_A=area("area_A"), area_B=area("area_B"),
        condenser_volume=float(con["condenser_volume"]),
    )


class NativeTableEOS(nn.Module):
    """Piecewise bilinear native table, including differentiable inverses.

    Values and one-sided local derivatives match linear tablelookup. Cells
    are selected discretely, as in the source table; gradients within a cell
    propagate through pressure and the inverted property. No clamping of
    thermodynamic values is used to hide an invalid proposal.
    """
    def __init__(self, path, *, dtype=torch.float64, device=None):
        super().__init__()
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        tables = doc.get("tables", doc)

        def tensor(x):
            return torch.as_tensor(x, dtype=dtype, device=device)

        self.register_buffer("p", tensor(tables["p_TLU"]).flatten() * 1e6)
        self.register_buffer("z", torch.cat([
            tensor(tables["unorm_liq"]).flatten(),
            tensor(tables["unorm_vap"]).flatten()]))
        self.nliq = len(tables["unorm_liq"])
        for name, factor in (("v", 1.0), ("T", 1.0), ("s", 1000.0)):
            self.register_buffer(name + "_grid", torch.cat([
                tensor(tables[name + "_liq"]), tensor(tables[name + "_vap"])
            ], dim=0) * factor)
        self.register_buffer("u_liq", tensor(tables["u_sat_liq"]).flatten()*1000)
        self.register_buffer("u_vap", tensor(tables["u_sat_vap"]).flatten()*1000)
        self.umin, self.umax = float(tables["u_min"])*1000, float(tables["u_max"])*1000
        if not (bool(torch.all(torch.diff(self.p) > 0)) and
                bool(torch.all(torch.diff(self.z) > 0))):
            raise ValueError("Native EOS axes must increase strictly")

    @staticmethod
    def _require(condition, message):
        if not bool(torch.all(condition).detach()):
            raise ValueError(message)

    def _pressure(self, pressure):
        self._require(torch.isfinite(pressure) & (pressure >= self.p[0]) &
                      (pressure <= self.p[-1]), "pressure_outside_native_EOS")
        j = torch.searchsorted(self.p, pressure.contiguous(), right=True)-1
        j = j.clamp(0, self.p.numel()-2)
        w = (pressure-self.p[j])/(self.p[j+1]-self.p[j])
        return j, w

    def _profile(self, pressure, name):
        j, w = self._pressure(pressure.flatten())
        grid = getattr(self, name + "_grid")
        return grid[:, j].T*(1-w[:, None]) + grid[:, j+1].T*w[:, None]

    def sat_energies(self, pressure):
        j, w = self._pressure(pressure)
        return ((1-w)*self.u_liq[j]+w*self.u_liq[j+1],
                (1-w)*self.u_vap[j]+w*self.u_vap[j+1])

    def energy_from_normalized(self, pressure, z):
        ul, uv = self.sat_energies(pressure)
        return torch.where(z <= 0, self.umin+(z+1)*(ul-self.umin),
               torch.where(z >= 1, self.umax+(z-2)*(self.umax-uv),
                           ul+z*(uv-ul)))

    def normalized_from_energy(self, pressure, u):
        ul, uv = self.sat_energies(pressure)
        self._require(torch.isfinite(u) & (u >= self.umin) & (u <= self.umax),
                      "energy_outside_native_EOS")
        return torch.where(u <= ul, (u-self.umin)/(ul-self.umin)-1,
               torch.where(u >= uv, (u-self.umax)/(self.umax-uv)+2,
                           (u-ul)/(uv-ul)))

    def lookup(self, pressure, z, name):
        shape = pressure.shape
        z = torch.broadcast_to(z, shape).flatten()
        self._require(torch.isfinite(z) & (z >= self.z[0]) & (z <= self.z[-1]),
                      "normalized_energy_outside_native_EOS")
        prof = self._profile(pressure, name)
        i = (torch.searchsorted(self.z, z.contiguous(), right=True)-1).clamp(0, len(self.z)-2)
        f = (z-self.z[i])/(self.z[i+1]-self.z[i])
        lo = prof.gather(1, i[:, None]).squeeze(1)
        hi = prof.gather(1, (i+1)[:, None]).squeeze(1)
        return (lo+(hi-lo)*f).reshape(shape)

    def inverse(self, pressure, value, name, *, vapor_only=False):
        shape = pressure.shape
        prof = self._profile(pressure, name)
        axis = self.z
        if vapor_only:
            prof, axis = prof[:, self.nliq:], axis[self.nliq:]
        val = torch.broadcast_to(value, shape).flatten()
        self._require(torch.isfinite(val) & (val >= prof[:, 0]) & (val <= prof[:, -1]),
                      name + "_outside_native_EOS_inverse")
        # Monotone native profiles may include saturation plateaus. Reject
        # a flat selected interval rather than divide by zero.
        i = ((prof <= val[:, None]).sum(1)-1).clamp(0, len(axis)-2)
        lo = prof.gather(1, i[:, None]).squeeze(1)
        hi = prof.gather(1, (i+1)[:, None]).squeeze(1)
        self._require(hi > lo, name + "_inverse_not_identifiable")
        z = axis[i] + (val-lo)/(hi-lo)*(axis[i+1]-axis[i])
        return z.reshape(shape)

    def vapor_from_pT(self, pressure, temperature):
        # Temperature does not identify internal energy in the saturation
        # plateau; this inlet readout is explicitly for superheated steam.
        sat = self.lookup(pressure, torch.ones_like(pressure), "T")
        self._require(temperature > sat, "LP_inlet_not_superheated")
        z = self.inverse(pressure, temperature, "T", vapor_only=True)
        return dict(z=z, u=self.energy_from_normalized(pressure, z),
                    v=self.lookup(pressure, z, "v"), s=self.lookup(pressure, z, "s"))


class CoupledReadout(nn.Module):
    """Callback ``readout(case, shared_state[T,7]) -> prediction[T,10]``.

    ``case`` supplies no truth arrays to the readout. If metadata declares
    head_names, their order must match HEAD_NAMES. Constants are fixed from
    the native model at construction, not fitted to any source or D target.
    """
    def __init__(self, eos_path, constants: ReadoutConstants | Mapping,
                 *, dtype=torch.float64, device=None):
        super().__init__()
        self.eos = NativeTableEOS(eos_path, dtype=dtype, device=device)
        self.constants = constants if isinstance(constants, ReadoutConstants) else ReadoutConstants(**constants)

    def diagnostics(self, q):
        if q.ndim != 2 or q.shape[1] != len(HEAD_NAMES):
            raise ValueError("Expected T by 7 shared monitoring coordinates")
        if q.dtype != self.eos.p.dtype or q.device != self.eos.p.device:
            raise ValueError("Readout and shared_state dtype/device must match")
        NativeTableEOS._require(torch.isfinite(q), "Nonfinite shared monitoring state")
        pR, TR, pA, TA, pB, pC, level = q.unbind(-1)
        NativeTableEOS._require((pA > pB) & (pB > 0), "LP_forward_pressure_ratio_required")
        NativeTableEOS._require((level >= 0) & (level <= 1), "condenser_level_outside_0_1")
        self.eos._pressure(pR)
        self.eos.vapor_from_pT(pR, TR)  # validates the reheater monitoring domain
        inlet = self.eos.vapor_from_pT(pA, TA)
        c = self.constants
        k2 = (c.mdot_nominal**2*c.v_A_nominal/c.p_A_nominal /
              (1-(c.p_B_nominal/c.p_A_nominal)**c.efficiency_exponent))
        kt2 = k2*(1-c.reversal_pressure_ratio**c.efficiency_exponent)
        a = kt2*pA/inlet["v"]
        b = k2*(1-(pB/pA)**c.efficiency_exponent)*pA/inlet["v"]
        # Stable exact positive solution of m*sqrt(m^2+a)=b.
        massflow = torch.sqrt(2*b.square()/(torch.sqrt(a.square()+4*b.square())+a))
        zisen = self.eos.inverse(pB, inlet["s"], "s")
        uisen = self.eos.energy_from_normalized(pB, zisen)
        visen = self.eos.lookup(pB, zisen, "v")
        htA = inlet["u"]+pA*inlet["v"] + 0.5*inlet["v"].square()*(massflow/c.area_A).square()
        htBisen = uisen+pB*visen + 0.5*visen.square()*(massflow/c.area_B).square()
        dhisen = htA-htBisen
        NativeTableEOS._require(dhisen > 0, "LP_isentropic_enthalpy_drop_nonpositive")
        power = massflow*c.isentropic_efficiency*dhisen
        zero, one = torch.zeros_like(pC), torch.ones_like(pC)
        TC = self.eos.lookup(pC, zero, "T")
        vl = self.eos.lookup(pC, zero, "v")
        vv = self.eos.lookup(pC, one, "v")
        NativeTableEOS._require((vl > 0) & (vv > 0), "Condenser volume property nonpositive")
        ml = level*c.condenser_volume/vl
        mv = (1-level)*c.condenser_volume/vv
        ul, uv = self.eos.sat_energies(pC)
        return dict(mLPin=massflow, PfluidLP=power, TC=TC,
                    power_static=massflow*c.isentropic_efficiency*(inlet["u"]+pA*inlet["v"]-uisen-pB*visen),
                    power_kinetic=massflow*c.isentropic_efficiency*0.5*((inlet["v"]*massflow/c.area_A).square()-(visen*massflow/c.area_B).square()),
                    condenser_mass=ml+mv, condenser_liquid_mass=ml,
                    condenser_vapor_mass=mv, condenser_energy=ml*ul+mv*uv,
                    uLPin=inlet["u"], vLPin=inlet["v"], sLPin=inlet["s"],
                    uLPout_isentropic=uisen, delta_h_isentropic=dhisen,
                    stodola_a=a, stodola_b=b)

    def forward(self, case, shared_state):
        metadata = getattr(case, "metadata", {}) if case is not None else {}
        if "head_names" in metadata and tuple(metadata["head_names"]) != HEAD_NAMES:
            raise ValueError("Case monitoring head order differs from native readout")
        d = self.diagnostics(shared_state)
        return torch.cat((shared_state, torch.stack((d["mLPin"], d["PfluidLP"], d["TC"]), dim=-1)), dim=-1)
