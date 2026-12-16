"""External inputs and output directories for the synthetic training pipeline."""
from __future__ import annotations
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
LOCAL = Path(os.environ.get("MAINT_SIM_ROOT", str(Path.home()/".maintenance-sim"))).expanduser()
if not LOCAL.is_absolute():
    raise ValueError("MAINT_SIM_ROOT must be absolute")
LOCAL = LOCAL.resolve()
if LOCAL.is_relative_to(CODE.parent):
    raise ValueError("Choose a working directory outside the repository")

def local(*parts: str) -> Path:
    p=(LOCAL.joinpath(*parts)).resolve()
    if not p.is_relative_to(LOCAL):
        raise ValueError("Invalid simulation directory")
    return p

def nominal_efficiency() -> float:
    value = os.environ.get("MAINT_SIM_ETA_HP")
    if not value:
        raise RuntimeError("Set MAINT_SIM_ETA_HP using the nominal efficiency of the local synthetic model")
    efficiency = float(value)
    if not 0.0 < efficiency <= 1.0:
        raise ValueError("MAINT_SIM_ETA_HP must be a fraction in (0,1]")
    return efficiency
