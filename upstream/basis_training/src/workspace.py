
from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[2])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp

def runtime_workspace():
    return _sp.local("basis_training")
