"""Run the companion repository's synthetic checks without any industrial input."""
import os, sys, subprocess, argparse, hashlib, json, gzip
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

def confirm_files():
    paths = set()
    for entry in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, relative = entry.split("  ", 1)
        path = (ROOT / relative).resolve()
        assert path.is_relative_to(ROOT) and path.is_file() and path not in paths, relative
        paths.add(path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative
    print(f"Verified {len(paths)} files against SHA256SUMS.", flush=True)

def additional_ledgers():
    research = ROOT / "research"
    ledgers = json.loads((research / "synthetic_ledgers.json").read_text(encoding="utf8"))
    for path, count in ledgers.items():
        checks = Counter()
        with gzip.open(research / path, "rt", encoding="utf8") as src:
            for line in src:
                r = json.loads(line)
                assert r["profile"] == "S" and r["econ_cost"] >= 0, path
                assert r["budget_overrun_attempts"] == 0, path
                checks[r["arm"]] += 1
        assert sum(checks.values()) == count
        print(f"{path}    {count} synthetic runs", flush=True)

def run(path, *args):
    f = ROOT / path
    print("\nChecking", path, *args, flush=True)
    subprocess.run([sys.executable, "-B", "-X", "utf8", f.name, *args], cwd=f.parent, env=ENV, check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Check file hashes, selection and synthetic comparisons.")
    parser.add_argument("--training", action="store_true", help="Also check training modules. Requires PyTorch.")
    parser.add_argument("--workers", type=int, default=0, help="Optionally repeat every synthetic search in 1 to 32 worker processes.")
    arg = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to preserve scientific assertions.")
    if arg.workers < 0 or arg.workers > 32:
        parser.error("The worker count must be between 1 and 32, or 0 to skip.")
    confirm_files()
    if arg.quick:
        run("simulation/run.py", "--quick")
    else:
        run("simulation/run.py")
        additional_ledgers()
        for path in ["field/test_synthetic.py", "thermal_check/verify.py", "legacy_fig/verify_fig4_fig6.py",
                     "motif/verify_motif.py", "portable/cycle.py", "event_b/verify_event14.py",
                     "event_b/verify_flow14.py", "event_b/verify_matched14.py", "event_b/verify_filter14.py"]:
            run("research/" + path)
        run("research/solver/check.py", "--milp", "--example")
    if arg.training:
        run("upstream/check_algorithms.py")
    if arg.workers:
        run("research/reproduction/search_repeat.py", "--workers", str(arg.workers))
    confirm_files()
    print("All requested simulation checks passed.")

if __name__ == "__main__":
    main()
