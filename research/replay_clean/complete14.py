"""Run every check once the three complete cohorts have been written."""
from pathlib import Path
import subprocess,sys,os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
base=Path(__file__).resolve().parent
os.chdir(base)
def run(cmd):
    print(cmd,flush=True)
    subprocess.run([sys.executable,'-X','utf8','-B','-u',*cmd.split()],check=True)
for key in ['fixed','adaptive','adaptiveH']:
 assert len(list((base/'records'/key).glob('block*/*.json')))==720
for key in ['fixed','adaptive','adaptiveH']:
 run('audit_budget14.py compile '+key)
 run('analyse_budget14.py '+key)
run('components.py')
