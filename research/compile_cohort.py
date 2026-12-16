"""Compile complete cohorts only, without touching the frozen trial wrappers."""
from pathlib import Path
import sys,subprocess,datetime,time,os
root=Path(__file__).resolve().parent
mode={'holdout':['adaptive','adaptiveH'],'futureH2':['adaptiveH'],'factorial':['tuned','tunedH'],'rawcheck':['observed1','observed2']}
def run(d,script,*args):
    print(datetime.datetime.now().isoformat(timespec='seconds'),script,args,flush=True)
    subprocess.run([sys.executable,'-B','-u','-X','utf8',script,*args],cwd=root/d,check=True)
def wait(cond,name,maxm=75):
    end=time.time()+60*maxm
    while not cond():
        if time.time()>end:raise TimeoutError(name)
        time.sleep(12)
    print('Complete',name,flush=True)
def entry(d):
    full=lambda:all(len(list((root/d/'records'/m).glob('block*/*.json')))==720 for m in mode[d])
    wait(full,d)
    for m in mode[d]:
        run(d,'audit_budget14.py','compile',m)
    if d=='holdout':
        run(d,'score.py','--base')
        wait(lambda:(root/'holdout_fixed/cycle.csv').exists() and (root/'holdout_fixed/K_validation.zip').exists(),'K')
        run(d,'score.py')
    elif d=='futureH2':
        wait(lambda:(root/'holdout/effects.csv').exists(),'primary')
        run('cutoffs','compare.py')
        run('writing','plot_decision.py')
    elif d=='factorial':
        wait(lambda:(root/'holdout/effects.csv').exists(),'primary')
        run(d,'compare_weights.py')
    else:
        wait(lambda:(root/'cutoffs/profile_differences.csv').exists(),'futureH2')
        run(d,'compare_inputs.py')
    print('Finished',d,flush=True)
if __name__=='__main__':entry(sys.argv[1])