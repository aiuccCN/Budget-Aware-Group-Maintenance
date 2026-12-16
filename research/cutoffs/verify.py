"""Regenerate the two inherited cutoffs from the earlier screen, never from validation."""
from pathlib import Path
import json,numpy as np,pandas as pd
p=Path(__file__).resolve().parent
a=pd.read_csv(p/'legacy_inputs.csv')
assert len(a)==a.seed.nunique()==240 and a.eligible.sum()==156
assert np.array_equal(a.seed, np.where(a.block==0,941000,1341000)+31*a.i+7)
for f in ['holdout','futureH2','replay_clean']:
    assert not set(a.seed)&set(pd.read_csv(p.parent/f/'design.csv').seed)
t=a[a.eligible==1].copy()
assert (t.N==46-t.s).all() and (t.N>=2).all() and (t.B>=14.10-1.e-8).all() and (t.B<18.30-1.e-8).all()
assert (t.Gplanned==2).all()
obs=(t.Gstandby+t.Gplanned-t.Dstandby-t.Dplanned).to_numpy()
def split(x):
    values=np.unique(x)
    # First maximizing split in ascending order defers the fewest jobs.
    cuts=np.r_[values[0]-max(1,abs(values[0])),(values[1:]+values[:-1])/2,values[-1]+max(1,abs(values[-1]))]
    savings=(x[:,None]<=cuts).T@obs
    return cuts[savings.argmax()],savings.max(),(savings==savings.max()).sum()
for key,x in [('Time',-t.N),('Reheater',t[['d1','d2']].max(axis=1)),('Difference',t.endLP-t.endRH)]:
    cut,delta,ties=split(x.to_numpy())
    for d in ('replay_clean','holdout','futureH2'):
        actual=json.loads((p.parent/d/'fixed_rules.json').read_text('utf8'))[key]['cut']
        assert abs(cut-actual)<1e-12,(key,cut,actual)
    print(key,cut,'downtime reduction vs all joint in development periods',delta,'optimal cuts',ties)