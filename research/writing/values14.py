from pathlib import Path
import numpy as np,pandas as pd
from functools import lru_cache
from decimal import Decimal, ROUND_HALF_UP
import os
if not os.getenv('BGM_PRIVATE_ROOT'):
    raise SystemExit('Set BGM_PRIVATE_ROOT to the private input directory outside Git.')
base=Path(os.environ['BGM_PRIVATE_ROOT']).expanduser().resolve(strict=True)
if any((p/'.git').exists() for p in (base,*base.parents)):
    raise SystemExit('Keep private inputs and figure outputs outside Git.')
private_output=Path(os.getenv('BGM_PRIVATE_OUTPUT',str(base/'figures_anonymous'))).expanduser().resolve()
if any((p/'.git').exists() for p in (private_output,*private_output.parents)):
    raise SystemExit('Choose a private output directory outside Git.')

s=pd.read_csv(base/'analysis_b/summary.csv')
d=pd.read_csv(base/'analysis_b/paired.csv')

fees=np.array([.3625,.725,1.0875,1.45])
def sel(frame,fee=1.45,b=16,stride=1):
 return frame[np.isclose(frame.setup,fee)&np.isclose(frame.budget_max,b)&(frame.stride==stride)]
@lru_cache(None)
def row(arm,profile='SH',fee=1.45,b=16,stride=1):
 p=sel(s,fee,b,stride)
 profiles=['S','H'] if profile=='SH' else [profile]
 p=p[p.profile.isin(profiles)&(p.arm==arm)]
 assert len(p)==len(profiles),(arm,profile,fee,b,stride)
 vals=p.mean(numeric_only=True)
 for k in p.columns:
    if k.endswith('_total') or k=='n':vals[k]=p[k].sum()
 return vals
@lru_cache(None)
def diff(a,y='cost',ref='G',p='SH',fee=1.45,b=16):
 z=d[(d['first']==a)&(d['second']==ref)&(d.profile==p)&(d.metric==y)&np.isclose(d.fee,fee)&np.isclose(d.budget,b)]
 assert len(z)==1,(a,y,ref,p,fee,b)
 return z.iloc[0]
def f(x,nd=2):
 if abs(x)<.0000001:x=0
 return format(x,f',.{nd}f').replace('-','−')
def ci(*a,nd=2,**k):
 z=diff(*a,**k)
 return f(z.lo,nd)+' to '+f(z.hi,nd)
def mdrow(*a):return '| '+' | '.join(str(v) for v in a)+' |'
