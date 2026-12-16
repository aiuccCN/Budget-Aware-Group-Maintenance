"""Separate excursions in service from protection flags while offline."""
import os,gzip,json,csv,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
r=Path(__file__).resolve().parent
online={'in_service','in_service_end_interlock'}
def read(fname):
    acc=defaultdict(lambda:np.zeros(6,dtype=int))
    mismatches=[]
    with gzip.open(fname,'rt',encoding='utf8') as f:
        for line in f:
            a=json.loads(line)
            z=a['trace']
            assert len(z)==48
            active=[e for e in z if e[1] in online]
            flagged=sum(e[8] for e in z)
            active_flag=sum(e[8] for e in active)
            blocks=flagged-active_flag
            assert len(active)==a['in_service_steps'] and flagged==a['phys_viol_steps']
            if active_flag!=flagged-a['blocked']:
                mismatches.append((a['arm'],a['profile'],a['seed'],a['setup'],a['budget_max'],active_flag,flagged-a['blocked']))
            ix=(a['arm'],a['profile'],a['setup'],a['budget_max'],a.get('stride',1))
            acc[ix]+=np.array([1,active_flag,len(active),flagged,blocks,a['hardware_interlock_trips']])
    print(fname.name,'mismatching exclusion counts',len(mismatches),mismatches[:2])
    assert len(mismatches)==0
    fields=['arm','profile','setup','budget_max','stride','cycles','in_service_excursions','in_service_periods','flags_all_periods','flags_while_offline','hardware_trips']
    return pd.DataFrame([list(k)+list(v) for k,v in sorted(acc.items())],columns=fields)
def store(y,n):
    p=r/'analysis_b'/n
    if p.exists():pd.testing.assert_frame_equal(y,pd.read_csv(p),check_dtype=False,check_exact=False,atol=1.e-8)
    else:y.to_csv(p,index=False,lineterminator='\n')
a=read(r/'fee_check/records.jsonl.gz')
b=read(r/'audit_records.jsonl.gz' if (r/'audit_records.jsonl.gz').exists() else r/'release14/audit_records.jsonl.gz')
assert len(a)==16
s=pd.read_csv(r/'analysis_b/summary.csv')
keys=['arm','profile','setup','budget_max','stride']
m=s.merge(b,on=keys,validate='1:1',suffixes=('_source',''))
assert len(m)==len(s)==len(b)==135,(len(s),len(b),len(m))
for x,y in [('n','cycles'),('exc_total','in_service_excursions'),('in_service_steps_total','in_service_periods'),('trip_total','hardware_trips')]:assert (m[x]==m[y]).all()
p=a.groupby(['arm','setup'])[['cycles','in_service_excursions','in_service_periods','flags_all_periods','flags_while_offline','hardware_trips']].sum()
assert (p.cycles==480).all()
assert [p.loc[(k,f),'in_service_excursions'] for k in ('D','E') for f in [.66,.67]]==[1298,1364,1284,1360]
print(p.to_string())
store(a,'fee_exposure.csv')
store(b,'panel_exposure.csv')
print('In-service excursions, denominators, all-period flags and excluded flags verified independently.')
