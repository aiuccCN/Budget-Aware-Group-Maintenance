"""Compare complete recorded physical paths and their first divergent period."""
import json, csv, math
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median, fmean
out=Path(__file__).resolve().parent
panel=out.parent/'runs_b'

def load(prefix):
    paths=sorted(panel.glob(prefix+'_14500_160_*.jsonl'))
    assert len(paths)==60
    raw=[r for f in paths for r in map(json.loads,f.read_text('utf8').splitlines())]
    records={(r['seed'],r['profile']):r for r in raw}
    assert len(records)==len(raw)==480
    assert all(len(r['trace'])==48 and r['budget_max']==16 and r['setup']==1.45 for r in raw)
    return records
def changes(x,y):
    if x[1:6]==y[1:6]:return ''
    labels=[]
    if x[2:4]!=y[2:4]:
        if max(x[2:4]+y[2:4])>=2:labels.append('offline')
        else:labels.append('soot')
    if x[4]!=y[4]:labels.append('sensor')
    if x[1]!=y[1]:labels.append('mode')
    if x[5]!=y[5] and x[9]>0 and y[9]>0:labels.append('load')
    assert labels
    return '+'.join(labels)

def write(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def main():
    g=load('ref_G')
    k=load('fixed_K')
    assert set(g)==set(k)
    results=[]
    for seed,p in sorted(g):
        a,b=g[seed,p],k[seed,p]
        assert a['scenario']==b['scenario'] and a['index']==b['index']
        x,y=a['trace'],b['trace']
        hits=[(i,changes(s,t)) for i,(s,t) in enumerate(zip(x,y)) if changes(s,t)]
        first,reason=hits[0] if hits else (48,'same')
        assert a['observed_mw'][:first+1]==b['observed_mw'][:first+1]
        assert x[:first]==y[:first] and a['ledger'][:first]==b['ledger'][:first]
        if not hits:assert a['econ_cost']==b['econ_cost']
        row=dict(seed=seed,profile=p,scenario=a['scenario'],index=a['index'],block=a['block'],
            cost_G=a['econ_cost'],cost_K=b['econ_cost'],K_minus_G=b['econ_cost']-a['econ_cost'],
            n_changed=len(hits),first_type=reason,first_period=first if hits else '',
            jobs_changed=sum(v[2:4]!=w[2:4] for v,w in zip(x,y)),
            load_changed_online=sum(v[9]>0 and w[9]>0 and v[5]!=w[5] for v,w in zip(x,y)),
            mode_changed=sum(v[1]!=w[1] for v,w in zip(x,y)),
            downtime_K_minus_G=72*(a['in_service_steps']-b['in_service_steps']))
        for arm,trace,r in [('G',x,a),('K',y,b)]:
            for j,col in enumerate(('mode','rh','lp','sensor','mw'),start=1):
                row[f'{arm}_{col}']=trace[first][j] if hits else ''
            row[f'{arm}_grouped']=r['grouped_outage_starts']
            row[f'{arm}_derated']=r['derate_batches']
        results.append(row)
    write('paths.csv',results)
    groups=[]
    for name in ['all','S','H','independent','coupled','sensor_bias','corrupted_unknown']:
        rows=[r for r in results if name in ('all',r['profile'],r['scenario'])]
        d=[r for r in rows if r['n_changed']]
        print(name,'first',Counter(r['first_type'] for r in rows))
        print('cost ties',sum(abs(r['K_minus_G'])<=1e-8 for r in rows),
               'same',len(rows)-len(d),'first periods',min(r['first_period'] for r in d),median(r['first_period'] for r in d),max(r['first_period'] for r in d))
        print('K-G mean',fmean(r['K_minus_G'] for r in rows),'G lower, K lower',sum(r['K_minus_G']>1e-8 for r in rows),sum(r['K_minus_G']< -1e-8 for r in rows))
        groups.append(dict(group=name,n=len(rows),identical=len(rows)-len(d),first_load_only=sum(r['first_type']=='load' for r in rows),
            first_soot_only=sum(r['first_type']=='soot' for r in rows),first_soot_load=sum(r['first_type']=='soot+load' for r in rows),first_offline=sum('offline' in r['first_type'] for r in rows),
            ever_jobs_changed=sum(bool(r['jobs_changed']) for r in rows),ever_load_changed_online=sum(bool(r['load_changed_online']) for r in rows),
            ever_mode_changed=sum(bool(r['mode_changed']) for r in rows),K_minus_G=fmean(r['K_minus_G'] for r in rows)))
    write('path_groups.csv',groups)
    event_stats=[]
    for reason in ('same','soot','offline+mode','load','soot+load'):
        grp=[r for r in results if r['first_type']==reason]
        diffs=[r['K_minus_G'] for r in grp]
        event_stats.append(dict(first_change=reason,n=len(grp),G_lower=sum(x>1e-8 for x in diffs),
                    K_lower=sum(x< -1e-8 for x in diffs),median_period=median(r['first_period'] for r in grp) if reason!='same' else '',
                    mean_K_minus_G=fmean(diffs),median_K_minus_G=median(diffs),pooled_contribution=sum(diffs)/len(results)))
    write('first_change.csv',event_stats)
    within=defaultdict(list)
    for r in results:within[r['seed']].append(r)
    print('Seeds (same path count, pooled tie):',Counter((sum(r['n_changed']==0 for r in rows),abs(fmean(r['K_minus_G'] for r in rows))<1e-8) for rows in within.values()))
    print('Period mismatches',sum(r['n_changed'] for r in results))
    print('By reason',[(v,round(fmean(r['K_minus_G'] for r in results if r['first_type']==v),3))
                  for v in sorted({r['first_type'] for r in results})])

if __name__=='__main__':main()
