"""Cross-check all event branches, review records and figure data using the Python standard library.
Optional --graphics also verifies vector PDF font embedding and PNG resolution.
"""
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def eq(x,y):
    assert math.isclose(float(x),float(y),rel_tol=0.,abs_tol=1.e-8),(x,y)


def common(rows):
    return [{k:v for k,v in r.items() if k!='event'} for r in rows]


def audit():
    trace=read('event_trace')
    plans=read('event_plans')
    sums=read('event_summary')
    keys=[(p,e) for p in ('full','zero') for e in ('none','RH_required','RH_only','RH_LP')]
    assert len(trace)==len(keys)*48 and len(sums)==len(keys)
    costs=['direct_cost','downtime_cost','op_degrad_cost','derate_cost','interlock_cost']
    for policy,event in keys:
        def group(rows,arm=event):
            return [row for row in rows if row['policy']==policy and row['event']==arm]
        tr=group(trace)
        s,=group(sums)
        b,=group(sums,'none')
        assert [r['step'] for r in tr]==list(map(str,range(48))) and s['seed']=='71030'
        assert common(tr[:18])==common(group(trace,'none')[:18])
        for k in [f'{key}_{i}' for key in ['estimate','sd','d_before'] for i in range(1,5)]+['balance_before','u_cmd_mw']:
            assert tr[18][k]==group(trace,'none')[18][k]
        if event=='RH_required':
            assert common(tr)==common(group(trace,'RH_LP'))
        if event=='RH_only':
            assert tr[18]['rh_started']=='2' and tr[18]['lp_started']=='0'
        if event in ['RH_required','RH_LP']:
            assert tr[18]['rh_started']==tr[18]['lp_started']=='2'
        for j,row in enumerate(tr):
            eq(row['econ_step_cost'],sum(float(row[c]) for c in costs))
            eq(row['cumulative_cost'],sum(float(x['econ_step_cost']) for x in tr[:j+1]))
            eq(row['budget_rem'],float(row['balance_before'])-float(row['direct_cost']))
            assert min(float(row['budget_rem']),float(row['balance_before']))>=0
            assert row['hardware_trip']=='False'
            assert not (int(row['rh_started'])==1 and int(row['lp_started'])>=2)
            if j==0:
                eq(row['balance_before'],16)
                eq(row['obs_load'],row['u_cmd_mw'])
            else:
                prev=tr[j-1]
                eq(row['balance_before'],prev['budget_rem'])
                if float(prev['active_hours'])>0:
                    eq(row['obs_load'],prev['u_eff_mw'])
                else:
                    assert row['obs_load']==''
                    for i in range(1,5):
                        if prev['rh_completed']==prev['lp_completed']=='0':
                            eq(prev['estimate_'+str(i)],row['estimate_'+str(i)])
                            eq(prev['sd_'+str(i)],row['sd_'+str(i)])
                for i in range(1,5):
                    eq(row['d_before_'+str(i)],prev['d_after_'+str(i)])
        for k in costs:
            eq(s[k],sum(float(x[k]) for x in tr))
        for k in range(3):
            eq(s['status_'+str(k)],sum(r['milp_status']==str(k) for r in tr))
        eq(s['econ_cost'],sum(float(s[k]) for k in costs))
        eq(s['budget_rem_end'],tr[-1]['budget_rem'])
        eq(s['planned_outage_hours'],72*sum(r['in_planned_outage']=='True' for r in tr))
        eq(s['forced_standby_hours'],72*sum(r['forced_standby']=='True' for r in tr))
        eq(s['hours'],float(s['planned_outage_hours'])+float(s['forced_standby_hours']))
        eq(s['hours'],48*72-sum(float(r['active_hours']) for r in tr))
        eq(s['delta_cost'],float(s['econ_cost'])-float(b['econ_cost']))
        eq(s['delta_hours'],float(s['hours'])-float(b['hours']))
    main=[r for r in trace if r['policy']=='full' and r['event']=='none']
    jobs=[(int(r['review']),int(r['step']),r['plan']) for r in plans
          if r['policy']=='full' and r['event']=='none' and r['start']=='1' and 16<=int(r['review'])<=19]
    assert jobs==[(16,20,'RH clean'),(17,19,'LP clean'),(18,19,'LP clean'),(19,19,'LP clean')]
    assert [i for i,r in enumerate(main) if r['lp_started']=='2']==[19,37]
    assert [i for i,r in enumerate(main) if r['derate_idx']!='0']==[36,45,46]
    assert [i for i,r in enumerate(main) if r['forced_standby']=='True']==[47]
    obs=read('FigFilter')
    assert len(obs)==192
    for rec in obs:
        t=int(rec['period'])
        k=rec['coordinate']
        r=main[t]
        eq(rec['level'],r['estimate_'+k])
        eq(rec['level_var'],float(r['sd_'+k])**2)
        assert int(rec['updated'])==int(r['obs_load']!='')
        if not int(rec['updated']):
            assert rec['observation']==rec['observation_var']==''
            eq(rec['variance_reduction'],0)
            prev,=[p for p in obs if p['period']==str(t-1) and p['coordinate']==k]
            eq(rec['drift'],prev['end_drift'])
            eq(rec['drift_var'],prev['end_drift_var'])
    print('Passed eight 48-period branches, the common prefix, budget and cost ledgers, observations, and plotted values.')


def field_check():
    path=ROOT.parent/'field'/'field_episodes.csv'
    if not path.is_file():
        print('Optional field_episodes.csv not present. No cross-file check of Fig. 5c performed.')
        return
    with path.open(encoding='utf-8-sig',newline='') as f:
        source=list(csv.DictReader(f))
    panel=read('field_event_table')
    assert len(panel)==len(source)>0
    columns={'first_strict_h':'strict_first_min','longest_strict_h':'strict_longest_min',
             'first_5min_h':'m5_first_min','first_30min_h':'m30_first_min',
             'source_veto_first_h':'veto_first_min','source_veto_longest_h':'veto_longest_min'}
    for r,q in zip(panel,source):
        assert r['event']=='E'+q['episode'].zfill(2)
        for k,v in columns.items():
            assert abs(float(r[k])-float(q[v])/60.)<.000001
    print('The first and longest strict intervals and auxiliary field inputs agree with the episode totals.')


def graphics():
    import pymupdf
    from PIL import Image
    for n in (2,3,5):
        src=ROOT/'aligned'/('Fig'+str(n))
        with pymupdf.open(src.with_suffix('.pdf')) as doc:
            page=doc[0]
            assert not page.get_images()
            fonts=page.get_fonts()
            assert fonts and all('TimesNewRoman' in row[3] and doc.extract_font(row[0])[3] for row in fonts)
            spans=[s for b in page.get_text('dict')['blocks'] for l in b['lines'] for s in l['spans']]
            assert min(s['size'] for s in spans)>8.8
            for s in spans:
                assert page.rect.contains(pymupdf.Rect(s['bbox']))
            with Image.open(src.with_suffix('.png')) as img:
                assert all(abs(dpi-600.)<.1 for dpi in img.info['dpi'])
                assert abs(img.size[0]-page.rect.width*600./72.)<=1
                assert abs(img.size[1]-page.rect.height*600./72.)<=1
                print(src.name, img.size, '600 dpi, embedded Times New Roman, all PDF text in bounds.')


if __name__=='__main__':
    audit()
    field_check()
    if '--graphics' in sys.argv:
        graphics()
