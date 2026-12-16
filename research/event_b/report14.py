"""Render the descriptive report from checked aggregate outputs."""
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parent


def read(name):
    with (ROOT/(name+'.csv')).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def fmt(row,key,nd=4):
    return f'{float(row[key]):.{nd}f}'


def pct(row,key):
    return f'{float(row[key])*100.:.1f}%'


def interval(row,key):
    return f"{fmt(row,key)} [{fmt(row,key+'_lo95')}, {fmt(row,key+'_hi95')}]"


def main():
    a,b,c=read('coverage_primary')
    histories=read('uncertainty_histories')
    pre=read('coverage_prework')[0]
    subs=[r for r in read('coverage_subgroups') if r['group_type']=='coordinate' and r['stage']=='C']
    worst,=[r for r in read('coverage_subgroups') if r['group']=='corrupted_unknown' and r['stage']=='C']
    flow=read('coverage_reasons')
    no_observation=sum(int(r['unobserved']) for r in histories)
    restarted=sum(int(r['operating_without_new_observation']) for r in histories)
    no_job=sum(int(r['starts'])==0 for r in histories)
    assert [r['stage'] for r in [a,b,c]]==list('ABC')
    scale=[r for r in read('coverage_scaling_check') if r['group']=='all' and r['group_type']=='unscaled']
    f=ROOT/'prediction.md'
    s=f"""# Uncertainty in the recovered condition

## Suggested manuscript text

We examined the recovery variance term on 120 additional simulated histories, with 30 histories per scenario. At each completed offline job, we copied the filter state immediately before the repair update. The copy omitted the additional variance associated with random recovery. Both filters used the same subsequent actions, loads and observations. We evaluated marginal 95% intervals for the repaired loss coordinates. The primary measure was the mean interval score for the one-period forecast issued after the first post-repair observation. Each score equalled the interval width plus 40 times the distance of the simulated loss from the interval. This distance was zero for a loss within the interval. Lower scores indicate better predictions.

The {a['jobs']} offline jobs completed in {a['histories']} histories contributed {a['coordinates']} repaired coordinates. At completion, the full update covered {pct(a,'coverage_full')} of the simulated losses, compared with {pct(a,'coverage_shadow')} when recovery variance was omitted. The first 72 h of operation could be evaluated after {b['jobs']} jobs involving {b['coordinates']} coordinates. The respective coverages were {pct(b,'coverage_full')} and {pct(b,'coverage_shadow')}. After the first new observation, {c['jobs']} jobs in {c['histories']} histories contributed {c['coordinates']} coordinates. The full update increased coverage from {pct(c,'coverage_shadow')} to {pct(c,'coverage_full')} and increased mean width from {fmt(c,'width_shadow')} to {fmt(c,'width_full')}. Mean interval score decreased from {fmt(c,'interval_score_shadow')} to {fmt(c,'interval_score_full')}. The paired reduction was {fmt(c,'interval_score_shadow_minus_full')} (95% interval {fmt(c,'interval_score_shadow_minus_full_lo95')} to {fmt(c,'interval_score_shadow_minus_full_hi95')}, 20,000 stratified bootstrap samples of whole histories).

The improvement varied by coordinate. After the first observation, the full update covered {subs[0]['covered_full']} of {subs[0]['coordinates']} RH heat-transfer losses. The two LP coordinates accounted for {sum(int(q['coordinates']) for q in subs[2:])} of the {c['coordinates']} forecasts. In histories with corrupted measurements and an unobserved disturbance, coverage reached only {worst['covered_full']} of {worst['coordinates']} forecasts. The pooled result describes prediction under the actions taken by the policy. It does not establish a 95% joint operating guarantee or quantify any resulting change in maintenance cost.

## Audit table

| Stage | Histories | Jobs | Coordinates | Covered, full | Covered, omitted | Width, full | Width, omitted | Score, full | Score, omitted | Paired score reduction [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    names=['At completion','First operating period','After one observation']
    for name,row in zip(names,[a,b,c]):
        s+=f"| {name} | {row['histories']} | {row['jobs']} | {row['coordinates']} | {row['covered_full']} ({pct(row,'coverage_full')}) | {row['covered_shadow']} ({pct(row,'coverage_shadow')}) | {fmt(row,'width_full')} | {fmt(row,'width_shadow')} | {fmt(row,'interval_score_full')} | {fmt(row,'interval_score_shadow')} | {interval(row,'interval_score_shadow_minus_full')} |\n"
    s+=f"""
All intervals are untruncated. The score is width plus 40 times the distance outside the nearer interval bound, with zero penalty for a covered observation. Each average is over eligible repaired coordinates. We obtained 95% percentile intervals by resampling all 120 histories within their four strata 20,000 times. Each sampled history retained all its completed jobs and coordinates. The paired score reduction equals the score without the additional recovery variance minus the score with it.

## Follow-up

Histories without an offline job accounted for {no_job} of the 120 simulations. At {no_observation} of 5,760 reviews the filter received no new observations. This includes {restarted} reviews at which operation resumed. A skipped score at one stage removes that job from follow-up at the next stage.

| Stage | Eligible before exclusions | Disposition | Jobs |
|---|---:|---|---:|
"""
    for r in flow:
        s+=f"| {r['stage']} | {r['at_risk']} | {r['reason'].replace('_',' ')} | {r['count']} |\n"
    s+=f"""
Stage A measures the estimated loss at completion. Stage B scores the first operating period before any new observation. Stage C targets the endpoint of the next 72 h of operation after the first observation. A job followed by another intervention, including online soot blowing, leaves follow-up even if operation resumes. Such an exit does not imply failure to restart.

## Secondary checks

At job selection, the unscaled current-state intervals covered {pre['covered']} of {pre['coordinates']} losses ({pct(pre,'coverage')}) and had a mean width of {fmt(pre,'width')}. This describes estimation conditional on maintenance selection. No counterfactual failure risk is calculated.

At completion, the filters share their level estimates. Their predictions also have equal mean absolute error during the first operating period ({fmt(b,'mae_full')}). Once an observation becomes available, the two filters update the state with different gains. Mean absolute error after this update was {fmt(c,'mae_full')} with the recovery variance and {fmt(c,'mae_shadow')} without it.

The prespecified forecasts use the existing one-step and post-repair variance factors. Removing these factors after simulation changed full-filter coverage during the first operating period to {pct(scale[0],'coverage_full')} at a mean width of {fmt(scale[0],'width_full')}. After the first observation, coverage was {pct(scale[1],'coverage_full')} and mean width was {fmt(scale[1],'width_full')}. Without the factors, the corresponding interval scores were {fmt(scale[0],'interval_score_full')} and {fmt(scale[1],'interval_score_full')}. These auxiliary calculations held predictions, observations and actions fixed except for the reported variances. No scale was fitted to the evaluation histories.
"""
    f.write_text(s,'utf8')
    print(f.name)


if __name__=='__main__':
    main()
