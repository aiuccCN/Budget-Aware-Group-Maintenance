"""Independent entry point for the archived checks. No thermodynamic library is needed."""
from pathlib import Path
import os,sys,zipfile,gzip,json,hashlib,subprocess,math,time
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(1<<20),b''):h.update(v)
    return h.hexdigest()
def check_hashes():
    assert __debug__,'Enable Python assertions'
    n=0
    for line in (R/'SHA256SUMS').read_text('utf8').splitlines():
        code,name=line.split('  ',1)
        assert (R/name).is_file() and sha(R/name)==code,name
        n+=1
    print('Verified',n,'file checksums',flush=True)
def verify_ledger_sources():
    import csv
    with gzip.open(R/'audit_records.jsonl.gz','rb') as f, (R/'ledger_sources.csv').open('r',encoding='utf8') as ix:
        total=chunks=0
        for row in csv.DictReader(ix):
            n=int(row['cycles'])
            data=b''.join(f.readline() for _ in range(n))
            assert data.count(b'\n')==n and hashlib.sha256(data).hexdigest()==row['sha256'],row['chunk']
            total+=n
            chunks+=1
        assert f.read(1)==b'' and total==31120 and chunks==2740
    print('Verified individual source hashes of all 2740 chunks.',flush=True)
def read_archive():
    import analyze_b as a
    result=a.read_records()
    assert len(result)==31120
    s=pd.read_csv(R/'analysis_b'/'summary.csv')
    detail=pd.read_csv(R/'analysis_b'/'cycles.csv.gz')
    keys=a.KEY+['seed']
    assert not result.duplicated(keys).any()
    pd.testing.assert_frame_equal(result[detail.columns].sort_values(keys).reset_index(drop=True),detail.sort_values(keys).reset_index(drop=True),check_exact=False,check_dtype=False,rtol=1e-7,atol=1e-8)
    assert result.groupby(a.KEY).size().value_counts().to_dict()=={240:127,80:8}
    assert (result.groupby(a.KEY+['scenario']).size().groupby(level=list(range(5))).nunique()==1).all()
    calculated=a.aggregate(result)
    pd.testing.assert_frame_equal(calculated,s,atol=1.e-8,rtol=1.e-7,check_exact=False,check_dtype=False)
    pairs=a.differences(result)
    pk=['budget','fee','profile','first','second','metric']
    load=pd.read_csv(R/'analysis_b'/'paired.csv')
    pd.testing.assert_frame_equal(pairs.sort_values(pk).reset_index(drop=True),load.sort_values(pk).reset_index(drop=True),atol=1e-7,rtol=1e-7,check_exact=False,check_dtype=False)
    cmp=result[(result.setup==1.45)&(result.budget_max==16)&(result.stride==1)&(result.profile.isin(['S','H']))]
    costs=cmp.pivot(index=['seed','profile'],columns='arm',values='cost').dropna(subset=['G'])
    assert len(costs)==480 and np.allclose(costs.K,costs.F)
    seq=cmp.pivot(index=['seed','profile'],columns='arm',values='tracekey').loc[costs.index]
    assert seq.index.equals(costs.index) and seq[['K','G']].notna().all().all()
    assert costs.groupby(level='seed').size().eq(2).all()
    assert costs[['K','G']].notna().all().all()
    v=(costs.K-costs.G).groupby('seed').mean()
    assert len(v)==240 and v.notna().all() and v.index.is_unique
    print('Verified full-cycle ledger, summary and paired contrasts. K minus G',v.mean(),flush=True)
def run(cmd):
    args=cmd.split();src=(R/args[0]).resolve()
    t=time.perf_counter()
    ret=subprocess.run([sys.executable,'-B','-X','utf8',src.name,*args[1:]],cwd=src.parent,capture_output=True)
    if ret.returncode:
        print(ret.stdout.decode('utf8','replace')[-900:],ret.stderr.decode('utf8','replace')[-1300:])
        raise RuntimeError(cmd)
    print('passed',cmd,round(time.perf_counter()-t,1),'s',flush=True)
def run_replay_audit():
    for key in ['fixed','adaptive','adaptiveH']:
        run('replay_clean/audit_budget14.py verify '+key)
    import uuid,shutil
    scratch_name='audit_scratch_'+uuid.uuid4().hex
    work=R/scratch_name
    work.mkdir(exist_ok=False)
    try:
        # Statistical routines write only to this transient copy.
        for f in ['analyse_budget14.py','components.py']:
            shutil.copyfile(R/'replay_clean'/f,work/f)
        for name in ['fixed','adaptive','adaptiveH']:
            folder=R/'replay_clean'/name
            shutil.copytree(folder,work/name)
            subprocess.run([sys.executable,'-B','-X','utf8','analyse_budget14.py',name],cwd=work,capture_output=True,check=True)
            for out in ['means.csv','contrasts.csv','subgroup_contrasts.csv','interaction.csv','subgroup_counts.csv']:
                pd.testing.assert_frame_equal(pd.read_csv(folder/out),pd.read_csv(work/name/out),check_exact=False,rtol=1e-7,atol=1e-7)
        subprocess.run([sys.executable,'-B','-X','utf8','components.py'],cwd=work,check=True)
        for name in ['fixed','adaptive','adaptiveH']:
            for out in ['cost_components.csv','cost_component_means.csv']:
                pd.testing.assert_frame_equal(pd.read_csv(R/'replay_clean'/name/out),pd.read_csv(work/name/out),check_exact=False,rtol=1e-7,atol=1e-7)
        print('Verified opportunity replay and cash decomposition',flush=True)
    finally:
        assert work.resolve().parent==R and work.name==scratch_name and not work.is_symlink()
        shutil.rmtree(work)
if __name__=='__main__':
    check_hashes()
    verify_ledger_sources()
    read_archive()
    run_replay_audit()
    for cmd in ['exposure_check.py','thermal_check/verify.py','field/verify_field.py','legacy_fig/verify_fig4_fig6.py','event_b/verify_event14.py','event_b/verify_filter14.py','event_b/verify_matched14.py','event_b/verify_flow14.py','motif/verify_motif.py','motif_cycle/verify_cycle.py --basis ../motif/synthetic_windows.npz','portable/cycle.py','portable/paired.py','tuned_b/audit_tuning.py','solver/check.py --milp --example','phase/verify.py']:
        run(cmd)
    for folder,modes in [('holdout',['adaptive','adaptiveH']),('futureH2',['adaptiveH']),('factorial',['tuned','tunedH']),('rawcheck',['observed1','observed2'])]:
        for m in modes:run(folder+'/audit_budget14.py verify '+m)
    for cmd in ['writing/build_checks.py','fee_check/audit.py','holdout_fixed/audit_k.py','holdout_fixed/verify_inputs.py','holdout/score.py','holdout/contributions.py','holdout/terminal.py','holdout/reversal.py','writing/check_tables.py','reproduction/verify_receipt.py','cutoffs/verify.py','cutoffs/compare.py','factorial/compare_weights.py','rawcheck/compare_inputs.py','variance_full/audit.py']:
        run(cmd)
    check_hashes()
    print('All checks passed.')
