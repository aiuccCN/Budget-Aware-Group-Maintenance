"""Local repeat of the registered 720-seed evaluation without changing its source.
Generate digest pairs only after both complete record trees pass verification.
"""
from pathlib import Path
import hashlib,json,sys,os,time,gzip,csv,subprocess,datetime
from collections import Counter
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np,pandas as pd
base=Path(__file__).resolve().parent
orig=base/'holdout'; rep=base/'check_holdout_2'
out=base/'reproduction'
sha=lambda v:hashlib.sha256(v).hexdigest()
raw=lambda p:json.loads(p.read_text('utf8'))
def checked(path):
    x=raw(path)
    for k in 'GDL':
        if k not in x:continue
        timing=x[k]['metrics'].pop('mean_solve_ms')
        assert timing>=0
        assert len(x[k]['trace'])==48
    return x
def call(*args):
    subprocess.run([sys.executable,'-B','-X','utf8','-u',*args],cwd=rep,check=True)
def data(dataframe,path):
    if path.exists():
        pd.testing.assert_frame_equal(dataframe,pd.read_csv(path),check_dtype=False,check_exact=False,atol=1e-9,rtol=1e-10)
    else:
        dataframe.to_csv(path,index=False,lineterminator='\n')
def main():
    assert (rep/'protocol_lock.json').read_bytes()==(orig/'protocol_lock.json').read_bytes()
    lock=raw(orig/'protocol_lock.json')
    for root in (orig,rep):
        for n,h in lock['files'].items():
            assert sha((root/n).read_bytes())==h
        assert len(list((root/'records').rglob('*.json')))==1440
    pairs=[];count=0;branches=Counter()
    for file in sorted((orig/'records').rglob('*.json')):
        rel=file.relative_to(orig/'records')
        a,b=checked(file),checked(rep/'records'/rel)
        assert a==b,rel
        def dump(z):
            return json.dumps(z,allow_nan=False,separators=(',',':'),sort_keys=True).encode('utf8')
        ah,bh=map(lambda x:sha(dump(x)),(a,b))
        assert ah==bh,rel
        n=sum(k in a for k in 'GDL')
        branches[a['mode']]+=n
        pairs.append(dict(profile={'adaptive':'S','adaptiveH':'H1'}[a['mode']],seed=a['seed'],stratum=a['stratum'],branches=n,rows=n*48,original=ah,repeat=bh))
        count+=n
    assert len(pairs)==1440 and len({(row['profile'], row['seed']) for row in pairs})==1440
    assert all(row['branches'] in (1,3) for row in pairs)
    assert count==sum(branches.values())==sum(row['branches'] for row in pairs)
    assert count*48==sum(row['rows'] for row in pairs)
    for mode in ('adaptive','adaptiveH'):
        call('audit_budget14.py','compile',mode)
        call('audit_budget14.py','verify',mode)
    call('score.py')
    call('contributions.py')
    call('terminal.py')
    audit=[]
    files=[Path(mode)/s for mode in ('adaptive','adaptiveH') for s in ('decision_records.csv','arm_records.csv','executed_periods.csv.gz','screening.csv','execution_audit.json')]
    files.extend(Path(s+'.csv') for s in ('means','effects','decisions','contributions','mechanism','blocks','closing_counts','closing_differences','closing_unfinished'))
    for name in files:
        def fetch(p):return gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes()
        a=fetch(orig/name);b=fetch(rep/name)
        if a!=b:
            if name.suffix=='.json':
                assert raw(orig/name)==raw(rep/name),name
            else:
                pd.testing.assert_frame_equal(pd.read_csv(orig/name),pd.read_csv(rep/name),check_exact=True)
        audit.append(dict(file=name.as_posix(),original=sha(a),repeat=sha(b)))
    out.mkdir(exist_ok=True)
    data(pd.DataFrame(audit),out/'summary_hashes.csv')
    data(pd.DataFrame(pairs),out/'rollout_hashes.csv')
    print('EXACT',len(pairs),len(set(t['seed'] for t in pairs)),count,count*48,branches)
    print('Uncompressed summary digests match',sum(t['original']==t['repeat'] for t in audit),'of',len(audit))
if __name__=='__main__':
    if '--wait' in sys.argv:
        start=time.monotonic()
        while 'Complete ' not in (rep/'repeat.log').read_text('utf8') or not len(list((rep/'records').rglob('*.json')))==1440:
            assert time.monotonic()-start<1840
            time.sleep(20)
    main()
