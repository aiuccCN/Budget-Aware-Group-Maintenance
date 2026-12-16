"""Audit the two author-side digest columns against the supplied validation records."""
from pathlib import Path
import hashlib,re,gzip
import pandas as pd
root=Path(__file__).resolve().parent
h=root.parent/'holdout'
ra=pd.read_csv(root/'rollout_hashes.csv')
sa=pd.read_csv(root/'summary_hashes.csv')
d=pd.read_csv(h/'design.csv')
assert len(ra)==1440 and len(sa)==19
assert not ra.duplicated(['profile','seed']).any()
assert (ra.original==ra.repeat).all()
assert (sa.original==sa.repeat).all()
assert all(re.fullmatch('[0-9a-f]{64}',q) for t in (ra,sa) for q in t.original)
for name,mode in (('S','adaptive'),('H1','adaptiveH')):
    f=ra[ra.profile==name].sort_values('seed').reset_index(drop=True)
    assert (f.seed==d.seed).all() and (f.stratum==d.stratum).all()
    e=pd.read_csv(h/mode/'decision_records.csv').set_index('seed').reindex(d.seed)
    assert (f.branches.to_numpy()==1+2*e.eligible.to_numpy()).all()
    assert (f.rows==48*f.branches).all()
for n in sa.itertuples():
    p=(h/n.file).resolve()
    assert h.resolve() in p.parents
    data=gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==n.original,n.file
assert ra.rows.sum()==48*ra.branches.sum() and ra.branches.isin((1,3)).all()
print('Matched 1,440 recorded digest pairs and 19 uncompressed validation tables.')
print('This check reads the local rerun receipt. It does not invoke the thermal model.')
