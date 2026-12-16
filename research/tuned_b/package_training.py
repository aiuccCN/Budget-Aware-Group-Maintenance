"""Build the development bundle; hand off to the manuscript author."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import audit_tuning as audit
import hashlib, json, tempfile, subprocess, sys
root=Path(__file__).resolve().parent
FILES=('README.md','protocol.md','freeze.json','selection.json','validated.json','launcher.json',
       'run_tuning.py','local_workers.py','audit_tuning.py','default_control.jsonl',
       'train.jsonl','validation.jsonl','train_cycles.csv','validation_cycles.csv',
       'ranking.csv','validation_means.csv','scenario_means.csv','reconcile.py','reconciliation.csv', 'validation_reconciliation.json','prior/validation.jsonl','prior/train.jsonl','prior/default_control.jsonl','prior/freeze.json','prior/selection.json','prior/validated.json')
def make():
    audit.main(write=True)
    dest=root/'fixed_weights_v14.zip'
    staging=dest.with_suffix('.partial')
    with ZipFile(staging,'w',compression=ZIP_DEFLATED,compresslevel=9) as z:
        for name in FILES:z.write(root/name,name)
    with ZipFile(staging) as z:
        assert z.testzip() is None
        for name in FILES:assert (root/name).read_bytes()==z.read(name)
    staging.replace(dest)
    print('Archive',dest.name,'bytes',dest.stat().st_size,'sha256',audit.sha(dest.name))
if __name__=='__main__':make()
