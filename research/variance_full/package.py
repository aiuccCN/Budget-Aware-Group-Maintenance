"""Local export of frozen trajectory records followed by the independent audit."""
import sys
sys.dont_write_bytecode=True
import run_variance as run
from audit import analyze,design
from pathlib import Path
import gzip,json,time,hashlib,zipfile,re
assert __debug__
HERE=Path(__file__).resolve().parent
FILES=['README.md','protocol.md','protocol_lock.json','design.csv','profile.csv','audit.py','run_variance.py','package.py',
       'ledger.jsonl.gz','replication.jsonl.gz','replication.csv','cycle.csv','means.csv',
       'paired.csv','by_profile.csv','first_change.csv']
def newrecords(subset):
    for row in run.rows():
        if subset=='GV' and row['block']!=0:continue
        for p in 'SH':
            for k in subset:
                src=run.OUT/f"{row['seed']}_{p}_{k}.json.gz"
                item=json.loads(gzip.decompress(src.read_bytes()))
                assert item['cell']==k and item['seed']==row['seed'] and item['profile']==p
                if k in 'PZ':item['arm']=k
                yield run.jsonbytes(item)+b'\n'
def build():
    assert len(list(run.OUT.glob('*.json.gz')))==1040
    run.verify()
    design()
    for name,subset in [('ledger','PZ'),('replication','GV')]:
        path=HERE/(name+'.jsonl.gz')
        with path.open('wb') as f,gzip.GzipFile(fileobj=f,filename='',mode='wb',compresslevel=5,mtime=0) as g:
            if name=='ledger':
                for cell in 'GV':
                    for b in range(12):
                        for j in range(5):
                            raw=run.source(b,j,cell).read_bytes()
                            assert len(raw.splitlines())==8 and raw.endswith(b'\n')
                            g.write(raw)
            for row in newrecords(subset):g.write(row)
    analyze(export=True)
def check_private_paths(blob):
    forbidden=rb'[a-zA-Z]:[\\/]|/[h]ome/|/[U]sers/|/[m]nt/[a-z]/'
    assert not re.search(forbidden,blob), 'Unexpected absolute path in output'
def package():
    manifest=HERE/'SHA256SUMS'
    manifest.write_bytes(''.join(run.sha(HERE/q)+'  '+q+'\n' for q in FILES).encode())
    analyze()
    dest=HERE/'variance_check.zip'
    tmp=dest.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w') as z:
        for name in FILES+['SHA256SUMS']:
            p=HERE/name
            check_private_paths(gzip.decompress(p.read_bytes()) if name.endswith('.gz') else p.read_bytes())
            z.write(p,name,compress_type=zipfile.ZIP_STORED if name.endswith('.gz') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp,'r') as z:
        assert z.testzip() is None and len(z.infolist())==len(FILES)+1
        for name in z.namelist():assert hashlib.sha256(z.read(name)).hexdigest()==run.sha(HERE/name)
    tmp.replace(dest)
    digest=run.sha(dest)
    (HERE/'variance_check.zip.sha256').write_bytes((digest+'  '+dest.name+'\n').encode())
    print('Portable archive:',dest.name,dest.stat().st_size,digest)
if __name__=='__main__':
    if '--archive' not in sys.argv:build()
    if '--build' not in sys.argv:package()
