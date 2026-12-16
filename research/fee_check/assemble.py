"""Combine the 3840 immutable cycle records without changing their content."""
from pathlib import Path
import json,gzip,hashlib
D=Path(__file__).resolve().parent
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    assert __debug__
    freeze=json.loads((D/'freeze.json').read_text('utf8'))
    for u in ('protocol.md','run.py'):
        assert digest(D/u)==freeze['hashes'][u]
    raw=sorted((D/'raw').glob('*.json'))
    assert len(raw)==freeze['scheduled_cycles']==3840 and not list((D/'raw').glob('*.tmp'))
    tmp=D/'records.tmp'
    cycles=set()
    with tmp.open('wb') as o, gzip.GzipFile(filename='',mode='wb',fileobj=o,mtime=0,compresslevel=6) as gz:
        for f in raw:
            data=f.read_bytes().strip()
            assert b'\n' not in data and b'\r' not in data
            r=json.loads(data)
            name=f"{r['arm']}_{r['seed']}_{r['profile']}_{round(r['setup']*100)}.json"
            assert name==f.name and name not in cycles
            cycles.add(name)
            gz.write(data+b'\n')
    dest=D/'records.jsonl.gz'
    if dest.exists():
        assert gzip.decompress(tmp.read_bytes())==gzip.decompress(dest.read_bytes())
        tmp.unlink()
    else:tmp.replace(dest)
    lock=D/'cycles.json'
    data=dict(hashes={u:digest(D/u) for u in ('records.jsonl.gz','freeze.json','protocol.md','run.py')},n=len(cycles))
    if lock.exists(): assert data==json.loads(lock.read_text('utf8'))
    else: lock.write_text(json.dumps(data,indent=2)+'\n','utf8')
    print('Saved and verified',len(raw),'cycles.',digest(dest))
if __name__=='__main__':main()
