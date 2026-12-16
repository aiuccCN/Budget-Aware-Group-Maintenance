"""Build the compact audit archive from the complete locked panel and new trajectories."""
from pathlib import Path
import gzip, hashlib, json
HERE=Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    lock=json.loads((HERE/'design.json').read_text('utf8'))['settings']
    for name,val in lock['hashes'].items():
        assert digest(HERE.parent/name)==val,name
    for name,val in lock['engine'].items():
        assert digest(HERE.parent/name.replace(chr(92),'/'))==val,name
    refs=sorted(name for name in lock['hashes'] if name.endswith('.jsonl'))
    assert len(refs)==60
    seen=set()
    payload=bytearray()
    for name in refs:
        src=HERE.parent/name
        dst=HERE/'scratch'/src.name.replace('ref_G','separate')
        g=src.read_bytes().splitlines()
        x=dst.read_bytes().splitlines()
        assert len(g)==len(x)==8
        for first,second in zip(g,x):
            a,b=json.loads(first),json.loads(second)
            assert a['arm']=='G' and b['arm']=='separate'
            assert all(a[k]==b[k] for k in ('seed','profile','block','index','scenario','setup','budget_max'))
            key=(a['seed'],a['profile'])
            assert key not in seen
            seen.add(key)
            payload.extend(first+b'\n'+second+b'\n')
    assert len(seen)==480
    out=HERE/'pairs.jsonl.gz'
    if out.exists():
        assert gzip.decompress(out.read_bytes())==payload
    else:
        out.write_bytes(gzip.compress(payload,compresslevel=7,mtime=0))
    print('Paired histories',len(seen),'archive SHA-256',digest(out))

if __name__=='__main__':
    main()
