"""Package the separate diagnostic after verifying a clean offline reconstruction."""
import os,subprocess,sys,hashlib,uuid,zipfile
from pathlib import Path
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=sorted([D/q for q in ('README.md','protocol.md','freeze.json','run.py','assemble.py',
        'audit.py','package.py','cycles.json','records.jsonl.gz','paper_paragraph.txt',
        'w0.log','w1.log','w2.log','w3.log','assist.py','late0.log','late1.log')]+list((D/'tables').glob('*')))
assert all(x.is_file() for x in files) and len(files)==26
assert all('done' in (D/f'w{n}.log').read_text('utf8').splitlines()[-1] for n in range(4))
assert all('done' in (D/f'late{n}.log').read_text('utf8').splitlines()[-1] for n in range(2))
tmp=D/'archive.tmp'
sums=''.join(sha(f)+'  '+f.relative_to(D).as_posix()+'\n' for f in files)
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    for f in files:z.write(f,f.relative_to(D).as_posix())
    z.writestr('SHA256SUMS',sums)
td=D/('verification_'+uuid.uuid4().hex[:8])
td.mkdir()
with zipfile.ZipFile(tmp) as z:
    root=Path(td)
    assert z.testzip() is None
    z.extractall(root)
    for f in files:assert sha(f)==sha(root/f.relative_to(D))
    for f in (root/'tables').glob('*'):f.unlink()
    subprocess.run([sys.executable,'-B','-I','-X','utf8',str(root/'audit.py')],cwd=td,check=True)
    for f in files:assert sha(f)==sha(root/f.relative_to(D)),f.name
dest=D/'fee_threshold_audit.zip'
tmp.replace(dest)
print('Independent analysis matched all archived files.',dest.stat().st_size,sha(dest))
