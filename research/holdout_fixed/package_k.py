"""Create and verify the portable archive after all 1,440 worker outputs exist."""
from pathlib import Path
import hashlib,os,sys,subprocess,time,zipfile,json,datetime as dt
from audit_k import audit,digest
import run_k
assert __debug__
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
files=['README.md','protocol.md','protocol_lock.json','design.csv','profile.csv','cycle.csv',
       'cycles.jsonl.gz','audit_k.py','verify_inputs.py','run_k.py','package_k.py']
def package():
    assert run_k.verify()==digest(HERE/'protocol_lock.json')
    assert run_k.upstream()==run_k.text(run_k.LOCK)['upstream']
    audit('--export')
    print('Cycle table is ready',dt.datetime.now(dt.timezone.utc).isoformat(),flush=True)
    sums=HERE/'SHA256SUMS'
    sums.write_bytes(''.join(digest(HERE/n)+'  '+n+'\n' for n in files).encode())
    audit()
    subprocess.run([sys.executable,'-B','-X','utf8','verify_inputs.py'],check=True)
    archive=HERE/'K_validation.zip'
    tmp=archive.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w') as z:
        for n in files+['SHA256SUMS']:
            z.write(HERE/n,n,compress_type=zipfile.ZIP_STORED if n.endswith('.gz') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp,'r') as z:
        assert z.testzip() is None
        for n in files+['SHA256SUMS']:assert hashlib.sha256(z.read(n)).hexdigest()==digest(HERE/n)
    tmp.replace(archive)
    (HERE/'K_validation.zip.sha256').write_bytes((digest(archive)+'  '+archive.name+'\n').encode())
    print('Archive verified',archive.stat().st_size,'bytes',digest(archive),flush=True)
if __name__=='__main__':
    if '--wait' in sys.argv:
        while len(list((HERE/'records').glob('*.json.gz')))<1440:time.sleep(12)
    package()
