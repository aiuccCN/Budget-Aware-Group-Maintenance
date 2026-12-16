"""Complete the two-by-two model diagnostic with a fully revised control.
This procedure is separate from all main-test seed blocks and tuning sets.
"""
from pathlib import Path
import panel_b as p
import sys,os,hashlib,time,json
def run():
    p.freeze()
    root=p.BASE/'diag_b'
    root.mkdir(exist_ok=True)
    pair={'original coefficients / original timing':'O','original coefficients / new timing':'X','new coefficients / original timing':'Y','new coefficients / new timing':'Z'}
    f=root/'lock.json'
    spec={'input':p.digest(p.RUN/'lock.json'),'source':p.digest(Path(__file__)),'arms':pair,'block_count':4,'history_per_block':20}
    if not f.exists():f.write_text(json.dumps(spec,indent=2),'utf8')
    assert p.read(f)==spec
    if '--freeze' in sys.argv:return
    p.RUN=root
    proc=p.Process()
    for b in range(4):
        for j in range(5):
            key=f'diagnostics_Z_14500_160_{b:02}_{j}'
            if not (root/(key+'.jsonl')).exists():
                proc.run(key,('diagnostics','Z',1.45,16,b,j))
if __name__=='__main__':run()