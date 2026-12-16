"""Rebuild all ten diagrams from archived inputs in an isolated output directory.
Requires Matplotlib, Pillow, NumPy, pandas, PyMuPDF and Times New Roman.
Run from any working directory. No original source file is overwritten.
"""
from pathlib import Path
import sys,os,subprocess,shutil,uuid,hashlib
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
import numpy as np
import pymupdf as pdf
root=Path(__file__).resolve().parent.parent
jobs=['writing/figure1_bw.py','event_b/fig23.py','writing/physical_plot.py','event_b/fig5.py',
      'writing/timing_plot.py','writing/plots14.py','writing/plot_decision.py']
data=['writing/values14.py','analysis_b/summary.csv','analysis_b/paired.csv','analysis_b/cycles.csv.gz',
      'cutoffs/cell_outcomes.csv','legacy_fig/endpoints.csv.gz',
      'event_b/event_trace.csv','event_b/event_plans.csv','event_b/FigFilter.csv','event_b/TableFilter.csv','event_b/field_event_table.csv']
def redraw():
    work=root/('redrawn_'+uuid.uuid4().hex[:8])
    print('Regenerated files:',work.name,flush=True)
    work.mkdir(exist_ok=False)
    for file in data+jobs:
        src=root/file;out=work/file
        out.parent.mkdir(exist_ok=True)
        shutil.copyfile(src,out)
    for sub in ('writing','event_b'):
        (work/sub/'aligned').mkdir()
    for script in jobs:
        p=work/script
        ret=subprocess.run([sys.executable,'-B','-X','utf8',p.name],cwd=p.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if ret.returncode:
            print(ret.stdout.decode('utf8','replace')[-1500:])
            raise RuntimeError(script)
        print('Rendered',script,flush=True)
    out=work/'figures';out.mkdir()
    rows=['figure,PDF_width_pt,PDF_height_pt,display_144dpi_SHA256,pixels_changed,total_pixels,mean_absolute_channel_difference']
    for i in range(1,11):
        name=f'Fig{i}.pdf'
        src=work/('event_b' if i in (2,3,5) else 'writing')/'aligned'/name
        ref=root/'writing'/'aligned'/name
        shutil.copyfile(src,out/name)
        shutil.copyfile(src.with_suffix('.png'),(out/name).with_suffix('.png'))
        with pdf.open(src) as a,pdf.open(ref) as b:
            assert len(a)==len(b)==1 and a[0].rect==b[0].rect,i
            assert all('TimesNewRoman' in x[3] for x in a[0].get_fonts()) and not a[0].get_images(),i
            assert a[0].get_text()==b[0].get_text(),i
            c=a[0].get_pixmap(dpi=144,alpha=False)
            d=b[0].get_pixmap(dpi=144,alpha=False)
            assert (c.width,c.height)==(d.width,d.height)
            x,y=[np.frombuffer(q.samples,dtype=np.uint8).reshape(-1,3) for q in (c,d)]
            n=(x!=y).any(axis=1).sum()
            difference=np.abs(x.astype(np.int16)-y).mean()
            sig=hashlib.sha256(c.samples).hexdigest()
            if i==1:assert (x[:,0]==x[:,1]).all() and (x[:,1]==x[:,2]).all()
            rows.append(f'{i},{a[0].rect.width:.3f},{a[0].rect.height:.3f},{sig},{n},{len(x)},{difference:.8f}')
            print('Figure',i,'changed pixels',n,'of',len(x),'mean absolute difference',difference,flush=True)
    (out/'verification.csv').write_text('\n'.join(rows)+'\n','utf8')
    print('The validation image comparison is in',str(out.relative_to(root)))
if __name__=='__main__':
    assert __debug__
    redraw()
