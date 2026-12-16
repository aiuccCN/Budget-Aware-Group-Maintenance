"""Draw the independent five-period solver comparison (synthetic subset).

Run python -B plot.py from the extracted archive.
Requires NumPy, pandas, Matplotlib, Pillow, PyMuPDF and Times New Roman.
"""
from pathlib import Path
import os

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from PIL import Image
import pymupdf as pm

base=Path(__file__).resolve().parent
source=base
out=base
out.mkdir(exist_ok=True)
overall=pd.read_csv(source/'overall.csv').query("mode=='replan'").set_index('method')
est=pd.read_csv(source/'estimates.csv').query("frame=='all' and mode=='replan' and fee=='all'").set_index('method')
diff=pd.read_csv(source/'contrasts.csv').query("frame=='all' and mode=='replan' and method=='PPO-PSO'").set_index('fee')
assert len(est)==4 and len(diff)==5 and set(overall.n)=={800}
assert np.allclose(est.J,overall.loc[est.index].J)
assert abs(diff.loc['all','J']-(est.loc['PPO','J']-est.loc['PSO','J']))<1e-10
assert overall.loc['DP','hits']==800
font='Times New Roman'
for w in ('normal','bold'):
    findfont(FontProperties(family=font,weight=w),fallback_to_default=False)
ink,blue,grey,grid='#202329','#165D9A','#51606A','#D1D9DF'
plt.rcParams.update({'font.family':font,'font.size':10,'xtick.labelsize':9.65,
    'xtick.color':ink,'xtick.major.size':2.5,'xtick.major.width':.65,
    'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':ink,'text.color':ink,
    'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':True,
    'figure.facecolor':'white','axes.facecolor':'white'})
W,H=158.5/25.4*72,231
fig=plt.figure(figsize=(W/72,H/72),dpi=144)
def txt(x,y,s,align='left',size=10.25,bold=False,color=ink):
    fig.text(x/W,1-y/H,s,va='center',ha=align,fontsize=size,
             color=color,weight='bold' if bold else 'normal')
def rule(x0,x1,y,width=.55,color=grid):
    fig.add_artist(Line2D([x0/W,x1/W],[1-y/H]*2,lw=width,color=color,
                   transform=fig.transFigure,solid_capstyle='butt'))
def panel(top,n,x0,x1,limits,ticks):
    h=n*18
    ax=fig.add_axes([x0/W,(H-top-h)/H,(x1-x0)/W,h/H])
    ax.set(xlim=limits,ylim=(n-.5,-.5),xticks=ticks,yticks=[])
    ax.tick_params(axis='x',pad=1.9)
    ax.grid(axis='x',color=grid,lw=.5,zorder=0)
    ax.axvline(0,ls=(0,(3,1.8)),lw=.95,color=grey,zorder=2)
    return ax
def mark(ax,i,m,lo,hi):
    assert ax.get_xlim()[0]<lo<=m<=hi<ax.get_xlim()[1]
    if hi-lo>1e-10:
        ax.errorbar([m],[i],xerr=[[m-lo],[hi-m]],fmt='o',color=blue,
                ms=4.2,mew=.9,capsize=2.6,elinewidth=1.25,zorder=3)
    else:
        ax.plot([m],[i],marker='o',ms=4.3,color=blue,zorder=3)
def fmt(x):
    return f'{x:.4f}'.replace('-','−')
txt(4,10,'(a)  Mean gap from the five-period minimum',size=10.75,bold=True)
for x,title in [(317,'Objective'),(371,'Gap'),(444,'Exact hits')]:txt(x,10,title,'right',10.2,True)
rule(4,W-5,19,.6,'#8EA0AA')
a=panel(22,3,91,251,(-.003,.063),[0,.02,.04,.06])
for i,(m,label) in enumerate([('PPO','PPO'),('PSO','PSO'),('PSO_R','PSO (10 swarms)')]):
    row=est.loc[m]
    value,lo,hi=row.gap,row.gap_lo,row.gap_hi
    y=31+i*18
    txt(4,y,label)
    mark(a,i,value,lo,hi)
    txt(317,y,fmt(row.J),'right')
    txt(371,y,fmt(value),'right',10.25,True,blue)
    txt(444,y,f'{overall.loc[m,"hits"]:,} / 800','right')
txt(4,109,'(b)  Objective difference by setup charge (PPO − PSO)',size=10.75,bold=True)
txt(343,109,'Mean','right',10.2,True)
txt(444,109,'95% interval','right',10.2,True)
rule(4,W-5,118,.6,'#8EA0AA')
b=panel(121,5,91,286,(-.012,.155),[0,.05,.10,.15])
rule(4,85,193)
rule(291,W-5,193)
for i,fee in enumerate(['0.3625','0.725','1.0875','1.45','all']):
    row=diff.loc[fee]
    value,lo,hi=row.J,row.J_lo,row.J_hi
    y=130+i*18
    txt(4,y,'All charges' if fee=='all' else fmt(float(fee)),bold=fee=='all')
    mark(b,i,value,lo,hi)
    txt(343,y,fmt(value),'right',10.25,True,blue)
    txt(444,y,f'[{fmt(lo)}, {fmt(hi)}]','right')
for suffix in ('pdf','png'):
    fig.savefig(out/f'SolverDiagnostic.{suffix}',dpi=600,facecolor='white',pad_inches=0)
plt.close(fig)
with pm.open(out/'SolverDiagnostic.pdf') as d:
    page=d[0]
    assert not page.get_images()
    assert abs(page.rect.width/72*25.4-158.5)<.01
    assert all('TimesNewRoman' in f[3] and d.extract_font(f[0])[3] for f in page.get_fonts())
    spans=[s for bb in page.get_text('dict')['blocks'] for ln in bb.get('lines',[]) for s in ln['spans'] if s['text'].strip()]
    for i,s in enumerate(spans):
        box=pm.Rect(s['bbox'])
        assert page.rect.contains(box) and s['size']>=9.2,(s['text'],box)
        for prev in spans[:i]:
            assert (box&pm.Rect(prev['bbox'])).get_area()<=.1,('overlap',s['text'],prev['text'])
    print('PDF',page.rect.width,page.rect.height,'pt',len(spans),'text runs, minimum type',min(s['size'] for s in spans))
with Image.open(out/'SolverDiagnostic.png') as im:
    print('PNG',im.size,im.info['dpi'])
    assert abs(im.info['dpi'][0]-600)<.1
(base/'SolverDiagnostic.txt').write_text(
    'Search accuracy for 40 synthetic steam-system states under four setup charges. '
    '(a) Mean excess over the exact minimum and number of runs attaining it within 10⁻⁷. '
    '(b) Paired objective differences by setup charge. Positive values favor PSO. At each starting state, all four charges gave the same optimal sequence. '
    'Intervals use 20,000 stratified bootstrap samples of 40 simulated histories, retaining all optimizer restarts for each seed.',
    encoding='utf8')
