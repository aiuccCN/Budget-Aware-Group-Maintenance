"""Recreate Fig. 4 from 247 paired simulated pre-maintenance states.

From the archive root run python -B writing/physical_plot.py.
Dependencies include NumPy, pandas, matplotlib, Pillow, PyMuPDF and Times New Roman.
The column named exact uses the steam-property routine instead of the constant
compressibility factor in the specific volume calculation for RH pressure drop.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont,FontProperties
from matplotlib.lines import Line2D
from PIL import Image
import pymupdf as pm

base=Path(__file__).resolve().parent
out=base/'aligned';out.mkdir(exist_ok=True)
frame=pd.read_csv(base.parent/'legacy_fig'/'endpoints.csv.gz')
assert frame.shape[0]==247*3*2*2
assert not frame.duplicated(['seed','RH_recovery','load_MW','LP_recovery']).any()
raw=frame.loc[np.isclose(frame.load_MW,1.210)].copy()
raw['job']=np.where(raw.RH_recovery>0,'both','LP')
raw['recovery']=raw.LP_recovery
raw['dp']=(2400-raw.dp_Pa)/625
cols=['Tlow','Thigh','dp','LPin','LPdef','cond']
g=raw[cols].to_numpy()
raw['minimum']=g.min(1)
raw['binding']=g.argmin(1)
g_alt=g.copy()
g_alt[:,2]=(2400-raw.dp_eos_Pa)/625
raw['exact']=g_alt.min(1)
raw['index_exact']=g_alt.argmin(1)
def pair(job):
    measurements=raw.loc[raw.job.eq(job)]
    def at(r):
        return measurements.loc[np.isclose(measurements.recovery,r)].set_index('seed').sort_index()
    start,finish=at(.65),at(.85)
    assert len(start)==len(finish)==247 and start.index.equals(finish.index)
    return pd.DataFrame(dict(x=finish.LPdef-start.LPdef,y=finish.minimum-start.minimum,
                             limiting=finish.binding,check=finish.exact-start.exact))
a,b=pair('LP'),pair('both')
assert a.index.equals(b.index)
assert (a.x>0).all() and (b.x>0).all()
def counts(values,k=None):
    sel=values if k is None else values[values.limiting.eq(k)]
    return int((sel.y<0).sum()),int((sel.y>0).sum())
assert counts(a)==(198,49) and counts(b,5)==counts(b)==(0,247)
assert counts(a,2)==(150,29) and counts(a,0)==(48,3) and counts(a,5)==(0,17)
assert (a.check<0).sum()==197 and (b.check<0).sum()==0
assert ((a.check<0)!=(a.y<0)).sum()==1
print('Mean change at 1.210 MW, RH untreated / 75% recovery',a.y.mean(),b.y.mean())
print('Steam-property sensitivity, mean change',a.check.mean(),b.check.mean())

font='Times New Roman'
for w in ['normal','bold']:
    findfont(FontProperties(family=font,weight=w),fallback_to_default=False)
ink,blue,red,sub,grid='#202329','#165D9A','#C7481D','#445765','#CCD5DC'
plt.rcParams.update({'font.family':font,'font.size':9.4,'axes.labelsize':9.7,
    'xtick.labelsize':9.1,'ytick.labelsize':9.1,'xtick.color':ink,'ytick.color':ink,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.62,'ytick.major.width':.62,
    'axes.linewidth':.62,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':ink,'axes.labelcolor':ink,'text.color':ink,'pdf.fonttype':42,
    'ps.fonttype':42,'axes.unicode_minus':True,'figure.facecolor':'white','axes.facecolor':'white'})
W=158.5*72/25.4
H=222.0
fig=plt.figure(figsize=(W/72,H/72),dpi=144)
def label(x,y,msg,size=9.6,color=ink,align='left',bold=False):
    return fig.text(x/W,1-y/H,msg,ha=align,va='center',fontsize=size,color=color,
                    weight='bold' if bold else 'normal')
def line(x1,x2,y,color=grid,lw=.55):
    fig.add_artist(Line2D([x1/W,x2/W],[1-y/H]*2,transform=fig.transFigure,color=color,lw=lw,solid_capstyle='butt'))
def tag(x,y,c,marker):
    fig.add_artist(Line2D([x/W],[1-y/H],transform=fig.transFigure,marker=marker,ms=4.8,
               markeredgecolor=c,markeredgewidth=.8,markerfacecolor='white' if c==blue else c,linestyle='none'))

label(4,9,'(a)  Changes in operating margins',10.5,bold=True)
label(261,9,'(b)  Binding limits at 85% LP recovery',10.3,bold=True)
tag(47,29,blue,'o')
label(54,29,'RH untreated',9.6)
tag(141,29,red,'^')
label(148,29,'RH recovery of 75%',9.6)
ax=fig.add_axes([43.5/W,33/H,201.5/W,(H-76)/H])
ax.set_xlim(.048,.122);ax.set_ylim(-.112,.068)
ax.set_xticks([.05,.06,.07,.08,.09,.1,.11,.12])
ax.set_yticks([-.1,-.08,-.06,-.04,-.02,0,.02,.04,.06])
ax.set_yticklabels(['−0.10','−0.08','−0.06','−0.04','−0.02','0','0.02','0.04','0.06'])
ax.set_ylabel('Change in minimum system margin',labelpad=2.8)
ax.set_xlabel('Change in LP output margin',labelpad=3.6)
ax.tick_params(pad=3)
ax.set_axisbelow(True)
ax.grid(axis='y',color=grid,lw=.45,linestyle=(0,(2,3)))
ax.axhline(0,color='#505B66',lw=.77)
ax.scatter(a.x,a.y,s=11.3,marker='o',facecolors='none',edgecolors=blue,linewidths=.62,alpha=.83)
ax.scatter(b.x,b.y,s=10.6,marker='^',facecolors=red,edgecolors='none',alpha=.63)
left=261; right=W-3.8
mid1,mid2=392.6,430.5
line(left,right,19,ink,.72)
label(left+2,29,'Constraint',9.6,bold=True)
label(mid1,29,'Lower',9.5,align='center',bold=True)
label(mid2,29,'Higher',9.5,align='center',bold=True)
line(left,right,38,ink,.55)
def data(y,msg,t,hi=False):
    label(left+2,y,msg,9.55,bold=hi)
    label(mid1,y,str(t[0]),9.6,bold=hi,align='center')
    label(mid2,y,str(t[1]),9.6,bold=hi,align='center')
label(left+2,51,'RH untreated',9.85,blue,bold=True)
data(69,'RH pressure drop',counts(a,2))
data(86,'RH outlet temperature',counts(a,0))
data(103,'Condenser backpressure',counts(a,5))
line(left,right,112)
data(123,'All states',counts(a),True)
line(left,right,134,ink,.56)
label(left+2,147,'RH recovery of 75%',9.85,red,bold=True)
data(165,'Condenser backpressure',counts(b,5))
line(left,right,175)
data(186,'All states',counts(b),True)
line(left,right,197,ink,.72)

fig.canvas.draw()
rend=fig.canvas.get_renderer()
artists=list(fig.texts)+list(ax.get_xticklabels())+list(ax.get_yticklabels())+[ax.xaxis.label,ax.yaxis.label]
bounds=[(t.get_text(),t.get_window_extent(rend)) for t in artists]
for i,(name,u)in enumerate(bounds):
    assert u.x0>0 and u.y0>0 and u.x1<fig.bbox.width and u.y1<fig.bbox.height,(name,u)
    for name2,v in bounds[:i]:assert not u.overlaps(v),(name,name2)
for ext in ['pdf','png']:
    fig.savefig(out/('Fig4.'+ext),dpi=600,facecolor='white')
plt.close(fig)
with Image.open(out/'Fig4.png') as im:
    assert np.allclose(im.size,[round(W*600/72),round(H*600/72)],atol=1)
    assert max(abs(d-600)for d in im.info['dpi'])<.1
with pm.open(out/'Fig4.pdf')as doc:
    assert len(doc)==1 and abs(doc[0].rect.width-W)<.01 and abs(doc[0].rect.height-H)<.01
    assert not doc[0].get_images()
    assert all('TimesNewRoman' in f[3] and len(doc.extract_font(f[0])[3])>3000 for f in doc[0].get_fonts())
    print('PDF dimensions',doc[0].rect,'Embedded fonts',[(f[3],f[2]) for f in doc[0].get_fonts()])
