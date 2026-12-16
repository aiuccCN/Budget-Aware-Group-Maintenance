"""Generate Fig. 5 from the processed field records and filter history in the current directory."""
import csv
from pathlib import Path
from matplotlib import use
use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.font_manager import FontProperties,findfont
from PIL import Image
import pymupdf
import os
if not os.getenv('BGM_PRIVATE_ROOT'):
    raise SystemExit('Set BGM_PRIVATE_ROOT to the private input directory outside Git.')
base=Path(os.environ['BGM_PRIVATE_ROOT']).expanduser().resolve(strict=True)
if any((p/'.git').exists() for p in (base,*base.parents)):
    raise SystemExit('Keep private inputs and figure outputs outside Git.')
private_output=Path(os.getenv('BGM_PRIVATE_OUTPUT',str(base/'figures_anonymous'))).expanduser().resolve()
if any((p/'.git').exists() for p in (private_output,*private_output.parents)):
    raise SystemExit('Choose a private output directory outside Git.')
D=private_output
D.mkdir(exist_ok=True)
def read(name):
    with (base/'event_b'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
data=read('FigFilter.csv')
coeff=read('TableFilter.csv')
groups=[[r for r in data if r['coordinate']==str(p)] for p in range(1,5)]
assert len(data)==192
for group,row in zip(groups,coeff):
    assert [int(r['period']) for r in group]==list(range(48))
    assert float(row['initial_drift_mean'])==float(group[0]['drift'])
    assert float(row['initial_drift_var'])==float(group[0]['drift_var'])
    assert all(r['policy']=='full' and r['seed']=='71030' for r in group)
    assert [int(r['period']) for r in group if r['updated']=='0']==[20,21,38,39]
outages=[(int(r['period']),int(r['period'])+2) for r in groups[0] if int(r['lp_started'])==2]
assert outages==[(19,21),(37,39)]
for start,end in outages:
    assert int(groups[0][end-1]['lp_completed'])==2
    assert all(float(groups[0][i]['hours'])==0 for i in range(start,end))
font='Times New Roman'
findfont(FontProperties(family=font),fallback_to_default=False)
plt.rcParams.update({'font.family':font,'font.size':9.4,'axes.labelsize':9.5,
                     'legend.fontsize':9.2,'axes.titlesize':9.8,
                     'xtick.labelsize':9.1,'ytick.labelsize':9.1,
                     'xtick.direction':'out','ytick.direction':'out',
                     'xtick.major.size':3,'ytick.major.size':3,
                     'xtick.major.width':.65,'ytick.major.width':.65,
                     'axes.linewidth':.72,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'ps.fonttype':42,'axes.edgecolor':'#202329',
                     'axes.labelcolor':'#111318','legend.frameon':False,'axes.titlepad':7})

from matplotlib.lines import Line2D
W,H=6.24*72,4.40*72
fig=plt.figure(figsize=(W/72,H/72),dpi=144,facecolor='white')
ink='#24272B'
blue='#165D9A'
green='#008172'
red='#C7481D'
grey='#687078'
light='#DAE2E7'
def tag(x,y,t,fs=9.2,bold=False,color=ink,ha='left',ital=False):
    return fig.text(x/W,y/H,t,size=fs,weight='bold' if bold else 'normal',ha=ha,va='center',
                    color=color,fontstyle='italic' if ital else 'normal')
def bar(x0,x1,y,c='#A5B1B9',width=.60):
    fig.add_artist(Line2D([x0/W,x1/W],[y/H,y/H],color=c,lw=width,
                           solid_capstyle='butt',transform=fig.transFigure))
def mark(x,y,shape,sz,col,fill):
    fig.add_artist(Line2D([x/W],[y/H],ls='none',marker=shape,markersize=sz,
                           color=col,markerfacecolor=fill,markeredgewidth=.9,
                           transform=fig.transFigure))
tag(3,308,'Simulated history 71030 under the proposed policy',10.5,True)
bar(238,W-4,308)
colors=[ink,red,blue,green]
labels=['RH heat transfer','RH resistance','LP flow capacity','LP efficiency']
styles=['-',(0,(4.0,1.45)),'-',(1,(3.0,1.2,1.0,1.2))]
markers=['o','s','^','D']
shade='#E1E4E7'
panels=[('drift',1000,'(a)  Mean drift (×10⁻³)',[10,14,18,22,26],(8,28)),
        ('drift_var',1e6,'(b)  Drift variance (×10⁻⁶)',[0,20,40,60,80],(0,87))]
traces=[]
for i,(key,factor,title,ticks,ylim) in enumerate(panels):
    ax=fig.add_axes([(20+i*227)/W,178/H,195/W,87/H])
    ax.set_title(title,loc='left',pad=5.15)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#D6D9DD',lw=.47,zorder=-2)
    for start,end in outages:
        ax.axvspan(start,end,color=shade,lw=0,zorder=-1)
    for j,group in enumerate(groups):
        line,=ax.plot(range(48),[float(r[key])*factor for r in group],color=colors[j],
                      ls=styles[j],lw=1.09,marker=markers[j],markersize=2.85,
                      markerfacecolor='white',markeredgewidth=.79,markevery=(3+j,8),
                      solid_capstyle='round',label=labels[j],zorder=3+j)
        if i==0:
            traces.append(line)
    ax.set_xlim(0,47.25)
    ax.set_xticks([0,8,16,24,32,40,47])
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks)
    ax.tick_params(pad=2.7)
    ax.set_xlabel('Period',labelpad=3.15)
leg=fig.legend(handles=traces+[Patch(facecolor=shade,edgecolor='none',label='LP cleaning')],
               loc='center',bbox_to_anchor=(.50,292.5/H),ncol=5,handlelength=1.92,
               columnspacing=1.18,handletextpad=.48,borderaxespad=0,borderpad=.12)
tag(3,137,'Field records',10.5,True)
bar(72,W-4,137)
tag(3,118.8,'(c)  Episodes with sufficient uninterrupted time offline',9.8)
events=read('field_event_table.csv')
count=len(events)
assert count>0
groups=[('RH cleaning',72),('LP or parallel cleaning',144),('Sequential cleaning',216)]
tag(4,98.5,'Cleaning schedule',9.3,True)
tag(144,98.5,'Hours',9.3,True,ha='right')
tag(229.5,98.5,'First interval',9.3,True,ha='center')
tag(374.5,98.5,'Longest interval',9.3,True,ha='center')
bar(3,W-4,89.7,ink,.65)
for i,(label,duration) in enumerate(groups):
    y=77-i*23
    tag(4,y,label,9.35)
    tag(144,y,str(duration),9.35,ha='right')
    for j,(key,colour) in enumerate([('first_strict_h',ink),('longest_strict_h',blue)]):
        n=sum(float(row[key])>=duration for row in events)
        x0=174+j*145
        for k in range(count):
            pitch=90/count
            bar(x0+pitch*k,x0+pitch*k+pitch*(8/9),y,colour if k<n else '#E0E5E9',7.5)
        tag(x0+97,y,f'{n}/{count}',9.5,color=colour)
bar(3,W-4,17.9,ink,.65)
tag(4,7.0,'Each segment represents one of the five episodes.' if count == 5 else 'Each segment represents one episode.',9.0,color='#41474F')

for ext in ['pdf','png']:
    fig.savefig(D/('Fig5.'+ext),dpi=600,facecolor='white',metadata=({'CreationDate':None,'Creator':None,'Producer':None} if ext=='pdf' else {}),pad_inches=0)
plt.close(fig)
doc=pymupdf.open(D/'Fig5.pdf')
page=doc[0]
assert all('TimesNewRoman' in row[3] for row in page.get_fonts())
assert not page.get_images()
spans=[s for block in page.get_text('dict')['blocks'] for l in block['lines'] for s in l['spans']]
for dpi in [100,174]:
    page.get_pixmap(dpi=dpi,alpha=False).save(D/('Fig5_proof_'+str(dpi)+'.png'))
assert min(s['size'] for s in spans)>8.8
for i,s in enumerate(spans):
    box=pymupdf.Rect(s['bbox'])
    if not page.rect.contains(box):
        print('OUTSIDE',s['text'],box)
    for prev in spans[:i]:
        if (box & pymupdf.Rect(prev['bbox'])).get_area()>.1:
            print('OVERLAP',prev['text'],s['text'])
print('PDF size in inches',round(page.rect.width/72,2),round(page.rect.height/72,2),
      'min font size',min(s['size'] for s in spans),page.get_fonts())
with Image.open(D/'Fig5.png') as im:
    print('PNG',im.size,im.info)
