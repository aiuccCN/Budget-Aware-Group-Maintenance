"""Produce Figures 7, 8 and 10 from the verified full cells only."""
from pathlib import Path
from values14 import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,MultipleLocator
import pymupdf as pdf
from PIL import Image
import sys
font='Times New Roman'
font_manager.findfont(font,fallback_to_default=False)
ink,blue,grey,grid,red='#202329','#165D9A','#51606A','#D1D9DF','#A44829'
plt.rcParams.update({'font.family':font,'font.size':9.5,'xtick.labelsize':9.2,'ytick.labelsize':9.2,'axes.labelsize':9.7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':ink,'axes.labelcolor':ink,
 'xtick.color':ink,'ytick.color':ink,'text.color':ink,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.major.size':3,'ytick.major.size':3,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.pad_inches':0})
out=private_output
out.mkdir(exist_ok=True)
W=160/25.4
def save(fig,num):
 fig.canvas.draw()
 for ax in fig.axes:
    for label in [ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels(),*ax.texts]:
        if not label.get_visible() or not label.get_text():continue
        ext=label.get_window_extent()
        if label in ax.get_yticklabels() or label in ax.get_xticklabels():
            if label in ax.get_xticklabels() and not min(ax.get_xlim())<=label.get_position()[0]<=max(ax.get_xlim()):continue
            if label in ax.get_yticklabels() and not min(ax.get_ylim())<=label.get_position()[1]<=max(ax.get_ylim()):continue
        assert ext.y0>=-1 and ext.x0>=-1 and ext.x1<=fig.bbox.width+1 and ext.y1<=fig.bbox.height+1,(label,ext,fig.bbox)
 for suf in ('png','pdf'):fig.savefig(out/f'Fig{num}.{suf}',dpi=600,facecolor='white',metadata=({'CreationDate':None,'Creator':None,'Producer':None} if suf=='pdf' else {}))
 plt.close(fig)
 with pdf.open(out/f'Fig{num}.pdf') as doc:
    p=doc[0];assert all('TimesNewRoman' in ft[3] and doc.extract_font(ft[0])[3] for ft in p.get_fonts())
    assert not p.get_images()
    p.get_pixmap(matrix=pdf.Matrix(2.05,2.05)).save(out/f'preview{num}.png')
    print('Verified',num,p.rect)
def title(ax,t,dx=0):
 ax.text(dx,1.08,t,fontweight='bold',fontsize=10.4,ha='left',va='bottom',transform=ax.transAxes)
def graph(ax):
 ax.set_axisbelow(True);ax.grid(True,axis='y',color=grid,linewidth=.48)
def figure7():
 fig,axs=plt.subplots(2,2,figsize=(W,5.05),dpi=144)
 fig.subplots_adjust(left=.107,right=.99,top=.805,bottom=.132,wspace=.215,hspace=.47)
 names=['Periodic','Corrective','Shi et al.','Yang et al.','Default fixed','Tuned fixed','Adaptive']
 arms='ABDECKG'
 styles=dict(A=(grey,'s',':'),B=(ink,'^','--'),C=(grey,'D','-.'),D=(red,'o','--'),E=(ink,'v','-'),K=(red,'s','--'),G=(blue,'o','-'))
 handles={}
 for j,pr in enumerate(['S','H']):
    for i,aset in enumerate(['ABDEG','CKG']):
        ax=axs[i,j]
        graph(ax)
        title(ax,f"({chr(97+2*i+j)})  "+('Synthetic' if j==0 else 'Field profile F1')+('' if i==0 else ', rolling policies'))
        for m in aset:
            col,mk,ls=styles[m]
            x=np.array([25,50,75,100],float)+{'D':-1.2,'E':1.2,'G':1.2 if i else 0,'K':-1.2}.get(m,0)
            vals=[row(m,pr,v).cost for v in fees]
            h=ax.plot(x,vals,marker=mk,linestyle=ls,color=col,lw=1.22 if m=='G' else .94,ms=4.2,mew=.9,mfc=col if m=='G' else 'white',clip_on=False)[0]
            handles[m]=h
        ax.set_xlim(18,107);ax.set_xticks([25,50,75,100])
        if i:ax.set_xlabel('Relative setup charge (%)')
        if j==0:ax.set_ylabel('Mean cycle cost')
 for rr in range(2):
    mi,ma=np.array([v.get_ylim() for v in axs[rr]]).T
    for ax in axs[rr]:
        ax.set_ylim(mi.min()-1,ma.max()+1);ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True,steps=[1,2,2.5,5,10]))
 fig.legend([handles[m] for m in arms[:4]],names[:4],loc='upper center',bbox_to_anchor=(.5,1.008),ncol=4,fontsize=9.45,handlelength=2.0,handletextpad=.47,columnspacing=1.8)
 fig.legend([handles[m] for m in arms[4:]],names[4:],loc='upper center',bbox_to_anchor=(.5,.954),ncol=3,fontsize=9.45,handlelength=2.0,handletextpad=.47,columnspacing=2.0)
 save(fig,7)
def figure8():
 rows=[('K','Tuned fixed'),('C','Default fixed'),('Q','PPO network'),('T','Terminal weights only'),('W','Surcharge only'),('N','No load reduction'),('U','No joint work'),('I','Interpolation'),('V','No filter increment')]
 fig,axs=plt.subplots(1,2,figsize=(W,3.62),dpi=144)
 fig.subplots_adjust(left=.253,right=.974,top=.865,bottom=.178,wspace=.23)
 for j,(ax,metric) in enumerate(zip(axs,['cost','hours'])):
    title(ax,['(a)  Cycle cost','(b)  Downtime'][j])
    ax.set_axisbelow(True);ax.grid(True,axis='x',color=grid,linewidth=.46)
    ax.spines['left'].set_visible(False)
    ax.set_yticks(range(len(rows)),[x[1] if j==0 else '' for x in rows],fontsize=9.45)
    ax.tick_params(axis='y',length=0,pad=6)
    ax.axvline(0,color=ink,lw=.72,ls='--',zorder=1)
    ax.axhline(4.5,color=grid,linewidth=.6)
    ax.axhspan(-.45,.45,color='#EDF3F9',zorder=-2,lw=0)
    ax.set_ylim(len(rows)-.45,-.58)
    for k,(m,label) in enumerate(rows):
        z=diff(m,metric)
        col=blue if k==0 else ink if k<5 else grey
        ax.errorbar(z['mean'],k,xerr=[[z['mean']-z.lo],[z.hi-z['mean']]],color=col,capsize=2.55,elinewidth=1.06,mew=.96,marker='D' if k==0 else 'o',ms=4.4,mfc=col if k<=4 else 'white',zorder=3)
    l,r=ax.get_xlim();ax.set_xlim(min(l,-.15*r),r*1.05)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10],integer=True))
    ax.set_xlabel(['Difference (cost units)','Difference (h)'][j],labelpad=4)
 save(fig,8)
def figure10():
 fig,axs=plt.subplots(2,2,figsize=(W,4.83),dpi=144)
 fig.subplots_adjust(left=.111,right=.99,bottom=.135,top=.845,wspace=.23,hspace=.56)
 series=[('S','Synthetic',blue,'o','-'),('H','Field profile F1',red,'s','--')]
 for j in range(2):
    for i,metric in enumerate(['cost','hours']):
        ax=axs[i,j];graph(ax)
        title(ax,f'({chr(97+i*2+j)})  '+('Setup charge' if j==0 else 'Observation spacing'))
        for p,lab,c,m,ls in series:
            x=np.arange(1,9)*12.5 if j==0 else np.arange(1,11)
            ys=[row('G',p,t*.0145)[metric] if j==0 else row('G',p,stride=t)[metric] for t in x]
            ax.plot(x,ys,label=lab,color=c,ls=ls,marker=m,lw=1.04,mew=.8,ms=3.65,mfc=c if p=='S' else 'white')
        ax.set_ylabel('Mean cycle cost' if i==0 else 'Downtime (h)',labelpad=4)
        if j==0:ax.set_xlim(8,104);ax.set_xticks([12.5,25,50,75,100],['12.5','25','50','75','100'])
        else:ax.set_xlim(.55,10.45);ax.set_xticks(range(1,11))
        if i==1:ax.set_xlabel('Relative setup charge (%)' if j==0 else 'Spacing (periods)')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
 fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1),ncol=2,fontsize=10,handlelength=2.8,columnspacing=3)
 save(fig,10)
if __name__=='__main__':
 for q in sys.argv[1:] or ['7','8','10']:globals()['figure'+q]()
