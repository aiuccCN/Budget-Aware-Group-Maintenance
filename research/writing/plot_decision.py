"""Figure 9. Conditional validation contrasts at the same opportunity. No estimator is refitted."""
from plots14 import *
import pandas as pd
from pathlib import Path
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
def draw():
    t=pd.read_csv(base/'cutoffs/cell_outcomes.csv').query("metric=='cost'")
    t['profile']=t['profile'].str.replace('^H','F',regex=True)
    order=['short_high','short_low','long_high','long_low']
    titles=['< 25, high','< 25, low','≥ 25, high','≥ 25, low']
    labels=['Synthetic','F1','F2']
    assert len(t)==12 and t.n.min()>0
    ybase=12.25
    fig=plt.figure(figsize=(W,3.87))
    left,right=.349,.710
    ax=fig.add_axes((left,.156,right-left,.72))
    ax.set_ylim(-.59,13.49)
    xmn=min(-20.,np.floor((t.low95.min()-3)/20)*20)
    xmx=max(80.,np.ceil((t.high95.max()+3)/20)*20)
    ax.set_xlim(xmn,xmx)
    for x in ['top','left','right']:ax.spines[x].set_visible(False)
    ax.tick_params(axis='y',left=False,labelleft=False)
    ax.set_xticks(np.arange(xmn,xmx+1,20.))
    ax.tick_params(axis='x',labelsize=8.9,length=2.8)
    ax.axvline(0,color=ink,lw=.85,zorder=1)
    xf=lambda xx:(xx-left)/(right-left)
    def textat(xx,y,s,align='left',bold=False,sz=9.25,c=ink,yy=False):
        return ax.text(xf(xx),y,s,ha=align,va='center',fontsize=sz,fontweight=('bold' if bold else 'normal'),color=c,
                      clip_on=False,transform=(ax.transAxes if yy else ax.get_yaxis_transform()))
    def divider(y,lw=.45,color=grid):
        ax.plot([xf(.004),xf(.996)],[y,y],transform=ax.get_yaxis_transform(),clip_on=False,lw=lw,color=color,solid_capstyle='butt')
    for x,title,al in [(.009,'Time, RH loss','left'),(.149,'Profile','left'),(.32,'n','right'),(.528,'Cost difference','center'),(.878,'Mean [95% interval]','center')]:
        textat(x,14.16,title,al,bold=True,sz=9.15)
    divider(14.86,.7,ink)
    divider(13.51,.62,ink)
    for j,(nm,lab) in enumerate(zip(order,titles)):
        top=12.77-3.6*j
        if j:divider(top+.8)
        textat(.009,top-1.035,lab,sz=9.45)
        for k,(group,label,marker,c) in enumerate(zip(['S','F1','F2'],labels,['o','s','D'],[blue,ink,grey])):
            rec=t[(t.profile==group)&(t.group==nm)].iloc[0]
            a,l,h=rec.estimate,rec.low95,rec.high95
            y=top-1.035*k
            textat(.149,y,label,sz=9.15)
            textat(.32,y,str(int(rec.n)),align='right',sz=9.15)
            textat(.784,y,f(a,1),'right',sz=9.15)
            textat(.800,y,'['+f(l,1)+', '+f(h,1)+']',sz=9.15)
            ax.errorbar(a,y,xerr=np.array([[a-l],[h-a]]),capsize=2,ecolor=c,color=c,marker=marker,
                        markersize=4,mfc=('white' if k==2 else c),mew=.8,elinewidth=.93,zorder=3)
    divider(-.59,.58,ink)
    ax.set_xlabel('Joint cleaning minus LP cleaning alone (cost units)',fontsize=9.8,labelpad=5)
    save(fig,9)
if __name__=='__main__':draw()