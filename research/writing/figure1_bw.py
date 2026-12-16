"""Draw a process diagram in physical points, preserving editable PDF text."""
from pathlib import Path
from math import hypot
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib import font_manager
from PIL import Image
import pymupdf
D=Path(__file__).resolve().parent/'aligned'
D.mkdir(exist_ok=True)
font='Times New Roman'
mpl.rcParams.update({'font.family':font, 'pdf.fonttype':42, 'ps.fonttype':42,
                     'savefig.pad_inches':0,'savefig.facecolor':'white'})
W=160*72/25.4
H=444
f=plt.figure(figsize=(W/72,H/72),dpi=144,facecolor='white')
a=f.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
a.set_axis_off()
ink=blue=teal=red=rule=line=slate='#000000'
sky=mint=peach=white=soft='#FFFFFF'
L,R=4,422
C=(L+R)/2
x1,x2,x3=65,213,361
# Leave an additional line in the planning block for the first decision.
texts=[]
def txt(x,y,s,size=9.4,weight=False,color=ink,ha='center',rot=0,width=None,ital=False):
    assert size>=8.8
    prop=font_manager.FontProperties(family=font,size=size,
        weight='bold' if weight else 'normal',style='italic' if ital else 'normal')
    font_manager.findfont(prop,fallback_to_default=False)
    t=a.text(x,y,s,ha=ha,va='center',rotation=rot,fontproperties=prop,
             color=color,transform=a.transData,zorder=8)
    texts.append((t,width))
def rect(l,t,r,b,fc=white,ec=rule,lw=.64):
    a.add_patch(Rectangle((l,t),r-l,b-t,edgecolor=ec,facecolor=fc,
                          linewidth=lw,joinstyle='miter',zorder=3))
def path(points,c=line,lw=.69,arrow=False,dashed=False):
    pts=list(points)
    if arrow:
        p=pts[-2];x,y=pts[-1]
        dx,dy=x-p[0],y-p[1];d=hypot(dx,dy)
        u,v=dx/d,dy/d
        leng=4.6;half=2.18
        q=(x-u*leng,y-v*leng)
        pts[-1]=(x-u*leng*.76,y-v*leng*.76)
        a.add_patch(Polygon([(x,y),(q[0]+half*v,q[1]-half*u),
                             (q[0]-half*v,q[1]+half*u)],closed=True,
                             facecolor=c,edgecolor='none',zorder=6))
    a.plot(*zip(*pts),color=c,lw=lw,solid_capstyle='butt',solid_joinstyle='miter',
           zorder=5,ls=(0,(4.0,2.5)) if dashed else '-')
def down(x,s,e,c=line):
    path([(x,s),(x,e)],c,arrow=True)
def cell(l,t,r,b,title,lines,ec=rule,fc=white,hc=ink,size=9.35):
    rect(l,t,r,b,fc,ec,1.10 if t==3 else .82 if t==355 else .62)
    mid=(l+r)/2
    yc=(t+b)/2
    if isinstance(lines,str):lines=[lines]
    ystart=yc-(len(lines)*11.35+1.7)/2
    txt(mid,ystart,title,10.4,True,hc,width=r-l-7)
    for i,t in enumerate(lines):
        txt(mid,ystart+13.0+i*11.35,t,size,width=r-l-7)
def bar(t,b,head,s1,s2,fc=white,ec=rule,hc=ink):
    rect(L,t,R,b,fc,ec,1.25 if t==200 else .96 if t>=397 else .62)
    xcut=115
    yc=(t+b)/2
    path([(xcut,t+6),(xcut,b-6)],ec,.55)
    if isinstance(head,str):
        txt((L+xcut)/2,yc,head,10.55,True,hc,width=xcut-L-6)
    else:
        txt((L+xcut)/2,yc-5.6,head[0],10.55,True,hc,width=xcut-L-6)
        txt((L+xcut)/2,yc+6.1,head[1],9.2,False,hc,width=xcut-L-6)
    lines=[s1,s2] if isinstance(s2,str) else [s1]+s2
    for i,s in enumerate(lines):
        txt(xcut+10,yc-5.8*(len(lines)-1)+11.6*i,s,9.4,ha='left',width=R-xcut-15)
# Input and independent routes into condition identification.
cell(L,3,R,36,'Initial measurements or measurements from the preceding period in service',
     'Ten signals with 151 samples each, plus a separate measurement of RH pressure drop',
     blue,sky,blue)
for x in (105,321):
    down(x,36,48)
cell(L,48,206,94,'Signal reconstruction',
     ['Fit 12 temporal motifs jointly to seven signals','to reconstruct missing observations.'])
cell(220,48,R,94,'Hydraulic residual',
     ['Estimate RH flow resistance from','the measured pressure drop.'])
for x in (105,321):
    down(x,94,106)
bar(106,141,['Thermal model fit','Four degradation states'],
    'RH loss of heat transfer and increase in flow resistance',
    'LP losses of flow capacity and isentropic efficiency')
down(C,141,153)
bar(153,188,['Thermal forecast','Six operating limits'],
    'Predict margins for both RH temperature bounds, RH pressure drop,',
    'LP inlet pressure, LP output deficit and condenser backpressure.')
down(C,188,200)
bar(200,249,['Rolling MILP','Up to five periods'],
    'Group jobs and set output at or above 1.080 MW.',
    ['Respect the remaining budget and the duration of shared outages.',
     'Send only the first action to the controller.'],sky,blue,blue)
# Only planned online actions and fallback candidates are tested.
down(x1,249,278)
down(x2,249,278)
down(x3,249,355)
txt(x1+6,262,'Online plan',9.25,False,slate,'left')
txt(x2+6,262,'No feasible plan',9.25,False,slate,'left')
txt(x3-5,262,'Planned outage',9.25,False,slate,'right')
cell(L,278,126,321,'Nonlinear check',
     ['Test margins at the start','and end of the period.'],size=9.25)
cell(151,278,275,321,'Nonlinear fallback',
     ['Test affordable online','actions and restarts.'],size=9.25)
path([(126,301),(151,301)],arrow=True)
txt(138.5,293,'Fail',9,False,slate)
txt(x3+6,296,'Execute',9.4,False,slate,ha='left')
txt(x3+6,308,'directly',9.4,False,slate,ha='left')
down(x1,321,355)
txt(x1-6,337,'Pass',9.15,False,slate,'right')
down(x2,321,355)
txt(x2+5,344,'None',9.05,False,slate,'left')
path([(167,321),(167,332),(107,332),(107,355)],arrow=True)
path([(259,321),(259,332),(319,332),(319,355)],arrow=True)
txt(137,344,'Online',9.05,False,slate)
txt(289,344,'Offline',9.05,False,slate)
cell(L,355,126,388,'Operate online','Dispatch at selected load',teal,mint,teal)
cell(151,355,275,388,'Protective standby','Wait one period',red,peach,red)
cell(300,355,R,388,'Start outage','Carry out selected jobs',teal,mint,teal)
for x in [x1,x2,x3]:
    down(x,388,401)
bar(401,440,['Period accounting','and state update'],
    'Record costs, downtime and the remaining maintenance budget.',
    'At repair completion, update the degradation mean and variance.',mint,teal,teal)
# Closed-loop feedback terminates at the next review, not within an outage.
feedback=444
path([(R,420.5),(feedback,420.5),(feedback,19.5),(R,19.5)],teal,.88,True,True)
txt(434,220,'After downtime, use the forecast until measurements resume',9.55,False,teal,rot=90)
f.canvas.draw()
renderer=f.canvas.get_renderer()
for i,(t,limit) in enumerate(texts):
    box=t.get_window_extent(renderer)
    if limit and box.width/2>limit:
        print('TOO WIDE',t.get_text(),round(box.width/2,2),limit)
    for t2,_ in texts[:i]:
        if box.overlaps(t2.get_window_extent(renderer)):
            print('OVERLAP',t.get_text(),t2.get_text())
for ext in ['pdf','png']:
    f.savefig(D/f'Fig1.{ext}',dpi=600,facecolor='white',pad_inches=0)
plt.close(f)
pdf=pymupdf.open(D/'Fig1.pdf')
page=pdf[0]
assert len(page.get_images())==0
assert all('TimesNewRoman' in item[3] for item in page.get_fonts())
spans=[s for block in page.get_text('dict')['blocks'] for l in block['lines'] for s in l['spans']]
print('PDF',page.rect,'min point size',min(s['size'] for s in spans),page.get_fonts())
pix=page.get_pixmap(matrix=pymupdf.Matrix(2.3,2.3),alpha=False)
pix.save(D/'Fig1_preview.png')
with Image.open(D/'Fig1.png') as im:
    print('PNG',im.size,im.info)
