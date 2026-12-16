"""Decision timelines for history 71030, dimensions in physical points.
Use the paired histories stored beside this script. The PDF graphics remain vector.
"""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.colors import to_rgb
root=Path(__file__).resolve().parent/'aligned'
root.mkdir(exist_ok=True)
def read(name):
 with (root.parent/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
events=('none','RH_required','RH_only')
T=read('event_trace.csv')
P=read('event_plans.csv')
rows={arm:{int(q['step']):q for q in T if q['policy']=='full' and q['event']==arm} for arm in events}
plans={s:[q for q in P if q['policy']=='full' and q['event']=='none' and int(q['review'])==s] for s in range(16,20)}
assert all(list(d)==list(range(48)) for d in rows.values())
assert all(len(d)==5 for d in plans.values())
font='Times New Roman'
for weight in ['normal','bold']:
 font_manager.findfont(font_manager.FontProperties(family=font,weight=weight),fallback_to_default=False)
plt.rcParams.update({'font.family':font,'font.size':9.5,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','hatch.linewidth':.57,'lines.solid_capstyle':'butt','axes.unicode_minus':True})
black='#24272B';blue='#165D9A';red='#C7481D';green='#008172';grey='#687078';guide='#D6D9DD'
def wash(c,x):
 return tuple(1-(1-v)*x for v in to_rgb(c))
W=16*72/2.54
def canvas(cm):
 global f,a,H,labels
 H=cm*72/2.54
 f=plt.figure(figsize=(W/72,H/72),dpi=160,facecolor='white')
 a=f.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
 a.axis('off');labels=[]
def txt(x,y,t,color=black,align='center',size=9.4,bold=False):
 item=a.text(x,y,t,color=color,fontsize=size,va='center',ha=align,fontweight='bold' if bold else 'normal',zorder=6)
 labels.append(item)
def line(x,y,X,Y,c=black,lw=.65,ls='-',zorder=2):
 a.plot([x,X],[y,Y],color=c,lw=lw,ls=ls,zorder=zorder)
def box(x,y,w,h,face,edge='none',lw=.7,hatch=None):
 a.add_patch(Rectangle((x,y-h/2),w,h,facecolor=face,edgecolor=edge,linewidth=lw,hatch=hatch,zorder=3))
def dot(x,y,c=black,m='o',size=4):
 a.plot(x,y,color=c,marker=m,markersize=size,mew=.38,ls='none',zorder=5)
def arrow(x,y,X,Y,c=black):
 a.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',color=c,mutation_scale=7,linewidth=.85,shrinkA=0,shrinkB=0,zorder=5))
def head(x,y,mark,name):
 txt(x,y,mark,align='left',size=10,bold=True)
 txt(x+17,y,name,align='left',size=10)
def save(name):
 f.canvas.draw()
 renderer=f.canvas.get_renderer()
 seen=[]
 for obj in labels:
  b=obj.get_window_extent(renderer)
  assert b.x0>=0 and b.y0>=0 and b.x1<=f.bbox.width and b.y1<=f.bbox.height,(name,obj.get_text(),b)
  for key,prev in seen:
   assert not b.overlaps(prev),(name,key,obj.get_text())
  seen.append((obj.get_text(),b))
 for fmt in ['pdf','png']: f.savefig(root/(name+'.'+fmt),dpi=600,facecolor='white')
 if '--preview' in sys.argv: f.savefig(root/(name+'_preview.png'),dpi=170,facecolor='white')
 plt.close(f)
 print(name,len(labels),'text bounds checked',round(W/72*2.54,2),round(H/72*2.54,2),'cm')
def plan():
 canvas(6.0)
 head(3,9,'(a)','Plans at successive reviews')
 start=52;dx=27
 X=lambda s:start+(s-15.5)*dx
 for i in range(7):line(start+i*dx,23,start+i*dx,132,guide,.42)
 for i,s in enumerate(range(16,20)):
  y=32+22*i
  txt(start-6,y,'Review '+str(s),align='right')
  job=next(r for r in plans[s] if int(r['start']))
  j=int(job['step']);n=sum(int(r['outage']) for r in plans[s])
  assert j>=s
  if j>s:
   dot(X(s),y)
   arrow(X(s)+4,y,X(j-.5)-1.5,y,black)
   box(X(j-.5)+.5,y,dx*n-1,15,wash(blue,.095),blue)
   txt(X(j+(n-1)/2),y,job['plan'].split()[0],blue)
  else:
   box(X(j-.5)+.5,y,dx*n-1,15,blue)
   txt(X(j+(n-1)/2),y,job['plan'].split()[0],'white',bold=True)
 line(3,109,X(21.5),109,guide,.62)
 y=121
 txt(start-6,y,'Executed',align='right',bold=True)
 t=rows['none']
 j=next(s for s,r in t.items() if int(r['lp_started'])==2)
 end=next(s for s,r in t.items() if int(r['lp_completed'])==2)
 assert (j,end)==(19,20)
 for s in range(16,22):
  if s<j or s>end:line(X(s)-dx*.43,y,X(s)+dx*.43,y,grey,1.35)
 box(X(j-.5)+.5,y,dx*(end-j+1)-1,15,blue)
 txt(X((j+end)/2),y,'LP','white',bold=True)
 for s in range(16,22): txt(X(s),142,str(s))
 txt(X(18.5),159,'Period (72 h)',size=9.6)
 head(234,9,'(b)','Maintenance balance (units)')
 L=257;R=W-6
 A=lambda s:L+(s-15.5)/(47.5-15.5)*(R-L)
 Y=lambda b:131-b*6.1
 for b in (0,4,8,12,16):
  line(L,Y(b),R,Y(b),guide,.45)
  txt(L-5,Y(b),str(b),align='right')
 line(L,24,L,Y(0))
 line(L,Y(0),R,Y(0))
 for s in [16,19,25,31,37,42,47]:
  line(A(s),Y(0),A(s),Y(0)+3)
  txt(A(s),142,str(s))
 txt((L+R)/2,159,'Period (72 h)',size=9.6)
 bal=[float(t[s]['budget_rem']) for s in range(16,48)]
 a.step([A(s) for s in range(16,48)],[Y(b) for b in bal],where='post',lw=1.58,color=blue,zorder=4)
 spends=[s for s in range(16,48) if float(t[s]['direct_cost'])>0]
 assert spends==[19,37]
 price=float(t[spends[0]]['direct_cost'])
 assert all(float(t[s]['direct_cost'])==price for s in spends)
 line(L,Y(price),R,Y(price),red,1.05,(0,(3,2)))
 txt(A(20),Y(price)+9,'LP cleaning costs %.2f'%price,red,'left')
 for i,s in enumerate(spends):
  y=Y(float(t[s]['budget_rem']))
  dot(A(s),y,blue,size=4.7)
  txt(A(s)+5,y-8,'%.2f'%float(t[s]['budget_rem']),blue,'left',bold=True)
  txt(A(s)+3-13*i,27+16*i,('First LP cleaning','Second LP cleaning')[i],black,'left',size=9.1)
  arrow(A(s)-3,34+16*i,A(s)-3,y-5,grey)
 save('Fig2')
def event():
 assert all(int(r['rh_started'])!=1 for series in rows.values() for r in series.values())
 assert all(r['mode']=='in_service' and not int(r['derate_idx']) for series in rows.values() for t,r in series.items() if 23<=t<35)
 assert all( r['mode']=='in_service' and not int(r['derate_idx']) for series in rows.values() for t,r in series.items() if t<17 )
 canvas(5.85)
 left=73;dx=18.8;right=left+6*dx+17
 head(3,9,'(a)','First outage')
 head(right,9,'(b)','Later operation')
 Y=[36,68,100]
 for x0,s0,n in ((left,17,6),(right,35,13)):
  X=lambda s:x0+(s-s0+.5)*dx
  for i in range(n+1):line(x0+i*dx,22,x0+i*dx,113,guide,.42)
  for s in range(s0,s0+n):txt(X(s),123,str(s))
  for i,arm in enumerate(events):
   y=Y[i];t=rows[arm]
   line(x0,y,x0+dx*n,y,grey,1.08)
   if s0==17:
    txt(left-6,y,('No order','Joint at 18','RH only at 18')[i],align='right')
    if i:
     dot(X(18),y-12,red,'v',5.2)
   s=s0
   while s<s0+n:
    r=t[s]
    if r['mode']=='planned_outage_start':
     end=s+1
     while end<48 and t[end]['mode']=='planned_outage_continue':end+=1
     lab=' + '.join(c for c,k in [('RH','rh_started'),('LP','lp_started')] if int(r[k])>=2)
     box(X(s)-dx/2+.3,y,(end-s)*dx-.6,15,blue)
     txt(X((s+end-1)/2),y,lab,'white',size=9.2,bold=True)
     s=end;continue
    if r['forced_standby']=='True':
     end=s+1
     while end<48 and t[end]['forced_standby']=='True':end+=1
     box(X(s)-dx/2+.3,y,(end-s)*dx-.6,15,wash(red,.11),red,.62,'////')
     s=end;continue
    if int(r['derate_idx'])>0:dot(X(s),y,green,'D',5.1)
    s+=1
 for y in Y:
  for x in [left+dx*6+6,left+dx*6+10]:line(x-1,y+3,x+1,y-3,grey,.9)
 txt((left+right+13*dx)/2,137,'Period (72 h)',size=9.6)
 y=155
 dot(13,y,red,'v',5.2)
 txt(21,y,'Mandatory RH order',align='left')
 box(117,y,15,9,blue);txt(137,y,'Offline cleaning',align='left')
 box(213,y,15,9,wash(red,.11),red,.62,'////');txt(233,y,'Standby',align='left')
 dot(288,y,green,'D',5.1);txt(296,y,'Reduced load',align='left')
 line(363,y,377,y,grey,1.08);txt(383,y,'In service',align='left')
 save('Fig3')
if __name__=='__main__':plan();event()

