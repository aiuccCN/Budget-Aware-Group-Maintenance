"""Two timing cases for the lifetime-based grouping comparator. Run from any working directory."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parent/'aligned'
root.mkdir(exist_ok=True)
import io,pymupdf as pdf
panels=pdf.open()
font='Times New Roman'
for style,weight in [('normal','normal'),('italic','normal'),('normal','bold')]:
 font_manager.findfont(font_manager.FontProperties(family=font,weight=weight,style=style),fallback_to_default=False)
plt.rcParams.update({'font.family':font,'font.size':9.5,'pdf.fonttype':42,'ps.fonttype':42,
 'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic',
 'mathtext.bf':font+':bold','mathtext.fallback':None,
 'hatch.linewidth':.6,'lines.solid_capstyle':'butt'})
black='#24272B';blue='#165D9A';red='#C7481D';green='#008172';grey='#687078'
W=16*72/2.54;H=5.65*72/2.54
def path(t,x):
 return 4.20+16*(x<=t),min(t,x)
def draw(early):
 name='FigEarly' if early else 'FigLate'
 f=plt.figure(figsize=(W/72,H/72),dpi=155,facecolor='white')
 a=f.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
 a.axis('off')
 labels=[]
 def text(x,y,s,col=black,align='center',sz=9.5,bold=False):
  labels.append(a.text(x,y,s,va='center',ha=align,color=col,fontsize=sz,
      fontweight='bold' if bold else 'normal',zorder=7))
 def line(x,y,X,Y,col=grey,lw=.6,ls='-',z=1):
  a.plot([x,X],[y,Y],color=col,lw=lw,ls=ls,zorder=z)
 def box(x,y,w,h,fc,ec='none',hatch=None):
  a.add_patch(Rectangle((x,y-h/2),w,h,facecolor=fc,edgecolor=ec,hatch=hatch,lw=.6,zorder=3))
 def diamond(x,y):
  a.plot(x,y,marker='D',markersize=6.2,markerfacecolor=red,markeredgecolor='white',mew=.6,ls='none',zorder=6)
 colour=blue if early else green
 def change(x,y,w):
  if early:box(x,y,w,8,'#E5EFF7',blue,'////')
  else:box(x,y,w,8,'#D5F0EB',green,'\\\\')
 # X coordinates encode the ordering of events, not assumed numerical durations.
 origin=84;lo=149;hi=229;end=283
 g,r=(lo,hi) if early else (hi,lo)
 y0=27
 text(3,13,'(a)  Crossing' if early else '(b)  Crossing',bold=True,align='left')
 text(origin,13,'Review',sz=9.4)
 text(g,13,r'Joint start ($g$)',blue,sz=9.4)
 text(r,13,r'RH alone ($r$)',black,sz=9.4)
 text(317,13,'Δ RH cost',bold=True)
 text(405,13,'Δ operating time',bold=True)
 line(2,y0,W-2,y0,black,.7)
 line(2,127,W-2,127,black,.7)
 for k,col in [(g,blue),(r,black)]:
  line(k,29,k,125,col,.67,(0,(3,2.5)))
 for i,(x,y,title) in enumerate(zip([116,189,258],[44,77,110],['Before both','Between starts','After both'])):
  text(3,y,title,align='left')
  line(origin,y,end,y,'#BFC6CC',.72)
  line(origin,y-5,origin,y+5,black,.8)
  line(origin,y,min(x,lo),y,grey,4.3,z=2)
  if x>lo:change(lo,y,min(x,hi)-lo)
  diamond(x,y)
  cg,ug=path(g,x);cr,ur=path(r,x)
  dc=round(cg-cr)
  du=ug-ur
  assert dc==((-16 if early else 16) if i==1 else 0)
  assert du==(0,g-x,g-r)[i] if early else du==(0,x-r,g-r)[i]
  text(317,y,('−16' if dc<0 else '+16') if dc else '0',colour if dc else black,sz=10,bold=bool(dc))
  expr=(r'$g-X$' if early else r'$X-r$') if i==1 else r'$g-r$'
  text(405,y,expr if du else '0',colour if du else black,sz=10)
 y=144
 diamond(9,y)
 text(18,y,r'Threshold crossing ($X$)',align='left')
 line(147,y,166,y,grey,4.3,z=3)
 text(172,y,'Time under both plans',align='left')
 change(304,y,18)
 text(329,y,'Operating time lost' if early else 'Operating time gained',align='left')
 f.canvas.draw()
 seen=[]
 for lab in labels:
  b=lab.get_window_extent(f.canvas.get_renderer())
  assert b.x0>=0 and b.y0>=0 and b.x1<=f.bbox.width and b.y1<=f.bbox.height,(lab.get_text(),b)
  for old,prev in seen:
   assert not b.overlaps(prev),(lab.get_text(),old)
  seen.append((lab.get_text(),b))
 buf=io.BytesIO()
 f.savefig(buf,format='pdf',facecolor='white',pad_inches=0)
 panels.insert_pdf(pdf.open(stream=buf.getvalue(),filetype='pdf'))
 if '--preview' in sys.argv: f.savefig(root/(name+'_preview.png'),facecolor='white',dpi=170)
 plt.close(f)
 print(name,len(labels),'labels checked')
if __name__=='__main__':
 draw(True);draw(False)


 out=pdf.open()
 p=out.new_page(width=W,height=H*2+10)
 p.show_pdf_page(pdf.Rect(0,0,W,H),panels,0)
 p.show_pdf_page(pdf.Rect(0,H+10,W,2*H+10),panels,1)
 assert all('TimesNewRoman' in z[3] for z in p.get_fonts())
 out.save(root/'Fig6.pdf',garbage=4,deflate=True)
 p.get_pixmap(dpi=600,alpha=False).save(root/'Fig6.png')
