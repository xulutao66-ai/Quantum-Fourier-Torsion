"""Reproduce all original A2 vector panels. UTF-8. Coordinates are physical PDF points."""
from pathlib import Path
import math as m, csv, sys, html, subprocess, shutil
from collections import Counter
from statistics import mean,pstdev
import xml.etree.ElementTree as ET
root=Path(__file__).resolve().parents[1]
src=root/'source'/'evidence'
for n in ['figures','svg','preview']:(root/n).mkdir(exist_ok=True)
D='#1D273A'; G='#506177'; L='#D5DFEB'; P='#EBF0F5'; W='#FFFFFF'
B='#304F9D'; T='#127C74'; O='#CB591D'; V='#755AA2'; Y='#EFAF33'; R='#BC4051'
pb='#EDF4FD';pt='#E6F5F0';po='#FFF0E5';pv='#F3EFFA'
def data(n):
 with (src/(n+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def val(r,k):return float(r[k])
def nums(rows,k):return [val(r,k) for r in rows]
def num(x):return f'{x:g}'.replace('-','−')
def begin(id,h,title):
 global v,name,width,height
 name=id;width=(170 if id.startswith('S') else 174)*72/25.4;height=h
 v=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}pt" height="{h}pt" viewBox="0 0 {width} {h}"><title>{html.escape(title)}</title><defs>']
 for k,c in enumerate([D,T,B,O,'#C63B3D',G]):
  v.append(f'<radialGradient id="sphere{k}" cx="30%" cy="23%" r="75%"><stop stop-color="#fff"/><stop offset="0.42" stop-color="{c}" stop-opacity=".62"/><stop offset="1" stop-color="{c}"/></radialGradient>')
 v.append('</defs><g id="background">');box(0,0,width,h,W)
def group(s):v.append(f'</g><g id="{s}">')
def done():
 s=root/'svg'/(name+'.svg')
 s.write_text('\n'.join(v+['</g></svg>']),encoding='utf-8')
 ET.parse(s)
 if len(sys.argv)==1 or name in sys.argv:
  f=root/'figures'/(name+'.pdf')
  import pymupdf
  if shutil.which('inkscape'):
   subprocess.run(['inkscape',str(s),'--export-filename='+str(f)],check=True)
  else:
   render_portable(s,f)
  with pymupdf.open(f) as doc:
   doc[0].get_pixmap(dpi=320).save(root/'preview'/(name+'.png'))


def render_portable(svg, pdf):
 """Embed Matplotlib's DejaVu family when Inkscape is unavailable."""
 from io import BytesIO
 from matplotlib import get_data_path
 from reportlab.graphics import renderPDF
 from svglib.fonts import register_font_family
 from svglib.svglib import svg2rlg
 fonts=Path(get_data_path())/'fonts'/'ttf'
 register_font_family('A2Sans',*(str(fonts/('DejaVuSans'+suffix+'.ttf'))
                                for suffix in ('','-Bold','-Oblique','-BoldOblique')))
 content=svg.read_text(encoding='utf-8').replace('Latin Modern Sans,Arial,DejaVu Sans,sans-serif','A2Sans')
 # The fallback uses solid fills on decorative atoms. Keep gradients in SVG.
 for i,color in enumerate([D,T,B,O,'#C63B3D',G]):
  content=content.replace(f'url(#sphere{i})',color)
 drawing=svg2rlg(BytesIO(content.encode('utf-8')))
 import pymupdf
 with pymupdf.open(stream=renderPDF.drawToString(drawing),filetype='pdf') as doc:
  # Drop unused PDF resources such as the canvas default font.
  doc[0].clean_contents()
  doc.save(pdf,garbage=4,deflate=True)

def txt(x,y,s,size=9.1,col=D,align='middle',bold=False,rot=0,italic=False):
 st=html.escape(str(s))
 v.append(f'<text x="{x}" y="{y}" fill="{col}" font-family="Latin Modern Sans,Arial,DejaVu Sans,sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" font-style="{"italic" if italic else "normal"}" text-anchor="{align}" transform="rotate({rot} {x} {y})">{st}</text>')
def hdr(x,y,letter,s):
 y=max(13.1,y)
 group('panel-'+letter)
 txt(x,y,letter+')',10.7,D,'start',1);txt(x+15,y,s,10.1,D,'start',1)
def box(x,y,w,h,fill=W,stroke='none',sw=.7,r=0,op=1):
 v.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{r}" opacity="{op}"/>')
def dot(x,y,r,fill,stroke='none',sw=.7):
 v.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def path(d,c=D,w=.8,dash='none',fill='none',op=1):
 v.append(f'<path d="{d}" fill="{fill}" stroke="{c}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash}" opacity="{op}"/>')
def line(a,b,c,d,color=D,w=.7,ds='none'):path(f'M{a},{b} L{c},{d}',color,w,ds)
def poly(a,c=D,w=1.1,ds='none',fill='none',op=1):
 path('M'+' L'.join(f'{x:.4f},{y:.4f}' for x,y in a)+(' Z' if fill!='none' else ''),c,w,ds,fill,op)
def head(x,y,a,c,l=4):
 poly([(x,y),(x-l*m.cos(a+.42),y-l*m.sin(a+.42)),(x-l*m.cos(a-.42),y-l*m.sin(a-.42))],c,.45,fill=c)
def ar(a,c=D,w=.95,ds='none',l=4):
 x,y=a[-1];u,t=a[-2];theta=m.atan2(y-t,x-u)
 poly(a[:-1]+[(x-1.5*m.cos(theta),y-1.5*m.sin(theta))],c,w,ds);head(x,y,theta,c,l)
def arrow(x,y,X,Y,c=D,w=.95,ds='none',l=4):ar([(x,y),(X,Y)],c,w,ds,l)
def mark(x,y,c,sh='o',r=2.6,hollow=False):
 f=W if hollow else c;e=c if hollow else W;ew=1.1 if hollow else .55
 if sh=='o': dot(x,y,r,f,e,ew)
 elif sh=='s':box(x-r,y-r,r*2,r*2,f,e,ew)
 elif sh=='d':poly([(x,y-r*1.28),(x+r*1.22,y),(x,y+r*1.28),(x-r*1.22,y)],e,ew,fill=f)
 elif sh=='+':line(x-r,y,x+r,y,c,1.3);line(x,y-r,x,y+r,c,1.3)
 else:
  k=1 if sh=='^' else -1
  poly([(x-r*1.22,y+k*r),(x,y-k*r*1.25),(x+r*1.22,y+k*r)],e,ew,fill=f)
def key(x,y,label,c,sh='o',ds='none',lin=True,hollow=False):
 if lin:line(x,y,x+15,y,c,1.15,ds)
 if sh:mark(x+7.5,y,c,sh,2.55,hollow)
 txt(x+19,y+3,label,align='start')
def scaler(lo,hi,a,b,log=False):
 f=m.log10 if log else lambda x:x
 return lambda x:a+(b-a)*(f(x)-f(lo))/(f(hi)-f(lo))
def axis(x,t,r,b,xlim,ylim,xt,yt,logy=False,grid=True):
 X=scaler(*xlim,x,r);Z=scaler(*ylim,b,t,logy)
 for u in yt:
  u,s=u if isinstance(u,tuple) else (u,num(u))
  y=Z(u)
  if grid:line(x,y,r,y,L if u!=0 else G,.5 if u!=0 else .85,'none' if u!=0 or y==b else '3 2')
  line(x-2.4,y,x,y,D);txt(x-5,y+3,s,align='end')
 for u in xt:
  u,s=u if isinstance(u,tuple) else (u,num(u))
  a=X(u);line(a,b,a,b+2.6);txt(a,b+12,s)
 poly([(x,t),(x,b),(r,b)],D,.75)
 return X,Z
def series(X,Z,x,y,c,sh='o',ds='none',r=2.55,hollow=False,err=None):
 a=[(X(u),Z(t)) for u,t in zip(x,y)]
 poly(a,c,1.25,ds)
 for i,(u,t) in enumerate(a):
  if err and err[i]!=None:verr(u,Z(y[i]+err[i]),Z(y[i]-err[i]),c)
  if sh:mark(u,t,c,sh,r,hollow)
def verr(x,t,b,c):
 line(x,t,x,b,c,.93)
 for y in (t,b):line(x-2.6,y,x+2.6,y,c,.93)
def herr(a,b,y,c):
 line(a,y,b,y,c,1.1)
 for x in (a,b):line(x,y-2.5,x,y+2.5,c,.95)
def hor(l,r,t,b,xlim,ticks,grid=True):
 X=scaler(*xlim,l,r)
 for u in ticks:
  u,s=u if isinstance(u,tuple) else (u,num(u))
  x=X(u)
  if grid:line(x,t,x,b,L if u else G,.54 if u else .9,'none' if u else '3 2')
  line(x,b,x,b+2.5);txt(x,b+12,s)
 line(l,b,r,b)
 return X
def tag(x,y,t,c=D):txt(x,y,t,9.1,c,bold=True)
def bead(x,y,k,r):
 dot(x,y,r,W);dot(x,y,r,'url(#sphere%d)'%k,[D,T,B,O,R,G][k],.5)
def ring(x,y,pitch,step,c):
 for i in range(4):
  a=y+i*pitch;b=y+((i+1)%4)*pitch
  X=x+i*step;line(X,a,X,b,c,.95);dot(X,a,min(pitch*.19,2.1),c);r=min(pitch*.28,3.7)
  dot(X,b,r,W,c,1);line(X-r,b,X+r,b,c,.9);line(X,b-r,X,b+r,c,.9)
def case(i):return sorted([r for r in data('cases') if r['scan_id']==str(i)],key=lambda r:val(r,'measured_angle_deg'))

A='#6695BC';C='#225AB5';H='#CF5B17';N='#163C85'
def blend(a,b,u):
 return '#'+''.join(f'{int(round(int(a[i:i+2],16)*(1-u)+int(b[i:i+2],16)*u)):02x}' for i in [1,3,5])
def orb(x,y,r,c):
 uid='orb'+c[1:]
 if uid not in shades:
  add=['<radialGradient id="'+uid+'" cx="37%" cy="30%" fx="27%" fy="23%" r="76%">']
  for t,k in [(0,'#FFFFFF'),(.15,blend(c,W,.65)),(.4,blend(c,W,.18)),(.78,blend(c,'#081736',.23)),(.94,blend(c,'#061A3D',.54)),(1,blend(c,W,.08))]:
   add.append(f'<stop offset="{t}" stop-color="{k}"/>')
  v.append('<defs>'+''.join(add)+'</radialGradient></defs>');shades.add(uid)
 dot(x,y,r,'url(#'+uid+')',blend(c,D,.43),.38 if r<5 else .65)
def tube(a,b,r=3,c='#7B8A9A'):
 x,y=a;X,Y=b;l=m.hypot(X-x,Y-y);u=(Y-y)/l;w=(x-X)/l
 if w>0:u,w=-u,-w
 for t,width,col in [(0,1,blend(c,D,.45)),(.07,.82,c),(.17,.45,blend(c,W,.32)),(.2,.2,blend(c,W,.66))]:
  line(x+u*r*t,y+w*r*t,X+u*r*t,Y+w*r*t,col,width*r)
def layer(x,y,c,att=False,idx=0):
 pts=[(x,y+9),(x+28,y),(x+28,y+41),(x,y+50)]
 poly([(u+1.6,t+1.7) for u,t in pts],'none',0,fill=blend(c,W,.66),op=.7)
 poly(pts,c,.75,fill=blend(c,W,.96),op=.93)
 ps=[(x+4,y+21),(x+12,y+25),(x+19,y+16),(x+24,y+24),(x+19,y+35)]
 for i,j in ([(a,b) for a in range(5) for b in range(a)] if att else [(0,1),(1,2),(2,3),(2,4)]):
  a,b=ps[i];u,t=ps[j]
  line(a,b,u,t,blend(c,W,.18 if not att else .40),.85 if not att else .52)
  if not att:
   h=m.atan2(t-b,u-a);head(u-2.5*m.cos(h),t-2.5*m.sin(h),h,c,1.9)
 for i,(a,b) in enumerate(ps):orb(a,b,2.2,([c,'#F1B545',c,'#D8534A',c])[i])
def ell(x,y,w,h,fill='none',c='none',r=.6,d='none',op=1):
 v.append(f'<ellipse cx="{x}" cy="{y}" rx="{w}" ry="{h}" stroke="{c}" fill="{fill}" stroke-width="{r}" stroke-dasharray="{d}" opacity="{op}"/>')
def diagram1():
 global shades
 shades=set()
 begin('Fig1',255,'Graph encoding, rotation of one conformer and selection of three angles')
 hdr(3,13,'a','Target bond');hdr(101,13,'b','Parallel features');hdr(270,13,'c','Readout');hdr(382,13,'d','Angle ranking')
 box(99,23,262,92,'#EFF4FC',r=6);box(99,142,262,91,'#EAF6F3',r=6)
 group('butan-2-ol-schematic')
 tag(46,35,'Butan-2-ol',D)
 # Textbook C-C-C(O)-C skeleton. Illustrative projected positions, including hydrogens.
 carbon='#56657C';oxy='#E3544C';hyd='#D4DEE9';au='#F4B52C';sea='#1B9A8E'
 pts=[(17,72),(36,89),(59,76),(56,51),(77,91),(72,67),(67,45),(30,104),(43,102),(7,81),(11,58),(28,63),(88,82),(88,101),(70,106)]
 edges=[(0,9),(0,10),(0,11),(1,7),(1,8),(4,12),(4,13),(4,14),(2,5),(3,6),(0,1),(1,2),(2,3),(2,4)]
 for a,b in edges:tube(pts[a],pts[b],5.5 if (a,b)==(1,2) else 4 if b<5 else 2.7,au if (a,b)==(1,2) else '#8693A6')
 for i in [8,11,5,7,12,13,14,9,10,6,0,1,4,2,3]:
  orb(*pts[i],6.7 if i<5 else 3.65,hyd if i>4 else oxy if i==3 else carbon)
 ell(47,82,23,17,c=G,r=.7,d='2 2')
 line(25,86,5,168,L,.8);line(70,86,90,168,L,.8)
 dot(47,179,44,'#FBFCFF','#9AAFCD',.82)
 # Magnification of the two torsion planes. Projection along an oblique view.
 j=(32,179);k=(62,179);i=(20,158);l=(74,198)
 poly([i,j,k,(50,158)],C,.55,fill='#C8DDFB',op=.78)
 poly([j,k,l,(44,198)],T,.55,fill='#B4E9DD',op=.83)
 line(7,179,87,179,G,.65,'2 2')
 tube(j,k,6,au);tube(i,j,4);tube(k,l,4)
 for a,t in [(i,carbon),(j,carbon),(k,carbon),(l,oxy)]:orb(*a,6 if a in (i,l) else 7,t)
 path('M47 154 C32 155 32 203 47 204','#9CAAC1',.8,'2 2');path('M47 154 C62 155 62 203 47 204',H,1.4);head(47,204,2.92,H,4)
 for x,y,q in [(29,155,'i'),(25,194,'j'),(67,168,'k'),(65,209,'l')]:txt(x,y,q,10,D,bold=True,italic=True)
 txt(48,216,'φ',10.6,H,bold=True)
 txt(47,241,'Rigid twist about j–k',col=G)
 ar([(85,69),(95,69),(95,70),(107,70)])
 arrow(91,178,106,178)
 group('message-passing')
 tag(138,37,'D-MPNN ×3',C);tag(205,37,'SPD attn. ×2',V)
 for x,cnt,st,c in [(109,3,13,C),(183,2,16,V)]:
  for h in range(cnt):layer(x+st*h,45-h*1.35,c,c==V,h)
 arrow(166,69,180,69)
 arrow(231,69,240,69)
 for i in range(8):
  for q in range(4):box(242+q*4,45+i*6,3.45,5.3,blend('#D7EBFC',N,((i*9+q*4)%13)/13))
 txt(166,107,'Axis-invariant pooling',col=G);tag(249,107,'z (32)',C)
 group('alternative-bases')
 line(259,69,265,69);ar([(265,69),(265,48),(274,48)]);ar([(265,69),(265,91),(274,91)])
 tag(315,37,'Classical',N)
 for j in range(3):
  x0=276+j*26;line(x0,49,x0+22,49,'#B3C4DD',.55)
  poly([(x0+u*22/60,49-6*m.sin(2*m.pi*u*(j+1)/60)) for u in range(61)],C,1.05)
 txt(314,66,'or',col=G)
 tag(315,78,'QFH (Fig. 2)',H)
 for i in range(4):
  y=85+i*6.4;line(278,y,351,y,D,.56)
  for x,c in [(279,C),(298,H),(304,C),(323,H),(343,C)]:
   if (x==298 and i==3) or (x==323 and i==0):continue
   box(x,y-2.1,4,4.2,c,r=.45)
 for x in (285.5,310.5,329.5):ring(x,85,6.4,3.25,D)
 ar([(354,49),(369,49),(369,119)]);line(354,94,369,94);dot(369,94,1.4,D)
 ar([(249,111),(249,129),(315,129),(315,153)],C,.85,'3 2')
 txt(279,125,'Graph context',col=C)
 group('rotated-conformations')
 tag(176,156,'One ETKDGv3 conformer',T)
 # Same fixed and rotating fragments at three relative twists; only heavy atoms shown.
 for n,x in enumerate([124,176,228]):
  y=183;u=(x-7,y);w=(x+7,y);anchor=(x-15,y-14)
  end=(x+16,y-14*m.cos(n*m.pi/2));methyl=(x+14,y-14*m.cos(n*m.pi/2+2*m.pi/3))
  ell(x,y,6,15,c='#90BABB',r=.6,d='2 2')
  tube(u,w,3.7,au);tube(u,anchor,2.8);tube(w,methyl,2.5,sea);tube(w,end,2.5,sea)
  if not n:
   line(x-10,y-14,x+9,y-14,R,1,'2 2')
  for a,cc,rr in [(anchor,carbon,4.15),(methyl,sea,4.1),(end,oxy,4.05),(u,carbon,4.6),(w,sea,4.6)]:orb(*a,rr,cc)
  txt(x,y+28,['0°','90°','180°'][n],col=T)
  if n<2:
   path(f'M{x+21} 181 q5 -6 10 0',T,1);head(x+31,181,.72,T,3.05)
 line(109,223,121,223,R,1,'2 2');txt(126,226,'Cross-bond distance',align='start')
 arrow(249,182,265,182,T)
 group('correction')
 tag(312,164,'3D correction',T)
 for j in range(2):
  for i in range(19):box(272+i*4.25,172+j*7,3.7,6.5,blend('#D6F0E8',[T,N][j],.15+.85*((i*3+4*j)%11)/11))
 txt(312,197,'19 raw + 19 relative',col=G)
 txt(312,212,'Projection k ≤ 6');txt(312,225,'Residual k ≤ 11')
 ar([(354,182),(369,182),(369,139)],T)
 dot(369,129,8,W,D,1);line(364,129,374,129,D,1.2);line(369,124,369,134,D,1.2)
 arrow(378,129,392,129)
 group('ranked-predictions')
 tag(435,35,'V2-QFH · ID 15011');txt(435,48,'Mean, then shift to zero',col=G)
 a=case(15011);ee=nums(a,'V2_QFH_DynAmp_Ens_rel_kjmol');aa=nums(a,'measured_angle_deg')
 ids=sorted(range(24),key=lambda i:ee[i])[:3]
 X=scaler(-180,180,398,486);Z=scaler(0,12,155,69)
 for u in [0,5,10]:
  txt(391,Z(u)+3,str(u),align='end');line(396,Z(u),488,Z(u),L,.5)
 txt(440,64,'E (kJ/mol)')
 poly([(396,68),(396,155),(489,155)],D,.75)
 pts=[(X(u),Z(t)) for u,t in zip(aa,ee)]
 poly([(pts[0][0],155)]+pts+[(pts[-1][0],155)],'none',0,fill=po)
 poly(pts,H,1.22)
 for x,y in pts:dot(x,y,1.35,H)
 for i in ids:
  x,y=pts[i];poly([(x-3,y),(x,y-3.6),(x+3,y),(x,y+3.6)],D,.65,fill='#FFC447')
 txt(397,169,'−180',align='start');txt(444,169,'φ (°)');txt(491,169,'180',align='end')
 arrow(436,175,436,188)
 tag(436,202,'Top 3 of 24',H)
 for j,i in enumerate(ids):
  x=402+34*j;poly([(x-3,214),(x,210.5),(x+3,214),(x,217.5)],D,.65,fill='#FFC447')
  txt(x,230,num(round(aa[i]))+'°',col=D)
 txt(99,248,'For 21 of 7,016 test scans, the bond cannot be split and the 3D correction is zero.',col=G,align='start')
 done()

def diagram2():
 begin('Fig2',269,'Molecular conditioning, data re-uploading and reflection parity')
 hdr(3,13,'a','Molecular conditioning');txt(489,13,'DynAmp · 1,143 parameters',col=G,align='end')
 box(4,22,62,53,pb,r=3)
 tag(35,34,'LayerNorm',N)
 for j in range(12):box(12+j*3.85,41,3.35,13,blend('#C6E4FC',B,((j*5+1)%13)/12))
 txt(35,68,'Latent → z')
 for i,(x,w,c,f,s,t) in enumerate([(84,142,B,pb,'Circuit angles θ','32 → 12 → LN → SiLU → 24'),(238,123,T,pt,'Two amplitudes','softplus(Wz + b) + 0.5'),(373,116,V,pv,'Chirality gate g','[z, flag] → 8 → 1')]):
  box(x,22,w,53,f,r=3);tag(x+w/2,34,s,c);txt(x+w/2,68,t)
 for off,x,w,h in [(0,116,4,7),(1,150,3,5),(2,185,4,7)]:
  if off<2:
   for i in range(w):
    for j in range(3+off):line(x,47+(i-(w-1)/2)*4.5,x+34,47+(j-(2+off)/2)*4.5,'#84A5CF',.42)
 for x,w in [(116,4),(150,3),(185,4)]:
  for i in range(w):dot(x,47+(i-(w-1)/2)*4.5,1.93,C,W,.42)
 for j in [0,1]:
  x=264+j*42
  line(x,55,x+28,55,G,.5)
  poly([(x+i,54-(6+j*7)*m.log(1+m.exp((i-14)*.31))/4.4) for i in range(29)],T,1.35)
  txt(x+5,46,['a₊','a₋'][j],col=T,bold=True)
 for j in range(6):box(393+3.7*j,39,3.25,15,blend('#D5C8E8',V,((j*4)%7)/7))
 box(417,39,4,15,Y)
 arrow(425,47,437,47,V)
 poly([(440+i,54-14/(1+m.exp(-(i-12)*.5))) for i in range(25)],V,1.5)
 arrow(67,47,83,47,C);ar([(76,47),(76,83),(299,83),(299,76)],T);ar([(299,83),(431,83),(431,76)],V);dot(76,47,1.5,D);dot(299,83,1.5,D)
 v.append('</g><g id="register" transform="translate(0,11)">')
 txt(3,90,'b)',10.7,D,'start',1);txt(18,90,'Data re-uploading circuit',10.1,D,'start',1)
 for x,c,l in [(155,B,'Variational'),(235,O,'Data angle'),(314,G,'CNOT ring'),(395,T,'Measure Z')]:
  if l=='CNOT ring':
   line(x+4,81,x+4,91,D);dot(x+4,81,1.65,D);dot(x+4,89,2.8,W,D,.75);line(x+1.5,89,x+6.5,89);line(x+4,86.5,x+4,91.5)
  else:box(x,82,8,8,blend(c,W,.73),c,.75,r=1)
  txt(x+13,90,l,align='start')
 ops=data('circuit_ops')
 # Sequence in CSV. Rotations on distinct wires can share a column.
 assert [int(r['seq']) for r in ops]==list(range(1,43))
 cols=[(42,69,92),(187,214,238),(396,423,342)]
 for x,w,t,c in [(29,111,'Block 0',B),(141,32,'φ',O),(174,110,'Block 1',B),(285,32,'φ',O),(319,119,'Block 2',B),(450,36,'Read',T)]:
  box(x,109,w,79,{B:pb,O:po,T:pt}[c],r=3);tag(x+w/2,104,t,c)
 for q in range(4):
  y=119+19.5*q
  txt(2,y+3,'q'+str(q)+'  |0⟩',align='start')
  line(28,y,471,y,G,.8)
  box(457,y-7,21,14,W,T,.9,2)
  path(f'M461 {y+3} q6 -10 13 0',T,.9);arrow(467,y+3,472,y-4,T,.85,l=2.7)
 for r in ops:
  block=r['block'];i=int(block[5]) if block.startswith('block') else 0
  if r['op']=='CNOT':
   j=int(r['control']);assert int(r['target'])==(j+1)%4
   if j==0:ring(cols[i][2],119,19.5,12.2,D)
   continue
  q=int(r['wire']);y=119+19.5*q;data_gate=block.startswith('data')
  if data_gate:x=157 if block.endswith('1') else 301;lab='Rz(φ)';c=O;w=28
  else:
   isz=r['op']=='RZ';idx=int(isz) if i<2 else int(not isz)
   x=cols[i][idx];lab='Rz' if isz else 'Ry';c=B;w=21
  v.append('<g id="operation-'+r['seq']+'"><title>'+r['angle_expr']+'</title>')
  cc=('#F9D7BB' if data_gate else ('#D4E5FA' if not isz else '#E0E8F9'))
  box(x-w/2,y-6.8,w,13.6,cc,c,.66,r=1.4);txt(x,y+3,lab,9.1,'#963B07' if data_gate else N,bold=True);v.append('</g>')
 hdr(3,215,'c','Reflection and scaling')
 txt(488,215,'Noiseless CPU simulation · mean of four Z expectations',col=G,align='end')
 box(4,225,102,38,po,r=3)
 tag(55,240,'Evaluate twice',H);txt(55,255,'f(φ) and f(−φ)')
 ar([(107,244),(117,244),(117,232),(130,232)])
 ar([(117,244),(117,256),(130,256)])
 for j in [0,1]:
  y=232+j*24;c=[C,V][j]
  line(134,y,176,y,L,.65);line(155,y-9,155,y+9,L,.65)
  poly([(134+i*.5,y-7.5*([m.cos,m.sin][j])((i-42)*m.pi/42)) for i in range(85)],c,1.35)
  txt(182,y+3,['Even   f₊ = [ f(φ) + f(−φ) ] / 2','Odd    f₋ = [ f(φ) − f(−φ) ] / 2'][j],col=c,align='start')
 ar([(305,232),(316,232),(316,244),(326,244)],B)
 ar([(305,256),(316,256),(316,244)],V)
 box(329,225,160,38,pt,r=3);tag(409,239,'Quantum contribution',T);txt(409,255,'E = a₊ f₊ + g a₋ f₋',10.3,D,bold=True)
 done()


rows=[data('frozen')[i] for i in [7,8,9,10,6]]
heads=['Classical · global','Classical · dynamic','QFH · 1 scale','QFH · 2 scales','QFH · DynAmp']
def hstyle(j):return [(B,'s'),(B,'s'),(V,'d'),(V,'d'),(O,'o')][j]
def separator(x,h):line(x,4,x,h,L)

def bar(x,y,w,h,c,edge=None):
 box(min(x,x+w),min(y,y+h),abs(w),abs(h),c,edge if edge else blend(c,D,.4),.5)
def fig3():
 begin('Fig3',187,'Ensemble geometry and frozen readout comparisons')
 hdr(3,13,'a','Original ensembles')
 separator(180,183)
 for x,c,t in [(53,A,'V1'),(105,B,'V2')]:
  bar(x,22,12,7,c);txt(x+17,29,t,align='start')
 X,Z=axis(29,38,172,150,(-.52,2.52),(0,7.8),list(enumerate(['All','Chiral','Achiral'])),[0,2,4,6])
 txt(11.8,95,'MAE (kJ/mol)',rot=-90)
 for j,k in enumerate(['curve_mae','chiral_mae','achiral_mae']):
  a,b=[val(data('continuation')[i],k) for i in (1,3)]
  x=X(j);t=Z(a)-6
  for i,(u,c) in enumerate([(a,A),(b,B)]):
   y=Z(u);bar(x-16+i*17,y,15,150-y,c)
  poly([(x-9,t+3),(x-9,t),(x+9,t),(x+9,t+3)],D,.65)
  tag(x,t-4,'−%.1f%%'%(100*(a-b)/a),N)
 txt(101,181,'Three-seed ensembles',col=G)
 hdr(188,13,'b','Frozen V1 · full curve');hdr(385,13,'c','Low energy')
 txt(189,29,'100 epochs · 3 seeds',col=G,align='start')
 tag(440,29,'≤ 1 RT',G)
 for j,s in enumerate(heads):
  y=47+j*21.2;txt(189,y+3,s,col=hstyle(j)[0],align='start',bold=j==4)
 line(189,79,490,79,L,.55)
 for idx,(l,r,xlim,xt,k) in enumerate([(275,374,(5.2,5.86),[5.2,5.4,5.6,5.8],'curve_mae'),(391,490,(1.875,2.41),[1.9,2.1,2.3],'low_mae_1rt')]):
  X=hor(l,r,36,150,xlim,xt)
  for j,row in enumerate(rows):
   y=47+j*21.2;c,sh=hstyle(j)
   a=val(row,k+'_mean');e=val(row,k+'_std')
   herr(X(a-e),X(a+e),y,c);mark(X(a),y,c,sh,2.5,j in [0,2])
   left=a>sum(xlim)/2
   txt(X(a-e if left else a+e)+(-5 if left else 5),y+3,f'{a:.3f}',col=c,align='end' if left else 'start',bold=j==4)
  if idx==0:
   u,w=[X(val(rows[j],'curve_mae_mean')) for j in [3,4]]
   ar([(u,137),(u,144),(w,144)],O,.8,l=3)
   txt(u+4,147,'−4.9%',col=O,align='start',bold=True)
  txt((l+r)/2,181,'MAE (kJ/mol)')
 done()
def signed(f):return f'{f:+.4f}'.replace('-','−')
def fig4():
 begin('Fig4',294,'Individual seed differences, learning trajectories and matched continuation')
 hdr(3,13,'a','Paired errors by seed')
 hdr(299,13,'b','From scratch (kJ/mol)')
 fs=data('fewshot');ns=['50','100','250','500','1000'];seeds=['42','43','44','123','2026']
 models=['FourierMLPHead','SymPhysQFHHead','SymPhysQFHHeadDynAmp']
 agg=[[r for r in fs if r['head']==mod and r['record_type']=='aggregate_5seed'] for mod in models]
 for pool in agg:assert [r['N_train'] for r in pool]==ns
 raw={(r['head'],r['seed'],r['N_train']):val(r,'curve_mae') for r in fs if r['record_type']=='per_seed'}
 txt(289,13,'ΔMAE (kJ/mol)',col=G,align='end')
 for idx,x in enumerate([29,164]):
  c=[V,O][idx];tag(x+63,31,['QFH global','QFH DynAmp'][idx],c)
  for j,b in enumerate(ns):
   u=x+j*25.65;wins=0
   for i,seed in enumerate(seeds):
    y=39+16.5*i;delta=raw[models[idx+1],seed,b]-raw[models[0],seed,b]
    if delta<0:wins+=1
    f=min(1,abs(delta)/1.25)
    fill=blend('#F5F6F8',N if delta<0 else '#AC332E',f**.85)
    box(u,y,24.7,15.35,fill)
    txt(u+12.35,y+10.8,('%.2f'%delta).replace('-','−'),col=W if f>.63 else '#0F1828')
   assert wins==int(agg[idx+1][j]['seed_wins_vs_FourierMLP'])
   txt(u+12.35,133,f'{wins}/5',col=N if wins>=3 else D,bold=True)
   txt(u+12.35,147,b)
 for i,seed in enumerate(seeds):txt(25,49.8+i*16.5,seed,align='end')
 txt(25,31,'Seed',align='end',col=G);txt(27,133,'Wins',align='end',bold=True)
 txt(154,160,'Training scans')
 for x in [29,164]:line(x,137,x+127,137,L,.7)
 for j in range(100):
  t=(j-49.5)/49.5
  box(93+j*1.2,169,1.3,6.5,blend('#F5F6F8',N if t<0 else '#AC332E',abs(t)**.85))
 txt(89,175,'−1.25',align='end');txt(217,175,'+1.25',align='start')
 txt(3,175,'QFH better',col=N,align='start');txt(290,175,'QFH worse',col=R,align='end')
 line(153,168,153,177,D,.6)
 line(294,5,294,181,L,.56)
 group('learning-curves')
 key(300,27,'MLP',B,'s');key(350,27,'Global',V,'d','3 2',hollow=True);key(416,27,'DynAmp',O,'o')
 X,Z=axis(329,39,487,98,(-.5,4.5),(7.7,12.2),[],[8,10,12])
 txt(303,69,'MAE',rot=-90)
 for i,c in enumerate([B,V,O]):
  pts=nums(agg[i],'curve_mae')
  series(X,Z,range(5),pts,c,['s','d','o'][i],['none','3 2','none'][i],2.65,i==1)
 X,Z=axis(329,108,487,158,(-.5,4.5),(-1.32,1.32),list(enumerate(ns)),[-1,0,1])
 txt(303,133,'ΔMAE',rot=-90)
 for i,c in enumerate([V,O]):
  for j,r in enumerate(agg[1+i]):
   u=val(r,'diff_vs_FourierMLP_curve_mae');sd=val(r,'diff_vs_FourierMLP_curve_sd_pop')
   x=X(j)+(-4.6 if i==0 else 4.6)
   bar(x-3.75,Z(0),7.5,Z(u)-Z(0),blend(c,W,.18))
   verr(x,Z(u+sd),Z(u-sd),D)
 line(329,Z(0),487,Z(0),D,.7)
 txt(406,183,'Training scans')
 line(3,190,490,190,L,.7)
 hdr(3,204,'c','56k · curve and low-energy errors');hdr(375,204,'d','56k · barrier')
 txt(3,220,'QFH minus',align='start',col=G)
 def ci(k,i):
  arm=['Classical_Cont','ClassDyn_Control'][i]
  return next(r for r in data('paired_ci') if r['comparison_a_minus_b']=='V2_QFH_DynAmp_vs_V2_'+arm+'_Ensemble' and r['metric']==k)
 for i,label in enumerate(['Continued classical','Dynamic classical']):
  txt(3,242+i*24,label,align='start',col=D)
 for j,(l,r,k,tit) in enumerate([(102,219,'curve_MAE','Full curve'),(236,353,'MAE_1RT','≤ 1 RT'),(374,488,'barrier_MAE','Barrier height')]):
  tag((l+r)/2,220,tit)
  lim=(-.04,.03) if j!=2 else (-.05,.85)
  box(l,225,scaler(*lim,l,r)(0)-l,48,'#EFF4FB')
  X=hor(l,r,225,273,lim,[-.04,-.02,0,.02] if j!=2 else [0,.4,.8])
  for i in range(2):
   q=ci(k,i);y=239+i*24;d=val(q,'delta')
   c=N if d<0 else '#AD392B'
   herr(X(val(q,'ci95_low')),X(val(q,'ci95_high')),y,c)
   mark(X(d),y,c,['o','s'][i],3.1,i==1)
   txt(X([-.025,.015,.26][j]),y+3,signed(d),col=c)
  if j==1:line(364,197,364,288,L)
 txt(3,283,'ΔMAE (kJ/mol)',col=G,align='start')
 done()
def fig5():
 begin('Fig5',188,'Screening quality and cost under separate evaluation protocols')
 hdr(3,13,'a','Curve MAE');hdr(136,13,'b','Anomalies');hdr(233,13,'c','Top 3 of 24');hdr(348,13,'d','CPU latency')
 separator(340,184)
 ext=[data('external')[j] for j in [0,1,2,3,5,7]]
 names=['MMFF94s','OpenFF','AIMNet2','V1','V2','V2-QFH']
 for j,(l,r,label,lim,ticks,unit) in enumerate([(51,129,'138 common',(0,18),[0,5,10,15],'kJ/mol'),(145,223,'Valid scans',(0,42),[0,10,20,30,40],'Rate (%)'),(242,328,'138 common',(70,94),[70,80,90],'Hit rate (%)')]):
  tag((l+r)/2,31,label,G)
  X=hor(l,r,39,155,lim,ticks)
  if j<2:line(l,39,l,155,D,.7)
  for i,row in enumerate(ext):
   y=48+19.4*i;c=['#9FAEBD','#7F8EA1','#53637A',A,B,O][i];sh=['^','^','^','o','s','d'][i]
   if j==0:txt(46,y+3,names[i],col=G if i<3 else [B,B,O][i-3],align='end',bold=i>2)
   if i==3:line(l-3,y-9.7,r+3,y-9.7,L)
   hit=next(q for q in data('top3') if 'n138' in q['cohort'] and q['model']==row['model'])
   a=[val(row,'common_clean_n138_curve_mae'),val(row,'span_anomaly_rate_pct'),val(hit,'hit_1rt_pct')][j]
   left=j==2 and a>81
   x=X(a)
   if j<2:
    if a>0:bar(l,y-5.2,x-l,10.4,c)
   else:mark(x,y,c if i>2 else G,sh,3.1,i==3)
   txt(x+(-6 if left else 5 if j==2 else 3),y+3,f'{a:.2f}' if not j else f'{a:.1f}',col=D,align='end' if left else 'start')
  txt((l+r)/2,182,unit)
 for x,c,s in [(365,B,'V2'),(421,O,'V2-QFH')]:
  bar(x,23,11,7,c);txt(x+15,30,s,align='start')
 X,Z=axis(362,40,490,155,(-.5,1.5),(0,69),[(0,'Pure'),(1,'End to end')],[0,20,40,60],grid=False)
 for i,k in enumerate(['pure_24pt_eval_p50_ms','real_2d_e2e_p50_ms']):
  a,b=[val(data('resources')[3+j],k) for j in range(2)]
  for j,vv in enumerate([a,b]):
   x=X(i)+(j-.5)*25
   bar(x-10,Z(vv),20,155-Z(vv),[B,O][j])
   txt(x,Z(vv)-3,f'{vv:.2f}',col=D)
  t=Z(max(a,b))-15;u=X(i)
  poly([(u-12.5,t+3),(u-12.5,t),(u+12.5,t),(u+12.5,t+3)],D,.62)
  tag(u,t-3,'+%.2f ms'%(b-a),D)
 txt(426,182,'Median time (ms)')
 done()


def s1():
 begin('S1',166,'Training set size and backbone accuracy')
 for i,k in enumerate(['curve_mae','low_mae_1rt']):
  d=244*i;hdr(d+3,12,'ab'[i],['Full curve','Low energy (≤ 1 RT)'][i])
  if not i:key(92,9,'LegacyAxisGNN',G,'s','4 2',hollow=True)
  else:key(392,9,'GrappaGPS',B)
  X,Z=axis(d+37,27,d+230,131,(-.23,2.24),[(4.15,8.93),(1.2,4.72)][i],[(0,'2k'),(1,'10k'),(2,'56k')],[[5,6,7,8],[2,3,4]][i])
  txt(d+11.4,79,'MAE (kJ/mol)',rot=-90)
  for j,model in enumerate(['LegacyAxisGNN','GrappaGPS']):
   rr=[r for r in data('scaling') if r['record_type']=='aggregate' and r['model']==model]
   u=nums(rr,k);c=[G,B][j]
   series(X,Z,range(3),u,c,['s','o'][j],['4 2','none'][j],3.1,j==0,[val(r,k+'_std') if r[k+'_std'] else None for r in rr])
   for t,a in enumerate(u):txt(X(t),Z(a)+(-6 if not j else 14),f'{a:.2f}',col=c)
  txt(d+134,161,'Training scans')
 done()
def s2():
 begin('S2',184,'Frozen readout diagnostics and ensemble calibration')
 cal=data('calibration')
 hdr(3,12,'a','Frozen V1 · calibration and error');separator(264,181)
 tag(133,30,'Span ratio',N);tag(213,30,'Q4 MAE',N)
 for i,row in enumerate(rows):
  y=38+i*22.5
  txt(3,y+13.5,heads[i],col=hstyle(i)[0],align='start',bold=i==4)
  ratio=val(row,'span_ratio_median_mean')
  mae=val(next(q for q in cal if q['model']==row['model'] and q['q4_curve_mae_kj']),'q4_curve_mae_kj')
  for j,u in enumerate([(ratio-.86)/.09,(8.4-mae)/1.0]):
   x=96+80*j
   box(x,y,74,20.5,blend('#F0F5FB',N,u))
   txt(x+37,y+13.6,[f'{ratio:.3f}',f'{mae:.3f}'][j],9.3,W if u>.56 else D,bold=True)
 txt(133,161,'Pred. / DFT',col=G);txt(213,161,'kJ/mol',col=G)
 for j in range(60):box(4+j*1.1,171,1.2,7,blend('#F0F5FB',N,j/59))
 txt(77,178,'Darker = better within each column',align='start',col=G)
 hdr(281,12,'b','Ensembles · span calibration')
 key(281,26,'V1',A,'o','3 2',hollow=True);key(332,26,'V2',B,'s');key(389,26,'V2-QFH',O,'d','5 2')
 X,Z=axis(317,40,472,149,(0,80),(0,80),range(0,81,20),range(0,81,20))
 txt(286,94,'Predicted (kJ/mol)',rot=-90);txt(393,178,'DFT span (kJ/mol)')
 line(X(0),Z(0),X(80),Z(80),G,.95,'2 2')
 for j,mod in enumerate(['V1_GrappaGPS_Ens','V2_Classical_Ens','V2_QFH_DynAmp_Ens']):
  rr=[q for q in cal if q['model']==mod and q['bin_label'].startswith('B')];assert len(rr)==11
  a=nums(rr,'dft_span_median_kj');b=nums(rr,'pred_span_median_kj')
  series(X,Z,a,b,[A,B,O][j],['o','s','d'][j],['3 2','none','5 2'][j],[3,2.4,1.85][j],j==0)
 txt(356,67,'Identity',col=G);arrow(371,71,X(47),Z(47)-2,G,.65)
 done()
def s3():
 begin('S3',170,'Native-angle predictions for four held-out torsions')
 key(64,8,'DFT',D,'o',lin=False);key(130,8,'FourierMLP',B,None);key(226,8,'QFH DynAmp',O,None,'3 2')
 txt(478,11,'Energy (kJ/mol)',align='end')
 for j,i in enumerate([15011,72018,83115,78942]):
  d=j*120;hdr(3+d,30,'abcd'[j],['Low barrier','Conjugated','High barrier','Chiral'][j])
  rr=case(i);x=nums(rr,'measured_angle_deg')
  step=[5,10,20,15][j]
  X,Z=axis(d+19,42,d+111,123,(-188,188),(-step*.13,step*3.12),[-150,0,150],[0,step,step*2,step*3])
  for k,c,ls in [('FourierMLP',B,'none'),('QFH_DynAmp',O,'3 2')]:
   poly([(X(u),Z(t)) for u,t in zip(x,nums(rr,k+'_rel_kjmol'))],c,1.65 if c==B else 1.28,ls)
  for a,b in zip(x,nums(rr,'dft_rel_kjmol')):mark(X(a),Z(b),D,'o',2.05)
  txt(d+64,150,'ID '+str(i),col=G)
 txt(241,166,'Measured dihedral angle φ (°)')
 done()
def s4():
 begin('S4',295,'CPU scaling by angle count, batch size and method')
 res=data('resources')
 sty=[('V1',A,'o','3 2',True),('V2',B,'s','none',False),('V2-QFH',O,'d','5 2',False),('MMFF94s',G,'^','4 2',True),('AIMNet2',V,'v','none',False)]
 for j,st in enumerate(sty):key([43,105,169,254,345][j],8,*st[:4],hollow=st[4])
 for j,prot in enumerate(['pure_evaluation','end_to_end_2d_to_pes']):
  d=243*j;hdr(d+3,30,'ab'[j],['Pure evaluation','End to end'][j])
  X,Z=axis(d+43,39,d+230,119,(7,77),(2.7,1500),[12,24,36,72],[3,10,30,100,300,1000],True)
  txt(d+11.4,79,'Median (ms)',rot=-90);txt(d+135,145,'Query angles')
  for i,ind in enumerate([1,3,4,5,7]):
   _,c,sh,ds,h=sty[i]
   rr=[q for q in data('grid') if q['model']==res[ind]['model'] and q['protocol']==prot and q['statistic']=='median_p50'];assert len(rr)==4
   series(X,Z,nums(rr,'M'),nums(rr,'latency_ms'),c,sh,ds,2.6,h)
 hdr(3,163,'c','Neural forward pass');hdr(246,163,'d','Peak resident memory')
 X,Z=axis(43,176,230,261,(-.2,4.2),(0,1050),list(enumerate(['1','8','16','32','64'])),[0,250,500,750,1000])
 txt(11.4,219,'Scans/s',rot=-90);txt(135,289,'Batch size')
 for i,ind in enumerate([1,3,4]):
  _,c,sh,ds,h=sty[i];rr=[r for r in data('batch') if r['model']==res[ind]['model']]
  series(X,Z,range(5),nums(rr,'scans_per_s'),c,sh,ds,2.9,h)
 X=hor(301,472,175,266,(0,385),[0,100,200,300])
 for i,ind in enumerate([1,3,4,5,7]):
  s,c,sh,ds,h=sty[i];y=183+18.4*i;a=val(res[ind],'peak_rss_mb')
  txt(295,y+3,s,align='end');bar(X(0),y-5.4,X(a)-X(0),10.8,c);txt(X(a)+4,y+3,f'{a:.0f}',col=D,align='start')
 txt(385,291,'Peak RSS (MB)')
 done()
if __name__ == '__main__':
 for draw in (diagram1,diagram2,fig3,fig4,fig5,s1,s2,s3,s4): draw()

