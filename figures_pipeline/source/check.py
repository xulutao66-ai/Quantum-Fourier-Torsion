"""Run from project after rendering. Requires PyMuPDF, numpy, Pillow and optionally pdffonts."""
import pymupdf as fitz, numpy as np, argparse, shutil
from PIL import Image
import csv,hashlib,subprocess,statistics as st,re,xml.etree.ElementTree as et
from pathlib import Path
p=Path(__file__).resolve().parents[1];e=p/'source/evidence'
def read(name):return list(csv.DictReader((e/(name+'.csv')).open()))
def n(r,k):return float(r[k])
checks=[]
def note(t):
 print(t);checks.append(t)
def spans(page):return [t for b in page.get_text('dict')['blocks'] for l in b.get('lines',[]) for t in l['spans'] if t['text'].strip()]
def main():
 if not __debug__: raise RuntimeError('Run checks without -O')
 parser=argparse.ArgumentParser()
 parser.add_argument('--legacy-documents',action='store_true',help='Also check main, supplementary and gallery PDF/log pairs from the historical layout')
 args=parser.parse_args()
 for r in read('manifest'):
  if r['export_relpath'].endswith('.csv'):assert hashlib.sha256((e/r['export_relpath']).read_bytes()).hexdigest()==r['sha256']
 note('PASS  Input CSV hashes against supplied manifest')
 g=read('circuit_ops')
 assert len(g)==42 and [r['wire'] for r in g if 'data' in r['block']]==list('012123')
 assert [(r['control'],r['target']) for r in g if r['op']=='CNOT']==list(zip('0123','1230'))*3
 assert [r['op'] for r in g if 'var' in r['block']]==['RY','RZ']*8+['RZ','RY']*4
 pars=[r for r in read('head_params') if r['module_name']=='SymPhysQFHHeadDynAmp' and r['is_total_row']=='False']
 assert sum(int(r['numel']) for r in pars)==1143 and sum(int(r['numel']) for r in pars if r['tensor_name'].startswith('gate_net'))==281
 note('PASS  Gate order, six encoding sites, 12 ring CNOTs, 24 variational gates, 1,143 parameters, gate 281')
 for meta in read('cases_meta'):
  rows=[r for r in read('cases') if r['scan_id']==meta['scan_id']]
  assert sorted(int(r['point_index']) for r in rows)==list(range(24))
  mae=[]
  for model in ['FourierMLP','QFH_DynAmp']:
   u=st.mean(abs(n(r,model+'_rel_kjmol')-n(r,'dft_rel_kjmol')) for r in rows)
   assert abs(u-n(meta,'mae_'+model))<.00006;mae.append(round(u,4))
  note('PASS  ID %s: 24 points, recalculated MAE %s kJ/mol'%(meta['scan_id'],mae))
  if meta['scan_id']=='15011':
   assert [round(n(r,'measured_angle_deg')) for r in sorted(rows,key=lambda x:n(x,'V2_QFH_DynAmp_Ens_rel_kjmol'))[:3]]==[120,-120,105]
  if meta['scan_id']=='78942':
   by_angle={round(n(r,'measured_angle_deg')):r for r in rows}
   top=sorted(by_angle,key=lambda a:n(by_angle[a],'V2_QFH_DynAmp_Ens_rel_kjmol'))[:3]
   assert top==[60,75,-165] and n(by_angle[-165],'dft_rel_kjmol')==0
   for field,expected in [('dft',23.23),('FourierMLP',-1.29),('QFH_DynAmp',.95)]:
    key=field+'_rel_kjmol'
    assert round(n(by_angle[-60],key)-n(by_angle[60],key),2)==expected
   note('PASS  Scan 78942 Top-3 and opposite-angle energy differences')
 fs=read('fewshot')
 for r in fs:
  if r['record_type']!='aggregate_5seed' or r['head']=='FourierMLPHead':continue
  def vals(h):return {q['seed']:n(q,'curve_mae') for q in fs if q['N_train']==r['N_train'] and q['head']==h and q['record_type']=='per_seed'}
  a,b=vals(r['head']),vals('FourierMLPHead')
  assert len(a)==5 and a.keys()==b.keys()
  d=[a[k]-b[k] for k in a]
  for u,k in [(st.mean(d),'mae'),(st.pstdev(d),'sd_pop')]:assert abs(u-n(r,'diff_vs_FourierMLP_curve_'+k))<.00011
 note('PASS  Five paired seeds for both quantum heads at each of five training sizes')
 for q in read('paired_ci'):assert n(q,'ci95_low')<=n(q,'delta')<=n(q,'ci95_high')
 assert [n(q,'delta') for q in read('paired_ci') if q['comparison_a_minus_b']=='V2_QFH_DynAmp_vs_V2_Classical_Cont_Ensemble'][:3]==[.0121,-.0103,.6811]
 for q in read('top3'):
  if 'n138' in q['cohort']:assert abs(n(q,'hit_1rt_count')/138*100-n(q,'hit_1rt_pct'))<.0051
 note('PASS  Archived interval directions, 56k contrast, hit percentages for common n=138')
 can=Image.new('RGB',(3*485,9*310),'#fff')
 expected = ['Fig'+str(i) for i in range(1,6)] + ['S'+str(i) for i in range(1,5)]
 for i,stem in enumerate(expected):
  f=p/'figures'/(stem+'.pdf')
  doc=fitz.open(f);page=doc[0];t=spans(page)
  assert len(doc)==1 and not page.get_images()
  svg=et.parse(p/'svg'/(f.stem+'.svg')).getroot()
  assert svg.get('viewBox') and svg.findall('.//{*}text') and svg.findall('.//{*}g') and not svg.findall('.//{*}image')
  assert all(page.rect.contains(fitz.Rect(q['bbox'])) for q in t)
  assert min(q['size'] for q in t)>9.05
  fonts=page.get_fonts()
  assert fonts and all(doc.extract_font(font[0])[3] for font in fonts), (stem,fonts)
  if shutil.which('pdffonts'):
   info=subprocess.check_output(['pdffonts',str(f)],text=True).splitlines()[2:]
   assert info and all(line.split()[-5]=='yes' for line in info)
  note('PASS  %s: %.1f x %.1f mm, min %.2f pt, embedded fonts, no bitmap images, in-bounds text'%(f.stem,page.rect.width*25.4/72,page.rect.height*25.4/72,min(q['size'] for q in t)))
  z=page.get_pixmap();arr=np.frombuffer(z.samples,np.uint8).reshape(z.height,z.width,3)/255
  a=np.where(arr<=.04045,arr/12.92,((arr+.055)/1.055)**2.4)
  for j,M in enumerate([[[.2126,.7152,.0722]]*3,[[.152286,1.052583,-.204868],[.114503,.786281,.099216],[-.003882,-.048116,1.051998]],[[.367322,.860646,-.227968],[.280085,.672501,.047413],[-.01182,.04294,.968881]]]):
   w=(a@np.array(M).T).clip(0,1)
   im=Image.fromarray((np.where(w<=.0031308,w*12.92,1.055*w**(1/2.4)-.055)*255).astype('uint8'))
   im.thumbnail((477,304));can.paste(im,(j*485+4,i*310+2))
 can.save(p/'preview'/ 'grayscale_protan_deutan.png')
 if args.legacy_documents:
  for doc,nfig in [('main',5),('supplementary',4),('gallery',9)]:
   d=fitz.open(p/(doc+'.pdf'));full='\n'.join(pg.get_text() for pg in d)
   assert '??' not in full
   assert len(re.findall('Figure S?[1-5]:',full))==nfig
   log=(p/(doc+'.log')).read_text(errors='ignore')
   assert 'Overfull' not in log and 'undefined' not in log
   if doc!='gallery':
    nums=[s['size'] for pg in d for s in spans(pg) if 'LMRoman9' in s['font'] and re.search(r'\d\.\d\d',s['text'])]
    assert nums; note('Sampled table and caption decimals: %.2f PDF pt median (%s)'%(st.median(nums),doc))
   note('PASS  %s, %d pages, %d figure captions, no overfull or undefined references'%(doc,len(d),nfig))
 (p/'QA.txt').write_text('\n'.join(checks)+'\n')

if __name__=='__main__': main()
