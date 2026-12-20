from pathlib import Path
import csv,gzip,json,sys,hashlib,os,io,lzma
os.chdir(Path(__file__).parent)
part=sys.argv[1]
buf=io.StringIO()
w=csv.writer(buf,lineterminator='\n')
first=True
if part=='trace':
 for f in sorted(Path('.').glob('base*.gz')):
  with gzip.open(f,'rt') as g:
   r=csv.DictReader(g)
   if first:w.writerow(r.fieldnames[:21]);first=False
   n=0
   for row in r:
    v=list(row.values())[:21]
    v[7:10]=[round(float(k),2) for k in v[7:10]]
    w.writerow(v);n+=1
   assert n==5000
else:
 for f in sorted(Path('.').glob('*_*.csv')):
  if part=='extra' and f.stem.endswith('_999'):continue
  if f.stem.split('_')[0] not in sys.argv[2:]:continue
  with f.open() as g:
   r=csv.DictReader(g)
   if first:w.writerow(r.fieldnames);first=False
   rows=list(r);assert len(rows)==50
   w.writerows([q.values() for q in rows])
a=buf.getvalue().encode()
z=lzma.compress(a,preset=3)
Path(part+'.xz').write_bytes(z)
print(part,len(a.splitlines())-1,len(z),hashlib.sha256(z).hexdigest())
