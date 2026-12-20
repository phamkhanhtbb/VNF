from pathlib import Path
import sys,json,csv,math,hashlib,zipfile
import numpy as np
root=Path(__file__).resolve().parent
here=root/'groups_20261220'
arms=['share','flow','risk','full','zero']
seeds=[42,123,456,789,999]
controls=[m+'_'+a for m in ('plain','both','reverse','floor') for a in ('full','zero')]
metrics='overall_p95 sfc3_p99 resource_cost flapping_cost reconfig_cost violating_episode sla_violation_events overall_p99 sfc1_p99 sfc2_p99 migrate_pct scale_in_pct scale_out_pct'.split()
audit=json.loads((root/'audit_files.json').read_text())
hashes={}
def sha(f):
 h=hashlib.sha256(f.read_bytes()).hexdigest()
 hashes[f.relative_to(root).as_posix()]=h
 return h
def read(f,phase):
 global rows
 sha(f)
 records=json.loads(f.read_text(encoding='utf-8-sig'))
 keys=[(1,w) for w in range(32000,32050)] if phase==50000 else [(1,w) for w in range(34000,34100)]+[(k,w) for k in [2,3] for w in range(35000,35020)]
 assert sorted((r['scale'],r['load']) for r in records)==keys,f
 for r in records:
  assert all(math.isfinite(x) for x in r.values()),f
  assert all(r[k]>=0 for k in metrics)
  assert 0<=r['sla_violation_events']<=300 and r['violating_episode']==int(r['sla_violation_events']>0)
  assert not r['masked_interventions'] and abs(sum(v for k,v in r.items() if k.endswith('_pct'))-100)<1e-5,f
  rows.append(dict(arm=a,seed=s,steps=phase,**r))
  if phase==500000:data[a,s,r['scale'],r['load']]=r
rows=[];data={};missing=[]
for a in arms+controls:
 for s in seeds:
  if a in controls:
   f=here/'controls'/f'{a}_{s}.json'
   if not f.exists():missing.append(f);continue
   read(f,500000)
   continue
  d=here/f'{a}_{s}'
  for n in (50000,500000):
   f=d/f'test_{n}.json'
   if not f.exists():missing.append(f);continue
   assert (d/'init.txt').read_text().strip()==audit['initial'][str(s)]
   sha(d/'init.txt')
   ck=d/f'{n}.pth';assert ck.stat().st_size>10000;sha(ck);read(f,n)
print('ROWS',len(rows),'MISSING',len(missing),'FINAL',sum((here/f'{a}_{s}'/'test_500000.json').exists() for a in arms for s in seeds),'of 25',flush=True)
if missing:sys.exit(0)
assert len(rows)==10350 and len(data)==9100
def save(name,records):
 with (here/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
save('trials.csv',rows)
rng=np.random.default_rng(20261220)
summary=[];contrasts=[]
for scale in (1,2,3):
 loads=range(34000,34100) if scale==1 else range(35000,35020)
 n=len(loads);i=rng.integers(5,size=(10000,5,1));j=rng.integers(n,size=(10000,1,n))
 for m in metrics:
  mat={a:np.array([[data[a,s,scale,w][m] for w in loads] for s in seeds],float) for a in arms+controls}
  for a,x in mat.items():
   summary.append(dict(scale=scale,arm=a,metric=m,n=x.size,mean=x.mean(),total=x.sum(),**{str(s):v for s,v in zip(seeds,x.mean(1))}))
  comparisons=[(a,'zero') for a in arms[:-1]]+[(a,'full') for a in arms[:3]]
  for a in ['full','zero']:
   comparisons += [(a,'both_'+a),(a,'plain_'+a)]+[(k+'_'+a,'plain_'+a) for k in ['reverse','floor','both']]
  for a,b in comparisons:
   x=mat[a]-mat[b];lo,hi=np.percentile(x[i,j].mean((1,2)),[2.5,97.5])
   contrasts.append(dict(scale=scale,left=a,right=b,metric=m,delta=x.mean(),lo=lo,hi=hi,lower_pairs=int((x<0).sum()),**{str(s):v for s,v in zip(seeds,x.mean(1))}))
save('summary.csv',summary);save('contrasts.csv',contrasts)
scripts=[root/x for x in ['groupstudy.py','groupcontrols.py','groupverify.py']]
for f in scripts:sha(f)
(here/'verified.json').write_text(json.dumps(dict(initial=audit['initial'],rows=len(rows),sha256=hashes),indent=2))
with zipfile.ZipFile(here/'analysis.tmp','w',8) as z:
 for f in scripts+[here/x for x in ['summary.csv','contrasts.csv','verified.json','trials.csv']]:z.write(f,f.name)
(here/'analysis.tmp').replace(here/'analysis.zip')
print('VERIFIED',len(rows),len(summary),len(contrasts))

