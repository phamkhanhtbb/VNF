from pathlib import Path
import csv, json, statistics, math
root=Path(__file__).resolve().parent
g=root/'validation_20261219'/'groups_20261220'
records=[]
for arm,seeds in [('c2',[None]),('full',[42,123,456,789,999]),('zero',[42,123,456,789,999])]:
 for seed in seeds:
  f=g/'routes'/('c2.json' if seed is None else f'{arm}_{seed}.json')
  for r in json.loads(f.read_text(encoding='utf-8-sig')):
   records.append(dict(**r, policy=arm if r['mode']=='rl' else r['mode'], seed=seed or 'independent', triggered=int(r['starts']>0), unrecovered=int(r['recover']==-1)))
assert len(records)==len({(r['case'],r['load'],r['policy'],r['seed']) for r in records})==1280
assert len({(r['case'],r['load'],r['traffic']) for r in records})==80
with (g/'route_trials.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
 w.writeheader()
 w.writerows(records)
for arm in ['full','zero','mix','c2']:
 rows=[r for r in records if r['case']=='pulse' and r['policy']==arm]
 print('Peak loss (%)',arm,len(rows),100*statistics.mean(r['loss'] for r in rows))
d=json.loads((root/'sign_p95.json').read_text())
delta=[statistics.mean(v)-statistics.mean(d['c2']) for v in d['rl'].values()]
assert len(delta)==5 and all(v<0 for v in delta)
print('RL - C2',delta,'two-sided sign test',2/2**len(delta))
a=json.loads((root/'replay.json').read_text())
assert len(a)==250 and all(r['same_metrics'] and r['changed']==0 for r in a)
print('Matched decisions',100*len(a))
with (g/'trials.csv').open(encoding='utf-8-sig') as f: t=list(csv.DictReader(f))
assert len(t)==len({tuple(x[k] for k in ['arm','seed','steps','scale','load']) for x in t})==10350
for scale in ['2','3']:
 for arm in ['share','flow','risk','full','zero','both_full']:
  q=[x for x in t if x['steps']=='500000' and x['arm']==arm and x['scale']==scale]
  assert len(q)==100
  print(scale,arm,*[round(statistics.mean(float(x[k]) for x in q),6) for k in ['overall_p95','resource_cost','flapping_cost']],*[sum(int(x[k]) for x in q) for k in ['violating_episode','sla_violation_events']])
