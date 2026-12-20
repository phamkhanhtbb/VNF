"""Recompute the diagnostic 50k summaries (not the confirmatory 500k test)."""
import numpy as np,pandas as pd
from pathlib import Path
d=pd.read_csv('trials.csv')
metrics='overall_p95 sfc3_p99 resource_cost flapping_cost reconfig_cost violating_episode sla_violation_events'.split()
q=d[d.steps==50000].sort_values(['seed','load'])
assert len(q)==1250
s=q.groupby('arm')[metrics].agg(['mean','sum'])
s.to_csv('diagnostic_50k_summary.csv')
mat={a:g[metrics].to_numpy().reshape(5,50,-1) for a,g in q.groupby('arm')}
rng=np.random.default_rng(20261222)
i=rng.integers(5,size=(10000,5,1))
j=rng.integers(50,size=(10000,1,50))
out=[]
for a,b in [(a,'zero') for a in ['share','flow','risk','full']]+[(a,'full') for a in ['share','flow','risk']]:
 x=mat[a]-mat[b]; seed=x.mean(1);loo=(seed.sum(0)-seed)/4
 lo,hi=np.percentile(x[i,j].mean((1,2)),[2.5,97.5],axis=0)
 for k,m in enumerate(metrics):
  out.append(dict(left=a,right=b,metric=m,delta=x[:,:,k].mean(),lo=lo[k],hi=hi[k],**{f'seed_{v}':seed[h,k] for h,v in enumerate([42,123,456,789,999])},**{f'omit_{v}':loo[h,k] for h,v in enumerate([42,123,456,789,999])}))
pd.DataFrame(out).to_csv('diagnostic_50k_contrasts.csv',index=False)
