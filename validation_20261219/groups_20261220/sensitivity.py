"""Run in the directory extracted from analysis.zip. Requires numpy, pandas."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
def check(ok, what):
    if not ok: raise ValueError(what)
seeds=[42,123,456,789,999]
new=['share','flow','risk','full','zero']
old=[k+'_'+a for k in ('plain','reverse','floor','both') for a in ('full','zero')]
metrics='overall_p95 sfc3_p99 resource_cost flapping_cost reconfig_cost violating_episode sla_violation_events overall_p99 sfc1_p99 sfc2_p99 migrate_pct scale_in_pct scale_out_pct'.split()
def verify(d,v):
    keys=['steps','scale','arm','seed','load']
    expected=set()
    for step,k,start,n in [(50000,1,32000,50),(500000,1,34000,100),(500000,2,35000,20),(500000,3,35000,20)]:
        expected.update((step,k,a,s,w) for a in (new if step==50000 else new+old) for s in seeds for w in range(start,start+n))
    check(len(d)==v['rows']==len(expected)==10350,'rows')
    check(set(d[keys].itertuples(index=False,name=None))==expected,'missing or duplicated keys')
    check(np.isfinite(d.drop(columns='arm').to_numpy(float)).all(),'non-finite')
    check((d[metrics]>=0).all().all(),'negative metrics')
    check(d.sla_violation_events.between(0,300).all() and (d.sla_violation_events%1==0).all(),'events')
    check((d.violating_episode==(d.sla_violation_events>0)).all(),'episodes')
    check((d.masked_interventions==0).all(),'masked interventions')
    check(np.allclose(d.filter(regex='_pct$').sum(axis=1),100,atol=1e-5,rtol=0),'actions')
    for s in seeds:
        check(bool(v['initial'][str(s)]),'missing initial')
        names=[f'groups_20261220/{a}_{s}/' for a in new]
        check(len({v['sha256'][name+'init.txt'] for name in names})==1,'initial file hashes')
        for name in names:
            for t in [50000,500000]:
                for file in [f'{t}.pth',f'test_{t}.json']:
                    check(len(v['sha256'][name+file])==64,file)
        for a in old:
            check(len(v['sha256'][f'groups_20261220/controls/{a}_{s}.json'])==64,a)
def sensitivity(d,c):
    # Resample seeds and loads independently, preserving each crossed pair in all arms.
    # Reproduce groupverify.py percentile CIs and add leave-one-seed-out estimates.
    rng=np.random.default_rng(20261220)
    out=[]
    for k,n in [(1,100),(2,20),(3,20)]:
        q=d[(d.steps==500000)&(d.scale==k)].sort_values(['seed','load'])
        mats={a:g[metrics].to_numpy(float).reshape(5,n,-1) for a,g in q.groupby('arm')}
        i=rng.integers(5,size=(10000,5))
        j=rng.integers(n,size=(10000,n))
        # Number of appearances of each seed and each load per replicate
        def counts(x,n):
            w=np.zeros((10000,n))
            np.add.at(w,(np.arange(10000)[:,None],x),1)
            return w/n
        wi,wj=counts(i,5),counts(j,n)
        weights=(wi[:,:,None]*wj[:,None,:]).reshape(10000,-1)
        family=[]
        for (a,b),g in c[c.scale==k].groupby(['left','right']):
            diff=mats[a]-mats[b]
            means=diff.mean(axis=1)
            loo=(means.sum(axis=0)-means)/4
            boot=weights@diff.reshape(5*n,-1)
            lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
            ref=g.set_index('metric').loc[metrics]
            check(np.allclose(ref[['delta','lo','hi']],np.column_stack([means.mean(axis=0),lo,hi]),atol=1e-8,rtol=1e-8),f'CI mismatch {k} {a} {b}')
            check(np.allclose(ref[list(map(str,seeds))],means.T),'seed means')
            for m,metric in enumerate(metrics):
                r=dict(scale=k,left=a,right=b,metric=metric,delta=means[:,m].mean(),lo=lo[m],hi=hi[m],negative_seeds=int((means[:,m]<0).sum()),positive_seeds=int((means[:,m]>0).sum()),loo_min=loo[:,m].min(),loo_max=loo[:,m].max())
                r.update({'omit_'+str(s):loo[h,m] for h,s in enumerate(seeds)})
                out.append(r)
                if a in new and b in new and m<7:
                    family.append((r,boot[:,m]))
        # Exploratory simultaneous bands across seven contrasts x seven metrics per scale.
        check(len(family)==49,'family size')
        centered=np.column_stack([z-r['delta'] for r,z in family])
        sd=centered.std(axis=0,ddof=1)
        active=sd>1e-12
        if active.any():
            crit=np.percentile(np.max(np.abs(centered[:,active]/sd[active]),axis=1),95)
            for h,(r,z) in enumerate(family):
                if active[h]:
                    r.update(sim_lo=r['delta']-crit*sd[h],sim_hi=r['delta']+crit*sd[h])
    check(len(out)==len(c)==663,'contrasts')
    return pd.DataFrame(out)
if __name__=='__main__':
    d=pd.read_csv('trials.csv')
    verify(d,json.loads(Path('verified.json').read_text(encoding='utf-8-sig')))
    sensitivity(d,pd.read_csv('contrasts.csv')).to_csv('sensitivity.csv',index=False)
    print('Checked 10350 keys and 663 paired intervals.')
