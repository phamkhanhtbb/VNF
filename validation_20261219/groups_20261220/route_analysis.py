"""Run python route_analysis.py from a directory containing routes/ with 11 final files."""
from pathlib import Path
from itertools import product
import hashlib, json, re
import numpy as np
import pandas as pd
seeds=[42,123,456,789,999]
loads=list(range(36000,36020))
cases=['normal','pulse','swap','extend']
metrics=['p95','p99s3','cost','loss','flap','reconfig','events','bad','after','starts','c2steps','triggered','unrecovered']
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read_trials(folder):
    rows=[]; hashes={}
    for arm,s in [('c2',None),*product(['full','zero'],seeds)]:
        file=folder/('c2.json' if s is None else f'{arm}_{s}.json')
        data=file.read_bytes()
        hashes[file.name]=hashlib.sha256(data).hexdigest()
        records=json.loads(data.decode('utf-8-sig'))
        modes={'full':['rl','mix'],'zero':['rl'],'c2':['c2']}[arm]
        require(sorted((r['mode'],r['case'],r['load']) for r in records)==sorted(product(modes,cases,loads)),file)
        for r in records:
            policy=arm if r['mode']=='rl' else r['mode']
            require(re.fullmatch('[0-9a-f]{64}',r['traffic']),file)
            require(all(np.isfinite(v) for k,v in r.items() if k not in ('case','traffic','mode')),file)
            require(all(r[m]>=0 for m in metrics[:11]) and r['loss']<=1,file)
            require(all(r[k]==int(r[k]) for k in ['events','after','starts','c2steps','recover','bad']),file)
            require(0<=r['after']<=min(r['events'],105) and r['events']-r['after']<=195 and r['bad']==int(r['events']>0),file)
            require(-1<=r['recover']<=30 and (r['after']!=0 or r['recover']==0),file)
            require(0<=r['starts']<=r['c2steps']<=100,file)
            if policy=='mix': require((r['starts']>0)==(r['c2steps']>0),file)
            else: require(r['starts']==0 and r['c2steps']==(100 if policy=='c2' else 0),file)
            rows.append(dict(**r,policy=policy,seed=s if s is not None else 'independent',triggered=int(r['starts']>0),unrecovered=int(r['recover']==-1)))
    d=pd.DataFrame(rows)
    g=d.groupby(['case','load'])
    require(len(d)==1280 and len(g)==80 and g.size().eq(16).all() and g.traffic.nunique().eq(1).all(),'traffic mismatch or incorrect counts')
    return d,hashes
def describe(d):
    out=[]
    for (case,policy),g in d.groupby(['case','policy']):
        desc=dict(case=case,policy=policy,n=len(g),**g[metrics[:9]].mean().to_dict(),loss_max=g.loss.max(),bad_count=g.bad.sum(),events_total=g.events.sum())
        if policy=='mix':
            desc.update(triggered_count=g.triggered.sum(),trigger_rate=g.triggered.mean(),starts_total=g.starts.sum(),starts_mean=g.starts.mean(),c2_step_fraction=g.c2steps.mean()/100)
        if case=='pulse':
            ok=g[g.recover>=0].recover
            desc.update(unrecovered_count=g.unrecovered.sum(),recovered_count=len(ok),immediate_count=(ok==0).sum(),wait_mean=ok.mean(),wait_median=ok.median(),wait_p95=ok.quantile(.95))
        out.append(desc)
    return pd.DataFrame(out)
def compare(d):
    rng=np.random.default_rng(20261221)
    weights=[]
    for n in [5,20]:
        idx=rng.integers(n,size=(10000,n))
        w=np.zeros((10000,n))
        np.add.at(w,(np.arange(10000)[:,None],idx),1)
        weights.append(w/n)
    W=(weights[0][:,:,None]*weights[1][:,None,:]).reshape(10000,100)
    out=[]
    for case in cases:
        q=d[d.case==case]
        mats={}
        for a,h in q.groupby('policy'):
            # C2 is a single reference per load. No seed resampling for the reference itself.
            mats[a]=h.sort_values(['seed','load'])[metrics].to_numpy(float).reshape(-1,20,len(metrics))
        for a,b in [('full','zero'),('mix','full'),('mix','zero'),('full','c2'),('zero','c2'),('mix','c2')]:
            x=mats[a]-mats[b]
            byseed=x.mean(axis=1)
            loo=(byseed.sum(axis=0)-byseed)/4
            lo,hi=np.percentile(W@x.reshape(100,-1),[2.5,97.5],axis=0)
            for i,m in enumerate(metrics):
                if m in ('starts','triggered','c2steps') or (case!='pulse' and m in ('after','unrecovered')):continue
                out.append(dict(case=case,left=a,right=b,metric=m,delta=byseed[:,i].mean(),lo=lo[i],hi=hi[i],
                    **{f'seed_{s}':byseed[j,i] for j,s in enumerate(seeds)},**{f'omit_{s}':loo[j,i] for j,s in enumerate(seeds)}))
    return pd.DataFrame(out)
if __name__=='__main__':
    d,hashes=read_trials(Path('routes'))
    s=describe(d)
    c=compare(d)
    d.to_csv('route_trials.csv',index=False)
    s.to_csv('route_summary.csv',index=False)
    c.to_csv('route_contrasts.csv',index=False)
    d.groupby(['case','policy','seed'])[metrics].mean().to_csv('route_by_seed.csv')
    Path('route_verified.json').write_text(json.dumps(dict(rows=len(d),traffic_groups=80,sha256=hashes),indent=2))
    print('Verified 1280 observations, 80 matched traffic groups,',len(c),'paired contrasts')
