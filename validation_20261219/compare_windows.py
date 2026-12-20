from summarize import folder,save,read,avg,pair
import numpy as np,json,time,sys
def compute():
    raw=read()
    extra=[json.loads(line) for line in (folder/'current.jsonl').read_text().splitlines(keepends=True) if line.endswith('\n')]
    if len(raw)!=1204 or len(extra)!=360:
        print('Pending',len(raw),len(extra),flush=True);return False
    trials=[x for x in raw+extra if x['load']!=9013]
    assert all(x['masked_interventions']==0 for x in trials)
    data={(x['scale'],x['window'],x['seed'],x['load']):x for x in trials}
    assert len(data)==1560
    def group(scale,h):
        return [data[scale,h,s,w] for s in ([-1] if h==-1 else [42,123,456,789,999]) for w in range(31000,31020)]
    summary=[];delta=[]
    rng=np.random.default_rng(20261219)
    ii=rng.integers(5,size=(10000,5,1));jj=rng.integers(20,size=(10000,1,20))
    for scale in [1,2,3]:
        for h in [-1,0,1,3,6,10]:
            g=group(scale,h)
            summary.append(dict(scale=scale,window=h,**avg(g)))
        a=group(scale,6)
        for h in [0,1,3,10]:
            b=group(scale,h);p=pair(a,b)
            for m in ['sla_violation_events','overall_p95','resource_cost','flapping_cost','violating_episode']:
                diff=np.array([x[m]-y[m] for x,y in zip(a,b)]).reshape(5,20)
                means=diff[ii,jj].mean(axis=(1,2))
                lo,hi=np.percentile(means,[2.5,97.5])
                delta.append(dict(scale=scale,window=6,reference=h,metric=m,mean=round(diff.mean(),6),low=round(lo,6),high=round(hi,6),lower=int((diff<0).sum()),same=int((diff==0).sum()),higher=int((diff>0).sum())))
    save('window_trials_all.csv',trials);save('window_all.csv',summary);save('window_paired.csv',delta)
    print('DONE',len(trials))
    return True
if __name__=='__main__':
    for _ in range(180):
        if compute():break
        time.sleep(15)
