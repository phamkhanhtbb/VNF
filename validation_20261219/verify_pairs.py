from pathlib import Path
import json,sys,math,hashlib,csv,time,os
import numpy as np
root=Path(__file__).resolve().parent
seeds=[42,123,456,789,999]
steps=[50000,500000]
arms=['full','zero']
metrics=['overall_p95','sfc3_p99','resource_cost','reconfig_cost','flapping_cost','violating_episode','sla_violation_events','overall_p99','sfc1_p99','sfc2_p99']
def require(ok,reason):
    if not ok: raise ValueError(reason)
def analyze(d):
    rng=np.random.default_rng(20261219)
    ii=rng.integers(5,size=(10000,5,1)); jj=rng.integers(50,size=(10000,1,50))
    out={}
    for n in steps:
        stage={}
        for m in metrics:
            a,b=[np.asarray([[d[n,s,arm,w][m] for w in range(32000,32050)] for s in seeds],float) for arm in arms]
            diff=a-b;lo,hi=np.percentile(diff[ii,jj].mean(axis=(1,2)),[2.5,97.5])
            stage[m]=dict(full=float(a.mean()),zero=float(b.mean()),delta=float(diff.mean()),ci=[float(lo),float(hi)],delta_by_seed=diff.mean(axis=1).tolist(),full_total=float(a.sum()),zero_total=float(b.sum()))
        out[str(n)]=stage
    return out
def main():
    d={};missing=[];hashes={};files={}
    for n in steps:
        for s in seeds:
            for arm in arms:
                p=root/f'{arm}_{s}';src=p/f'test_{n}.json'
                if not src.exists():missing.append(str(src.relative_to(root)));continue
                checkpoint=p/f'{n}.pth'
                require(checkpoint.is_file() and checkpoint.stat().st_size>10000,str(checkpoint))
                digest=(p/'init.txt').read_text().strip()
                require(len(digest)==64 and hashes.setdefault(s,digest)==digest,f'init mismatch seed {s}')
                for f in [checkpoint,src]:files[str(f.relative_to(root))]=hashlib.sha256(f.read_bytes()).hexdigest()
                rows=json.loads(src.read_text(encoding='utf-8-sig'))
                require(len(rows)==50 and sorted(r['load'] for r in rows)==list(range(32000,32050)),str(src))
                for r in rows:
                    require(all(math.isfinite(v) for v in r.values()),'NaN '+str(src))
                    require(0<=r['sla_violation_events']<=300 and r['violating_episode']==int(r['sla_violation_events']>0),str(src))
                    require(r['masked_interventions']==0 and abs(sum(r[k] for k in ('noop_pct','scale_up_pct','scale_down_pct','scale_out_pct','scale_in_pct','migrate_pct'))-100)<1e-5,'action mismatch '+str(src))
                    require(all(r[m]>=0 for m in metrics),'negative '+str(src))
                    d[n,s,arm,r['load']]=r
    if missing:
        print('PENDING',len(d),'of 1000 rows;',len(missing),'of 20 files missing',flush=True);return False
    require(len(d)==1000 and len(set(hashes.values()))==5,'seed/count check')
    out=analyze(d)
    def put(name,data):
        tmp=root/(name+'.new');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(root/name)
    put('audit_files.json',dict(initial=hashes,sha256=files))
    with (root/'all_pairs.csv.tmp').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['steps','seed','arm']+list(next(iter(d.values()))));w.writeheader()
        for (n,s,arm,l),r in d.items():w.writerow(dict(steps=n,seed=s,arm=arm,**r))
    (root/'all_pairs.csv.tmp').replace(root/'all_pairs.csv')
    put('paired_verified.json',out)
    print('VERIFIED 1000 trials, both checkpoints, five matched seeds',flush=True)
    return True
if __name__=='__main__':
    while not main() and '--watch' in sys.argv:
        time.sleep(180)
