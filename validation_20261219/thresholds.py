from windows_eval import base,sys,types,Path,here,torch,json
from summarize import avg,save
def modified(q,rho):
    cls=base.StressNFVEnv
    fn=Path(sys.modules[cls.__module__].__file__)
    txt=fn.read_text(encoding='utf-8-sig')
    old='if max_recent_q >= 0.80 or rho[v] >= 0.70:'
    assert txt.count(old)==2
    mod=types.ModuleType('threshold_'+str(q)+str(rho))
    sys.modules[mod.__name__]=mod
    exec(compile(txt.replace(old,f'if max_recent_q >= {q} or rho[v] >= {rho}:'),str(fn),'exec'),mod.__dict__)
    return mod.NFVEnv
models={s:base.load_policy(base.FROZEN/f'ExpBv2_lr1.5_seed{s}_500k.pth') for s in [42,123,456,789,999]}
cases={(q,r):modified(q,r) for q,r in [(.75,.70),(.85,.70),(.80,.65),(.80,.75)]}
out=[]
with torch.inference_mode(),(here/'thresholds.jsonl').open('x') as f:
    for k in range(31000,31020):
        for s,m in models.items():
            for (q,r),cls in cases.items():
                base.StressNFVEnv=cls
                v=base.run_single_episode(k,policy=m,enable_safety_guard=True,traffic_scale=3)
                rec=dict(seed=s,load=k,q=q,rho=r,**v)
                f.write(json.dumps(rec)+'\n');out.append(rec)
            f.flush()
        print(k,flush=True)
save('threshold_summary.csv',[dict(q=q,rho=r,**avg([d for d in out if d['q']==q and d['rho']==r])) for q,r in cases])
print('DONE')
