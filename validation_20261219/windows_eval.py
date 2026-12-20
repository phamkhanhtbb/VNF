import os,sys,time,json,hashlib,types
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
import run_confirmatory_proactive_and_loss as base
import torch,numpy as np
torch.set_num_threads(1)
def change(cls,h):
    if h in (0,6):return cls
    fn=Path(sys.modules[cls.__module__].__file__)
    txt=fn.read_text(encoding="utf-8-sig")
    key="len(self.sla_ratio_history) > 6"
    assert txt.count(key)==1
    mod=types.ModuleType("window_"+str(h)+cls.__module__)
    sys.modules[mod.__name__]=mod
    exec(compile(txt.replace(key,"len(self.sla_ratio_history) > "+str(h)),str(fn), "exec"),mod.__dict__)
    return mod.NFVEnv
def run():
    starts=time.time()
    classes={h:(change(base.NFVEnv,h),change(base.StressNFVEnv,h)) for h in [0,3,6,10]}
    seeds=[42,123,456,789,999]
    manifest=json.loads((base.FROZEN/'manifest.json').read_text(encoding='utf-8-sig'))
    policies={}
    for s in seeds:
        file=base.FROZEN/f'ExpBv2_lr1.5_seed{s}_500k.pth'
        assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest[file.name]['sha256']
        policies[s]=base.load_policy(file)
    path=here/'windows.jsonl'
    rows=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    seen={(r['seed'],r['load'],r['scale'],r['window']) for r in rows}
    with path.open('a') as f,torch.inference_mode():
        for load in [9013]+list(range(31000,31020)):
            for s in seeds:
                if load==9013 and s!=42:continue
                for scale in ([3] if load==9013 else [3,2,1]):
                    for h in [6,0,3,10]:
                        if (s,load,scale,h) in seen:continue
                        base.NFVEnv,base.StressNFVEnv=classes[h]
                        row=base.run_single_episode(load,policy=policies[s],enable_safety_guard=bool(h),traffic_scale=scale)
                        if load==9013 and h==6:
                            print("anchor",row,flush=True)
                            assert row['sla_violation_events']==65 and abs(row['sfc3_p99']-104.73264)<.01
                        row.update(seed=s,load=load,scale=scale,window=h)
                        f.write(json.dumps(row)+'\n');f.flush();rows.append(row)
            print(load,len(rows),round(time.time()-starts,1),flush=True)
    print('DONE',len(rows))
if __name__=='__main__':run()
