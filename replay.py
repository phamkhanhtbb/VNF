import json, numpy as np, torch
from pathlib import Path
import run_confirmatory_proactive_and_loss as b
torch.set_num_threads(1)
out=Path(__file__).with_suffix(".json")
rows=[]
class Probe(b.NFVEnv):
 def step(self,a):
  actions.append(int(a))
  return super().step(a)
b.NFVEnv=Probe
for s in b.TRAINING_SEEDS:
 p=b.load_policy(b.FROZEN/f'ExpBv2_lr1.5_seed{s}_500k.pth')
 for w in b.DEV_SEEDS:
  actions=[]
  x=b.run_single_episode(w,policy=p)
  orig=actions
  actions=[]
  y=b.run_single_episode(w,policy=p,enable_safety_guard=False)
  assert len(orig)==len(actions)==100
  rows.append(dict(seed=s,load=w,changed=sum(a!=c for a,c in zip(orig,actions)),same_metrics=x==y,on=x,off=y))
 print(s,sum(r["changed"] for r in rows),flush=True)
out.write_text(json.dumps(rows))
ctrl=b.StandardDynamicThresholdController(num_vnfs=4,num_sfcs=3,q_high=.70,rho_high=.65,q_low=.40,rho_low=.30,cooldown_up=1,cooldown_down=4)
base=[b.run_single_episode(w,heuristic=ctrl)['overall_p95'] for w in b.CONF_SEEDS]
d={}
for s in b.TRAINING_SEEDS:
 p=b.load_policy(b.FROZEN/f'ExpBv2_lr1.5_seed{s}_500k.pth')
 d[s]=[b.run_single_episode(w,policy=p)['overall_p95'] for w in b.CONF_SEEDS]
 print(s,np.mean(d[s])-np.mean(base),flush=True)
out.with_name('sign_p95.json').write_text(json.dumps(dict(c2=base,rl=d)))
