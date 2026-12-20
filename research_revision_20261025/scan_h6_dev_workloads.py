import sys,json
from pathlib import Path
import numpy as np, torch
from tianshou.utils.net.common import Net
from tianshou.policy import DQNPolicy
from tianshou.data import Batch
ROOT=Path(r"D:\01_Workspaces\Cloud-DevOps\VNF")
FROZEN=ROOT/"frozen_experiment_bundle"
REV=ROOT/"research_revision_20261025"
sys.path.insert(0,str(FROZEN)); sys.path.insert(0,str(REV))
from nfv_env_trace import NFVEnv
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
dummy=NFVEnv()
net=Net(state_shape=dummy.obs_dim,action_shape=dummy.action_dim,hidden_sizes=[256,256,128],device=DEVICE).to(DEVICE)
pol=DQNPolicy(model=net,optim=torch.optim.Adam(net.parameters(),lr=1e-4),discount_factor=.99,action_space=dummy.action_space).to(DEVICE)
pol.load_state_dict(torch.load(FROZEN/"ExpBv2_lr1.5_seed42_500k.pth",map_location=DEVICE,weights_only=True),strict=False)
pol.eval(); pol.set_eps(0.0)
def choose(obs):
 b=Batch(obs=Batch(obs=obs["obs"][None,:],mask=obs["mask"][None,:]),info={})
 with torch.no_grad(): return int(pol(b).act[0])
out=[]
for seed in range(9000,9050):
 env=NFVEnv(seed=seed,domain_randomization=True,enable_latency_reward=True,enable_safety_guard_scaledown=True,lambda_l=2.0,lambda_r=1.5)
 obs,_=env.reset(seed=seed); active_steps=0; max_ratio=0.; sum_ratio=0.; qmax_peak=0.; rho_peak=0.; p99_peak=0.; first_active=None
 phases={}
 for t in range(env.episode_length):
  hhist=list(env.sla_ratio_history)
  qmax=np.max(np.array(hhist),axis=0) if hhist else np.zeros(env.num_sfcs)
  rho=np.array([obs["obs"][v*6]*3. for v in range(env.num_vnfs)])
  unsafe=[]
  for v in range(env.num_vnfs):
   cs=np.where(env.R[v]>0)[0]
   risky=(bool(np.max(qmax[cs])>=.80) if len(cs) else False) or bool(rho[v]>=.70)
   unsafe.append(risky)
  ratio=2*sum(unsafe)/(2*env.num_vnfs)
  phase="normal" if t<env.burst_start else ("burst" if t<env.burst_start+env.burst_duration else "cooldown")
  phases.setdefault(phase,{"steps":0,"mask_sum":0.,"masked_steps":0})
  phases[phase]["steps"]+=1; phases[phase]["mask_sum"]+=ratio
  max_ratio=max(max_ratio,ratio); sum_ratio+=ratio
  active_steps += int(ratio>0)
  if ratio>0 and first_active is None: first_active=t
  qmax_peak=max(qmax_peak,float(np.max(qmax))); rho_peak=max(rho_peak,float(np.max(rho)))
  act=choose(obs)
  obs,r,term,trunc,info=env.step(act)
  phases[phase]["masked_steps"]+=int(info["is_masked"])
  p99_peak=max(p99_peak,float(np.max(info["sfc_e2e_p99"])))
  if term or trunc: break
 for ph,x in phases.items():
  x["mask_pct"]=round(100*x["mask_sum"]/max(1,x["steps"]),3)
  x["selected_interception_pct"]=round(100*x["masked_steps"]/max(1,x["steps"]),3)
 row={"seed":seed,"active_steps":active_steps,"max_h6_downscale_mask_ratio":max_ratio,"mean_h6_downscale_mask_ratio":sum_ratio/100,"first_active_step":first_active,"peak_qmax":qmax_peak,"peak_rho":rho_peak,"peak_sfc_packet_p99_ms":p99_peak,"burst_start":env.burst_start,"burst_duration":env.burst_duration,"burst_peak":env.burst_peak,"phases":phases}
 out.append(row)
 if active_steps: print("ACTIVE",seed,"active",active_steps,"max",round(max_ratio,3),"q",round(qmax_peak,3),"rho",round(rho_peak,3),"first",first_active,flush=True)
 else: print("scan",seed,"no active H6",flush=True)
out.sort(key=lambda x:(x["active_steps"],x["mean_h6_downscale_mask_ratio"]),reverse=True)
(REV/"h6_seed_scan_9000_9049.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print("BEST",json.dumps(out[:10],indent=2),flush=True)
