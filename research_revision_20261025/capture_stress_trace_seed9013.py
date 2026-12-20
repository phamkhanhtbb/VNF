import sys,csv,json,time
from pathlib import Path
import numpy as np, torch
from tianshou.utils.net.common import Net
from tianshou.policy import DQNPolicy
from tianshou.data import Batch
ROOT=Path(r"D:\01_Workspaces\Cloud-DevOps\VNF")
FROZEN=ROOT/"frozen_experiment_bundle"
REV=ROOT/"research_revision_20261025"
sys.path.insert(0,str(FROZEN)); sys.path.insert(0,str(REV))
from dynamic_heuristic_controller import StandardDynamicThresholdController
from nfv_env_stress import NFVEnv
TRAIN_SEED=42; WORKLOAD_SEED=9013; STRESS_MULTIPLIER=3.0
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
d=NFVEnv()
net=Net(state_shape=d.obs_dim,action_shape=d.action_dim,hidden_sizes=[256,256,128],device=DEVICE).to(DEVICE)
pol=DQNPolicy(model=net,optim=torch.optim.Adam(net.parameters(),lr=1e-4),discount_factor=.99,action_space=d.action_space).to(DEVICE)
pol.load_state_dict(torch.load(FROZEN/"ExpBv2_lr1.5_seed42_500k.pth",map_location=DEVICE,weights_only=True),strict=False)
pol.eval(); pol.set_eps(0.0)
def q_action(obs):
 b=Batch(obs=Batch(obs=obs["obs"][None,:],mask=obs["mask"][None,:]),info={})
 with torch.no_grad(): return int(pol(b).act[0])
def run(policy_name):
 env=NFVEnv(seed=WORKLOAD_SEED,domain_randomization=True,enable_latency_reward=True,enable_safety_guard_scaledown=True,lambda_l=2.0,lambda_r=1.5)
 env.stress_multiplier=STRESS_MULTIPLIER
 obs,_=env.reset(seed=WORKLOAD_SEED)
 h=StandardDynamicThresholdController(q_high=.75,rho_high=.70,q_low=.45,rho_low=.35,cooldown_up=2,cooldown_down=4)
 if policy_name=="Dynamic-Threshold-Config1": h.reset()
 rows=[]
 for decision_step in range(env.episode_length):
  hhist=list(env.sla_ratio_history)
  qmax=np.max(np.asarray(hhist),axis=0) if hhist else np.zeros(env.num_sfcs)
  rho=np.asarray([obs["obs"][v*6]*3.0 for v in range(env.num_vnfs)])
  unsafe=[]
  for v in range(env.num_vnfs):
   cs=np.where(env.R[v]>0)[0]
   is_risky=(bool(np.max(qmax[cs])>=.80) if len(cs) else False) or bool(rho[v]>=.70)
   unsafe.append(is_risky)
  guard_ratio=(2*sum(unsafe))/(2*env.num_vnfs)
  mask=np.asarray(obs["mask"])
  action=q_action({"obs":obs["obs"],"mask":mask}) if policy_name.startswith("B-v2") else h.select_action(env,current_step=decision_step)
  obs_next,reward,term,trunc,info=env.step(action)
  env_step=int(env.current_step)
  phase="normal" if env_step<env.burst_start else ("burst" if env_step<env.burst_start+env.burst_duration else "cooldown")
  rows.append({
   "step":env_step,"decision_step":decision_step,"phase":phase,"policy":policy_name,
   "stress_multiplier":STRESS_MULTIPLIER,
   "sfc1_traffic":float(env.sfc_traffic[0]),"sfc2_traffic":float(env.sfc_traffic[1]),"sfc3_traffic":float(env.sfc_traffic[2]),
   "fw_alloc_cpu":float(env.vnf_cpu[0]*env.vnf_replicas[0]),"fw_cpu":float(env.vnf_cpu[0]),"fw_replicas":int(env.vnf_replicas[0]),
   "sfc3_p95_ms":float(info["sfc_e2e_latency"][2]),"sfc3_packet_p99_ms":float(info["sfc_e2e_p99"][2]),
   "h6_downscale_mask_ratio":float(guard_ratio),"h6_unsafe_vnf_count":int(sum(unsafe)),
   "action_intended":int(info["action_intended"]),"action_executed":int(info["action_executed"]),
   "is_masked":int(info["is_masked"]),"action_mask_zeros":int(np.sum(mask==0)),
   "qmax_sfc1":float(qmax[0]),"qmax_sfc2":float(qmax[1]),"qmax_sfc3":float(qmax[2]),"rho_fw":float(rho[0]),
  })
  obs=obs_next
  if term or trunc:break
 return rows
t0=time.time()
rows=run("B-v2-500k-seed42")+run("Dynamic-Threshold-Config1")
outcsv=REV/"episode_trace_seed9013_stress15x.csv"
with outcsv.open("w",newline="",encoding="utf-8") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
summary={}
for polname in sorted(set(x["policy"] for x in rows)):
 pr=[x for x in rows if x["policy"]==polname]
 phases={}
 for phase in ["normal","burst","cooldown"]:
  sub=[x for x in pr if x["phase"]==phase]
  phases[phase]={
   "n_steps":len(sub),
   "h6_mask_coverage_pct":round(100*np.mean([x["h6_downscale_mask_ratio"] for x in sub]),3) if sub else 0,
   "max_h6_mask_coverage_pct":round(100*max([x["h6_downscale_mask_ratio"] for x in sub]),3) if sub else 0,
   "selected_action_interception_pct":round(100*np.mean([x["is_masked"] for x in sub]),3) if sub else 0,
   "mean_fw_alloc_cpu":round(float(np.mean([x["fw_alloc_cpu"] for x in sub])),3) if sub else None,
   "mean_sfc3_packet_p99_ms":round(float(np.mean([x["sfc3_packet_p99_ms"] for x in sub])),3) if sub else None,
  }
 summary[polname]={
  "episodes":1,"steps":len(pr),"sla_events":sum(1 for x in pr if x["sfc3_packet_p99_ms"]>30),
  "max_h6_mask_coverage_pct":round(100*max(x["h6_downscale_mask_ratio"] for x in pr),3),
  "active_h6_steps":sum(x["h6_downscale_mask_ratio"]>0 for x in pr),
  "selected_action_interceptions":sum(x["is_masked"] for x in pr),"phases":phases,
 }
metadata={"workload_seed":WORKLOAD_SEED,"training_seed":TRAIN_SEED,"stress_multiplier":STRESS_MULTIPLIER,
          "episode_length":100,"canonical_env_sha256":"3e31b50b6d1ae4c99a6e07e7ca8ec71e94b7b2ae53fe3985442794b2673565c3",
          "method":"controlled stress test: multiply each generated SFC arrival rate by 1.5 after normal/burst/cooldown generation. This is NOT an ordinary development workload and is shown separately from Figure 5's standard 1.0x trace."}
(REV/"episode_trace_seed9013_stress15x.json").write_text(json.dumps({"metadata":metadata,"summary":summary,"trace":rows},indent=2),encoding="utf-8")
print(json.dumps({"metadata":metadata,"summary":summary,"csv":str(outcsv),"elapsed_seconds":round(time.time()-t0,1)},indent=2),flush=True)

