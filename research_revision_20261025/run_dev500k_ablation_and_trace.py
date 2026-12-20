import os, sys, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from tianshou.utils.net.common import Net
from tianshou.policy import DQNPolicy
from tianshou.data import Batch

ROOT = Path(r"D:\01_Workspaces\Cloud-DevOps\VNF")
FROZEN = ROOT / "frozen_experiment_bundle"
REV = ROOT / "research_revision_20261025"
sys.path.insert(0, str(FROZEN))
sys.path.insert(0, str(REV))
from dynamic_heuristic_controller import StandardDynamicThresholdController
from nfv_env_trace import NFVEnv

TRAIN_SEEDS = [42, 123, 456, 789, 999]
DEV_SEEDS = list(range(9000, 9050))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
def make_policy(seed):
    dummy = NFVEnv()
    net = Net(state_shape=dummy.obs_dim, action_shape=dummy.action_dim,
              hidden_sizes=[256, 256, 128], device=DEVICE).to(DEVICE)
    pol = DQNPolicy(model=net, optim=torch.optim.Adam(net.parameters(), lr=1e-4),
                    discount_factor=0.99, action_space=dummy.action_space).to(DEVICE)
    ckpt = FROZEN / f"ExpBv2_lr1.5_seed{seed}_500k.pth"
    pol.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True), strict=False)
    pol.eval(); pol.set_eps(0.0)
    return pol

def q_action(policy, obs):
    b = Batch(obs=Batch(obs=obs["obs"][None, :], mask=obs["mask"][None, :]), info={})
    with torch.no_grad():
        return int(policy(b).act[0])

def run_episode(workload_seed, policy=None, intervention=None, heuristic=None, trace=False):
    env = NFVEnv(seed=workload_seed, domain_randomization=True,
                 enable_latency_reward=True, enable_safety_guard_scaledown=True,
                 lambda_l=2.0, lambda_r=1.5)
    obs, _ = env.reset(seed=workload_seed)
    if heuristic is not None: heuristic.reset()
    p95series = [[] for _ in range(3)]
    p99series = [[] for _ in range(3)]
    all_step_p95, traffic, fw_cpu, actions, mask_by_step = [], [], [], [], []
    res = unused = reconfig = flap = 0.0
    sla_events = 0
    for t in range(env.episode_length):
        mask = obs["mask"].copy()
        if policy is not None:
            if intervention == "no_scaleup_fw": mask[1] = 0
            if intervention == "no_scaleout_fw": mask[9] = 0
            act = q_action(policy, {"obs": obs["obs"], "mask": mask})
        else:
            act = heuristic.select_action(env, current_step=t)
        blocked_by_h6 = []
        rho_obs = np.array([obs["obs"][v*6] * 3.0 for v in range(env.num_vnfs)])
        hhist = list(env.sla_ratio_history)
        qmax = np.max(np.array(hhist), axis=0) if hhist else np.zeros(env.num_sfcs)
        for v in range(env.num_vnfs):
            shared = np.where(env.R[v] > 0)[0]
            risky = (np.max(qmax[shared]) >= 0.80 if len(shared) else False) or (rho_obs[v] >= 0.70)
            blocked_by_h6.append(bool(risky))
        blocked_down_actions = sum(2 for x in blocked_by_h6 if x)
        obs_next, reward, term, trunc, info = env.step(act)
        res += float(info["c_resource"])
        unused += float(info["unused_cpu_cores"])
        reconfig += float(info["c_action"])
        flap += float(info["c_flapping"])
        sla_events += int(info["sla_violations"])
        for c in range(3):
            p95series[c].append(float(info["sfc_e2e_latency"][c]))
            p99series[c].append(float(info["sfc_e2e_p99"][c]))
        all_step_p95.extend([float(x) for x in info["sfc_e2e_latency"]])
        phase = "normal" if t < env.burst_start else ("burst" if t < env.burst_start + env.burst_duration else "cooldown")
        if trace:
            traffic.append({
                "step": t, "phase": phase,
                "sfc1_traffic": float(env.sfc_traffic[0]),
                "sfc2_traffic": float(env.sfc_traffic[1]),
                "sfc3_traffic": float(env.sfc_traffic[2]),
                "fw_alloc_cpu": float(env.vnf_cpu[0] * env.vnf_replicas[0]),
                "fw_cpu": float(env.vnf_cpu[0]), "fw_replicas": int(env.vnf_replicas[0]),
                "sfc3_p95_ms": float(info["sfc_e2e_latency"][2]),
                "sfc3_packet_p99_ms": float(info["sfc_e2e_p99"][2]),
                "h6_unsafe_vnf_count": int(sum(blocked_by_h6)),
                "h6_downscale_mask_ratio": float(blocked_down_actions / (2*env.num_vnfs)),
                "action_intended": int(info["action_intended"]),
                "action_executed": int(info["action_executed"]),
                "is_masked": int(info["is_masked"]),
                "action_mask_zeros": int(np.sum(obs["mask"] == 0)),
            })
        actions.append(int(info["action_executed"]))
        obs = obs_next
        if term or trunc: break
    metrics = {
        "sfc1_p99_over_step_p95_ms": float(np.percentile(p95series[0], 99)),
        "sfc2_p99_over_step_p95_ms": float(np.percentile(p95series[1], 99)),
        "sfc3_p99_over_step_p95_ms": float(np.percentile(p95series[2], 99)),
        "sfc1_packet_p99_mean_ms": float(np.mean(p99series[0])),
        "sfc2_packet_p99_mean_ms": float(np.mean(p99series[1])),
        "sfc3_packet_p99_mean_ms": float(np.mean(p99series[2])),
        "overall_p95_ms": float(np.percentile(all_step_p95, 95)),
        "overall_p99_ms": float(np.percentile(all_step_p95, 99)),
        "resource_cost": res, "unused_cpu_mean": unused / max(1, len(actions)),
        "reconfig_cost": reconfig, "flapping_cost": flap,
        "sla_violation_events": sla_events,
        "violating_episode": int(sla_events > 0),
        "steps": len(actions),
    }
    return metrics, traffic

def aggregate(records):
    keys = [k for k,v in records[0].items() if isinstance(v, (int,float)) and k not in ("violating_episode","sla_violation_events","steps")]
    out = {k: round(float(np.mean([x[k] for x in records])), 4) for k in keys}
    out["sla_violation_events"] = int(sum(x["sla_violation_events"] for x in records))
    out["violating_episodes"] = int(sum(x["violating_episode"] for x in records))
    out["num_episodes"] = len(records)
    return out

def main():
    print("Device:", DEVICE, "| frozen bundle:", FROZEN)
    policies = {s: make_policy(s) for s in TRAIN_SEEDS}
    results = {"metadata": {"device": DEVICE, "workload_seeds":[9000,9049], "n_workloads":50,
                            "training_policy_seeds":TRAIN_SEEDS,"checkpoint_milestone":"500k",
                            "env_sha256":"3e31b50b6d1ae4c99a6e07e7ca8ec71e94b7b2ae53fe3985442794b2673565c3",
                            "metric_definition":"SFC P99 legacy = percentile99 of 100 per-step P95 estimates; packet P99 diagnostic separately reported as mean per-step P99."},
              "configs": {}, "per_episode": {}}
    controller = StandardDynamicThresholdController(q_high=.75,rho_high=.70,q_low=.45,rho_low=.35,cooldown_up=2,cooldown_down=4)
    t0 = time.time()
    for cfg, intervention in [("bv2_full",None),("bv2_no_scaleup_fw","no_scaleup_fw"),("bv2_no_scaleout_fw","no_scaleout_fw")]:
        recs = []
        for ps, pol in policies.items():
            for ws in DEV_SEEDS:
                met, _ = run_episode(ws, policy=pol, intervention=intervention)
                recs.append(dict(policy_seed=ps, workload_seed=ws, **met))
            print(cfg, "policy seed", ps, "done", flush=True)
        results["configs"][cfg] = aggregate(recs)
        results["per_episode"][cfg] = recs
        print("AGG", cfg, results["configs"][cfg], flush=True)
    heur_recs = []
    for ws in DEV_SEEDS:
        met, _ = run_episode(ws, heuristic=controller)
        heur_recs.append(dict(workload_seed=ws, **met))
    results["configs"]["dynamic_threshold"] = aggregate(heur_recs)
    results["per_episode"]["dynamic_threshold"] = heur_recs
    print("AGG dynamic_threshold", results["configs"]["dynamic_threshold"], flush=True)

    # Same workload trace, seed 9013, compare frozen policy seed 42 with Config 1.
    _, trace_bv2 = run_episode(9013, policy=policies[42], trace=True)
    _, trace_heur = run_episode(9013, heuristic=controller, trace=True)
    for row in trace_bv2: row["policy"] = "B-v2-500k-seed42"
    for row in trace_heur: row["policy"] = "Dynamic-Threshold-Config1"
    trace = trace_bv2 + trace_heur
    results["trace_metadata"] = {"workload_seed":9013,"training_seed_bv2":42,"episode_length":100,
        "burst_start":None,"burst_duration":None,
        "notes":"Paired exogenous workload generated with independent workload_rng. For charts: traffic and allocation are per step; sfc3_packet_p99_ms is the 99th percentile over the 500 Monte Carlo packet samples at that step."}
    REV.mkdir(parents=True, exist_ok=True)
    with open(REV/"vnf0_ablation_dev_500k_results.json","w",encoding="utf-8") as f:
        json.dump(results,f,indent=2)
    import csv
    with open(REV/"episode_trace_seed9013.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(trace[0].keys())); w.writeheader(); w.writerows(trace)
    # write trace-only JSON for convenience
    with open(REV/"episode_trace_seed9013.json","w",encoding="utf-8") as f:
        json.dump({"metadata":results["trace_metadata"],"trace":trace},f,indent=2)
    print("Saved",REV/"vnf0_ablation_dev_500k_results.json",flush=True)
    print("Saved",REV/"episode_trace_seed9013.csv",flush=True)
    print("ELAPSED_SECONDS",round(time.time()-t0,1),flush=True)

if __name__ == "__main__":
    main()
