"""
compare_milestones_dev.py
So sánh hiệu năng giữa các mốc huấn luyện:
- 500k transitions (Frozen Baseline)
- 750k transitions
- 1,000,000 transitions
- Standard Dynamic Threshold Heuristic (Config 1)
trên 50 development workloads (seeds 9000..9049).
"""
import os
import json
import numpy as np
import torch
from tianshou.utils.net.common import Net
from tianshou.policy import DQNPolicy
from tianshou.data import Batch

from nfv_env import NFVEnv
from dynamic_heuristic_controller import StandardDynamicThresholdController
from train_continue_1m import evaluate_policy_on_workloads


def evaluate_heuristic_on_dev(dev_seeds):
    ctrl = StandardDynamicThresholdController(
        num_vnfs=4, num_sfcs=3,
        q_high=0.75, rho_high=0.70, q_low=0.45, rho_low=0.35,
        cooldown_up=2, cooldown_down=4
    )
    sfc_lats_all = [[] for _ in range(3)]
    all_lats_all = []
    res_all, unused_all, act_all, flap_all = [], [], [], []
    total_viols = 0

    for s in dev_seeds:
        env = NFVEnv(seed=s, domain_randomization=True)
        env.reset(seed=s)
        ctrl.reset()
        res_ep, unused_ep, act_ep, flap_ep = 0.0, 0.0, 0.0, 0.0
        sfc_lats = [[] for _ in range(3)]
        all_lats = []

        for step in range(env.episode_length):
            act = ctrl.select_action(env, current_step=step)
            obs, r, term, trunc, info = env.step(act)
            res_ep += info["c_resource"]
            unused_ep += info["unused_cpu_cores"]
            act_ep += info["c_action"]
            flap_ep += info["c_flapping"]
            total_viols += info["sla_violations"]

            for c in range(3):
                sfc_lats[c].append(info["sfc_e2e_latency"][c])
            all_lats.extend(info["sfc_e2e_latency"])

            if term or trunc:
                break

        res_all.append(res_ep)
        unused_all.append(unused_ep / float(env.episode_length))
        act_all.append(act_ep)
        flap_all.append(flap_ep)
        for c in range(3):
            sfc_lats_all[c].append(np.percentile(sfc_lats[c], 99))
        all_lats_all.append((np.percentile(all_lats, 95), np.percentile(all_lats, 99)))

    return {
        "sfc1_p99_mean": round(float(np.mean(sfc_lats_all[0])), 2),
        "sfc2_p99_mean": round(float(np.mean(sfc_lats_all[1])), 2),
        "sfc3_p99_mean": round(float(np.mean(sfc_lats_all[2])), 2),
        "overall_p95_mean": round(float(np.mean([x[0] for x in all_lats_all])), 2),
        "overall_p99_mean": round(float(np.mean([x[1] for x in all_lats_all])), 2),
        "res_cost_mean": round(float(np.mean(res_all)), 2),
        "unused_cpu_mean": round(float(np.mean(unused_all)), 2),
        "reconfig_cost_mean": round(float(np.mean(act_all)), 2),
        "flapping_cost_mean": round(float(np.mean(flap_all)), 2),
        "total_sla_violations": int(total_viols),
    }


def load_policy(ckpt_path, device="cuda"):
    dummy_env = NFVEnv()
    net = Net(
        state_shape=dummy_env.obs_dim,
        action_shape=dummy_env.action_dim,
        hidden_sizes=[256, 256, 128],
        device=device,
    ).to(device)
    policy = DQNPolicy(
        model=net,
        optim=torch.optim.Adam(net.parameters(), lr=1e-4),
        discount_factor=0.99,
        action_space=dummy_env.action_space,
    ).to(device)
    policy.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=False)
    return policy


def evaluate_all_milestones():
    dev_seeds = list(range(9000, 9050))
    seeds = [42, 123, 456, 789, 999]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Evaluating Standard Dynamic Threshold (Config 1)...")
    heur_metrics = evaluate_heuristic_on_dev(dev_seeds)

    results = {
        "Heuristic_Config1": heur_metrics,
        "500k": {},
        "750k": {},
        "1m": {},
    }

    milestone_files = {
        "500k": "ExpBv2_lr1.5_seed{seed}_500k.pth",
        "750k": "ExpBv2_lr1.5_seed{seed}_750k.pth",
        "1m": "ExpBv2_lr1.5_seed{seed}_1m.pth",
    }

    for m_name, fn_pat in milestone_files.items():
        print(f"\nEvaluating Milestone {m_name}...")
        seed_metrics = []
        for s in seeds:
            fpath = fn_pat.format(seed=s)
            if not os.path.exists(fpath):
                print(f"  Checkpoint {fpath} not found. Skipping...")
                continue
            pol = load_policy(fpath, device=device)
            m = evaluate_policy_on_workloads(pol, dev_seeds)
            seed_metrics.append(m)
            print(f"  Seed {s}: SFC3 P99: {m['sfc3_p99_mean']}ms | All P95: {m['overall_p95_mean']}ms | Cost: {m['res_cost_mean']}")

        if len(seed_metrics) > 0:
            avg_m = {
                k: round(float(np.mean([sm[k] for sm in seed_metrics])), 2)
                for k in seed_metrics[0].keys()
            }
            results[m_name] = {"per_seed": seed_metrics, "mean": avg_m}

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "milestones_comparison_dev_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved comparison to {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    evaluate_all_milestones()
