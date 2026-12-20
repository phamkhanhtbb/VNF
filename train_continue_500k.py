"""
train_continue_500k.py
Huấn luyện tiếp 5 policies B-v2 từ 50k lên 500k transitions.
Lưu checkpoints tại các mốc: 50k (đã có), 200k, 500k.
So sánh 3 mốc trên 50 development workloads (seeds 9000..9049).
"""
import os
import sys
import json
import time
import math
import argparse
import numpy as np
import torch

from tianshou.env import DummyVectorEnv
from tianshou.utils.net.common import Net
from tianshou.policy import DQNPolicy
from tianshou.data import Collector, VectorReplayBuffer, Batch

from nfv_env import NFVEnv


def evaluate_policy_on_workloads(policy, eval_seeds, lambda_r=1.5):
    policy.eval()
    policy.set_eps(0.0)
    
    sfc3_p99_list = []
    overall_p95_list = []
    overall_p99_list = []
    res_cost_list = []
    unused_cpu_list = []
    sla_violations_total = 0

    for s in eval_seeds:
        env = NFVEnv(
            seed=s,
            domain_randomization=True,
            enable_latency_reward=True,
            enable_safety_guard_scaledown=True,
            lambda_l=2.0,
            lambda_r=lambda_r,
        )
        obs, _ = env.reset(seed=s)
        res_ep, unused_ep = 0.0, 0.0
        sfc3_lats, all_lats = [], []

        for _ in range(env.episode_length):
            b = Batch(obs=Batch(obs=obs["obs"][None, :], mask=obs["mask"][None, :]), info={})
            with torch.no_grad():
                act = int(policy(b).act[0])

            obs, r, term, trunc, info = env.step(act)
            res_ep += info["c_resource"]
            unused_ep += info["unused_cpu_cores"]
            sla_violations_total += info["sla_violations"]

            sfc3_lats.append(info["sfc_e2e_latency"][2])
            all_lats.extend(info["sfc_e2e_latency"])

            if term or trunc:
                break

        sfc3_p99_list.append(np.percentile(sfc3_lats, 99))
        overall_p95_list.append(np.percentile(all_lats, 95))
        overall_p99_list.append(np.percentile(all_lats, 99))
        res_cost_list.append(res_ep)
        unused_cpu_list.append(unused_ep / float(env.episode_length))

    return {
        "sfc3_p99_mean": round(float(np.mean(sfc3_p99_list)), 2),
        "overall_p95_mean": round(float(np.mean(overall_p95_list)), 2),
        "overall_p99_mean": round(float(np.mean(overall_p99_list)), 2),
        "res_cost_mean": round(float(np.mean(res_cost_list)), 2),
        "unused_cpu_mean": round(float(np.mean(unused_cpu_list)), 2),
        "total_sla_violations": int(sla_violations_total),
    }


def train_single_seed_to_500k(seed, lambda_r=1.5, device="cuda"):
    start_ckpt = f"ExpBv2_lr{lambda_r}_seed{seed}_50k.pth"
    ckpt_200k = f"ExpBv2_lr{lambda_r}_seed{seed}_200k.pth"
    ckpt_500k = f"ExpBv2_lr{lambda_r}_seed{seed}_500k.pth"

    training_num = 8
    train_envs = DummyVectorEnv([
        (lambda idx=i: NFVEnv(
            seed=seed + idx * 100,
            domain_randomization=True,
            enable_latency_reward=True,
            enable_safety_guard_scaledown=True,
            lambda_l=2.0,
            lambda_r=lambda_r,
        ))
        for i in range(training_num)
    ])

    dummy_env = NFVEnv(
        enable_latency_reward=True,
        enable_safety_guard_scaledown=True,
        lambda_l=2.0,
        lambda_r=lambda_r,
    )

    net = Net(
        state_shape=dummy_env.obs_dim,
        action_shape=dummy_env.action_dim,
        hidden_sizes=[256, 256, 128],
        device=device,
    ).to(device)

    # Resume optimizer with refined lr
    lr_start = 1e-4
    lr_end = 1e-5
    optim = torch.optim.Adam(net.parameters(), lr=lr_start)

    policy = DQNPolicy(
        model=net,
        optim=optim,
        discount_factor=0.99,
        estimation_step=3,
        target_update_freq=500,
        action_space=dummy_env.action_space,
        clip_loss_grad=True,
        is_double=True,
    ).to(device)

    # Load 50k weights
    policy.load_state_dict(torch.load(start_ckpt, map_location=device, weights_only=True), strict=False)
    print(f"\n[Seed {seed}] Loaded initial weights from {start_ckpt}")

    buf = VectorReplayBuffer(total_size=100000, buffer_num=training_num)
    collector = Collector(policy, train_envs, buf, exploration_noise=True)
    collector.collect(n_step=2000, random=False)

    start_trans = 50000
    target_trans = 500000
    collect_per_iter = 500
    total_additional_trans = target_trans - start_trans
    num_iters = total_additional_trans // collect_per_iter

    current_trans = start_trans
    t0 = time.time()

    for it in range(1, num_iters + 1):
        # Fine exploration: decay epsilon from 0.05 to 0.01
        prog = (current_trans - start_trans) / float(total_additional_trans)
        eps = max(0.01, 0.05 - prog * 0.04)
        policy.set_eps(eps)

        curr_lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * prog))
        for pg in optim.param_groups:
            pg["lr"] = curr_lr

        collector.collect(n_step=collect_per_iter)
        current_trans += collect_per_iter

        for _ in range(125):
            policy.update(sample_size=256, buffer=buf)

        if current_trans == 200000:
            torch.save(policy.state_dict(), ckpt_200k)
            print(f"[Seed {seed}] Reached 200k transitions. Saved {ckpt_200k} (Elapsed: {time.time()-t0:.1f}s)")

        if current_trans == 500000:
            torch.save(policy.state_dict(), ckpt_500k)
            print(f"[Seed {seed}] Reached 500k transitions. Saved {ckpt_500k} (Elapsed: {time.time()-t0:.1f}s)")

    return ckpt_200k, ckpt_500k


def compare_three_milestones(seeds=[42, 123, 456, 789, 999], lambda_r=1.5, device="cuda"):
    dev_seeds = list(range(9000, 9050))  # 50 development workloads
    dummy_env = NFVEnv()
    
    milestones = ["50k", "200k", "500k"]
    comparison = {m: {} for m in milestones}

    print("\n" + "=" * 95)
    print("EVALUATING 3 MILESTONES (50k vs 200k vs 500k) ON 50 DEVELOPMENT WORKLOADS")
    print("=" * 95)

    for m in milestones:
        m_sfc3_p99 = []
        m_all_p95 = []
        m_all_p99 = []
        m_res = []
        m_unused = []
        m_viols = []

        for s in seeds:
            ckpt_path = f"ExpBv2_lr{lambda_r}_seed{s}_{m}.pth"
            if not os.path.exists(ckpt_path):
                print(f"Warning: {ckpt_path} not found.")
                continue

            net = Net(dummy_env.obs_dim, dummy_env.action_dim, hidden_sizes=[256, 256, 128], device=device).to(device)
            pol = DQNPolicy(net, torch.optim.Adam(net.parameters()), action_space=dummy_env.action_space, is_double=True).to(device)
            pol.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=False)

            metrics = evaluate_policy_on_workloads(pol, dev_seeds, lambda_r=lambda_r)
            m_sfc3_p99.append(metrics["sfc3_p99_mean"])
            m_all_p95.append(metrics["overall_p95_mean"])
            m_all_p99.append(metrics["overall_p99_mean"])
            m_res.append(metrics["res_cost_mean"])
            m_unused.append(metrics["unused_cpu_mean"])
            m_viols.append(metrics["total_sla_violations"])

        comparison[m] = {
            "sfc3_p99_mean": round(float(np.mean(m_sfc3_p99)), 2),
            "overall_p95_mean": round(float(np.mean(m_all_p95)), 2),
            "overall_p99_mean": round(float(np.mean(m_all_p99)), 2),
            "res_cost_mean": round(float(np.mean(m_res)), 2),
            "unused_cpu_mean": round(float(np.mean(m_unused)), 2),
            "total_sla_violations_across_5pols": int(np.sum(m_viols)),
        }

    with open("milestones_comparison_dev_workloads.json", "w") as f:
        json.dump(comparison, f, indent=2)

    print("\n--- Summary of 3 Milestones on 50 Development Workloads ---")
    print(json.dumps(comparison, indent=2))
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None, help="Specific seed to train")
    parser.add_argument("--evaluate_only", action="store_true", help="Only run comparison")
    args = parser.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [42, 123, 456, 789, 999]

    if not args.evaluate_only:
        target_seeds = [args.seed] if args.seed is not None else seeds
        for s in target_seeds:
            train_single_seed_to_500k(s, lambda_r=1.5, device=dev)

    compare_three_milestones(seeds=seeds, lambda_r=1.5, device=dev)
