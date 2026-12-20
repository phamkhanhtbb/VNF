"""
train_continue_1m.py
Tiếp tục huấn luyện 5 seeds B-v2 (42, 123, 456, 789, 999) từ 500k lên 1,000,000 transitions.
Lưu checkpoints tại các mốc: 500k (đã có), 750k và 1M.

LƯU Ý PHƯƠNG PHÁP LUẬN (METHODOLOGICAL DISCLOSURE):
Checkpoint 500k chỉ lưu trữ trọng số Q-network và Target network (OrderedDict 16 tensors),
không bao gồm optimizer state, replay buffer, global step và RNG state.
Do đó, quá trình huấn luyện từ 500k lên 1M là một thực nghiệm FINE-TUNING từ checkpoint đã hội tụ,
với replay buffer khởi tạo làm ấm (warm-up 2000 steps) và learning rate/epsilon thấp (lr 2e-5 -> 5e-6, eps 0.02 -> 0.005),
không phải là một trajectory huấn luyện liên tục nguyên khối.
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
from dynamic_heuristic_controller import StandardDynamicThresholdController


def evaluate_policy_on_workloads(policy, eval_seeds, lambda_r=1.5):
    policy.eval()
    policy.set_eps(0.0)
    
    sfc1_p99_list = []
    sfc2_p99_list = []
    sfc3_p99_list = []
    overall_p95_list = []
    overall_p99_list = []
    res_cost_list = []
    unused_cpu_list = []
    act_cost_list = []
    flap_cost_list = []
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
        res_ep, unused_ep, act_ep, flap_ep = 0.0, 0.0, 0.0, 0.0
        sfc_lats = [[] for _ in range(3)]
        all_lats = []

        for _ in range(env.episode_length):
            b = Batch(obs=Batch(obs=obs["obs"][None, :], mask=obs["mask"][None, :]), info={})
            with torch.no_grad():
                act = int(policy(b).act[0])

            obs, r, term, trunc, info = env.step(act)
            res_ep += info["c_resource"]
            unused_ep += info["unused_cpu_cores"]
            act_ep += info["c_action"]
            flap_ep += info["c_flapping"]
            sla_violations_total += info["sla_violations"]

            for c in range(3):
                sfc_lats[c].append(info["sfc_e2e_latency"][c])
            all_lats.extend(info["sfc_e2e_latency"])

            if term or trunc:
                break

        sfc1_p99_list.append(np.percentile(sfc_lats[0], 99))
        sfc2_p99_list.append(np.percentile(sfc_lats[1], 99))
        sfc3_p99_list.append(np.percentile(sfc_lats[2], 99))
        overall_p95_list.append(np.percentile(all_lats, 95))
        overall_p99_list.append(np.percentile(all_lats, 99))
        res_cost_list.append(res_ep)
        unused_cpu_list.append(unused_ep / float(env.episode_length))
        act_cost_list.append(act_ep)
        flap_cost_list.append(flap_ep)

    return {
        "sfc1_p99_mean": round(float(np.mean(sfc1_p99_list)), 2),
        "sfc2_p99_mean": round(float(np.mean(sfc2_p99_list)), 2),
        "sfc3_p99_mean": round(float(np.mean(sfc3_p99_list)), 2),
        "overall_p95_mean": round(float(np.mean(overall_p95_list)), 2),
        "overall_p99_mean": round(float(np.mean(overall_p99_list)), 2),
        "res_cost_mean": round(float(np.mean(res_cost_list)), 2),
        "unused_cpu_mean": round(float(np.mean(unused_cpu_list)), 2),
        "reconfig_cost_mean": round(float(np.mean(act_cost_list)), 2),
        "flapping_cost_mean": round(float(np.mean(flap_cost_list)), 2),
        "total_sla_violations": int(sla_violations_total),
    }


def train_single_seed_to_1m(seed, lambda_r=1.5, device="cuda"):
    start_ckpt = f"ExpBv2_lr{lambda_r}_seed{seed}_500k.pth"
    ckpt_750k = f"ExpBv2_lr{lambda_r}_seed{seed}_750k.pth"
    ckpt_1m = f"ExpBv2_lr{lambda_r}_seed{seed}_1m.pth"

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

    # Fine-tuning learning rate schedule
    lr_start = 2e-5
    lr_end = 5e-6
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

    # Load 500k checkpoint weights
    policy.load_state_dict(torch.load(start_ckpt, map_location=device, weights_only=True), strict=False)
    print(f"\n[Seed {seed}] Loaded weights from {start_ckpt}")

    buf = VectorReplayBuffer(total_size=100000, buffer_num=training_num)
    collector = Collector(policy, train_envs, buf, exploration_noise=True)
    # Warmup buffer with current policy
    collector.collect(n_step=2000, random=False)

    start_trans = 500000
    target_trans = 1000000
    collect_per_iter = 500
    total_additional_trans = target_trans - start_trans  # 500,000 steps
    num_iters = total_additional_trans // collect_per_iter

    current_trans = start_trans
    t0 = time.time()

    for it in range(1, num_iters + 1):
        # Fine exploration: decay epsilon from 0.02 to 0.005
        prog = (current_trans - start_trans) / float(total_additional_trans)
        eps = max(0.005, 0.02 - prog * 0.015)
        policy.set_eps(eps)

        curr_lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * prog))
        for pg in optim.param_groups:
            pg["lr"] = curr_lr

        collector.collect(n_step=collect_per_iter)
        current_trans += collect_per_iter

        for _ in range(125):
            policy.update(sample_size=256, buffer=buf)

        if current_trans == 750000:
            torch.save(policy.state_dict(), ckpt_750k)
            print(f"[Seed {seed}] Reached 750k transitions. Saved {ckpt_750k} (Elapsed: {time.time()-t0:.1f}s)")

        if current_trans == 1000000:
            torch.save(policy.state_dict(), ckpt_1m)
            print(f"[Seed {seed}] Reached 1M transitions. Saved {ckpt_1m} (Elapsed: {time.time()-t0:.1f}s)")

    return ckpt_750k, ckpt_1m


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None, help="Train specific seed")
    parser.add_argument("--all_seeds", action="store_true", help="Train all 5 seeds sequentially")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using compute device: {device}")

    if args.seed is not None:
        train_single_seed_to_1m(args.seed, device=device)
    elif args.all_seeds:
        for s in [42, 123, 456, 789, 999]:
            train_single_seed_to_1m(s, device=device)
    else:
        print("Specify --seed <ID> or --all_seeds")
