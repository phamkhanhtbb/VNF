import os
import json
import time
import math
import numpy as np
import torch
import matplotlib.pyplot as plt

from tianshou.env import DummyVectorEnv
from tianshou.utils.net.common import Net
from tianshou.policy import DQNPolicy
from tianshou.data import Collector, VectorReplayBuffer, Batch

from nfv_env import NFVEnv


def evaluate_checkpoint(policy, val_seeds: list, lambda_r: float = 1.0) -> dict:
    policy.set_eps(0.0)
    rewards, sla_rates, res_costs, unused_cpus = [], [], [], []

    for s in val_seeds:
        env = NFVEnv(
            seed=s,
            domain_randomization=True,
            enable_latency_reward=True,
            enable_safety_guard_scaledown=True,
            lambda_l=2.0,
            lambda_r=lambda_r,
        )
        obs, _ = env.reset(seed=s)
        ep_r, ep_v, ep_res, ep_unused = 0.0, 0, 0.0, 0.0

        for _ in range(env.episode_length):
            b = Batch(obs=Batch(obs=obs["obs"][None, :], mask=obs["mask"][None, :]), info={})
            with torch.no_grad():
                act = int(policy(b).act[0])

            obs, r, term, trunc, info = env.step(act)
            ep_r += r
            ep_v += info["sla_violations"]
            ep_res += info["c_resource"]
            ep_unused += info["unused_cpu_cores"]

            if term or trunc:
                break

        rewards.append(ep_r)
        sla_rates.append((ep_v / (env.episode_length * env.num_sfcs)) * 100.0)
        res_costs.append(ep_res)
        unused_cpus.append(ep_unused / float(env.episode_length))

    return {
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards, ddof=1)),
        "sla_rate_mean": float(np.mean(sla_rates)),
        "sla_rate_std": float(np.std(sla_rates, ddof=1)),
        "res_cost_mean": float(np.mean(res_costs)),
        "unused_cpu_mean": float(np.mean(unused_cpus)),
    }


def train_single_run_bv2(seed: int, lambda_r: float, device: str, val_seeds: list) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)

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

    lr_start = 3e-4
    lr_end = 3e-5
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

    buf = VectorReplayBuffer(total_size=50000, buffer_num=training_num)
    collector = Collector(policy, train_envs, buf, exploration_noise=True)
    collector.collect(n_step=1000, random=True)

    total_transitions = 50000
    collect_per_iter = 500
    num_iters = total_transitions // collect_per_iter
    eval_checkpoints = [10000, 20000, 35000, 50000]

    checkpoint_results = {}
    current_transitions = 0
    recent_losses = []

    for it in range(1, num_iters + 1):
        eps_prog = min(1.0, current_transitions / 35000.0)
        eps = max(0.05, 1.0 - eps_prog * 0.95)
        policy.set_eps(eps)

        lr_prog = current_transitions / float(total_transitions)
        curr_lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * lr_prog))
        for pg in optim.param_groups:
            pg["lr"] = curr_lr

        collector.collect(n_step=collect_per_iter)
        current_transitions += collect_per_iter

        for _ in range(125):
            t_batch = policy.update(sample_size=256, buffer=buf)
            recent_losses.append(t_batch["loss"])

        if current_transitions in eval_checkpoints:
            ckpt_path = f"ExpBv2_lr{lambda_r}_seed{seed}_{current_transitions // 1000}k.pth"
            torch.save(policy.state_dict(), ckpt_path)
            eval_metrics = evaluate_checkpoint(policy, val_seeds, lambda_r)
            eval_metrics["td_loss"] = float(np.mean(recent_losses)) if recent_losses else 0.0
            recent_losses = []
            checkpoint_results[str(current_transitions)] = eval_metrics
            print(f"[B-v2 lr={lambda_r} | Seed {seed}] Trans: {current_transitions:<5} | Reward: {eval_metrics['reward_mean']:>7.2f} | SLA Viol: {eval_metrics['sla_rate_mean']:>5.2f}% | Res Cost: {eval_metrics['res_cost_mean']:>6.1f} | Unused CPU: {eval_metrics['unused_cpu_mean']:.2f}c")

    return {
        "checkpoints": checkpoint_results,
        "final_policy_path": f"ExpBv2_lr{lambda_r}_seed{seed}_50k.pth",
    }


def run_sweep():
    print("=" * 105)
    print("SWEEPING RESOURCE WEIGHTS IN B-v2: lambda_r in [1.0, 1.5, 2.0]")
    print("=" * 105)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    val_seeds = list(range(3000, 3020))
    test_seeds = list(range(9000, 9050))
    dummy_env = NFVEnv()

    # We evaluate lambda_r = 1.0 (Exp B baseline already saved), 1.5, 2.0
    sweep_weights = [1.5, 2.0]
    seeds = [42, 123]

    trained_models = {}

    for lr in sweep_weights:
        trained_models[str(lr)] = {}
        for s in seeds:
            print(f"\n--- Training B-v2 with lambda_r={lr}, Seed={s} (50k Transitions) ---")
            t0 = time.time()
            res = train_single_run_bv2(s, lr, device, val_seeds)
            trained_models[str(lr)][str(s)] = res
            print(f"--> Finished in {time.time() - t0:.1f}s")

    # Evaluate all models on 50 stress episodes
    print("\n" + "=" * 90)
    print("RUNNING 50-EPISODE STRESS-TEST ACROSS ALL CONFIGURATIONS")
    print("=" * 90)

    sweep_results = {}

    # 1. Include B (lambda_r = 1.0) from Exp B
    expB_ckpts = ["ExpB_SafetyGuard_seed42_50k.pth", "ExpB_SafetyGuard_seed123_50k.pth"]
    b_slas, b_p95, b_p99, b_res, b_unused = [], [], [], [], []
    for ckpt in expB_ckpts:
        net = Net(dummy_env.obs_dim, dummy_env.action_dim, hidden_sizes=[256, 256, 128], device=device).to(device)
        policy = DQNPolicy(net, torch.optim.Adam(net.parameters()), action_space=dummy_env.action_space, is_double=True).to(device)
        policy.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=False)
        policy.eval()
        policy.set_eps(0.0)

        for ts in test_seeds:
            env = NFVEnv(seed=ts, domain_randomization=True, enable_latency_reward=True, enable_safety_guard_scaledown=True, lambda_l=2.0)
            obs, _ = env.reset(seed=ts)
            ep_v, ep_res, ep_unused, ep_lats = 0, 0.0, 0.0, []
            for _ in range(env.episode_length):
                b = Batch(obs=Batch(obs=obs["obs"][None, :], mask=obs["mask"][None, :]), info={})
                with torch.no_grad():
                    act = int(policy(b).act[0])
                obs, r, term, trunc, info = env.step(act)
                ep_v += info["sla_violations"]
                ep_res += info["c_resource"]
                ep_unused += info["unused_cpu_cores"]
                ep_lats.extend(info["sfc_e2e_latency"])
                if term or trunc:
                    break
            b_slas.append(ep_v / (env.episode_length * env.num_sfcs) * 100.0)
            b_p95.append(np.percentile(ep_lats, 95))
            b_p99.append(np.percentile(ep_lats, 99))
            b_res.append(ep_res)
            b_unused.append(ep_unused / float(env.episode_length))

    sweep_results["1.0"] = {
        "lambda_r": 1.0,
        "sla_rate_mean": float(np.mean(b_slas)),
        "sla_rate_std": float(np.std(b_slas, ddof=1)),
        "p95_lat": float(np.mean(b_p95)),
        "p99_lat": float(np.mean(b_p99)),
        "res_cost_mean": float(np.mean(b_res)),
        "unused_cpu_mean": float(np.mean(b_unused)),
    }

    # 2. Evaluate lambda_r = 1.5 and 2.0
    for lr in sweep_weights:
        slas, p95s, p99s, res_list, unused_list = [], [], [], [], []
        for s in seeds:
            ckpt = f"ExpBv2_lr{lr}_seed{s}_50k.pth"
            net = Net(dummy_env.obs_dim, dummy_env.action_dim, hidden_sizes=[256, 256, 128], device=device).to(device)
            policy = DQNPolicy(net, torch.optim.Adam(net.parameters()), action_space=dummy_env.action_space, is_double=True).to(device)
            policy.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=False)
            policy.eval()
            policy.set_eps(0.0)

            for ts in test_seeds:
                env = NFVEnv(seed=ts, domain_randomization=True, enable_latency_reward=True, enable_safety_guard_scaledown=True, lambda_l=2.0, lambda_r=lr)
                obs, _ = env.reset(seed=ts)
                ep_v, ep_res, ep_unused, ep_lats = 0, 0.0, 0.0, []
                for _ in range(env.episode_length):
                    b = Batch(obs=Batch(obs=obs["obs"][None, :], mask=obs["mask"][None, :]), info={})
                    with torch.no_grad():
                        act = int(policy(b).act[0])
                    obs, r, term, trunc, info = env.step(act)
                    ep_v += info["sla_violations"]
                    ep_res += info["c_resource"]
                    ep_unused += info["unused_cpu_cores"]
                    ep_lats.extend(info["sfc_e2e_latency"])
                    if term or trunc:
                        break
                slas.append(ep_v / (env.episode_length * env.num_sfcs) * 100.0)
                p95s.append(np.percentile(ep_lats, 95))
                p99s.append(np.percentile(ep_lats, 99))
                res_list.append(ep_res)
                unused_list.append(ep_unused / float(env.episode_length))

        sweep_results[str(lr)] = {
            "lambda_r": lr,
            "sla_rate_mean": float(np.mean(slas)),
            "sla_rate_std": float(np.std(slas, ddof=1)),
            "p95_lat": float(np.mean(p95s)),
            "p99_lat": float(np.mean(p99s)),
            "res_cost_mean": float(np.mean(res_list)),
            "unused_cpu_mean": float(np.mean(unused_list)),
        }

    with open("bv2_pareto_sweep_results.json", "w") as f:
        json.dump(sweep_results, f, indent=2)
    print("\nSaved bv2_pareto_sweep_results.json")

    # Plot Pareto Frontier
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Curve 1: Resource Cost vs P95 Latency
    res_points = [sweep_results[str(k)]["res_cost_mean"] for k in [1.0, 1.5, 2.0]]
    p95_points = [sweep_results[str(k)]["p95_lat"] for k in [1.0, 1.5, 2.0]]
    p99_points = [sweep_results[str(k)]["p99_lat"] for k in [1.0, 1.5, 2.0]]
    labels = ["B (lr=1.0)", "B-v2 (lr=1.5)", "B-v2 (lr=2.0)"]

    axes[0].plot(res_points, p95_points, "o-", color="#1f77b4", linewidth=2.5, markersize=8, label="P95 Latency")
    axes[0].plot(res_points, p99_points, "s--", color="#e74c3c", linewidth=2.5, markersize=8, label="P99 Latency")
    for i, txt in enumerate(labels):
        axes[0].annotate(f"{txt}\n(SLA={sweep_results[str([1.0, 1.5, 2.0][i])]['sla_rate_mean']:.2f}%)",
                         (res_points[i], p95_points[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    axes[0].axhline(40.0, color="darkred", linestyle=":", label="40ms SLA Ceiling")
    axes[0].set_xlabel("Resource Cost / ep (Lower is better)")
    axes[0].set_ylabel("Latency ms (Lower is better)")
    axes[0].set_title("Pareto Trade-off: Resource vs Tail Latency")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Curve 2: Unused CPU vs SLA Violation
    unused_points = [sweep_results[str(k)]["unused_cpu_mean"] for k in [1.0, 1.5, 2.0]]
    axes[1].bar(["B (lr=1.0)", "B-v2 (lr=1.5)", "B-v2 (lr=2.0)"], unused_points, color=["#3498db", "#2ecc71", "#e67e22"], alpha=0.85)
    axes[1].set_ylabel("Average Unused CPU Cores / Step")
    axes[1].set_title("Over-provisioned Capacity Comparison")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("bv2_pareto_frontier.png", dpi=300)
    plt.close()
    print("Saved bv2_pareto_frontier.png")

    print("\n" + "=" * 95)
    print("B-v2 PARETO SWEEP SUMMARY")
    print("=" * 95)
    for k in ["1.0", "1.5", "2.0"]:
        v = sweep_results[k]
        print(f"lambda_r = {v['lambda_r']:<3} | SLA Viol: {v['sla_rate_mean']:>5.2f}% | P95 Lat: {v['p95_lat']:>6.2f}ms | P99 Lat: {v['p99_lat']:>6.2f}ms | Res Cost: {v['res_cost_mean']:>6.1f} | Unused CPU: {v['unused_cpu_mean']:.2f}c")
    print("=" * 95)


if __name__ == "__main__":
    run_sweep()
