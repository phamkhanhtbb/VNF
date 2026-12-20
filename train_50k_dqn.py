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


def train_50k():
    print("=" * 90)
    print("LARGE-SCALE DQN TRAINING: 50,000 TRANSITIONS WITH GPU SATURATION & DOMAIN RANDOMIZATION")
    print("=" * 90)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Hardware Target: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    torch.backends.cudnn.benchmark = True

    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 1. Parallel Envs: 8 Training Envs (with Domain Randomization) & 4 Validation Envs
    training_num = 8
    val_num = 4
    val_episodes = 20

    train_envs = DummyVectorEnv([
        (lambda idx=i: NFVEnv(seed=seed + idx * 100, domain_randomization=True))
        for i in range(training_num)
    ])
    val_envs = DummyVectorEnv([
        (lambda idx=i: NFVEnv(seed=3000 + idx * 100, domain_randomization=True))
        for i in range(val_num)
    ])

    dummy_env = NFVEnv()
    state_shape = dummy_env.obs_dim  # 71
    action_shape = dummy_env.action_dim  # 21

    # 2. Deeper Network architecture for Tensor Core saturation: [256, 256, 128]
    net = Net(
        state_shape=state_shape,
        action_shape=action_shape,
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

    # 3. High-Capacity Replay Buffer
    buffer_size = 50000
    batch_size = 256
    buf = VectorReplayBuffer(total_size=buffer_size, buffer_num=training_num)
    val_buf = VectorReplayBuffer(total_size=5000, buffer_num=val_num)

    train_collector = Collector(policy, train_envs, buf, exploration_noise=True)
    val_collector = Collector(policy, val_envs, val_buf, exploration_noise=False)

    # Pre-populate buffer
    print("\nPre-populating replay buffer with 1,000 exploratory transitions...")
    train_collector.collect(n_step=1000, random=True)

    # Training Loop parameters
    total_transitions = 50000
    checkpoint_interval = 5000
    collect_per_iter = 500  # Collect 500 transitions per iteration
    num_iters = total_transitions // collect_per_iter  # 100 iterations

    history = {
        "transitions": [],
        "val_reward_mean": [],
        "val_reward_std": [],
        "val_sla_rate": [],
        "td_loss": [],
        "q_mean": [],
        "q_noop": [],
        "action_dist": [],  # [noop%, scale_up%, scale_down%, scale_out%, scale_in%, migrate%]
        "learning_rate": [],
        "epsilon": [],
    }

    best_val_reward = -float("inf")
    best_checkpoint = None

    start_time = time.time()
    current_transitions = 0
    recent_losses = []

    print("\nStarting 50,000-transition optimization loop...")
    print("-" * 105)
    print(f"{'Transitions':<12} | {'Val Reward':<16} | {'SLA Viol (%)':<14} | {'TD Loss':<10} | {'Q(No-op)':<10} | {'Epsilon':<8} | {'Elapsed'}")
    print("-" * 105)

    for it in range(1, num_iters + 1):
        # 1. Dynamic Epsilon Schedule (Linear decay 1.0 -> 0.05 across 35,000 transitions)
        eps_progress = min(1.0, current_transitions / 35000.0)
        eps = max(0.05, 1.0 - eps_progress * 0.95)
        policy.set_eps(eps)

        # 2. Learning Rate Schedule (Cosine Annealing)
        lr_prog = current_transitions / float(total_transitions)
        curr_lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * lr_prog))
        for param_group in optim.param_groups:
            param_group["lr"] = curr_lr

        # 3. Collect 500 transitions
        train_res = train_collector.collect(n_step=collect_per_iter)
        current_transitions += collect_per_iter

        # 4. Update Network: batch_size=256, 125 gradient steps per 500 transitions (0.25 update ratio)
        for _ in range(125):
            train_batch = policy.update(sample_size=batch_size, buffer=buf)
            recent_losses.append(train_batch["loss"])

        # 5. Checkpoint & Evaluation every 5,000 transitions
        if current_transitions % checkpoint_interval == 0:
            ckpt_name = f"checkpoint_{current_transitions // 1000}k.pth"
            torch.save(policy.state_dict(), ckpt_name)

            # Evaluate on 20 independent validation episodes
            policy.set_eps(0.0)
            val_rewards = []
            val_violations = []
            action_counts = np.zeros(action_shape, dtype=int)
            total_actions = 0

            for v_seed in range(3000, 3000 + val_episodes):
                v_env = NFVEnv(seed=v_seed, domain_randomization=True)
                v_obs, _ = v_env.reset(seed=v_seed)
                ep_r = 0.0
                ep_viols = 0

                for step in range(v_env.episode_length):
                    b = Batch(obs=Batch(obs=v_obs["obs"][None, :], mask=v_obs["mask"][None, :]), info={})
                    with torch.no_grad():
                        res = policy(b)
                        act = int(res.act[0])

                    action_counts[act] += 1
                    total_actions += 1
                    v_obs, r, term, trunc, info = v_env.step(act)
                    ep_r += r
                    ep_viols += info["sla_violations"]
                    if term or trunc:
                        break

                val_rewards.append(ep_r)
                val_violations.append((ep_viols / (v_env.episode_length * v_env.num_sfcs)) * 100.0)

            mean_val_r = float(np.mean(val_rewards))
            std_val_r = float(np.std(val_rewards, ddof=1))
            mean_sla = float(np.mean(val_violations))
            mean_loss = float(np.mean(recent_losses)) if len(recent_losses) > 0 else 0.0
            recent_losses = []

            # Compute Q-values on canonical initial state
            test_env = NFVEnv(seed=42)
            c_obs, _ = test_env.reset(seed=42)
            with torch.no_grad():
                c_b = Batch(obs=Batch(obs=c_obs["obs"][None, :], mask=c_obs["mask"][None, :]), info={})
                logits, _ = net(c_b.obs.obs)
                q_masked = policy.compute_q_value(logits, c_b.obs.mask).cpu().numpy()[0]
                q_mean = float(np.mean(q_masked[c_obs["mask"] == 1]))
                q_noop = float(q_masked[0])

            # Action category breakdown
            noop_pct = float(action_counts[0] / total_actions * 100.0)
            scale_up_pct = float(np.sum(action_counts[1:5]) / total_actions * 100.0)
            scale_down_pct = float(np.sum(action_counts[5:9]) / total_actions * 100.0)
            scale_out_pct = float(np.sum(action_counts[9:13]) / total_actions * 100.0)
            scale_in_pct = float(np.sum(action_counts[13:17]) / total_actions * 100.0)
            migrate_pct = float(np.sum(action_counts[17:21]) / total_actions * 100.0)

            history["transitions"].append(current_transitions)
            history["val_reward_mean"].append(mean_val_r)
            history["val_reward_std"].append(std_val_r)
            history["val_sla_rate"].append(mean_sla)
            history["td_loss"].append(mean_loss)
            history["q_mean"].append(q_mean)
            history["q_noop"].append(q_noop)
            history["action_dist"].append({
                "noop": noop_pct,
                "scale_up": scale_up_pct,
                "scale_down": scale_down_pct,
                "scale_out": scale_out_pct,
                "scale_in": scale_in_pct,
                "migrate": migrate_pct,
            })
            history["learning_rate"].append(curr_lr)
            history["epsilon"].append(eps)

            elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - start_time))
            print(f"{current_transitions:<12} | {mean_val_r:>7.2f} ± {std_val_r:<5.2f} | {mean_sla:>5.2f}%         | {mean_loss:<10.3f} | {q_noop:<10.2f} | {eps:<8.3f} | {elapsed}")

            # Save best checkpoint
            if mean_val_r > best_val_reward:
                best_val_reward = mean_val_r
                best_checkpoint = ckpt_name
                torch.save(policy.state_dict(), "best_policy_50k.pth")
                print(f"      --> New Best Checkpoint at {current_transitions} transitions: {mean_val_r:.2f} (Saved to best_policy_50k.pth)")

    print("-" * 105)
    print(f"\nTraining Complete in {time.strftime('%H:%M:%S', time.gmtime(time.time() - start_time))}!")
    print(f"Selected Optimal Checkpoint: {best_checkpoint} with Validation Reward: {best_val_reward:.2f}")

    # Save detailed JSON metrics
    with open("training_50k_metrics.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("Saved training_50k_metrics.json")

    # Generate 4-panel Diagnostic Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # Panel 1: Validation Reward
    tx = history["transitions"]
    axes[0, 0].plot(tx, history["val_reward_mean"], "o-", color="#1f77b4", linewidth=2.5, label="Val Reward Mean")
    r_arr = np.array(history["val_reward_mean"])
    s_arr = np.array(history["val_reward_std"])
    axes[0, 0].fill_between(tx, r_arr - s_arr, r_arr + s_arr, color="#1f77b4", alpha=0.2)
    axes[0, 0].set_title("(a) Validation Cumulative Reward (20 Episodes)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Transitions", fontsize=10)
    axes[0, 0].set_ylabel("Reward", fontsize=10)
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)
    axes[0, 0].legend()

    # Panel 2: TD Loss and Q-values
    ax_loss = axes[0, 1]
    ax_q = ax_loss.twinx()
    l1 = ax_loss.plot(tx, history["td_loss"], "r--s", label="TD Loss", linewidth=1.8)
    l2 = ax_q.plot(tx, history["q_mean"], "g-^", label="Q Mean Valid", linewidth=1.8)
    l3 = ax_q.plot(tx, history["q_noop"], "m-d", label="Q No-op", linewidth=1.8)
    ax_loss.set_title("(b) TD Loss & Q-Value Stability", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Transitions", fontsize=10)
    ax_loss.set_ylabel("TD Loss", color="r", fontsize=10)
    ax_q.set_ylabel("Q-Value", color="g", fontsize=10)
    ax_loss.grid(True, linestyle="--", alpha=0.5)
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax_loss.legend(lines, labels, loc="upper right")

    # Panel 3: Action Distribution Breakdown
    dist = history["action_dist"]
    noop_line = [d["noop"] for d in dist]
    scale_out_line = [d["scale_out"] for d in dist]
    scale_up_line = [d["scale_up"] for d in dist]
    migrate_line = [d["migrate"] for d in dist]
    scale_in_line = [d["scale_in"] for d in dist]
    scale_down_line = [d["scale_down"] for d in dist]

    axes[1, 0].plot(tx, noop_line, "k-o", label="No-op %", linewidth=2)
    axes[1, 0].plot(tx, scale_out_line, "g-^", label="Scale-out %", linewidth=2)
    axes[1, 0].plot(tx, scale_up_line, "b-s", label="Scale-up %", linewidth=1.8)
    axes[1, 0].plot(tx, migrate_line, "m-d", label="Migrate %", linewidth=1.8)
    axes[1, 0].plot(tx, scale_in_line, "c--", label="Scale-in %", linewidth=1.5)
    axes[1, 0].plot(tx, scale_down_line, "y--", label="Scale-down %", linewidth=1.5)
    axes[1, 0].set_title("(c) Action Distribution Dynamics (Anti-Collapse)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Transitions", fontsize=10)
    axes[1, 0].set_ylabel("Percentage (%)", fontsize=10)
    axes[1, 0].set_ylim(-5, 105)
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)
    axes[1, 0].legend(loc="upper right", ncol=2, fontsize=9)

    # Panel 4: SLA Violation Rate
    axes[1, 1].plot(tx, history["val_sla_rate"], "r-o", linewidth=2, label="SLA Violation Rate (%)")
    axes[1, 1].set_title("(d) Validation SLA Violation Rate %", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Transitions", fontsize=10)
    axes[1, 1].set_ylabel("SLA Violation Rate (%)", fontsize=10)
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("training_50k_dashboard.png", dpi=300)
    plt.close()
    print("Generated 4-panel dashboard: training_50k_dashboard.png")


if __name__ == "__main__":
    train_50k()
