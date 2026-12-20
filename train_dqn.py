import os
import json
import argparse
from typing import Optional, Dict, Any, List
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from tianshou.env import DummyVectorEnv
from tianshou.utils.net.common import Net
from tianshou.policy import DQNPolicy
from tianshou.data import Collector, VectorReplayBuffer, Batch
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils import TensorboardLogger

from nfv_env import NFVEnv


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DQN Agent for Shared-VNF Scaling & Migration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-hosts", type=int, default=3)
    parser.add_argument("--num-vnfs", type=int, default=4)
    parser.add_argument("--num-sfcs", type=int, default=3)
    parser.add_argument("--episode-length", type=int, default=100)

    # Training hyperparams
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--target-update-freq", type=int, default=320)
    parser.add_argument("--epoch", type=int, default=10)
    parser.add_argument("--step-per-epoch", type=int, default=1000)
    parser.add_argument("--step-per-collect", type=int, default=16)
    parser.add_argument("--update-per-step", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--training-num", type=int, default=4)
    parser.add_argument("--test-num", type=int, default=2)
    parser.add_argument("--buffer-size", type=int, default=20000)
    parser.add_argument("--eps-train", type=float, default=0.15)
    parser.add_argument("--eps-test", type=float, default=0.0)
    parser.add_argument("--logdir", type=str, default="runs/dqn_shared_vnf")
    parser.add_argument("--save-path", type=str, default="best_policy.pth")
    parser.add_argument("--results-json", type=str, default="benchmark_results.json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def make_env(args: argparse.Namespace, seed: Optional[int] = None) -> NFVEnv:
    return NFVEnv(
        num_hosts=args.num_hosts,
        num_vnfs=args.num_vnfs,
        num_sfcs=args.num_sfcs,
        episode_length=args.episode_length,
        seed=seed,
    )


class HeuristicController:
    """Stateful heuristic controller managing cooldown/hysteresis windows."""
    def __init__(self, num_vnfs: int):
        self.num_vnfs = num_vnfs
        self.last_action_step = np.full(num_vnfs, -10, dtype=np.int32)

    def reset(self):
        self.last_action_step = np.full(self.num_vnfs, -10, dtype=np.int32)

    def select_action(self, env: NFVEnv, obs: dict, policy_type: str, current_step: int) -> int:
        mask = obs["mask"]
        num_vnfs = self.num_vnfs
        obs_vec = obs["obs"]

        if policy_type == "noop":
            return 0

        if policy_type == "random":
            valid = np.where(mask == 1)[0]
            return int(np.random.choice(valid))

        # Extract normalized utilizations rho from VNF features (indices 0, 6, 12, 18)
        rho = np.array([obs_vec[v * 6] * 3.0 for v in range(num_vnfs)], dtype=np.float32)

        # Extract SLA ratios from SFC features (indices 28, 33, 38)
        sla_ratios = np.array([obs_vec[24 + c * 5 + 4] for c in range(env.num_sfcs)], dtype=np.float32)

        if policy_type == "threshold":
            # Standard Industrial Threshold Autoscaler (HPA with SLA-safe guard)
            # 1. Scale-up/out if utilization exceeds 70%
            for v in range(num_vnfs):
                if rho[v] > 0.70 and (current_step - self.last_action_step[v] >= 3):
                    act_out = 1 + 2 * num_vnfs + v
                    if mask[act_out] == 1:
                        self.last_action_step[v] = current_step
                        return act_out
                    act_up = 1 + v
                    if mask[act_up] == 1:
                        self.last_action_step[v] = current_step
                        return act_up

            # 2. Scale-down/in only if:
            #    a) utilization is low (rho < 0.25)
            #    b) cooldown period (>= 6 steps) satisfied
            #    c) Safe guard: NO SFC is currently near SLA violation (all SLA ratios < 0.85)
            if np.all(sla_ratios < 0.85):
                for v in range(num_vnfs):
                    if rho[v] < 0.25 and (current_step - self.last_action_step[v] >= 6):
                        act_in = 1 + 3 * num_vnfs + v
                        if mask[act_in] == 1:
                            self.last_action_step[v] = current_step
                            return act_in
                        act_down = 1 + num_vnfs + v
                        if mask[act_down] == 1:
                            self.last_action_step[v] = current_step
                            return act_down
            return 0

        if policy_type == "shared_impact":
            # Shared-VNF Impact Heuristic:
            # Strictly reads Criticality scores from Relations features in obs_vec (indices 67..70)
            # Criticality already combines: sum_c R_{i,c} * max(0, SLA_ratio - 0.8) * priority
            criticalities = obs_vec[67:71]

            # Intervene on the VNF causing the highest composite SLA risk
            ranked_vnfs = np.argsort(-criticalities)
            for v in ranked_vnfs:
                if criticalities[v] > 0.05 and (current_step - self.last_action_step[v] >= 2):
                    # Prefer Scale-out to parallelize shared requests
                    act_out = 1 + 2 * num_vnfs + v
                    if mask[act_out] == 1:
                        self.last_action_step[v] = current_step
                        return act_out
                    # Fallback to Scale-up
                    act_up = 1 + v
                    if mask[act_up] == 1:
                        self.last_action_step[v] = current_step
                        return act_up

            # Harvest idle capacity during cooldown only when SLA is fully safe
            if np.all(sla_ratios < 0.80):
                under_vnfs = np.argsort(rho)
                for v in under_vnfs:
                    if rho[v] < 0.25 and (current_step - self.last_action_step[v] >= 6):
                        act_in = 1 + 3 * num_vnfs + v
                        if mask[act_in] == 1:
                            self.last_action_step[v] = current_step
                            return act_in
                        act_down = 1 + num_vnfs + v
                        if mask[act_down] == 1:
                            self.last_action_step[v] = current_step
                            return act_down
            return 0

        raise ValueError(f"Unknown policy type: {policy_type}")


def evaluate_policy(env: NFVEnv, policy_type: str, dqn_policy: DQNPolicy = None, episodes: int = 15, seed_start: int = 4000) -> Dict[str, Any]:
    controller = HeuristicController(env.num_vnfs)
    ep_rewards = []
    ep_violations = []
    ep_res_costs = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_start + ep)
        controller.reset()
        ep_r = 0.0
        ep_v = 0
        ep_cost = 0.0

        for step in range(env.episode_length):
            if policy_type == "dqn":
                b = Batch(obs=Batch(obs=obs["obs"][None, :], mask=obs["mask"][None, :]), info={})
                act = int(dqn_policy(b).act[0])
            else:
                act = controller.select_action(env, obs, policy_type, step)

            obs, reward, terminated, truncated, info = env.step(act)
            ep_r += reward
            ep_v += info["sla_violations"]
            ep_cost += info["resource_cost"]
            if terminated or truncated:
                break

        ep_rewards.append(ep_r)
        ep_violations.append((ep_v / (env.episode_length * env.num_sfcs)) * 100.0)
        ep_res_costs.append(ep_cost / env.episode_length)

    return {
        "mean_reward": float(np.mean(ep_rewards)),
        "std_reward": float(np.std(ep_rewards)),
        "sla_violation_rate": float(np.mean(ep_violations)),
        "std_sla_violation": float(np.std(ep_violations)),
        "mean_resource_cost": float(np.mean(ep_res_costs)),
        "std_resource_cost": float(np.std(ep_res_costs)),
        "episodes_detail": [
            {"ep": int(i + 1), "reward": round(float(ep_rewards[i]), 2), "sla_rate": round(float(ep_violations[i]), 2), "res_cost": round(float(ep_res_costs[i]), 2)}
            for i in range(episodes)
        ]
    }


def main():
    args = get_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 78)
    print("NFV Shared-VNF Scaling & Migration with DQN")
    print(f"Device: {args.device} | Base Seed: {args.seed} | Action Space: {1 + 5 * args.num_vnfs}")
    print("=" * 78)

    # 1. Vectorized Environments
    # Training envs (seeds 42..342) and Independent Validation envs (seeds 3000..3100)
    train_envs = DummyVectorEnv([
        (lambda idx=i: make_env(args, seed=args.seed + idx * 100))
        for i in range(args.training_num)
    ])
    test_envs = DummyVectorEnv([
        (lambda idx=i: make_env(args, seed=3000 + idx * 100))
        for i in range(args.test_num)
    ])

    state_shape = train_envs.observation_space[0]["obs"].shape[0]
    action_shape = train_envs.action_space[0].n

    # 2. MLP Q-Network & DQN Policy
    net = Net(
        state_shape=state_shape,
        action_shape=action_shape,
        hidden_sizes=[128, 128],
        device=args.device,
    ).to(args.device)

    optim = torch.optim.Adam(net.parameters(), lr=args.lr)
    policy = DQNPolicy(
        model=net,
        optim=optim,
        discount_factor=args.gamma,
        estimation_step=args.n_step,
        target_update_freq=args.target_update_freq,
        action_space=train_envs.action_space[0],
        clip_loss_grad=True,
        is_double=True,
    ).to(args.device)

    # 3. Experience Replay Buffers & Collectors
    # Allocate dedicated buffer for test_collector to prevent Windows unallocated memory corruption
    buf = VectorReplayBuffer(
        total_size=args.buffer_size,
        buffer_num=args.training_num,
    )
    test_buf = VectorReplayBuffer(
        total_size=2000,
        buffer_num=args.test_num,
    )

    train_collector = Collector(policy, train_envs, buf, exploration_noise=True)
    test_collector = Collector(policy, test_envs, test_buf, exploration_noise=False)

    train_collector.collect(n_step=args.batch_size * 5)

    # 4. Logger & Trainer
    writer = SummaryWriter(args.logdir)
    logger = TensorboardLogger(writer)

    def train_fn(epoch, env_step):
        eps = max(0.05, 1.0 - (epoch / max(1, args.epoch)) * 0.95)
        policy.set_eps(eps)

    def test_fn(epoch, env_step):
        policy.set_eps(args.eps_test)

    def save_best_fn(pol):
        torch.save(pol.state_dict(), args.save_path)
        print(f"--> Saved best model checkpoint to {args.save_path}")

    trainer = OffpolicyTrainer(
        policy=policy,
        train_collector=train_collector,
        test_collector=test_collector,
        max_epoch=args.epoch,
        step_per_epoch=args.step_per_epoch,
        step_per_collect=args.step_per_collect,
        episode_per_test=args.test_num * 2,
        batch_size=args.batch_size,
        update_per_step=args.update_per_step,
        train_fn=train_fn,
        test_fn=test_fn,
        save_best_fn=save_best_fn,
        logger=logger,
    )

    print("\nStarting Training Pipeline on GPU/CUDA...")
    result = trainer.run()
    print("\nTraining completed successfully!")
    print(f"Best Test Reward: {result['best_reward']:.2f}")

    # 5. Benchmark Evaluation against All Baselines on identical seeds
    if os.path.exists(args.save_path):
        policy.load_state_dict(torch.load(args.save_path, map_location=args.device, weights_only=True), strict=False)
        policy.set_eps(0.0)
        print(f"--> Loaded best model checkpoint from {args.save_path} for evaluation.")

    test_episodes = 15
    seed_start = 4000
    print("\n" + "=" * 78)
    print(f"BENCHMARK EVALUATION (Evaluated on {test_episodes} Independent Test Episodes, Seed {seed_start}..{seed_start + test_episodes - 1})")
    print("=" * 78)

    eval_env = make_env(args, seed=seed_start)
    results = {}
    policies = [
        ("dqn", "DQN (Trained Agent)"),
        ("shared_impact", "Shared-Impact Heuristic"),
        ("threshold", "Threshold Scaling"),
        ("random", "Random Action"),
        ("noop", "No-op Baseline"),
    ]

    for key, name in policies:
        print(f"Evaluating {name}...")
        metrics = evaluate_policy(
            eval_env,
            policy_type=key,
            dqn_policy=policy if key == "dqn" else None,
            episodes=test_episodes,
            seed_start=seed_start,
        )
        results[key] = {
            "name": name,
            "mean_reward": metrics["mean_reward"],
            "std_reward": metrics["std_reward"],
            "sla_violation_rate": metrics["sla_violation_rate"],
            "std_sla_violation": metrics["std_sla_violation"],
            "mean_resource_cost": metrics["mean_resource_cost"],
            "std_resource_cost": metrics["std_resource_cost"],
            "episodes": metrics["episodes_detail"],
        }

    # Save complete verifiable results into JSON
    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n--> Benchmark results saved to {args.results_json}")

    # Print publication-style comparison table
    print("\n" + "=" * 78)
    print(f"{'Strategy':<25} | {'Avg Reward':<14} | {'SLA Violation Rate':<20} | {'Resource Cost':<15}")
    print("-" * 78)
    for key, data in results.items():
        print(f"{data['name']:<25} | {data['mean_reward']:<8.2f} ± {data['std_reward']:<5.1f} | {data['sla_violation_rate']:<5.1f}% ± {data['std_sla_violation']:<4.1f}%  | {data['mean_resource_cost']:<5.2f} ± {data['std_resource_cost']:<4.2f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
