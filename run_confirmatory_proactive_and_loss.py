"""
run_confirmatory_proactive_and_loss.py
Thực nghiệm kiểm định bổ sung trên bộ mô hình đóng băng B-v2 (500k):
1. Đối đầu trực tiếp B-v2 (500k, 5 seeds) vs:
   - Standard Dynamic Threshold Heuristic (Config 1)
   - Proactive Dynamic Threshold Heuristic (Config 2 - mức chi phí tương đương ~253-256)
   trên 100 pristine unseen workloads (seeds 30000..30099), kèm Paired Hierarchical Bootstrap (B=10,000)
   và hiệu chỉnh Holm-Bonferroni (cummax).
2. Thu thập đầy đủ tỷ lệ mất gói (P_loss), chi phí tái cấu hình, flapping, phân bố hành động (kể cả migration).
3. Chạy ablation tại pha suy luận cho các thành phần tại mốc 500k trên dev workloads (9000..9049):
   - Tắt H6 Safety Guard (enable_safety_guard_scaledown=False)
   - Tắt Migration (mask actions 17..20)
4. Chẩn đoán phân bố hành động & cơ chế suy giảm tại checkpoint 1M so với 500k trên dev workloads (9000..9049),
   và đối chiếu Config 1 / Config 2 / B-v2 dưới OOD 3x stress (seed 9013).
"""
import json
import time
from pathlib import Path
import numpy as np
import torch

from tianshou.utils.net.common import Net
from tianshou.policy import DQNPolicy
from tianshou.data import Batch

import sys
ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "frozen_experiment_bundle"
REV = ROOT / "research_revision_20261025"
sys.path.insert(0, str(FROZEN))
sys.path.insert(0, str(REV))

from nfv_env import NFVEnv
from nfv_env_stress import NFVEnv as StressNFVEnv
from dynamic_heuristic_controller import StandardDynamicThresholdController


TRAINING_SEEDS = [42, 123, 456, 789, 999]
CONF_SEEDS = list(range(30000, 30100))
DEV_SEEDS = list(range(9000, 9050))


def load_policy(ckpt_path: Path, device: str = "cpu") -> DQNPolicy:
    dummy = NFVEnv()
    net = Net(dummy.obs_dim, dummy.action_dim, hidden_sizes=[256, 256, 128], device=device).to(device)
    pol = DQNPolicy(
        net,
        torch.optim.Adam(net.parameters()),
        action_space=dummy.action_space,
        is_double=True,
    ).to(device)
    pol.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=False)
    pol.eval()
    pol.set_eps(0.0)
    return pol


def run_single_episode(
    wl_seed: int,
    policy: DQNPolicy = None,
    heuristic: StandardDynamicThresholdController = None,
    enable_safety_guard: bool = True,
    mask_migration: bool = False,
    traffic_scale: float = 1.0,
) -> dict:
    env_cls = StressNFVEnv if traffic_scale != 1.0 else NFVEnv
    if policy is not None:
        env = env_cls(
            seed=wl_seed,
            domain_randomization=True,
            enable_latency_reward=True,
            enable_safety_guard_scaledown=enable_safety_guard,
            lambda_l=2.0,
            lambda_r=1.5,
        )
    else:
        env = env_cls(seed=wl_seed, domain_randomization=True)

    if traffic_scale != 1.0:
        env.stress_multiplier = float(traffic_scale)

    obs, _ = env.reset(seed=wl_seed)
    if heuristic is not None:
        heuristic.reset()

    res_tot = 0.0
    unused_tot = 0.0
    reconfig_tot = 0.0
    flap_tot = 0.0
    sla_events = 0
    pkt_p99_over30_sfc3 = 0
    masked_count = 0
    sfc_lats = [[] for _ in range(3)]
    all_lats = []
    p_loss_max_steps = []
    sfc_loss_steps = [[] for _ in range(3)]
    act_counts = np.zeros(env.action_dim, dtype=int)

    for step in range(env.episode_length):
        if policy is not None:
            mask = obs["mask"].copy()
            if mask_migration:
                mask[1 + 4 * env.num_vnfs : 1 + 5 * env.num_vnfs] = 0
            b = Batch(obs=Batch(obs=obs["obs"][None, :], mask=mask[None, :]), info={})
            with torch.no_grad():
                act = int(policy(b).act[0])
        else:
            act = heuristic.select_action(env, current_step=step)

        obs, _, term, trunc, info = env.step(act)

        act_counts[info["action_executed"]] += 1
        masked_count += int(info["is_masked"])
        res_tot += float(info["c_resource"])
        unused_tot += float(info["unused_cpu_cores"])
        reconfig_tot += float(info["c_action"])
        flap_tot += float(info["c_flapping"])
        sla_events += int(info["sla_violations"])
        if "sfc_e2e_p99" in info and float(info["sfc_e2e_p99"][2]) > 30.0:
            pkt_p99_over30_sfc3 += 1
        p_loss_max_steps.append(float(info["p_loss_max"]))

        all_lats.extend([float(x) for x in info["sfc_e2e_latency"]])
        for c in range(3):
            sfc_lats[c].append(float(info["sfc_e2e_latency"][c]))
            sfc_loss_steps[c].append(float(info["sfc_loss_prob"][c]))

        if term or trunc:
            break

    n_steps = max(1, int(np.sum(act_counts)))
    return {
        "sfc1_p99": float(np.percentile(sfc_lats[0], 99)),
        "sfc2_p99": float(np.percentile(sfc_lats[1], 99)),
        "sfc3_p99": float(np.percentile(sfc_lats[2], 99)),
        "overall_p95": float(np.percentile(all_lats, 95)),
        "overall_p99": float(np.percentile(all_lats, 99)),
        "resource_cost": res_tot,
        "unused_cpu_cores": unused_tot / float(n_steps),
        "reconfig_cost": reconfig_tot,
        "flapping_cost": flap_tot,
        "sla_violation_events": int(sla_events),
        "violating_episode": int(sla_events > 0),
        "sfc3_packet_p99_over_30ms_steps": int(pkt_p99_over30_sfc3),
        "masked_interventions": int(masked_count),
        "p_loss_max_mean": float(np.mean(p_loss_max_steps)),
        "p_loss_max_peak": float(np.max(p_loss_max_steps)),
        "sfc1_loss_mean": float(np.mean(sfc_loss_steps[0])),
        "sfc2_loss_mean": float(np.mean(sfc_loss_steps[1])),
        "sfc3_loss_mean": float(np.mean(sfc_loss_steps[2])),
        "sfc_loss_peak": float(max(np.max(sfc_loss_steps[c]) for c in range(3))),
        "noop_pct": float(act_counts[0] / n_steps * 100.0),
        "scale_up_pct": float(np.sum(act_counts[1:5]) / n_steps * 100.0),
        "scale_down_pct": float(np.sum(act_counts[5:9]) / n_steps * 100.0),
        "scale_out_pct": float(np.sum(act_counts[9:13]) / n_steps * 100.0),
        "scale_in_pct": float(np.sum(act_counts[13:17]) / n_steps * 100.0),
        "migrate_pct": float(np.sum(act_counts[17:21]) / n_steps * 100.0),
    }


def summarize_records(records: list) -> dict:
    keys = [
        "sfc1_p99", "sfc2_p99", "sfc3_p99", "overall_p95", "overall_p99",
        "resource_cost", "unused_cpu_cores", "reconfig_cost", "flapping_cost",
        "p_loss_max_mean", "sfc1_loss_mean", "sfc2_loss_mean", "sfc3_loss_mean",
        "noop_pct", "scale_up_pct", "scale_down_pct", "scale_out_pct", "scale_in_pct", "migrate_pct",
    ]
    out = {k: round(float(np.mean([r[k] for r in records])), 4 if "loss" not in k else 8) for k in keys}
    out["p_loss_max_peak"] = float(np.max([r["p_loss_max_peak"] for r in records]))
    out["sfc_loss_peak"] = float(np.max([r["sfc_loss_peak"] for r in records]))
    out["total_sla_violation_events"] = int(sum(r["sla_violation_events"] for r in records))
    out["violating_episodes"] = int(sum(r["violating_episode"] for r in records))
    out["num_episodes"] = len(records)
    out["masked_interventions_total"] = int(sum(r["masked_interventions"] for r in records))
    return out


def paired_bootstrap_and_holm(bv2_mat_dict: dict, heur_arr_dict: dict, B: int = 10000) -> dict:
    rng = np.random.RandomState(42)
    n_pol, n_eps = next(iter(bv2_mat_dict.values())).shape

    def boot(diff_matrix):
        boot_means = np.zeros(B)
        for b in range(B):
            pol_idx = rng.choice(n_pol, size=n_pol, replace=True)
            wl_idx = rng.choice(n_eps, size=n_eps, replace=True)
            boot_means[b] = np.mean(diff_matrix[pol_idx, :][:, wl_idx])
        ci_low = float(np.percentile(boot_means, 2.5))
        ci_high = float(np.percentile(boot_means, 97.5))
        mean_val = float(np.mean(diff_matrix))
        p_val = 2.0 * min(float(np.mean(boot_means <= 0)), float(np.mean(boot_means >= 0)))
        p_val = max(p_val, 1.0 / B)
        return {
            "diff": round(mean_val, 3),
            "ci_low": round(ci_low, 3),
            "ci_high": round(ci_high, 3),
            "contains_zero": bool(ci_low <= 0 <= ci_high),
            "raw_p": round(p_val, 5),
        }

    def apply_holm(items):
        sorted_items = sorted(items, key=lambda x: x["raw_p"])
        m = len(sorted_items)
        adj = [min(1.0, it["raw_p"] * (m - i)) for i, it in enumerate(sorted_items)]
        cmax = 0.0
        for i, p in enumerate(adj):
            cmax = max(cmax, p)
            sorted_items[i]["holm_p"] = round(cmax, 5)
            sorted_items[i]["significant_5pct"] = bool(cmax < 0.05)
        return sorted_items

    raw = {k: boot(bv2_mat_dict[k] - heur_arr_dict[k][None, :]) for k in bv2_mat_dict}
    fam1 = apply_holm([
        {"endpoint": "SFC-3 P99 (Primary)", **raw["sfc3_p99"]},
        {"endpoint": "SFC-1 P99", **raw["sfc1_p99"]},
        {"endpoint": "SFC-2 P99", **raw["sfc2_p99"]},
    ])
    fam2 = apply_holm([
        {"endpoint": "Overall P95", **raw["overall_p95"]},
        {"endpoint": "Overall P99", **raw["overall_p99"]},
    ])
    fam3 = apply_holm([
        {"endpoint": "Resource Cost", **raw["resource_cost"]},
        {"endpoint": "Unused CPU Cores", **raw["unused_cpu_cores"]},
    ])
    return {
        "Family_1_SFC_Tail_Latency": fam1,
        "Family_2_Overall_System_Latency": fam2,
        "Family_3_Resource_Consumption": fam3,
    }


def main():
    t0 = time.time()
    device = "cpu"
    policies_500k = {s: load_policy(FROZEN / f"ExpBv2_lr1.5_seed{s}_500k.pth", device) for s in TRAINING_SEEDS}
    policies_1m = {s: load_policy(ROOT / f"ExpBv2_lr1.5_seed{s}_1m.pth", device) for s in TRAINING_SEEDS}

    ctrl_c1 = StandardDynamicThresholdController(
        num_vnfs=4, num_sfcs=3, q_high=0.75, rho_high=0.70, q_low=0.45, rho_low=0.35, cooldown_up=2, cooldown_down=4
    )
    ctrl_c2 = StandardDynamicThresholdController(
        num_vnfs=4, num_sfcs=3, q_high=0.70, rho_high=0.65, q_low=0.40, rho_low=0.30, cooldown_up=1, cooldown_down=4
    )

    # -------------------------------------------------------------
    # 1. CONFIRMATORY STUDY ON SEEDS 30000..30099
    # -------------------------------------------------------------
    print("[1/4] Confirmatory evaluation on 30000..30099 (B-v2 500k, Config 1, Config 2)...")
    metrics_keys = ["sfc1_p99", "sfc2_p99", "sfc3_p99", "overall_p95", "overall_p99", "resource_cost", "unused_cpu_cores"]
    bv2_mats = {k: np.zeros((len(TRAINING_SEEDS), len(CONF_SEEDS))) for k in metrics_keys}
    bv2_conf_recs = []
    for pi, ps in enumerate(TRAINING_SEEDS):
        for ei, ws in enumerate(CONF_SEEDS):
            r = run_single_episode(ws, policy=policies_500k[ps])
            bv2_conf_recs.append({"policy_seed": ps, "workload_seed": ws, **r})
            for k in metrics_keys:
                bv2_mats[k][pi, ei] = r[k]
        print(f"  B-v2 500k seed {ps} done ({time.time()-t0:.1f}s)", flush=True)

    c1_recs = [dict(workload_seed=ws, **run_single_episode(ws, heuristic=ctrl_c1)) for ws in CONF_SEEDS]
    c2_recs = [dict(workload_seed=ws, **run_single_episode(ws, heuristic=ctrl_c2)) for ws in CONF_SEEDS]
    c1_arrs = {k: np.array([r[k] for r in c1_recs]) for k in metrics_keys}
    c2_arrs = {k: np.array([r[k] for r in c2_recs]) for k in metrics_keys}

    holm_vs_c1 = paired_bootstrap_and_holm(bv2_mats, c1_arrs, B=10000)
    holm_vs_c2 = paired_bootstrap_and_holm(bv2_mats, c2_arrs, B=10000)
    print(f"  Confirmatory completed ({time.time()-t0:.1f}s)", flush=True)

    # -------------------------------------------------------------
    # 2. INFERENCE ABLATIONS AT 500K ON DEV WORKLOADS (9000..9049)
    # -------------------------------------------------------------
    print("[2/4] 500K component ablations on dev workloads 9000..9049...")
    ablation_500k = {}
    for name, guard, mask_mig in [
        ("bv2_full", True, False),
        ("bv2_no_h6_guard", False, False),
        ("bv2_no_migration", True, True),
    ]:
        recs = []
        for ps in TRAINING_SEEDS:
            for ws in DEV_SEEDS:
                recs.append(run_single_episode(ws, policy=policies_500k[ps], enable_safety_guard=guard, mask_migration=mask_mig))
        ablation_500k[name] = summarize_records(recs)
        print(f"  {name}: sfc3_p99={ablation_500k[name]['sfc3_p99']}, res={ablation_500k[name]['resource_cost']}, viol_eps={ablation_500k[name]['violating_episodes']}", flush=True)

    # -------------------------------------------------------------
    # 3. 1M CHECKPOINT DIAGNOSIS ON DEV WORKLOADS (9000..9049)
    # -------------------------------------------------------------
    print("[3/4] Diagnosing 500k vs 1M action distributions on dev workloads...")
    diag_1m = {"500k_per_seed": {}, "1m_per_seed": {}}
    for label, pol_dict, key_out in [("500k", policies_500k, "500k_per_seed"), ("1m", policies_1m, "1m_per_seed")]:
        all_recs = []
        for ps in TRAINING_SEEDS:
            recs = [run_single_episode(ws, policy=pol_dict[ps]) for ws in DEV_SEEDS]
            diag_1m[key_out][str(ps)] = summarize_records(recs)
            all_recs.extend(recs)
        diag_1m[f"{label}_aggregate"] = summarize_records(all_recs)

    # -------------------------------------------------------------
    # 4. OOD 3x STRESS COMPARISON (SEED 9013)
    # -------------------------------------------------------------
    print("[4/4] Checking OOD 3x stress trace (seed 9013) for B-v2, Config 1, Config 2...")
    ood_3x = {
        "bv2_500k_seed42": run_single_episode(9013, policy=policies_500k[42], traffic_scale=3.0),
        "config1_standard": run_single_episode(9013, heuristic=ctrl_c1, traffic_scale=3.0),
        "config2_proactive": run_single_episode(9013, heuristic=ctrl_c2, traffic_scale=3.0),
    }

    out = {
        "metadata": {
            "confirmatory_seeds": "30000..30099",
            "dev_seeds": "9000..9049",
            "training_seeds": TRAINING_SEEDS,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "confirmatory_summary": {
            "bv2_500k": summarize_records(bv2_conf_recs),
            "config1_standard": summarize_records(c1_recs),
            "config2_proactive": summarize_records(c2_recs),
        },
        "holm_bootstrap_bv2_vs_config1": holm_vs_c1,
        "holm_bootstrap_bv2_vs_config2": holm_vs_c2,
        "dev_500k_inference_ablations": ablation_500k,
        "dev_500k_vs_1m_diagnosis": diag_1m,
        "ood_3x_seed9013": ood_3x,
    }
    out_path = ROOT / "confirmatory_proactive_and_loss_30k.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved complete results to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
