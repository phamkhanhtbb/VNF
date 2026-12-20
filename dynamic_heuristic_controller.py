"""
dynamic_heuristic_controller.py
Module chuẩn hóa duy nhất của Dynamic Threshold Heuristic cho mạng NFV đa chuỗi (SFC).

Cải tiến chặt chẽ:
1. Strict Routing-Aware Targeting: Khi có bất kỳ SFC nào nguy cấp SLA (q_c > q_high),
   tập ứng viên VNF BỊ GIỚI HẠN TUYỆT ĐỐI vào các VNF thuộc chuỗi nguy cấp (R[v, c] > 0).
   Hoàn toàn loại trừ các VNF ngoài chuỗi dù VNF đó có rho cao đến đâu.
2. Idle-First Scale-Down: Khi hệ thống rảnh, chọn VNF theo thứ tự sử dụng thấp nhất (argmin rho).
3. Cooldown & Hysteresis: Chống flapping, tham số hóa linh hoạt.
4. Strict Mask Adherence: Tôn trọng 100% Safety Guard và giới hạn hạ tầng của NFVEnv.
"""
from typing import Dict, Any, Optional
import numpy as np


class StandardDynamicThresholdController:
    def __init__(
        self,
        num_vnfs: int = 4,
        num_sfcs: int = 3,
        q_high: float = 0.75,
        rho_high: float = 0.70,
        q_low: float = 0.45,
        rho_low: float = 0.35,
        cooldown_up: int = 2,
        cooldown_down: int = 4,
    ):
        self.num_vnfs = num_vnfs
        self.num_sfcs = num_sfcs
        self.q_high = float(q_high)
        self.rho_high = float(rho_high)
        self.q_low = float(q_low)
        self.rho_low = float(rho_low)
        self.cooldown_up = int(cooldown_up)
        self.cooldown_down = int(cooldown_down)

        self.last_action_step = np.full(num_vnfs, -999, dtype=np.int32)

    def reset(self):
        self.last_action_step.fill(-999)

    def select_action(
        self,
        env: Any,
        current_step: Optional[int] = None,
        override_metrics: Optional[Dict[str, np.ndarray]] = None,
    ) -> int:
        if current_step is None:
            current_step = getattr(env, "current_step", 0)

        mask = getattr(env, "current_mask", None)
        if mask is None:
            obs_dict = env._get_obs()
            mask = obs_dict["mask"]

        if override_metrics is not None:
            sfc_p95 = override_metrics["sfc_p95"]
            rho = override_metrics["rho"]
        else:
            _, _, _, _, sfc_p95, _, rho = env._compute_metrics()

        sla_ratios = sfc_p95 / env.sfc_sla_ms
        num_vnfs = self.num_vnfs

        # -------------------------------------------------------------
        # 1. SCALE-UP / SCALE-OUT (Ưu tiên theo thứ bậc)
        # -------------------------------------------------------------
        violating_sfcs = np.where(sla_ratios > self.q_high)[0]

        # Thứ bậc 1: Có SFC nguy cấp SLA -> GIỚI HẠN TUYỆT ĐỐI vào các VNF thuộc chuỗi nguy cấp
        if len(violating_sfcs) > 0:
            candidate_vnfs = [v for v in range(num_vnfs) if any(env.R[v, c] > 0 for c in violating_sfcs)]
            vnf_scores = np.zeros(num_vnfs, dtype=np.float32)

            for v in candidate_vnfs:
                for c in violating_sfcs:
                    if env.R[v, c] > 0:
                        diff = sla_ratios[c] - self.q_high
                        # Điểm số kết hợp độ trễ vượt ngưỡng, ưu tiên SFC và tải tức thời của VNF
                        vnf_scores[v] += diff * env.sfc_priority[c] * (rho[v] + 0.5)

            ranked_candidates = sorted(candidate_vnfs, key=lambda v: -vnf_scores[v])

            for v in ranked_candidates:
                if current_step - self.last_action_step[v] < self.cooldown_up:
                    continue

                act_out = 1 + 2 * num_vnfs + v
                if mask[act_out] == 1:
                    self.last_action_step[v] = current_step
                    return act_out

                act_up = 1 + v
                if mask[act_up] == 1:
                    self.last_action_step[v] = current_step
                    return act_up

        # Thứ bậc 2: Không có SFC nào nguy cấp, nhưng có VNF bị quá tải cục bộ rho > rho_high
        else:
            overloaded_vnfs = np.where(rho > self.rho_high)[0]
            if len(overloaded_vnfs) > 0:
                ranked_candidates = sorted(overloaded_vnfs, key=lambda v: -rho[v])

                for v in ranked_candidates:
                    if current_step - self.last_action_step[v] < self.cooldown_up:
                        continue

                    act_out = 1 + 2 * num_vnfs + v
                    if mask[act_out] == 1:
                        self.last_action_step[v] = current_step
                        return act_out

                    act_up = 1 + v
                    if mask[act_up] == 1:
                        self.last_action_step[v] = current_step
                        return act_up

        # -------------------------------------------------------------
        # 2. SCALE-DOWN / SCALE-IN (Thu hồi tài nguyên an toàn)
        # -------------------------------------------------------------
        if np.all(sla_ratios < self.q_low) and np.all(rho < self.rho_low):
            candidates_down = np.argsort(rho)

            for v in candidates_down:
                if current_step - self.last_action_step[v] < self.cooldown_down:
                    continue

                act_in = 1 + 3 * num_vnfs + v
                if mask[act_in] == 1:
                    self.last_action_step[v] = current_step
                    return act_in

                act_down = 1 + num_vnfs + v
                if mask[act_down] == 1:
                    self.last_action_step[v] = current_step
                    return act_down

        return 0  # No-op
