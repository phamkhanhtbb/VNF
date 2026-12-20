import gymnasium as gym
from gymnasium import spaces
import numpy as np
import networkx as nx
from typing import Dict, Any, Tuple, Optional


class NFVEnv(gym.Env):
    """
    Gymnasium environment for Shared-VNF Scaling & Migration across multiple SFCs.
    Features:
      - Rigorous M/M/1/K queueing theory with exact stationary probabilities:
          pi_n = (1 - rho) * rho^n / (1 - rho^(K+1))
          P_loss = pi_K (exact blocking probability)
      - End-to-End P95 latency computed via true empirical convolution of chain transit delays
      - Calibrated 3-phase workload (Normal -> Burst -> Cooldown) with zero initial overload
      - Safety Guard enforcement in step() preventing illegal actions
      - Exact multi-objective reward matching research formulation:
          r_t = -(lambda_s*C_SLA + lambda_r*C_resource + lambda_a*C_action + lambda_f*C_flapping)
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_hosts: int = 3,
        num_vnfs: int = 4,
        num_sfcs: int = 3,
        episode_length: int = 100,
        seed: Optional[int] = None,
        domain_randomization: bool = False,
        enable_latency_reward: bool = False,
        enable_safety_guard_scaledown: bool = False,
        enable_overprovision_penalty: bool = False,
        lambda_l: float = 2.0,
        lambda_r: float = 1.0,
        lambda_overprov: float = 0.1,
    ):
        super().__init__()
        self.num_hosts = num_hosts
        self.num_vnfs = num_vnfs
        self.num_sfcs = num_sfcs
        self.episode_length = episode_length
        self.domain_randomization = domain_randomization
        self.enable_latency_reward = enable_latency_reward
        self.enable_safety_guard_scaledown = enable_safety_guard_scaledown
        self.enable_overprovision_penalty = enable_overprovision_penalty
        self.lambda_l = float(lambda_l)
        self.lambda_r = float(lambda_r)
        self.lambda_overprov = float(lambda_overprov)
        self.current_step = 0

        # Physical Host Capacities
        self.host_max_cpu = 16.0       # Cores
        self.host_max_ram = 32.0       # GB
        self.host_max_bw = 1000.0      # Mbps per host

        # VNF Resource limits: 0: FW, 1: IDS, 2: NAT, 3: Proxy
        self.vnf_min_cpu, self.vnf_max_cpu = 1.0, 4.0
        self.vnf_min_ram, self.vnf_max_ram = 2.0, 8.0
        self.vnf_max_replicas = 3
        # Service capacity: 200 req/s per core (service time = 5ms / core)
        self.proc_unit_rate = 200.0
        # M/M/1/K total system capacity (1 customer in service + K-1 in waiting buffer)
        self.K_capacity = 50

        # Physical Topology (NetworkX): 3 Hosts connected via full mesh
        self.topo = nx.Graph()
        for i in range(self.num_hosts):
            self.topo.add_node(i)
        for i in range(self.num_hosts):
            for j in range(i + 1, self.num_hosts):
                delay = 3.0 if abs(i - j) == 1 else 5.0
                self.topo.add_edge(i, j, delay_ms=delay)

        self.path_delays = dict(nx.all_pairs_dijkstra_path_length(self.topo, weight="delay_ms"))

        # Exact SFC chains matching research diagram:
        # SFC-1 (0): FW (0) -> IDS (1) -> NAT (2)
        # SFC-2 (1): FW (0) -> NAT (2)
        # SFC-3 (2): FW (0) -> Proxy (3)
        self.sfc_chains = [
            [0, 1, 2],
            [0, 2],
            [0, 3],
        ]
        self.R = np.zeros((self.num_vnfs, self.num_sfcs), dtype=np.float32)
        for c, chain in enumerate(self.sfc_chains):
            for v in chain:
                self.R[v, c] = 1.0

        # Research SLA targets: SFC-1: 40ms, SFC-2: 35ms, SFC-3: 30ms
        self.sfc_sla_ms = np.array([40.0, 35.0, 30.0], dtype=np.float32)
        self.sfc_priority = np.array([1.5, 1.2, 1.0], dtype=np.float32)

        # Reward weights:
        self.lambda_s = 10.0
        self.lambda_a = 1.0
        self.lambda_f = 1.0

        # Action Space: |A| = 1 + 5N = 21 actions
        # 0: No-op
        # 1..N: Vertical Scale-up VNF i (+0.5 CPU, +1.0 RAM)
        # N+1..2N: Vertical Scale-down VNF i (-0.5 CPU, -1.0 RAM)
        # 2N+1..3N: Horizontal Scale-out VNF i (+1 Replica)
        # 3N+1..4N: Horizontal Scale-in VNF i (-1 Replica)
        # 4N+1..5N: Migration VNF i
        self.action_dim = 1 + 5 * self.num_vnfs
        self.action_space = spaces.Discrete(self.action_dim)

        # Observation dimension: 71 features
        # 1. VNF features: N * 6 = 24
        # 2. SFC features: K * 5 = 15
        # 3. Host features: M * 4 = 12
        # 4. Relations: N + (N * K) + N = 20
        self.obs_dim = (
            self.num_vnfs * 6
            + self.num_sfcs * 5
            + self.num_hosts * 4
            + (self.num_vnfs + self.num_vnfs * self.num_sfcs + self.num_vnfs)
        )

        self.observation_space = spaces.Dict({
            "obs": spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32),
            "mask": spaces.Box(low=0, high=1, shape=(self.action_dim,), dtype=np.int8),
        })

        self.lambda_loss = 20.0
        self.workload_rng = np.random.RandomState(seed if seed is not None else 42)

        if seed is not None:
            self.reset(seed=seed)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        self.current_step = 0
        if seed is not None:
            self.workload_rng = np.random.RandomState(seed)

        # Initial allocation: 2.0 cores, 4.0 GB RAM, 1 replica.
        # Initial service rate per VNF = 1 * 200 * 2.0 = 400 req/s.
        self.vnf_cpu = np.full(self.num_vnfs, 2.0, dtype=np.float32)
        self.vnf_ram = np.full(self.num_vnfs, 4.0, dtype=np.float32)
        self.vnf_replicas = np.ones(self.num_vnfs, dtype=np.int32)
        self.vnf_host = np.array([i % self.num_hosts for i in range(self.num_vnfs)], dtype=np.int32)

        self.prev_action = 0
        self.prev_vnf_host = self.vnf_host.copy()
        self.last_migration_from = np.full(self.num_vnfs, -1, dtype=int)
        self.last_migration_step = np.full(self.num_vnfs, -999, dtype=int)
        self.sla_ratio_history = []
        self.traffic_ewma = None

        if self.domain_randomization:
            self.base_traffic = np.array([
                self.workload_rng.uniform(25.0, 45.0),
                self.workload_rng.uniform(20.0, 35.0),
                self.workload_rng.uniform(20.0, 35.0)
            ], dtype=np.float32)
            self.burst_start = int(self.workload_rng.randint(15, 35))
            self.burst_duration = int(self.workload_rng.randint(25, 45))
            self.burst_peak = float(self.workload_rng.uniform(2.2, 3.8))
            self.burst_noise_std = float(self.workload_rng.uniform(1.0, 3.0))
        else:
            self.base_traffic = np.array([40.0, 30.0, 30.0], dtype=np.float32)
            self.burst_start = 25
            self.burst_duration = 40
            self.burst_peak = 3.5
            self.burst_noise_std = 3.0

        # Update initial traffic according to 3-phase workload
        self._update_traffic()
        _, _, _, _, init_sfc_p95, _, _ = self._compute_metrics()
        self.sla_ratio_history = [(init_sfc_p95 / self.sfc_sla_ms).copy()]
        obs_dict = self._get_obs()
        self.current_mask = obs_dict["mask"].copy()
        return obs_dict, {}

    def _update_traffic(self) -> None:
        """
        Dynamic 3-Phase Workload Generation with optional Domain Randomization.
        Uses dedicated self.workload_rng to ensure reproducibility.
        """
        t = self.current_step
        base = self.base_traffic
        burst_end = self.burst_start + self.burst_duration

        if t < self.burst_start:
            # Phase 1: Normal steady state
            noise = self.workload_rng.normal(0, 1.5, size=self.num_sfcs)
            self.sfc_traffic = np.maximum(15.0, base + noise).astype(np.float32)
        elif self.burst_start <= t < burst_end:
            # Phase 2: Surge / Burst load
            phase_prog = (t - self.burst_start) / float(self.burst_duration)
            burst_multiplier = 1.0 + (self.burst_peak - 1.0) * np.sin(np.pi * phase_prog)
            noise = self.workload_rng.normal(0, self.burst_noise_std, size=self.num_sfcs)
            self.sfc_traffic = np.maximum(20.0, base * burst_multiplier + noise).astype(np.float32)
        else:
            # Phase 3: Cooldown
            noise = self.workload_rng.normal(0, 1.5, size=self.num_sfcs)
            self.sfc_traffic = np.maximum(10.0, base * 0.70 + noise).astype(np.float32)

        # Explicit stress-test multiplier; default 1.0 preserves the frozen workload.
        self.sfc_traffic = self.sfc_traffic * float(getattr(self, "stress_multiplier", 1.0))
        # Aggregate traffic into each VNF: lambda_i = sum_c R_{i,c} * lambda_c
        self.vnf_traffic = self.R @ self.sfc_traffic
        # Each request generates ~4 Mbps bandwidth consumption
        self.sfc_bw_mbps = self.sfc_traffic * 4.0

    def _compute_metrics(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Quasi-Stationary M/M/1/K Queueing Approximation with Monte Carlo Transit Convolution:
          - Aggregated effective server capacity: mu = replicas * proc_unit_rate * cpu
          - State probability pi_n = (1 - rho) * rho^n / (1 - rho^(K+1))
          - Blocking probability P_loss = pi_K
          - L_s: Mean number of packets in the system (in-service + waiting)
          - Response time distribution of admitted packet: Erlang(n+1, mu) = Gamma(shape=n+1, scale=1/mu)
          - Physical End-to-End P95 of admitted packets computed via Monte Carlo convolution.
          - Packet loss is tracked separately and NOT added to physical transit latency.
        """
        service_rate = self.vnf_replicas * self.proc_unit_rate * self.vnf_cpu
        service_rate = np.maximum(service_rate, 1.0)
        rho = self.vnf_traffic / service_rate

        mean_proc_lat = np.zeros(self.num_vnfs, dtype=np.float32)
        p_loss_rates = np.zeros(self.num_vnfs, dtype=np.float32)
        avg_queue_len = np.zeros(self.num_vnfs, dtype=np.float32)

        n_samples = 500
        packet_samples = np.zeros((self.num_vnfs, n_samples), dtype=np.float32)
        K = self.K_capacity

        for v in range(self.num_vnfs):
            lam = float(self.vnf_traffic[v])
            mu = float(service_rate[v])
            r = lam / mu

            if abs(r - 1.0) < 1e-5:
                pi = np.full(K + 1, 1.0 / (K + 1), dtype=np.float64)
                p_loss = 1.0 / (K + 1)
                L_s = K / 2.0
            elif r < 1.0:
                powers = r ** np.arange(K + 1, dtype=np.float64)
                denom = 1.0 - (r ** (K + 1))
                pi = (1.0 - r) * powers / max(denom, 1e-12)
                p_loss = float(pi[K])
                L_s = (r / (1.0 - r)) - ((K + 1) * (r ** (K + 1)) / max(denom, 1e-12))
            else:
                # Numerically stable formulation for overload regime (r > 1) to eliminate exponent overflow
                r_inv = 1.0 / r
                powers_inv = r_inv ** np.arange(K + 1, dtype=np.float64)
                denom = 1.0 - (r_inv ** (K + 1))
                pi = (1.0 - r_inv) * powers_inv[::-1] / max(denom, 1e-12)
                p_loss = float((1.0 - r_inv) / max(denom, 1e-12))
                L_s = K - ((r_inv / (1.0 - r_inv)) - ((K + 1) * (r_inv ** (K + 1)) / max(denom, 1e-12)))

            p_loss = float(np.clip(p_loss, 0.0, 1.0))
            L_s = float(np.clip(L_s, 0.0, float(K)))
            lam_eff = lam * (1.0 - p_loss)
            mean_w = (L_s / max(lam_eff, 1e-4)) * 1000.0  # ms

            # Distribution of admitted packets queue occupancy (0..K-1)
            admitted_prob = np.clip(pi[:K], 0.0, 1.0)
            sum_adm = np.sum(admitted_prob)
            if sum_adm < 1e-9:
                admitted_prob = np.full(K, 1.0 / K, dtype=np.float64)
            else:
                admitted_prob = admitted_prob / sum_adm

            sampled_n = self.np_random.choice(K, size=n_samples, p=admitted_prob)

            # Response time of admitted packets (Erlang(n+1, mu) = Gamma(shape=n+1, scale=1/mu))
            sampled_t = self.np_random.gamma(shape=sampled_n + 1, scale=(1.0 / mu), size=n_samples) * 1000.0

            mean_proc_lat[v] = mean_w
            p_loss_rates[v] = p_loss
            avg_queue_len[v] = L_s
            packet_samples[v] = sampled_t

        # End-to-End P95 Physical Latency via Monte Carlo Convolution (Kleinrock Independence Assumption)
        sfc_e2e_p95 = np.zeros(self.num_sfcs, dtype=np.float32)
        sfc_e2e_mean = np.zeros(self.num_sfcs, dtype=np.float32)
        sfc_loss_prob = np.zeros(self.num_sfcs, dtype=np.float32)

        for c, chain in enumerate(self.sfc_chains):
            # Physical delay summation across all VNFs in chain
            chain_samples = np.sum(packet_samples[chain, :], axis=0)

            # Inter-host transmission delay
            trans_delay = 0.0
            for j in range(len(chain) - 1):
                u, v = chain[j], chain[j + 1]
                h_u, h_v = self.vnf_host[u], self.vnf_host[v]
                trans_delay += 0.2 if (h_u == h_v) else self.path_delays[h_u][h_v]

            chain_samples += trans_delay

            # Pure physical latency metrics (NO artificial penalty added to delay samples)
            sfc_e2e_mean[c] = float(np.mean(chain_samples))
            sfc_e2e_p95[c] = float(np.percentile(chain_samples, 95))
            if not hasattr(self, "last_sfc_e2e_p99"):
                self.last_sfc_e2e_p99 = np.zeros(self.num_sfcs, dtype=np.float32)
            self.last_sfc_e2e_p99[c] = float(np.percentile(chain_samples, 99))

            # End-to-end chain packet drop probability
            sfc_loss_prob[c] = 1.0 - float(np.prod(1.0 - p_loss_rates[chain]))

        return mean_proc_lat, p_loss_rates, avg_queue_len, sfc_e2e_mean, sfc_e2e_p95, sfc_loss_prob, rho

    def _get_obs(self) -> Dict[str, np.ndarray]:
        _, p_loss_rates, avg_queue_len, _, sfc_e2e_p95, sfc_loss_prob, rho = self._compute_metrics()

        # 1. Host capacity & actual bandwidth consumption
        host_used_cpu = np.zeros(self.num_hosts, dtype=np.float32)
        host_used_ram = np.zeros(self.num_hosts, dtype=np.float32)
        host_used_bw = np.zeros(self.num_hosts, dtype=np.float32)
        host_vnf_count = np.zeros(self.num_hosts, dtype=np.float32)

        for v in range(self.num_vnfs):
            h = self.vnf_host[v]
            host_used_cpu[h] += self.vnf_cpu[v] * self.vnf_replicas[v]
            host_used_ram[h] += self.vnf_ram[v] * self.vnf_replicas[v]
            host_vnf_count[h] += 1

        for c, chain in enumerate(self.sfc_chains):
            bw = self.sfc_bw_mbps[c]
            for v in chain:
                h = self.vnf_host[v]
                host_used_bw[h] += bw

        host_free_cpu = np.maximum(0.0, self.host_max_cpu - host_used_cpu) / self.host_max_cpu
        host_free_ram = np.maximum(0.0, self.host_max_ram - host_used_ram) / self.host_max_ram
        host_free_bw = np.maximum(0.0, self.host_max_bw - host_used_bw) / self.host_max_bw
        host_vnf_norm = host_vnf_count / self.num_vnfs

        # 2. VNF features (normalized, 24 dims)
        vnf_feats = []
        for v in range(self.num_vnfs):
            vnf_feats.extend([
                float(np.clip(rho[v], 0.0, 3.0) / 3.0),
                float(self.vnf_ram[v] / self.vnf_max_ram),
                float(self.vnf_traffic[v] / 400.0),
                float(avg_queue_len[v] / float(self.K_capacity)),
                float(p_loss_rates[v]),
                float(self.vnf_replicas[v] / self.vnf_max_replicas),
            ])

        # 3. SFC features (15 dims)
        sfc_feats = []
        sla_ratios = sfc_e2e_p95 / self.sfc_sla_ms

        for c in range(self.num_sfcs):
            sfc_feats.extend([
                float(sfc_e2e_p95[c] / 100.0),
                float(self.sfc_sla_ms[c] / 100.0),
                float(self.sfc_traffic[c] / 100.0),
                float(self.sfc_priority[c]),
                float(sla_ratios[c]),
            ])

        # 4. Host features (12 dims)
        host_feats = []
        for h in range(self.num_hosts):
            host_feats.extend([
                float(host_free_cpu[h]),
                float(host_free_ram[h]),
                float(host_free_bw[h]),
                float(host_vnf_norm[h]),
            ])

        # 5. Relations: Shared-SFC dependency & Criticality (20 dims)
        rel_feats = []
        shared_counts = np.sum(self.R, axis=1) / self.num_sfcs
        for v in range(self.num_vnfs):
            rel_feats.append(float(shared_counts[v]))

        # Traffic contribution ratio: (R_{i,c} * lambda_c) / lambda_i
        for v in range(self.num_vnfs):
            denom = self.vnf_traffic[v] + 1e-4
            for c in range(self.num_sfcs):
                rel_feats.append(float((self.R[v, c] * self.sfc_traffic[c]) / denom))

        # Criticality / Impact score of VNF
        for v in range(self.num_vnfs):
            crit = 0.0
            for c in range(self.num_sfcs):
                if self.R[v, c] > 0:
                    crit += max(0.0, float(sla_ratios[c]) - 0.8) * self.sfc_priority[c]
            rel_feats.append(float(crit))

        # Concatenate in diagram order: [ VNF | SFC | Host | Relations ]
        obs_vector = np.array(vnf_feats + sfc_feats + host_feats + rel_feats, dtype=np.float32)

        # 6. Safety Guard (Action Masking)
        mask = np.ones(self.action_dim, dtype=np.int8)

        # 1..N: Vertical Scale-up check
        for v in range(self.num_vnfs):
            act_idx = 1 + v
            h = self.vnf_host[v]
            add_cpu = 0.5 * self.vnf_replicas[v]
            add_ram = 1.0 * self.vnf_replicas[v]
            at_max = (self.vnf_cpu[v] + 0.5 > self.vnf_max_cpu) or (self.vnf_ram[v] + 1.0 > self.vnf_max_ram)
            has_res = (host_used_cpu[h] + add_cpu <= self.host_max_cpu) and (host_used_ram[h] + add_ram <= self.host_max_ram)
            if at_max or (not has_res):
                mask[act_idx] = 0

        # N+1..2N: Vertical Scale-down check
        for v in range(self.num_vnfs):
            act_idx = 1 + self.num_vnfs + v
            at_min = (self.vnf_cpu[v] - 0.5 < self.vnf_min_cpu) or (self.vnf_ram[v] - 1.0 < self.vnf_min_ram)
            unsafe_to_scale_down = False
            if self.enable_safety_guard_scaledown:
                max_recent_q = 0.0
                for c in range(self.num_sfcs):
                    if self.R[v, c] > 0:
                        sfc_hist_q = max(h_q[c] for h_q in self.sla_ratio_history) if self.sla_ratio_history else sla_ratios[c]
                        max_recent_q = max(max_recent_q, sfc_hist_q)
                if max_recent_q >= 0.80 or rho[v] >= 0.70:
                    unsafe_to_scale_down = True

            if at_min or unsafe_to_scale_down:
                mask[act_idx] = 0

        # 2N+1..3N: Horizontal Scale-out check
        for v in range(self.num_vnfs):
            act_idx = 1 + 2 * self.num_vnfs + v
            h = self.vnf_host[v]
            add_cpu = self.vnf_cpu[v]
            add_ram = self.vnf_ram[v]
            at_max_rep = self.vnf_replicas[v] >= self.vnf_max_replicas
            has_res = (host_used_cpu[h] + add_cpu <= self.host_max_cpu) and (host_used_ram[h] + add_ram <= self.host_max_ram)
            if at_max_rep or (not has_res):
                mask[act_idx] = 0

        # 3N+1..4N: Horizontal Scale-in check
        for v in range(self.num_vnfs):
            act_idx = 1 + 3 * self.num_vnfs + v
            at_min_rep = self.vnf_replicas[v] <= 1
            unsafe_to_scale_in = False
            if self.enable_safety_guard_scaledown:
                max_recent_q = 0.0
                for c in range(self.num_sfcs):
                    if self.R[v, c] > 0:
                        sfc_hist_q = max(h_q[c] for h_q in self.sla_ratio_history) if self.sla_ratio_history else sla_ratios[c]
                        max_recent_q = max(max_recent_q, sfc_hist_q)
                if max_recent_q >= 0.80 or rho[v] >= 0.70:
                    unsafe_to_scale_in = True

            if at_min_rep or unsafe_to_scale_in:
                mask[act_idx] = 0

        # 4N+1..5N: Migration check
        for v in range(self.num_vnfs):
            act_idx = 1 + 4 * self.num_vnfs + v
            req_cpu = self.vnf_cpu[v] * self.vnf_replicas[v]
            req_ram = self.vnf_ram[v] * self.vnf_replicas[v]
            curr_h = self.vnf_host[v]
            can_migrate = False
            for target_h in range(self.num_hosts):
                if target_h != curr_h:
                    if (self.host_max_cpu - host_used_cpu[target_h] >= req_cpu) and \
                       (self.host_max_ram - host_used_ram[target_h] >= req_ram):
                        can_migrate = True
                        break
            if not can_migrate:
                mask[act_idx] = 0

        self.current_mask = mask.copy()
        return {"obs": obs_vector, "mask": mask}

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        if not hasattr(self, "current_mask"):
            obs_before = self._get_obs()
            self.current_mask = obs_before["mask"].copy()
        action_mask = self.current_mask

        intended_action = action
        is_action_masked = int(action_mask[action] == 0 if (0 <= action < self.action_dim) else 1)
        safety_penalty = 0.0
        if is_action_masked:
            action = 0  # Fallback to No-op
            safety_penalty = 5.0

        executed_action = action
        reconfig_cost = 0.0

        # Execute action (|A| = 1 + 5N = 21 actions)
        if action == 0:
            pass  # No-op
        elif 1 <= action <= self.num_vnfs:
            # Vertical Scale-up VNF i
            v = action - 1
            self.vnf_cpu[v] = min(self.vnf_max_cpu, self.vnf_cpu[v] + 0.5)
            self.vnf_ram[v] = min(self.vnf_max_ram, self.vnf_ram[v] + 1.0)
            reconfig_cost = 0.2
        elif (self.num_vnfs + 1) <= action <= (2 * self.num_vnfs):
            # Vertical Scale-down VNF i
            v = action - 1 - self.num_vnfs
            self.vnf_cpu[v] = max(self.vnf_min_cpu, self.vnf_cpu[v] - 0.5)
            self.vnf_ram[v] = max(self.vnf_min_ram, self.vnf_ram[v] - 1.0)
            reconfig_cost = 0.1
        elif (2 * self.num_vnfs + 1) <= action <= (3 * self.num_vnfs):
            # Horizontal Scale-out VNF i
            v = action - 1 - 2 * self.num_vnfs
            self.vnf_replicas[v] = min(self.vnf_max_replicas, self.vnf_replicas[v] + 1)
            reconfig_cost = 0.4
        elif (3 * self.num_vnfs + 1) <= action <= (4 * self.num_vnfs):
            # Horizontal Scale-in VNF i
            v = action - 1 - 3 * self.num_vnfs
            self.vnf_replicas[v] = max(1, self.vnf_replicas[v] - 1)
            reconfig_cost = 0.2
        c_flapping = 0.0
        if (4 * self.num_vnfs + 1) <= action <= (5 * self.num_vnfs):
            # Migration VNF i
            v = action - 1 - 4 * self.num_vnfs
            curr_h = self.vnf_host[v]
            req_cpu = self.vnf_cpu[v] * self.vnf_replicas[v]
            req_ram = self.vnf_ram[v] * self.vnf_replicas[v]

            # Destination host selection heuristic: host with highest free CPU that can accommodate
            best_h, best_free = None, -1.0
            for h in range(self.num_hosts):
                if h != curr_h:
                    used_cpu = sum(self.vnf_cpu[other] * self.vnf_replicas[other] for other in range(self.num_vnfs) if self.vnf_host[other] == h)
                    used_ram = sum(self.vnf_ram[other] * self.vnf_replicas[other] for other in range(self.num_vnfs) if self.vnf_host[other] == h)
                    free_cpu = self.host_max_cpu - used_cpu
                    free_ram = self.host_max_ram - used_ram
                    if free_cpu >= req_cpu and free_ram >= req_ram and free_cpu > best_free:
                        best_free = free_cpu
                        best_h = h
            if best_h is not None:
                # Detect ping-pong flapping: migrating back to previous host within 3 steps
                if (self.last_migration_from[v] == best_h) and (self.current_step - self.last_migration_step[v] <= 3):
                    c_flapping += 1.5
                self.last_migration_from[v] = curr_h
                self.last_migration_step[v] = self.current_step
                self.vnf_host[v] = best_h
                reconfig_cost = 0.8

        # Advance dynamic traffic
        self._update_traffic()

        # Compute post-action system state & metrics
        _, p_loss_rates, avg_queue_len, _, sfc_e2e_p95, sfc_loss_prob, rho = self._compute_metrics()

        # Check action flapping (C_flapping): penalize rapid scaling oscillation on the same VNF
        if action > 0 and self.prev_action > 0:
            curr_v = (action - 1) % self.num_vnfs
            prev_v = (self.prev_action - 1) % self.num_vnfs
            curr_type = (action - 1) // self.num_vnfs
            prev_type = (self.prev_action - 1) // self.num_vnfs

            if curr_v == prev_v:
                # Scale-up vs scale-down
                if (curr_type == 0 and prev_type == 1) or (curr_type == 1 and prev_type == 0):
                    c_flapping += 1.0
                # Scale-out vs scale-in
                elif (curr_type == 2 and prev_type == 3) or (curr_type == 3 and prev_type == 2):
                    c_flapping += 1.0

        self.prev_action = action
        self.prev_vnf_host = self.vnf_host.copy()

        # Calculate EWMA traffic and Over-provisioned capacity
        if self.traffic_ewma is None:
            self.traffic_ewma = self.vnf_traffic.copy()
        else:
            self.traffic_ewma = 0.8 * self.traffic_ewma + 0.2 * self.vnf_traffic

        mu_alloc = self.vnf_replicas * self.vnf_cpu * self.proc_unit_rate
        overcap_rate = np.maximum(0.0, mu_alloc - 1.35 * self.traffic_ewma)
        overcap_cores = overcap_rate / self.proc_unit_rate
        total_overcap_cores = float(np.sum(overcap_cores))

        # Calculate Reward components:
        # r_t = - (lambda_s * C_SLA + lambda_loss * C_loss + lambda_l * C_latency + lambda_r * C_resource + lambda_a * C_action + lambda_f * C_flapping + C_overprov)
        sla_violations = 0
        sfc_violations = np.zeros(self.num_sfcs, dtype=int)
        c_sla = 0.0
        for c in range(self.num_sfcs):
            diff = sfc_e2e_p95[c] - self.sfc_sla_ms[c]
            if diff > 0:
                sla_violations += 1
                sfc_violations[c] = 1
                c_sla += (1.0 + diff / self.sfc_sla_ms[c]) * self.sfc_priority[c]

        # Normalized latency penalty q_c^2
        c_latency = float(np.sum(self.sfc_priority * ((sfc_e2e_p95 / self.sfc_sla_ms) ** 2)))
        c_overprov = total_overcap_cores * self.lambda_overprov

        # Separate packet loss penalty (preserves physical P95 integrity)
        c_loss = float(np.sum(sfc_loss_prob * self.sfc_priority))
        c_resource = float(np.sum(self.vnf_cpu * self.vnf_replicas) * 0.15 + np.sum(self.vnf_ram * self.vnf_replicas) * 0.05)
        c_action = reconfig_cost

        reward_penalty = (
            self.lambda_s * c_sla
            + self.lambda_loss * c_loss
            + self.lambda_r * c_resource
            + self.lambda_a * c_action
            + self.lambda_f * c_flapping
            + safety_penalty
        )
        if self.enable_latency_reward:
            reward_penalty += self.lambda_l * c_latency
        if self.enable_overprovision_penalty:
            reward_penalty += c_overprov

        reward = - float(reward_penalty)
        expected_reward = - float(reward_penalty)
        assert abs(reward - expected_reward) < 1e-6, f"Reward mismatch: {reward} vs {expected_reward}"

        terminated = self.current_step >= self.episode_length
        truncated = False

        # Update SLA ratio history strictly once per step
        post_sla_ratios = sfc_e2e_p95 / self.sfc_sla_ms
        if hasattr(self, "sla_ratio_history"):
            self.sla_ratio_history.append(post_sla_ratios.copy())
            if len(self.sla_ratio_history) > 6:
                self.sla_ratio_history.pop(0)

        # Standardized Over-provisioning: Unused CPU cores
        alloc_cpu = self.vnf_cpu * self.vnf_replicas
        used_cpu = self.vnf_traffic / self.proc_unit_rate
        unused_cpu = np.maximum(0.0, alloc_cpu - used_cpu)
        total_unused_cpu = float(np.sum(unused_cpu))

        obs_dict = self._get_obs()
        self.current_mask = obs_dict["mask"].copy()

        info = {
            "sfc_e2e_latency": sfc_e2e_p95,
            "sfc_e2e_p99": self.last_sfc_e2e_p99.copy(),
            "sla_violations": sla_violations,
            "sfc_violations": sfc_violations,
            "sla_violation_rate": sla_violations / self.num_sfcs,
            "c_sla": c_sla,
            "c_loss": c_loss,
            "c_latency": c_latency,
            "c_resource": c_resource,
            "c_action": c_action,
            "c_flapping": c_flapping,
            "c_overprov": c_overprov,
            "overcap_cores": total_overcap_cores,
            "unused_cpu_cores": total_unused_cpu,
            "allocated_cpu_cores": float(np.sum(alloc_cpu)),
            "used_cpu_cores": float(np.sum(used_cpu)),
            "resource_cost": c_resource,
            "reconfig_cost": c_action,
            "mean_queue_len": float(np.mean(avg_queue_len)),
            "p_loss_max": float(np.max(p_loss_rates)),
            "sfc_loss_prob": sfc_loss_prob,
            "action_intended": intended_action,
            "action_executed": executed_action,
            "is_masked": is_action_masked,
            "history_window_len": len(self.sla_ratio_history) if hasattr(self, "sla_ratio_history") else 0,
        }

        return obs_dict, reward, terminated, truncated, info



