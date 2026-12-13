#!/usr/bin/env python3
"""Reproducible arithmetic & closed-loop scaling simulation for AI-12.

Covers:
1. End-to-end cold-start latency budget for a Llama 3.1 70B BF16 (131.42 GiB / 141.11 GB, TP=4 on
   4x H100 SXM) inference replica across 6 distribution & warm-up tiers (cold node + 10 Gbps S3
   up to host-DRAM / warm-wake), plus multi-replica thundering-herd scale-out (K=1..32) comparing
   shared origin egress vs P2P piece-streaming mesh.
2. Warm Pool & trigger-watermark headroom arithmetic given traffic ramp rate alpha and effective
   control-loop delay T_eff = T_detect + T_boot, plus illustrative GPU fleet cost impact.
3. Closed-loop autoscaling signal comparison (CPU utilization vs GPU Tensor Active vs
   vllm:num_requests_waiting vs vllm:kv_cache_usage_perc + dual-signal) quantifying advance lead
   time, peak KV occupancy, preemption events, and TTFT SLO violation duration under a 5-minute
   traffic ramp.

Standard library only. All numbers cited in AI-12 prose and figures come from this script.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Constants aligned with AI-09 (verified from Llama 3.1 70B Instruct config.json)
# ---------------------------------------------------------------------------
LLAMA70B_PARAMS = 70_553_706_496
WEIGHT_BYTES_BF16 = LLAMA70B_PARAMS * 2
WEIGHT_GB_DEC = WEIGHT_BYTES_BF16 / 1e9        # 141.1074 GB (decimal)
WEIGHT_GIB_BIN = WEIGHT_BYTES_BF16 / (1024**3) # 131.4165 GiB (binary)

# Container image illustrative baseline (CUDA + PyTorch + vLLM/FlashAttention)
IMAGE_COMPRESSED_GB = 18.0
IMAGE_UNPACKED_GB = 42.0

# Single 4xH100 TP=4 Llama 3.1 70B replica capacity (aligned with AI-09)
REPLICA_KV_POOL_TOKENS = 460_663
REPLICA_SAFE_RPS = 3.5          # ~80% KV safe sustained throughput
REPLICA_CLIFF_RPS = 4.0         # preemption cliff (~92-95% KV)
AVG_TOKENS_PER_REQ_KV = 2_000.0 # effective active KV tokens per in-flight request (prompt + half out)
AVG_RESIDENCE_S = 30.0          # mean request residence time (Little's Law: L = lambda * W)


@dataclass
class ColdStartTier:
    name: str
    node_s: float
    image_s: float
    weight_net_s: float
    hbm_load_s: float
    engine_init_s: float

    @property
    def total_s(self) -> float:
        return (
            self.node_s
            + self.image_s
            + self.weight_net_s
            + self.hbm_load_s
            + self.engine_init_s
        )


def cold_start_budget() -> list[ColdStartTier]:
    """Decompose 70B BF16 (141.11 GB / 131.42 GiB, TP=4) cold-start latency across 6 tiers.

    Formulas (illustrative engineering bandwidths anchored to physical interfaces):
      - Standard image pull+unpack (10 Gbps, 80% eff = 1.0 GB/s; single-stream gzip 0.6 GB/s):
        18.0 / 1.0 + 42.0 / 0.6 = 88.0 s
      - SOCI parallel_pull_unpack (25 Gbps, 80% eff = 2.5 GB/s; 8-core unpack 2.8 GB/s):
        18.0 / 2.5 + 42.0 / 2.8 = 22.2 s
      - Pre-pulled image (DaemonSet / node cache): 2.0 s overlay mount
      - Weight transfer:
        * Object store 10 Gbps (1.0 GB/s eff): 141.11 / 1.0 = 141.1 s
        * Object store 25 Gbps streaming (2.5 GB/s eff, overlaps HBM): 141.11 / 2.5 = 56.4 s (+4.0 s tail)
        * Cluster P2P/RDMA 100 Gbps (70% eff = 8.75 GB/s): 141.11 / 8.75 = 16.1 s
        * Local NVMe RAID / Host DRAM: 0.0 s network transfer
      - HBM deserialization & TP=4 sharding:
        * Default safetensors mmap single-stream (~2.2 GB/s eff): 141.11 / 2.2 = 64.1 s
        * Parallel streamer / FastSafetensors NVMe->GPU (14.0 GB/s eff across 4 GPUs): 141.11 / 14.0 = 10.1 s
        * Host DRAM pinned multi-tier pipeline (35.0 GB/s eff across 4x PCIe): 141.11 / 35.0 = 4.0 s
      - Engine init + torch.compile + CUDA Graph capture:
        * Cold un-cached (15s spawn/plugin + 70s compile + 45s CUDA graphs): 130.0 s
        * Persistent compile cache + trimmed graphs (15s spawn + 8s Dynamo load + 15s graphs): 38.0 s
        * Pre-warmed / sleep wake-up / snapshot restore: 6.0 s
    """
    w = WEIGHT_GB_DEC
    img_serial = IMAGE_COMPRESSED_GB / 1.0 + IMAGE_UNPACKED_GB / 0.6
    img_soci_par = IMAGE_COMPRESSED_GB / 2.5 + IMAGE_UNPACKED_GB / 2.8
    img_pre = 2.0

    w_s3_10g = w / 1.0
    w_s3_25g = w / 2.5
    w_p2p_100g = w / 8.75

    hbm_default = w / 2.2
    hbm_parallel_nvme = w / 14.0
    hbm_dram_pipe = w / 35.0

    init_cold = 15.0 + 70.0 + 45.0
    init_cached = 15.0 + 8.0 + 15.0
    init_wake = 6.0

    return [
        ColdStartTier("T1 冷节点 + 10G 对象存储 + 无缓存", 120.0, img_serial, w_s3_10g, hbm_default, init_cold),
        ColdStartTier("T2 热节点 + 10G 对象存储 + 无缓存", 5.0, img_serial, w_s3_10g, hbm_default, init_cold),
        ColdStartTier("T3 热节点 + SOCI并行 + 25G流式直灌 + 编译缓存", 5.0, img_soci_par, w_s3_25g, 4.0, init_cached),
        ColdStartTier("T4 预拉镜像 + 100G P2P/RDMA + 并行加载 + 编译缓存", 5.0, img_pre, w_p2p_100g, hbm_parallel_nvme, init_cached),
        ColdStartTier("T5 预拉镜像 + 本地NVMe缓存 + 并行加载 + 编译缓存", 5.0, img_pre, 0.0, hbm_parallel_nvme, init_cached),
        ColdStartTier("T6 预拉镜像 + 主机DRAM预驻留 + 休眠唤醒", 5.0, img_pre, 0.0, hbm_dram_pipe, init_wake),
    ]


def thundering_herd_distribution() -> list[dict]:
    """Compare K simultaneous 70B (141.11 GB) replica scale-outs: shared origin vs P2P mesh.

    Assumptions (illustrative cluster):
      - Shared object-store / registry egress ceiling: 40 Gbps (5.0 GB/s effective)
      - Per-node NIC effective download rate:
        * Origin direct pull: min(10 Gbps = 1.0 GB/s, 5.0 GB/s / K)
        * P2P mesh (cold origin seed @ 10 Gbps = 1.0 GB/s, intra-cluster 100 Gbps = 8.75 GB/s,
          16 MiB pieces): origin transfers 1 copy (141.11 GB); pipeline lag = ceil(log2(K+1)) * piece_time
        * P2P mesh (1 warm seed peer already in cluster, 100 Gbps = 8.75 GB/s per peer,
          assuming seeder fans out pieces across peers in binary-tree / tit-for-tat mesh):
          completion time ~ W / B_peer * (1 + 0.08 * log2(K)) accounting for piece scheduling & tail
    """
    w = WEIGHT_GB_DEC
    origin_cap_gbs = 5.0   # 40 Gbps effective
    nic_direct_gbs = 1.0   # 10 Gbps effective
    peer_100g_gbs = 8.75   # 100 Gbps @ 70% eff
    piece_gb = 16.0 / 1024.0

    rows = []
    for k in (1, 4, 8, 16, 32):
        eff_bw_direct = min(nic_direct_gbs, origin_cap_gbs / k)
        t_direct = w / eff_bw_direct
        egress_direct_tb = (k * w) / 1000.0

        # P2P from cold origin (1 seed downloads at 1.0 GB/s while streaming pieces at 8.75 GB/s)
        hops = math.ceil(math.log2(k + 1))
        t_p2p_cold = w / nic_direct_gbs + hops * (piece_gb / peer_100g_gbs) + 0.35 * math.log2(max(k, 1))
        egress_p2p_tb = w / 1000.0

        # P2P from existing warm cluster peers (0 origin egress)
        t_p2p_warm = (w / peer_100g_gbs) * (1.0 + 0.08 * math.log2(max(k, 1)))

        egress_saved_pct = (1.0 - (1.0 / k)) * 100.0
        rows.append({
            "k": k,
            "eff_bw_direct_gbs": eff_bw_direct,
            "t_direct_s": t_direct,
            "egress_direct_tb": egress_direct_tb,
            "t_p2p_cold_s": t_p2p_cold,
            "t_p2p_warm_s": t_p2p_warm,
            "egress_p2p_tb": egress_p2p_tb,
            "egress_saved_pct": egress_saved_pct,
        })
    return rows


def warm_pool_headroom_math(
    tiers: list[ColdStartTier],
    t_detect_s: float = 30.0,
    u_safe: float = 0.80,
    base_active_replicas: int = 20,
    gpus_per_replica: int = 4,
    gpu_usd_per_hr: float = 3.0,
) -> dict:
    """Compute required minimum Warm Pool ratio and scale-out trigger threshold.

    Formulas:
      T_eff = T_detect + T_boot
      For linear traffic ramp rate alpha (fraction of current load per minute):
        h_min = alpha * (T_eff / 60)
        u_trigger = u_safe / (1 + h_min)
      For a fleet with base_active_replicas (each TP=4 = 4 GPUs):
        warm_replicas = ceil(base_active_replicas * h_min)
        monthly_idle_usd = warm_replicas * gpus_per_replica * gpu_usd_per_hr * 720
    """
    ramps_pct_per_min = (5.0, 10.0, 20.0)
    table = []
    for tier in tiers:
        t_eff_s = t_detect_s + tier.total_s
        t_eff_min = t_eff_s / 60.0
        entry = {
            "name": tier.name,
            "t_boot_s": tier.total_s,
            "t_eff_s": t_eff_s,
            "t_eff_min": t_eff_min,
            "ramps": {},
        }
        for r_pct in ramps_pct_per_min:
            alpha = r_pct / 100.0
            h_min = alpha * t_eff_min
            u_trigger = u_safe / (1.0 + h_min)
            warm_reps = math.ceil(base_active_replicas * h_min)
            warm_gpus = warm_reps * gpus_per_replica
            monthly_usd = warm_gpus * gpu_usd_per_hr * 720.0
            entry["ramps"][r_pct] = {
                "h_min_pct": h_min * 100.0,
                "u_trigger_pct": u_trigger * 100.0,
                "warm_reps": warm_reps,
                "warm_gpus": warm_gpus,
                "monthly_usd": monthly_usd,
            }
        table.append(entry)
    return {
        "t_detect_s": t_detect_s,
        "u_safe": u_safe,
        "base_active_replicas": base_active_replicas,
        "gpus_per_replica": gpus_per_replica,
        "gpu_usd_per_hr": gpu_usd_per_hr,
        "rows": table,
    }


def simulate_scaling_signals(
    t_boot_s: float = 71.2,
    t_sync_s: float = 15.0,
    init_replicas: int = 12,
    max_replicas: int = 30,
) -> dict:
    """Compare 4 autoscaling signals under an identical 600s traffic ramp (32 -> 74 req/s).

    Traffic profile (1-second timestep, 0..600s):
      - t in [0, 60): steady baseline 32.0 req/s (12 replicas, safe cap 42.0 req/s -> 61% KV)
      - t in [60, 360): linear ramp 32.0 -> 74.0 req/s (+8.4 req/s per min, ~14%/min average)
      - t in [360, 600]: plateau at 74.0 req/s (requires >= 22 replicas for <= 80% KV safe cap)

    Replica physics (per 4xH100 TP=4 Llama 3.1 70B replica, aligned with AI-09):
      - Max KV tokens per replica = 460,663; safe admission cap = 85% KV (~195 concurrent reqs
        at 2,000 tok/req, wait: using Little's Law L = lambda * 30s, at 3.5 req/s L=105 reqs,
        each holding ~3,500 tok effective KV -> 367,500 tok = 79.8% KV! Let's use exact 3,500 tok
        per in-flight request so 3.5 req/s maps cleanly to 79.8% KV and 4.0 req/s to 91.2% KV!).
      - Max active requests per replica before requests spill into waiting queue:
        N_adm = floor(0.85 * 460_663 / 3_500) = 111 concurrent requests (3.70 req/s steady).
      - Hard saturation (100% KV): 131 concurrent requests (4.37 req/s -> preemption cliff).
      - CPU utilization model: 12% idle + 0.14% per active req + 0.04% per waiting req
        (peaks ~30-38%, never reaching standard 70% CPU HPA threshold).
      - GPU Tensor Core active (MFU) model (aligned with AI-09 Roofline):
        decode-bound MFU ~ 8% + 0.18% per active req (only ~28% at 111 active reqs; climbs to
        ~48% only when RECOMPUTE thrashing saturates prefill).
      - TTFT model:
        * Base prefill + scheduling = 0.45 s
        * Queue wait = waiting_per_replica / mu_effective (s)
        * Preemption penalty when KV > 90% adds extra stall
        * SLO target: TTFT <= 2.0 s
    """
    kv_per_req = 3_500.0
    kv_cap = float(REPLICA_KV_POOL_TOKENS)
    adm_active_cap = int(math.floor(0.85 * kv_cap / kv_per_req))  # 111 active reqs
    dt = 1.0
    horizon = 600

    def arrival_rate(t: int) -> float:
        if t < 60:
            return 32.0
        if t < 360:
            return 32.0 + (74.0 - 32.0) * ((t - 60) / 300.0)
        return 74.0

    policies = [
        "CPU HPA (目标 70%)",
        "GPU Tensor Active (目标 70%)",
        "等待队列深度 (waiting >= 2/副本)",
        "KV 水位信号 (KV >= 65%)",
        "双信号 (KV >= 65% 或 waiting >= 2)",
    ]

    results = {}
    for pol in policies:
        ready_reps = init_replicas
        booting: list[float] = []  # ready timestamps of launching replicas
        active_total = 32.0 * AVG_RESIDENCE_S  # steady-state in-flight requests = 960
        waiting_total = 0.0
        last_scale_check = -999

        first_trigger_t = None
        first_scale_ready_t = None
        slo_breach_s = 0
        peak_ttft_s = 0.0
        peak_kv_pct = 0.0
        peak_wait_per_rep = 0.0
        peak_cpu_pct = 0.0
        peak_tensor_pct = 0.0
        max_reps_reached = init_replicas
        trace = []

        for t in range(horizon + 1):
            # Complete any replicas whose boot finished
            newly_ready = [bt for bt in booting if bt <= t]
            if newly_ready:
                ready_reps += len(newly_ready)
                booting = [bt for bt in booting if bt > t]
                if first_scale_ready_t is None:
                    first_scale_ready_t = t
                max_reps_reached = max(max_reps_reached, ready_reps)

            lam = arrival_rate(t)
            # Admit incoming + waiting up to active capacity across ready replicas
            max_active_cluster = ready_reps * adm_active_cap
            # Departure rate: if overloaded (waiting > 0), chunked prefill & contention slightly slows service
            active_per_rep = active_total / ready_reps
            kv_frac = min(1.0, (active_per_rep * kv_per_req) / kv_cap)

            # Effective per-request completion rate slows slightly above 82% KV due to chunk contention
            slowdown = 1.0 + (1.8 * max(0.0, kv_frac - 0.82) / 0.18) if kv_frac > 0.82 else 1.0
            departures = (active_total / (AVG_RESIDENCE_S * slowdown)) * dt
            active_total = max(0.0, active_total - departures)

            # Arrivals enter waiting then immediately fill free active slots
            waiting_total += lam * dt
            free_slots = max(0.0, max_active_cluster - active_total)
            admitted = min(waiting_total, free_slots)
            active_total += admitted
            waiting_total -= admitted

            # Recompute instantaneous observables
            active_per_rep = active_total / ready_reps
            wait_per_rep = waiting_total / ready_reps
            kv_frac = min(1.0, (active_per_rep * kv_per_req) / kv_cap)
            kv_pct = kv_frac * 100.0
            cpu_pct = min(95.0, 12.0 + 0.14 * active_per_rep + 0.005 * wait_per_rep)
            tensor_pct = min(95.0, 8.0 + 0.18 * active_per_rep + (18.0 if wait_per_rep > 15 else 0.0))

            # TTFT estimate: base prefill + queueing wait
            eff_rps_per_rep = max(0.5, active_per_rep / (AVG_RESIDENCE_S * slowdown))
            queue_wait_s = wait_per_rep / eff_rps_per_rep
            ttft_s = 0.45 + 0.25 * (kv_frac ** 2) + queue_wait_s

            if ttft_s > 2.0:
                slo_breach_s += 1
            peak_ttft_s = max(peak_ttft_s, ttft_s)
            peak_kv_pct = max(peak_kv_pct, kv_pct)
            peak_wait_per_rep = max(peak_wait_per_rep, wait_per_rep)
            peak_cpu_pct = max(peak_cpu_pct, cpu_pct)
            peak_tensor_pct = max(peak_tensor_pct, tensor_pct)

            if t % 30 == 0:
                trace.append({
                    "t": t,
                    "lam": round(lam, 1),
                    "ready": ready_reps,
                    "booting": len(booting),
                    "kv_pct": round(kv_pct, 1),
                    "wait_rep": round(wait_per_rep, 1),
                    "ttft_s": round(ttft_s, 2),
                })

            # Autoscaler control tick every t_sync_s (15s)
            if t - last_scale_check >= int(t_sync_s):
                last_scale_check = t
                in_flight_reps = ready_reps + len(booting)
                desired = in_flight_reps

                if pol == "CPU HPA (目标 70%)":
                    if cpu_pct > 70.0:
                        desired = math.ceil(ready_reps * (cpu_pct / 70.0))
                elif pol == "GPU Tensor Active (目标 70%)":
                    if tensor_pct > 70.0:
                        desired = math.ceil(ready_reps * (tensor_pct / 70.0))
                elif pol == "等待队列深度 (waiting >= 2/副本)":
                    if wait_per_rep >= 2.0:
                        # KEDA/HPA proportional formula on queue depth
                        desired = max(in_flight_reps + 1, math.ceil(ready_reps * (1.0 + wait_per_rep / 20.0)))
                elif pol == "KV 水位信号 (KV >= 65%)":
                    if kv_pct >= 65.0:
                        desired = math.ceil(ready_reps * (kv_pct / 65.0))
                elif pol == "双信号 (KV >= 65% 或 waiting >= 2)":
                    d_kv = math.ceil(ready_reps * (kv_pct / 65.0)) if kv_pct >= 65.0 else in_flight_reps
                    d_q = math.ceil(ready_reps * (1.0 + wait_per_rep / 15.0)) if wait_per_rep >= 2.0 else in_flight_reps
                    desired = max(d_kv, d_q)

                desired = min(max_replicas, desired)
                if desired > in_flight_reps:
                    add = desired - in_flight_reps
                    if first_trigger_t is None:
                        first_trigger_t = t
                    for _ in range(add):
                        booting.append(t + t_boot_s)

        results[pol] = {
            "first_trigger_t": first_trigger_t,
            "first_scale_ready_t": first_scale_ready_t,
            "slo_breach_s": slo_breach_s,
            "peak_ttft_s": peak_ttft_s,
            "peak_kv_pct": peak_kv_pct,
            "peak_wait_per_rep": peak_wait_per_rep,
            "peak_cpu_pct": peak_cpu_pct,
            "peak_tensor_pct": peak_tensor_pct,
            "final_replicas": ready_reps,
            "max_replicas_reached": max_reps_reached,
            "trace": trace,
        }

    # Compute exact advance lead time of KV signal vs Queue signal
    t_kv = results["KV 水位信号 (KV >= 65%)"]["first_trigger_t"]
    t_q = results["等待队列深度 (waiting >= 2/副本)"]["first_trigger_t"]
    lead_time_s = (t_q - t_kv) if (t_kv is not None and t_q is not None) else None
    return {
        "t_boot_s": t_boot_s,
        "t_sync_s": t_sync_s,
        "init_replicas": init_replicas,
        "adm_active_cap": adm_active_cap,
        "lead_time_kv_vs_queue_s": lead_time_s,
        "policies": results,
    }


def main() -> None:
    print("=== 0. Llama 3.1 70B BF16 Weight Constants (aligned with AI-09) ===")
    print(f"Params: {LLAMA70B_PARAMS:,} | BF16: {WEIGHT_GB_DEC:.2f} GB (dec) / {WEIGHT_GIB_BIN:.2f} GiB (bin)")
    print(f"Image baseline: {IMAGE_COMPRESSED_GB:.1f} GB compressed / {IMAGE_UNPACKED_GB:.1f} GB unpacked")

    print("\n=== 1. Cold-Start End-to-End Budget (70B BF16, TP=4 on 4xH100) ===")
    tiers = cold_start_budget()
    for t in tiers:
        print(
            f"{t.name:44s} | node={t.node_s:5.1f} img={t.image_s:4.1f} "
            f"net={t.weight_net_s:5.1f} hbm={t.hbm_load_s:4.1f} init={t.engine_init_s:5.1f} "
            f"| TOTAL={t.total_s:5.1f} s ({t.total_s/60:.2f} min)"
        )
    print(f"Speedup T1/T4 = {tiers[0].total_s/tiers[3].total_s:.2f}x | T1/T5 = {tiers[0].total_s/tiers[4].total_s:.2f}x | T1/T6 = {tiers[0].total_s/tiers[5].total_s:.2f}x")

    print("\n=== 2. Scale-Out Thundering Herd (K Replicas, 40 Gbps Origin vs 100 Gbps P2P) ===")
    for r in thundering_herd_distribution():
        print(
            f"K={r['k']:2d} | direct_bw={r['eff_bw_direct_gbs']:.2f} GB/s t_direct={r['t_direct_s']:6.1f} s "
            f"egress={r['egress_direct_tb']:.2f} TB | p2p_cold={r['t_p2p_cold_s']:5.1f} s "
            f"p2p_warm={r['t_p2p_warm_s']:4.1f} s | egress_saved={r['egress_saved_pct']:.2f}%"
        )

    print("\n=== 3. Warm Pool Headroom & Scale-Out Trigger Threshold (T_detect=30s, u_safe=80%, 20 active reps) ===")
    wp = warm_pool_headroom_math(tiers)
    for row in wp["rows"]:
        r5 = row["ramps"][5.0]
        r10 = row["ramps"][10.0]
        r20 = row["ramps"][20.0]
        print(
            f"{row['name'][:26]:26s} | T_eff={row['t_eff_s']:5.1f}s ({row['t_eff_min']:4.2f}m) "
            f"| 5%/m: h={r5['h_min_pct']:5.1f}% trig={r5['u_trigger_pct']:4.1f}% "
            f"| 10%/m: h={r10['h_min_pct']:5.1f}% trig={r10['u_trigger_pct']:4.1f}% warm={r10['warm_reps']:2d}rep({r10['warm_gpus']:2d}GPU, ${r10['monthly_usd']:,.0f}/mo) "
            f"| 20%/m: h={r20['h_min_pct']:5.1f}% trig={r20['u_trigger_pct']:4.1f}%"
        )

    print("\n=== 4. Closed-Loop Autoscaling Signal Comparison (T_boot=71.2s, 32->74 req/s ramp) ===")
    sim = simulate_scaling_signals(t_boot_s=tiers[3].total_s)
    print(f"adm_active_cap={sim['adm_active_cap']} req/rep | KV vs Queue advance lead time = {sim['lead_time_kv_vs_queue_s']} s")
    for pol, res in sim["policies"].items():
        print(
            f"{pol:36s} | trig={str(res['first_trigger_t']):>4s}s ready={str(res['first_scale_ready_t']):>4s}s "
            f"| breach={res['slo_breach_s']:3d}s | peak_TTFT={res['peak_ttft_s']:5.2f}s "
            f"| peak_KV={res['peak_kv_pct']:5.1f}% | peak_wait={res['peak_wait_per_rep']:5.1f} "
            f"| peak_CPU={res['peak_cpu_pct']:4.1f}% | peak_TC={res['peak_tensor_pct']:4.1f}% "
            f"| final_reps={res['final_replicas']:2d}"
        )

    print("\n--- Trace (every 60s) for Queue vs KV vs Dual ---")
    for pol in ("等待队列深度 (waiting >= 2/副本)", "KV 水位信号 (KV >= 65%)", "双信号 (KV >= 65% 或 waiting >= 2)"):
        print(f"Policy: {pol}")
        for pt in sim["policies"][pol]["trace"]:
            if pt["t"] % 60 == 0:
                print(
                    f"  t={pt['t']:3d}s lam={pt['lam']:4.1f} ready={pt['ready']:2d} boot={pt['booting']:2d} "
                    f"KV={pt['kv_pct']:5.1f}% wait={pt['wait_rep']:5.1f} TTFT={pt['ttft_s']:5.2f}s"
                )

    print("\n--- Sensitivity: Dual-Signal across T_boot = 543.2s vs 125.6s vs 71.2s vs 55.1s vs 17.0s ---")
    for tier in (tiers[0], tiers[2], tiers[3], tiers[4], tiers[5]):
        s2 = simulate_scaling_signals(t_boot_s=tier.total_s)
        d = s2["policies"]["双信号 (KV >= 65% 或 waiting >= 2)"]
        print(
            f"T_boot={tier.total_s:5.1f}s ({tier.name[:22]:22s}) | trig={str(d['first_trigger_t']):>4s}s "
            f"ready={str(d['first_scale_ready_t']):>4s}s | breach={d['slo_breach_s']:3d}s "
            f"| peak_TTFT={d['peak_ttft_s']:6.2f}s | peak_wait={d['peak_wait_per_rep']:6.1f} | final={d['final_replicas']:2d}"
        )

    print("\n--- Warm Pool Validation: T4 (T_boot=71.2s) with 12 vs 14 (+16.7%) vs 15 (+25.0%) initial replicas ---")
    for n0 in (12, 14, 15):
        sw = simulate_scaling_signals(t_boot_s=tiers[3].total_s, init_replicas=n0)
        d = sw["policies"]["双信号 (KV >= 65% 或 waiting >= 2)"]
        print(
            f"init={n0:2d} reps | trig={str(d['first_trigger_t']):>4s}s ready={str(d['first_scale_ready_t']):>4s}s "
            f"| breach={d['slo_breach_s']:3d}s | peak_TTFT={d['peak_ttft_s']:5.2f}s | peak_KV={d['peak_kv_pct']:5.1f}% | final={d['final_replicas']:2d}"
        )
        if n0 == 14:
            for pt in d["trace"]:
                if pt["t"] % 60 == 0 and pt["t"] <= 420:
                    print(
                        f"    t={pt['t']:3d}s ready={pt['ready']:2d} boot={pt['booting']:2d} "
                        f"KV={pt['kv_pct']:5.1f}% wait={pt['wait_rep']:4.1f} TTFT={pt['ttft_s']:5.2f}s"
                    )


if __name__ == "__main__":
    main()
