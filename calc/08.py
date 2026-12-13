#!/usr/bin/env python3
"""Reproducible arithmetic for AI-08: Training Data Pipelines & Post-Training Orchestration.

Models (standard library only):
  1. dataloader_mfu_steady_state()     -- Deterministic GPU step vs DataLoader throughput mismatch & MFU loss.
  2. dataloader_prefetch_sim()         -- Discrete-event bounded prefetch queue under I/O jitter & S3 503 stalls.
  3. object_store_prefix_qps()         -- Small-file random reads vs sharded sequential reads against S3 prefix limits.
  4. rollout_straggler_sim()           -- Sync RLHF/RLVR N-trajectory straggler bubble under LogNormal & Pareto tails.
  5. partial_rollout_sim()             -- Fixed per-iteration token budget (Kimi k1.5 style) vs sync & async RL.
  6. weight_sync_overhead()            -- 7B/32B/70B weight sync: S3/PFS checkpoint vs RDMA NCCL vs NVLink 3D-HybridEngine.
  7. sleep_mode_memory_budget()        -- Colocated 70B HBM & host RAM footprint: No Sleep vs Level 1 vs Level 2.
"""

from __future__ import annotations

import math
import random
import statistics


# ---------------------------------------------------------------------------
# 1. DataLoader throughput mismatch: steady-state MFU degradation
# ---------------------------------------------------------------------------
def dataloader_mfu_steady_state(
    baseline_mfu: float = 0.48,
    t_comp_s: float = 1.20,
    ratios: tuple[float, ...] = (0.50, 0.80, 1.00, 1.15, 1.35, 1.60, 2.00, 2.50),
) -> list[dict]:
    """Compute effective MFU when DataLoader step time T_data exceeds GPU compute step T_comp.

    Formula:
        T_step = max(T_comp, T_data)
        MFU_eff = MFU_0 * (T_comp / T_step)
        wait_frac = (T_step - T_comp) / T_step
    """
    rows = []
    for r in ratios:
        t_data = t_comp_s * r
        t_step = max(t_comp_s, t_data)
        mfu_eff = baseline_mfu * (t_comp_s / t_step)
        wait_frac = (t_step - t_comp_s) / t_step
        mfu_loss_pp = (baseline_mfu - mfu_eff) * 100.0
        rows.append(
            {
                "ratio": r,
                "t_data_s": round(t_data, 3),
                "t_step_s": round(t_step, 3),
                "wait_pct": round(wait_frac * 100.0, 1),
                "mfu_eff_pct": round(mfu_eff * 100.0, 1),
                "mfu_loss_pp": round(mfu_loss_pp, 1),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 2. Bounded prefetch queue simulation under heavy-tailed I/O jitter + S3 503
# ---------------------------------------------------------------------------
def dataloader_prefetch_sim(
    n_steps: int = 20000,
    t_comp_s: float = 1.20,
    baseline_mfu: float = 0.48,
    mean_data_s: float = 1.08,
    lognorm_sigma: float = 0.65,
    throttle_prob: float = 0.03,
    throttle_penalty_s: float = 4.0,
    queue_depths: tuple[int, ...] = (0, 2, 4, 8, 16, 32),
    seed: int = 42,
) -> list[dict]:
    """Simulate producer (DataLoader) -> bounded queue (Q batches) -> consumer (GPU step).

    Even when mean_data_s < t_comp_s (nominal headroom ~10%), log-normal decode jitter
    plus 3% S3 503 SlowDown 4.0 s backoff spikes drain shallow prefetch buffers.
    queue_depth Q = prefetch_factor * num_workers (Q=0 means synchronous in-process fetch).

    Event timeline:
      producer_ready[k] = max(producer_ready[k-1], gpu_start[k - Q]) + d_k   (for k >= Q)
      gpu_start[k]      = max(gpu_end[k-1], producer_ready[k])
      gpu_end[k]        = gpu_start[k] + t_comp_s
    When Q = 0, step k cannot start fetching until step k-1 finishes GPU compute:
      producer_ready[k] = gpu_end[k-1] + d_k, gpu_start[k] = producer_ready[k].
    """
    rng = random.Random(seed)
    mu = math.log(mean_data_s) - 0.5 * (lognorm_sigma**2)
    draws = []
    for _ in range(n_steps):
        d = rng.lognormvariate(mu, lognorm_sigma)
        if rng.random() < throttle_prob:
            d += throttle_penalty_s
        draws.append(d)

    mean_draw = statistics.mean(draws)
    p99_draw = sorted(draws)[int(0.99 * n_steps)]
    results = []

    for q in queue_depths:
        gpu_start = [0.0] * n_steps
        gpu_end = [0.0] * n_steps
        prod_done = [0.0] * n_steps
        stall_steps = 0
        total_wait = 0.0
        for k in range(n_steps):
            d = draws[k]
            if q == 0:
                prev_end = gpu_end[k - 1] if k > 0 else 0.0
                prod_done[k] = prev_end + d
                gpu_start[k] = prod_done[k]
                gpu_end[k] = gpu_start[k] + t_comp_s
                stall_steps += 1
                total_wait += d
            else:
                prev_prod = prod_done[k - 1] if k > 0 else 0.0
                # Slot becomes free when batch k-q is popped at gpu_start[k-q]
                slot_free = gpu_start[k - q] if k >= q else 0.0
                prod_done[k] = max(prev_prod, slot_free) + d
                prev_gpu = gpu_end[k - 1] if k > 0 else 0.0
                wait = max(0.0, prod_done[k] - prev_gpu)
                if wait > 1e-9:
                    stall_steps += 1
                    total_wait += wait
                gpu_start[k] = prev_gpu + wait
                gpu_end[k] = gpu_start[k] + t_comp_s

        # Exclude first 500 warmup steps
        w0 = 500
        elapsed = gpu_end[-1] - gpu_start[w0]
        comp_total = (n_steps - w0) * t_comp_s
        eff_ratio = comp_total / elapsed
        mfu_eff = baseline_mfu * eff_ratio
        avg_step = elapsed / (n_steps - w0)
        # Recompute steady-state wait ratio
        wait_pct = (1.0 - eff_ratio) * 100.0
        results.append(
            {
                "queue_depth": q,
                "mean_io_s": round(mean_draw, 3),
                "p99_io_s": round(p99_draw, 2),
                "avg_step_s": round(avg_step, 3),
                "stall_step_pct": round(stall_steps / n_steps * 100.0, 1),
                "wait_time_pct": round(wait_pct, 1),
                "mfu_eff_pct": round(mfu_eff * 100.0, 1),
            }
        )
    return results


# ---------------------------------------------------------------------------
# 3. Object-store prefix request rate: random small files vs sharded reads
# ---------------------------------------------------------------------------
def object_store_prefix_qps(
    n_gpus: int = 64,
    samples_per_gpu_per_step: int = 64,
    step_s: float = 1.20,
    sample_kib: float = 128.0,
    s3_get_limit_per_prefix: int = 11000,
    s3_legacy_limit: int = 5500,
) -> dict:
    """Compare aggregate GET QPS and bandwidth across raw small files vs sharded archives.

    Reference: AWS S3 performance guide states >= 11,000 GET/HEAD req/s per partitioned prefix
    (historically 5,500 GET/HEAD).
    """
    samples_per_sec = (n_gpus * samples_per_gpu_per_step) / step_s
    raw_bw_gbs = (samples_per_sec * sample_kib * 1024.0) / 1e9  # decimal GB/s
    # Scenarios: raw 1 file/sample (128 KiB), 4 MiB shard (32 samples), 64 MiB shard (512 samples)
    scenarios = []
    for label, shard_mib in [
        ("原始随机小文件 (128 KiB/对象)", 0.125),
        ("中等分片 (4 MiB/对象)", 4.0),
        ("标准顺序分片 (64 MiB/对象)", 64.0),
    ]:
        samples_per_obj = (shard_mib * 1024.0) / sample_kib
        # Assume 1 random sample read in unsharded = 1 GET; sequential shard read = 1 GET per shard
        qps = samples_per_sec / samples_per_obj
        # Also compute 10x larger cluster (640 GPUs)
        qps_640 = qps * 10.0
        scenarios.append(
            {
                "layout": label,
                "samples_per_obj": int(samples_per_obj),
                "qps_64gpu": round(qps, 1),
                "qps_640gpu": round(qps_640, 1),
                "min_prefixes_640gpu": math.ceil(qps_640 / s3_get_limit_per_prefix),
                "ratio_vs_11k_640gpu": round(qps_640 / s3_get_limit_per_prefix, 2),
            }
        )
    return {
        "samples_per_sec_64gpu": round(samples_per_sec, 1),
        "raw_bw_gbs_64gpu": round(raw_bw_gbs, 2),
        "raw_bw_gbs_640gpu": round(raw_bw_gbs * 10.0, 2),
        "s3_get_limit": s3_get_limit_per_prefix,
        "s3_legacy_limit": s3_legacy_limit,
        "scenarios": scenarios,
    }


# ---------------------------------------------------------------------------
# 4. Synchronous RLHF / RLVR rollout straggler bubble (N=64, 256, 512)
# ---------------------------------------------------------------------------
def rollout_straggler_sim(
    n_trials: int = 10000,
    median_len: float = 1024.0,
    max_cap: float = 32768.0,
    seed: int = 2026,
) -> list[dict]:
    """Monte Carlo estimation of rollout GPU idle bubble under LogNormal & Pareto length tails.

    In synchronous RL step with N parallel trajectories completing at constant decode rate:
        Bubble = 1 - mean(L_i) / max(L_i)
    Both distributions are calibrated to exact median = 1,024 tokens and capped at max_cap = 32,768.
    LogNormal: median = exp(mu) => mu = ln(1024).
    Pareto Type I: P(X > x) = (x_m / x)^alpha, median = x_m * 2^(1/alpha) => x_m = median / 2^(1/alpha).
    """
    rng = random.Random(seed)
    configs = [
        ("LogNormal (sigma=0.6, 轻尾 SFT/短答)", "lognorm", 0.6, 64),
        ("LogNormal (sigma=1.0, 典型 CoT)", "lognorm", 1.0, 64),
        ("LogNormal (sigma=1.2, 强重尾推理)", "lognorm", 1.2, 64),
        ("Pareto (alpha=2.5, 中等重尾)", "pareto", 2.5, 64),
        ("Pareto (alpha=2.0, 重尾代码/数学)", "pareto", 2.0, 64),
        ("Pareto (alpha=1.5, 极重尾长思维链)", "pareto", 1.5, 64),
        ("LogNormal (sigma=1.0, 跨节点 N=256)", "lognorm", 1.0, 256),
        ("Pareto (alpha=2.0, 跨节点 N=256)", "pareto", 2.0, 256),
    ]
    rows = []
    for label, dist, param, n_traj in configs:
        bubbles = []
        max_med_ratios = []
        means = []
        maxes = []
        meds = []
        cap_hits = 0
        mu_ln = math.log(median_len)
        xm_pa = median_len / (2.0 ** (1.0 / param)) if dist == "pareto" else 0.0

        for _ in range(n_trials):
            if dist == "lognorm":
                lens = [min(max_cap, max(32.0, rng.lognormvariate(mu_ln, param))) for _ in range(n_traj)]
            else:
                lens = [min(max_cap, xm_pa * rng.paretovariate(param)) for _ in range(n_traj)]
            l_max = max(lens)
            l_mean = sum(lens) / n_traj
            l_med = statistics.median(lens)
            bubbles.append(1.0 - l_mean / l_max)
            max_med_ratios.append(l_max / l_med)
            means.append(l_mean)
            maxes.append(l_max)
            meds.append(l_med)
            if l_max >= max_cap - 1e-6:
                cap_hits += 1

        rows.append(
            {
                "label": label,
                "n_traj": n_traj,
                "mean_tok": round(statistics.mean(means), 0),
                "median_tok": round(statistics.mean(meds), 0),
                "avg_max_tok": round(statistics.mean(maxes), 0),
                "max_over_med": round(statistics.mean(max_med_ratios), 2),
                "bubble_pct": round(statistics.mean(bubbles) * 100.0, 1),
                "util_pct": round((1.0 - statistics.mean(bubbles)) * 100.0, 1),
                "cap_hit_pct": round(cap_hits / n_trials * 100.0, 1),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 5. Partial Rollout (Kimi k1.5 style token budget) & Async RL comparison
# ---------------------------------------------------------------------------
def partial_rollout_sim(
    n_traj: int = 64,
    n_trials: int = 5000,
    median_len: float = 1024.0,
    max_cap: float = 32768.0,
    sigma: float = 1.0,
    budgets: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768),
    seed: int = 2027,
) -> list[dict]:
    """Evaluate Kimi k1.5 style Partial Rollout fixed per-step token budget on LogNormal(sigma=1.0, N=64).

    Each trajectory exceeding budget B is paused at B tokens and resumed in the next iteration.
    In steady state (replay buffer carries over paused tails), we simulate 40 consecutive iterations
    per trial to capture steady-state remaining-length mixture and bubble ratio.
    """
    rng = random.Random(seed)
    mu_ln = math.log(median_len)
    rows = []

    for budget in budgets:
        # Simulate 4000 steady-state steps (discard first 200 warmup)
        rem = []  # remaining tokens carried over from previous step
        bubbles = []
        carry_fracs = []
        avg_waves = []
        total_steps = 4200
        for step in range(total_steps):
            # Fill N slots: carry over paused trajectories first (capped at N), fill rest with new draws
            batch_rem = rem[:n_traj]
            rem = rem[n_traj:]
            need = n_traj - len(batch_rem)
            for _ in range(need):
                l = min(max_cap, max(32.0, rng.lognormvariate(mu_ln, sigma)))
                batch_rem.append(l)

            # Each slot runs up to budget tokens this iteration
            gen = [min(x, float(budget)) for x in batch_rem]
            leftover = [x - budget for x in batch_rem if x > budget]
            rem.extend(leftover)

            if step >= 200:
                g_max = max(gen)
                g_mean = sum(gen) / n_traj
                bubbles.append(1.0 - g_mean / g_max)
                carry_fracs.append(len(leftover) / n_traj)
                avg_waves.append(g_max)

        avg_bubble = statistics.mean(bubbles)
        eff_util = 1.0 - avg_bubble
        rows.append(
            {
                "budget_tok": budget,
                "step_max_tok": round(statistics.mean(avg_waves), 0),
                "carry_over_pct": round(statistics.mean(carry_fracs) * 100.0, 1),
                "bubble_pct": round(avg_bubble * 100.0, 1),
                "rollout_util_pct": round(eff_util * 100.0, 1),
                "speedup_vs_sync": 0.0,  # filled below relative to budget=32768
            }
        )

    sync_util = rows[-1]["rollout_util_pct"]
    for r in rows:
        r["speedup_vs_sync"] = round(r["rollout_util_pct"] / sync_util, 2)
    return rows


# ---------------------------------------------------------------------------
# 6. Weight sync overhead: S3/PFS checkpoint vs RDMA NCCL vs NVLink HybridEngine
# ---------------------------------------------------------------------------
def weight_sync_overhead() -> dict:
    """Compute weight synchronization time and step-time share for 7B, 32B, and 70.55B (Llama 3.1 70B) BF16.

    Model sizes (BF16 = 2 bytes/param):
      - 7B:     7.0B  -> 14.00 GB  (13.04 GiB)
      - 32B:   32.5B  -> 65.00 GB  (60.54 GiB)
      - 70.55B: 70.5537B -> 141.11 GB (131.42 GiB, exact Llama 3.1 70B matching AI-09)

    Illustrative 64x H100 (8 nodes x 8 GPUs) effective transfer bandwidths:
      - S3/Object Store checkpoint relay: 15 GB/s write + 15 GB/s read + 8.0 s manifest/reload overhead
      - Parallel FS (Lustre/GPFS) checkpoint relay: 40 GB/s write + 40 GB/s read + 4.0 s metadata/reload
      - Disaggregated RDMA NCCL Broadcast (8x400 Gbps IB -> 320 GB/s aggregate effective per node,
        FSDP all-gather + broadcast effective ~140 GB/s for full model pipeline) + 0.8 s barrier
      - Colocated 3D-HybridEngine (intra-node NVLink 900 GB/s bidirectional -> ~320 GB/s effective
        all-gather inside micro-TP/PP group; only local shard resharding, ~0.4 s + 0.3 s wake_up)
    """
    models = [
        ("7B (BF16)", 14.00),
        ("32B (BF16)", 65.00),
        ("Llama 3.1 70B (BF16)", 141.11),
    ]
    step_durations = (60.0, 120.0, 300.0)
    out = {}
    for m_name, size_gb in models:
        size_gib = size_gb * 1e9 / (1024**3)
        # 1. Object store checkpoint relay
        t_s3 = (size_gb / 15.0) + (size_gb / 15.0) + 8.0
        # 2. PFS checkpoint relay
        t_pfs = (size_gb / 40.0) + (size_gb / 40.0) + 4.0
        # 3. Disaggregated RDMA NCCL broadcast (FSDP all-gather + inter-node IB broadcast)
        #    Approximate effective pipeline rate: 60 GB/s end-to-end across ZeRO-3/FSDP -> vLLM TP groups
        t_nccl = (size_gb / 60.0) + 0.8
        # 4. Colocated 3D-HybridEngine NVLink intra-node resharding (TP=8 within node, zero cross-node full copy)
        #    Intra-node all-gather over NVLink: ((TP-1)/TP) * size_gb / 320 GB/s + 0.35 s sleep/wake metadata
        t_hybrid = ((7.0 / 8.0) * size_gb / 320.0) + 0.35

        methods = []
        for label, t_sec in [
            ("对象存储检查点中转 (S3)", t_s3),
            ("并行文件系统检查点中转 (PFS)", t_pfs),
            ("分离部署 RDMA NCCL Broadcast", t_nccl),
            ("共置 3D-HybridEngine NVLink 重分片", t_hybrid),
        ]:
            shares = {f"step_{int(s)}s_pct": round(t_sec / (s + t_sec) * 100.0, 1) for s in step_durations}
            methods.append(
                {
                    "method": label,
                    "sync_s": round(t_sec, 2),
                    **shares,
                }
            )
        out[m_name] = {
            "size_gb": size_gb,
            "size_gib": round(size_gib, 2),
            "methods": methods,
        }
    return out


# ---------------------------------------------------------------------------
# 7. Colocated 70B Sleep Mode memory budget (HBM per GPU & Host RAM per 8-GPU node)
# ---------------------------------------------------------------------------
def sleep_mode_memory_budget() -> list[dict]:
    """Compare per-GPU HBM and per-node Host RAM during RLHF phase switch on 8x H100 (80 GiB budget/GPU).

    Model: Llama 3.1 70B BF16 = 131.42 GiB total weights.
    Training: FSDP across 64 GPUs -> per-GPU param shard = 2.05 GiB, grad = 2.05 GiB,
              FP32 master + Adam m/v (12 B/param) = 12.32 GiB -> total training static = 16.43 GiB/GPU
              + activations/temp ~ 34.0 GiB/GPU -> peak training ~ 50.43 GiB/GPU.
    Rollout: vLLM TP=8 on each 8-GPU node -> per-GPU weight = 16.43 GiB, KV cache pool = 48.0 GiB,
             CUDA graphs & runtime = 4.0 GiB -> peak rollout = 68.43 GiB/GPU.
    """
    w_total_gib = 131.42
    w_per_gpu_tp8 = w_total_gib / 8.0  # 16.43 GiB
    kv_per_gpu = 48.0
    rt_per_gpu = 4.0
    train_static_per_gpu = 16.43  # FSDP 64-GPU param+grad+Adam
    train_act_per_gpu = 34.0
    train_peak_per_gpu = train_static_per_gpu + train_act_per_gpu  # 50.43 GiB

    return [
        {
            "mode": "不休眠直接共置 (No Sleep)",
            "vllm_hbm_during_train_gib": round(w_per_gpu_tp8 + kv_per_gpu + rt_per_gpu, 2),
            "combined_hbm_peak_gib": round(w_per_gpu_tp8 + kv_per_gpu + rt_per_gpu + train_peak_per_gpu, 2),
            "fits_80gib_hbm": False,
            "node_host_ram_vllm_gib": 0.0,
            "wake_reload_note": "直接 OOM（需 118.86 GiB > 80 GiB）",
        },
        {
            "mode": "vLLM Sleep Level 1 (权重卸载 CPU)",
            "vllm_hbm_during_train_gib": round(rt_per_gpu * 0.35, 2),  # CUDA context/alloc metadata ~1.4 GiB
            "combined_hbm_peak_gib": round(train_peak_per_gpu + rt_per_gpu * 0.35, 2),
            "fits_80gib_hbm": True,
            "node_host_ram_vllm_gib": round(w_total_gib, 2),
            "wake_reload_note": "每节点额外占用 131.42 GiB 主机内存，叠加训练 offload 易主机 OOM",
        },
        {
            "mode": "vLLM Sleep Level 2 + 标签分步唤醒",
            "vllm_hbm_during_train_gib": round(rt_per_gpu * 0.35, 2),
            "combined_hbm_peak_gib": round(train_peak_per_gpu + rt_per_gpu * 0.35, 2),
            "fits_80gib_hbm": True,
            "node_host_ram_vllm_gib": 2.0,  # non-param buffers only (e.g. RoPE tables)
            "wake_reload_note": "释放旧权重与 KV，仅留 ~2 GiB 缓冲；wake_up(weights)→加载→wake_up(kv_cache)",
        },
    ]


if __name__ == "__main__":
    print("=== 1. DataLoader Steady-State MFU Degradation (MFU0=48%, T_comp=1.20s) ===")
    for row in dataloader_mfu_steady_state():
        print(row)

    print("\n=== 2. Bounded Prefetch Queue Simulation (20k steps, mean_io=1.08s, 3% 4s 503 stall) ===")
    for row in dataloader_prefetch_sim():
        print(row)

    print("\n=== 3. Object Store Prefix QPS (64 vs 640 GPUs, S3 11,000 GET/s/prefix) ===")
    obj = object_store_prefix_qps()
    print(f"64-GPU: {obj['samples_per_sec_64gpu']} samples/s, {obj['raw_bw_gbs_64gpu']} GB/s; 640-GPU: {obj['raw_bw_gbs_640gpu']} GB/s")
    for s in obj["scenarios"]:
        print(" ", s)

    print("\n=== 4. Sync RLHF/RLVR Rollout Straggler Bubble (10k trials, median=1024, cap=32768) ===")
    for row in rollout_straggler_sim():
        print(row)

    print("\n=== 5. Partial Rollout Fixed Token Budget (LogNormal sigma=1.0, N=64) ===")
    for row in partial_rollout_sim():
        print(row)

    print("\n=== 6. Weight Sync Overhead (7B / 32B / Llama 3.1 70B BF16) ===")
    ws = weight_sync_overhead()
    for m_name, info in ws.items():
        print(f"Model: {m_name} ({info['size_gb']} GB / {info['size_gib']} GiB)")
        for m in info["methods"]:
            print(" ", m)

    print("\n=== 7. Colocated 70B Sleep Mode Memory Budget (8x H100 node) ===")
    for row in sleep_mode_memory_budget():
        print(row)
