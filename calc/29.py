#!/usr/bin/env python3
"""Reproducible arithmetic & simulations for AI-29 (RL Post-Training & Online Rollout SRE).

Covers:
1. Synchronous Rollout long-tail bubble & scheduling mitigation:
   - Heavy-tailed CoT length distribution (log-normal capped at 32K, mean ~3.1K, P99 ~18K);
   - Lockstep order-statistic bubble (L_max - L_mean) / L_max vs multi-replica continuous-batching
     queue-slot simulation (B_slot=32 concurrent KV slots per 4xH100 70B replica, 64 seqs/replica);
   - Mitigation comparison at N=1,024 trajectories (64 prompts x G=16) across R=16 replicas (64 GPUs):
     Pure Sync FIFO vs LPT Length-Bucketed Work-Stealing vs Partial Rollout (8K / 4K step cap with
     realistic carry-over re-prefill tax) vs Async 1-Step Off-Policy (staleness s=1);
   - DAPO dynamic-sampling oversampling tax & empty DP-rank deadlock probability.
2. Colocated (Time-Sharing) vs Disaggregated (Separated Pool) Train/Inference architectures:
   - HBM footprint & PCIe Gen5 x16 (~50 GB/s effective) Sleep/Wake Level 1 vs Level 2 latency;
   - Roofline-derived Rollout throughput vs Train compute as mean CoT length grows 1K -> 16K on
     256xH100 (70B GRPO), showing optimal Rollout:Train (R:T) shift and static-split starvation;
   - End-to-end GPU-hour efficiency matrix across 4 RL architectures.
3. Parameter Weight Hot-Sync (FSDP/Megatron Actor -> vLLM/SGLang Rollout):
   - 32B, 70B (aligned with AI-09/AI-15/AI-23), and 671B MoE (DeepSeek-V3/R1 scale);
   - Object-storage relay vs 400G IB/RoCE Full BF16 vs FP8 16-Bucket Pipelined Streaming vs
     Colocated NVLink 3D-HybridEngine vs LoRA Delta sync; sync tax per 120s / 300s RL step.
4. Verifier Sandbox Timeout Storm & Train-Infer Logprob Mismatch:
   - Code-execution sandbox worker pool wall-time inflation under 0%-10% infinite-loop timeout rates
     (10s vs 3s hard timeout cap, 2,048 executions across 128 isolated sandbox workers);
   - Heavy-tailed Train-Infer logprob discrepancy (BF16 train vs BF16/FP8/MoE rollout) impact on
     token-level clipping, sequence-level IS ESS collapse, and Truncated Token-level IS (TIS).
5. Illustrative 256xH100 70B GRPO compound incident simulation (4 operational phases).

Standard library only. Every number cited in AI-29 prose and figures comes from this script.
Usage:
  python3 calc/29.py             # full human-readable report
  python3 calc/29.py --selftest  # mathematical and simulation invariant checks
  python3 calc/29.py --json      # machine-readable JSON output
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from dataclasses import asdict, dataclass

# ---------------------------------------------------------------------------
# Hardware & Model Constants (Aligned with AI-08 / AI-09 / AI-15 / AI-23)
# ---------------------------------------------------------------------------
H100_SXM = {
    "hbm_gib": 80.0,
    "usable_gib": 72.0,               # 0.90 utilization ceiling
    "runtime_gib": 4.0,               # CUDA context + NCCL + framework overhead
    "hbm_bw_tb_s": 3.35,              # H100 SXM HBM3 peak bandwidth
    "hbm_eff_ratio": 0.70,            # 2.345 TB/s effective per GPU (aligned with AI-09/AI-23)
    "pcie_gen5_eff_gb_s": 50.0,       # PCIe Gen5 x16 unidirectional effective H2D/D2H
    "nvlink_eff_gb_s": 360.0,         # NVLink 4.0 unidirectional effective (450 GB/s peak)
    "ib_400g_eff_gb_s": 42.0,         # 400 Gbps NDR IB/RoCE effective NCCL payload per GPU
    "gpu_cost_hr_usd": 3.50,          # illustrative $/GPU-hr (aligned with AI-23)
}

MODELS = {
    "32B": {
        "name": "Dense-32B (Qwen2.5-32B 口径)",
        "params_b": 32.76,
        "bf16_gib": 61.02,            # 32.76e9 * 2 / 2^30
        "fp8_gib": 31.60,             # linear FP8 + BF16 embed/lm_head
        "lora_gib": 0.48,             # rank-64 all-linear LoRA BF16
        "rollout_tp": 2,
        "num_tensors": 580,
    },
    "70B": {
        "name": "Dense-70B (Llama-3.1-70B 口径)",
        "params_b": 70.55,
        "bf16_gib": 131.42,           # exact from AI-09 / AI-15 / AI-23
        "fp8_gib": 67.68,             # exact from AI-15 / AI-23
        "lora_gib": 0.96,             # rank-64 all-linear LoRA BF16
        "kv_bytes_bf16": 327_680,     # 320 KiB/tok (exact from AI-09 / AI-23)
        "rollout_tp": 4,
        "num_tensors": 725,
    },
    "671B": {
        "name": "MoE-671B (DeepSeek-V3/R1 口径)",
        "params_b": 671.0,
        "active_params_b": 37.0,
        "bf16_gib": 1249.84,          # 671e9 * 2 / 2^30
        "fp8_gib": 626.86,            # FP8 routed experts + BF16 shared/embed/lm_head
        "lora_gib": 1.85,             # rank-64 attention + shared expert LoRA
        "rollout_tp": 16,             # 2-node TP8*EP2 / EP16 for FP8 rollout
        "num_tensors": 15600,         # 256 routed experts x 58 MoE layers
    },
}

GIB_TO_GB = (1024 ** 3) / 1e9  # 1.073741824


# ---------------------------------------------------------------------------
# 1. Rollout Long-Tail Bubble & Scheduling Mitigation
# ---------------------------------------------------------------------------
def sample_cot_lengths(
    n: int,
    rng: random.Random,
    mu_ln: float = 7.60,
    sigma_ln: float = 0.95,
    l_min: int = 128,
    l_cap: int = 32768,
) -> list[int]:
    """Sample heavy-tailed CoT response lengths from a truncated log-normal distribution."""
    out = []
    for _ in range(n):
        val = int(round(math.exp(rng.gauss(mu_ln, sigma_ln))))
        out.append(max(l_min, min(l_cap, val)))
    return out


def cot_distribution_summary(
    samples: int = 50000,
    mu_ln: float = 7.60,
    sigma_ln: float = 0.95,
    l_cap: int = 32768,
    seed: int = 20262901,
) -> dict:
    """Summarize heavy-tailed CoT response length quantiles (mean ~3.1K, P99 ~18K)."""
    rng = random.Random(seed)
    xs = sorted(sample_cot_lengths(samples, rng, mu_ln, sigma_ln, 128, l_cap))

    def pct(p: float) -> int:
        idx = min(len(xs) - 1, int(p * len(xs)))
        return xs[idx]

    clip_rate = sum(1 for x in xs if x >= l_cap) / len(xs)
    return {
        "mu_ln": mu_ln,
        "sigma_ln": sigma_ln,
        "l_cap": l_cap,
        "mean": round(statistics.fmean(xs), 1),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "p99_to_mean": round(pct(0.99) / statistics.fmean(xs), 2),
        "clip_rate_pct": round(clip_rate * 100.0, 2),
    }


def simulate_replica_queue_s(
    queue_lengths: list[int],
    b_slot: int = 32,
    sat_tps: float = 1600.0,
    single_seq_tps: float = 65.0,
) -> tuple[float, float]:
    """Event-driven continuous-batching simulation on one 4xH100 70B BF16 Rollout replica.

    Aligned with AI-23 BF16 TP=4 Decode: single-seq ~65 tok/s, saturating around B=28-32 at
    ~1,600 tok/s per 4-GPU replica (400 tok/s/GPU at ~3K context).
    Returns (wall_time_s, ideal_saturated_time_s).
    """
    if not queue_lengths:
        return 0.0, 0.0
    total_tokens = sum(queue_lengths)
    ideal_s = total_tokens / sat_tps

    q_idx = min(b_slot, len(queue_lengths))
    active = [float(x) for x in queue_lengths[:q_idx]]
    wall_s = 0.0

    while active:
        b = len(active)
        agg_tps = min(sat_tps, b * single_seq_tps)
        per_seq_tps = agg_tps / b
        min_rem = min(active)
        dt = min_rem / per_seq_tps
        wall_s += dt
        next_active = []
        for rem in active:
            left = rem - min_rem
            if left > 1e-6:
                next_active.append(left)
        while len(next_active) < b_slot and q_idx < len(queue_lengths):
            next_active.append(float(queue_lengths[q_idx]))
            q_idx += 1
        active = next_active

    return wall_s, ideal_s


def simulate_shared_workstealing_s(
    ordered_lengths: list[int],
    r_replicas: int,
    b_slot: int = 32,
    sat_tps: float = 1600.0,
    single_seq_tps: float = 65.0,
) -> tuple[float, float]:
    """Simulate a cluster of `r_replicas` pulling from one global ordered queue (work-stealing)."""
    if not ordered_lengths:
        return 0.0, 0.0
    total_tokens = sum(ordered_lengths)
    ideal_s = total_tokens / (r_replicas * sat_tps)

    q_idx = 0
    replicas: list[list[float]] = [[] for _ in range(r_replicas)]
    # Round-robin initial fill so the longest LPT sequences spread across replicas at t=0
    for _slot in range(b_slot):
        for r in range(r_replicas):
            if q_idx < len(ordered_lengths):
                replicas[r].append(float(ordered_lengths[q_idx]))
                q_idx += 1

    t_now = 0.0
    while any(replicas):
        best_dt = float("inf")
        rates = [0.0] * r_replicas
        for r in range(r_replicas):
            b = len(replicas[r])
            if b == 0:
                continue
            per_seq = min(sat_tps, b * single_seq_tps) / b
            rates[r] = per_seq
            dt = min(replicas[r]) / per_seq
            if dt < best_dt:
                best_dt = dt
        t_now += best_dt
        for r in range(r_replicas):
            if not replicas[r]:
                continue
            toks = rates[r] * best_dt
            rem_list = []
            for rem in replicas[r]:
                left = rem - toks
                if left > 1e-5:
                    rem_list.append(left)
            while len(rem_list) < b_slot and q_idx < len(ordered_lengths):
                rem_list.append(float(ordered_lengths[q_idx]))
                q_idx += 1
            replicas[r] = rem_list

    return t_now, ideal_s


def rollout_scale_bubble_sweep(
    scales: tuple[tuple[int, int], ...] = (
        (128, 2),
        (256, 4),
        (512, 8),
        (1024, 16),
        (2048, 32),
        (4096, 64),
    ),
    trials: int = 160,
    seed: int = 20262902,
) -> list[dict]:
    """Quantify lockstep order-statistic bubble vs multi-replica FIFO continuous-batching bubble.

    Each tuple is (N_trajectories, R_replicas), keeping 64 sequences/replica (4 prompts x G=16)
    with B_slot=32 concurrent KV slots per 4xH100 70B BF16 replica.
    """
    rng = random.Random(seed)
    rows = []
    for n_seq, r_rep in scales:
        lockstep_bubbles = []
        cb_bubbles = []
        barrier_times = []
        mean_rep_times = []
        l_maxes = []
        per_rep = n_seq // r_rep
        for _ in range(trials):
            xs = sample_cot_lengths(n_seq, rng)
            l_mean = sum(xs) / n_seq
            l_max = max(xs)
            l_maxes.append(l_max)
            lockstep_bubbles.append((l_max - l_mean) / l_max)

            rep_walls = []
            rep_ideals = []
            for r in range(r_rep):
                chunk = xs[r * per_rep : (r + 1) * per_rep]
                w_s, id_s = simulate_replica_queue_s(chunk)
                rep_walls.append(w_s)
                rep_ideals.append(id_s)
            t_bar = max(rep_walls)
            barrier_times.append(t_bar)
            mean_rep_times.append(sum(rep_walls) / r_rep)
            cb_bubbles.append(1.0 - sum(rep_ideals) / (r_rep * t_bar))

        rows.append({
            "n_seq": n_seq,
            "r_replicas": r_rep,
            "mean_l_max": round(statistics.fmean(l_maxes), 0),
            "lockstep_bubble_pct": round(statistics.fmean(lockstep_bubbles) * 100.0, 1),
            "cb_barrier_s": round(statistics.fmean(barrier_times), 1),
            "cb_mean_rep_s": round(statistics.fmean(mean_rep_times), 1),
            "cb_gpu_bubble_pct": round(statistics.fmean(cb_bubbles) * 100.0, 1),
            "cb_gpu_util_pct": round((1.0 - statistics.fmean(cb_bubbles)) * 100.0, 1),
        })
    return rows


def rollout_mitigation_comparison(
    n_seq: int = 1024,
    r_replicas: int = 16,
    trials: int = 140,
    seed: int = 20262903,
) -> list[dict]:
    """Compare 5 Rollout scheduling strategies at N=1,024 trajectories (64 prompts x G=16) on R=16 replicas.

    1. Pure Sync FIFO (static per-replica random partition, L_cap=32,768)
    2. LPT Length-Bucketed Work-Stealing (noisy predictor + global queue, strictly on-policy)
    3. Partial Rollout (L_chunk=8,192 step cap + replay carry-over, per-replica FIFO + re-prefill tax)
    4. Partial Rollout (L_chunk=4,096 step cap + replay carry-over, per-replica FIFO + re-prefill tax)
    5. Async 1-Step Off-Policy (AReaL/StreamRL style: continuous refill, zero global barrier,
       92% raw continuous utilization minus 5% staleness/clipping discard tax = 87.4% net)
    """
    rng = random.Random(seed)
    sync_walls, sync_utils = [], []
    lpt_walls, lpt_utils = [], []

    per_rep = n_seq // r_replicas
    for _ in range(trials):
        xs = sample_cot_lengths(n_seq, rng)
        rw, rid = [], []
        for r in range(r_replicas):
            w_s, id_s = simulate_replica_queue_s(xs[r * per_rep : (r + 1) * per_rep])
            rw.append(w_s)
            rid.append(id_s)
        t_bar = max(rw)
        sync_walls.append(t_bar)
        sync_utils.append(sum(rid) / (r_replicas * t_bar))

        noisy = [(x * math.exp(rng.gauss(0.0, 0.35)), x) for x in xs]
        noisy.sort(key=lambda t: t[0], reverse=True)
        w_lpt, id_lpt = simulate_shared_workstealing_s([t[1] for t in noisy], r_replicas)
        lpt_walls.append(w_lpt)
        lpt_utils.append(id_lpt / w_lpt)

    def eval_partial_rollout(chunk_cap: int, n_steps: int = 55) -> tuple[float, float]:
        """Simulate steady-state Partial Rollout with carry-over re-prefill cost (12,000 tok/s/replica)."""
        rng_pr = random.Random(seed + chunk_cap)
        # carry stores tuples of (remaining_tokens, prefix_so_far)
        carry: list[tuple[int, int]] = []
        utils = []
        reprefill_shares = []
        prefill_tps = 12000.0  # 4xH100 70B BF16 prefill throughput (tok/s)
        prompt_len = 1024
        for step in range(n_steps):
            need_new = max(0, n_seq - len(carry))
            new_items = [(x, 0) for x in sample_cot_lengths(need_new, rng_pr)]
            active = (carry + new_items)[:n_seq]
            rng_pr.shuffle(active)  # realistic un-sorted arrival into per-replica queues
            this_gen = [min(rem, chunk_cap) for rem, _pref in active]
            # Carried-over trajectories (pref > 0) must re-prefill (prompt_len + pref) after weight/KV reset
            this_reprefill = [(prompt_len + pref) if pref > 0 else 0 for _rem, pref in active]
            carry = [(rem - chunk_cap, pref + chunk_cap) for rem, pref in active if rem > chunk_cap]
            if step < 15:
                continue
            rep_w, rep_id, rep_pf = [], [], []
            for r in range(r_replicas):
                sub_g = this_gen[r * per_rep : (r + 1) * per_rep]
                sub_p = this_reprefill[r * per_rep : (r + 1) * per_rep]
                w_s, id_s = simulate_replica_queue_s(sub_g)
                pf_s = sum(sub_p) / prefill_tps
                rep_w.append(w_s + pf_s)
                rep_id.append(id_s)
                rep_pf.append(pf_s)
            t_bar = max(rep_w)
            utils.append(sum(rep_id) / (r_replicas * t_bar))
            reprefill_shares.append(statistics.fmean(rep_pf) / t_bar)
        return statistics.fmean(utils), statistics.fmean(reprefill_shares)

    pr8_u, pr8_pf = eval_partial_rollout(8192)
    pr4_u, pr4_pf = eval_partial_rollout(4096)

    sync_u = statistics.fmean(sync_utils)
    lpt_u = statistics.fmean(lpt_utils)
    sync_w = statistics.fmean(sync_walls)
    lpt_w = statistics.fmean(lpt_walls)
    ideal_full_s = sync_w * sync_u

    async_eff_util = 0.92 * (1.0 - 0.05)  # 87.4% net after 5% staleness tax

    strategies = [
        ("纯同步 FIFO (32K 上限)", round(sync_w, 1), round((1.0 - sync_u) * 100.0, 1), round(sync_u * 100.0, 1), 1.00, "0 (严格 On-Policy)"),
        ("长度分桶 + LPT 工作窃取", round(lpt_w, 1), round((1.0 - lpt_u) * 100.0, 1), round(lpt_u * 100.0, 1), round(lpt_u / sync_u, 2), "0 (严格 On-Policy)"),
        ("Partial Rollout (8K 切片)", round(ideal_full_s / pr8_u, 1), round((1.0 - pr8_u) * 100.0, 1), round(pr8_u * 100.0, 1), round(pr8_u / sync_u, 2), f"微陈旧 · 重预填占 {pr8_pf*100:.1f}%"),
        ("Partial Rollout (4K 切片)", round(ideal_full_s / pr4_u, 1), round((1.0 - pr4_u) * 100.0, 1), round(pr4_u * 100.0, 1), round(pr4_u / sync_u, 2), f"微陈旧 · 重预填占 {pr4_pf*100:.1f}%"),
        ("1 步异步 Off-Policy 流式", round(ideal_full_s / async_eff_util, 1), round((1.0 - async_eff_util) * 100.0, 1), round(async_eff_util * 100.0, 1), round(async_eff_util / sync_u, 2), "s=1 (含 5% 丢弃税)"),
    ]
    return [
        {
            "strategy": s[0],
            "eq_step_wall_s": s[1],
            "bubble_pct": s[2],
            "eff_util_pct": s[3],
            "speedup_vs_sync": s[4],
            "staleness_note": s[5],
        }
        for s in strategies
    ]


def dapo_dynamic_sampling_tax(
    prompts_per_rank: int = 4,
    dp_ranks: int = 8,
) -> list[dict]:
    """Quantify DAPO dynamic-sampling rollout inflation & empty-DP-rank deadlock risk."""
    rows = []
    for p_triv in (0.0, 0.20, 0.35, 0.50, 0.65, 0.75):
        oversample = 1.0 / (1.0 - p_triv)
        p_rank_empty = p_triv ** prompts_per_rank
        p_any_empty = 1.0 - ((1.0 - p_rank_empty) ** dp_ranks)
        rows.append({
            "p_trivial_pct": round(p_triv * 100.0, 1),
            "oversample_factor": round(oversample, 2),
            "p_any_dp_empty_pct": round(p_any_empty * 100.0, 2),
        })
    return rows


# ---------------------------------------------------------------------------
# 2. Colocated (Time-Sharing) vs Disaggregated (Separated Pool) & R:T Split
# ---------------------------------------------------------------------------
def colocated_sleep_wake_latency() -> list[dict]:
    """Calculate per-GPU HBM offload/reload latency over PCIe Gen5 x16 (~50 GB/s effective).

    Models vLLM/SGLang Sleep Mode Level 1 (CPU offload inference weights) vs Level 2 (discard
    inference weights + direct NVLink/IB refill from FSDP Actor ranks) alongside FSDP ZeRO-3
    training state offload/reload (16 bytes/param: BF16 param + BF16 grad + FP32 Adam states).
    """
    pcie = H100_SXM["pcie_gen5_eff_gb_s"]
    nvlink = H100_SXM["nvlink_eff_gb_s"]
    configs = [
        ("32B (64 卡, TP=2, BF16)", "32B", 64, 2, "bf16"),
        ("70B (256 卡, TP=4, BF16)", "70B", 256, 4, "bf16"),
        ("70B (256 卡, TP=4, FP8 推理)", "70B", 256, 4, "fp8"),
        ("671B MoE (512 卡, EP=16, FP8)", "671B", 512, 16, "fp8"),
    ]
    rows = []
    for label, mkey, n_gpus, tp, infer_prec in configs:
        m = MODELS[mkey]
        infer_w_gib = (m["fp8_gib"] if infer_prec == "fp8" else m["bf16_gib"]) / tp
        infer_w_gb = infer_w_gib * GIB_TO_GB

        # FSDP ZeRO-3 shard per GPU: 16 B/param across N_gpus
        train_state_gib = (m["params_b"] * 1e9 * 16.0 / (1024 ** 3)) / n_gpus
        train_state_gb = train_state_gib * GIB_TO_GB

        # Sleep Level 1: round-trip PCIe offload/reload of both infer weights & train states + 1.2s KV/sync
        l1_pcie_s = 2.0 * (infer_w_gb + train_state_gb) / pcie + 1.2

        # Sleep Level 2: discard infer weights (0 offload), offload/reload train states over PCIe,
        # refill infer weights directly from training ranks via NVLink (TP<=8) or IB (EP=16) + 0.8s sync
        reshard_bw = nvlink if tp <= 8 else H100_SXM["ib_400g_eff_gb_s"]
        l2_refill_s = infer_w_gb / reshard_bw
        l2_pcie_s = 2.0 * train_state_gb / pcie + l2_refill_s + 0.8

        kv_headroom_gib = H100_SXM["usable_gib"] - H100_SXM["runtime_gib"] - infer_w_gib - 1.4

        rows.append({
            "config": label,
            "infer_shard_gib": round(infer_w_gib, 2),
            "train_shard_gib": round(train_state_gib, 2),
            "kv_headroom_gib": round(kv_headroom_gib, 2),
            "sleep_l1_cycle_s": round(l1_pcie_s, 2),
            "sleep_l2_cycle_s": round(l2_pcie_s, 2),
            "l1_vs_l2_saved_s": round(l1_pcie_s - l2_pcie_s, 2),
        })
    return rows


def rollout_bf16_tps_per_gpu(l_mean: int, prompt_len: int = 1024) -> float:
    """Roofline-consistent 4xH100 70B BF16 Rollout Decode throughput per GPU vs mean response length.

    4xH100 TP=4 BF16: weights=141.11 GB, KV pool=135.0 GiB (33.75 GiB/GPU * 4),
    KV=320 KiB/tok, eff HBM BW=9.38 TB/s. Average sequence length during decode is
    S_avg = prompt_len + 0.5 * l_mean. Active concurrency B is capped by both KV capacity
    (at 75% safe watermark) and compute/queue ceiling B_max=48.
    """
    kv_pool_bytes = 135.0 * (1024 ** 3) * 0.75
    s_avg = prompt_len + 0.5 * l_mean
    b_kv_cap = max(4, int(kv_pool_bytes / ((prompt_len + l_mean) * MODELS["70B"]["kv_bytes_bf16"])))
    b_eff = min(48, b_kv_cap)
    w_bytes = MODELS["70B"]["bf16_gib"] * (1024 ** 3)
    kv_read_bytes = b_eff * s_avg * MODELS["70B"]["kv_bytes_bf16"]
    eff_bw = 4 * H100_SXM["hbm_bw_tb_s"] * 1e12 * H100_SXM["hbm_eff_ratio"]
    t_mem_s = (w_bytes + kv_read_bytes) / eff_bw
    # Compute floor at 45% MFU BF16 (4 * 989 * 0.45 = 1,780 TFLOPS)
    t_comp_s = (2.0 * MODELS["70B"]["params_b"] * 1e9 * b_eff) / (1780e12)
    t_step_s = max(t_mem_s, t_comp_s) + 0.004  # 4 ms TP AllReduce + scheduler overhead
    replica_tps = b_eff / t_step_s
    return replica_tps / 4.0


def disaggregated_rt_balance(
    total_gpus: int = 256,
    static_r_gpus: int = 128,
    n_seq_per_step: int = 1024,
    prompt_len: int = 1024,
) -> list[dict]:
    """Compute optimal Rollout:Train (R:T) GPU split as mean CoT length grows 1K -> 16K on 256xH100 (70B BF16).

    Workload: 64 prompts x G=16 = 1,024 trajectories/step.
      - Rollout GPU-s: Roofline-consistent 4xH100 70B BF16 Decode tok/s/GPU discounted by 87.4% async util.
      - Train GPU-s (GRPO Actor forward+backward 6N + Ref forward 2N = 8N * tokens; old_logprob reused
        from rollout or merged; H100 BF16 effective 445 TFLOPS/GPU = 45% MFU with FlashAttention-3 packing).
    """
    n_params = MODELS["70B"]["params_b"] * 1e9
    eff_train_tflops = 445.0e12

    rows = []
    for l_mean in (1024, 2048, 4096, 8192, 16384):
        sat_tps_gpu = rollout_bf16_tps_per_gpu(l_mean, prompt_len)
        eff_tps_gpu = sat_tps_gpu * 0.874  # async 1-step pool net util
        w_rollout_gs = (n_seq_per_step * l_mean) / eff_tps_gpu

        tot_train_tokens = n_seq_per_step * (prompt_len + l_mean)
        attn_mult = 1.0 + 0.10 * ((prompt_len + l_mean) / 4096.0)
        w_train_gs = (8.0 * n_params * tot_train_tokens * attn_mult) / eff_train_tflops

        r_share = w_rollout_gs / (w_rollout_gs + w_train_gs)
        opt_r = max(16, min(total_gpus - 16, int(round((total_gpus * r_share) / 4.0)) * 4))
        opt_t = total_gpus - opt_r

        t_step_opt = max(w_rollout_gs / opt_r, w_train_gs / opt_t)
        eff_opt = (w_rollout_gs + w_train_gs) / (total_gpus * t_step_opt)

        t_roll_st = w_rollout_gs / static_r_gpus
        t_train_st = w_train_gs / (total_gpus - static_r_gpus)
        t_step_st = max(t_roll_st, t_train_st)
        eff_st = (w_rollout_gs + w_train_gs) / (total_gpus * t_step_st)
        starved = "Train 池饥饿" if t_roll_st > t_train_st else "Rollout 池饥饿"

        rows.append({
            "l_mean": l_mean,
            "rollout_tps_gpu": round(sat_tps_gpu, 1),
            "w_rollout_gs": round(w_rollout_gs, 0),
            "w_train_gs": round(w_train_gs, 0),
            "opt_r_share_pct": round(r_share * 100.0, 1),
            "opt_split": f"{opt_r}R:{opt_t}T",
            "opt_step_s": round(t_step_opt, 1),
            "opt_eff_pct": round(eff_opt * 100.0, 1),
            "static_step_s": round(t_step_st, 1),
            "static_eff_pct": round(eff_st * 100.0, 1),
            "static_starvation_loss_pct": round((eff_opt - eff_st) * 100.0, 1),
            "static_bottleneck": starved,
        })
    return rows


def architecture_efficiency_matrix(total_gpus: int = 256) -> list[dict]:
    """Compare end-to-end GPU-hour efficiency across 4 RL architectures (256xH100, 70B BF16, L_mean=4K, N=1,024)."""
    bal = {r["l_mean"]: r for r in disaggregated_rt_balance(total_gpus=total_gpus)}
    b4 = bal[4096]
    w_roll_ideal = b4["w_rollout_gs"] * 0.874
    w_train_ideal = b4["w_train_gs"]
    w_tot_ideal = w_roll_ideal + w_train_ideal

    sleep_70b_bf16 = [r for r in colocated_sleep_wake_latency() if "70B" in r["config"] and "BF16" in r["config"]][0]
    sync_70b = [r for r in weight_sync_analysis() if r["model"] == "70B"][0]
    mit = {r["strategy"]: r["eff_util_pct"] / 100.0 for r in rollout_mitigation_comparison()}

    u_sync = mit["纯同步 FIFO (32K 上限)"]
    u_pr4 = mit["Partial Rollout (4K 切片)"]

    t_coloc_train = w_train_ideal / total_gpus
    t_coloc_switch = sleep_70b_bf16["sleep_l2_cycle_s"] + sync_70b["nvlink_hybrid_s"]

    # 1. Colocated Pure Sync
    t_coloc_sync_tot = (w_roll_ideal / (total_gpus * u_sync)) + t_coloc_train + t_coloc_switch
    eff_coloc_sync = w_tot_ideal / (total_gpus * t_coloc_sync_tot)

    # 2. Colocated + Partial Rollout (4K chunk)
    t_coloc_pr_tot = (w_roll_ideal / (total_gpus * u_pr4)) + t_coloc_train + t_coloc_switch
    eff_coloc_pr = w_tot_ideal / (total_gpus * t_coloc_pr_tot)

    # 3. Disaggregated Static 128R:128T + Async 1-Step + FP8 Bucketed IB Sync
    t_disagg_sync = sync_70b["ib_fp8_bucket_s"]
    t_disagg_st_tot = max((w_roll_ideal / 0.874) / 128.0, w_train_ideal / 128.0) + t_disagg_sync
    eff_disagg_st = w_tot_ideal / (total_gpus * t_disagg_st_tot)

    # 4. Disaggregated Elastic Optimal R:T + Async 1-Step + FP8 Bucketed IB Sync
    opt_r = int(b4["opt_split"].split("R:")[0])
    opt_t = total_gpus - opt_r
    t_disagg_opt_tot = max((w_roll_ideal / 0.874) / opt_r, w_train_ideal / opt_t) + t_disagg_sync
    eff_disagg_opt = w_tot_ideal / (total_gpus * t_disagg_opt_tot)

    cost_hr = total_gpus * H100_SXM["gpu_cost_hr_usd"]
    rows = []
    for name, t_step, eff, switch_s in [
        ("共置时分 + 纯同步 FIFO", t_coloc_sync_tot, eff_coloc_sync, t_coloc_switch),
        ("共置时分 + Partial Rollout (4K)", t_coloc_pr_tot, eff_coloc_pr, t_coloc_switch),
        ("训推分离 静态 128R:128T + 异步", t_disagg_st_tot, eff_disagg_st, t_disagg_sync),
        ("训推分离 弹性最优配比 + 异步", t_disagg_opt_tot, eff_disagg_opt, t_disagg_sync),
    ]:
        steps_hr = 3600.0 / t_step
        usd_per_step = cost_hr / steps_hr
        rows.append({
            "arch": name,
            "step_wall_s": round(t_step, 1),
            "switch_sync_s": round(switch_s, 2),
            "gpu_eff_pct": round(eff * 100.0, 1),
            "steps_per_hr": round(steps_hr, 1),
            "usd_per_step": round(usd_per_step, 2),
        })
    return rows


# ---------------------------------------------------------------------------
# 3. Parameter Weight Hot-Sync (Training -> Inference Engine)
# ---------------------------------------------------------------------------
def weight_sync_analysis(
    m_replicas: int = 16,
    step_s_short: float = 120.0,
    step_s_long: float = 300.0,
) -> list[dict]:
    """Model weight transfer & resharding time across 32B / 70B / 671B and 5 transport paths.

    Includes FSDP AllGather over IB (training side), per-TP-rank NCCL broadcast to M_replicas
    (tree factor 1 + 0.12*log2(M)), and per-tensor serialization/CUDA pointer update metadata overhead.
    """
    ib = H100_SXM["ib_400g_eff_gb_s"]
    nv = H100_SXM["nvlink_eff_gb_s"]
    tree_factor = 1.0 + 0.12 * math.log2(max(2, m_replicas))

    rows = []
    for mkey in ("32B", "70B", "671B"):
        m = MODELS[mkey]
        tp = m["rollout_tp"]
        w_bf16_gb = m["bf16_gib"] * GIB_TO_GB
        w_fp8_gb = m["fp8_gib"] * GIB_TO_GB
        w_lora_gb = m["lora_gib"] * GIB_TO_GB
        # Metadata + tensor load/dispatch overhead (~0.4 ms per tensor unbucketed, 0.08 ms bucketed)
        meta_full_s = m["num_tensors"] * 0.0004
        meta_bkt_s = min(1.5, m["num_tensors"] * 0.00008 + 0.25)

        # 1. Object storage relay (10 GB/s cluster agg write + 12 GB/s read + 2.0s meta)
        s3_s = w_bf16_gb / 10.0 + w_bf16_gb / 12.0 + 2.0

        # 2. Full BF16 400G IB/RoCE NCCL Broadcast:
        #    FSDP AllGather across training DP over IB + TP-rank broadcast over 400G IB + tensor metadata
        per_rank_bf16_gb = w_bf16_gb / tp
        fsdp_gather_ib_s = (w_bf16_gb / (tp * ib)) * 0.90  # AllGather across DP ranks
        bcast_bf16_s = (per_rank_bf16_gb / ib) * tree_factor
        ib_bf16_s = fsdp_gather_ib_s + bcast_bf16_s + meta_full_s + 0.45

        # 3. FP8 Cast-on-Fly + 16-Bucket Pipelined Streaming over 400G IB/RoCE:
        #    Overlaps FSDP gather & FP8 quant behind IB broadcast across 16 buckets
        per_rank_fp8_gb = w_fp8_gb / tp
        ib_fp8_bucket_s = (fsdp_gather_ib_s / 16.0) + (per_rank_fp8_gb / ib) * (1.0 + 0.08 * math.log2(max(2, m_replicas))) + meta_bkt_s

        # 4. Colocated NVLink 3D-HybridEngine Resharding:
        #    TP<=8 stays inside NVLink domain (360 GB/s) + cross-node FSDP gather overlapped;
        #    671B EP=16 spans 2 nodes over 42 GB/s IB + 15.6K expert tensor packing
        if tp <= 8:
            nvlink_s = (per_rank_bf16_gb / nv) * 2.2 + (per_rank_bf16_gb / (ib * 4.0)) + 0.35
        else:
            # Colocated 2-node EP=16: half intra-node NVLink + half 1-hop IB, no remote broadcast fan-out
            nvlink_s = (per_rank_fp8_gb * 0.5 / nv) + (per_rank_fp8_gb * 0.5 / ib) * 1.25 + 1.10

        # 5. Rank-64 LoRA Delta Sync over IB
        lora_s = (w_lora_gb / ib) * tree_factor + 0.06

        rows.append({
            "model": mkey,
            "bf16_gib": m["bf16_gib"],
            "fp8_gib": m["fp8_gib"],
            "rollout_tp": tp,
            "s3_ckpt_s": round(s3_s, 2),
            "ib_bf16_full_s": round(ib_bf16_s, 2),
            "ib_fp8_bucket_s": round(ib_fp8_bucket_s, 2),
            "nvlink_hybrid_s": round(nvlink_s, 2),
            "lora_delta_s": round(lora_s, 3),
            "tax_s3_120s_pct": round(s3_s / (step_s_short + s3_s) * 100.0, 1),
            "tax_ib_bf16_120s_pct": round(ib_bf16_s / (step_s_short + ib_bf16_s) * 100.0, 1),
            "tax_ib_fp8_120s_pct": round(ib_fp8_bucket_s / (step_s_short + ib_fp8_bucket_s) * 100.0, 1),
            "tax_nvlink_120s_pct": round(nvlink_s / (step_s_short + nvlink_s) * 100.0, 1),
            "tax_ib_fp8_300s_pct": round(ib_fp8_bucket_s / (step_s_long + ib_fp8_bucket_s) * 100.0, 1),
        })
    return rows


# ---------------------------------------------------------------------------
# 4. Verifier Sandbox Timeout Storm & Train-Infer Logprob Mismatch
# ---------------------------------------------------------------------------
def verifier_sandbox_queuing(
    tasks_per_step: int = 2048,
    workers: int = 128,
    normal_ms: float = 80.0,
    timeout_caps_s: tuple[float, ...] = (10.0, 3.0),
    trials: int = 250,
    seed: int = 20262904,
) -> list[dict]:
    """Simulate code-execution verifier pool wall-time under infinite-loop / timeout storms."""
    rng = random.Random(seed)
    rows = []
    for cap_s in timeout_caps_s:
        for p_to in (0.0, 0.01, 0.02, 0.05, 0.10):
            walls = []
            mean_svcs = []
            for _ in range(trials):
                w_loads = [0.0] * workers
                tot_svc = 0.0
                for _t in range(tasks_per_step):
                    if rng.random() < p_to:
                        d = cap_s
                    else:
                        d = (normal_ms / 1000.0) * math.exp(rng.gauss(-0.08, 0.40))
                    tot_svc += d
                    idx = min(range(workers), key=w_loads.__getitem__)
                    w_loads[idx] += d
                walls.append(max(w_loads))
                mean_svcs.append(tot_svc / tasks_per_step)
            avg_wall = statistics.fmean(walls)
            p99_wall = sorted(walls)[int(0.99 * len(walls))]
            rows.append({
                "timeout_cap_s": cap_s,
                "p_timeout_pct": round(p_to * 100.0, 1),
                "mean_svc_ms": round(statistics.fmean(mean_svcs) * 1000.0, 1),
                "mean_wall_s": round(avg_wall, 2),
                "p99_wall_s": round(p99_wall, 2),
                "inflation_vs_clean": round(avg_wall / (tasks_per_step * (normal_ms / 1000.0) / workers), 2),
            })
    return rows


def logprob_mismatch_ess(
    n_seqs: int = 2000,
    clip_eps: float = 0.20,
    seed: int = 20262905,
) -> list[dict]:
    """Quantify heavy-tailed Train-Infer logprob discrepancy on clipping & ESS.

    Models per-token discrepancy delta_t = log pi_train - log pi_infer as a 2-component mixture:
      (1 - p_fork) * N(0, sig_base^2) + p_fork * N(0, sig_fork^2)
    capturing quiet tokens plus high-entropy fork tokens where FP8 quantization or MoE router
    flips produce large logit jumps.
    """
    rng = random.Random(seed)
    scenarios = [
        ("BF16 训 / BF16 推 (核函数微差)", 0.008, 0.005, 0.08, 4096),
        ("BF16 训 / FP8 推 (4K 序列)", 0.020, 0.040, 0.26, 4096),
        ("BF16 训 / FP8 推 (16K 长思维链)", 0.020, 0.040, 0.26, 16384),
        ("MoE 路由/RoPE 失配 (8K 序列)", 0.035, 0.080, 0.45, 8192),
    ]
    rows = []
    for label, sig_base, p_fork, sig_fork, seq_len in scenarios:
        # Sample 40,000 tokens for token-level clipping, TIS ESS, and Schulman k3 KL surrogate
        tok_deltas = [
            rng.gauss(0.0, sig_fork) if rng.random() < p_fork else rng.gauss(0.0, sig_base)
            for _ in range(40000)
        ]
        tok_ratios = [math.exp(d) for d in tok_deltas]
        tok_clip_pct = sum(1 for r in tok_ratios if abs(r - 1.0) > clip_eps) / len(tok_ratios) * 100.0
        tis_ws = [min(2.0, r) for r in tok_ratios]
        ess_tok_pct = ((sum(tis_ws) ** 2) / (len(tis_ws) * sum(w * w for w in tis_ws))) * 100.0
        k3_kl = statistics.fmean(math.exp(-d) - 1.0 + d for d in tok_deltas)

        # Effective per-token std & sequence-level log-sum std (CLT over seq_len tokens)
        var_tok = (1.0 - p_fork) * (sig_base ** 2) + p_fork * (sig_fork ** 2)
        sig_eff = math.sqrt(var_tok)
        sig_seq = sig_eff * math.sqrt(seq_len)

        log_ws = [rng.gauss(0.0, sig_seq) for _ in range(n_seqs)]
        m_lw = max(log_ws)
        ws = [math.exp(x - m_lw) for x in log_ws]
        ess_seq_pct = ((sum(ws) ** 2) / (n_seqs * sum(w * w for w in ws))) * 100.0

        rows.append({
            "scenario": label,
            "sigma_eff": round(sig_eff, 4),
            "seq_len": seq_len,
            "tok_clip_pct": round(tok_clip_pct, 2),
            "sig_seq": round(sig_seq, 2),
            "seq_is_ess_pct": round(ess_seq_pct, 2),
            "tok_tis_ess_pct": round(ess_tok_pct, 2),
            "k3_kl_drift_tok": round(k3_kl, 5),
        })
    return rows


# ---------------------------------------------------------------------------
# 5. Illustrative 256xH100 70B GRPO Compound Incident Simulation
# ---------------------------------------------------------------------------
@dataclass
class IncidentPhase:
    phase: str
    l_mean: int
    split_mode: str
    step_wall_s: float
    verifier_s: float
    sync_s: float
    gpu_eff_pct: float
    kl_nats: float
    status: str


def compound_incident_simulation() -> list[IncidentPhase]:
    """Illustrative 4-phase incident on a 256xH100 70B BF16 GRPO reasoning RL job (1,024 seqs/step)."""
    bal = {r["l_mean"]: r for r in disaggregated_rt_balance(total_gpus=256)}
    sync_70b = [r for r in weight_sync_analysis() if r["model"] == "70B"][0]
    ver_map = {(r["timeout_cap_s"], r["p_timeout_pct"]): r["mean_wall_s"] for r in verifier_sandbox_queuing()}

    # Phase 1: Step 1-50, L_mean=2048, static 128R:128T, clean verifier, BF16 IB sync
    p1_ver = ver_map[(10.0, 0.0)]
    p1_sync = sync_70b["ib_bf16_full_s"]
    p1_step = bal[2048]["static_step_s"] + p1_ver + p1_sync
    w2 = bal[2048]["w_rollout_gs"] * 0.874 + bal[2048]["w_train_gs"]
    p1_eff = w2 / (256.0 * p1_step) * 100.0

    # Phase 2: Step 51-120, CoT grows to L_mean=8192, static 128R:128T starves Train pool
    p2_ver = ver_map[(10.0, 1.0)]
    p2_sync = sync_70b["ib_bf16_full_s"]
    p2_step = bal[8192]["static_step_s"] + p2_ver + p2_sync
    w8 = bal[8192]["w_rollout_gs"] * 0.874 + bal[8192]["w_train_gs"]
    p2_eff = w8 / (256.0 * p2_step) * 100.0

    # Phase 3: Step 121-160, code verifier 5% timeout storm (10s cap) + FP8 rollout mismatch (+20% retry/oversample)
    p3_ver = ver_map[(10.0, 5.0)]
    p3_sync = sync_70b["ib_bf16_full_s"]
    p3_step = bal[8192]["static_step_s"] * 1.20 + p3_ver + p3_sync
    p3_eff = w8 / (256.0 * p3_step) * 100.0

    # Phase 4: Step 161+, mitigated: elastic optimal R:T at 8K, 3s verifier cap (5% timeout),
    # FP8 bucketed streaming sync + Token-level TIS
    p4_ver = ver_map[(3.0, 5.0)]
    p4_sync = sync_70b["ib_fp8_bucket_s"]
    p4_step = bal[8192]["opt_step_s"] + p4_ver + p4_sync
    p4_eff = w8 / (256.0 * p4_step) * 100.0

    return [
        IncidentPhase("P1 基线稳态 (Step 1-50)", 2048, "静态 128R:128T", round(p1_step, 1), p1_ver, p1_sync, round(p1_eff, 1), 0.04, "健康"),
        IncidentPhase("P2 思维链增长 (Step 51-120)", 8192, "静态 128R:128T", round(p2_step, 1), p2_ver, p2_sync, round(p2_eff, 1), 0.08, "训练池严重饥饿"),
        IncidentPhase("P3 沙箱风暴+失配 (Step 121-160)", 8192, "静态 128R:128T", round(p3_step, 1), p3_ver, p3_sync, round(p3_eff, 1), 0.34, "KL 激增+超时"),
        IncidentPhase("P4 治理回稳 (Step 161+)", 8192, bal[8192]["opt_split"] + " 弹性", round(p4_step, 1), p4_ver, p4_sync, round(p4_eff, 1), 0.06, "恢复稳态"),
    ]


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    # 1. CoT distribution calibration: mean in [2000, 4000], P99 in [15000, 32768]
    dist = cot_distribution_summary()
    assert 2000.0 <= dist["mean"] <= 4000.0, f"mean out of range: {dist['mean']}"
    assert 15000 <= dist["p99"] <= 32768, f"P99 out of range: {dist['p99']}"

    # 2. Bubble worsens monotonically with replica count
    sweep = rollout_scale_bubble_sweep(trials=80)
    assert sweep[-1]["cb_gpu_bubble_pct"] > sweep[0]["cb_gpu_bubble_pct"], "bubble must grow with replica count"
    assert sweep[3]["cb_gpu_bubble_pct"] >= 65.0, f"expected >=65% bubble at N=1024, got {sweep[3]['cb_gpu_bubble_pct']}"

    # 3. Mitigation ordering: Async > Partial 4K > Partial 8K > LPT > Pure Sync
    mit = rollout_mitigation_comparison(trials=80)
    utils = [r["eff_util_pct"] for r in mit]
    assert utils[4] > utils[3] > utils[2] > utils[1] > utils[0], f"unexpected utilization order: {utils}"

    # 4. DAPO oversampling strictly increases with p_trivial
    dapo = dapo_dynamic_sampling_tax()
    assert dapo[-1]["oversample_factor"] == 4.0 and dapo[3]["oversample_factor"] == 2.0

    # 5. Sleep L2 faster than Sleep L1 across all configs
    sw = colocated_sleep_wake_latency()
    for r in sw:
        assert r["sleep_l2_cycle_s"] < r["sleep_l1_cycle_s"], f"L2 should beat L1 for {r['config']}"
        assert r["kv_headroom_gib"] > 0, f"negative KV headroom for {r['config']}"

    # 6. Optimal Rollout share increases strongly as CoT length grows 1K -> 16K
    bal = disaggregated_rt_balance()
    shares = [r["opt_r_share_pct"] for r in bal]
    assert shares == sorted(shares) and shares[-1] > shares[0] + 20.0, f"expected rising R share: {shares}"

    # 7. Weight sync ordering: S3 > IB BF16 > IB FP8 Bucket > NVLink > LoRA
    ws = weight_sync_analysis()
    for r in ws:
        assert r["s3_ckpt_s"] > r["ib_bf16_full_s"] > r["ib_fp8_bucket_s"] > r["nvlink_hybrid_s"] > r["lora_delta_s"], (
            f"unexpected sync order for {r['model']}: {r}"
        )

    # 8. Verifier 3s cap beats 10s cap under 5% timeout storm
    vq = {(r["timeout_cap_s"], r["p_timeout_pct"]): r["mean_wall_s"] for r in verifier_sandbox_queuing(trials=80)}
    assert vq[(10.0, 5.0)] > 2.0 * vq[(3.0, 5.0)], "3s cap must sharply cut 5% timeout storm wall time"

    # 9. Sequence-level IS ESS collapses at 16K FP8 while token-level TIS stays > 90%
    lp = logprob_mismatch_ess()
    fp8_16k = lp[2]
    assert fp8_16k["seq_is_ess_pct"] < 5.0 and fp8_16k["tok_tis_ess_pct"] > 90.0, f"unexpected ESS: {fp8_16k}"
    assert lp[1]["tok_clip_pct"] > lp[0]["tok_clip_pct"] and lp[3]["tok_clip_pct"] > lp[1]["tok_clip_pct"]

    # 10. Incident Phase 4 beats Phase 3 sharply in step wall time and GPU efficiency
    inc = compound_incident_simulation()
    assert inc[3].step_wall_s < inc[2].step_wall_s and inc[3].gpu_eff_pct > inc[2].gpu_eff_pct + 25.0

    print("SELFTEST PASS: all 10 RL post-training SRE invariants verified.")


def collect_all() -> dict:
    return {
        "cot_distribution": cot_distribution_summary(),
        "rollout_scale_sweep": rollout_scale_bubble_sweep(),
        "rollout_mitigations": rollout_mitigation_comparison(),
        "dapo_dynamic_sampling": dapo_dynamic_sampling_tax(),
        "colocated_sleep_wake": colocated_sleep_wake_latency(),
        "disaggregated_rt_balance": disaggregated_rt_balance(),
        "architecture_matrix": architecture_efficiency_matrix(),
        "weight_sync": weight_sync_analysis(),
        "verifier_queuing": verifier_sandbox_queuing(),
        "logprob_mismatch": logprob_mismatch_ess(),
        "incident_phases": [asdict(p) for p in compound_incident_simulation()],
    }


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        run_selftest()
        return 0

    data = collect_all()
    if "--json" in argv:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0

    print("=== 1a. Heavy-Tailed CoT Length Distribution (LogNormal mu=7.60, sigma=0.95, cap=32K) ===")
    d = data["cot_distribution"]
    print(f"  mean={d['mean']} | P50={d['p50']} | P90={d['p90']} | P95={d['p95']} | P99={d['p99']} "
          f"| P99/mean={d['p99_to_mean']}x | clip@32K={d['clip_rate_pct']}%")

    print("\n=== 1b. Synchronous Rollout Bubble vs Cluster Scale (64 seqs/replica, B_slot=32, 4xH100 70B BF16) ===")
    for r in data["rollout_scale_sweep"]:
        print(f"  N={r['n_seq']:4d} (R={r['r_replicas']:2d}) | E[L_max]={r['mean_l_max']:6.0f} "
              f"| lockstep_bubble={r['lockstep_bubble_pct']:4.1f}% | CB_barrier={r['cb_barrier_s']:5.1f}s "
              f"(mean_rep={r['cb_mean_rep_s']:4.1f}s) | CB_bubble={r['cb_gpu_bubble_pct']:4.1f}% (util={r['cb_gpu_util_pct']:4.1f}%)")

    print("\n=== 1c. Rollout Mitigation Strategies (N=1,024, R=16 replicas = 64 GPUs) ===")
    for r in data["rollout_mitigations"]:
        print(f"  {r['strategy']:26s} | eq_wall={r['eq_step_wall_s']:5.1f}s | bubble={r['bubble_pct']:4.1f}% "
              f"| eff_util={r['eff_util_pct']:4.1f}% | speedup={r['speedup_vs_sync']:.2f}x | {r['staleness_note']}")

    print("\n=== 1d. DAPO Dynamic Sampling Oversampling & Empty-DP-Rank Deadlock Risk (DP=8, 4 prompts/rank) ===")
    for r in data["dapo_dynamic_sampling"]:
        print(f"  p_trivial={r['p_trivial_pct']:4.1f}% | oversample={r['oversample_factor']:.2f}x "
              f"| P(any DP rank empty)={r['p_any_dp_empty_pct']:5.2f}%")

    print("\n=== 2a. Colocated Sleep/Wake PCIe Gen5 x16 (50 GB/s eff) Latency & KV Headroom ===")
    for r in data["colocated_sleep_wake"]:
        print(f"  {r['config']:30s} | infer={r['infer_shard_gib']:5.2f} GiB | train={r['train_shard_gib']:5.2f} GiB "
              f"| KV_free={r['kv_headroom_gib']:5.2f} GiB | L1={r['sleep_l1_cycle_s']:5.2f}s "
              f"| L2={r['sleep_l2_cycle_s']:5.2f}s (save {r['l1_vs_l2_saved_s']:4.2f}s)")

    print("\n=== 2b. Disaggregated Optimal R:T Split vs CoT Length (256xH100, 70B BF16 GRPO, 1,024 seqs/step) ===")
    for r in data["disaggregated_rt_balance"]:
        print(f"  L_mean={r['l_mean']:5d} ({r['rollout_tps_gpu']:5.1f} tok/s/GPU) | W_roll={r['w_rollout_gs']:6.0f} | W_train={r['w_train_gs']:6.0f} "
              f"| opt={r['opt_split']} ({r['opt_r_share_pct']:4.1f}% R, {r['opt_step_s']:5.1f}s, eff={r['opt_eff_pct']:4.1f}%) "
              f"| static 128R:128T={r['static_step_s']:5.1f}s (eff={r['static_eff_pct']:4.1f}%, loss={r['static_starvation_loss_pct']:4.1f}pp, {r['static_bottleneck']})")

    print("\n=== 2c. Architecture End-to-End GPU-Hour Efficiency Matrix (256xH100, 70B BF16, L_mean=4K, N=1,024) ===")
    for r in data["architecture_matrix"]:
        print(f"  {r['arch']:30s} | step={r['step_wall_s']:5.1f}s | switch/sync={r['switch_sync_s']:4.2f}s "
              f"| eff={r['gpu_eff_pct']:4.1f}% | steps/hr={r['steps_per_hr']:5.1f} | ${r['usd_per_step']:6.2f}/step")

    print("\n=== 3. Weight Hot-Sync Latency & Sync Tax (M=16 replicas, 120s / 300s step) ===")
    for r in data["weight_sync"]:
        print(f"  {r['model']:4s} (BF16={r['bf16_gib']:7.2f} GiB, TP={r['rollout_tp']:2d}) | S3={r['s3_ckpt_s']:6.2f}s ({r['tax_s3_120s_pct']:4.1f}%) "
              f"| IB_BF16={r['ib_bf16_full_s']:5.2f}s ({r['tax_ib_bf16_120s_pct']:4.1f}%) "
              f"| IB_FP8_bkt={r['ib_fp8_bucket_s']:5.2f}s ({r['tax_ib_fp8_120s_pct']:4.1f}%@120s / {r['tax_ib_fp8_300s_pct']:4.1f}%@300s) "
              f"| NVLink={r['nvlink_hybrid_s']:5.2f}s ({r['tax_nvlink_120s_pct']:4.1f}%) | LoRA={r['lora_delta_s']:.3f}s")

    print("\n=== 4a. Code-Execution Verifier Sandbox Timeout Storm (2,048 tasks, 128 workers, 80ms normal) ===")
    for r in data["verifier_queuing"]:
        print(f"  cap={r['timeout_cap_s']:4.1f}s | p_to={r['p_timeout_pct']:4.1f}% | mean_svc={r['mean_svc_ms']:6.1f}ms "
              f"| wall={r['mean_wall_s']:5.2f}s (P99={r['p99_wall_s']:5.2f}s) | inflation={r['inflation_vs_clean']:.2f}x")

    print("\n=== 4b. Train-Infer Logprob Mismatch: Clipping & ESS Decay ===")
    for r in data["logprob_mismatch"]:
        print(f"  {r['scenario']:30s} | sig_eff={r['sigma_eff']:.4f} | tok_clip={r['tok_clip_pct']:5.2f}% "
              f"| sig_seq={r['sig_seq']:4.2f} | Seq-IS ESS={r['seq_is_ess_pct']:5.2f}% | Tok-TIS ESS={r['tok_tis_ess_pct']:5.2f}% "
              f"| k3_KL/tok={r['k3_kl_drift_tok']:.5f}")

    print("\n=== 5. Illustrative 256xH100 70B GRPO Compound Incident (4 Phases) ===")
    for p in data["incident_phases"]:
        print(f"  {p['phase']:28s} | L={p['l_mean']:4d} | {p['split_mode']:16s} | step={p['step_wall_s']:5.1f}s "
              f"(ver={p['verifier_s']:4.2f}s, sync={p['sync_s']:4.2f}s) | eff={p['gpu_eff_pct']:4.1f}% | KL={p['kl_nats']:.2f} | {p['status']}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
