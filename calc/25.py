#!/usr/bin/env python3
"""Reproducible arithmetic & statistical simulations for AI-25 (GPU Production Runbook).

Covers:
1. Incident response & mitigation latency distributions (Monte Carlo + analytical):
   - Four-stage pipeline: Detection (DCGM cadence aliasing + Prometheus scrape + alert window),
     Triage (structured first-check triplet vs ad-hoc search), Decision (pre-authorized binary
     gate vs manual escalation), and Mitigation (switchover/drain/reload);
   - Three scenarios: Ad-hoc (30s DCGM, manual), Runbook Tri-Authority (10s DCGM, pre-auth),
     and Probe-Suicide / Control-Plane Amplification;
   - Monthly 99.9% SLO error-budget consumption (43.2 min/month).
2. Binary decision break-even thresholds (on-call binary gates):
   - Preserve forensic state vs immediate cordon/drain (hold time limit T_hold* by blast radius);
   - KV cache preemption RECOMPUTE vs CPU SWAP crossover context length S* (70B BF16 & FP8
     on 4xH100 SXM, PCIe Gen5 x16 45 GB/s, plus default 4 GiB swap-space capacity check);
   - Speculative decoding / MTP live step-down vs disable K=0 gate;
   - In-place app restart vs node drain/reboot hardware posterior probability threshold p_hw*.
3. Victim selection & switchover latency model:
   - Weighted victim damage score J_victim across 4 workload classes;
   - End-to-end switchover time breakdown across 5 modes on 4xH100 Llama 3.1 70B
     (Cold Object-Store Rebuild, Local NVMe Rebuild, vLLM Sleep Level 2, vLLM Sleep Level 1,
     and Thin Warm Standby Gateway Shift);
   - Streaming SSE mid-response truncation rate under terminationGracePeriodSeconds = 30/60/120/300s.
4. Noisy binary decision-tree maximum-depth algorithmic correction:
   - Prior fault distribution across M=16 GPU production root causes (informed by Meta Llama 3
     Table 5 hardware/software/network proportions + inference serving failure modes);
   - Shannon entropy H(P), Huffman expected noiseless depth, binary symmetric channel capacity
     C(eps) = 1 - H2(eps), and Burnashev-style confidence-corrected max depth D_max_corr(M, eps, delta);
   - Monte Carlo verification (N=10,000) of noisy Bayesian binary search (P50/P95 steps & accuracy).

Standard library only. All numbers cited in AI-25 prose and figures come from this script.
Run `python3 calc/25.py` for full tables or `python3 calc/25.py --selftest` for invariant checks.
"""

from __future__ import annotations

import heapq
import math
import random
import sys
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Hardware & Model Constants (aligned with AI-09, AI-15, AI-23)
# ---------------------------------------------------------------------------
LLAMA70B = {
    "bf16_weights_gib": 131.42,
    "fp8_weights_gib": 67.68,
    "kv_bytes_bf16": 327_680,  # 320 KiB/tok
    "kv_bytes_fp8": 163_840,   # 160 KiB/tok
    "layers": 80,
    "hidden_size": 8192,
}

H100_CLUSTER = {
    "pcie_gen5_eff_gb_s": 45.0,          # contiguous PCIe Gen5 x16 DMA per GPU (e.g. Sleep L1 weights)
    "kv_scatter_swap_gb_s_per_gpu": 2.0, # scattered 80-layer 16-tok PagedAttention swap/GPU under contention
    "kv_swap_sync_ms": 120.0,            # CPU block-table alloc + stream barrier + scheduler sync
    "nvme_load_gb_s": 6.5,               # local NVMe raid weight load per node (4 GPUs share)
    "obj_store_gb_s": 1.2,               # object store network pull per node
    # Exact 4xH100 prefill throughput: 4*989*0.50 TFLOPS / (2*70.55e9) = 14,018 tok/s (BF16)
    # and 4*1979*0.45 TFLOPS / (2*70.55e9) = 25,245 tok/s (FP8)
    "prefill_eff_tok_s_bf16": 14_018.0,
    "prefill_eff_tok_s_fp8": 25_245.0,
    "attn_eff_tflops_4gpu_bf16": 1_200.0,
    "attn_eff_tflops_4gpu_fp8": 1_800.0,
    "slo_999_monthly_min": 43.2,         # 30 days * 24h * 60m * 0.001
}


def percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile on a pre-sorted list (p in [0, 100])."""
    if not sorted_vals:
        raise ValueError("empty sample")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = k - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


# ---------------------------------------------------------------------------
# 1. Incident Response Time Distribution & DCGM Cadence Aliasing
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ResponseScenario:
    name: str
    dcgm_cadence_s: float
    prom_scrape_s: float
    alert_for_s: float
    triage_mu_ln: float
    triage_sigma_ln: float
    decision_mu_ln: float
    decision_sigma_ln: float
    mitigate_mu_ln: float
    mitigate_sigma_ln: float
    amplification_prob: float = 0.0
    amplification_extra_s: float = 0.0


SCENARIOS = [
    ResponseScenario(
        name="A. 无手册盲查 (DCGM 30s + 人工会商)",
        dcgm_cadence_s=30.0,
        prom_scrape_s=30.0,
        alert_for_s=120.0,
        triage_mu_ln=math.log(420.0),    # median ~7 min ad-hoc search
        triage_sigma_ln=0.60,
        decision_mu_ln=math.log(240.0),  # median ~4 min escalation
        decision_sigma_ln=0.55,
        mitigate_mu_ln=math.log(260.0),  # cold rebuild / manual drain
        mitigate_sigma_ln=0.45,
        amplification_prob=0.15,
        amplification_extra_s=360.0,
    ),
    ResponseScenario(
        name="B. 三分权手册 (DCGM 10s + 首查三联 + 预授权)",
        dcgm_cadence_s=10.0,
        prom_scrape_s=10.0,
        alert_for_s=30.0,
        triage_mu_ln=math.log(75.0),     # median 1.25 min structured triplet
        triage_sigma_ln=0.35,
        decision_mu_ln=math.log(35.0),   # pre-authorized binary gate
        decision_sigma_ln=0.30,
        mitigate_mu_ln=math.log(45.0),   # thin warm standby / Sleep L1 / step-down
        mitigate_sigma_ln=0.35,
        amplification_prob=0.02,
        amplification_extra_s=120.0,
    ),
    ResponseScenario(
        name="C. 探针自杀/控制面拥塞放大",
        dcgm_cadence_s=30.0,
        prom_scrape_s=30.0,
        alert_for_s=120.0,
        triage_mu_ln=math.log(540.0),
        triage_sigma_ln=0.65,
        decision_mu_ln=math.log(360.0),
        decision_sigma_ln=0.60,
        mitigate_mu_ln=math.log(540.0),  # repeated probe kill / API lock-out
        mitigate_sigma_ln=0.55,
        amplification_prob=0.45,
        amplification_extra_s=900.0,
    ),
]


def dcgm_aliasing_stats(cadence_s: float, scrape_s: float, alert_for_s: float, burst_s: float) -> dict:
    """Analytical detection delay and sub-cadence burst miss probability."""
    # Independent uniform arrival phase over [0, cadence] and [0, scrape]
    expected_det_s = 0.5 * cadence_s + 0.5 * scrape_s + alert_for_s
    worst_det_s = cadence_s + scrape_s + alert_for_s
    # Probability a pulse of duration burst_s falls strictly between two DCGM watch samples
    p_miss = max(0.0, 1.0 - burst_s / cadence_s)
    return {
        "cadence_s": cadence_s,
        "scrape_s": scrape_s,
        "alert_for_s": alert_for_s,
        "burst_s": burst_s,
        "expected_det_s": expected_det_s,
        "worst_det_s": worst_det_s,
        "p_miss": p_miss,
    }


def simulate_response_times(n_trials: int = 20_000, seed: int = 20261214) -> list[dict]:
    """Monte Carlo simulation of end-to-end mitigation latency (seconds)."""
    rng = random.Random(seed)
    results = []
    for sc in SCENARIOS:
        totals = []
        det_list, tri_list, dec_list, mit_list = [], [], [], []
        for _ in range(n_trials):
            t_det = rng.uniform(0.0, sc.dcgm_cadence_s) + rng.uniform(0.0, sc.prom_scrape_s) + sc.alert_for_s
            t_tri = rng.lognormvariate(sc.triage_mu_ln, sc.triage_sigma_ln)
            t_dec = rng.lognormvariate(sc.decision_mu_ln, sc.decision_sigma_ln)
            t_mit = rng.lognormvariate(sc.mitigate_mu_ln, sc.mitigate_sigma_ln)
            if rng.random() < sc.amplification_prob:
                t_mit += rng.expovariate(1.0 / sc.amplification_extra_s)
            det_list.append(t_det)
            tri_list.append(t_tri)
            dec_list.append(t_dec)
            mit_list.append(t_mit)
            totals.append(t_det + t_tri + t_dec + t_mit)
        totals.sort()
        det_list.sort()
        tri_list.sort()
        dec_list.sort()
        mit_list.sort()
        p50 = percentile(totals, 50)
        p90 = percentile(totals, 90)
        p95 = percentile(totals, 95)
        p99 = percentile(totals, 99)
        budget_s = H100_CLUSTER["slo_999_monthly_min"] * 60.0
        results.append({
            "name": sc.name,
            "det_p50": percentile(det_list, 50),
            "tri_p50": percentile(tri_list, 50),
            "dec_p50": percentile(dec_list, 50),
            "mit_p50": percentile(mit_list, 50),
            "p50_s": p50,
            "p90_s": p90,
            "p95_s": p95,
            "p99_s": p99,
            "p50_budget_pct": 100.0 * p50 / budget_s,
            "p95_budget_pct": 100.0 * p95 / budget_s,
        })
    return results


# ---------------------------------------------------------------------------
# 2. Binary Decision Break-Even Thresholds
# ---------------------------------------------------------------------------
def forensic_hold_threshold_s(
    blast_fraction: float,
    cluster_gpu_cost_per_min: float,
    sla_penalty_per_min_full: float,
    delta_recur_prob: float,
    recur_cost_usd: float,
) -> float:
    """Maximum rational seconds to hold a bad node for forensic capture before immediate drain.

    T_hold* (s) = 60 * (delta_recur_prob * recur_cost_usd) / loss_per_min
    where loss_per_min = blast_fraction * (cluster_gpu_cost_per_min + sla_penalty_per_min_full).
    """
    loss_per_min = blast_fraction * (cluster_gpu_cost_per_min + sla_penalty_per_min_full)
    if loss_per_min <= 0:
        return float("inf")
    return 60.0 * (delta_recur_prob * recur_cost_usd) / loss_per_min


def kv_preemption_times_ms(ctx_tokens: int, precision: str = "bf16", tp: int = 4) -> dict:
    """Compare RECOMPUTE vs CPU SWAP round-trip time (ms) for one preempted request of length S.

    - SWAP round-trip: D2H offload + H2D reload of scattered 80-layer 16-tok PagedAttention blocks
      across TP GPUs (effective 2.0 GB/s per GPU under host DDR5/PCIe contention) plus fixed
      120 ms host page-pinning & scheduler synchronization barrier.
    - RECOMPUTE: linear projection prefill time + quadratic attention FLOPs across 4xH100.
    """
    if precision == "bf16":
        kv_bytes_per_tok = LLAMA70B["kv_bytes_bf16"]
        prefill_tok_s = H100_CLUSTER["prefill_eff_tok_s_bf16"]
        attn_tflops = H100_CLUSTER["attn_eff_tflops_4gpu_bf16"]
    elif precision == "fp8":
        kv_bytes_per_tok = LLAMA70B["kv_bytes_fp8"]
        prefill_tok_s = H100_CLUSTER["prefill_eff_tok_s_fp8"]
        attn_tflops = H100_CLUSTER["attn_eff_tflops_4gpu_fp8"]
    else:
        raise ValueError(f"unknown precision {precision}")

    total_kv_bytes = ctx_tokens * kv_bytes_per_tok
    total_kv_gib = total_kv_bytes / (1024 ** 3)
    agg_swap_bytes_s = tp * H100_CLUSTER["kv_scatter_swap_gb_s_per_gpu"] * 1e9
    swap_ms = (2.0 * total_kv_bytes / agg_swap_bytes_s) * 1000.0 + H100_CLUSTER["kv_swap_sync_ms"]

    # Recompute: linear time + quadratic attention time (4 * L * H * S^2 FLOPs)
    linear_ms = (ctx_tokens / prefill_tok_s) * 1000.0
    attn_flops = 4.0 * LLAMA70B["layers"] * LLAMA70B["hidden_size"] * (ctx_tokens ** 2)
    attn_ms = (attn_flops / (attn_tflops * 1e12)) * 1000.0
    recomp_ms = linear_ms + attn_ms

    # Default vLLM swap_space = 4 GiB per GPU -> 4 * tp GiB aggregate, or 4 GiB if tp=1
    default_swap_per_gpu_gib = 4.0
    req_kv_per_gpu_gib = total_kv_gib / tp
    max_reqs_default_4gib = int(math.floor(default_swap_per_gpu_gib / req_kv_per_gpu_gib))

    return {
        "ctx_tokens": ctx_tokens,
        "precision": precision,
        "kv_gib": total_kv_gib,
        "swap_ms": swap_ms,
        "recomp_ms": recomp_ms,
        "winner": "SWAP" if swap_ms < recomp_ms else "RECOMPUTE",
        "max_reqs_in_4gib_per_gpu": max_reqs_default_4gib,
    }


def find_swap_recompute_crossover(precision: str = "bf16", tp: int = 4) -> int:
    """Binary search context length S* where SWAP becomes strictly faster than RECOMPUTE."""
    lo, hi = 256, 262_144
    while lo < hi:
        mid = (lo + hi) // 2
        res = kv_preemption_times_ms(mid, precision=precision, tp=tp)
        if res["swap_ms"] < res["recomp_ms"]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def restart_vs_evict_threshold(t_restart_s: float, t_evict_s: float) -> float:
    """Break-even hardware-fault posterior probability p_hw* where immediate evict beats restart-first.

    Expected downtime of restart-first: E[T_rf] = t_restart + p_hw * t_evict
    Expected downtime of immediate evict: E[T_ev] = t_evict
    Immediate evict wins iff t_evict <= t_restart + p_hw * t_evict
      => p_hw >= 1 - t_restart / t_evict.
    Wait: if restart fails with prob p_hw, we pay BOTH t_restart AND t_evict,
    whereas immediate evict pays only t_evict!
    Wait: if software fault (prob 1 - p_hw), restart-first pays t_restart (< t_evict).
    So E[T_rf] = (1 - p_hw) * t_restart + p_hw * (t_restart + t_evict) = t_restart + p_hw * t_evict.
    Setting t_restart + p_hw * t_evict = t_evict => p_hw* = 1 - t_restart / t_evict.
    """
    if t_evict_s <= 0:
        raise ValueError("t_evict_s must be positive")
    return max(0.0, min(1.0, 1.0 - t_restart_s / t_evict_s))


# ---------------------------------------------------------------------------
# 3. Victim Selection & Switchover Latency Model + SSE Drain Truncation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VictimCandidate:
    name: str
    tier_weight: float       # 1=batch/spot, 2=P2 infer, 3=P1 infer, 5=P0 core
    inflight_tokens_k: float # active KV tokens (in thousands)
    gpus: int
    progress_loss_min: float # lost compute minutes if evicted now
    rewarm_s: float          # time to restore prefix/state after restart


VICTIM_CANDIDATES = [
    VictimCandidate("离线批处理 / 潮汐微调 (无检查点刚过)", tier_weight=1.0, inflight_tokens_k=0.0, gpus=8, progress_loss_min=4.0, rewarm_s=20.0),
    VictimCandidate("低优 P2 短文本推理副本 (低并发)", tier_weight=2.0, inflight_tokens_k=48.0, gpus=4, progress_loss_min=0.3, rewarm_s=18.0),
    VictimCandidate("P1 长上下文 Agent 副本 (32K 满载)", tier_weight=3.5, inflight_tokens_k=512.0, gpus=4, progress_loss_min=2.5, rewarm_s=75.0),
    VictimCandidate("P0 核心在线对话主力副本 (热前缀)", tier_weight=5.0, inflight_tokens_k=384.0, gpus=4, progress_loss_min=1.5, rewarm_s=95.0),
]


def score_victims() -> list[dict]:
    """Compute normalized victim damage score J_victim (lower = safer to evict first).

    J_victim = 12*tier + 0.15*(inflight_k/gpus) + 2.5*progress_loss_min + 0.12*rewarm_s
    """
    rows = []
    for c in VICTIM_CANDIDATES:
        kv_density = c.inflight_tokens_k / c.gpus
        score = 12.0 * c.tier_weight + 0.15 * kv_density + 2.5 * c.progress_loss_min + 0.12 * c.rewarm_s
        rows.append({
            "name": c.name,
            "tier": c.tier_weight,
            "kv_k_per_gpu": kv_density,
            "progress_loss_min": c.progress_loss_min,
            "rewarm_s": c.rewarm_s,
            "score": score,
        })
    rows.sort(key=lambda r: r["score"])
    return rows


def switchover_modes_table(precision: str = "fp8") -> list[dict]:
    """End-to-end victim switchover breakdown (s) for 4xH100 Llama 3.1 70B."""
    weights_gib = LLAMA70B["fp8_weights_gib"] if precision == "fp8" else LLAMA70B["bf16_weights_gib"]
    weights_gb = weights_gib * (1024 ** 3) / 1e9
    # PCIe Gen5 H2D across 4 GPUs in parallel (weights sharded TP=4)
    pcie_reload_s = weights_gb / (4.0 * H100_CLUSTER["pcie_gen5_eff_gb_s"]) + 2.0
    nvme_load_s = weights_gb / H100_CLUSTER["nvme_load_gb_s"]
    obj_pull_s = weights_gb / H100_CLUSTER["obj_store_gb_s"]

    modes = [
        {
            "mode": "1. 对象存储冷启重建",
            "route_s": 5.0,
            "drain_s": 30.0,
            "load_s": obj_pull_s,
            "graph_s": 42.0,
            "rewarm_s": 25.0,
        },
        {
            "mode": "2. 本地 NVMe 预热重建",
            "route_s": 5.0,
            "drain_s": 30.0,
            "load_s": nvme_load_s,
            "graph_s": 38.0,
            "rewarm_s": 20.0,
        },
        {
            "mode": "3. vLLM Sleep L2 唤醒 (重载权重)",
            "route_s": 3.0,
            "drain_s": 15.0,
            "load_s": nvme_load_s,
            "graph_s": 4.0,   # graphs retained / light realloc
            "rewarm_s": 15.0,
        },
        {
            "mode": "4. vLLM Sleep L1 唤醒 (CPU RAM 回写)",
            "route_s": 3.0,
            "drain_s": 15.0,
            "load_s": pcie_reload_s,
            "graph_s": 1.5,
            "rewarm_s": 12.0,
        },
        {
            "mode": "5. 薄热备池网关切流",
            "route_s": 3.0,
            "drain_s": 0.0,   # old pod drains asynchronously while new traffic shifts immediately
            "load_s": 0.0,
            "graph_s": 0.0,
            "rewarm_s": 12.0,
        },
    ]
    for m in modes:
        m["total_s"] = m["route_s"] + m["drain_s"] + m["load_s"] + m["graph_s"] + m["rewarm_s"]
    baseline = modes[0]["total_s"]
    for m in modes:
        m["speedup_vs_cold"] = baseline / m["total_s"]
    return modes


def sse_drain_truncation_rates(grace_periods: tuple[int, ...] = (30, 60, 120, 300), n_reqs: int = 50_000, seed: int = 20261214) -> list[dict]:
    """Simulate mid-stream truncation rate under mixed chat + long-reasoning SSE workloads.

    Remaining generation time at SIGTERM:
      - 70% standard chat: Lognormal(median=12s, sigma=0.70)
      - 30% reasoning/agentic: Lognormal(median=55s, sigma=0.65)
    """
    rng = random.Random(seed)
    rem = []
    for _ in range(n_reqs):
        if rng.random() < 0.70:
            rem.append(rng.lognormvariate(math.log(12.0), 0.70))
        else:
            rem.append(rng.lognormvariate(math.log(55.0), 0.65))
    rem.sort()
    p50 = percentile(rem, 50)
    p95 = percentile(rem, 95)
    p99 = percentile(rem, 99)
    out = []
    for g in grace_periods:
        killed = sum(1 for t in rem if t > g)
        out.append({
            "grace_s": g,
            "truncated_pct": 100.0 * killed / n_reqs,
            "rem_p50_s": p50,
            "rem_p95_s": p95,
            "rem_p99_s": p99,
        })
    return out


# ---------------------------------------------------------------------------
# 4. Noisy Binary Decision-Tree Maximum-Depth Algorithmic Correction
# ---------------------------------------------------------------------------
# M=16 canonical GPU production root causes (2 core causes per symptom class across 8 classes)
# Prior weights informed by Meta Llama 3 hardware/software/network proportions + inference ops
ROOT_CAUSE_PRIORS = [
    ("GPU Xid 48/79/95 硬件掉卡", 0.14),
    ("KV Cache 耗尽触发 OOM/抢占雪崩", 0.13),
    ("重尾输出/长 Prefill 引发队列头阻", 0.11),
    ("Liveness 探针超时误杀自重启循环", 0.09),
    ("Token/并发限流桶或租户配额打满", 0.09),
    ("PD 分离 RDMA/NIXL KV 传输超时", 0.07),
    ("前缀缓存命中骤降/负载分布漂移", 0.06),
    ("GPU 功率/温度限频导致 SM 降频", 0.06),
    ("NCCL 通信域挂起或网口拥塞", 0.05),
    ("Kueue/调度器 Gang 死锁与碎片阻塞", 0.04),
    ("投机解码/MTP 接受率漂移倒挂", 0.04),
    ("FP8/INT4 量化累加精度漂移", 0.03),
    ("网关超时短于 Prefill 触发重试风暴", 0.03),
    ("引擎/推理链状态机失步致文法失效", 0.025),
    ("跨租户或幽灵块 KV 缓存污染", 0.02),
    ("静默数据损坏 (SDC) 或词表越界崩溃", 0.015),
]


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def shannon_entropy(probs: list[float]) -> float:
    return -sum(p * math.log2(p) for p in probs if p > 0)


def huffman_expected_depth(probs: list[float]) -> tuple[float, int]:
    """Exact optimal prefix-free binary tree expected depth & max depth."""
    heap: list[tuple[float, int, list[int]]] = [
        (p, i, [0]) for i, p in enumerate(probs)
    ]
    heapq.heapify(heap)
    uid = len(probs)
    while len(heap) > 1:
        p1, _, d1 = heapq.heappop(heap)
        p2, _, d2 = heapq.heappop(heap)
        merged = [x + 1 for x in d1] + [x + 1 for x in d2]
        heapq.heappush(heap, (p1 + p2, uid, merged))
        uid += 1
    depths = heap[0][2]
    # Match sorted probabilities (higher prob -> shallower depth)
    probs_sorted = sorted(probs, reverse=True)
    depths_sorted = sorted(depths)
    exp_d = sum(p * d for p, d in zip(probs_sorted, depths_sorted))
    return exp_d, max(depths_sorted)


def noisy_max_depth_calibration(
    m_causes: int = 16,
    eps_values: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25),
    delta: float = 0.01,
    n_mc: int = 10_000,
    seed: int = 20261214,
) -> list[dict]:
    """Compute theoretical Burnashev-style max-depth correction & Monte Carlo noisy binary search.

    Noiseless balanced tree depth: D0 = ceil(log2(M)).
    Under symmetric test error eps < 0.5, single-step channel capacity is C(eps) = 1 - H2(eps).
    Confidence-corrected maximum depth for misdiagnosis <= delta:
      D_max_corr = ceil((log2(M) + log2((1 - delta) / delta)) / C(eps))  for eps > 0, else D0.
    Also simulates Bayesian posterior-median binary search (Horstein algorithm) over M=16 causes
    stopping when max_i P(H_i | obs) >= 1 - delta (capped at D_max_corr + 10 for diagnostics).
    """
    probs = [w for _, w in ROOT_CAUSE_PRIORS]
    assert abs(sum(probs) - 1.0) < 1e-9
    h_p = shannon_entropy(probs)
    huff_exp, huff_max = huffman_expected_depth(probs)
    d0 = math.ceil(math.log2(m_causes))
    rng = random.Random(seed)
    cdf = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)

    rows = []
    for eps in eps_values:
        cap = 1.0 - binary_entropy(eps)
        if eps == 0.0:
            d_corr = d0
            exp_lb = h_p
        else:
            log_odds_target = math.log2((1.0 - delta) / delta)
            d_corr = math.ceil((math.log2(m_causes) + log_odds_target) / cap)
            exp_lb = h_p / cap

        # Monte Carlo Horstein Bayesian binary search
        steps_list = []
        correct = 0
        for _ in range(n_mc):
            u = rng.random()
            true_idx = 0
            for idx, c_val in enumerate(cdf):
                if u <= c_val:
                    true_idx = idx
                    break
            post = list(probs)
            step = 0
            max_cap = max(d_corr + 10, 40)
            while max(post) < 1.0 - delta and step < max_cap:
                # Partition causes into left set S with cumulative posterior closest to 0.5
                order = sorted(range(m_causes), key=lambda i: post[i], reverse=True)
                left_set = set()
                left_mass = 0.0
                for i in order:
                    if abs((left_mass + post[i]) - 0.5) <= abs(left_mass - 0.5):
                        left_set.add(i)
                        left_mass += post[i]
                if not left_set:
                    left_set.add(order[0])
                elif len(left_set) == m_causes:
                    left_set.remove(order[-1])

                truth_in_left = true_idx in left_set
                obs_left = truth_in_left if (rng.random() >= eps) else (not truth_in_left)
                step += 1

                if eps == 0.0:
                    for i in range(m_causes):
                        if (i in left_set) != obs_left:
                            post[i] = 0.0
                else:
                    for i in range(m_causes):
                        match = (i in left_set) == obs_left
                        post[i] *= (1.0 - eps) if match else eps
                total_p = sum(post)
                post = [x / total_p for x in post]

            pred = max(range(m_causes), key=lambda i: post[i])
            if pred == true_idx:
                correct += 1
            steps_list.append(step)

        steps_list.sort()
        rows.append({
            "eps": eps,
            "capacity_bits": cap,
            "h_p": h_p,
            "huff_exp": huff_exp,
            "huff_max": huff_max,
            "d0": d0,
            "exp_lb": exp_lb,
            "d_corr": d_corr,
            "mc_mean": sum(steps_list) / len(steps_list),
            "mc_p50": percentile(steps_list, 50),
            "mc_p95": percentile(steps_list, 95),
            "mc_acc_pct": 100.0 * correct / n_mc,
        })
    return rows


# ---------------------------------------------------------------------------
# Self-Test Invariants
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    # 1. Response time ordering: Runbook B << Ad-hoc A < Amplified C
    resp = simulate_response_times(n_trials=10_000)
    a, b, c = resp[0], resp[1], resp[2]
    assert b["p50_s"] < a["p50_s"] < c["p50_s"], f"unexpected P50 order: {resp}"
    assert b["p95_s"] < a["p95_s"] < c["p95_s"], f"unexpected P95 order: {resp}"
    assert b["p95_budget_pct"] < 20.0, f"Runbook P95 should stay well under 20% monthly budget: {b}"

    # DCGM aliasing sanity
    al30 = dcgm_aliasing_stats(30.0, 30.0, 60.0, 8.0)
    al10 = dcgm_aliasing_stats(10.0, 10.0, 30.0, 8.0)
    assert al30["p_miss"] > 0.70 and al10["p_miss"] < 0.25
    assert al10["expected_det_s"] < al30["expected_det_s"]

    # 2. Binary thresholds
    s_bf16 = find_swap_recompute_crossover("bf16", tp=4)
    s_fp8 = find_swap_recompute_crossover("fp8", tp=4)
    assert 4_000 < s_bf16 < 32_000, f"unexpected BF16 crossover {s_bf16}"
    assert 4_000 < s_fp8 < 32_000, f"unexpected FP8 crossover {s_fp8}"
    k4_bf16 = kv_preemption_times_ms(4096, "bf16", tp=4)
    assert k4_bf16["winner"] == "RECOMPUTE"
    k32_bf16 = kv_preemption_times_ms(32768, "bf16", tp=4)
    assert k32_bf16["winner"] == "SWAP"
    # Default 4 GiB swap per GPU on TP=1 holds only 3 requests of 4K BF16 (1.25 GiB each)
    assert kv_preemption_times_ms(4096, "bf16", tp=1)["max_reqs_in_4gib_per_gpu"] == 3

    # Forensic hold threshold shrinks strictly with blast radius
    t_small = forensic_hold_threshold_s(1 / 32, 14.0 / 60.0 * 32, 600.0, 0.30, 5000.0)
    t_large = forensic_hold_threshold_s(1.0, 14.0 / 60.0 * 32, 600.0, 0.30, 5000.0)
    assert t_small > 20.0 * t_large

    # Restart vs evict threshold
    assert abs(restart_vs_evict_threshold(45.0, 240.0) - (1.0 - 45.0 / 240.0)) < 1e-9

    # 3. Victim scoring & switchover times
    victims = score_victims()
    assert victims[0]["name"].startswith("离线批处理")
    assert victims[-1]["name"].startswith("P0")
    sw = switchover_modes_table("fp8")
    totals = [m["total_s"] for m in sw]
    assert totals[0] > totals[1] > totals[2] > totals[3] > totals[4], f"non-monotonic switchover: {totals}"
    assert sw[3]["speedup_vs_cold"] > 4.0 and sw[4]["speedup_vs_cold"] > 10.0

    # SSE drain truncation decreases monotonically with grace period
    trunc = sse_drain_truncation_rates((30, 60, 120, 300), n_reqs=10_000)
    pcts = [r["truncated_pct"] for r in trunc]
    assert pcts[0] > pcts[1] > pcts[2] > pcts[3]
    assert pcts[0] > 20.0 and pcts[-1] < 2.0

    # 4. Noisy max-depth calibration
    cal = noisy_max_depth_calibration(m_causes=16, eps_values=(0.0, 0.05, 0.15, 0.25), n_mc=3_000)
    assert cal[0]["d_corr"] == 4 and cal[0]["mc_acc_pct"] == 100.0
    assert cal[1]["d_corr"] < cal[2]["d_corr"] < cal[3]["d_corr"]
    for row in cal:
        assert row["mc_acc_pct"] >= 97.5, f"accuracy too low: {row}"

    print("SELFTEST PASS: all invariants verified.")


def print_report() -> None:
    print("=== 1. DCGM Cadence Aliasing & Detection Latency (8s transient burst) ===")
    for cad, scr, w in [(30.0, 30.0, 120.0), (15.0, 15.0, 60.0), (10.0, 10.0, 30.0), (5.0, 5.0, 15.0)]:
        st = dcgm_aliasing_stats(cad, scr, w, 8.0)
        print(
            f"  DCGM={cad:4.0f}s Scrape={scr:4.0f}s For={w:5.0f}s | "
            f"E[det]={st['expected_det_s']:5.1f}s Worst={st['worst_det_s']:5.1f}s | "
            f"P_miss(8s)={st['p_miss']*100:5.1f}%"
        )

    print("\n=== 2. End-to-End Incident Mitigation Latency Distribution (N=20,000) ===")
    for r in simulate_response_times():
        print(
            f"  {r['name']}\n"
            f"    Stage P50s: det={r['det_p50']:.1f}s tri={r['tri_p50']:.1f}s dec={r['dec_p50']:.1f}s mit={r['mit_p50']:.1f}s\n"
            f"    Total: P50={r['p50_s']:.1f}s ({r['p50_s']/60:.2f}m) | P90={r['p90_s']:.1f}s | "
            f"P95={r['p95_s']:.1f}s ({r['p95_s']/60:.2f}m, {r['p95_budget_pct']:.1f}% monthly 99.9% budget) | P99={r['p99_s']:.1f}s"
        )

    print("\n=== 3. Binary Decision Thresholds ===")
    print("  3a. Forensic Hold Limit T_hold* (32-GPU cluster @ $112/h, SLA loss $600/min full, dP_recur=0.30, C_recur=$5000):")
    for label, frac in [("单副本占 1/16 推理池 (已摘流仍占卡)", 1 / 16), ("单副本占 1/4 推理池", 1 / 4), ("同步训练整群停滞 (100%)", 1.0)]:
        th = forensic_hold_threshold_s(frac, 112.0 / 60.0, 600.0, 0.30, 5000.0)
        print(f"    {label}: T_hold* = {th:.1f} s ({th/60:.2f} min)")

    s_bf16 = find_swap_recompute_crossover("bf16", tp=4)
    s_fp8 = find_swap_recompute_crossover("fp8", tp=4)
    print(f"\n  3b. KV Preemption RECOMPUTE vs SWAP Crossover (Llama 3.1 70B, 4xH100 TP=4, PCIe5 45 GB/s/GPU):")
    print(f"    BF16 crossover S* = {s_bf16:,} tokens | FP8 crossover S* = {s_fp8:,} tokens")
    for s in [2048, 4096, 8192, 16384, 32768, 65536]:
        rb = kv_preemption_times_ms(s, "bf16", tp=4)
        rf = kv_preemption_times_ms(s, "fp8", tp=4)
        print(
            f"    S={s:6d} | BF16: KV={rb['kv_gib']:5.2f}GiB Recomp={rb['recomp_ms']:7.1f}ms Swap={rb['swap_ms']:6.1f}ms ({rb['winner']}) "
            f"[4GiB/GPU容{rb['max_reqs_in_4gib_per_gpu']}条] | "
            f"FP8: Recomp={rf['recomp_ms']:7.1f}ms Swap={rf['swap_ms']:6.1f}ms ({rf['winner']})"
        )
    print(f"    (Note: TP=1 BF16 4K KV=1.25 GiB -> default 4 GiB swap holds {kv_preemption_times_ms(4096, 'bf16', 1)['max_reqs_in_4gib_per_gpu']} reqs)")

    print("\n  3c. Restart-First vs Immediate-Evict Hardware Posterior Threshold p_hw*:")
    for label, tr, te in [("轻故障应用重启 vs NVMe 重建", 35.0, 108.0), ("应用重启 vs 冷启重建", 45.0, 240.0), ("应用重启 vs Sleep L1 切回", 45.0, 34.0)]:
        print(f"    {label} (T_restart={tr:.0f}s, T_evict={te:.0f}s): p_hw* = {restart_vs_evict_threshold(tr, te)*100:.1f}%")

    print("\n=== 4. Victim Scoring & Switchover Latency (Llama 3.1 70B, 4xH100) ===")
    for v in score_victims():
        print(f"  {v['name']}: J_victim={v['score']:.2f} (tier={v['tier']}, kv/gpu={v['kv_k_per_gpu']:.1f}K, loss={v['progress_loss_min']}m, rewarm={v['rewarm_s']}s)")
    print("\n  Switchover Modes (FP8 67.68 GiB):")
    for m in switchover_modes_table("fp8"):
        print(
            f"    {m['mode']}: route={m['route_s']:.1f}s drain={m['drain_s']:.1f}s "
            f"load={m['load_s']:.1f}s graph={m['graph_s']:.1f}s rewarm={m['rewarm_s']:.1f}s "
            f"=> total={m['total_s']:.1f}s ({m['speedup_vs_cold']:.2f}x vs cold)"
        )
    print("\n  Switchover Modes (BF16 131.42 GiB):")
    for m in switchover_modes_table("bf16"):
        print(f"    {m['mode']}: load={m['load_s']:.1f}s => total={m['total_s']:.1f}s ({m['speedup_vs_cold']:.2f}x vs cold)")

    print("\n  SSE Mid-Stream Truncation vs terminationGracePeriodSeconds (70% chat + 30% reasoning):")
    for r in sse_drain_truncation_rates():
        print(f"    grace={r['grace_s']:3d}s => truncated={r['truncated_pct']:5.2f}% (rem P50={r['rem_p50_s']:.1f}s, P95={r['rem_p95_s']:.1f}s, P99={r['rem_p99_s']:.1f}s)")

    print("\n=== 5. Noisy Decision-Tree Max-Depth Calibration (M=16 causes, delta=0.01) ===")
    rows = noisy_max_depth_calibration()
    print(f"  Shannon H(P) = {rows[0]['h_p']:.3f} bits | Optimal Huffman E[D] = {rows[0]['huff_exp']:.3f}, max = {rows[0]['huff_max']} | Balanced D0 = {rows[0]['d0']}")
    for r in rows:
        print(
            f"    eps={r['eps']:.2f} | C(eps)={r['capacity_bits']:.3f}b | E[D]_LB={r['exp_lb']:.2f} | "
            f"D_max_corr={r['d_corr']:2d} | MC mean={r['mc_mean']:5.2f} P50={r['mc_p50']:4.1f} P95={r['mc_p95']:4.1f} | Acc={r['mc_acc_pct']:5.2f}%"
        )


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        run_selftest()
        return 0
    print_report()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
