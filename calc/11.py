#!/usr/bin/env python3
"""AI-11 reproducible arithmetic and discrete-event simulations.

All hardware and model constants align with AI-09 (book/09-inference-queueing-kv-memory.md):
- Llama 3.1 70B Instruct: N=70,553,706,496 (70.55B), L=80, H=8192, n_q=64, n_kv=8, d_h=128
  BF16 weights = 141.11 GB (131.42 GiB); m_kv = 327,680 B/tok (320 KiB/tok BF16, 160 KiB/tok FP8)
- 4x H100 SXM (TP=4): dense BF16 agg = 3,956 TFLOPS (eff 50% MFU = 1,978 TFLOPS),
  HBM3 agg = 13.40 TB/s (eff 70% = 9.38 TB/s), net KV pool = 140.58 GiB (460,663 BF16 tok)
- Standard library only; deterministic seeds for every simulation.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass

# --- Shared model & hardware constants (aligned with AI-09) ---
LLAMA70B_PARAMS = 70_553_706_496
LLAMA70B_LAYERS = 80
LLAMA70B_HIDDEN = 8192
LLAMA70B_KV_HEADS = 8
LLAMA70B_HEAD_DIM = 128
LLAMA70B_KV_BYTES_BF16 = 2 * LLAMA70B_LAYERS * LLAMA70B_KV_HEADS * LLAMA70B_HEAD_DIM * 2  # 327,680 B (320 KiB)
LLAMA70B_KV_BYTES_FP8 = LLAMA70B_KV_BYTES_BF16 // 2  # 163,840 B (160 KiB)
LLAMA70B_WEIGHTS_GIB = (LLAMA70B_PARAMS * 2) / (1024**3)  # 131.416 GiB

# Reference 8B GQA model (Llama 3.1 8B architecture: 32L, H=4096, n_kv=8, d_h=128, ~8.03B params)
LLAMA8B_PARAMS = 8_030_261_248
LLAMA8B_LAYERS = 32
LLAMA8B_HIDDEN = 4096
LLAMA8B_KV_BYTES_BF16 = 2 * 32 * 8 * 128 * 2  # 131,072 B (128 KiB)

# Reference sparse MoE model (illustrative: 16B active params, 64L, H=5120, n_kv=8, d_h=128, FP8 compute)
MOE_ACTIVE_PARAMS = 16_000_000_000
MOE_LAYERS = 64
MOE_HIDDEN = 5120
MOE_KV_BYTES_BF16 = 2 * 64 * 8 * 128 * 2  # 262,144 B (256 KiB)

H100_BF16_DENSE_TFLOPS = 989.0
H100_FP8_DENSE_TFLOPS = 1979.0
H100_EFF_MFU = 0.50
TP4_EFF_BF16_TFLOPS = 4 * H100_BF16_DENSE_TFLOPS * H100_EFF_MFU  # 1,978.0 TFLOPS
TP1_EFF_BF16_TFLOPS = 1 * H100_BF16_DENSE_TFLOPS * H100_EFF_MFU  # 494.5 TFLOPS
TP4_EFF_FP8_TFLOPS = 4 * H100_FP8_DENSE_TFLOPS * H100_EFF_MFU    # 3,958.0 TFLOPS

TP4_NET_KV_GIB = 4 * (80.0 * 0.90 - 4.0) - LLAMA70B_WEIGHTS_GIB  # 140.584 GiB
TP4_NET_KV_TOKENS_BF16 = int((TP4_NET_KV_GIB * (1024**3)) // LLAMA70B_KV_BYTES_BF16)  # 460,663
BLOCK_TOKENS = 16


def prefill_flops(seq_len: int, params: int, layers: int, hidden: int) -> float:
    """Compute Prefill FLOPs = 2*N*S + 2*L*H*S^2 (causal self-attention)."""
    return 2.0 * params * seq_len + 2.0 * layers * hidden * (seq_len ** 2)


def prefill_time_s(
    total_len: int,
    cached_prefix_len: int = 0,
    params: int = LLAMA70B_PARAMS,
    layers: int = LLAMA70B_LAYERS,
    hidden: int = LLAMA70B_HIDDEN,
    eff_tflops: float = TP4_EFF_BF16_TFLOPS,
) -> float:
    """Time (s) to compute uncached suffix tokens [cached_prefix_len, total_len).

    Uncached tokens U = total_len - cached_prefix_len still attend to full prefix:
    Linear FLOPs = 2*N*U; Attention FLOPs = 2*L*H*(total_len^2 - cached_prefix_len^2).
    """
    u = max(0, total_len - cached_prefix_len)
    if u == 0:
        return 0.0
    flops = 2.0 * params * u + 2.0 * layers * hidden * (total_len**2 - cached_prefix_len**2)
    return flops / (eff_tflops * 1e12)


def calc_single_node_prefix_reuse() -> None:
    """Section 1: Single-node prefix reuse savings, KV footprint, and 1-token cache-buster penalty."""
    print("=== [1] Single-Node Prefix Reuse & Cache-Buster Arithmetic ===")
    # 1A: 10-turn multi-turn chat: 2,048-tok system prompt + 300 tok added per turn
    sys_tok = 2048
    turn_delta = 300
    turns = 10
    total_no_cache = sum(sys_tok + t * turn_delta for t in range(1, turns + 1))
    total_with_cache = sys_tok + turns * turn_delta
    saved_tokens = total_no_cache - total_with_cache
    saved_pct = saved_tokens / total_no_cache * 100.0
    pf_no_cache_ms = sum(prefill_time_s(sys_tok + t * turn_delta) * 1000.0 for t in range(1, turns + 1))
    pf_with_cache_ms = prefill_time_s(sys_tok + turn_delta, 0) * 1000.0 + sum(
        prefill_time_s(sys_tok + t * turn_delta, sys_tok + (t - 1) * turn_delta) * 1000.0
        for t in range(2, turns + 1)
    )
    print(f"10-turn chat (sys={sys_tok}, +{turn_delta}/turn):")
    print(f"  Prompt tokens: no-cache={total_no_cache:,}, with-cache={total_with_cache:,}, "
          f"skipped={saved_tokens:,} ({saved_pct:.2f}%)")
    print(f"  Prefill compute (4xH100 70B BF16): no-cache={pf_no_cache_ms:.1f} ms, "
          f"with-cache={pf_with_cache_ms:.1f} ms, saved={(1 - pf_with_cache_ms/pf_no_cache_ms)*100:.2f}% "
          f"({pf_no_cache_ms/pf_with_cache_ms:.2f}x faster)")

    # 1B: Shared RAG/Agent prompt: 8,192-tok shared prefix + 512-tok query across 100 requests
    rag_prefix = 8192
    rag_query = 512
    n_reqs = 100
    rag_no_cache_tok = n_reqs * (rag_prefix + rag_query)
    rag_cache_tok = (rag_prefix + rag_query) + (n_reqs - 1) * rag_query
    rag_saved_pct = (1.0 - rag_cache_tok / rag_no_cache_tok) * 100.0
    rag_pf_miss_ms = prefill_time_s(rag_prefix + rag_query, 0) * 1000.0
    rag_pf_hit_ms = prefill_time_s(rag_prefix + rag_query, rag_prefix) * 1000.0
    rag_kv_gib = rag_prefix * LLAMA70B_KV_BYTES_BF16 / (1024**3)
    rag_kv_pct_pool = rag_kv_gib / TP4_NET_KV_GIB * 100.0
    print(f"\nShared 8K RAG/Agent prefix (prefix={rag_prefix}, query={rag_query}, 100 reqs):")
    print(f"  8K prefix KV size (70B BF16): {rag_kv_gib:.2f} GiB ({rag_kv_pct_pool:.2f}% of {TP4_NET_KV_GIB:.2f} GiB TP=4 pool)")
    print(f"  100-req tokens: no-cache={rag_no_cache_tok:,}, with-cache={rag_cache_tok:,}, skipped={rag_saved_pct:.2f}%")
    print(f"  Single-req Prefill: miss={rag_pf_miss_ms:.1f} ms -> hit={rag_pf_hit_ms:.1f} ms "
          f"({rag_pf_miss_ms/rag_pf_hit_ms:.2f}x faster)")

    # 1C: 1-token cache buster (timestamp at token position 16 of 8,192-tok system prompt)
    buster_pos = 16  # 1 block of 16 tokens matches, remaining 511 blocks (8,176 tok) miss
    reused_pct = buster_pos / rag_prefix * 100.0
    buster_pf_ms = prefill_time_s(rag_prefix + rag_query, buster_pos) * 1000.0
    print(f"\n1-token cache buster at pos {buster_pos} of {rag_prefix}-tok prefix (block=16):")
    print(f"  Reusable prefix drops: {rag_prefix} -> {buster_pos} tok ({reused_pct:.2f}%), "
          f"Prefill time: {rag_pf_hit_ms:.1f} ms -> {buster_pf_ms:.1f} ms ({buster_pf_ms/rag_pf_hit_ms:.2f}x regression)")


def calc_cluster_routing_hit_rate() -> None:
    """Section 2 (Example 1): N=16 replicas Round-Robin vs Prefix-Aware routing hit rate & compute savings."""
    print("\n=== [2] Cluster Routing (N=16 Replicas): Round-Robin vs Prefix-Aware ===")
    n_replicas = 16
    # Available KV prefix cache budget per replica (keep 30% headroom for active decode/growth)
    cache_budget_gib = TP4_NET_KV_GIB * 0.70  # 98.41 GiB
    prefix_len = 8192
    query_len = 512
    prefix_gib = prefix_len * LLAMA70B_KV_BYTES_BF16 / (1024**3)  # 2.50 GiB
    prefixes_per_replica = int(cache_budget_gib // prefix_gib)  # 39
    cluster_unique_cap = prefixes_per_replica * n_replicas  # 624

    print(f"Per-replica 70% cache budget: {cache_budget_gib:.2f} GiB -> {prefixes_per_replica} x 8K prefixes/replica")
    print(f"Cluster capacity (N={n_replicas}): RR unique cap = {prefixes_per_replica} (16x dup), "
          f"Prefix-Aware unique cap = {cluster_unique_cap} (16x expansion)")

    # Scenario 2A: Uniform working set of K=624 distinct 8K prefixes (exactly fits cluster aggregate cache)
    k_uniform = cluster_unique_cap
    rr_hit_uniform = prefixes_per_replica / k_uniform  # 1/N = 6.25%
    pa_hit_uniform = 1.0  # 100% after warm-up

    # Scenario 2B: Zipf(alpha=1.0) over K=2,000 distinct 8K tenant/RAG prefixes
    k_zipf = 2000
    alpha = 1.0
    weights = [1.0 / ((i + 1) ** alpha) for i in range(k_zipf)]
    total_w = sum(weights)
    probs = [w / total_w for w in weights]
    # Under RR, every replica sees the same Zipf stream and caches the top-C hottest items -> hit = sum(top 39)
    rr_hit_zipf = sum(probs[:prefixes_per_replica])
    # Under Prefix-Aware consistent hashing, each replica caches its local top-C items -> approx top (N*C) globally
    pa_hit_zipf = sum(probs[:cluster_unique_cap])

    # Scenario 2C: Multi-turn conversation (10 turns, 512-tok sys + 512-tok/turn, unique per user)
    # Turn 1 has 0 prior user history; Turn t (t>=2) wants prefix of length (t-1)*512 user tokens
    # Under stateless RR/random across N=16, probability that turn t lands on the replica holding turn (t-1) is 1/N.
    # More precisely, expected matched history depth at turn t under random routing:
    # The latest earlier turn k in {1..t-1} that hit the same replica has prob (1/N)*(1-1/N)^(t-1-k)
    sys_mt = 512
    delta_mt = 512
    turns_mt = 10
    total_mt_tokens = sum(sys_mt + t * delta_mt for t in range(1, turns_mt + 1))
    # Prefix-aware: turn 1 warms replica, turns 2..10 reuse full prior context (sys + (t-1)*delta)
    pa_mt_hit_tokens = sum(sys_mt + (t - 1) * delta_mt for t in range(2, turns_mt + 1))
    # Note: turn 1 also hits globally warm sys_mt
    pa_mt_hit_tokens_with_sys = sys_mt + pa_mt_hit_tokens
    # Stateless random/RR: sys_mt hits on all turns (warm on all 16 replicas), history hits only if same replica revisited
    rr_mt_hist_tokens = 0.0
    for t in range(2, turns_mt + 1):
        # Probability latest matching turn is k (1 <= k <= t-1)
        exp_hist = 0.0
        for k in range(1, t):
            p_latest_k = (1.0 / n_replicas) * ((1.0 - 1.0 / n_replicas) ** (t - 1 - k))
            exp_hist += p_latest_k * (k * delta_mt)
        rr_mt_hist_tokens += exp_hist
    rr_mt_hit_tokens = turns_mt * sys_mt + rr_mt_hist_tokens
    rr_mt_rate = rr_mt_hit_tokens / total_mt_tokens * 100.0
    pa_mt_rate = pa_mt_hit_tokens_with_sys / total_mt_tokens * 100.0
    rr_mt_hist_only_rate = rr_mt_hist_tokens / sum((t - 1) * delta_mt for t in range(2, turns_mt + 1)) * 100.0

    # Prefill GPU-seconds per 1,000 requests for 8K+512 workload (4xH100 TP=4)
    pf_miss_s = prefill_time_s(prefix_len + query_len, 0)
    pf_hit_s = prefill_time_s(prefix_len + query_len, prefix_len)

    def prefill_cost_1k(hit_rate: float) -> tuple[float, float]:
        avg_ms = (hit_rate * pf_hit_s + (1.0 - hit_rate) * pf_miss_s) * 1000.0
        gpu_s_1k = 1000.0 * (hit_rate * pf_hit_s + (1.0 - hit_rate) * pf_miss_s) * 4.0  # 4 GPUs per instance
        return avg_ms, gpu_s_1k

    print("\nSummary Table (N=16 replicas, 4xH100 TP=4, Llama 3.1 70B BF16):")
    for label, hr_rr, hr_pa in [
        ("Uniform K=624 (8K+512)", rr_hit_uniform, pa_hit_uniform),
        ("Zipf(1.0) K=2,000 (8K+512)", rr_hit_zipf, pa_hit_zipf),
    ]:
        ms_rr, gpus_rr = prefill_cost_1k(hr_rr)
        ms_pa, gpus_pa = prefill_cost_1k(hr_pa)
        save_pct = (1.0 - gpus_pa / gpus_rr) * 100.0
        print(f"  {label}:")
        print(f"    RR:           hit={hr_rr*100:5.2f}%, avg_pf={ms_rr:6.1f} ms, GPU-s/1k={gpus_rr:7.1f}")
        print(f"    Prefix-Aware: hit={hr_pa*100:5.2f}%, avg_pf={ms_pa:6.1f} ms, GPU-s/1k={gpus_pa:7.1f}, "
              f"compute saved={save_pct:.1f}%")

    print(f"\n  10-turn Multi-turn (sys=512, +512/turn, total={total_mt_tokens:,} tok/session):")
    print(f"    History-only hit rate: RR={rr_mt_hist_only_rate:.2f}% (turn-to-turn immediate hit = {100/n_replicas:.2f}%), "
          f"Prefix-Aware=100.00%")
    print(f"    Total token hit rate (incl. warm sys): RR={rr_mt_rate:.2f}%, Prefix-Aware={pa_mt_rate:.2f}%")

    # Also sweep N = 1, 2, 4, 8, 16, 32, 64 for Zipf(1.0) K=2000 & Uniform K=624
    print("\nReplica count sweep (Zipf alpha=1.0, K=2,000, C=39 prefixes/replica):")
    for n in [1, 2, 4, 8, 16, 32, 64]:
        pa_cap = min(k_zipf, n * prefixes_per_replica)
        pa_z = sum(probs[:pa_cap]) * 100.0
        rr_z = rr_hit_zipf * 100.0
        rr_u = (1.0 / n) * 100.0
        print(f"  N={n:2d}: Uniform_RR(1/N)={rr_u:6.2f}%, Zipf_RR={rr_z:5.2f}%, Zipf_PA={pa_z:5.2f}% (cap={pa_cap})")


def calc_tier_offload_breakeven() -> None:
    """Section 3 (Example 2): Multi-tier KV offload bandwidth vs Prefill recomputation break-even."""
    print("\n=== [3] Multi-Tier KV Offload Bandwidth vs Prefill Recompute Break-Even ===")

    models = [
        ("Llama 3.1 70B BF16 (4xH100 TP=4)", LLAMA70B_PARAMS, LLAMA70B_LAYERS, LLAMA70B_HIDDEN,
         LLAMA70B_KV_BYTES_BF16, TP4_EFF_BF16_TFLOPS),
        ("Llama 3.1 70B FP8 KV (4xH100 TP=4)", LLAMA70B_PARAMS, LLAMA70B_LAYERS, LLAMA70B_HIDDEN,
         LLAMA70B_KV_BYTES_FP8, TP4_EFF_BF16_TFLOPS),
        ("Llama 3.1 8B BF16 (1xH100 TP=1)", LLAMA8B_PARAMS, LLAMA8B_LAYERS, LLAMA8B_HIDDEN,
         LLAMA8B_KV_BYTES_BF16, TP1_EFF_BF16_TFLOPS),
        ("MoE-16B-Active FP8 (4xH100 TP=4, BF16 KV)", MOE_ACTIVE_PARAMS, MOE_LAYERS, MOE_HIDDEN,
         MOE_KV_BYTES_BF16, TP4_EFF_FP8_TFLOPS),
    ]
    seq_lens = [2048, 4096, 8192, 16384, 32768, 65536, 131072]

    for name, params, layers, hidden, kv_bytes, eff_tflops in models:
        print(f"\nModel: {name} | m_kv={kv_bytes/1024:.0f} KiB/tok | C_eff={eff_tflops:.1f} TFLOPS")
        for s in seq_lens:
            t_pf_s = prefill_time_s(s, 0, params, layers, hidden, eff_tflops)
            kv_total_gb = (s * kv_bytes) / 1e9  # decimal GB to match GB/s bandwidth
            bw_breakeven_gbs = kv_total_gb / t_pf_s
            us_per_tok = (t_pf_s * 1e6) / s
            print(f"  S={s:6d}: KV={kv_total_gb:6.2f} GB, T_recompute={t_pf_s*1000:8.1f} ms "
                  f"({us_per_tok:6.2f} us/tok), BW_breakeven={bw_breakeven_gbs:6.2f} GB/s")

    # Compare concrete storage tiers for Llama 3.1 70B BF16 (4xH100 TP=4) at S=4K, 16K, 32K, 128K
    tiers = [
        ("L1 GPU HBM3 (in-place)", 9380.0, 0.0),          # 70% of 13.4 TB/s, 0 ms RTT
        ("L2 Host DRAM (PCIe Gen5 x16, 4-GPU agg)", 128.0, 0.5),  # ~32 GB/s/GPU effective PCIe Gen5 DMA
        ("L2 Host DRAM (PCIe Gen4 x16, 4-GPU agg)", 64.0, 0.5),   # ~16 GB/s/GPU effective PCIe Gen4 DMA
        ("L3 Remote RDMA (400GbE / NDR IB, 1 NIC)", 40.0, 1.5),   # ~80% of 50 GB/s wire
        ("L2.5 Local NVMe Gen4 (4x RAID-0)", 18.0, 2.0),          # ~4.5 GB/s x 4
        ("L2.5 Local NVMe Gen4 (single drive)", 5.0, 2.0),        # single NVMe sequential read
        ("L3 Shared 100GbE RDMA (8-way contention)", 1.25, 4.0),  # 10 GB/s eff / 8 concurrent fetches
        ("L3 25GbE TCP / Valkey / S3", 2.5, 5.0),                 # 25 Gbps ~ 2.5 GB/s effective
        ("L3 10GbE TCP / Object Store", 1.0, 8.0),                # 10 Gbps ~ 1.0 GB/s effective
    ]
    print("\nTier Fetch Time vs Recompute Time (Llama 3.1 70B BF16, 4xH100 TP=4):")
    for s in [4096, 16384, 32768, 131072]:
        t_pf_ms = prefill_time_s(s, 0) * 1000.0
        kv_gb = (s * LLAMA70B_KV_BYTES_BF16) / 1e9
        print(f"  --- S={s:,} (KV={kv_gb:.2f} GB, Recompute={t_pf_ms:.1f} ms) ---")
        for tname, bw_gbs, rtt_ms in tiers:
            t_fetch_ms = rtt_ms + (kv_gb / bw_gbs) * 1000.0
            ratio = t_pf_ms / t_fetch_ms
            verdict = "WIN" if t_fetch_ms < t_pf_ms else "LOSE (recompute faster)"
            print(f"    {tname:42s}: fetch={t_fetch_ms:8.1f} ms | speedup={ratio:5.2f}x | {verdict}")

    # Break-even sequence length S* where T_fetch(S*) == T_recompute(S*) for given BW (zero RTT and with RTT)
    # Solve: (2*N*S + 2*L*H*S^2) / C_eff = RTT + (m_kv * S) / BW
    # Note: for 70B BF16, at S->0, BW_min(0) = m_kv * C_eff / (2*N) = 4.59 GB/s!
    # So any tier with BW < 4.59 GB/s loses at short S and only wins beyond S*!
    print("\nExact Break-Even Sequence Length S* (Llama 3.1 70B BF16, 4xH100 TP=4):")
    bw0 = (LLAMA70B_KV_BYTES_BF16 * TP4_EFF_BF16_TFLOPS * 1e12 / 1e9) / (2.0 * LLAMA70B_PARAMS)
    print(f"  Zero-length asymptotic BW_min(0) = {bw0:.2f} GB/s")
    for bw_gbs, rtt_ms in [(1.0, 8.0), (1.25, 4.0), (2.5, 5.0), (3.5, 2.0), (4.0, 2.0), (5.0, 2.0)]:
        # a*S^2 + b*S - c = 0
        a = (2.0 * LLAMA70B_LAYERS * LLAMA70B_HIDDEN) / (TP4_EFF_BF16_TFLOPS * 1e12)
        b = (2.0 * LLAMA70B_PARAMS) / (TP4_EFF_BF16_TFLOPS * 1e12) - (LLAMA70B_KV_BYTES_BF16 / (bw_gbs * 1e9))
        c = rtt_ms / 1000.0
        disc = b * b + 4 * a * c
        s_star = (-b + math.sqrt(disc)) / (2 * a)
        print(f"  BW={bw_gbs:4.2f} GB/s, RTT={rtt_ms:3.1f} ms -> S* = {s_star:9.0f} tokens ({s_star/1024:.1f}K)")


@dataclass
class SimResult:
    policy: str
    total_reqs: int
    hit_rate_pct: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    goodput_pct: float
    max_replica_share_pct: float
    max_replica_util_pct: float
    gini_load: float


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(math.ceil(p / 100.0 * len(s))) - 1)
    return s[max(0, idx)]


def _gini(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    tot = sum(s)
    if tot == 0 or n == 0:
        return 0.0
    num = sum((2 * i - n + 1) * x for i, x in enumerate(s))
    return num / (n * tot)


def simulate_routing_policy(
    policy: str,
    n_replicas: int = 16,
    total_qps: float = 32.0,
    hot_share: float = 0.40,
    duration_s: float = 120.0,
    warmup_s: float = 20.0,
    bounded_c: float = 1.25,
    bounded_floor: int = 4,
    metric_lag_s: float = 0.0,
    seed: int = 202611,
) -> SimResult:
    """Discrete-event M/G/1-per-replica prefix-aware routing simulation.

    Each replica is 4xH100 TP=4 (Llama 3.1 70B BF16), holding up to 39 distinct 8K prefixes (LRU).
    Workload:
      - hot_share (40%) hits 1 single hot 8K prefix + 512 query
      - (1 - hot_share) (60%) spreads uniformly over 400 warm 8K prefixes + 512 query
      - Service time on Prefill engine (or Prefill-dominated slot):
        cache miss = 695.0 ms (8,704 tok full Prefill + 10 ms scheduling/overhead)
        cache hit  = 115.0 ms (512 tok suffix Prefill + 15 ms Decode-overhead/scheduling)
      At 32 req/s total (2.0 req/s/replica mean):
      - Hit service rate per replica = 1 / 0.115 = 8.70 req/s.
      - Under Pure Prefix Hash with 40% hot key, home replica gets 12.8 + 1.2 = 14.0 req/s -> rho = 1.61 > 1.0 (explosion).
    """
    rng = random.Random(seed)
    n_warm_keys = 400
    cache_cap = 39  # 8K prefixes per replica (70% of 140.58 GiB)
    svc_miss_s = 0.695
    svc_hit_s = 0.115
    slo_ttft_s = 2.0

    # Generate Poisson arrival stream
    events: list[tuple[float, int]] = []
    t = 0.0
    while t < duration_s:
        t += rng.expovariate(total_qps)
        if t >= duration_s:
            break
        if rng.random() < hot_share:
            key = 0  # hot key
        else:
            key = rng.randint(1, n_warm_keys)
        events.append((t, key))

    free_at = [0.0] * n_replicas
    # Track both Prefill-queue in-flight and full request occupancy (~2.0 s Prefill+Decode)
    decode_hold_s = 2.0
    active_ends: list[list[float]] = [[] for _ in range(n_replicas)]
    caches: list[dict[int, None]] = [{} for _ in range(n_replicas)]

    def home_replica(key: int) -> int:
        h = hashlib.sha256(f"prefix-{key}".encode()).digest()
        return int.from_bytes(h[:4], "big") % n_replicas

    last_snap_t = -1e9
    snap_active = [0] * n_replicas

    rr_idx = 0
    ttfts: list[float] = []
    hits = 0
    total_eval = 0
    replica_counts = [0] * n_replicas
    replica_busy_s = [0.0] * n_replicas

    for arr_t, key in events:
        for i in range(n_replicas):
            if active_ends[i]:
                active_ends[i] = [ft for ft in active_ends[i] if ft > arr_t]

        live_active = [len(active_ends[i]) for i in range(n_replicas)]

        if metric_lag_s > 0.0:
            if arr_t - last_snap_t >= metric_lag_s:
                snap_active = list(live_active)
                last_snap_t = arr_t
            obs_active = snap_active
        else:
            obs_active = live_active

        if policy == "round_robin":
            chosen = rr_idx % n_replicas
            rr_idx += 1
        elif policy == "pure_hash":
            chosen = home_replica(key)
        elif policy == "bounded_load":
            # Mirrokni et al. Consistent Hashing with Bounded Loads:
            # cap = ceil(c * (total_active + 1) / N)
            total_in = sum(obs_active) + 1
            cap = max(bounded_floor, int(math.ceil(bounded_c * total_in / n_replicas)))
            start = home_replica(key)
            chosen = start
            for step in range(n_replicas):
                cand = (start + step) % n_replicas
                if obs_active[cand] < cap:
                    chosen = cand
                    break
            else:
                chosen = min(range(n_replicas), key=lambda i: obs_active[i])
        elif policy in ("epp_scorer", "epp_stale"):
            home = home_replica(key)
            best_score = -1e9
            chosen = home
            for step in range(n_replicas):
                cand = (home + step) % n_replicas
                hit_val = 1.0 if key in caches[cand] else 0.0
                load_pen = obs_active[cand] / 12.0
                score = 1.0 * hit_val - 0.85 * load_pen - (0.001 if cand != home else 0.0)
                if score > best_score:
                    best_score = score
                    chosen = cand
        else:
            raise ValueError(f"Unknown policy: {policy}")

        is_hit = key in caches[chosen]
        if is_hit:
            del caches[chosen][key]
            caches[chosen][key] = None
        else:
            if len(caches[chosen]) >= cache_cap:
                oldest = next(iter(caches[chosen]))
                del caches[chosen][oldest]
            caches[chosen][key] = None

        svc = svc_hit_s if is_hit else svc_miss_s
        start_t = max(arr_t, free_at[chosen])
        finish_t = start_t + svc
        free_at[chosen] = finish_t
        active_ends[chosen].append(finish_t + decode_hold_s)
        ttft = finish_t - arr_t

        # Always count busy time overlapping [warmup_s, duration_s] (including warmup carry-over)
        b0 = max(start_t, warmup_s)
        b1 = min(finish_t, duration_s)
        if b1 > b0:
            replica_busy_s[chosen] += (b1 - b0)

        if arr_t >= warmup_s:
            total_eval += 1
            if is_hit:
                hits += 1
            ttfts.append(ttft * 1000.0)
            replica_counts[chosen] += 1

    eval_win = duration_s - warmup_s
    good = sum(1 for x in ttfts if x <= slo_ttft_s * 1000.0)
    max_share = max(replica_counts) / total_eval * 100.0
    max_util = max(replica_busy_s) / eval_win * 100.0
    return SimResult(
        policy=policy,
        total_reqs=total_eval,
        hit_rate_pct=hits / total_eval * 100.0,
        ttft_p50_ms=_percentile(ttfts, 50.0),
        ttft_p95_ms=_percentile(ttfts, 95.0),
        ttft_p99_ms=_percentile(ttfts, 99.0),
        goodput_pct=good / total_eval * 100.0,
        max_replica_share_pct=max_share,
        max_replica_util_pct=max_util,
        gini_load=_gini([float(c) for c in replica_counts]),
    )


def calc_hotkey_routing_sim() -> None:
    """Section 4 (Example 3): 40% hot-prefix skew simulation across 4 routing policies + c sweep."""
    print("\n=== [4] Hot-Prefix Skew Simulation (N=16, 32 req/s, 40% Hot Key) ===")
    configs = [
        ("round_robin", 1.25, 0.0, "Round-Robin (Stateless)"),
        ("pure_hash", 1.25, 0.0, "Pure Prefix Hash (Unbounded)"),
        ("bounded_load", 1.25, 0.0, "Bounded-Load Hash (c=1.25)"),
        ("epp_scorer", 1.25, 0.0, "EPP Composite Scorer (real-time)"),
        ("epp_stale", 1.25, 1.5, "EPP Composite Scorer (1.5s lag)"),
    ]
    for pol, cval, lag, label in configs:
        res = simulate_routing_policy(pol, bounded_c=cval, metric_lag_s=lag)
        print(
            f"  {label:34s} | n={res.total_reqs:4d} | hit={res.hit_rate_pct:5.1f}% | "
            f"TTFT P50/P95/P99={res.ttft_p50_ms:6.0f}/{res.ttft_p95_ms:6.0f}/{res.ttft_p99_ms:7.0f} ms | "
            f"Goodput={res.goodput_pct:5.1f}% | maxShare={res.max_replica_share_pct:5.1f}% | "
            f"maxUtil={res.max_replica_util_pct:5.1f}% | Gini={res.gini_load:.3f}"
        )

    print("\nBounded-Load c sweep (N=16, 32 req/s, 40% Hot Key):")
    for cval in [1.05, 1.15, 1.25, 1.50, 2.00, 3.00]:
        res = simulate_routing_policy("bounded_load", bounded_c=cval)
        print(
            f"  c={cval:4.2f} | hit={res.hit_rate_pct:5.1f}% | "
            f"TTFT P50/P99={res.ttft_p50_ms:5.0f}/{res.ttft_p99_ms:6.0f} ms | "
            f"Goodput={res.goodput_pct:5.1f}% | maxShare={res.max_replica_share_pct:5.1f}% | "
            f"maxUtil={res.max_replica_util_pct:5.1f}%"
        )

    print("\nHot-prefix share sweep (Pure Hash vs Bounded-Load c=1.25, N=16, 32 req/s):")
    for hshare in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
        r_ph = simulate_routing_policy("pure_hash", hot_share=hshare)
        r_bl = simulate_routing_policy("bounded_load", hot_share=hshare, bounded_c=1.25)
        print(
            f"  hot={hshare*100:4.0f}% | PureHash P99={r_ph.ttft_p99_ms:7.0f} ms (Goodput {r_ph.goodput_pct:5.1f}%) | "
            f"Bounded(1.25) P99={r_bl.ttft_p99_ms:5.0f} ms (hit {r_bl.hit_rate_pct:5.1f}%, Goodput {r_bl.goodput_pct:5.1f}%)"
        )


if __name__ == "__main__":
    calc_single_node_prefix_reuse()
    calc_cluster_routing_hit_rate()
    calc_tier_offload_breakeven()
    calc_hotkey_routing_sim()
