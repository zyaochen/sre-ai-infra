#!/usr/bin/env python3
"""Reproducible arithmetic & statistical simulations for AI-23 (Speculative Decoding SRE).

Covers:
1. Theoretical lossless speculative decoding math (Leviathan et al. 2023):
   - Geometric & position-decaying expected accepted tokens E[tau(alpha, K)];
   - Idealized & verification-scaled speedup Speedup(alpha, K, c, v);
   - Optimal draft depth K*(alpha, c, v) and break-even acceptance threshold alpha_min.
2. Three-stage Roofline batch-size crossover (Linear + Attention + BF16 lm_head/Rejection)
   on NVIDIA H100 SXM 80GB running Llama 3.1 70B (70.55B params, aligned with AI-09 / AI-15):
   - BF16 (TP=4) vs W8A16 FP8 (TP=4, dequant to BF16 TC) vs W8A8 FP8 + FP8 KV (TP=2);
   - Linear vs Tree verification (EAGLE-2/3 M_cand=8 nodes);
   - Long-context MagicDec effect (S_ctx=32K vs 4K);
   - Draft weight + lookahead KV tax vs quadratic KV memory-time area relief (Net Capacity Ratio).
3. Production self-acceleration cost, temperature/long-context decay & drift monitoring:
   - Wasted verification FLOPs fraction, compute inflation per useful token, $/1M tokens;
   - Bernoulli SPRT on per-position acceptance rate (alpha_0=0.78 -> alpha_1=0.62);
   - Page's one-sided CUSUM on step acceptance length (ARL0 / ARL1 via Monte Carlo).
4. Coupling with PD disaggregation (P:D pool rebalancing & RDMA hidden-state/draft-KV transfer),
   FP8 quantization (multiplicative low-batch gain vs earlier concurrency crossover),
   and Section 5.4 illustrative burst+drift incident simulation.

Standard library only. All numbers cited in AI-23 prose and figures come from this script.
Run `python3 calc/23.py` for full tables or `python3 calc/23.py --selftest` for invariant checks.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Constants aligned with AI-09 & AI-15 (Llama 3.1 70B & NVIDIA H100 SXM 80GB)
# ---------------------------------------------------------------------------
LLAMA70B = {
    "layers": 80,
    "hidden_size": 8192,
    "num_attention_heads": 64,
    "num_kv_heads": 8,
    "intermediate_size": 28672,
    "vocab_size": 128256,
    "total_params": 70_553_706_496,
    "linear_params": 68_451_041_280,  # 80 * (H^2 + 2*H*1024 + H^2 + 3*H*28672)
    "lm_head_params": 1_050_673_152,  # vocab_size * hidden_size (kept BF16 per AI-15)
    "bf16_weights_gib": 131.42,       # exact from AI-09 / AI-15
    "fp8_weights_gib": 67.68,         # exact from AI-15 (embed/lm_head kept BF16)
    "kv_bytes_bf16": 327_680,         # 320 KiB/tok
    "kv_bytes_fp8": 163_840,          # 160 KiB/tok
}

H100_SXM = {
    "hbm_gib": 80.0,
    "util": 0.90,                     # 72.0 GiB usable/GPU
    "runtime_gib": 4.00,              # 68.0 GiB net/GPU
    "bf16_dense_tflops": 989.0,
    "fp8_dense_tflops": 1979.0,
    "hbm_bw_tb_s": 3.35,
    "eff_mfu": 0.45,                  # decode/verify effective MFU (small-M GEMM + tree mask)
    "eff_bw_ratio": 0.70,             # 2.345 TB/s effective/GPU
    "tp_fixed_ms": 2.0,               # TP>=2 AllReduce + kernel launch overhead
    "single_gpu_fixed_ms": 0.5,
}


# ---------------------------------------------------------------------------
# 1. Core Speculative Decoding Math (Leviathan et al. 2023 + Position Decay)
# ---------------------------------------------------------------------------
def expected_accepted_geometric(alpha: float, k: int) -> float:
    """Expected tokens generated per verification round under i.i.d. acceptance alpha.

    Formula (Leviathan et al., ICML 2023, arXiv:2211.17192):
      E[tau(alpha, K)] = (1 - alpha^(K+1)) / (1 - alpha)  for alpha != 1, else K + 1.
    Includes the 1 guaranteed bonus/correction token produced by the target model.
    """
    if k <= 0:
        return 1.0
    if abs(1.0 - alpha) < 1e-12:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def expected_accepted_decay(alpha1: float, k: int, decay: float = 0.88) -> float:
    """Expected tokens per round when per-position conditional acceptance decays.

    At draft position j (1..K), conditional acceptance is alpha_j = alpha1 * decay^(j-1).
    Survival probability to position i is S_i = prod_{j=1..i} alpha_j.
    E[tau] = 1 + sum_{i=1..K} S_i.
    """
    if k <= 0:
        return 1.0
    total = 1.0
    surv = 1.0
    for j in range(1, k + 1):
        aj = min(1.0, max(0.0, alpha1 * (decay ** (j - 1))))
        surv *= aj
        total += surv
    return total


def theoretical_speedup(alpha: float, k: int, c: float, v: float = 1.0) -> float:
    """Wall-time speedup over standard autoregressive decoding.

    Formula:
      Speedup = E[tau(alpha, K)] / (K * c + v)
    where c = T_draft_step / T_target_step and v = T_verify(K) / T_target_step (>= 1.0).
    """
    if k <= 0:
        return 1.0
    return expected_accepted_geometric(alpha, k) / (k * c + v)


def optimal_k_and_breakeven(
    c: float,
    v: float = 1.0,
    alphas: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90),
    k_max: int = 12,
) -> dict:
    """Sweep alpha to find optimal draft length K* and break-even alpha_min for fixed K."""
    rows = []
    for a in alphas:
        best_k, best_sp = 0, 1.0
        sp_by_k = {}
        for k in range(1, k_max + 1):
            sp = theoretical_speedup(a, k, c, v)
            if k in (1, 2, 3, 4, 5, 8):
                sp_by_k[k] = round(sp, 3)
            if sp > best_sp:
                best_sp = sp
                best_k = k
        rows.append({
            "alpha": a,
            "best_k": best_k,
            "best_speedup": round(best_sp, 3),
            "al_at_best_k": round(expected_accepted_geometric(a, best_k), 2),
            "sp_by_k": sp_by_k,
        })

    breakevens = {}
    for k in (1, 2, 3, 4, 5, 8):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if theoretical_speedup(mid, k, c, v) >= 1.0:
                hi = mid
            else:
                lo = mid
        breakevens[k] = round(hi, 4)
    return {"c": c, "v": v, "rows": rows, "breakeven_alpha": breakevens}


# ---------------------------------------------------------------------------
# 2. Three-Stage Roofline Batch-Size Crossover (Aligned with AI-09 & AI-15)
# ---------------------------------------------------------------------------
def target_verify_step_ms(
    batch_size: int,
    tokens_per_req: int,
    s_ctx: int,
    tp: int,
    mode: str = "bf16",  # "bf16" | "w8a16" | "fp8_w8a8"
) -> dict:
    """Three-stage Roofline step time for target model verifying `tokens_per_req` (1 + M_draft).

    Decomposes a transformer forward pass into three sequential GPU stages:
      1. Transformer linear projections (QKV/O/SwiGLU, 68.45B params): Roofline max(compute, mem).
      2. Attention over paged KV cache (80 layers, causal/tree mask): Roofline max(compute, KV mem).
      3. BF16 lm_head + FP32 logits softmax & rejection sampling (1.05B params, never FP8 per AI-15).
    Plus fixed TP AllReduce + kernel launch overhead (2.0 ms for TP>=2, 0.5 ms for TP=1)
    and speculative bookkeeping/KV-rollback (0.25 ms * (m - 1) if m > 1 else 0).

    Modes:
      - "bf16":     BF16 weights (2B), BF16 TC (989 TFLOPS), BF16 KV (320 KiB/tok).
      - "w8a16":    FP8 weights (1B) dequantized to BF16 TC (989 TFLOPS), FP8 KV (160 KiB/tok).
                    Models Hopper/Ampere W8A16 Marlin path where BW drops 2x but TC stays BF16.
      - "fp8_w8a8": FP8 linear weights (1B) + native FP8 TC (1,979 TFLOPS, 0.40 eff MFU due to
                    dynamic scaling overhead on small-M verify), FP8 KV (160 KiB/tok),
                    Attention & lm_head remain BF16 TC.
    """
    L = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    V = LLAMA70B["vocab_size"]
    N_lin = LLAMA70B["linear_params"]
    N_lm = LLAMA70B["lm_head_params"]
    m = tokens_per_req

    eff_bw = tp * H100_SXM["hbm_bw_tb_s"] * 1e12 * H100_SXM["eff_bw_ratio"]
    eff_bf16_tflops = tp * H100_SXM["bf16_dense_tflops"] * H100_SXM["eff_mfu"]

    if mode == "bf16":
        lin_w_bytes = N_lin * 2.0
        kv_b = LLAMA70B["kv_bytes_bf16"]
        eff_lin_tflops = eff_bf16_tflops
    elif mode == "w8a16":
        lin_w_bytes = N_lin * 1.0
        kv_b = LLAMA70B["kv_bytes_fp8"]
        eff_lin_tflops = eff_bf16_tflops
    elif mode == "fp8_w8a8":
        lin_w_bytes = N_lin * 1.0
        kv_b = LLAMA70B["kv_bytes_fp8"]
        eff_lin_tflops = tp * H100_SXM["fp8_dense_tflops"] * 0.40
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Stage 1: Linear projections
    flops_lin = 2.0 * N_lin * batch_size * m
    t_lin_c = (flops_lin / (eff_lin_tflops * 1e12)) * 1e3
    t_lin_m = (lin_w_bytes / eff_bw) * 1e3
    t_lin = max(t_lin_c, t_lin_m)

    # Stage 2: Paged Attention over KV cache (read history KV + write m new KV)
    flops_attn = 4.0 * batch_size * m * L * H * s_ctx
    bytes_attn = batch_size * (s_ctx + m) * kv_b
    # Attention stays BF16 TC (0.35 eff MFU for paged decode/verify attention)
    eff_attn_tflops = tp * H100_SXM["bf16_dense_tflops"] * 0.35
    t_attn_c = (flops_attn / (eff_attn_tflops * 1e12)) * 1e3
    t_attn_m = (bytes_attn / eff_bw) * 1e3
    t_attn = max(t_attn_c, t_attn_m)

    # Stage 3: BF16 lm_head + FP32 logits & rejection sampling
    flops_lm = 2.0 * N_lm * batch_size * m
    # Read lm_head (2.1 GB) + write/read FP32 logits (2 * B * m * V * 4B)
    bytes_lm = N_lm * 2.0 + 2.0 * batch_size * m * V * 4.0
    t_lm = max((flops_lm / (eff_bf16_tflops * 1e12)) * 1e3, (bytes_lm / eff_bw) * 1e3)

    fixed_ms = H100_SXM["tp_fixed_ms"] if tp >= 2 else H100_SXM["single_gpu_fixed_ms"]
    spec_sync_ms = 0.25 * (m - 1) if m > 1 else 0.0

    step_ms = t_lin + t_attn + t_lm + fixed_ms + spec_sync_ms
    total_flops = flops_lin + flops_attn + flops_lm
    total_bytes = lin_w_bytes + bytes_attn + bytes_lm
    ai = total_flops / total_bytes
    bottleneck = "Compute" if t_lin_c >= t_lin_m else "Memory"

    return {
        "ai": round(ai, 1),
        "t_lin_ms": round(t_lin, 2),
        "t_attn_ms": round(t_attn, 2),
        "t_lm_ms": round(t_lm, 2),
        "step_ms": round(step_ms, 2),
        "bottleneck": bottleneck,
        "flops": total_flops,
    }


def draft_steps_ms(
    batch_size: int,
    k: int,
    s_ctx: int,
    tp: int,
    arch: str = "eagle3",
    mode: str = "bf16",
    tree_width: int = 1,
) -> dict:
    """Illustrative Roofline time for K sequential autoregressive draft steps.

    Draft architectures (calibrated to 70B target):
      - eagle3:   1 transformer decoder layer (~0.86B) + shared BF16 lm_head, 1/80 KV layers.
      - mtp:      1 native MTP layer + proj (~0.92B) + shared BF16 lm_head, 1/80 KV layers.
      - draft_8b: separate Llama-3.1-8B draft model (8.03B, 32 layers, 128 KiB/tok BF16).
    `tree_width` is tokens proposed per draft step (1 for chain, >1 for EAGLE-2/3 draft tree).
    """
    if k <= 0:
        return {"total_ms": 0.0, "flops": 0.0}

    fp8 = mode in ("w8a16", "fp8_w8a8")
    if arch == "eagle3":
        n_d, l_d, h_d = 860_000_000, 1, 8192
        kv_d = (LLAMA70B["kv_bytes_fp8"] if fp8 else LLAMA70B["kv_bytes_bf16"]) / 80.0
        # Draft head runs 1 layer + lm_head projection + top-k sampling
        lm_n = LLAMA70B["lm_head_params"]
        launch_ms = 0.45
    elif arch == "mtp":
        n_d, l_d, h_d = 920_000_000, 1, 8192
        kv_d = (LLAMA70B["kv_bytes_fp8"] if fp8 else LLAMA70B["kv_bytes_bf16"]) / 80.0
        lm_n = LLAMA70B["lm_head_params"]
        launch_ms = 0.50
    elif arch == "draft_8b":
        n_d, l_d, h_d = 8_030_000_000, 32, 4096
        kv_d = 65_536.0 if fp8 else 131_072.0
        lm_n = 525_336_576  # 128256 * 4096
        launch_ms = 0.85
    else:
        raise ValueError(f"Unknown draft arch: {arch}")

    b_per_param = 1.0 if fp8 else 2.0
    w_d = n_d * b_per_param + lm_n * 2.0
    eff_tflops = tp * H100_SXM["bf16_dense_tflops"] * H100_SXM["eff_mfu"]
    eff_bw = tp * H100_SXM["hbm_bw_tb_s"] * 1e12 * H100_SXM["eff_bw_ratio"]

    flops_1 = 2.0 * (n_d + lm_n) * batch_size * tree_width + 4.0 * batch_size * tree_width * l_d * h_d * s_ctx
    bytes_1 = w_d + batch_size * s_ctx * kv_d + batch_size * tree_width * LLAMA70B["vocab_size"] * 4.0
    t_1 = max((flops_1 / (eff_tflops * 1e12)) * 1e3, (bytes_1 / eff_bw) * 1e3) + launch_ms
    return {"total_ms": round(k * t_1, 2), "flops": k * flops_1}


def roofline_batch_crossover(
    s_ctx: int = 4096,
    tp: int = 4,
    mode: str = "bf16",
    k: int = 4,
    alpha: float = 0.65,
    arch: str = "eagle3",
    verify_tokens: int | None = None,  # default k+1 (linear chain); >k+1 for tree verification
    batches: tuple[int, ...] = (1, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112),
) -> dict:
    """Compute baseline vs speculative Decode TPS, effective ITL, speedup, and crossover B."""
    m_ver = verify_tokens if verify_tokens is not None else (k + 1)
    al = expected_accepted_geometric(alpha, k)
    rows = []
    crossover_b = None
    for b in batches:
        base = target_verify_step_ms(b, 1, s_ctx, tp, mode)
        ver = target_verify_step_ms(b, m_ver, s_ctx, tp, mode)
        dr = draft_steps_ms(b, k, s_ctx, tp, arch, mode)

        round_ms = dr["total_ms"] + ver["step_ms"]
        base_tps = b * 1000.0 / base["step_ms"]
        spec_tps = (b * al) * 1000.0 / round_ms
        eff_itl_ms = round_ms / al
        speedup = spec_tps / base_tps
        v_ratio = ver["step_ms"] / base["step_ms"]
        compute_inflation = (ver["flops"] + dr["flops"]) / (base["flops"] * al)

        if crossover_b is None and speedup < 1.0:
            crossover_b = b
        rows.append({
            "B": b,
            "base_ms": base["step_ms"],
            "base_ai": base["ai"],
            "base_tps": round(base_tps, 1),
            "verify_ms": ver["step_ms"],
            "verify_ai": ver["ai"],
            "verify_bn": ver["bottleneck"],
            "draft_ms": dr["total_ms"],
            "round_ms": round(round_ms, 2),
            "eff_itl_ms": round(eff_itl_ms, 2),
            "spec_tps": round(spec_tps, 1),
            "speedup": round(speedup, 3),
            "v_ratio": round(v_ratio, 2),
            "compute_inflation": round(compute_inflation, 2),
        })
    return {
        "config": f"TP={tp}, {mode}, S_ctx={s_ctx}, {arch}, K={k} (verify={m_ver}), alpha={alpha}",
        "al": round(al, 3),
        "crossover_b": crossover_b,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 3. KV Memory Pool Overhead vs Quadratic Memory-Time Area Relief (AI-09)
# ---------------------------------------------------------------------------
def kv_pool_and_area_analysis(
    s_in: int = 1024,
    l_out: int = 1000,
    ref_b: int = 16,
    k: int = 4,
    alpha: float = 0.78,
) -> list[dict]:
    """Compare net KV pool, concurrency cap, KV area A_KV, and steady-state lambda_max.

    Base instance: 4x H100 SXM TP=4, Llama 3.1 70B BF16 -> net KV pool 140.58 GiB (AI-09).
    Quadratic memory-time area (AI-09 Eq. 1.4):
      A_KV = m_kv * ITL_eff * (S_in * L_out + L_out * (L_out + 1) / 2)
    Steady-state arrival ceiling:
      lambda_max = M_KV_net / A_KV
    """
    m_kv_gib = LLAMA70B["kv_bytes_bf16"] / (1024 ** 3)  # 320 KiB in GiB
    base_kv_gib = 140.58  # exact from calc/09.py TP=4
    token_steps_sum = s_in * l_out + l_out * (l_out + 1) / 2.0

    configs = [
        ("无投机基线 (K=0)", 0.0, 0.0, 0, "none"),
        ("N-gram / Suffix (K=4)", 0.0, 0.0, k, "ngram"),
        ("EAGLE-3 头 (K=4)", 1.72, 1.0 / 80.0, k, "eagle3"),
        ("原生 MTP 头 (K=4)", 1.84, 1.0 / 80.0, k, "mtp"),
        ("独立 8B 草稿模型 (K=4)", 14.96, 0.40, k, "draft_8b"),
    ]

    results = []
    base_step = target_verify_step_ms(ref_b, 1, 4096, 4, "bf16")["step_ms"]
    base_area = m_kv_gib * (base_step / 1000.0) * token_steps_sum
    base_lambda = base_kv_gib / base_area

    for name, dw_gib, dkv_ratio, kk, arch in configs:
        if arch == "none":
            sp = 1.0
            al = 1.0
            eff_itl_ms = base_step
        elif arch == "ngram":
            al = expected_accepted_geometric(0.45, kk)
            ver_ms = target_verify_step_ms(ref_b, kk + 1, 4096, 4, "bf16")["step_ms"]
            eff_itl_ms = (ver_ms + 0.30) / al
            sp = base_step / eff_itl_ms
        else:
            al = expected_accepted_geometric(alpha, kk)
            ver_ms = target_verify_step_ms(ref_b, kk + 1, 4096, 4, "bf16")["step_ms"]
            dr_ms = draft_steps_ms(ref_b, kk, 4096, 4, arch, "bf16")["total_ms"]
            eff_itl_ms = (ver_ms + dr_ms) / al
            sp = base_step / eff_itl_ms

        # Lookahead uncommitted KV reserve for active batch (B=64 * K tokens)
        lookahead_gib = 64 * kk * m_kv_gib
        net_kv_gib = max(0.0, base_kv_gib - dw_gib - lookahead_gib)
        eff_m_kv_gib = m_kv_gib * (1.0 + dkv_ratio)
        max_4k_conc = int(net_kv_gib / (4096 * eff_m_kv_gib))

        area_gib_s = eff_m_kv_gib * (eff_itl_ms / 1000.0) * token_steps_sum
        lambda_max = net_kv_gib / area_gib_s
        net_cap_ratio = lambda_max / base_lambda

        results.append({
            "name": name,
            "draft_weight_gib": dw_gib,
            "net_kv_gib": round(net_kv_gib, 2),
            "eff_kv_kib_tok": round(eff_m_kv_gib * 1024 * 1024, 1),
            "max_4k_conc": max_4k_conc,
            "al": round(al, 2),
            "speedup_b16": round(sp, 3),
            "eff_itl_ms": round(eff_itl_ms, 2),
            "area_gib_s": round(area_gib_s, 2),
            "lambda_max": round(lambda_max, 2),
            "net_cap_ratio": round(net_cap_ratio, 3),
        })
    return results


# ---------------------------------------------------------------------------
# 4. Self-Acceleration Cost, Temperature/Context Decay & Drift Monitoring
# ---------------------------------------------------------------------------
def self_acceleration_cost_table(
    k: int = 4,
    gpu_cost_hr: float = 3.50,  # illustrative $/GPU-hr -> 4x H100 = $14.00/hr
    tp: int = 4,
    batch_size: int = 48,       # moderate-high production concurrency where verify is compute-heavy
    s_ctx: int = 4096,
    mode: str = "w8a16",
) -> list[dict]:
    """Compute wasted verification fraction, compute inflation, and $/1M output tokens vs alpha."""
    base = target_verify_step_ms(batch_size, 1, s_ctx, tp, mode)
    ver = target_verify_step_ms(batch_size, k + 1, s_ctx, tp, mode)
    dr = draft_steps_ms(batch_size, k, s_ctx, tp, "eagle3", mode)
    round_ms = ver["step_ms"] + dr["total_ms"]
    base_tps = batch_size * 1000.0 / base["step_ms"]
    cluster_hr = gpu_cost_hr * tp

    rows = []
    for a in (0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30):
        al = expected_accepted_geometric(a, k)
        wasted_frac = ((k + 1) - al) / (k + 1)
        comp_inf = (ver["flops"] + dr["flops"]) / (base["flops"] * al)
        spec_tps = (batch_size * al) * 1000.0 / round_ms
        sp = spec_tps / base_tps
        cost_1m_base = (1_000_000.0 / base_tps) * (cluster_hr / 3600.0)
        cost_1m_spec = (1_000_000.0 / spec_tps) * (cluster_hr / 3600.0)
        rows.append({
            "alpha": a,
            "al": round(al, 2),
            "wasted_verify_pct": round(wasted_frac * 100.0, 1),
            "compute_inflation": round(comp_inf, 2),
            "spec_tps": round(spec_tps, 1),
            "speedup": round(sp, 3),
            "cost_1m_base": round(cost_1m_base, 2),
            "cost_1m_spec": round(cost_1m_spec, 2),
            "cost_delta_pct": round((cost_1m_spec / cost_1m_base - 1.0) * 100.0, 1),
        })
    return rows


def sprt_acceptance_drift(
    alpha0: float = 0.78,
    alpha1: float = 0.62,
    fp_rate: float = 0.01,
    fn_rate: float = 0.05,
    trials: int = 4000,
    seed: int = 202612,
) -> dict:
    """Wald SPRT for detecting downward acceptance-rate drift (H0: p=alpha0 vs H1: p=alpha1).

    Each verified draft token is a Bernoulli(p) trial (1=accepted, 0=rejected).
    Log-likelihood increment:
      accept: ln(alpha1 / alpha0) < 0
      reject: ln((1 - alpha1) / (1 - alpha0)) > 0
    Upper alarm boundary ln A = ln((1 - beta) / fp), lower pass boundary ln B = ln(beta / (1 - fp)).
    """
    ln_a = math.log((1.0 - fn_rate) / fp_rate)
    ln_b = math.log(fn_rate / (1.0 - fp_rate))
    inc_acc = math.log(alpha1 / alpha0)
    inc_rej = math.log((1.0 - alpha1) / (1.0 - alpha0))

    kl_10 = alpha1 * math.log(alpha1 / alpha0) + (1.0 - alpha1) * math.log((1.0 - alpha1) / (1.0 - alpha0))
    kl_01 = alpha0 * math.log(alpha0 / alpha1) + (1.0 - alpha0) * math.log((1.0 - alpha0) / (1.0 - alpha1))
    e_n_h1 = (fn_rate * ln_b + (1.0 - fn_rate) * ln_a) / kl_10
    e_n_h0 = ((1.0 - fp_rate) * (-ln_b) + fp_rate * (-ln_a)) / kl_01

    rng = random.Random(seed)
    fp_hits, h0_steps = 0, []
    tp_hits, h1_steps = 0, []
    max_n = 2000

    for _ in range(trials):
        s = 0.0
        for step in range(1, max_n + 1):
            s += inc_acc if rng.random() < alpha0 else inc_rej
            if s >= ln_a:
                fp_hits += 1
                h0_steps.append(step)
                break
            if s <= ln_b:
                h0_steps.append(step)
                break
        else:
            h0_steps.append(max_n)

        s = 0.0
        for step in range(1, max_n + 1):
            s += inc_acc if rng.random() < alpha1 else inc_rej
            if s >= ln_a:
                tp_hits += 1
                h1_steps.append(step)
                break
            if s <= ln_b:
                h1_steps.append(step)
                break
        else:
            h1_steps.append(max_n)

    return {
        "alpha0": alpha0,
        "alpha1": alpha1,
        "ln_A": round(ln_a, 3),
        "ln_B": round(ln_b, 3),
        "inc_accept": round(inc_acc, 4),
        "inc_reject": round(inc_rej, 4),
        "theory_E_N_H1": round(e_n_h1, 1),
        "theory_E_N_H0": round(e_n_h0, 1),
        "mc_fp_rate": round(fp_hits / trials, 4),
        "mc_power": round(tp_hits / trials, 4),
        "mc_mean_N_H1": round(sum(h1_steps) / len(h1_steps), 1),
        "mc_mean_N_H0": round(sum(h0_steps) / len(h0_steps), 1),
    }


def cusum_acceptance_length(
    k_draft: int = 3,
    alpha0: float = 0.78,
    alpha1: float = 0.62,
    window_reqs: int = 16,
    slack_k: float = 0.50,
    thresh_h: float = 6.0,
    trials: int = 2000,
    seed: int = 202613,
) -> dict:
    """One-sided downward Page's CUSUM on batch-mean acceptance length AL.

    Each monitoring tick aggregates `window_reqs` verified sequences (1 decode iteration at B=16).
    Under geometric acceptance truncated at K:
      P(tau = m) = alpha^(m-1)*(1-alpha) for m=1..K, P(tau = K+1) = alpha^K.
    Standardize downward shift: z_t = (mu0 - AL_bar_t) / sigma_bar_0;
      S_t = max(0, S_{t-1} + z_t - slack_k); alarm when S_t >= thresh_h.
    """
    def trunc_geom_moments(a: float, k: int) -> tuple[float, float]:
        probs = [a ** (m - 1) * (1.0 - a) for m in range(1, k + 1)] + [a ** k]
        vals = list(range(1, k + 2))
        mu = sum(p * v for p, v in zip(probs, vals))
        var = sum(p * ((v - mu) ** 2) for p, v in zip(probs, vals))
        return mu, math.sqrt(var)

    mu0, sig0 = trunc_geom_moments(alpha0, k_draft)
    mu1, sig1 = trunc_geom_moments(alpha1, k_draft)
    sig_bar0 = sig0 / math.sqrt(window_reqs)
    shift_sigma = (mu0 - mu1) / sig_bar0

    def sample_al_bar(rng: random.Random, a: float) -> float:
        tot = 0
        for _ in range(window_reqs):
            acc = 1
            for _j in range(k_draft):
                if rng.random() < a:
                    acc += 1
                else:
                    break
            tot += acc
        return tot / window_reqs

    rng = random.Random(seed)
    arl1_runs = []
    for _ in range(trials):
        s = 0.0
        for t in range(1, 5000):
            z = (mu0 - sample_al_bar(rng, alpha1)) / sig_bar0
            s = max(0.0, s + z - slack_k)
            if s >= thresh_h:
                arl1_runs.append(t)
                break
        else:
            arl1_runs.append(5000)

    arl0_runs = []
    cap0 = 25000
    for _ in range(400):
        s = 0.0
        for t in range(1, cap0 + 1):
            z = (mu0 - sample_al_bar(rng, alpha0)) / sig_bar0
            s = max(0.0, s + z - slack_k)
            if s >= thresh_h:
                arl0_runs.append(t)
                break
        else:
            arl0_runs.append(cap0)

    return {
        "mu0_al": round(mu0, 3),
        "sig0_al": round(sig0, 3),
        "mu1_al": round(mu1, 3),
        "sig_bar0": round(sig_bar0, 3),
        "shift_sigma": round(shift_sigma, 2),
        "slack_k": slack_k,
        "thresh_h": thresh_h,
        "arl1_ticks": round(sum(arl1_runs) / len(arl1_runs), 2),
        "arl0_ticks": round(sum(arl0_runs) / len(arl0_runs), 1),
    }


# ---------------------------------------------------------------------------
# 5. PD Disaggregation Rebalancing & FP8 Multiplicative Coupling
# ---------------------------------------------------------------------------
def pd_rebalance_table(
    base_p_ratio: float = 0.25,
    base_d_ratio: float = 0.75,
    cluster_gpus: int = 32,
) -> list[dict]:
    """Recompute optimal P:D GPU split when Decode accelerates by factor S_D via Spec Decode.

    Aligned with AI-10: balanced cluster matches Prefill req/s = Decode req/s.
    If baseline balanced split is (P0, D0) and Decode speeds up by S_D (Prefill unchanged):
      P_share = (P0 * S_D) / (P0 * S_D + D0),  Cluster Gain = 1 / (P0 + D0 / S_D).
    """
    rows = []
    for sd in (1.0, 1.3, 1.6, 1.8, 2.0, 2.5):
        p_share = (base_p_ratio * sd) / (base_p_ratio * sd + base_d_ratio)
        d_share = 1.0 - p_share
        sys_gain_rebalanced = 1.0 / (base_p_ratio + base_d_ratio / sd)
        p_gpus = round(cluster_gpus * p_share)
        d_gpus = cluster_gpus - p_gpus
        rows.append({
            "decode_speedup": sd,
            "p_share_pct": round(p_share * 100.0, 1),
            "d_share_pct": round(d_share * 100.0, 1),
            "split_32gpu": f"{p_gpus}P:{d_gpus}D",
            "cluster_gain_rebalanced": round(sys_gain_rebalanced, 2),
            "cluster_gain_unbalanced": 1.00,
        })
    return rows


def pd_rdma_overhead(s_in: int = 8192) -> dict:
    """Compare RDMA transfer bytes from Prefill to Decode for target KV vs draft states (70B BF16).

    - Target KV (80 layers, 320 KiB/tok): S_in * 320 KiB.
    - EAGLE-3 / MTP hidden state (last prompt token, 3 fused layers or 1 layer): 3 * H * 2B = 48 KiB.
    - EAGLE-3 / MTP draft KV (1 layer, 4 KiB/tok): S_in * 4 KiB (1.25% of target KV).
    - Separate 8B draft KV (32 layers, 128 KiB/tok): S_in * 128 KiB (+40% RDMA payload).
    """
    target_kv_mib = s_in * LLAMA70B["kv_bytes_bf16"] / (1024 ** 2)
    eagle_hs_kib = 3 * LLAMA70B["hidden_size"] * 2 / 1024.0
    eagle_kv_mib = s_in * (LLAMA70B["kv_bytes_bf16"] / 80.0) / (1024 ** 2)
    draft8b_kv_mib = s_in * 131_072 / (1024 ** 2)
    return {
        "s_in": s_in,
        "target_kv_mib": round(target_kv_mib, 1),
        "eagle_hs_kib": round(eagle_hs_kib, 1),
        "eagle_kv_mib": round(eagle_kv_mib, 1),
        "eagle_kv_pct": round(eagle_kv_mib / target_kv_mib * 100.0, 2),
        "draft8b_kv_mib": round(draft8b_kv_mib, 1),
        "draft8b_kv_pct": round(draft8b_kv_mib / target_kv_mib * 100.0, 1),
    }


def fp8_spec_coupling(
    s_ctx: int = 4096,
    k: int = 4,
    alpha_bf16: float = 0.78,
    alpha_fp8: float = 0.75,  # illustrative 3pp quantization drop (cf. empirical 90%->87%)
) -> list[dict]:
    """Compare BF16 TP=4, W8A16 FP8 TP=4 (same 4 GPUs), and W8A8 FP8 TP=2 (half GPUs) + EAGLE-3."""
    rows = []
    al_bf = expected_accepted_geometric(alpha_bf16, k)
    al_fp = expected_accepted_geometric(alpha_fp8, k)
    for b in (1, 4, 8, 16, 32, 48, 64, 96):
        bf_base = target_verify_step_ms(b, 1, s_ctx, tp=4, mode="bf16")["step_ms"]
        bf_spec = target_verify_step_ms(b, k + 1, s_ctx, tp=4, mode="bf16")["step_ms"] + draft_steps_ms(b, k, s_ctx, tp=4, arch="eagle3", mode="bf16")["total_ms"]

        w8_base = target_verify_step_ms(b, 1, s_ctx, tp=4, mode="w8a16")["step_ms"]
        w8_spec = target_verify_step_ms(b, k + 1, s_ctx, tp=4, mode="w8a16")["step_ms"] + draft_steps_ms(b, k, s_ctx, tp=4, arch="eagle3", mode="w8a16")["total_ms"]

        fp_base = target_verify_step_ms(b, 1, s_ctx, tp=2, mode="fp8_w8a8")["step_ms"]
        fp_spec = target_verify_step_ms(b, k + 1, s_ctx, tp=2, mode="fp8_w8a8")["step_ms"] + draft_steps_ms(b, k, s_ctx, tp=2, arch="eagle3", mode="fp8_w8a8")["total_ms"]

        bf_base_g = (b * 1000.0 / bf_base) / 4.0
        bf_spec_g = (b * al_bf * 1000.0 / bf_spec) / 4.0
        w8_base_g = (b * 1000.0 / w8_base) / 4.0
        w8_spec_g = (b * al_fp * 1000.0 / w8_spec) / 4.0
        fp_base_g = (b * 1000.0 / fp_base) / 2.0
        fp_spec_g = (b * al_fp * 1000.0 / fp_spec) / 2.0

        rows.append({
            "B": b,
            "bf16_base_gpu": round(bf_base_g, 1),
            "bf16_spec_gain": round(bf_spec_g / bf_base_g, 2),
            "w8a16_base_gpu": round(w8_base_g, 1),
            "w8a16_spec_gain": round(w8_spec_g / w8_base_g, 2),
            "fp8_tp2_base_gpu": round(fp_base_g, 1),
            "fp8_tp2_spec_gpu": round(fp_spec_g, 1),
            "fp8_tp2_spec_gain": round(fp_spec_g / fp_base_g, 2),
            "fp8_spec_vs_bf16_base": round(fp_spec_g / bf_base_g, 2),
            "fp8_spec_itl_ms": round(fp_spec / al_fp, 1),
        })
    return rows


# ---------------------------------------------------------------------------
# 6. Section 5.4 Illustrative Incident: Burst + Drift Self-Acceleration Inversion
# ---------------------------------------------------------------------------
@dataclass
class PhaseResult:
    phase: str
    batch: int
    alpha: float
    base_tps: float
    base_itl_ms: float
    static_k: int
    static_tps: float
    static_itl_ms: float
    static_vs_base: float
    static_wasted_pct: float
    adapt_k: int
    adapt_tps: float
    adapt_itl_ms: float
    adapt_vs_base: float


def incident_5_4_simulation() -> list[PhaseResult]:
    """4x H100 W8A16 FP8 TP=4 Llama 3.1 70B + EAGLE-3 (S_ctx=4096) under 4 traffic/drift phases."""
    phases = [
        ("T1 晨间代码稳态", 8, 0.80),
        ("T2 午间并发爬升", 32, 0.65),
        ("T3 峰值+高温闲聊漂移", 64, 0.45),
        ("T4 过载+模板失配", 96, 0.30),
    ]
    out = []
    for name, b, a in phases:
        base_ms = target_verify_step_ms(b, 1, 4096, tp=4, mode="w8a16")["step_ms"]
        base_tps = b * 1000.0 / base_ms

        # Static K=4 (verify 5 tokens)
        k_st = 4
        al_st = expected_accepted_geometric(a, k_st)
        st_ms = target_verify_step_ms(b, k_st + 1, 4096, tp=4, mode="w8a16")["step_ms"] + draft_steps_ms(b, k_st, 4096, tp=4, arch="eagle3", mode="w8a16")["total_ms"]
        st_tps = b * al_st * 1000.0 / st_ms
        st_itl = st_ms / al_st
        st_waste = ((k_st + 1) - al_st) / (k_st + 1) * 100.0

        # Adaptive controller chooses K in {0, 1, 2, 3, 4} maximizing TPS
        best_k, best_tps, best_itl = 0, base_tps, base_ms
        for kk in (1, 2, 3, 4):
            al = expected_accepted_geometric(a, kk)
            ms = target_verify_step_ms(b, kk + 1, 4096, tp=4, mode="w8a16")["step_ms"] + draft_steps_ms(b, kk, 4096, tp=4, arch="eagle3", mode="w8a16")["total_ms"]
            tps = b * al * 1000.0 / ms
            if tps > best_tps:
                best_k, best_tps, best_itl = kk, tps, ms / al

        out.append(PhaseResult(
            phase=name,
            batch=b,
            alpha=a,
            base_tps=round(base_tps, 1),
            base_itl_ms=round(base_ms, 2),
            static_k=k_st,
            static_tps=round(st_tps, 1),
            static_itl_ms=round(st_itl, 2),
            static_vs_base=round(st_tps / base_tps, 3),
            static_wasted_pct=round(st_waste, 1),
            adapt_k=best_k,
            adapt_tps=round(best_tps, 1),
            adapt_itl_ms=round(best_itl, 2),
            adapt_vs_base=round(best_tps / base_tps, 3),
        ))
    return out


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    # 1. Exact geometric sum check
    for a in (0.3, 0.5, 0.78, 0.9, 1.0):
        for k in (0, 1, 3, 5):
            closed = expected_accepted_geometric(a, k)
            manual = 1.0 + sum(a ** i for i in range(1, k + 1))
            assert abs(closed - manual) < 1e-9, f"mismatch for a={a}, k={k}"

    # 2. Decay always < geometric for decay < 1
    assert expected_accepted_decay(0.85, 5, 0.88) < expected_accepted_geometric(0.85, 5)

    # 3. Break-even alpha increases with draft cost c
    be_eagle = optimal_k_and_breakeven(c=0.03)["breakeven_alpha"][4]
    be_draft = optimal_k_and_breakeven(c=0.12)["breakeven_alpha"][4]
    assert be_draft > be_eagle, "higher draft cost must require higher break-even alpha"

    # 4. W8A16 FP8 hits Roofline crossover strictly earlier than BF16 on the same 4xH100 (TP=4)
    bf_cross = roofline_batch_crossover(s_ctx=4096, tp=4, mode="bf16", k=4, alpha=0.55, batches=(1, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160))["crossover_b"]
    w8_cross = roofline_batch_crossover(s_ctx=4096, tp=4, mode="w8a16", k=4, alpha=0.55, batches=(1, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160))["crossover_b"]
    assert bf_cross is not None and w8_cross is not None and w8_cross < bf_cross, f"expected w8_cross({w8_cross}) < bf_cross({bf_cross})"

    # 5. Long context (32K) maintains speedup better at B=32 than short context (4K) under compute pressure
    sp_4k = roofline_batch_crossover(s_ctx=4096, tp=4, mode="w8a16", k=4, alpha=0.65, batches=(32,))["rows"][0]["speedup"]
    sp_32k = roofline_batch_crossover(s_ctx=32768, tp=4, mode="w8a16", k=4, alpha=0.65, batches=(32,))["rows"][0]["speedup"]
    assert sp_32k > sp_4k, f"expected 32K speedup ({sp_32k}) > 4K speedup ({sp_4k}) at B=32"

    # 6. SPRT false positive rate bounded & power high
    sp_res = sprt_acceptance_drift(trials=1000)
    assert sp_res["mc_fp_rate"] <= 0.025, f"SPRT FP too high: {sp_res['mc_fp_rate']}"
    assert sp_res["mc_power"] >= 0.90, f"SPRT power too low: {sp_res['mc_power']}"

    # 7. CUSUM ARL0 >> ARL1
    cu_res = cusum_acceptance_length(trials=500)
    assert cu_res["arl1_ticks"] < 20.0, f"CUSUM ARL1 too slow: {cu_res['arl1_ticks']}"
    assert cu_res["arl0_ticks"] > 200.0 * cu_res["arl1_ticks"], "CUSUM ARL0 not separated from ARL1"

    # 8. Incident 5.4 adaptive >= static across all phases, static inverts at T3/T4, adaptive drops to K=0 at T4
    inc = incident_5_4_simulation()
    for p in inc:
        assert p.adapt_tps >= p.static_tps - 1e-6
    assert inc[2].static_vs_base < 1.0 and inc[2].adapt_k < inc[0].adapt_k, f"expected T3 inversion & step-down, got {inc[2]}"
    assert inc[3].static_vs_base < 1.0 and inc[3].adapt_k == 0, f"expected T4 inversion & adapt_k=0, got {inc[3]}"

    print("SELFTEST PASS: all 8 mathematical and statistical invariants verified.")


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        run_selftest()
        return 0

    print("=== 1. Idealized Speedup & Optimal K* (v=1.0) ===")
    for label, c in [("EAGLE-3 (c=0.03)", 0.03), ("Native MTP (c=0.04)", 0.04), ("8B Draft Model (c=0.12)", 0.12)]:
        res = optimal_k_and_breakeven(c=c, v=1.0)
        print(f"\n[{label}] Break-even alpha_min (v=1.0): {res['breakeven_alpha']}")
        for r in res["rows"]:
            print(f"  alpha={r['alpha']:.2f} | K*={r['best_k']:2d} | AL={r['al_at_best_k']:.2f} | max_sp={r['best_speedup']:.3f}x | sp@K={r['sp_by_k']}")

    print("\n=== 1b. Realistic High-Batch Verification Penalty (v=1.5, c=0.03) ===")
    res_v = optimal_k_and_breakeven(c=0.03, v=1.5)
    print(f"  Break-even alpha_min (v=1.5): {res_v['breakeven_alpha']}")

    print("\n=== 1c. Per-Position Decay vs Geometric (alpha1=0.85, decay=0.88) ===")
    for k in (1, 2, 3, 4, 5, 8):
        g = expected_accepted_geometric(0.85, k)
        d = expected_accepted_decay(0.85, k, 0.88)
        print(f"  K={k} | geom_AL={g:.2f} | decay_AL={d:.2f} | gap={g-d:.2f}")

    print("\n=== 2. Three-Stage Roofline Batch-Size Crossover (Llama 3.1 70B on H100 SXM) ===")
    for kwargs in [
        dict(s_ctx=4096, tp=4, mode="bf16", k=4, alpha=0.75, arch="eagle3"),
        dict(s_ctx=4096, tp=4, mode="bf16", k=4, alpha=0.55, arch="eagle3"),
        dict(s_ctx=4096, tp=4, mode="w8a16", k=4, alpha=0.75, arch="eagle3"),
        dict(s_ctx=4096, tp=4, mode="w8a16", k=4, alpha=0.55, arch="eagle3"),
        dict(s_ctx=4096, tp=2, mode="fp8_w8a8", k=4, alpha=0.55, arch="eagle3"),
        dict(s_ctx=32768, tp=4, mode="w8a16", k=4, alpha=0.65, arch="eagle3", batches=(1, 4, 8, 16, 24, 32)),
        dict(s_ctx=4096, tp=4, mode="w8a16", k=4, alpha=0.65, arch="eagle3", batches=(1, 4, 8, 16, 24, 32)),
    ]:
        res = roofline_batch_crossover(**kwargs)
        print(f"\n[{res['config']}] AL={res['al']}, crossover_B={res['crossover_b']}")
        for r in res["rows"]:
            print(f"  B={r['B']:3d} | base={r['base_ms']:5.2f}ms ({r['base_tps']:6.1f} tok/s, AI={r['base_ai']:4.1f}) "
                  f"| ver={r['verify_ms']:5.2f}ms (AI={r['verify_ai']:5.1f} {r['verify_bn']:7s}) dr={r['draft_ms']:4.2f}ms "
                  f"| spec={r['spec_tps']:6.1f} tok/s | ITL={r['eff_itl_ms']:5.2f}ms | sp={r['speedup']:.3f}x | FLOPx={r['compute_inflation']:.2f}x")

    print("\n=== 3. KV Pool Overhead vs Quadratic Memory-Time Area (4xH100 BF16 TP=4, S_in=1024, L_out=1000) ===")
    for r in kv_pool_and_area_analysis():
        print(f"  {r['name']:22s} | netKV={r['net_kv_gib']:6.2f} GiB | effKV={r['eff_kv_kib_tok']:5.1f} KiB/tok "
              f"| 4K_conc={r['max_4k_conc']:3d} | sp@B16={r['speedup_b16']:.3f}x | ITL={r['eff_itl_ms']:5.2f}ms "
              f"| A_KV={r['area_gib_s']:5.2f} GiB*s | lam_max={r['lambda_max']:5.2f} req/s | netCap={r['net_cap_ratio']:.3f}x")

    print("\n=== 4. Self-Acceleration Cost & Economics (4xH100 W8A16 FP8, B=48, K=4, $14/hr cluster) ===")
    for r in self_acceleration_cost_table():
        print(f"  alpha={r['alpha']:.2f} | AL={r['al']:.2f} | waste={r['wasted_verify_pct']:4.1f}% | FLOPx={r['compute_inflation']:.2f}x "
              f"| TPS={r['spec_tps']:6.1f} ({r['speedup']:.3f}x) | $/1M: ${r['cost_1m_base']:.2f} -> ${r['cost_1m_spec']:.2f} ({r['cost_delta_pct']:+.1f}%)")

    print("\n=== 5. Acceptance-Rate Drift Monitoring (alpha0=0.78 -> alpha1=0.62) ===")
    print("  SPRT :", sprt_acceptance_drift())
    print("  CUSUM:", cusum_acceptance_length())

    print("\n=== 6. PD Disaggregation Rebalancing & RDMA Overhead (32 GPUs, base 1:3 = 8P:24D) ===")
    print("  RDMA (S_in=8192):", pd_rdma_overhead(8192))
    for r in pd_rebalance_table():
        print(f"  S_D={r['decode_speedup']:.1f}x | P={r['p_share_pct']:4.1f}% D={r['d_share_pct']:4.1f}% | 32GPU={r['split_32gpu']} "
              f"| cluster_gain(rebal)={r['cluster_gain_rebalanced']:.2f}x vs unbal={r['cluster_gain_unbalanced']:.2f}x")

    print("\n=== 7. FP8 Coupling (BF16 TP=4 vs W8A16 TP=4 vs FP8 W8A8 TP=2, K=4) ===")
    for r in fp8_spec_coupling():
        print(f"  B={r['B']:2d} | BF16/GPU={r['bf16_base_gpu']:5.1f} (spec {r['bf16_spec_gain']:.2f}x) "
              f"| W8A16/GPU={r['w8a16_base_gpu']:5.1f} (spec {r['w8a16_spec_gain']:.2f}x) "
              f"| FP8_TP2/GPU={r['fp8_tp2_base_gpu']:5.1f}->{r['fp8_tp2_spec_gpu']:5.1f} ({r['fp8_tp2_spec_gain']:.2f}x, vs BF16_base={r['fp8_spec_vs_bf16_base']:.2f}x, ITL={r['fp8_spec_itl_ms']:.1f}ms)")

    print("\n=== 8. Section 5.4 Illustrative Burst + Drift Incident (4xH100 W8A16 TP=4) ===")
    for p in incident_5_4_simulation():
        print(f"  {p.phase:16s} | B={p.batch:2d} alpha={p.alpha:.2f} | Base: {p.base_tps:6.1f} tok/s ({p.base_itl_ms:5.2f}ms) "
              f"| Static K=4: {p.static_tps:6.1f} tok/s ({p.static_vs_base:.3f}x), ITL={p.static_itl_ms:5.2f}ms, waste={p.static_wasted_pct:4.1f}% "
              f"| Adapt K={p.adapt_k}: {p.adapt_tps:6.1f} tok/s ({p.adapt_vs_base:.3f}x), ITL={p.adapt_itl_ms:5.2f}ms")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
