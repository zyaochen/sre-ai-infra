#!/usr/bin/env python3
"""Reproducible arithmetic & discrete-event simulation for AI-09.

Covers:
1. Llama 3.1 70B (BF16 / FP8 KV) parameter & KV Cache capacity on 4x H100 SXM 80GB (TP=2/4/8).
2. Roofline model for Prefill (compute-bound) vs Decode (memory-bandwidth-bound) and
   Chunked Prefill generation stall math.
3. Static vs Continuous Batching slot utilization and quadratic KV block-second scaling
   under heavy-tailed output lengths.
4. Discrete-event simulation of heavy-tailed reasoning/chat workload under PreemptionMode.RECOMPUTE:
   (a) arrival-rate sweep showing KV saturation -> RECOMPUTE preemption cliff, ITL P99 spike,
       and Goodput collapse vs KV-watermark admission + bounded-queue load shedding;
   (b) 30s burst-pulse metastable thrashing test (with client timeout retries) showing how
       RECOMPUTE + retries trap the engine in a low-Goodput metastable state after the burst ends.

Standard library only. All numbers cited in AI-09 prose and figures come from this script.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Constants verified from primary sources:
# - Llama 3.1 70B Instruct config.json (Hugging Face NousResearch mirror)
# - NVIDIA H100 SXM Tensor Core GPU specs (nvidia.com/en-us/data-center/h100/)
# ---------------------------------------------------------------------------
LLAMA70B = {
    "layers": 80,
    "hidden_size": 8192,
    "num_attention_heads": 64,
    "num_kv_heads": 8,
    "intermediate_size": 28672,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
}

H100_SXM = {
    "hbm_gib": 80.0,            # Nominal 80 GB HBM3 per GPU (treated as 80 GiB budget base)
    "bf16_dense_tflops": 989.0, # 1,979 TFLOPS with 2:4 sparsity -> 989.5 dense (rounded to 989)
    "hbm_bw_tb_s": 3.35,        # 3.35 TB/s HBM3 bandwidth
    "nvlink_gb_s": 900.0,       # 4th-gen NVLink 900 GB/s bidirectional
}


def llama31_70b_kv_capacity() -> dict:
    """Compute exact Llama 3.1 70B weight size, per-token KV cache, and TP=2/4/8 token pools.

    Formula:
      head_dim = hidden_size / num_attention_heads
      kv_bytes_per_token = 2 (K,V) * layers * num_kv_heads * head_dim * dtype_bytes
      param_count = 2 * vocab * hidden + layers * (
          hidden^2 + 2 * hidden * (num_kv_heads * head_dim) + hidden^2
          + 3 * hidden * intermediate + 2 * hidden
      ) + hidden
    Sources: Llama 3.1 70B config.json; NVIDIA H100 SXM specs.
    """
    L = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    n_q = LLAMA70B["num_attention_heads"]
    n_kv = LLAMA70B["num_kv_heads"]
    ffn = LLAMA70B["intermediate_size"]
    V = LLAMA70B["vocab_size"]
    d_h = H // n_q  # 128

    embed_lm = 2 * V * H
    per_layer = (
        H * H                       # W_q
        + 2 * H * (n_kv * d_h)      # W_k, W_v
        + H * H                     # W_o
        + 3 * H * ffn               # W_gate, W_up, W_down
        + 2 * H                     # input & post-attention RMSNorm
    )
    total_params = embed_lm + L * per_layer + H
    weights_gib_bf16 = total_params * 2 / (1024 ** 3)
    weights_gb_dec = total_params * 2 / 1e9

    kv_bytes_bf16 = 2 * L * n_kv * d_h * 2  # 327,680 B = 320 KiB
    kv_kib_bf16 = kv_bytes_bf16 / 1024
    kv_kib_fp8 = kv_kib_bf16 / 2
    kv_kib_mha_bf16 = (2 * L * n_q * d_h * 2) / 1024  # 2,560 KiB
    block_size = 16
    block_mib_bf16 = (kv_bytes_bf16 * block_size) / (1024 ** 2)

    util = 0.90
    usable_per_gpu = H100_SXM["hbm_gib"] * util  # 72.0 GiB
    runtime_overhead_per_gpu = 4.00  # Illustrative activation + CUDA graph + framework reserve
    tp_table = []
    for tp in (2, 4, 8):
        w_gpu = weights_gib_bf16 / tp
        kv_gpu = max(0.0, usable_per_gpu - w_gpu - runtime_overhead_per_gpu)
        kv_total_gib = kv_gpu * tp
        max_tokens_bf16 = int((kv_total_gib * (1024 ** 3)) // kv_bytes_bf16)
        max_tokens_fp8 = max_tokens_bf16 * 2
        max_blocks_bf16 = max_tokens_bf16 // block_size
        tp_table.append({
            "tp": tp,
            "weights_gib_per_gpu": round(w_gpu, 2),
            "kv_gib_per_gpu": round(kv_gpu, 2),
            "kv_total_gib": round(kv_total_gib, 2),
            "max_tokens_bf16": max_tokens_bf16,
            "max_tokens_fp8": max_tokens_fp8,
            "max_blocks_bf16": max_blocks_bf16,
            "conc_1k": max_tokens_bf16 // 1024,
            "conc_4k": max_tokens_bf16 // 4096,
            "conc_16k": max_tokens_bf16 // 16384,
            "conc_128k": max_tokens_bf16 // 131072,
        })

    return {
        "head_dim": d_h,
        "total_params": total_params,
        "total_params_b": round(total_params / 1e9, 2),
        "weights_gib_bf16": round(weights_gib_bf16, 2),
        "weights_gb_dec": round(weights_gb_dec, 2),
        "kv_bytes_bf16": kv_bytes_bf16,
        "kv_kib_bf16": kv_kib_bf16,
        "kv_kib_fp8": kv_kib_fp8,
        "kv_kib_mha_bf16": kv_kib_mha_bf16,
        "gqa_reduction": n_q // n_kv,
        "block_size": block_size,
        "block_mib_bf16": block_mib_bf16,
        "usable_per_gpu_gib": usable_per_gpu,
        "runtime_overhead_gib": runtime_overhead_per_gpu,
        "tp_table": tp_table,
    }


def roofline_prefill_vs_decode(kv_info: dict) -> dict:
    """Compute Roofline ridge point, Decode vs Prefill step times, and Chunked Prefill stall reduction.

    Formulas (4x H100 SXM, TP=4, BF16):
      Aggregate dense compute C = 4 * 989 = 3,956 TFLOPS
      Aggregate HBM3 bandwidth BW = 4 * 3.35 = 13.40 TB/s
      Hardware ridge point I_ridge = C / BW = 295.2 FLOP/B
      Decode step (batch B, context S_ctx):
        FLOPs = 2 * N * B + B * 4 * L * H * S_ctx
        Bytes = 2 * N + B * S_ctx * kv_bytes_bf16
      Prefill pass (prompt length S_in):
        FLOPs = 2 * N * S_in + 2 * L * H * S_in^2   (causal attention: half of 4*L*H*S^2)
        Bytes = 2 * N + S_in * kv_bytes_bf16
    Effective efficiency factors (illustrative hardware realization):
      eta_compute = 0.50 (50% MFU), eta_bw = 0.70 (70% effective HBM3 bandwidth),
      fixed TP AllReduce + kernel launch overhead per step = 2.0 ms.
    """
    tp = 4
    C_tflops = tp * H100_SXM["bf16_dense_tflops"]  # 3956.0 TFLOPS
    BW_tb_s = tp * H100_SXM["hbm_bw_tb_s"]         # 13.40 TB/s
    I_ridge = (C_tflops * 1e12) / (BW_tb_s * 1e12) # 295.22 FLOP/B

    N = kv_info["total_params"]
    L = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    kv_b = kv_info["kv_bytes_bf16"]
    weight_bytes = 2 * N

    eta_c = 0.50
    eta_bw = 0.70
    fixed_ms = 2.0

    s_ctx = 4096
    decode_rows = []
    for b in (1, 8, 32, 64, 112, 295):
        flops = 2 * N * b + b * 4 * L * H * s_ctx
        mem_bytes = weight_bytes + b * s_ctx * kv_b
        ai = flops / mem_bytes
        t_comp_ideal_ms = (flops / (C_tflops * 1e12)) * 1e3
        t_mem_ideal_ms = (mem_bytes / (BW_tb_s * 1e12)) * 1e3
        t_eff_ms = max(t_comp_ideal_ms / eta_c, t_mem_ideal_ms / eta_bw) + fixed_ms
        decode_tput = b / (t_eff_ms / 1e3)
        ach_tflops = (flops / (t_eff_ms / 1e3)) / 1e12
        decode_rows.append({
            "batch": b,
            "ai_flop_per_byte": round(ai, 1),
            "ach_tflops": round(ach_tflops, 1),
            "t_comp_ideal_ms": round(t_comp_ideal_ms, 2),
            "t_mem_ideal_ms": round(t_mem_ideal_ms, 2),
            "t_eff_ms": round(t_eff_ms, 1),
            "tput_tok_s": round(decode_tput, 0),
            "bound": "Memory" if ai < I_ridge else "Compute",
        })

    b_dec = 64
    prefill_rows = []
    for chunk in (512, 1024, 2048, 4096, 8192):
        flops_pf = 2 * N * chunk + 2 * L * H * chunk * (chunk if chunk == 8192 else 4096)
        flops_dec = 2 * N * b_dec + b_dec * 4 * L * H * s_ctx
        total_flops = flops_pf + flops_dec
        total_bytes = weight_bytes + b_dec * s_ctx * kv_b + chunk * kv_b
        ai = total_flops / total_bytes
        t_comp_ideal_ms = (total_flops / (C_tflops * 1e12)) * 1e3
        t_mem_ideal_ms = (total_bytes / (BW_tb_s * 1e12)) * 1e3
        t_step_eff_ms = max(t_comp_ideal_ms / eta_c, t_mem_ideal_ms / eta_bw) + fixed_ms
        hybrid_ach_tflops = (total_flops / (t_step_eff_ms / 1e3)) / 1e12

        pf_only_flops = 2 * N * chunk + 2 * L * H * (chunk ** 2)
        pf_only_bytes = weight_bytes + chunk * kv_b
        pf_only_ai = pf_only_flops / pf_only_bytes
        pf_only_eff_ms = max(
            (pf_only_flops / (C_tflops * 1e12)) * 1e3 / eta_c,
            (pf_only_bytes / (BW_tb_s * 1e12)) * 1e3 / eta_bw,
        ) + fixed_ms
        pf_only_ach_tflops = (pf_only_flops / (pf_only_eff_ms / 1e3)) / 1e12
        prefill_rows.append({
            "chunk_tokens": chunk,
            "hybrid_ai": round(ai, 1),
            "hybrid_ach_tflops": round(hybrid_ach_tflops, 1),
            "hybrid_step_ms": round(t_step_eff_ms, 1),
            "pf_only_ai": round(pf_only_ai, 1),
            "pf_only_ach_tflops": round(pf_only_ach_tflops, 1),
            "pf_only_ms": round(pf_only_eff_ms, 1),
            "chunks_for_8k": 8192 // chunk,
        })

    return {
        "agg_bf16_tflops": C_tflops,
        "agg_hbm_tb_s": BW_tb_s,
        "ridge_point": round(I_ridge, 1),
        "decode_rows": decode_rows,
        "prefill_rows": prefill_rows,
    }


def static_vs_continuous_and_kv_area() -> dict:
    """Compare Static vs Continuous Batching and compute quadratic KV memory-time area.

    Scenario A (Batching slot waste):
      B = 32 requests in a batch: 28 short (100 out tokens), 3 medium (500 out), 1 tail (2000 out).
    Scenario B (Quadratic KV block-second scaling):
      Fixed prompt S_in = 1,024 tokens, ITL = 30 ms, compare L_out in (100, 200, 500, 1000, 2000, 4000).
      KV memory-time area (GiB*s) = KV_tok_GiB * ITL_s * (S_in * L_out + L_out * (L_out + 1) / 2).
    """
    outputs = [100] * 28 + [500] * 3 + [2000] * 1
    B = len(outputs)
    useful_tokens = sum(outputs)
    max_len = max(outputs)
    static_slots = B * max_len
    static_util = useful_tokens / static_slots
    speedup = static_slots / useful_tokens
    mean_out = useful_tokens / B

    s_in = 1024
    itl_s = 0.030
    kv_gib_per_tok = 327680 / (1024 ** 3)
    area_rows = []
    base_area = None
    for l_out in (100, 200, 500, 1000, 2000, 4000):
        peak_kv_gib = (s_in + l_out) * kv_gib_per_tok
        area_gib_s = kv_gib_per_tok * itl_s * (s_in * l_out + l_out * (l_out + 1) / 2)
        if base_area is None:
            base_area = area_gib_s
        area_rows.append({
            "l_out": l_out,
            "duration_s": round(l_out * itl_s, 1),
            "peak_kv_gib": round(peak_kv_gib, 3),
            "area_gib_s": round(area_gib_s, 2),
            "area_ratio_vs_100": round(area_gib_s / base_area, 1),
        })

    return {
        "batch_size": B,
        "useful_tokens": useful_tokens,
        "mean_out": round(mean_out, 1),
        "max_out": max_len,
        "static_slots": static_slots,
        "static_util_pct": round(static_util * 100, 2),
        "static_waste_pct": round((1 - static_util) * 100, 2),
        "continuous_slot_gain": round(speedup, 2),
        "area_rows": area_rows,
    }


@dataclass
class SimRequest:
    req_id: int
    arrival_s: float
    prompt_len: int
    target_out: int
    prefill_done: int = 0
    gen_done: int = 0
    kv_held: int = 0
    first_token_s: float = -1.0
    finish_s: float = -1.0
    last_token_s: float = -1.0
    preemptions: int = 0
    retry_left: int = 0
    itls: list[float] = field(default_factory=list)

    @property
    def total_needed_prefill(self) -> int:
        return self.prompt_len + self.gen_done

    @property
    def remaining_prefill(self) -> int:
        return max(0, self.total_needed_prefill - self.prefill_done)


def _step_duration_s(prefill_toks: int, decode_reqs: int, total_kv_tokens: int) -> float:
    """Calibrated 4x H100 TP=4 Llama 3.1 70B BF16 hybrid iteration step time (seconds)."""
    N = 70_553_706_496
    L = 80
    H = 8192
    kv_b = 327_680
    C_eff = 3956e12 * 0.50
    BW_eff = 13.40e12 * 0.70

    avg_ctx = (total_kv_tokens / max(1, decode_reqs)) if decode_reqs > 0 else 2048
    flops = (
        2 * N * (prefill_toks + decode_reqs)
        + decode_reqs * 4 * L * H * avg_ctx
        + 2 * L * H * prefill_toks * min(4096, max(1024, prefill_toks))
    )
    mem_bytes = 2 * N + total_kv_tokens * kv_b + prefill_toks * kv_b
    return max(flops / C_eff, mem_bytes / BW_eff) + 0.002


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(math.ceil(p / 100.0 * len(s))) - 1)
    return s[max(0, idx)]


def run_sim(
    arrival_schedule: list[tuple[float, float]],
    max_num_seqs: int,
    kv_pool_tokens: int = 460_663,
    kv_admit_limit_ratio: float = 1.0,
    max_wait_queue: int | None = None,
    max_batched_tokens: int = 1024,
    client_ttft_timeout_s: float | None = None,
    max_retries: int = 0,
    seed: int = 2026,
    ttft_slo_s: float = 2.0,
    itl_p99_slo_s: float = 0.120,
    sample_interval_s: float = 30.0,
) -> dict:
    """Discrete-event iteration-level simulator for vLLM V1 Chunked Prefill + RECOMPUTE.

    Heavy-tailed reasoning/chat workload (synthetic, illustrative):
      Prompt length: 75% standard (U[512, 1536]), 25% long context (U[2048, 4096]).
        Mean prompt ~1,536 tokens.
      Output length: 75% normal (U[100, 300]), 25% heavy-tail long generation (U[1800, 4200]).
        Mean output ~900 tokens (peak KV per request up to ~8,296 tokens).
    """
    rng = random.Random(seed)
    arrivals: list[SimRequest] = []
    t = 0.0
    rid = 0
    total_horizon = sum(d for d, _ in arrival_schedule)
    for dur, lam in arrival_schedule:
        seg_end = t + dur
        while True:
            dt = rng.expovariate(lam)
            t += dt
            if t >= seg_end:
                t = seg_end
                break
            p_len = rng.randint(2048, 4096) if rng.random() < 0.25 else rng.randint(512, 1536)
            o_len = rng.randint(1800, 4200) if rng.random() < 0.25 else rng.randint(100, 300)
            arrivals.append(
                SimRequest(
                    req_id=rid,
                    arrival_s=t,
                    prompt_len=p_len,
                    target_out=o_len,
                    retry_left=max_retries,
                )
            )
            rid += 1

    waiting: list[SimRequest] = []
    running: list[SimRequest] = []
    completed: list[SimRequest] = []
    rejected = 0
    timed_out = 0
    idx = 0
    now = 0.0
    kv_used = 0
    total_preemptions = 0
    decode_preemptions = 0
    total_recompute_toks = 0
    total_prompt_toks = 0
    admit_cap_tokens = int(kv_pool_tokens * kv_admit_limit_ratio)

    next_snap = sample_interval_s
    snaps = []
    prev_preemptions = 0
    prev_good = 0
    prev_comp = 0
    good_completed = 0

    def is_good(r: SimRequest) -> bool:
        ttft = r.first_token_s - r.arrival_s
        p99_i = _percentile(r.itls, 99) if r.itls else 0.0
        return (ttft <= ttft_slo_s) and (p99_i <= itl_p99_slo_s)

    while now < total_horizon:
        while idx < len(arrivals) and arrivals[idx].arrival_s <= now:
            req_in = arrivals[idx]
            idx += 1
            if max_wait_queue is not None and len(waiting) >= max_wait_queue:
                rejected += 1
            else:
                waiting.append(req_in)

        if client_ttft_timeout_s is not None and waiting:
            new_waiting = []
            retries_to_add = []
            for w in waiting:
                if w.first_token_s < 0 and (now - w.arrival_s) > client_ttft_timeout_s:
                    timed_out += 1
                    if w.retry_left > 0:
                        retries_to_add.append(
                            SimRequest(
                                req_id=rid,
                                arrival_s=now,
                                prompt_len=w.prompt_len,
                                target_out=w.target_out,
                                retry_left=w.retry_left - 1,
                            )
                        )
                        rid += 1
                else:
                    new_waiting.append(w)
            waiting = new_waiting + retries_to_add

        if not running and not waiting:
            if idx < len(arrivals):
                now = arrivals[idx].arrival_s
                continue
            break

        token_budget = max_batched_tokens
        step_prefill_toks = 0
        step_decode_reqs = 0
        decoded_this_step: set[int] = set()
        prefill_finished_this_step: set[int] = set()

        # 1. Schedule running requests (decode-first, vLLM V1 policy)
        i = 0
        while i < len(running):
            req = running[i]
            rem_pf = req.remaining_prefill
            if rem_pf > 0:
                take = min(rem_pf, token_budget)
                if take <= 0:
                    i += 1
                    continue
                evicted_self = False
                while kv_used + take > kv_pool_tokens and len(running) > 1:
                    victim = running.pop()
                    kv_used -= victim.kv_held
                    victim.kv_held = 0
                    if victim.gen_done > 0:
                        decode_preemptions += 1
                    victim.prefill_done = 0
                    victim.preemptions += 1
                    total_recompute_toks += victim.prompt_len + victim.gen_done
                    total_preemptions += 1
                    waiting.insert(0, victim)
                    if victim is req:
                        evicted_self = True
                        break
                if evicted_self:
                    continue
                if kv_used + take <= kv_pool_tokens:
                    req.prefill_done += take
                    req.kv_held += take
                    kv_used += take
                    step_prefill_toks += take
                    token_budget -= take
                    if req.remaining_prefill == 0:
                        prefill_finished_this_step.add(req.req_id)
                i += 1
            else:
                if token_budget < 1:
                    i += 1
                    continue
                evicted_self = False
                while kv_used + 1 > kv_pool_tokens and len(running) > 1:
                    victim = running.pop()
                    kv_used -= victim.kv_held
                    victim.kv_held = 0
                    if victim.gen_done > 0:
                        decode_preemptions += 1
                    victim.prefill_done = 0
                    victim.preemptions += 1
                    total_recompute_toks += victim.prompt_len + victim.gen_done
                    total_preemptions += 1
                    waiting.insert(0, victim)
                    if victim is req:
                        evicted_self = True
                        break
                if evicted_self:
                    continue
                if kv_used + 1 <= kv_pool_tokens:
                    req.kv_held += 1
                    kv_used += 1
                    step_decode_reqs += 1
                    token_budget -= 1
                    decoded_this_step.add(req.req_id)
                i += 1

        # 2. Admit waiting requests
        while waiting and len(running) < max_num_seqs and token_budget > 0:
            cand = waiting[0]
            first_chunk = min(cand.remaining_prefill, token_budget)
            need_check = first_chunk if kv_admit_limit_ratio >= 0.999 else cand.remaining_prefill
            if kv_used + need_check > admit_cap_tokens:
                break
            waiting.pop(0)
            cand.prefill_done += first_chunk
            cand.kv_held += first_chunk
            kv_used += first_chunk
            step_prefill_toks += first_chunk
            token_budget -= first_chunk
            if cand.remaining_prefill == 0:
                prefill_finished_this_step.add(cand.req_id)
            running.append(cand)

        total_prompt_toks += step_prefill_toks
        dt = _step_duration_s(step_prefill_toks, step_decode_reqs, kv_used)
        now += dt

        # 3. Advance request states
        still_running = []
        for req in running:
            if req.req_id in prefill_finished_this_step:
                if req.first_token_s < 0:
                    req.first_token_s = now
                    req.last_token_s = now
                    req.gen_done += 1
                else:
                    itl = now - req.last_token_s
                    req.itls.append(itl)
                    req.last_token_s = now
                    req.gen_done += 1
            elif req.req_id in decoded_this_step:
                itl = now - req.last_token_s
                req.itls.append(itl)
                req.last_token_s = now
                req.gen_done += 1

            if req.gen_done >= req.target_out:
                req.finish_s = now
                kv_used -= req.kv_held
                req.kv_held = 0
                completed.append(req)
                if is_good(req):
                    good_completed += 1
            else:
                still_running.append(req)
        running = still_running

        while now >= next_snap and next_snap <= total_horizon:
            snaps.append({
                "t_s": int(next_snap),
                "kv_util_pct": round(100.0 * kv_used / kv_pool_tokens, 1),
                "running": len(running),
                "waiting": len(waiting),
                "preemptions_win": total_preemptions - prev_preemptions,
                "tput_rps": round((len(completed) - prev_comp) / sample_interval_s, 2),
                "goodput_rps": round((good_completed - prev_good) / sample_interval_s, 2),
            })
            prev_preemptions = total_preemptions
            prev_good = good_completed
            prev_comp = len(completed)
            next_snap += sample_interval_s

    cutoff = 60.0 if total_horizon >= 240.0 else 0.0
    steady = [r for r in completed if r.arrival_s >= cutoff]
    eval_dur = max(1.0, total_horizon - cutoff)
    ttfts = [r.first_token_s - r.arrival_s for r in steady if r.first_token_s > 0]
    req_max_itls = [max(r.itls) * 1000.0 for r in steady if r.itls]
    good_steady = [r for r in steady if is_good(r)]
    base_prompt = max(1, total_prompt_toks - total_recompute_toks)
    recompute_overhead_pct = round(100.0 * total_recompute_toks / base_prompt, 1)
    return {
        "completed": len(steady),
        "rejected": rejected,
        "timed_out": timed_out,
        "throughput_rps": round(len(steady) / eval_dur, 2),
        "goodput_rps": round(len(good_steady) / eval_dur, 2),
        "slo_attain_pct": round(100.0 * len(good_steady) / max(1, len(steady)), 1),
        "ttft_p50_ms": round(_percentile(ttfts, 50) * 1000.0, 0),
        "ttft_p99_ms": round(_percentile(ttfts, 99) * 1000.0, 0),
        "req_max_itl_p95_ms": round(_percentile(req_max_itls, 95), 1),
        "req_max_itl_p99_ms": round(_percentile(req_max_itls, 99), 1),
        "total_preemptions": total_preemptions,
        "decode_preemptions": decode_preemptions,
        "recompute_amp_pct": recompute_overhead_pct,
        "end_waiting": len(waiting),
        "snaps": snaps,
    }


def simulate_goodput_sweep() -> list[dict]:
    """Sweep arrival rate lambda on 4x H100 Llama 3.1 70B with heavy-tailed outputs."""
    rows = []
    for lam in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        res_unbounded = run_sim(
            [(240.0, lam)],
            max_num_seqs=256,
            kv_admit_limit_ratio=1.0,
            max_wait_queue=None,
            seed=2026,
        )
        res_guarded = run_sim(
            [(240.0, lam)],
            max_num_seqs=140,
            kv_admit_limit_ratio=0.82,
            max_wait_queue=3,
            seed=2026,
        )
        rows.append({
            "lambda": lam,
            "unbounded": {k: v for k, v in res_unbounded.items() if k != "snaps"},
            "guarded": {k: v for k, v in res_guarded.items() if k != "snaps"},
        })
    return rows


def simulate_burst_metastable() -> dict:
    """Burst pulse (90s@3.6 -> 30s@7.5 -> 180s@3.6 req/s) with client timeout=4s, 1 retry."""
    schedule = [(90.0, 3.6), (30.0, 7.5), (180.0, 3.6)]
    unbounded = run_sim(
        schedule,
        max_num_seqs=256,
        kv_admit_limit_ratio=1.0,
        max_wait_queue=None,
        client_ttft_timeout_s=4.0,
        max_retries=1,
        seed=77,
        sample_interval_s=30.0,
    )
    guarded = run_sim(
        schedule,
        max_num_seqs=140,
        kv_admit_limit_ratio=0.82,
        max_wait_queue=3,
        client_ttft_timeout_s=4.0,
        max_retries=1,
        seed=77,
        sample_interval_s=30.0,
    )
    return {"unbounded": unbounded, "guarded": guarded}


if __name__ == "__main__":
    kv = llama31_70b_kv_capacity()
    print("=== 1. Llama 3.1 70B KV Cache Capacity (4x H100 SXM 80GB) ===", flush=True)
    print(f"Params: {kv['total_params']:,} ({kv['total_params_b']} B), BF16 weights: {kv['weights_gib_bf16']} GiB ({kv['weights_gb_dec']} GB)")
    print(f"KV/token BF16 (GQA 8): {kv['kv_bytes_bf16']:,} B = {kv['kv_kib_bf16']:.0f} KiB/tok | FP8: {kv['kv_kib_fp8']:.0f} KiB/tok | MHA(64): {kv['kv_kib_mha_bf16']:.0f} KiB/tok ({kv['gqa_reduction']}x)")
    print(f"Block (16 tok) BF16: {kv['block_mib_bf16']:.1f} MiB total")
    for r in kv["tp_table"]:
        print(
            f"  TP={r['tp']}: w={r['weights_gib_per_gpu']} GiB/GPU, kv={r['kv_gib_per_gpu']} GiB/GPU "
            f"(total {r['kv_total_gib']} GiB), max_tok_BF16={r['max_tokens_bf16']:,}, max_tok_FP8={r['max_tokens_fp8']:,}, "
            f"blocks={r['max_blocks_bf16']:,}, conc@1K/4K/16K/128K={r['conc_1k']}/{r['conc_4k']}/{r['conc_16k']}/{r['conc_128k']}"
        )

    rf = roofline_prefill_vs_decode(kv)
    print("\n=== 2. Roofline: 4x H100 SXM (TP=4, BF16) ===", flush=True)
    print(f"Agg Compute: {rf['agg_bf16_tflops']} TFLOPS, Agg HBM3 BW: {rf['agg_hbm_tb_s']} TB/s, Ridge Point: {rf['ridge_point']} FLOP/B")
    print("Decode @ S_ctx=4096:")
    for r in rf["decode_rows"]:
        print(f"  B={r['batch']:>3}: AI={r['ai_flop_per_byte']:>5.1f} FLOP/B ({r['bound']:<7}), ach={r['ach_tflops']:>6.1f} TFLOPS, ideal comp={r['t_comp_ideal_ms']:>5.2f} ms, mem={r['t_mem_ideal_ms']:>5.2f} ms, eff={r['t_eff_ms']:>5.1f} ms, tput={r['tput_tok_s']:>6.0f} tok/s")
    print("Prefill Chunk + 64 Active Decodes @ S_ctx=4096:")
    for r in rf["prefill_rows"]:
        print(f"  chunk={r['chunk_tokens']:>4} ({r['chunks_for_8k']:>2}x for 8K): hybrid_AI={r['hybrid_ai']:>5.1f}, ach={r['hybrid_ach_tflops']:>6.1f} TFLOPS, hybrid_step={r['hybrid_step_ms']:>5.1f} ms | pf_only_AI={r['pf_only_ai']:>5.1f}, pf_ach={r['pf_only_ach_tflops']:>6.1f} TFLOPS, pf_only={r['pf_only_ms']:>5.1f} ms")

    sc = static_vs_continuous_and_kv_area()
    print("\n=== 3. Static vs Continuous Batching & Quadratic KV Area ===", flush=True)
    print(f"B={sc['batch_size']}, mean_out={sc['mean_out']}, max_out={sc['max_out']}, useful={sc['useful_tokens']:,}, static_slots={sc['static_slots']:,}, util={sc['static_util_pct']}%, waste={sc['static_waste_pct']}%, gain={sc['continuous_slot_gain']}x")
    for r in sc["area_rows"]:
        print(f"  L_out={r['l_out']:>4}: dur={r['duration_s']:>5.1f}s, peak_KV={r['peak_kv_gib']:.3f} GiB, area={r['area_gib_s']:>6.2f} GiB*s ({r['area_ratio_vs_100']:>5.1f}x vs 100)")

    print("\n=== 4a. Heavy-Tail Arrival Rate Sweep (Unbounded RECOMPUTE vs Guarded Admission) ===", flush=True)
    for row in simulate_goodput_sweep():
        u = row["unbounded"]
        g = row["guarded"]
        print(
            f"  lam={row['lambda']:>3.1f} | Unbounded: tput={u['throughput_rps']:>4.2f}, goodput={u['goodput_rps']:>4.2f} ({u['slo_attain_pct']:>5.1f}%), "
            f"TTFT99={u['ttft_p99_ms']:>6.0f}ms, maxITL99={u['req_max_itl_p99_ms']:>6.1f}ms, preempts={u['total_preemptions']:>4} (dec={u['decode_preemptions']:>4}, +{u['recompute_amp_pct']}%) | "
            f"Guarded: tput={g['throughput_rps']:>4.2f}, goodput={g['goodput_rps']:>4.2f} ({g['slo_attain_pct']:>5.1f}%), "
            f"TTFT99={g['ttft_p99_ms']:>6.0f}ms, maxITL99={g['req_max_itl_p99_ms']:>6.1f}ms, preempts={g['total_preemptions']:>3}, rej={g['rejected']:>3}",
            flush=True,
        )

    print("\n=== 4b. Burst Pulse Metastable Test (90s@3.6 -> 30s@7.5 -> 180s@3.6 req/s, timeout=4s, 1 retry) ===", flush=True)
    bm = simulate_burst_metastable()
    for label in ("unbounded", "guarded"):
        d = bm[label]
        print(f"  [{label}] preempts={d['total_preemptions']} (dec={d['decode_preemptions']}, +{d['recompute_amp_pct']}%), rej={d['rejected']}, to={d['timed_out']}, tput={d['throughput_rps']}, goodput={d['goodput_rps']} rps ({d['slo_attain_pct']}%), TTFT99={d['ttft_p99_ms']}ms, maxITL99={d['req_max_itl_p99_ms']}ms")
        for s in d["snaps"]:
            print(f"    t={s['t_s']:>3}s: KV={s['kv_util_pct']:>5.1f}%, run={s['running']:>3}, wait={s['waiting']:>3}, preempts={s['preemptions_win']:>3}, tput={s['tput_rps']:>4.2f}, goodput={s['goodput_rps']:>4.2f}")
