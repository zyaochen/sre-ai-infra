#!/usr/bin/env python3
"""Reproducible arithmetic & discrete-event simulation for AI-17:
Multimodal & Diffusion Serving Pipelines.

All models, formulas, and constants are self-contained using Python stdlib only.
Run: python3 calc/17.py
"""

import heapq
import math
import random
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Hardware & Model Constants (calibrated to primary specs)
# ---------------------------------------------------------------------------
# NVIDIA H100 SXM 80 GB HBM3: 989 TFLOPS dense BF16, 3.35 TB/s HBM3.
# Budget basis: 80.0 GiB per GPU (see AI-09口径 note: vendor 80 GB decimal vs ~79.65 GiB nvidia-smi).
H100_BF16_DENSE_TFLOPS = 989.0
H100_HBM_BW_TBS = 3.35
H100_MEM_GIB = 80.0
GPU_MEM_UTIL = 0.90
RUNTIME_OVERHEAD_GIB_PER_GPU = 4.0

# Qwen2-VL-72B-Instruct exact architecture from HuggingFace config.json & preprocessor_config.json
QWEN2VL_72B = {
    "L": 80,
    "H": 8192,
    "n_q": 64,
    "n_kv": 8,
    "d_h": 128,
    "ffn": 29568,
    "vocab": 152064,
    "max_ctx": 32768,
    "vit_depth": 32,
    "vit_dim": 1280,
    "vit_mlp_ratio": 4,
    "patch_size": 14,
    "merge_size": 2,
    "temporal_patch_size": 2,
    "min_pixels": 3136,
    "max_pixels": 12845056,
}


def qwen2vl_exact_params(cfg=QWEN2VL_72B):
    """Compute exact LLM + Vision Encoder parameter counts from Qwen2-VL-72B config.json."""
    L, H, n_q, n_kv, d_h, ffn, V = (
        cfg["L"], cfg["H"], cfg["n_q"], cfg["n_kv"], cfg["d_h"], cfg["ffn"], cfg["vocab"]
    )
    # Per LLM decoder layer: Q(H*H) + K(H*n_kv*d_h) + V(H*n_kv*d_h) + O(H*H) + SwiGLU(3*H*ffn)
    attn_layer = 2 * H * H + 2 * H * (n_kv * d_h)
    mlp_layer = 3 * H * ffn
    llm_params = L * (attn_layer + mlp_layer) + 2 * V * H  # untied embed + lm_head

    # Vision encoder: 32 blocks of ViT (embed_dim=1280, mlp_ratio=4, SwiGLU/MLP ~ 4*d^2 + 3*d*(4d) approx 12*d^2)
    dv = cfg["vit_dim"]
    vit_params = cfg["vit_depth"] * (4 * dv * dv + 8 * dv * dv) + (4 * dv) * H
    return llm_params, vit_params


def qwen2vl_smart_resize(height: int, width: int, factor: int = 28,
                         min_pixels: int = 3136, max_pixels: int = 12845056):
    """Exact Qwen2-VL smart_resize rounding to nearest multiple of patch_size*merge_size=28.
    Source: Qwen2-VL preprocessor_config.json (patch_size=14, merge_size=2).
    """
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


# ---------------------------------------------------------------------------
# Calc 1: Multimodal Visual Token Expansion, ViT + Prefill Latency & KV Amplification
# ---------------------------------------------------------------------------
def calc_multimodal_token_expansion():
    """Quantify how dynamic resolution tiling expands 1 image or 1 video clip into
    hundreds to >16,000 implicit visual tokens, amplifying ViT compute, LLM Prefill
    TTFT, per-request KV memory, and shrinking concurrency ceiling on 4xH100 (TP=4).

    Formulas:
      - Visual tokens (image): V = (h_bar / 28) * (w_bar / 28)
      - Visual tokens (video, F frames, temporal_patch_size=2): V = ceil(F/2) * (h_bar/28) * (w_bar/28)
      - Raw ViT patches before 2x2 spatial merge: P = 4 * V (for image); per-frame P_frame = 4 * V_frame
      - ViT FLOPs (global self-attention in Qwen2-VL):
          2 * N_vit * P + 4 * L_vit * d_vit * P^2
      - LLM Prefill FLOPs:
          2 * N_llm * S_in + 2 * L * H * S_in^2   (causal attention: factor 2 vs 4 for bidirectional)
      - Single-token BF16 KV cache:
          m_kv = 2 * L * n_kv * d_h * 2 bytes = 327,680 B = 320 KiB/tok
    Hardware: 4x H100 SXM (TP=4), 50% effective MFU (1,978 TFLOPS) for LLM Prefill,
              and 1x H100 (40% MFU = 395.6 TFLOPS) or TP=4 data-parallel ViT (4*395.6 = 1,582.4 TFLOPS).
    Here we model ViT running on single-rank/un-sharded Rank-0 or TP-replicated (effective 395.6 TFLOPS)
    to show single-encoder wall time, and LLM Prefill on TP=4 (1,978 TFLOPS).
    """
    cfg = QWEN2VL_72B
    llm_params, vit_params = qwen2vl_exact_params(cfg)
    total_params = llm_params + vit_params
    weights_gib = (total_params * 2) / (1024 ** 3)  # BF16

    tp = 4
    total_budget_gib = tp * (H100_MEM_GIB * GPU_MEM_UTIL - RUNTIME_OVERHEAD_GIB_PER_GPU)
    kv_pool_gib = total_budget_gib - weights_gib
    m_kv_bytes = 2 * cfg["L"] * cfg["n_kv"] * cfg["d_h"] * 2  # 327,680 B = 320 KiB
    kv_pool_tokens = int((kv_pool_gib * (1024 ** 3)) // m_kv_bytes)

    llm_eff_flops = tp * H100_BF16_DENSE_TFLOPS * 0.50 * 1e12  # 1,978 TFLOPS
    vit_eff_flops = H100_BF16_DENSE_TFLOPS * 0.40 * 1e12       # 395.6 TFLOPS (1 GPU encoder)
    text_prompt = 200
    text_output = 256

    cases = [
        ("纯文本基线 (0 图)", None, None, 0, None),
        ("缩略图 224×224", 224, 224, 1, None),
        ("网页标准 672×672", 672, 672, 1, None),
        ("高清 1080p (1920×1080)", 1920, 1080, 1, None),
        ("4K 截图 (3840×2160)", 3840, 2160, 1, None),
        ("4K 上限 (3584×3584)", 3584, 3584, 1, None),
        ("4K 裁剪 max_pixels=1M", 3840, 2160, 1, 1003520),  # 1280*784
        ("32帧视频 672×672 (原帧)", 672, 672, 32, None),
        ("32帧视频 672×672 (EVS 50%)", 672, 672, 32, "evs50"),
    ]

    rows = []
    for label, h, w, frames, opt in cases:
        if frames == 0:
            v_tok = 0
            raw_patches = 0
            vit_ms = 0.0
        elif frames == 1:
            mp = opt if isinstance(opt, int) else cfg["max_pixels"]
            hb, wb = qwen2vl_smart_resize(h, w, 28, cfg["min_pixels"], mp)
            v_tok = (hb // 28) * (wb // 28)
            raw_patches = v_tok * 4
            # Qwen2-VL ViT uses full self-attention over all raw patches
            vit_flops = 2 * vit_params * raw_patches + 4 * cfg["vit_depth"] * cfg["vit_dim"] * (raw_patches ** 2)
            vit_ms = (vit_flops / vit_eff_flops) * 1e3
        else:
            hb, wb = qwen2vl_smart_resize(h, w, 28, cfg["min_pixels"], cfg["max_pixels"])
            t_groups = math.ceil(frames / cfg["temporal_patch_size"])
            v_tok_full = t_groups * (hb // 28) * (wb // 28)
            raw_patches = v_tok_full * 4  # temporal patch fuses 2 frames at patch embed
            # Per-temporal-group / windowed ViT attention in video; full attention per t_group
            p_per_t = (hb // 14) * (wb // 14)
            vit_flops = t_groups * (2 * vit_params * p_per_t + 4 * cfg["vit_depth"] * cfg["vit_dim"] * (p_per_t ** 2))
            vit_ms = (vit_flops / vit_eff_flops) * 1e3
            v_tok = v_tok_full // 2 if opt == "evs50" else v_tok_full

        s_in = text_prompt + v_tok
        expand_ratio = s_in / text_prompt
        llm_flops = 2 * llm_params * s_in + 2 * cfg["L"] * cfg["H"] * (s_in ** 2)
        prefill_ms = (llm_flops / llm_eff_flops) * 1e3 + 2.0  # 2ms TP overhead
        total_ttft_compute_ms = vit_ms + prefill_ms
        peak_kv_tokens = s_in + text_output
        peak_kv_gib = (peak_kv_tokens * m_kv_bytes) / (1024 ** 3)
        max_conc = kv_pool_tokens // peak_kv_tokens
        rows.append({
            "label": label,
            "v_tok": v_tok,
            "raw_patches": raw_patches,
            "s_in": s_in,
            "expand": expand_ratio,
            "vit_ms": vit_ms,
            "prefill_ms": prefill_ms,
            "ttft_ms": total_ttft_compute_ms,
            "peak_kv_gib": peak_kv_gib,
            "max_conc": max_conc,
        })

    # LLaVA-NeXT AnyRes reference: CLIP ViT-L/14@336 -> 24x24=576 patches/tile, 2x2 grid + 1 global = 5 tiles
    llava_anyres_672 = 5 * (336 // 14) * (336 // 14)  # 2,880 visual tokens

    return {
        "llm_params_B": llm_params / 1e9,
        "vit_params_B": vit_params / 1e9,
        "total_params_B": total_params / 1e9,
        "weights_gib": weights_gib,
        "kv_pool_gib": kv_pool_gib,
        "kv_pool_tokens": kv_pool_tokens,
        "m_kv_kib": m_kv_bytes / 1024,
        "llava_anyres_672_tokens": llava_anyres_672,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Calc 2: Diffusion Models — CFG Memory/Parallelism & Sync HTTP vs Async Queue
# ---------------------------------------------------------------------------
def calc_cfg_memory_and_latency():
    """Illustrative DiT memory & step-latency arithmetic comparing CFG=1,
    single-GPU CFG=2 (batch doubling), and 2-GPU CFG-Parallel + USP.

    Illustrative 12B BF16 DiT (Flux/SD3-class) + 4B Text Encoder + 0.16B VAE on H100 80 GiB:
      - Weights: 12B * 2 B = 22.35 GiB (DiT) + 7.45 GiB (T5-XXL/CLIP) + 0.30 GiB (VAE) = 30.10 GiB
      - Video latent (CogVideoX-class 48 frames @ 720x1280, 4x8x8 3D-VAE compression + 2x2 patch):
          T_lat = 12, H_lat = 45, W_lat = 80 -> S_lat = 43,200 latent tokens
      - Image latent (1024x1024, 8x8 VAE + 2x2 patch):
          H_lat = 64, W_lat = 64 -> S_lat = 4,096 latent tokens
      - Per-step activation working set scales linearly with effective batch (B_eff = B * cfg_mult)
        and sequence length S_lat (FlashAttention avoids O(S^2) matrix materialization,
        keeping activation memory O(B_eff * S_lat * H_dit)).
    """
    dit_params = 12e9
    dit_w_gib = (dit_params * 2) / (1024 ** 3)  # 22.35 GiB
    text_w_gib = (4e9 * 2) / (1024 ** 3)        # 7.45 GiB
    vae_w_gib = (0.16e9 * 2) / (1024 ** 3)      # 0.30 GiB
    h_dit = 3072
    l_dit = 38
    # Working activation memory per token across layers (QKV, MLP intermediate, residuals, FlashAttn workspace)
    # Approximate peak per-layer live activations + temporary buffers: ~18 * h_dit * 2 bytes * factor
    # For inference without gradient checkpointing, live tensor footprint across active ops + workspace:
    # ~ 24 * h_dit * 2 B per token for DiT peak workspace + cross-layer buffers ~ 6 * l_dit * h_dit * 2 B? No, inference frees previous layers.
    # Realistic inference peak activation + intermediate cache (e.g., AdaLN/RoPE/MLP 4x + FlashAttn O/LSE + KV/norm):
    # ~ 64 * h_dit * 2 B = 393,216 B (~384 KiB) per latent token per effective batch item.
    act_bytes_per_tok = 64 * h_dit * 2  # 384 KiB/tok

    eff_tflops = H100_BF16_DENSE_TFLOPS * 0.50 * 1e12  # 494.5 TFLOPS per H100

    configs = [
        ("图像 1024×1024 · CFG=1 (B=1)", 4096, 1, 1, 30, 1, False),
        ("图像 1024×1024 · CFG=2 单卡 (B_eff=2)", 4096, 1, 2, 30, 1, False),
        ("图像 1024×1024 · CFG=2 单卡 (B=4, B_eff=8)", 4096, 4, 2, 30, 1, False),
        ("图像 1024×1024 · CFG-Parallel 2卡 (B=1)", 4096, 1, 2, 30, 2, True),
        ("视频 720p×48帧 · CFG=2 单卡 (B_eff=2)", 43200, 1, 2, 50, 1, False),
        ("视频 720p×48帧 · CFG2+USP2 4卡 (B=1)", 43200, 1, 2, 50, 4, True),
    ]
    out = []
    for label, s_lat, b, cfg_mult, steps, gpus, parallel_cfg in configs:
        b_eff_total = b * cfg_mult
        b_eff_per_gpu = b_eff_total / gpus
        act_gib_per_gpu = (b_eff_per_gpu * s_lat * act_bytes_per_tok) / (1024 ** 3)
        # Co-located weights if 1 GPU, or DiT-only if disaggregated
        total_vram_per_gpu = dit_w_gib + text_w_gib + vae_w_gib + act_gib_per_gpu + 4.0
        # FLOPs per denoising step: 2 * N_dit * B_eff * S_lat + 4 * L_dit * H_dit * B_eff * S_lat^2 (bidirectional attn)
        step_flops = 2 * dit_params * b_eff_total * s_lat + 4 * l_dit * h_dit * b_eff_total * (s_lat ** 2)
        comm_overhead = 1.0 if gpus == 1 else (1.08 if gpus == 2 else 1.15)
        step_s = (step_flops / (gpus * eff_tflops)) * comm_overhead
        total_s = step_s * steps
        out.append({
            "label": label,
            "s_lat": s_lat,
            "b_eff_total": b_eff_total,
            "gpus": gpus,
            "act_gib_per_gpu": act_gib_per_gpu,
            "total_vram_per_gpu": total_vram_per_gpu,
            "step_ms": step_s * 1e3,
            "total_s": total_s,
            "oom_80g": total_vram_per_gpu > 72.0,
        })
    return {
        "dit_w_gib": dit_w_gib,
        "text_w_gib": text_w_gib,
        "vae_w_gib": vae_w_gib,
        "rows": out,
    }


def simulate_diffusion_queue(
    lam: float,
    service_time_s: float,
    base_workers: int,
    max_workers: int,
    sync_timeout_s: float,
    mode: str,
    sim_duration_s: float = 3600.0,
    warmup_s: float = 600.0,
    scale_out_q_thresh: int = 4,
    scale_cold_start_s: float = 60.0,
    async_sla_s: float = 120.0,
    seed: int = 42,
):
    """Discrete-event simulation of long-running diffusion jobs under:
      - mode='sync': Synchronous HTTP gateway with timeout `sync_timeout_s`.
        Crucial production realism: if a queued or in-flight request crosses
        `sync_timeout_s`, the HTTP client/gateway times out (504), BUT without
        abort-queue draining (cf. vllm-omni #11852), the GPU worker still
        executes the zombie job to completion, wasting GPU-seconds!
      - mode='async_static': Asynchronous job queue (HTTP 202 + progress callbacks),
        bounded admission queue with abort draining, fixed `base_workers`.
      - mode='async_elastic': Asynchronous job queue + elastic worker pool scaling
        from `base_workers` up to `max_workers` when queue depth >= `scale_out_q_thresh`
        (with `scale_cold_start_s` provisioning lag) and scaling back after 180s idle.
    Service time has mild CV=0.10 (fixed denoising steps, minor jitter).
    """
    rng = random.Random(seed)
    # Generate Poisson arrivals
    arrivals = []
    t = 0.0
    while t < sim_duration_s:
        t += rng.expovariate(lam)
        if t < sim_duration_s:
            # Fixed steps -> low variance around service_time_s (uniform +/- 10%)
            svc = service_time_s * rng.uniform(0.90, 1.10)
            arrivals.append((t, svc))

    # Event queue: (time, ev_type, payload)
    # ev_type: 0=ARRIVAL, 1=JOB_DONE, 2=WORKER_READY
    evq = [(at, 0, (idx, svc)) for idx, (at, svc) in enumerate(arrivals)]
    heapq.heapify(evq)

    active_workers = base_workers
    busy_workers = 0
    pending_scale_workers = 0
    wait_queue = []  # list of (idx, arr_t, svc)

    # Metrics for requests arriving in [warmup_s, sim_duration_s)
    total_reqs = 0
    completed_ok = 0
    timed_out = 0
    rejected_shed = 0
    zombie_gpu_s = 0.0
    useful_gpu_s = 0.0
    waits = []
    e2es = []

    def try_dispatch(now):
        nonlocal busy_workers, total_reqs, completed_ok, timed_out, zombie_gpu_s, useful_gpu_s
        while busy_workers < active_workers and wait_queue:
            idx, arr_t, svc = wait_queue.pop(0)
            wait = now - arr_t
            e2e = wait + svc
            in_win = arr_t >= warmup_s
            if mode == "sync":
                # Even if client timed out while waiting, without abort-drain the job still runs!
                busy_workers += 1
                heapq.heappush(evq, (now + svc, 1, (idx, arr_t, wait, svc)))
                if in_win:
                    waits.append(wait)
                    e2es.append(e2e)
                    if e2e > sync_timeout_s:
                        timed_out += 1
                        zombie_gpu_s += svc
                    else:
                        if now + svc < sim_duration_s:
                            completed_ok += 1
                        useful_gpu_s += svc
            else:
                # Async mode: abort-check if exceeded hard abandonment SLA before dispatch
                if wait > async_sla_s:
                    if in_win:
                        timed_out += 1
                    continue
                busy_workers += 1
                heapq.heappush(evq, (now + svc, 1, (idx, arr_t, wait, svc)))
                if in_win:
                    waits.append(wait)
                    e2es.append(e2e)
                    useful_gpu_s += svc
                if warmup_s <= (now + svc) < sim_duration_s:
                    completed_ok += 1

    while evq:
        now, etype, payload = heapq.heappop(evq)
        if etype == 0:
            idx, svc = payload
            in_win = now >= warmup_s
            if in_win:
                total_reqs += 1
            # Admission cap for async mode (prevent infinite queue)
            if mode.startswith("async"):
                # Bound queue so worst-case wait stays within async_sla_s
                est_wait = (len(wait_queue) + 1) * service_time_s / max(active_workers, 1)
                if est_wait > async_sla_s * 1.25:
                    if in_win:
                        rejected_shed += 1
                    continue
            wait_queue.append((idx, now, svc))
            try_dispatch(now)
            # Trigger elastic scale-out if needed
            if mode == "async_elastic":
                if len(wait_queue) >= scale_out_q_thresh and (active_workers + pending_scale_workers) < max_workers:
                    add_n = min(2, max_workers - active_workers - pending_scale_workers)
                    pending_scale_workers += add_n
                    heapq.heappush(evq, (now + scale_cold_start_s, 2, add_n))
        elif etype == 1:
            busy_workers -= 1
            try_dispatch(now)
        elif etype == 2:
            add_n = payload
            pending_scale_workers -= add_n
            active_workers += add_n
            try_dispatch(now)

    waits.sort()
    e2es.sort()

    def pct(arr, p):
        if not arr:
            return 0.0
        k = min(len(arr) - 1, int(math.ceil(p * len(arr))) - 1)
        return arr[max(0, k)]

    win_dur = sim_duration_s - warmup_s
    total_gpu_s = useful_gpu_s + zombie_gpu_s
    zombie_pct = (zombie_gpu_s / total_gpu_s * 100.0) if total_gpu_s > 0 else 0.0
    timeout_pct = (timed_out / total_reqs * 100.0) if total_reqs > 0 else 0.0
    goodput = completed_ok / win_dur

    return {
        "lam": lam,
        "mode": mode,
        "total_reqs": total_reqs,
        "completed_ok": completed_ok,
        "timed_out": timed_out,
        "rejected_shed": rejected_shed,
        "timeout_pct": timeout_pct,
        "zombie_gpu_pct": zombie_pct,
        "wait_p50": pct(waits, 0.50),
        "wait_p95": pct(waits, 0.95),
        "e2e_p95": pct(e2es, 0.95),
        "goodput": goodput,
        "final_workers": active_workers,
    }


def calc_diffusion_queues():
    """Run arrival-rate sweeps for:
      - T2I (15 s/job, 8 base -> 12 elastic workers, sync HTTP timeout 30 s, async SLA 120 s)
      - T2V (90 s/job, 4 base -> 6 elastic 4-GPU worker groups, sync HTTP timeout 60 s & 120 s, async SLA 360 s)
    """
    t2i_lams = [0.20, 0.30, 0.40, 0.48, 0.55, 0.65]
    t2i_rows = []
    for lam in t2i_lams:
        r_sync = simulate_diffusion_queue(lam, 15.0, 8, 8, 30.0, "sync")
        r_async_s = simulate_diffusion_queue(lam, 15.0, 8, 8, 30.0, "async_static", async_sla_s=120.0)
        r_async_e = simulate_diffusion_queue(lam, 15.0, 8, 12, 30.0, "async_elastic", scale_out_q_thresh=4, scale_cold_start_s=60.0, async_sla_s=120.0)
        t2i_rows.append((lam, r_sync, r_async_s, r_async_e))

    t2v_lams = [0.015, 0.025, 0.035, 0.042, 0.052]
    t2v_rows = []
    for lam in t2v_lams:
        r_sync60 = simulate_diffusion_queue(lam, 90.0, 4, 4, 60.0, "sync", sim_duration_s=7200.0, warmup_s=1200.0)
        r_sync120 = simulate_diffusion_queue(lam, 90.0, 4, 4, 120.0, "sync", sim_duration_s=7200.0, warmup_s=1200.0)
        r_async_e = simulate_diffusion_queue(lam, 90.0, 4, 6, 120.0, "async_elastic", sim_duration_s=7200.0, warmup_s=1200.0, scale_out_q_thresh=2, scale_cold_start_s=90.0, async_sla_s=360.0)
        t2v_rows.append((lam, r_sync60, r_sync120, r_async_e))

    return {"t2i": t2i_rows, "t2v": t2v_rows}


# ---------------------------------------------------------------------------
# Calc 3: 3-Stage Heterogeneous Pipeline Bottleneck, Backpressure & Optimal Ratio
# ---------------------------------------------------------------------------
def calc_three_stage_pipeline():
    """Analyze a 3-stage heterogeneous diffusion serving pipeline:
      Stage 1: Preprocessing + Text Encoder (T5-XXL/CLIP) on L4/CPU node (t1=0.25 s -> mu1=4.0 req/s, $0.60/hr)
      Stage 2: DiT Denoising Backbone (30 steps CFG=2) on H100 GPU       (t2=12.0 s -> mu2=1/12=0.0833 req/s, $3.50/hr)
      Stage 3: VAE Decode + Transcode + Object Store Put on L4/A10G node (t3=1.50 s -> mu3=2/3=0.6667 req/s, $0.90/hr)

    Also analyze:
      (a) Bottleneck throughput min(n_i * mu_i) under imbalanced vs optimal ratios
      (b) Unbounded queue OOM time when Stage 2 pushes faster than Stage 3 without max_inflight_requests
      (c) Multimodal VLM EPD (CPU Media Prep -> Vision Encoder E -> LLM PD) optimal replica ratios
          across image counts and Encoder Cache hit rates.
    """
    t1, t2, t3 = 0.25, 12.0, 1.50
    mu1, mu2, mu3 = 1.0 / t1, 1.0 / t2, 1.0 / t3
    c1, c2, c3 = 0.60, 3.50, 0.90  # Illustrative $/hr per replica

    target_lam = 1.20  # req/s (72 images/min)
    rho_max = 0.80

    # Scheme 1: Co-located All-H100 (every H100 runs all 3 stages sequentially)
    t_coloc = t1 + t2 + t3  # 13.75 s
    mu_coloc = 1.0 / t_coloc
    n_coloc = math.ceil(target_lam / (rho_max * mu_coloc))  # 21 H100s
    cost_coloc_hr = n_coloc * c2
    cost_coloc_1k = (cost_coloc_hr / (target_lam * 3600)) * 1000

    # Scheme 2: Imbalanced Disaggregated (2 : 18 : 1) -> Stage 3 bottleneck!
    n_imb = (2, 18, 1)
    cap_imb = (n_imb[0] * mu1, n_imb[1] * mu2, n_imb[2] * mu3)
    sys_cap_imb = min(cap_imb)
    cost_imb_hr = n_imb[0] * c1 + n_imb[1] * c2 + n_imb[2] * c3
    # If upstream feeds at target_lam=1.20 req/s and Stage 3 drains at 0.6667 req/s:
    net_accum_rps = target_lam - cap_imb[2]  # 0.5333 req/s
    # Suppose each intermediate latent + decoded RGB buffer held in-flight = 64 MiB (high-res image/multi-pass)
    # or 512 MiB (48-frame FP16 video tensor before MP4 encode)
    ram_limit_mib = 32 * 1024  # 32 GiB container RAM limit
    oom_s_img = ram_limit_mib / (net_accum_rps * 64.0)
    oom_s_vid = ram_limit_mib / (net_accum_rps * 512.0)

    # Scheme 3: Optimal Heterogeneous Disaggregated (ceil(lam/(0.8*mu_i)), HA floor=2 for Stage 1)
    n1_opt = max(2, math.ceil(target_lam / (rho_max * mu1)))
    n2_opt = math.ceil(target_lam / (rho_max * mu2))
    n3_opt = math.ceil(target_lam / (rho_max * mu3))
    cap_opt = (n1_opt * mu1, n2_opt * mu2, n3_opt * mu3)
    sys_cap_opt = min(cap_opt)
    cost_opt_hr = n1_opt * c1 + n2_opt * c2 + n3_opt * c3
    cost_opt_1k = (cost_opt_hr / (target_lam * 3600)) * 1000
    saving_pct = (1.0 - cost_opt_hr / cost_coloc_hr) * 100.0

    # Recommended Triton max_inflight_requests per step (Little's Law: concurrency + 1x batch buffer)
    # Stage 3 concurrency at 1.2 req/s = 1.2 * 1.5 = 1.8 -> with burst 2x + 3 replicas -> cap at 6..8
    max_inflight_s3 = math.ceil(target_lam * t3 * 2.5) + n3_opt  # 8

    # Part B: Multimodal VLM EPD Ratio (1080p images, Qwen2-VL-72B on 4xH100 PD + 1xH100 E)
    # From Calc 1: 1080p single image ViT = ~185 ms on 1xH100 (let's compute exact from Calc 1!)
    mm = calc_multimodal_token_expansion()
    row_1080p = [r for r in mm["rows"] if "1080p" in r["label"]][0]
    row_672 = [r for r in mm["rows"] if "672×672" in r["label"] and "网页" in r["label"]][0]

    epd_scenarios = []
    # Assume 1 PD instance (4xH100) sustains given QPS depending on total visual tokens + 256 decode tokens
    # Prefill + Decode service work per request on 4xH100:
    # Let PD capacity be constrained by Prefill+Decode compute & KV:
    # Effective PD request rate (illustrative): 1 / (prefill_s + decode_share_s)
    # Decode 256 tokens at B=32 (1,480 tok/s aggregate on 4xH100) -> 256 / 1480 = 0.173 s/req amortized!
    decode_amort_s = 256.0 / 1480.0
    for name, vit_one_ms, prefill_one_ms, n_imgs, cache_hit in [
        ("1×672px (缓存 0%)", row_672["vit_ms"], row_672["prefill_ms"], 1, 0.0),
        ("4×672px (缓存 0%)", row_672["vit_ms"], row_672["prefill_ms"], 4, 0.0),
        ("1×1080p (缓存 0%)", row_1080p["vit_ms"], row_1080p["prefill_ms"], 1, 0.0),
        ("2×1080p (缓存 0%)", row_1080p["vit_ms"], row_1080p["prefill_ms"], 2, 0.0),
        ("2×1080p (缓存 50%)", row_1080p["vit_ms"], row_1080p["prefill_ms"], 2, 0.50),
        ("4×1080p (缓存 0%)", row_1080p["vit_ms"], row_1080p["prefill_ms"], 4, 0.0),
    ]:
        # Scale prefill approx linearly+quadratically; use linear approx for multi-image prefill here clearly noted
        vit_req_s = (vit_one_ms / 1e3) * n_imgs * (1.0 - cache_hit)
        pd_req_s = (prefill_one_ms / 1e3) * n_imgs + decode_amort_s
        mu_e = 1.0 / vit_req_s if vit_req_s > 0 else 999.0
        mu_pd = 1.0 / pd_req_s
        # Target 10 req/s cluster
        target_mm = 10.0
        n_e = math.ceil(target_mm / (0.80 * mu_e))
        n_pd = math.ceil(target_mm / (0.80 * mu_pd))
        epd_scenarios.append({
            "name": name,
            "vit_req_ms": vit_req_s * 1e3,
            "pd_req_ms": pd_req_s * 1e3,
            "mu_e": mu_e,
            "mu_pd": mu_pd,
            "n_e_1gpu": n_e,
            "n_pd_4gpu": n_pd,
            "total_gpus": n_e * 1 + n_pd * 4,
            "e_to_pd_ratio": f"{n_e}:{n_pd}",
        })

    return {
        "target_lam": target_lam,
        "rho_max": rho_max,
        "t": (t1, t2, t3),
        "mu": (mu1, mu2, mu3),
        "coloc": {"n_h100": n_coloc, "t_total": t_coloc, "cap": n_coloc * mu_coloc, "cost_hr": cost_coloc_hr, "cost_1k": cost_coloc_1k},
        "imb": {"n": n_imb, "cap": cap_imb, "sys_cap": sys_cap_imb, "cost_hr": cost_imb_hr, "net_accum_rps": net_accum_rps, "oom_s_img": oom_s_img, "oom_s_vid": oom_s_vid},
        "opt": {"n": (n1_opt, n2_opt, n3_opt), "cap": cap_opt, "sys_cap": sys_cap_opt, "cost_hr": cost_opt_hr, "cost_1k": cost_opt_1k, "saving_pct": saving_pct, "max_inflight_s3": max_inflight_s3},
        "epd": epd_scenarios,
    }


def main():
    print("=" * 78)
    print("CALC 1: Qwen2-VL-72B Multimodal Visual Token Expansion (4xH100 SXM, TP=4)")
    print("=" * 78)
    c1 = calc_multimodal_token_expansion()
    print(f"Params: LLM={c1['llm_params_B']:.2f}B, ViT={c1['vit_params_B']:.2f}B, Total={c1['total_params_B']:.2f}B")
    print(f"BF16 Weights={c1['weights_gib']:.2f} GiB | Net KV Pool={c1['kv_pool_gib']:.2f} GiB ({c1['kv_pool_tokens']:,} tok) | m_kv={c1['m_kv_kib']:.0f} KiB/tok")
    print(f"LLaVA-NeXT AnyRes 672x672 (5 tiles x 576) = {c1['llava_anyres_672_tokens']:,} visual tokens\n")
    print(f"{'场景':<28} {'视觉Tok':>7} {'ViT块P':>7} {'总输入':>7} {'膨胀':>6} {'ViT(ms)':>8} {'Prefill':>8} {'TTFT算':>8} {'峰值KV(G)':>9} {'硬并发':>6}")
    for r in c1["rows"]:
        print(f"{r['label']:<28} {r['v_tok']:>7,} {r['raw_patches']:>7,} {r['s_in']:>7,} {r['expand']:>5.1f}x {r['vit_ms']:>8.1f} {r['prefill_ms']:>8.1f} {r['ttft_ms']:>8.1f} {r['peak_kv_gib']:>9.3f} {r['max_conc']:>6}")

    print("\n" + "=" * 78)
    print("CALC 2A: Diffusion CFG Batch Doubling & Sequence Parallelism (12B DiT)")
    print("=" * 78)
    c2a = calc_cfg_memory_and_latency()
    print(f"Weights (BF16): DiT={c2a['dit_w_gib']:.2f} GiB, TextEnc={c2a['text_w_gib']:.2f} GiB, VAE={c2a['vae_w_gib']:.2f} GiB\n")
    print(f"{'配置':<42} {'S_lat':>6} {'B_eff':>5} {'GPU':>3} {'激活/卡(G)':>10} {'总VRAM/卡':>9} {'步耗时ms':>8} {'总耗时s':>7} {'OOM':>4}")
    for r in c2a["rows"]:
        print(f"{r['label']:<42} {r['s_lat']:>6,} {r['b_eff_total']:>5} {r['gpus']:>3} {r['act_gib_per_gpu']:>10.2f} {r['total_vram_per_gpu']:>9.2f} {r['step_ms']:>8.1f} {r['total_s']:>7.1f} {str(r['oom_80g']):>4}")

    print("\n" + "=" * 78)
    print("CALC 2B: Sync HTTP vs Async Queue + Elastic Workers (T2I 15s & T2V 90s)")
    print("=" * 78)
    c2b = calc_diffusion_queues()
    print("--- T2I (15s/job, base=8 GPUs cap=0.533 req/s, elastic->12 GPUs cap=0.80 req/s, sync timeout=30s) ---")
    print(f"{'lam':>5} | {'Sync超时%':>9} {'僵尸GPU%':>8} {'SyncGP':>7} {'SyncW95':>8} | {'Async定GP':>9} {'Async定W95':>10} | {'Async弹GP':>9} {'Async弹W95':>10} {'弹超时%':>7} {'弹拒':>4} {'终W':>3}")
    for lam, rs, ras, rae in c2b["t2i"]:
        print(f"{lam:>5.2f} | {rs['timeout_pct']:>8.1f}% {rs['zombie_gpu_pct']:>7.1f}% {rs['goodput']:>7.3f} {rs['wait_p95']:>7.1f}s | {ras['goodput']:>9.3f} {ras['wait_p95']:>9.1f}s | {rae['goodput']:>9.3f} {rae['wait_p95']:>9.1f}s {rae['timeout_pct']:>6.1f}% {rae['rejected_shed']:>4} {rae['final_workers']:>3}")

    print("\n--- T2V (90s/job, base=4 groups cap=0.0444 req/s, elastic->6 groups cap=0.0667 req/s) ---")
    print(f"{'lam':>6} | {'Sync60超时%':>11} {'Sync120超时%':>12} {'Sync120僵尸%':>12} {'Sync120GP':>9} | {'Async弹GP':>9} {'Async弹W95':>10} {'Async弹E95':>10} {'弹超时%':>7} {'终G':>3}")
    for lam, r60, r120, rae in c2b["t2v"]:
        print(f"{lam:>6.3f} | {r60['timeout_pct']:>10.1f}% {r120['timeout_pct']:>11.1f}% {r120['zombie_gpu_pct']:>11.1f}% {r120['goodput']:>9.4f} | {rae['goodput']:>9.4f} {rae['wait_p95']:>9.1f}s {rae['e2e_p95']:>9.1f}s {rae['timeout_pct']:>6.1f}% {rae['final_workers']:>3}")

    print("\n" + "=" * 78)
    print("CALC 3: 3-Stage Heterogeneous Pipeline Bottleneck & Optimal Replica Ratio")
    print("=" * 78)
    c3 = calc_three_stage_pipeline()
    print(f"Target={c3['target_lam']:.2f} req/s (rho_max={c3['rho_max']}), stage times={c3['t']} s, single-rep mu={[round(x,4) for x in c3['mu']]} req/s")
    print(f"Co-located All-H100: {c3['coloc']['n_h100']} H100s, t={c3['coloc']['t_total']:.2f}s, cap={c3['coloc']['cap']:.3f} req/s, ${c3['coloc']['cost_hr']:.2f}/hr, ${c3['coloc']['cost_1k']:.2f}/1k")
    print(f"Imbalanced (2:18:1): caps={[round(x,3) for x in c3['imb']['cap']]}, sys_cap={c3['imb']['sys_cap']:.3f} req/s, net_accum={c3['imb']['net_accum_rps']:.3f} req/s")
    print(f"  32 GiB RAM OOM without backpressure: image(64MiB)={c3['imb']['oom_s_img']:.1f} s ({c3['imb']['oom_s_img']/60:.1f} min) | video(512MiB)={c3['imb']['oom_s_vid']:.1f} s ({c3['imb']['oom_s_vid']/60:.1f} min)")
    print(f"Optimal {c3['opt']['n']}: caps={[round(x,3) for x in c3['opt']['cap']]}, sys_cap={c3['opt']['sys_cap']:.3f} req/s, ${c3['opt']['cost_hr']:.2f}/hr, ${c3['opt']['cost_1k']:.2f}/1k (saving {c3['opt']['saving_pct']:.1f}%), recommended max_inflight_s3={c3['opt']['max_inflight_s3']}")

    print("\n--- Multimodal VLM EPD Optimal Ratio (Target 10 req/s, 1xH100 E + 4xH100 PD) ---")
    print(f"{'场景':<22} {'ViT/req':>8} {'PD/req':>8} {'mu_E':>7} {'mu_PD':>7} {'E:PD':>6} {'总GPU':>6}")
    for r in c3["epd"]:
        print(f"{r['name']:<22} {r['vit_req_ms']:>7.1f}ms {r['pd_req_ms']:>7.1f}ms {r['mu_e']:>7.2f} {r['mu_pd']:>7.2f} {r['e_to_pd_ratio']:>6} {r['total_gpus']:>6}")


if __name__ == "__main__":
    main()
