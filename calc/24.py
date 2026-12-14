#!/usr/bin/env python3
"""Reproducible arithmetic & simulations for AI-24 (Unified LLM Infra Observability).

Covers:
1. Telemetry cardinality, scrape-interval aliasing, and Prometheus TSDB sizing / cost:
   - DCGM Exporter (v4.9/4.10) + vLLM (v0.35) + SGLang (v1.0) series breakdown;
   - High-cardinality label explosion (e.g., pod_uid / lora / request_id) vs governed baseline;
   - Scrape interval vs DCGM watch interval duplication & transient-spike miss probability;
   - Disk (Prometheus official 1-2 bytes/sample), Head Block RAM, and monthly cost budget.
2. Histogram bucket calibration between vLLM v0.35.0 and SGLang v1.0.0:
   - Exact verified bucket arrays from vllm/v1/metrics/buckets.py and sglang metrics_collector.py;
   - Exact Prometheus histogram_quantile() linear interpolation vs true quantiles & Native Histograms.
3. Training observability dual-caliber math:
   - MFU vs HFU divergence under selective / full activation checkpointing;
   - Local micro-batch loss vs global AllReduced loss & single-rank straggler step-time inflation.
4. Stuck / hung signal & false-busy alert detection:
   - Single-signal vs 3-signal composite hang detection (GPU_UTIL + TENSOR + POWER);
   - Silent zeroing cross-check (dcgm-exporter #662/#788) & staleness / absent() TTD budget;
   - Page's one-sided CUSUM on training step-time / loss z-score (ARL0 / ARL1).
5. KPI-driven observability feature-flag state machine over a 60-minute incident timeline:
   - Dynamic trace sampling, high-freq DCGM, lightweight /metrics shedding, and reclaim-lock flags;
   - Hysteresis + min-dwell cooldown vs naive threshold (flapping suppression & cost cap).
6. Section 5.4 illustrative 512-GPU mixed cluster before/after governance summary.

Standard library only. All numbers cited in AI-24 prose and figures come from this script.
Run `python3 calc/24.py` for full tables or `python3 calc/24.py --selftest` for invariant checks.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Verified default histogram buckets from live source (Dec 2026)
# ---------------------------------------------------------------------------
# vllm-project/vllm v0.35.0: vllm/v1/metrics/buckets.py
VLLM_TTFT_BUCKETS: tuple[float, ...] = (
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1,
    0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
)
VLLM_ITL_BUCKETS: tuple[float, ...] = (
    0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3,
    0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0,
)

# sgl-project/sglang v1.0.0: python/sglang/srt/observability/metrics_collector.py
SGLANG_TTFT_BUCKETS: tuple[float, ...] = (
    0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0,
    10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 200.0, 400.0,
)
SGLANG_ITL_BUCKETS: tuple[float, ...] = (
    0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.025,
    0.030, 0.035, 0.040, 0.060, 0.080, 0.100, 0.200, 0.400,
    0.600, 0.800, 1.000, 2.000, 4.000, 6.000, 8.000,
)

# Unified SLO-aligned buckets (dense in interactive SLO region, bounded series count)
UNIFIED_TTFT_BUCKETS: tuple[float, ...] = (
    0.02, 0.05, 0.08, 0.12, 0.2, 0.35, 0.5, 0.75, 1.0,
    1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 60.0,
)
UNIFIED_ITL_BUCKETS: tuple[float, ...] = (
    0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050,
    0.075, 0.100, 0.150, 0.250, 0.500, 1.000, 2.500, 10.000,
)


# ---------------------------------------------------------------------------
# 1. Telemetry Cardinality, Scrape Aliasing & Prometheus TSDB Cost
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClusterTelemetryProfile:
    name: str
    nodes: int
    gpus_per_node: int
    infer_replicas: int
    dcgm_metrics_per_gpu: int
    infer_series_per_replica: int
    train_series_per_gpu: int
    extra_label_multiplier: float
    scrape_interval_s: float
    retention_days: int = 30
    bytes_per_sample: float = 1.5     # Prometheus docs: 1-2 bytes/sample on disk
    ram_kib_per_series: float = 4.0   # Illustrative TSDB Head Block + query working set
    usd_per_1m_samples: float = 0.15  # Illustrative managed Prometheus ingestion rate


def evaluate_telemetry_cost(p: ClusterTelemetryProfile) -> dict:
    """Compute active series, sample rate, TSDB RAM/disk, scrape bandwidth and monthly USD."""
    total_gpus = p.nodes * p.gpus_per_node
    dcgm_series = total_gpus * p.dcgm_metrics_per_gpu
    infer_series = int(round(p.infer_replicas * p.infer_series_per_replica * p.extra_label_multiplier))
    train_gpus = max(0, total_gpus - p.infer_replicas * 4)  # assume TP=4 per inference replica
    train_series = train_gpus * p.train_series_per_gpu
    active_series = dcgm_series + infer_series + train_series

    samples_per_sec = active_series / p.scrape_interval_s
    samples_per_month = samples_per_sec * 86400.0 * 30.0
    disk_gib = (samples_per_sec * 86400.0 * p.retention_days * p.bytes_per_sample) / (1024 ** 3)
    ram_gib = (active_series * p.ram_kib_per_series) / (1024 ** 2)
    # Plaintext exposition ~95 bytes/series before gzip (~5:1 compression -> ~19 bytes/series wire)
    wire_mb_s = (active_series * 19.0 / p.scrape_interval_s) / 1e6
    managed_usd_mo = (samples_per_month / 1e6) * p.usd_per_1m_samples
    return {
        "name": p.name,
        "total_gpus": total_gpus,
        "dcgm_series": dcgm_series,
        "infer_series": infer_series,
        "train_series": train_series,
        "active_series": active_series,
        "scrape_interval_s": p.scrape_interval_s,
        "samples_per_sec": samples_per_sec,
        "samples_per_month_b": samples_per_month / 1e9,
        "ram_gib": ram_gib,
        "disk_gib_30d": disk_gib,
        "wire_mb_s": wire_mb_s,
        "managed_usd_mo": managed_usd_mo,
    }


def scrape_aliasing_analysis(
    watch_interval_s: float = 30.0,
    spike_duration_s: float = 8.0,
    intervals: tuple[float, ...] = (1.0, 5.0, 15.0, 30.0, 60.0),
) -> list[dict]:
    """Quantify duplicate-sample waste (scrape < watch) and transient-spike miss probability.

    - If scrape_interval < watch_interval, fraction (1 - scrape/watch) of scraped points are
      stale duplicates from the same DCGM watch refresh.
    - For an instantaneous point-in-time gauge sampled every T seconds, a rectangular spike
      of duration d (< T) occurring at random phase is missed with probability max(0, 1 - d/T).
    """
    rows = []
    for t in intervals:
        dup_frac = max(0.0, 1.0 - t / watch_interval_s)
        miss_prob = max(0.0, 1.0 - spike_duration_s / t) if t > spike_duration_s else 0.0
        rows.append({
            "scrape_s": t,
            "watch_s": watch_interval_s,
            "duplicate_pct": dup_frac * 100.0,
            "spike_8s_miss_pct": miss_prob * 100.0,
            "cost_multiplier_vs_15s": 15.0 / t,
        })
    return rows


def telemetry_profiles_matrix() -> list[dict]:
    """Compare governed vs uncalibrated telemetry profiles on 512-GPU and 4,096-GPU clusters."""
    # Baseline series per replica (vLLM/SGLang):
    #   ~40 gauges/counters + 8 histograms * 24 buckets (incl _sum/_count/+Inf) * 2 (is_streaming) = ~424
    # Governed unified profile:
    #   ~35 gauges/counters + 5 core histograms * 18 buckets = ~125
    profiles = [
        ClusterTelemetryProfile(
            name="512卡 · 精简治理基线 (15s, 统一桶)",
            nodes=64, gpus_per_node=8, infer_replicas=64,
            dcgm_metrics_per_gpu=35, infer_series_per_replica=125,
            train_series_per_gpu=18, extra_label_multiplier=1.0,
            scrape_interval_s=15.0,
        ),
        ClusterTelemetryProfile(
            name="512卡 · 默认双引擎混跑 (15s, 含全量桶/per-lane)",
            nodes=64, gpus_per_node=8, infer_replicas=64,
            dcgm_metrics_per_gpu=65, infer_series_per_replica=460,
            train_series_per_gpu=24, extra_label_multiplier=1.0,
            scrape_interval_s=15.0,
        ),
        ClusterTelemetryProfile(
            name="512卡 · 高频盲采 (5s, DCGM 仍默认 30s)",
            nodes=64, gpus_per_node=8, infer_replicas=64,
            dcgm_metrics_per_gpu=65, infer_series_per_replica=460,
            train_series_per_gpu=24, extra_label_multiplier=1.0,
            scrape_interval_s=5.0,
        ),
        ClusterTelemetryProfile(
            name="512卡 · 高基数失控 (15s, 注入 64 租户/LoRA 标签)",
            nodes=64, gpus_per_node=8, infer_replicas=64,
            dcgm_metrics_per_gpu=65, infer_series_per_replica=460,
            train_series_per_gpu=24, extra_label_multiplier=64.0,
            scrape_interval_s=15.0,
        ),
        ClusterTelemetryProfile(
            name="4,096卡 · 万卡级治理基线 (15s, 统一桶)",
            nodes=512, gpus_per_node=8, infer_replicas=512,
            dcgm_metrics_per_gpu=35, infer_series_per_replica=125,
            train_series_per_gpu=18, extra_label_multiplier=1.0,
            scrape_interval_s=15.0,
        ),
        ClusterTelemetryProfile(
            name="4,096卡 · 高基数失控 (15s, 16 标签乘子)",
            nodes=512, gpus_per_node=8, infer_replicas=512,
            dcgm_metrics_per_gpu=65, infer_series_per_replica=460,
            train_series_per_gpu=24, extra_label_multiplier=16.0,
            scrape_interval_s=15.0,
        ),
    ]
    return [evaluate_telemetry_cost(p) for p in profiles]


# ---------------------------------------------------------------------------
# 2. Exact Prometheus histogram_quantile() & Native Histogram Comparison
# ---------------------------------------------------------------------------
def prometheus_histogram_quantile(
    samples: list[float],
    buckets: tuple[float, ...],
    q: float,
) -> float:
    """Exact Prometheus classic histogram_quantile(q, ...) linear interpolation."""
    n = len(samples)
    if n == 0:
        return math.nan
    bounds = list(buckets) + [math.inf]
    cum = [0] * len(bounds)
    for x in samples:
        for i, b in enumerate(bounds):
            if x <= b:
                cum[i] += 1
    rank = q * n
    for i, c in enumerate(cum):
        if c >= rank:
            if math.isinf(bounds[i]):
                return bounds[i - 1]
            lower = 0.0 if i == 0 else bounds[i - 1]
            prev_c = 0 if i == 0 else cum[i - 1]
            bucket_count = c - prev_c
            if bucket_count <= 0:
                return bounds[i]
            frac = (rank - prev_c) / bucket_count
            return lower + (bounds[i] - lower) * frac
    return bounds[-2]


def native_histogram_quantile(samples: list[float], q: float, schema: int = 3) -> float:
    """Prometheus Native Histogram (exponential buckets, base = 2^(2^-schema)) quantile."""
    # schema=3 -> base = 2^(1/8) ~= 1.0905077 (max relative bucket width ~9.05%)
    base = 2.0 ** (2.0 ** (-schema))
    log_base = math.log(base)
    counts: dict[int, int] = {}
    for x in samples:
        idx = math.ceil(math.log(max(x, 1e-9)) / log_base)
        counts[idx] = counts.get(idx, 0) + 1
    n = len(samples)
    rank = q * n
    cum = 0
    for idx in sorted(counts):
        prev = cum
        cum += counts[idx]
        if cum >= rank:
            upper = base ** idx
            lower = base ** (idx - 1)
            frac = (rank - prev) / counts[idx]
            return lower + (upper - lower) * frac
    return max(samples)


def exact_quantile(sorted_vals: list[float], q: float) -> float:
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def histogram_calibration_benchmark(seed: int = 2401, n: int = 20_000) -> dict:
    """Compare true vs Prometheus-interpolated quantiles across vLLM, SGLang, Unified, Native."""
    rng = random.Random(seed)
    # Workload A: Fast Prefix-Cached TTFT (median ~45 ms, P95 ~95 ms, P99 ~160 ms)
    ttft_fast = [math.exp(rng.gauss(math.log(0.045), 0.45)) for _ in range(n)]
    # Workload B: Interactive Decode ITL (median ~18 ms, P95 ~34 ms, with 3% stall tail ~120 ms)
    itl_mixed = []
    for _ in range(n):
        if rng.random() < 0.03:
            itl_mixed.append(math.exp(rng.gauss(math.log(0.120), 0.25)))
        else:
            itl_mixed.append(math.exp(rng.gauss(math.log(0.018), 0.32)))

    out = {}
    for key, data, b_vllm, b_sgl, b_uni in [
        ("ttft_fast", ttft_fast, VLLM_TTFT_BUCKETS, SGLANG_TTFT_BUCKETS, UNIFIED_TTFT_BUCKETS),
        ("itl_mixed", itl_mixed, VLLM_ITL_BUCKETS, SGLANG_ITL_BUCKETS, UNIFIED_ITL_BUCKETS),
    ]:
        sdata = sorted(data)
        rows = []
        for q_label, q in [("P50", 0.50), ("P95", 0.95), ("P99", 0.99)]:
            truth = exact_quantile(sdata, q)
            v_est = prometheus_histogram_quantile(data, b_vllm, q)
            s_est = prometheus_histogram_quantile(data, b_sgl, q)
            u_est = prometheus_histogram_quantile(data, b_uni, q)
            n_est = native_histogram_quantile(data, q, schema=3)
            rows.append({
                "quantile": q_label,
                "true_ms": truth * 1000.0,
                "vllm_ms": v_est * 1000.0,
                "vllm_err_pct": (v_est - truth) / truth * 100.0,
                "sglang_ms": s_est * 1000.0,
                "sglang_err_pct": (s_est - truth) / truth * 100.0,
                "unified_ms": u_est * 1000.0,
                "unified_err_pct": (u_est - truth) / truth * 100.0,
                "native_ms": n_est * 1000.0,
                "native_err_pct": (n_est - truth) / truth * 100.0,
            })
        out[key] = rows
    return out


# ---------------------------------------------------------------------------
# 3. Training Dual-Caliber Math (MFU vs HFU, Loss Dual Caliber, Straggler)
# ---------------------------------------------------------------------------
def training_caliber_analysis() -> dict:
    """Quantify MFU vs HFU rematerialization gap and single-straggler step inflation."""
    # Baseline: 70.55B model on 512x H100 SXM (BF16 dense 989 TFLOPS/GPU)
    n_params = 70.55e9
    gbs_tokens = 4_194_304  # 4M tokens / global step
    n_gpus = 512
    peak_tflops_gpu = 989.0
    total_peak_flops_s = n_gpus * peak_tflops_gpu * 1e12

    # Model FLOPs per step (PaLM formula 6*N*T, excluding attention quadratic small at 4K)
    model_flops_step = 6.0 * n_params * gbs_tokens
    # Compare 3 checkpointing regimes at same 42% MFU (step time = 8.374 s) vs different HFU
    regimes = [
        ("无激活重计算 (6ND)", 1.000, 8.374),
        ("选择性重计算 (6.6ND)", 1.100, 8.374),
        ("全量激活重计算 (8ND)", 4.0 / 3.0, 8.374),
    ]
    mfu_rows = []
    for label, hw_mult, step_s in regimes:
        mfu = model_flops_step / (step_s * total_peak_flops_s)
        hfu = (model_flops_step * hw_mult) / (step_s * total_peak_flops_s)
        mfu_rows.append({
            "regime": label,
            "step_s": step_s,
            "mfu_pct": mfu * 100.0,
            "hfu_pct": hfu * 100.0,
            "gap_pp": (hfu - mfu) * 100.0,
        })

    # Straggler impact: healthy step = 6.20 s compute + 1.80 s exposed comm + 0.37 s data = 8.37 s
    # If 1 GPU slows compute by factor s (e.g. thermal throttle 1.35x or PCIe fallback 2.0x),
    # all 511 healthy GPUs spin-wait in NCCL AllReduce for (s - 1) * T_comp.
    t_comp = 6.20
    t_comm = 1.80
    t_data = 0.37
    t_base = t_comp + t_comm + t_data
    straggler_rows = []
    for desc, slow_factor in [
        ("健康基线 (1.00×)", 1.00),
        ("轻度热限频 (1.15×)", 1.15),
        ("功率降档 (1.35×)", 1.35),
        ("NVLink 退化降速 (1.75×)", 1.75),
        ("单机 PCIe 降级 (2.50×)", 2.50),
    ]:
        t_step = t_comp * slow_factor + t_comm + t_data
        wait_s = t_comp * (slow_factor - 1.0)
        mfu_eff = (model_flops_step / (t_step * total_peak_flops_s)) * 100.0
        wasted_gpu_frac = ((n_gpus - 1) * wait_s) / (n_gpus * t_step) * 100.0
        straggler_rows.append({
            "scenario": desc,
            "slow_factor": slow_factor,
            "step_s": t_step,
            "inflation_pct": (t_step / t_base - 1.0) * 100.0,
            "nccl_spin_wait_s": wait_s,
            "mfu_pct": mfu_eff,
            "wasted_fleet_pct": wasted_gpu_frac,
        })

    # Loss dual-caliber simulation: 16 micro-batches, 64 DP ranks, 1 rank experiences gradient spike
    # Rank-0 local micro-batch loss vs global AllReduced loss
    rng = random.Random(2402)
    base_loss = 2.15
    rank0_micro = [base_loss + rng.gauss(0.0, 0.14) for _ in range(16)]
    global_healthy = base_loss + sum(rng.gauss(0.0, 0.14 / math.sqrt(64)) for _ in range(16)) / 16.0
    # Suppose rank 37 suffers silent corrupt loss = 18.5 (still finite, not NaN!)
    corrupt_rank_loss = 18.5
    global_with_corrupt = (63 * global_healthy + corrupt_rank_loss) / 64.0
    return {
        "mfu_vs_hfu": mfu_rows,
        "straggler": straggler_rows,
        "loss_dual": {
            "rank0_micro_min": min(rank0_micro),
            "rank0_micro_max": max(rank0_micro),
            "rank0_avg": sum(rank0_micro) / len(rank0_micro),
            "global_healthy": global_healthy,
            "corrupt_rank_loss": corrupt_rank_loss,
            "global_with_corrupt": global_with_corrupt,
            "global_jump_delta": global_with_corrupt - global_healthy,
        },
    }


# ---------------------------------------------------------------------------
# 4. Stuck / Hung Signal Detection & Page CUSUM
# ---------------------------------------------------------------------------
def stuck_signal_detection_sim(seed: int = 2403, trials: int = 2_000) -> dict:
    """Compare single-metric vs composite multi-signal detection for GPU hang / silent zero."""
    rng = random.Random(seed)
    # Four states in production windows (each 5-min window):
    #  - Healthy Train/Prefill (45%): util 92-100%, tensor 0.35-0.65, power 540-670W
    #  - Healthy Low-Batch Decode (35%): util 88-98%, tensor 0.06-0.14, power 330-450W
    #  - Real Hang / NCCL Spin-Wait (12%): util 95-100%, tensor 0.00-0.02, power 130-220W
    #  - DCGM Profiling Silent Zero (#662) on live job (8%): util 94-100%, tensor 0.00, power 520-650W
    tp_single = fp_single = fn_single = 0
    tp_comp = fp_comp = fn_comp = 0
    zero_caught = zero_total = 0

    for _ in range(trials):
        u = rng.random()
        if u < 0.45:
            state = "train"
            util = rng.uniform(92, 100)
            tensor = rng.uniform(0.35, 0.65)
            power = rng.uniform(540, 670)
        elif u < 0.80:
            state = "decode"
            util = rng.uniform(88, 98)
            tensor = rng.uniform(0.06, 0.14)
            power = rng.uniform(330, 450)
        elif u < 0.92:
            state = "hang"
            util = rng.uniform(95, 100)
            tensor = rng.uniform(0.00, 0.02)
            power = rng.uniform(130, 220)
        else:
            state = "silent_zero"
            util = rng.uniform(94, 100)
            tensor = 0.0
            power = rng.uniform(520, 650)

        is_hang = (state == "hang")
        # Naive rule: tensor < 0.05 -> alert hang / reclaim GPU
        pred_single = (tensor < 0.05)
        # Composite rule: util > 85% AND tensor < 0.05 AND power < 260W
        pred_comp = (util > 85.0 and tensor < 0.05 and power < 260.0)
        # Telemetry-fault guard: power > 350W AND tensor == 0.0
        pred_telem_fault = (power > 350.0 and tensor == 0.0)

        if is_hang:
            tp_single += int(pred_single)
            fn_single += int(not pred_single)
            tp_comp += int(pred_comp)
            fn_comp += int(not pred_comp)
        else:
            fp_single += int(pred_single)
            fp_comp += int(pred_comp)

        if state == "silent_zero":
            zero_total += 1
            zero_caught += int(pred_telem_fault)

    def metrics(tp: int, fp: int, fn: int) -> dict:
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision_pct": prec * 100.0, "recall_pct": rec * 100.0}

    # Hung alert TTD budget: T_detect = scrape * k_miss + staleness_or_window + for_dur + eval_interval
    ttd_table = [
        {
            "mode": "仅靠指标阈值 (无 absent 告警)",
            "ttd_s": math.inf,
            "note": "scrape 500/超时后序列变 stale，阈值永不触发",
        },
        {
            "mode": "scrape_up == 0 (for: 2m, 15s 采, 15s 评)",
            "ttd_s": 15 * 2 + 120 + 15,
            "note": "165 s 捕获 /metrics 500 或连接超时 (vLLM #49983 / SGLang #28157)",
        },
        {
            "mode": "absent(DCGM_FI_PROF_TENSOR_UTIL_RATIO) (for: 3m)",
            "ttd_s": 300 + 180 + 15,
            "note": "495 s (8.25 min) 捕获静默空文件启动 (dcgm-exporter #788，含 5m staleness)",
        },
        {
            "mode": "三信号复合挂死 (for: 3m, 15s 采)",
            "ttd_s": 15 + 180 + 15,
            "note": "210 s (3.50 min) 精准识别 NCCL 自旋/空转，零误杀健康与 #662",
        },
    ]

    # Page's one-sided CUSUM on standardized step-time z_t = (T_t - mu) / sigma
    # Reference k = 0.50 (optimal for +1.0 sigma shift), threshold h = 5.0
    cusum_arl0 = _simulate_cusum_arl(shift=0.0, k=0.50, h=5.0, runs=1_000, max_steps=10_000, seed=2404)
    cusum_arl1_1s = _simulate_cusum_arl(shift=1.0, k=0.50, h=5.0, runs=1_000, max_steps=1_000, seed=2405)
    cusum_arl1_2s = _simulate_cusum_arl(shift=2.0, k=0.50, h=5.0, runs=1_000, max_steps=1_000, seed=2406)

    return {
        "single_rule": metrics(tp_single, fp_single, fn_single),
        "composite_rule": metrics(tp_comp, fp_comp, fn_comp),
        "silent_zero_guard": {
            "caught": zero_caught,
            "total": zero_total,
            "recall_pct": (zero_caught / zero_total * 100.0) if zero_total else 0.0,
        },
        "ttd_table": ttd_table,
        "cusum": {
            "k": 0.50,
            "h": 5.0,
            "arl0_steps": cusum_arl0,
            "arl1_1sigma_steps": cusum_arl1_1s,
            "arl1_2sigma_steps": cusum_arl1_2s,
        },
    }


def _simulate_cusum_arl(
    shift: float,
    k: float,
    h: float,
    runs: int,
    max_steps: int,
    seed: int,
) -> float:
    rng = random.Random(seed)
    total_steps = 0
    for _ in range(runs):
        s = 0.0
        hit = max_steps
        for t in range(1, max_steps + 1):
            z = rng.gauss(shift, 1.0)
            s = max(0.0, s + z - k)
            if s >= h:
                hit = t
                break
        total_steps += hit
    return total_steps / runs


# ---------------------------------------------------------------------------
# 5. KPI-Driven Observability Feature-Flag Evolution (60-Minute Timeline)
# ---------------------------------------------------------------------------
def simulate_flag_evolution(seed: int = 2407) -> dict:
    """Simulate 60-min KPI timeline driving 4 observability flags with/without hysteresis."""
    rng = random.Random(seed)
    timeline = []
    for m in range(60):
        # Phase 0 (0-14m): Normal
        # Phase 1 (15-29m): Traffic surge -> KV & ITL oscillate near SLO + /metrics scrape latency spikes
        # Phase 2 (30-44m): Thermal/straggler event + brief DCGM profiling silent-zero on 1 node
        # Phase 3 (45-59m): Recovery & stabilization
        if m < 15:
            kv = 0.58 + rng.gauss(0.0, 0.025)
            itl = 24.0 + rng.gauss(0.0, 2.0)
            scrape_ms = 35.0 + rng.gauss(0.0, 6.0)
            temp_c = 64.0 + rng.gauss(0.0, 1.0)
            telem_zero = False
        elif m < 30:
            # Oscillates around ITL 48-55 ms & scrape 190-260 ms to expose naive flapping
            wave = 4.0 * math.sin((m - 15) * 1.4)
            kv = 0.84 + 0.03 * math.sin((m - 15) * 1.1) + rng.gauss(0.0, 0.015)
            itl = 51.0 + wave + rng.gauss(0.0, 2.2)
            scrape_ms = 215.0 + 35.0 * math.sin((m - 15) * 1.3) + rng.gauss(0.0, 12.0)
            temp_c = 71.0 + rng.gauss(0.0, 1.2)
            telem_zero = False
        elif m < 45:
            kv = 0.72 + rng.gauss(0.0, 0.02)
            itl = 62.0 + rng.gauss(0.0, 3.0)
            scrape_ms = 110.0 + rng.gauss(0.0, 15.0)
            temp_c = 81.5 + 1.8 * math.sin((m - 30) * 1.2) + rng.gauss(0.0, 0.8)
            telem_zero = (34 <= m <= 40)
        else:
            decay = (m - 45) / 14.0
            kv = 0.68 - 0.10 * decay + rng.gauss(0.0, 0.015)
            itl = 40.0 - 16.0 * decay + rng.gauss(0.0, 1.8)
            scrape_ms = 75.0 - 40.0 * decay + rng.gauss(0.0, 8.0)
            temp_c = 74.0 - 10.0 * decay + rng.gauss(0.0, 0.8)
            telem_zero = False
        timeline.append({
            "minute": m,
            "kv": max(0.0, min(1.0, kv)),
            "itl_ms": max(5.0, itl),
            "scrape_ms": max(5.0, scrape_ms),
            "temp_c": temp_c,
            "telem_zero": telem_zero,
        })

    def run_policy(use_hysteresis: bool) -> dict:
        # Flags:
        # 1. trace_boost (0 -> 1% sample, 1 -> 25% sample): enter ITL >= 50ms, exit <= 38ms, dwell 5m
        # 2. metrics_light (off/on): enter scrape >= 200ms, exit <= 120ms, dwell 5m
        # 3. dcgm_fast (15s -> 5s): enter temp >= 80C, exit <= 75C, dwell 5m
        # 4. reclaim_lock (off/on): enter telem_zero, exit after 3m clean
        state = {"trace_boost": False, "metrics_light": False, "dcgm_fast": False, "reclaim_lock": False}
        last_change = {k: -99 for k in state}
        flips = {k: 0 for k in state}
        active_mins = {k: 0 for k in state}
        # Track relative telemetry overhead index (1.0 = normal baseline)
        overhead_sum = 0.0
        clean_streak = 0
        history = []

        for row in timeline:
            m = row["minute"]
            clean_streak = 0 if row["telem_zero"] else (clean_streak + 1)

            def update(flag: str, enter_cond: bool, exit_cond: bool, dwell: int) -> None:
                cur = state[flag]
                if not use_hysteresis:
                    nxt = enter_cond
                else:
                    if not cur and enter_cond:
                        nxt = True
                    elif cur and exit_cond and (m - last_change[flag]) >= dwell:
                        nxt = False
                    else:
                        nxt = cur
                if nxt != cur:
                    state[flag] = nxt
                    last_change[flag] = m
                    flips[flag] += 1

            update("trace_boost", row["itl_ms"] >= 50.0, row["itl_ms"] <= 38.0, 5)
            update("metrics_light", row["scrape_ms"] >= 200.0, row["scrape_ms"] <= 120.0, 5)
            update("dcgm_fast", row["temp_c"] >= 80.0, row["temp_c"] <= 75.0, 5)
            update(
                "reclaim_lock",
                row["telem_zero"],
                (not row["telem_zero"]) and (clean_streak >= 3),
                3,
            )

            for k in state:
                active_mins[k] += int(state[k])

            # Relative cost factor per minute:
            # base = 1.0; trace_boost +0.35; dcgm_fast +0.55; metrics_light -0.25
            cost = 1.0
            if state["trace_boost"]:
                cost += 0.35
            if state["dcgm_fast"]:
                cost += 0.55
            if state["metrics_light"]:
                cost -= 0.25
            overhead_sum += cost
            history.append({"minute": m, **row, **state, "cost_idx": cost})

        return {
            "total_flips": sum(flips.values()),
            "flips_by_flag": flips,
            "active_mins": active_mins,
            "avg_cost_idx": overhead_sum / len(timeline),
            "history": history,
        }

    return {
        "naive": run_policy(use_hysteresis=False),
        "hysteresis": run_policy(use_hysteresis=True),
    }


# ---------------------------------------------------------------------------
# 6. Section 5.4 Illustrative 512-GPU Mixed Cluster Summary
# ---------------------------------------------------------------------------
def illustrative_512gpu_summary() -> dict:
    """Before/after numbers for Section 5.4 (512x H100: 32 inference + 32 training nodes)."""
    profiles = telemetry_profiles_matrix()
    governed = profiles[0]
    bloated = profiles[3]  # 512 GPU high-cardinality runaway
    cal = histogram_calibration_benchmark()
    itl_p95 = [r for r in cal["itl_mixed"] if r["quantile"] == "P95"][0]
    tr = training_caliber_analysis()
    st_175 = [r for r in tr["straggler"] if r["slow_factor"] == 1.75][0]
    flags = simulate_flag_evolution()
    return {
        "before_series": bloated["active_series"],
        "after_series": governed["active_series"],
        "series_reduction_pct": (1.0 - governed["active_series"] / bloated["active_series"]) * 100.0,
        "before_ram_gib": bloated["ram_gib"],
        "after_ram_gib": governed["ram_gib"],
        "before_disk_gib": bloated["disk_gib_30d"],
        "after_disk_gib": governed["disk_gib_30d"],
        "before_usd_mo": bloated["managed_usd_mo"],
        "after_usd_mo": governed["managed_usd_mo"],
        "itl_p95_true_ms": itl_p95["true_ms"],
        "itl_p95_vllm_ms": itl_p95["vllm_ms"],
        "itl_p95_sglang_ms": itl_p95["sglang_ms"],
        "itl_p95_unified_ms": itl_p95["unified_ms"],
        "straggler_inflation_pct": st_175["inflation_pct"],
        "straggler_wasted_pct": st_175["wasted_fleet_pct"],
        "naive_flips": flags["naive"]["total_flips"],
        "hysteresis_flips": flags["hysteresis"]["total_flips"],
        "avg_flag_cost_idx": flags["hysteresis"]["avg_cost_idx"],
    }


# ---------------------------------------------------------------------------
# Self-test & CLI Report
# ---------------------------------------------------------------------------
def selftest() -> None:
    profiles = telemetry_profiles_matrix()
    assert profiles[0]["active_series"] < profiles[1]["active_series"] < profiles[3]["active_series"]
    assert profiles[3]["active_series"] > 1_500_000, "High-cardinality profile must exceed 1.5M series"
    assert profiles[0]["ram_gib"] < 1.0, "Governed 512-GPU baseline RAM should stay well below 1 GiB"

    alias = scrape_aliasing_analysis()
    assert abs(alias[1]["duplicate_pct"] - (1.0 - 5.0 / 30.0) * 100.0) < 1e-6
    assert abs(alias[3]["spike_8s_miss_pct"] - (1.0 - 8.0 / 30.0) * 100.0) < 1e-6
    assert alias[1]["spike_8s_miss_pct"] == 0.0

    cal = histogram_calibration_benchmark()
    ttft_p50 = cal["ttft_fast"][0]
    assert abs(ttft_p50["sglang_err_pct"]) > abs(ttft_p50["vllm_err_pct"]), (
        "SGLang 0.1s lowest TTFT bucket must have larger fast-TTFT P50 error than vLLM"
    )
    itl_p95 = cal["itl_mixed"][1]
    assert abs(itl_p95["unified_err_pct"]) < abs(itl_p95["vllm_err_pct"]), (
        "Unified SLO buckets should beat coarse vLLM ITL buckets at P95"
    )
    for row in cal["itl_mixed"]:
        assert abs(row["native_err_pct"]) < 5.0, "Native histogram schema=3 error should stay <5%"

    tr = training_caliber_analysis()
    assert tr["mfu_vs_hfu"][2]["hfu_pct"] > tr["mfu_vs_hfu"][2]["mfu_pct"] + 10.0
    assert tr["straggler"][3]["inflation_pct"] > 50.0
    assert tr["loss_dual"]["global_jump_delta"] > 0.20

    det = stuck_signal_detection_sim()
    assert det["composite_rule"]["precision_pct"] == 100.0
    assert det["composite_rule"]["recall_pct"] == 100.0
    assert det["single_rule"]["precision_pct"] < 70.0, "Single-metric rule must suffer false positives from #662"
    assert det["silent_zero_guard"]["recall_pct"] == 100.0
    assert det["cusum"]["arl0_steps"] > 400.0
    assert det["cusum"]["arl1_1sigma_steps"] < 15.0

    flags = simulate_flag_evolution()
    assert flags["hysteresis"]["total_flips"] < flags["naive"]["total_flips"]
    assert flags["hysteresis"]["total_flips"] <= 10
    assert flags["hysteresis"]["avg_cost_idx"] < 1.35

    s54 = illustrative_512gpu_summary()
    assert s54["series_reduction_pct"] > 95.0
    print("calc/24.py --selftest PASSED (all invariants verified)")


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        selftest()
        return 0

    print("=== 1. Telemetry Cardinality & Prometheus TSDB Sizing ===")
    for r in telemetry_profiles_matrix():
        print(
            f"{r['name']}: series={r['active_series']:,} "
            f"(dcgm={r['dcgm_series']:,}, infer={r['infer_series']:,}, train={r['train_series']:,}) | "
            f"rate={r['samples_per_sec']:,.0f}/s | RAM={r['ram_gib']:.2f} GiB | "
            f"Disk30d={r['disk_gib_30d']:.1f} GiB | wire={r['wire_mb_s']:.2f} MB/s | "
            f"managed=${r['managed_usd_mo']:,.0f}/mo"
        )

    print("\n=== 2. Scrape Interval vs DCGM Watch (30s) Aliasing & 8s Spike Miss ===")
    for r in scrape_aliasing_analysis():
        print(
            f"scrape={r['scrape_s']:4.0f}s | dup={r['duplicate_pct']:5.1f}% | "
            f"8s_spike_miss={r['spike_8s_miss_pct']:5.1f}% | cost_vs_15s={r['cost_multiplier_vs_15s']:4.2f}x"
        )

    print("\n=== 3. vLLM v0.35 vs SGLang v1.0 Histogram Bucket Quantile Calibration ===")
    cal = histogram_calibration_benchmark()
    for wl, rows in cal.items():
        print(f"-- {wl} --")
        for r in rows:
            print(
                f"  {r['quantile']}: true={r['true_ms']:6.2f}ms | "
                f"vLLM={r['vllm_ms']:6.2f}ms ({r['vllm_err_pct']:+5.1f}%) | "
                f"SGLang={r['sglang_ms']:6.2f}ms ({r['sglang_err_pct']:+5.1f}%) | "
                f"Unified={r['unified_ms']:6.2f}ms ({r['unified_err_pct']:+5.1f}%) | "
                f"Native={r['native_ms']:6.2f}ms ({r['native_err_pct']:+5.1f}%)"
            )

    print("\n=== 4. Training Dual-Caliber (MFU vs HFU, Straggler, Loss) ===")
    tr = training_caliber_analysis()
    for r in tr["mfu_vs_hfu"]:
        print(f"  {r['regime']}: step={r['step_s']:.3f}s, MFU={r['mfu_pct']:.2f}%, HFU={r['hfu_pct']:.2f}% (gap +{r['gap_pp']:.2f}pp)")
    for r in tr["straggler"]:
        print(
            f"  {r['scenario']}: step={r['step_s']:.2f}s (+{r['inflation_pct']:.1f}%), "
            f"NCCL_wait={r['nccl_spin_wait_s']:.2f}s, MFU={r['mfu_pct']:.2f}%, wasted={r['wasted_fleet_pct']:.1f}%"
        )
    ld = tr["loss_dual"]
    print(
        f"  Loss dual: rank0_micro=[{ld['rank0_micro_min']:.3f}, {ld['rank0_micro_max']:.3f}] "
        f"avg={ld['rank0_avg']:.3f} | global_healthy={ld['global_healthy']:.3f} | "
        f"global_1corrupt(18.5)={ld['global_with_corrupt']:.3f} (+{ld['global_jump_delta']:.3f})"
    )

    print("\n=== 5. Stuck / Hung Signal Detection & Page CUSUM ===")
    det = stuck_signal_detection_sim()
    print(f"  Single rule (tensor<0.05): {det['single_rule']}")
    print(f"  Composite rule (util>85 & tensor<0.05 & pwr<260W): {det['composite_rule']}")
    print(f"  Silent-zero guard (pwr>350W & tensor==0): {det['silent_zero_guard']}")
    for row in det["ttd_table"]:
        print(f"  TTD {row['mode']}: {row['ttd_s']} s — {row['note']}")
    print(f"  CUSUM (k={det['cusum']['k']}, h={det['cusum']['h']}): "
          f"ARL0={det['cusum']['arl0_steps']:.1f}, "
          f"ARL1(+1s)={det['cusum']['arl1_1sigma_steps']:.2f}, "
          f"ARL1(+2s)={det['cusum']['arl1_2sigma_steps']:.2f}")

    print("\n=== 6. KPI-Driven Observability Feature-Flag Evolution (60 min) ===")
    fl = simulate_flag_evolution()
    for mode in ("naive", "hysteresis"):
        d = fl[mode]
        print(
            f"  {mode:10s}: total_flips={d['total_flips']:2d} {d['flips_by_flag']} | "
            f"active_mins={d['active_mins']} | avg_cost_idx={d['avg_cost_idx']:.3f}x"
        )

    print("\n=== 7. Section 5.4 Illustrative 512-GPU Cluster Summary ===")
    for k, v in illustrative_512gpu_summary().items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
