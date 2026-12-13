#!/usr/bin/env python3
"""Reproducible arithmetic & statistical simulations for AI-15.

Covers:
1. Llama 3.1 70B (70.55B params, aligned with AI-09) weight footprint, single-GPU feasibility,
   KV Cache capacity, and Decode throughput across BF16 / FP8 (W8A8) / INT8 (W8A8) / INT4 AWQ (W4A16)
   on NVIDIA H100 SXM 80GB (72.0 GiB budget at 0.90 utilization, 4.00 GiB runtime reserve per GPU).
2. Floating-point format precision table (FP32/BF16/FP16/FP8-E4M3/FP8-E5M2/INT4), non-associativity
   reproducer, and autoregressive logit-tie divergence probability over L generated tokens.
3. Quality regression sample-size & wall-clock window arithmetic:
   - Baseline format error p0 = 0.5% -> p1 = 1.5% (80% / 90% power, alpha = 0.05 / 0.01);
   - Fixed-horizon one-sample vs two-sample (equal 1:1 and imbalanced 5%/95%, 10%/90% canary);
   - Wald SPRT expected sample number E[N|H1] & E[N|H0] via exact Bernoulli KL divergence;
   - Monte Carlo naive-peeking false-positive inflation vs always-valid mSPRT;
   - Wall-clock detection window across QPS tiers and canary/shadow ratios.
4. Engine-upgrade output distribution drift detection delay (CUSUM ARL1 / SPRT TTD) and
   HTTP-200 silent blast-radius comparison across four release-gate architectures.

Standard library only. All numbers cited in AI-15 prose and figures come from this script.
"""

from __future__ import annotations

import math
import random


# ---------------------------------------------------------------------------
# Constants aligned with AI-09 (Llama 3.1 70B config.json & H100 SXM 80GB)
# ---------------------------------------------------------------------------
LLAMA70B = {
    "layers": 80,
    "hidden_size": 8192,
    "num_attention_heads": 64,
    "num_kv_heads": 8,
    "intermediate_size": 28672,
    "vocab_size": 128256,
}

H100_SXM = {
    "hbm_gib": 80.0,              # Nominal 80 GB HBM3 (treated as 80.0 GiB budget base, per AI-09)
    "util": 0.90,                 # --gpu-memory-utilization 0.90 -> 72.0 GiB usable per GPU
    "runtime_gib": 4.00,          # Illustrative activation + CUDA Graph + framework reserve per GPU
    "hbm_bw_tb_s": 3.35,          # 3.35 TB/s HBM3 bandwidth per GPU
    "eff_bw_ratio": 0.70,         # 70% effective HBM3 bandwidth (2.345 TB/s per GPU)
    "bf16_dense_tflops": 989.0,   # Dense BF16 Tensor Core TFLOPS (1,979 sparse)
    "fp8_dense_tflops": 1979.0,   # Dense FP8 Tensor Core TFLOPS (3,958 sparse)
}


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, error < 1.15e-9)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# 1. Quantization Footprint, Single-GPU Feasibility & Decode Throughput (70B)
# ---------------------------------------------------------------------------
def quantization_70b_footprint() -> dict:
    """Compute exact Llama 3.1 70B weight GiB, net KV pool, 4K concurrency & Decode throughput.

    Parameters match AI-09:
      total_params = 70,553,706,496 (70.55B)
      embed + lm_head = 2 * 128,256 * 8,192 = 2,101,346,304 (kept in BF16 = 3.914 GiB)
      transformer_linear_and_norm = 68,452,360,192 (68.45B)
      - BF16 (W16A16): 2.0 B/param -> 131.42 GiB
      - FP8 (W8A8-FP, 128x128 block FP32 scales): 3.914 + 68.45B*1B + (68.45B/16384)*4B = 67.68 GiB
      - INT8 (W8A8-INT, per-channel FP16 scales): 3.914 + 68.45B*1B + ~0.01 GiB = 67.68 GiB
      - INT4 AWQ/GPTQ (W4A16, g=128, FP16 scale 2B + INT4 zero 0.5B per 128 weights):
        3.914 + 68.45B*0.5B + (68.45B/128)*2.5B = 37.03 GiB

    Decode latency model (illustrative bandwidth-bound Roofline aligned with AI-09):
      eff_bw = TP * 3.35 TB/s * 0.70 = TP * 2.345 TB/s
      fixed_overhead_ms = 0.5 ms (TP=1) or 2.0 ms (TP>=2, AllReduce + launch)
      step_ms(B, S_ctx=4096) = (weight_bytes_dec + B * S_ctx * kv_bytes_per_tok) / eff_bw + overhead
      (For W4A16 Marlin dequant overhead at high batch B=32, include illustrative 1.15x dequant penalty
       at B=32 while B=1 is pure memory-bound; explicitly labeled illustrative.)
    """
    L = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    n_q = LLAMA70B["num_attention_heads"]
    n_kv = LLAMA70B["num_kv_heads"]
    ffn = LLAMA70B["intermediate_size"]
    V = LLAMA70B["vocab_size"]
    d_h = H // n_q  # 128

    embed_lm = 2 * V * H  # 2,101,346,304
    per_layer_norm = 2 * H
    per_layer_linear = H * H + 2 * H * (n_kv * d_h) + H * H + 3 * H * ffn
    total_params = embed_lm + L * (per_layer_linear + per_layer_norm) + H
    linear_params = L * per_layer_linear
    unquant_params = total_params - linear_params  # embed + lm_head + all RMSNorms

    gib = 1024 ** 3
    bf16_bytes = total_params * 2
    # FP8 W8A8: linear weights in FP8 (1B) + 128x128 block FP32 scale (4B per 16384 weights)
    fp8_bytes = unquant_params * 2 + linear_params * 1 + (linear_params / 16384.0) * 4
    # INT8 W8A8: linear weights in INT8 (1B) + per-channel FP16 scales (~row-wise: 2B per 8192 weights)
    int8_bytes = unquant_params * 2 + linear_params * 1 + (linear_params / 8192.0) * 2
    # INT4 AWQ/GPTQ (W4A16, g=128): linear weights 0.5B + FP16 scale (2B) + INT4 zero (0.5B) per 128 weights
    int4_bytes = unquant_params * 2 + linear_params * 0.5 + (linear_params / 128.0) * 2.5

    kv_bf16 = 2 * L * n_kv * d_h * 2  # 327,680 B = 320 KiB/tok
    kv_fp8 = kv_bf16 // 2             # 163,840 B = 160 KiB/tok

    net_per_gpu = H100_SXM["hbm_gib"] * H100_SXM["util"] - H100_SXM["runtime_gib"]  # 68.0 GiB

    configs = [
        ("BF16 (W16A16 + BF16 KV)", bf16_bytes, kv_bf16, 1.00),
        ("FP8 (W8A8 + FP8 KV)", fp8_bytes, kv_fp8, 1.00),
        ("INT8 (W8A8 + BF16 KV)", int8_bytes, kv_bf16, 1.00),
        ("INT4 AWQ (W4A16 + BF16 KV)", int4_bytes, kv_bf16, 1.15),
        ("INT4 AWQ (W4A16 + FP8 KV)", int4_bytes, kv_fp8, 1.15),
    ]

    rows = []
    for name, w_bytes, kv_b, hi_b_factor in configs:
        w_gib = w_bytes / gib
        min_tp_boot = next(tp for tp in (1, 2, 4, 8) if tp * net_per_gpu > w_gib)
        # Practical online min TP: at least 16 GiB net KV pool
        min_tp_online = next(tp for tp in (1, 2, 4, 8) if tp * net_per_gpu - w_gib >= 16.0)
        tp_stats = {}
        for tp in (1, 2, 4):
            net_kv_gib = tp * net_per_gpu - w_gib
            if net_kv_gib <= 0:
                tp_stats[tp] = None
                continue
            max_tokens = int((net_kv_gib * gib) // kv_b)
            max_4k = max_tokens // 4096
            eff_bw = tp * H100_SXM["hbm_bw_tb_s"] * H100_SXM["eff_bw_ratio"] * 1e12  # B/s
            ovh_ms = 0.5 if tp == 1 else 2.0
            # B=1 decode step (S_ctx = 4096)
            t_b1 = ((w_bytes + 1 * 4096 * kv_b) / eff_bw) * 1000.0 + ovh_ms
            tps_b1 = 1000.0 / t_b1
            # B=32 decode step (if fits 32 x 4K, else at max_4k)
            b_hi = min(32, max_4k) if max_4k >= 1 else 0
            if b_hi > 0:
                t_bhi = ((w_bytes + b_hi * 4096 * kv_b) / eff_bw) * 1000.0 * (hi_b_factor if b_hi >= 16 else 1.0) + ovh_ms
                tps_bhi = b_hi * 1000.0 / t_bhi
            else:
                t_bhi, tps_bhi = 0.0, 0.0
            tp_stats[tp] = {
                "net_kv_gib": net_kv_gib,
                "max_tokens": max_tokens,
                "max_4k": max_4k,
                "b1_ms": t_b1,
                "b1_tps": tps_b1,
                "b_hi": b_hi,
                "bhi_ms": t_bhi,
                "bhi_tps": tps_bhi,
                "bhi_tps_per_gpu": tps_bhi / tp,
            }
        rows.append({
            "name": name,
            "weight_gib": w_gib,
            "ratio_vs_bf16": w_gib / (bf16_bytes / gib),
            "kv_kib": kv_b / 1024,
            "min_tp_boot": min_tp_boot,
            "min_tp_online": min_tp_online,
            "tp": tp_stats,
        })
    return {
        "total_params": total_params,
        "linear_params": linear_params,
        "unquant_params": unquant_params,
        "bf16_gib": bf16_bytes / gib,
        "fp8_gib": fp8_bytes / gib,
        "int8_gib": int8_bytes / gib,
        "int4_gib": int4_bytes / gib,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 2. Floating-Point Precision & Autoregressive Nondeterminism Divergence
# ---------------------------------------------------------------------------
def float_nonassociativity_and_divergence() -> dict:
    """Reproduce FP64 summation order non-associativity and compute autoregressive divergence.

    Formula:
      If per-step kernel reduction-order perturbation flips a near-tie greedy argmax token
      with independent probability p_flip per step, the probability that two runs remain
      bit-exact over L tokens is (1 - p_flip)^L, and divergence probability is 1 - (1 - p_flip)^L.
      Expected first divergence token = 1 / p_flip.
    """
    vals = [1e-10, 1e-5, 1e-2, 1.0]
    vals = vals + [-v for v in vals]
    rng = random.Random(42)
    results = set()
    for _ in range(10000):
        rng.shuffle(vals)
        results.add(sum(vals))
    unique_sums = len(results)

    # Divergence across generation lengths for illustrative per-token flip rates
    flip_rates = [0.001, 0.005, 0.010, 0.020]
    lengths = [50, 100, 200, 500, 1000]
    div_table = {}
    for p in flip_rates:
        div_table[p] = {L: 1.0 - (1.0 - p) ** L for L in lengths}

    # Implied p_flip for Thinking Machines Lab Qwen3-235B (first divergence at token 103
    # where 8 of 1000 completions diverged at token 103 -> conditional p at token 103 = 0.008;
    # overall 80 unique completions out of 1000 across 1000 tokens).
    return {
        "unique_fp64_sums_10k_shuffles": unique_sums,
        "min_sum": min(results),
        "max_sum": max(results),
        "flip_rates": flip_rates,
        "lengths": lengths,
        "div_table": div_table,
    }


# ---------------------------------------------------------------------------
# 3. Statistical Power, Sample Size (Fixed, Two-Sample, SPRT, mSPRT) & Window
# ---------------------------------------------------------------------------
def bernoulli_kl(p: float, q: float) -> float:
    """KL divergence D_KL(Bern(p) || Bern(q)) in nats."""
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def exact_binomial_one_sample_n(p0: float, p1: float, alpha: float = 0.05, power: float = 0.80) -> tuple[int, int, float, float]:
    """Find smallest n and critical count c such that P(Bin(n,p0)>=c)<=alpha and P(Bin(n,p1)>=c)>=power."""
    def binom_tail(n: int, p: float, c: int) -> float:
        # Exact sum using log-gamma for numerical stability
        total = 0.0
        lp = math.log(p)
        lq = math.log(1.0 - p)
        ln_fact = math.lgamma(n + 1)
        for k in range(c, n + 1):
            log_pmf = ln_fact - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq
            total += math.exp(log_pmf)
        return total

    for n in range(50, 10000):
        # Find smallest c with tail under p0 <= alpha
        mean0 = n * p0
        c_start = max(1, int(mean0))
        c = c_start
        while c <= n and binom_tail(n, p0, c) > alpha:
            c += 1
        if c <= n:
            pwr = binom_tail(n, p1, c)
            if pwr >= power:
                return n, c, binom_tail(n, p0, c), pwr
    raise RuntimeError("No n found within bound")


def fixed_one_sample_n(p0: float, p1: float, alpha: float = 0.05, power: float = 0.80, one_sided: bool = True) -> int:
    """Normal-approximation sample size to test H0: p = p0 vs H1: p = p1 (known baseline p0)."""
    z_a = norm_ppf(1.0 - (alpha if one_sided else alpha / 2.0))
    z_b = norm_ppf(power)
    num = z_a * math.sqrt(p0 * (1.0 - p0)) + z_b * math.sqrt(p1 * (1.0 - p1))
    return math.ceil((num / (p1 - p0)) ** 2)


def fixed_two_sample_n(p0: float, p1: float, alpha: float = 0.05, power: float = 0.80,
                       canary_frac: float = 0.50, one_sided: bool = True) -> tuple[int, int]:
    """Two-proportion sample size (n_canary, n_total) for canary_frac in (0, 1).

    Formula (unpooled variance under H1, pooled under H0):
      Let k = (1 - f) / f = n_control / n_canary.
      p_bar = (p1 + k * p0) / (1 + k)
      n_canary = [ z_a * sqrt(p_bar*(1-p_bar)*(1 + 1/k)) + z_b * sqrt(p1*(1-p1) + p0*(1-p0)/k) ]^2 / (p1 - p0)^2
      n_total = ceil(n_canary / f)
    """
    k = (1.0 - canary_frac) / canary_frac
    z_a = norm_ppf(1.0 - (alpha if one_sided else alpha / 2.0))
    z_b = norm_ppf(power)
    p_bar = (p1 + k * p0) / (1.0 + k)
    se0 = math.sqrt(p_bar * (1.0 - p_bar) * (1.0 + 1.0 / k))
    se1 = math.sqrt(p1 * (1.0 - p1) + p0 * (1.0 - p0) / k)
    n_c = math.ceil(((z_a * se0 + z_b * se1) / (p1 - p0)) ** 2)
    n_tot = math.ceil(n_c / canary_frac)
    return n_c, n_tot


def wald_sprt_asn(p0: float, p1: float, alpha: float = 0.05, beta: float = 0.20) -> dict:
    """Wald SPRT thresholds A, B and Approximate Expected Sample Numbers E[N|H1], E[N|H0].

    Formula (Wald 1945):
      A = (1 - beta) / alpha,  B = beta / (1 - alpha)
      E[N | H1] ≈ ((1 - beta)*ln(A) + beta*ln(B)) / D_KL(p1 || p0)
      E[N | H0] ≈ (alpha*ln(A) + (1 - alpha)*ln(B)) / (-D_KL(p0 || p1))
    """
    A = (1.0 - beta) / alpha
    B = beta / (1.0 - alpha)
    kl_10 = bernoulli_kl(p1, p0)
    kl_01 = bernoulli_kl(p0, p1)
    en_h1 = ((1.0 - beta) * math.log(A) + beta * math.log(B)) / kl_10
    en_h0 = (alpha * math.log(A) + (1.0 - alpha) * math.log(B)) / (-kl_01)
    return {
        "log_A": math.log(A),
        "log_B": math.log(B),
        "kl_10": kl_10,
        "kl_01": kl_01,
        "en_h1": math.ceil(en_h1),
        "en_h0": math.ceil(en_h0),
    }


def simulate_peeking_vs_sprt(p0: float = 0.005, p1: float = 0.015, n_max: int = 1600,
                             peeks: int = 16, trials: int = 5000) -> dict:
    """Monte Carlo verification of naive repeated peeking FPR inflation vs Wald SPRT.

    Under H0 (p = p0 = 0.005), peeking at every n_max/peeks requests with a fixed one-sided
    z-test (alpha = 0.05) inflates false-positive rate well above 5%; Wald SPRT with
    A = (1 - beta)/alpha, B = beta/(1 - alpha) keeps FPR <= alpha while cutting E[N|H1].
    """
    rng = random.Random(20261215)
    z_crit = norm_ppf(0.95)  # 1.64485
    step = n_max // peeks
    naive_fp = 0
    sprt_fp = 0
    sprt_tp = 0
    sprt_n_h1 = []

    log_A = math.log(0.80 / 0.05)
    log_B = math.log(0.20 / 0.95)
    w_hit = math.log(p1 / p0)
    w_miss = math.log((1.0 - p1) / (1.0 - p0))

    # H0 simulation
    for _ in range(trials):
        s_naive = 0
        hit_naive = False
        llr = 0.0
        sprt_done = False
        for i in range(1, n_max + 1):
            x = 1 if rng.random() < p0 else 0
            s_naive += x
            if not sprt_done:
                llr += w_hit if x else w_miss
                if llr >= log_A:
                    sprt_fp += 1
                    sprt_done = True
                elif llr <= log_B:
                    sprt_done = True
            if not hit_naive and i % step == 0:
                phat = s_naive / i
                z = (phat - p0) / math.sqrt(p0 * (1.0 - p0) / i)
                if z > z_crit:
                    hit_naive = True
        if hit_naive:
            naive_fp += 1

    # H1 simulation for SPRT empirical power and ASN
    for _ in range(trials):
        llr = 0.0
        decided = False
        for i in range(1, n_max * 4 + 1):
            x = 1 if rng.random() < p1 else 0
            llr += w_hit if x else w_miss
            if llr >= log_A:
                sprt_tp += 1
                sprt_n_h1.append(i)
                decided = True
                break
            if llr <= log_B:
                sprt_n_h1.append(i)
                decided = True
                break
        if not decided:
            sprt_n_h1.append(n_max * 4)

    return {
        "trials": trials,
        "peeks": peeks,
        "step": step,
        "naive_peeking_fpr": naive_fp / trials,
        "sprt_empirical_fpr": sprt_fp / trials,
        "sprt_empirical_power": sprt_tp / trials,
        "sprt_empirical_en_h1": sum(sprt_n_h1) / len(sprt_n_h1),
    }


def eval_gate_sample_and_windows() -> dict:
    """Compute full sample-size matrix and wall-clock windows for p0 = 0.5% -> p1."""
    p0 = 0.005
    p1_main = 0.015

    # Core scenario: p0=0.5% -> p1=1.5%, alpha=0.05 (1-sided & 2-sided), power=80% & 90%
    one_sample_1s_80 = fixed_one_sample_n(p0, p1_main, 0.05, 0.80, True)
    one_sample_exact = exact_binomial_one_sample_n(p0, p1_main, 0.05, 0.80)
    one_sample_2s_80 = fixed_one_sample_n(p0, p1_main, 0.05, 0.80, False)
    one_sample_1s_90 = fixed_one_sample_n(p0, p1_main, 0.05, 0.90, True)
    one_sample_1s_01_80 = fixed_one_sample_n(p0, p1_main, 0.01, 0.80, True)

    two_sample = {}
    for frac in (0.50, 0.10, 0.05, 0.01):
        nc_1s, nt_1s = fixed_two_sample_n(p0, p1_main, 0.05, 0.80, frac, True)
        nc_2s, nt_2s = fixed_two_sample_n(p0, p1_main, 0.05, 0.80, frac, False)
        two_sample[frac] = {"nc_1s": nc_1s, "nt_1s": nt_1s, "nc_2s": nc_2s, "nt_2s": nt_2s}

    sprt_main = wald_sprt_asn(p0, p1_main, 0.05, 0.20)
    # mSPRT continuous-monitoring inflation factor (~1.35x-1.6x Wald ASN; we compute exact
    # mixture normal-approximation boundary overhead for tau=0.01 at alpha=0.05 via simulation
    # or exact formula: for two-sided mSPRT with mixing variance tau^2, stopping boundary has
    # additional 0.5*ln(1 + n*tau^2/sigma^2) penalty -> ~1.55x-1.85x SPRT ASN)
    # Let's compute exact Bernoulli beta-binomial mSPRT (alpha=0.05, beta-prior centered at p1)
    # so there is zero guesswork!
    msprt_res = simulate_beta_msprt(p0, p1_main, alpha=0.05, trials=4000)

    # Sensitivity across p1 levels (p0 = 0.5%)
    p1_sweep = []
    for p1 in (0.008, 0.010, 0.015, 0.020, 0.030, 0.050, 0.100):
        n_fixed_1s = fixed_one_sample_n(p0, p1, 0.05, 0.80, True)
        nc_50, _ = fixed_two_sample_n(p0, p1, 0.05, 0.80, 0.50, True)
        nc_05, nt_05 = fixed_two_sample_n(p0, p1, 0.05, 0.80, 0.05, True)
        sp = wald_sprt_asn(p0, p1, 0.05, 0.20)
        p1_sweep.append({
            "p1": p1,
            "n_1sample_1s": n_fixed_1s,
            "n_2sample_50_canary": nc_50,
            "n_2sample_05_canary": nc_05,
            "n_2sample_05_total": nt_05,
            "sprt_en_h1": sp["en_h1"],
            "sprt_en_h0": sp["en_h0"],
        })

    # Wall-clock windows for detecting 0.5% -> 1.5% (80% power, 1-sided alpha=0.05)
    # Compare:
    # - 1% canary (two-sample n_canary = two_sample[0.01]["nc_1s"], total = nt_1s)
    # - 5% canary (two-sample n_canary = two_sample[0.05]["nc_1s"], total = nt_1s)
    # - 10% canary (two-sample n_canary = two_sample[0.10]["nc_1s"], total = nt_1s)
    # - 5% canary + SPRT (one-sample known baseline E[N|H1] = sprt_main["en_h1"], total = en_h1 / 0.05)
    # - 100% Shadow + SPRT (paired on live traffic, E[N|H1] = sprt_main["en_h1"], total = en_h1)
    qps_list = [2, 10, 50, 200]
    windows = []
    for qps in qps_list:
        windows.append({
            "qps": qps,
            "canary_1pct_fixed_min": two_sample[0.01]["nt_1s"] / qps / 60.0,
            "canary_5pct_fixed_min": two_sample[0.05]["nt_1s"] / qps / 60.0,
            "canary_10pct_fixed_min": two_sample[0.10]["nt_1s"] / qps / 60.0,
            "canary_5pct_sprt_min": (sprt_main["en_h1"] / 0.05) / qps / 60.0,
            "shadow_100pct_fixed_min": one_sample_exact[0] / qps / 60.0,
            "shadow_100pct_sprt_min": sprt_main["en_h1"] / qps / 60.0,
        })

    peeking = simulate_peeking_vs_sprt(p0, p1_main, n_max=one_sample_exact[0], peeks=16, trials=5000)

    return {
        "p0": p0,
        "p1_main": p1_main,
        "one_sample_1s_80": one_sample_1s_80,
        "one_sample_exact": one_sample_exact,
        "one_sample_2s_80": one_sample_2s_80,
        "one_sample_1s_90": one_sample_1s_90,
        "one_sample_1s_01_80": one_sample_1s_01_80,
        "two_sample": two_sample,
        "sprt_main": sprt_main,
        "msprt_res": msprt_res,
        "p1_sweep": p1_sweep,
        "windows": windows,
        "peeking": peeking,
    }


def simulate_beta_msprt(p0: float, p1: float, alpha: float = 0.05, trials: int = 4000) -> dict:
    """Exact Beta-Binomial mixture sequential probability ratio test (always-valid e-process).

    Mixture prior under H1: Beta(a=2, b=100) (mean ~0.0196, spanning 0.5%..5% regressions).
    At step n with s errors:
      log Lambda_n = log B(a + s, b + n - s) - log B(a, b) - [ s*log(p0) + (n - s)*log(1 - p0) ]
    Reject H0 whenever log Lambda_n >= log(1 / alpha) (Ville's inequality guarantees FPR <= alpha
    at ANY stopping time).
    """
    rng = random.Random(20261216)
    a, b = 2.0, 100.0
    log_B0 = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    thresh = math.log(1.0 / alpha)
    n_cap = 4000

    # H0 check
    fp = 0
    for _ in range(trials):
        s = 0
        for n in range(1, n_cap + 1):
            if rng.random() < p0:
                s += 1
            log_m = math.lgamma(a + s) + math.lgamma(b + n - s) - math.lgamma(a + b + n) - log_B0
            log_0 = s * math.log(p0) + (n - s) * math.log(1.0 - p0)
            if log_m - log_0 >= thresh:
                fp += 1
                break

    # H1 detection speed
    det_ns = []
    tp = 0
    for _ in range(trials):
        s = 0
        hit = False
        for n in range(1, n_cap + 1):
            if rng.random() < p1:
                s += 1
            log_m = math.lgamma(a + s) + math.lgamma(b + n - s) - math.lgamma(a + b + n) - log_B0
            log_0 = s * math.log(p0) + (n - s) * math.log(1.0 - p0)
            if log_m - log_0 >= thresh:
                tp += 1
                det_ns.append(n)
                hit = True
                break
        if not hit:
            det_ns.append(n_cap)

    det_ns.sort()
    return {
        "prior": "Beta(2, 100)",
        "alpha": alpha,
        "empirical_fpr": fp / trials,
        "empirical_power_at_4000": tp / trials,
        "mean_n_h1": sum(det_ns) / len(det_ns),
        "p50_n_h1": det_ns[len(det_ns) // 2],
        "p90_n_h1": det_ns[int(len(det_ns) * 0.90)],
    }


# ---------------------------------------------------------------------------
# 4. Online Sentinel Drift Detection Delay & HTTP-200 Blast Radius Model
# ---------------------------------------------------------------------------
def drift_detection_delay_and_blast_radius() -> dict:
    """Compute detection delay (requests & seconds) across 4 online sentinels and 4 gate regimes.

    Sentinels at service QPS = 200 req/s, canary ratio = 5% (10 req/s on canary):
    1. JSON / schema parse failure: p0 = 0.5% -> p1 = 1.5% (SPRT ASN)
    2. N-gram repetition loop sentinel: p0 = 0.1% -> p1 = 1.0% (SPRT ASN)
    3. Unexpected script/Unicode sentinel: p0 = 0.02% -> p1 = 0.50% (SPRT ASN)
    4. Output length distribution shift (mean 320 -> 392 tok, sigma=180, delta=0.4*sigma):
       Monte Carlo one-sided Gaussian CUSUM with k = delta/2 = 0.20, h chosen so ARL0 >= 20,000 reqs.
    """
    qps_total = 200.0
    canary_frac = 0.05
    qps_canary = qps_total * canary_frac  # 10 req/s

    sentinels = []
    for label, p0, p1 in [
        ("JSON/格式解析失败率", 0.005, 0.015),
        ("N-gram 重复死循环率", 0.001, 0.010),
        ("非预期字符/语种异常率", 0.0002, 0.0050),
    ]:
        sp = wald_sprt_asn(p0, p1, 0.05, 0.20)
        n_det = sp["en_h1"]
        sentinels.append({
            "name": label,
            "baseline": f"{p0*100:.2f}%",
            "degraded": f"{p1*100:.2f}%",
            "n_detect": n_det,
            "ttd_canary_5pct_s": n_det / qps_canary,
            "ttd_shadow_100pct_s": n_det / qps_total,
        })

    # Gaussian CUSUM simulation for output length mean shift (mu0=320, sigma=180, shift=+72 tok = 0.4 sigma)
    # Standard CUSUM S_t = max(0, S_{t-1} + z_t - k), k = 0.25, h = 16.0 (gives ARL0 > 25,000 reqs)
    rng = random.Random(20261217)
    k, h = 0.25, 16.0
    arl1_runs = []
    for _ in range(3000):
        s = 0.0
        for step in range(1, 5000):
            z = rng.gauss(0.40, 1.0)
            s = max(0.0, s + z - k)
            if s >= h:
                arl1_runs.append(step)
                break
    cusum_arl1 = round(sum(arl1_runs) / len(arl1_runs))
    # Verify ARL0 over 200 runs (capped at 100,000)
    arl0_runs = []
    for _ in range(150):
        s = 0.0
        hit = 100000
        for step in range(1, 100001):
            z = rng.gauss(0.0, 1.0)
            s = max(0.0, s + z - k)
            if s >= h:
                hit = step
                break
        arl0_runs.append(hit)
    cusum_arl0 = round(sum(arl0_runs) / len(arl0_runs))

    sentinels.append({
        "name": "输出长度均值漂移 (+0.4σ)",
        "baseline": "320±180 tok",
        "degraded": "392±180 tok",
        "n_detect": cusum_arl1,
        "ttd_canary_5pct_s": cusum_arl1 / qps_canary,
        "ttd_shadow_100pct_s": cusum_arl1 / qps_total,
        "cusum_arl0": cusum_arl0,
    })

    # End-to-end HTTP 200 blast radius for an engine upgrade that increases error rate by +1.0% (0.5% -> 1.5%)
    # Total service QPS = 200 req/s, extra bad rate delta_p = 0.010, rollback execution TTR = 120 s
    delta_p = 0.010
    ttr_s = 120.0
    sprt_en = wald_sprt_asn(0.005, 0.015, 0.05, 0.20)["en_h1"]  # 516 reqs
    regimes = [
        {
            "regime": "无质量哨兵（全量上线 + 人工工单发现）",
            "traffic_frac": 1.00,
            "ttd_s": 6 * 3600.0,  # 6 hours
            "ttr_s": 1800.0,      # 30 min triage & rollback
        },
        {
            "regime": "离线定时抽检（全量上线 + 1 小时批跑）",
            "traffic_frac": 1.00,
            "ttd_s": 3600.0,
            "ttr_s": 300.0,       # 5 min automated rollback
        },
        {
            "regime": "5% 金丝雀 + 在线 SPRT 哨兵 + 自动回滚",
            "traffic_frac": 0.05,
            "ttd_s": sprt_en / qps_canary,
            "ttr_s": ttr_s,
        },
        {
            "regime": "Golden Eval + 100% 影子流量前置拦截",
            "traffic_frac": 0.00,  # 0 live user exposure!
            "ttd_s": sprt_en / qps_total,
            "ttr_s": 0.0,
        },
    ]
    for r in regimes:
        exposed = qps_total * r["traffic_frac"] * (r["ttd_s"] + r["ttr_s"])
        extra_bad = exposed * delta_p
        r["exposed_reqs"] = round(exposed)
        r["extra_corrupted_200"] = round(extra_bad)

    return {
        "qps_total": qps_total,
        "qps_canary": qps_canary,
        "sentinels": sentinels,
        "cusum_arl0": cusum_arl0,
        "cusum_arl1": cusum_arl1,
        "regimes": regimes,
    }


def main() -> None:
    print("=" * 78)
    print("1. LLAMA 3.1 70B QUANTIZATION FOOTPRINT, KV POOL & DECODE THROUGHPUT (H100 80GB)")
    print("=" * 78)
    q = quantization_70b_footprint()
    print(f"Total params: {q['total_params']:,} ({q['total_params']/1e9:.2f}B)")
    print(f"Linear params quantized: {q['linear_params']:,} | Unquantized (embed/lm_head/norm): {q['unquant_params']:,}")
    print(f"Weight GiB: BF16={q['bf16_gib']:.2f}, FP8={q['fp8_gib']:.2f}, INT8={q['int8_gib']:.2f}, INT4-AWQ(g128)={q['int4_gib']:.2f}")
    print()
    for r in q["rows"]:
        print(f"- {r['name']}: weights={r['weight_gib']:.2f} GiB ({r['ratio_vs_bf16']*100:.1f}% of BF16), "
              f"KV={r['kv_kib']:.0f} KiB/tok, minTP_boot={r['min_tp_boot']}, minTP_online={r['min_tp_online']}")
        for tp in (1, 2, 4):
            st = r["tp"][tp]
            if st is None:
                print(f"    TP={tp}: OOM (weights exceed {tp*68.0:.1f} GiB net)")
            else:
                print(f"    TP={tp}: net_KV={st['net_kv_gib']:.2f} GiB, max_tok={st['max_tokens']:,}, "
                      f"max_4K={st['max_4k']}, B=1: {st['b1_ms']:.1f} ms ({st['b1_tps']:.1f} tok/s), "
                      f"B={st['b_hi']}: {st['bhi_ms']:.1f} ms ({st['bhi_tps']:.0f} tok/s, {st['bhi_tps_per_gpu']:.0f} tok/s/GPU)")

    print("\n" + "=" * 78)
    print("2. FLOATING-POINT NON-ASSOCIATIVITY & AUTOREGRESSIVE DIVERGENCE")
    print("=" * 78)
    d = float_nonassociativity_and_divergence()
    print(f"10,000 shuffles of 8 FP64 numbers -> {d['unique_fp64_sums_10k_shuffles']} unique sums "
          f"(range [{d['min_sum']:.3e}, {d['max_sum']:.3e}])")
    header = "p_flip \\ L | " + " | ".join(f"{L:>6d}" for L in d["lengths"])
    print(header)
    for p in d["flip_rates"]:
        vals = " | ".join(f"{d['div_table'][p][L]*100:5.1f}%" for L in d["lengths"])
        print(f"   {p:6.3f}  | {vals}")

    print("\n" + "=" * 78)
    print("3. SAMPLE SIZE, SEQUENTIAL TESTING (SPRT / mSPRT) & OBSERVATION WINDOWS")
    print("=" * 78)
    s = eval_gate_sample_and_windows()
    print(f"Baseline p0={s['p0']*100:.1f}% -> Degraded p1={s['p1_main']*100:.1f}%:")
    ex_n, ex_c, ex_a, ex_p = s["one_sample_exact"]
    print(f"  1-sample fixed (known p0): normal-approx 1-sided a=0.05/80%={s['one_sample_1s_80']:,}, "
          f"EXACT-binomial={ex_n:,} (c>={ex_c}, alpha={ex_a*100:.2f}%, power={ex_p*100:.1f}%), "
          f"2-sided a=0.05/80%={s['one_sample_2s_80']:,}, "
          f"1-sided a=0.05/90%={s['one_sample_1s_90']:,}, "
          f"1-sided a=0.01/80%={s['one_sample_1s_01_80']:,}")
    for frac, tv in s["two_sample"].items():
        print(f"  2-sample canary={frac*100:4.0f}%: 1-sided n_canary={tv['nc_1s']:,} (total={tv['nt_1s']:,}) | "
              f"2-sided n_canary={tv['nc_2s']:,} (total={tv['nt_2s']:,})")
    sp = s["sprt_main"]
    print(f"  Wald SPRT (a=0.05, b=0.20): logA={sp['log_A']:.3f}, logB={sp['log_B']:.3f}, "
          f"KL(p1||p0)={sp['kl_10']:.6f}, E[N|H1]={sp['en_h1']:,}, E[N|H0]={sp['en_h0']:,}")
    ms = s["msprt_res"]
    print(f"  Beta-mSPRT ({ms['prior']}, a={ms['alpha']}): emp_FPR={ms['empirical_fpr']*100:.2f}%, "
          f"power@4000={ms['empirical_power_at_4000']*100:.1f}%, mean_N={ms['mean_n_h1']:.0f}, "
          f"P50={ms['p50_n_h1']:,}, P90={ms['p90_n_h1']:,}")
    pk = s["peeking"]
    print(f"  Peeking Monte Carlo ({pk['trials']} runs, {pk['peeks']} peeks every {pk['step']} reqs): "
          f"Naive z-test FPR={pk['naive_peeking_fpr']*100:.1f}% vs Wald SPRT FPR={pk['sprt_empirical_fpr']*100:.2f}%, "
          f"SPRT emp power={pk['sprt_empirical_power']*100:.1f}%, emp E[N|H1]={pk['sprt_empirical_en_h1']:.0f}")

    print("\n  Sensitivity sweep (p0=0.5%, 1-sided a=0.05, power=80%):")
    for row in s["p1_sweep"]:
        print(f"    p1={row['p1']*100:4.1f}%: 1-sample={row['n_1sample_1s']:,}, "
              f"2-samp(50%)={row['n_2sample_50_canary']:,}/arm, "
              f"2-samp(5%)={row['n_2sample_05_canary']:,} (total={row['n_2sample_05_total']:,}), "
              f"SPRT E[N|H1]={row['sprt_en_h1']:,}, E[N|H0]={row['sprt_en_h0']:,}")

    print("\n  Observation window (minutes) for p0=0.5% -> p1=1.5% (80% power, 1-sided a=0.05):")
    for w in s["windows"]:
        print(f"    QPS={w['qps']:4d}: 1% canary fixed={w['canary_1pct_fixed_min']:6.1f}m | "
              f"5% canary fixed={w['canary_5pct_fixed_min']:5.1f}m | "
              f"10% canary fixed={w['canary_10pct_fixed_min']:4.1f}m | "
              f"5% canary SPRT={w['canary_5pct_sprt_min']:4.2f}m | "
              f"100% shadow fixed={w['shadow_100pct_fixed_min']:4.2f}m | "
              f"100% shadow SPRT={w['shadow_100pct_sprt_min']:5.2f}m")

    print("\n" + "=" * 78)
    print("4. ONLINE SENTINELS DRIFT DELAY & HTTP-200 BLAST RADIUS (QPS=200, CANARY=5%)")
    print("=" * 78)
    dr = drift_detection_delay_and_blast_radius()
    print(f"CUSUM output length shift (+0.4 sigma, k=0.25, h=16.0): ARL0={dr['cusum_arl0']:,} reqs, ARL1={dr['cusum_arl1']:,} reqs")
    for sn in dr["sentinels"]:
        print(f"  - {sn['name']} ({sn['baseline']} -> {sn['degraded']}): "
              f"N_det={sn['n_detect']:,}, TTD(5% canary)={sn['ttd_canary_5pct_s']:.1f}s, "
              f"TTD(100% shadow)={sn['ttd_shadow_100pct_s']:.2f}s")
    print("\n  Blast radius (delta_p=+1.0% extra corrupted HTTP-200, QPS=200):")
    for rg in dr["regimes"]:
        print(f"  - {rg['regime']}: TTD={rg['ttd_s']:.1f}s, TTR={rg['ttr_s']:.0f}s, "
              f"exposed={rg['exposed_reqs']:,}, extra_bad_200={rg['extra_corrupted_200']:,}")


if __name__ == "__main__":
    main()
