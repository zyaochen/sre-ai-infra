#!/usr/bin/env python3
"""Exact reproducible arithmetic for SRE-AI Chapter 06:
Stragglers, Thermal/PCIe Throttling, and Silent Data Corruption (SDC).

Standard library only. All numbers cited in book/06-stragglers-silent-corruption.md
and figures/06-stragglers-silent-corruption/*.json are printed by __main__.
"""

import math
from statistics import NormalDist


# ---------------------------------------------------------------------------
# 1. Synchronous Training Barrel Effect & Order-Statistic Jitter Amplification
# ---------------------------------------------------------------------------

def single_straggler_waste(
    n_gpus: int = 10_000,
    t_comp_s: float = 1.40,
    t_comm_s: float = 0.60,
    hours_per_day: float = 24.0,
):
    """Quantify cluster-wide waste caused by a single straggler GPU under BSP sync.

    Formula:
      T0 = t_comp_s + t_comm_s
      With slowdown fraction delta on step time: T_cluster = T0 * (1 + delta)
      Goodput retention eta = 1 / (1 + delta)
      Idle waste fraction w = delta / (1 + delta)
      Wasted GPU-hours/day = n_gpus * hours_per_day * w

    Also evaluates physical fault scenarios (illustrative parameters):
      - Thermal/DVFS freq drop by 25% (compute scales by 1/0.75 = 1.3333x)
      - Step-time slowdown by 20% and 25%
      - PCIe Gen5 x16 -> Gen3 x8 degradation (~8x bandwidth drop on 0.60s comm
        or partial 5x effective slowdown on comm segment -> 3.00s comm)
    """
    t0 = t_comp_s + t_comm_s
    scenarios = [
        ("单卡步时慢 5%", t0 * 1.05),
        ("单卡步时慢 10%", t0 * 1.10),
        ("单卡步时慢 20%（典型微慢卡）", t0 * 1.20),
        ("单卡频率降 25%（计算段 1.333x）", t_comp_s / 0.75 + t_comm_s),
        ("单卡步时慢 25%", t0 * 1.25),
        ("单卡步时慢 50%（严重热降频）", t0 * 1.50),
        ("单卡 PCIe Gen5x16->Gen3x8（通信段 6x）", t_comp_s + t_comm_s * 6.0),
    ]
    rows = []
    for label, t_slow in scenarios:
        delta = (t_slow - t0) / t0
        eta = t0 / t_slow
        waste_frac = (t_slow - t0) / t_slow
        equiv_idle_gpus = n_gpus * waste_frac
        wasted_gpu_h_day = n_gpus * hours_per_day * waste_frac
        rows.append({
            "label": label,
            "t_slow_s": t_slow,
            "delta_pct": delta * 100.0,
            "eta_pct": eta * 100.0,
            "waste_pct": waste_frac * 100.0,
            "equiv_idle_gpus": equiv_idle_gpus,
            "wasted_gpu_h_day": wasted_gpu_h_day,
        })
    return t0, rows


def order_stat_quantiles(
    n_list=(64, 512, 1_024, 4_096, 10_000, 16_384),
    mu_s: float = 2.00,
    cvs=(0.02, 0.05, 0.10),
    hours_per_day: float = 24.0,
):
    """Exact order-statistic P50 and P99 of M_N = max(T_1, ..., T_N) for i.i.d. GPUs.

    Formula:
      For i.i.d. continuous CDF F, P(M_N <= t) = F(t)^N = q  =>  t_q = F^{-1}(q^{1/N}).
      Normal:    T ~ N(mu, (cv * mu)^2)
      LogNormal: ln(T) ~ N(m, s^2) with s = sqrt(ln(1 + cv^2)), m = ln(mu) - s^2 / 2
                 (exact same mean mu and CV as Normal, heavy right tail).

    Also computes the combined case: 1 deterministic straggler (+25%, 2.50 s)
    alongside N - 1 i.i.d. LogNormal(CV=0.05) GPUs:
      P(max <= t) = 0 if t < 2.50 else F(t)^{N-1}.
    """
    std_norm = NormalDist(0.0, 1.0)
    results = []
    for cv in cvs:
        sigma_norm = cv * mu_s
        s_ln = math.sqrt(math.log(1.0 + cv * cv))
        m_ln = math.log(mu_s) - 0.5 * s_ln * s_ln
        for n in n_list:
            q50 = 0.50 ** (1.0 / n)
            q99 = 0.99 ** (1.0 / n)
            z50 = std_norm.inv_cdf(q50)
            z99 = std_norm.inv_cdf(q99)

            norm_p50 = mu_s + sigma_norm * z50
            norm_p99 = mu_s + sigma_norm * z99
            ln_p50 = math.exp(m_ln + s_ln * z50)
            ln_p99 = math.exp(m_ln + s_ln * z99)

            # Waste relative to single-GPU mean mu_s using P50 (median step time) and P99
            norm_p50_inf = (norm_p50 / mu_s - 1.0) * 100.0
            norm_p99_inf = (norm_p99 / mu_s - 1.0) * 100.0
            ln_p50_inf = (ln_p50 / mu_s - 1.0) * 100.0
            ln_p99_inf = (ln_p99 / mu_s - 1.0) * 100.0
            ln_p50_waste_gpuh = n * hours_per_day * (1.0 - mu_s / ln_p50)
            ln_p99_waste_gpuh = n * hours_per_day * (1.0 - mu_s / ln_p99)

            results.append({
                "cv": cv,
                "n": n,
                "norm_p50": norm_p50,
                "norm_p99": norm_p99,
                "norm_p50_inf": norm_p50_inf,
                "norm_p99_inf": norm_p99_inf,
                "ln_p50": ln_p50,
                "ln_p99": ln_p99,
                "ln_p50_inf": ln_p50_inf,
                "ln_p99_inf": ln_p99_inf,
                "ln_p50_waste_gpuh": ln_p50_waste_gpuh,
                "ln_p99_waste_gpuh": ln_p99_waste_gpuh,
            })

    # Combined: 1 deterministic +25% straggler (2.50s) + (N-1) LogNormal(CV=0.05)
    t_straggler = mu_s * 1.25
    cv = 0.05
    s_ln = math.sqrt(math.log(1.0 + cv * cv))
    m_ln = math.log(mu_s) - 0.5 * s_ln * s_ln
    combined = []
    for n in n_list:
        q50 = 0.50 ** (1.0 / (n - 1))
        q99 = 0.99 ** (1.0 / (n - 1))
        rest_p50 = math.exp(m_ln + s_ln * std_norm.inv_cdf(q50))
        rest_p99 = math.exp(m_ln + s_ln * std_norm.inv_cdf(q99))
        comb_p50 = max(t_straggler, rest_p50)
        comb_p99 = max(t_straggler, rest_p99)
        comb_waste_p50_gpuh = n * hours_per_day * (1.0 - mu_s / comb_p50)
        combined.append({
            "n": n,
            "rest_p50": rest_p50,
            "rest_p99": rest_p99,
            "comb_p50": comb_p50,
            "comb_p99": comb_p99,
            "comb_p50_inf": (comb_p50 / mu_s - 1.0) * 100.0,
            "comb_p99_inf": (comb_p99 / mu_s - 1.0) * 100.0,
            "comb_waste_p50_gpuh": comb_waste_p50_gpuh,
        })
    return results, combined


# ---------------------------------------------------------------------------
# 2. Pipeline Parallelism (1F1B) Single-Stage Straggler Bubble Propagation
# ---------------------------------------------------------------------------

def simulate_1f1b_pipeline(
    p_stages: int,
    m_microbatches: int,
    slow_stage: int,
    slowdown_delta: float,
    t_fwd: float = 10.0,
    t_bwd: float = 20.0,
):
    """Exact discrete-event 1F1B pipeline schedule simulation (Megatron-LM PTD-P).

    Reference: Narayanan et al., SC '21 (arXiv:2104.04473) 1F1B schedule:
      Stage s warms up with (P - 1 - s) forward passes (capped by M), then alternates
      1B-1F, then drains remaining backward passes.
      Dependencies:
        F(s, k) waits for stage s free AND F(s-1, k) finished (if s > 0).
        B(s, k) waits for stage s free AND B(s+1, k) finished (if s < P-1) AND F(s, k) finished.
      Stage s duration scales by (1 + slowdown_delta) if s == slow_stage else 1.0.
    """
    assert m_microbatches >= p_stages, "1F1B assumes M >= P"
    scale = [1.0 + slowdown_delta if s == slow_stage else 1.0 for s in range(p_stages)]
    fwd_dur = [t_fwd * scale[s] for s in range(p_stages)]
    bwd_dur = [t_bwd * scale[s] for s in range(p_stages)]

    # Build exact per-stage 1F1B operation queue: list of ("F"/"B", microbatch_idx)
    queues = []
    for s in range(p_stages):
        warmup = min(p_stages - 1 - s, m_microbatches)
        q = []
        f_idx = 0
        b_idx = 0
        for _ in range(warmup):
            q.append(("F", f_idx))
            f_idx += 1
        # 1F1B steady state
        while f_idx < m_microbatches:
            q.append(("F", f_idx))
            f_idx += 1
            q.append(("B", b_idx))
            b_idx += 1
        # Cooldown
        while b_idx < m_microbatches:
            q.append(("B", b_idx))
            b_idx += 1
        queues.append(q)

    # Topological execution (iterative dependency resolution)
    ptr = [0] * p_stages
    stage_free = [0.0] * p_stages
    busy_time = [0.0] * p_stages
    f_end = {}
    b_end = {}

    total_ops = 2 * p_stages * m_microbatches
    done = 0
    while done < total_ops:
        progressed = False
        # Pick ready op with earliest possible start time to ensure causal order
        candidates = []
        for s in range(p_stages):
            if ptr[s] >= len(queues[s]):
                continue
            op, k = queues[s][ptr[s]]
            if op == "F":
                if s == 0 or (s - 1, k) in f_end:
                    dep = 0.0 if s == 0 else f_end[(s - 1, k)]
                    start = max(stage_free[s], dep)
                    candidates.append((start, s, op, k))
            else:
                cond_f = (s, k) in f_end
                cond_b = (s == p_stages - 1) or ((s + 1, k) in b_end)
                if cond_f and cond_b:
                    dep = f_end[(s, k)]
                    if s < p_stages - 1:
                        dep = max(dep, b_end[(s + 1, k)])
                    start = max(stage_free[s], dep)
                    candidates.append((start, s, op, k))
        assert candidates, "Deadlock in 1F1B simulation"
        candidates.sort()
        start, s, op, k = candidates[0]
        dur = fwd_dur[s] if op == "F" else bwd_dur[s]
        end = start + dur
        stage_free[s] = end
        busy_time[s] += dur
        if op == "F":
            f_end[(s, k)] = end
        else:
            b_end[(s, k)] = end
        ptr[s] += 1
        done += 1
        progressed = True
        assert progressed

    makespan = max(stage_free)
    t0 = t_fwd + t_bwd
    healthy_makespan = (m_microbatches + p_stages - 1) * t0
    healthy_bubble_frac = (p_stages - 1) / (m_microbatches + p_stages - 1)
    # Effective bubble on healthy stages = 1 - (M * t0) / makespan
    healthy_stage_idle = [
        (makespan - busy_time[s]) / makespan
        for s in range(p_stages)
        if s != slow_stage
    ]
    avg_healthy_idle = sum(healthy_stage_idle) / len(healthy_stage_idle)
    # Cluster-wide effective idle fraction relative to ideal M*t0 compute per stage
    # (note slow stage is busy doing slow work, so useful compute rate = M*t0 / makespan)
    useful_work_frac = (m_microbatches * t0) / makespan
    total_non_useful_frac = 1.0 - useful_work_frac
    step_slowdown_pct = (makespan / healthy_makespan - 1.0) * 100.0
    extra_bubble_pp = (avg_healthy_idle - healthy_bubble_frac) * 100.0
    return {
        "P": p_stages,
        "M": m_microbatches,
        "slow_stage": slow_stage,
        "delta_pct": slowdown_delta * 100.0,
        "healthy_makespan_ms": healthy_makespan,
        "makespan_ms": makespan,
        "step_slowdown_pct": step_slowdown_pct,
        "healthy_bubble_pct": healthy_bubble_frac * 100.0,
        "avg_healthy_idle_pct": avg_healthy_idle * 100.0,
        "extra_bubble_pp": extra_bubble_pp,
        "useful_work_pct": useful_work_frac * 100.0,
        "non_useful_pct": total_non_useful_frac * 100.0,
    }


# ---------------------------------------------------------------------------
# 3. Straggler Localization Time & Cumulative Waste
# ---------------------------------------------------------------------------

def localization_waste(n_gpus: int = 10_000, slowdown_delta: float = 0.25):
    """Compare cumulative GPU-hours wasted across different detection & isolation latencies."""
    waste_frac = slowdown_delta / (1.0 + slowdown_delta)
    latencies = [
        ("在线步内离群自动摘除（NVRx/Mycroft，3 min）", 3.0 / 60.0),
        ("通信域交集 + 二分定位（14 min）", 14.0 / 60.0),
        ("告警人工介入 + 离线 nccl-tests（90 min）", 90.0 / 60.0),
        ("值班漏报跨班次排查（8 h）", 8.0),
        ("全天未察觉带病训练（24 h）", 24.0),
    ]
    rows = []
    for label, hrs in latencies:
        wasted = n_gpus * hrs * waste_frac
        rows.append({"label": label, "hours": hrs, "wasted_gpu_h": wasted})
    return rows


# ---------------------------------------------------------------------------
# 4. SDC Latent-Step Rollback Cost vs Periodic Online Lightweight Verification
# ---------------------------------------------------------------------------

def sdc_rollback_and_patrol(
    n_gpus: int = 16_384,
    t_step_s: float = 2.0,
    ckpt_interval_steps: int = 900,   # 30 min
    restart_min: float = 10.0,        # 10 min restart + reload
    sdc_per_day: float = 6.0 / 54.0,  # Llama 3 405B empirical: 6 SDCs in 54 days on 16,384 GPUs
):
    """Analyze SDC latent rollback loss and optimal periodic lightweight patrol interval.

    Reference rate: Meta Llama 3 405B (arXiv:2407.21783 Table 5): 6 GPU SDC
    interruptions in 54 days on 16,384 H100 GPUs => 0.1111 SDC/day (MTBF 9.0 days).

    Model:
      Passive waiting until Loss Spike after K latent steps:
        Expected wasted steps per SDC = K + C_ckpt / 2 + R_step
        (where R_step = restart_min * 60 / t_step_s = 300 steps).
      Periodic lightweight patrol every I steps costing c_chk step-equivalents
      (e.g., c_chk = 0.5 step = 1.0 s deterministic GEMM/checksum micro-probe;
      or c_chk = 1.0 step = 2.0 s), with detection probability p_d:
        Case 1 (Checkpoint-aligned pre-save gate + periodic patrol I):
          If caught by patrol, average latent steps = I / 2.
          If patrol runs before every checkpoint save (I <= C_ckpt and divides C_ckpt,
          or independent patrol with clean-ckpt guarantee when I < C_ckpt), expected
          rollback on patrol-caught SDC is I / 2 + R_step (no extra C_ckpt/2 stale ckpt loss
          when paired with pre-checkpoint verification; we also compute unaligned I/2 + C_ckpt/2 + R_step).
        Total fractional compute loss:
          L(I) = c_chk / I + lambda_step * [p_d * (I/2 + R_eff) + (1 - p_d) * (K + C_ckpt/2 + R_step)]
        Optimal interval by dL/dI = 0:
          I* = sqrt(2 * c_chk / (p_d * lambda_step))
        Break-even condition: periodic patrol beats passive waiting iff
          L(I*) < lambda_step * (K + C_ckpt/2 + R_step).
    """
    steps_per_day = 86_400.0 / t_step_s  # 43,200 steps/day
    lambda_step = sdc_per_day / steps_per_day
    r_step = (restart_min * 60.0) / t_step_s  # 300 steps
    gpu_h_per_step = (n_gpus * t_step_s) / 3600.0

    # Part A: Passive rollback cost across latent K steps
    k_list = [10, 50, 200, 500, 1_000, 2_000, 5_000]
    passive_rows = []
    for k in k_list:
        wasted_steps = k + ckpt_interval_steps / 2.0 + r_step
        wasted_min = (wasted_steps * t_step_s) / 60.0
        wasted_gpu_h = wasted_steps * gpu_h_per_step
        daily_loss_pct = lambda_step * wasted_steps * 100.0
        passive_rows.append({
            "K": k,
            "latent_min": (k * t_step_s) / 60.0,
            "wasted_steps": wasted_steps,
            "wasted_min": wasted_min,
            "wasted_gpu_h": wasted_gpu_h,
            "daily_loss_pct": daily_loss_pct,
        })

    # Part B: Optimal patrol interval I* across SDC rates & probe costs
    # Suppose probe costs c_chk = 0.5 step (1.0 s deterministic GEMM micro-benchmark),
    # detection probability p_d = 0.85, passive latent K = 2000 steps (66.7 min).
    c_chk = 0.5
    p_d = 0.85
    k_ref = 2_000
    rate_scenarios = [
        ("Llama 3 实测基准（0.111 次/天，9.0 天/次）", 6.0 / 54.0),
        ("老化机群中频（0.500 次/天，2.0 天/次）", 0.50),
        ("高发缺陷集群（1.000 次/天，1.0 天/次）", 1.00),
        ("严重毒卡批集群（3.000 次/天，8.0 h/次）", 3.00),
    ]
    patrol_rows = []
    for label, r_day in rate_scenarios:
        lam_s = r_day / steps_per_day
        i_star = math.sqrt(2.0 * c_chk / (p_d * lam_s))
        i_star_min = (i_star * t_step_s) / 60.0
        # Passive loss fraction
        passive_frac = lam_s * (k_ref + ckpt_interval_steps / 2.0 + r_step)
        # Patrol loss fraction at I* (aligned: clean-ckpt guarantee before save)
        patrol_tax = c_chk / i_star
        patrol_rollback_aligned = lam_s * (
            p_d * (i_star / 2.0 + ckpt_interval_steps / 2.0 + r_step)
            + (1.0 - p_d) * (k_ref + ckpt_interval_steps / 2.0 + r_step)
        )
        patrol_total_aligned = patrol_tax + patrol_rollback_aligned
        # Checkpoint-aligned pre-save patrol: run 1 probe right before every ckpt (every 900 steps)
        # Cost = 0.5 / 900 = 0.0556%. Caught at step 900 => must roll back to clean ckpt at step 0 (loses C_ckpt = 900 steps).
        pre_ckpt_tax = c_chk / ckpt_interval_steps
        pre_ckpt_rollback = lam_s * (
            p_d * (ckpt_interval_steps + r_step)
            + (1.0 - p_d) * (k_ref + ckpt_interval_steps / 2.0 + r_step)
        )
        pre_ckpt_total = pre_ckpt_tax + pre_ckpt_rollback

        patrol_rows.append({
            "label": label,
            "r_day": r_day,
            "i_star_steps": i_star,
            "i_star_min": i_star_min,
            "passive_pct": passive_frac * 100.0,
            "patrol_tax_pct": patrol_tax * 100.0,
            "patrol_total_pct": patrol_total_aligned * 100.0,
            "patrol_gpuh_day": patrol_total_aligned * n_gpus * 24.0,
            "pre_ckpt_total_pct": pre_ckpt_total * 100.0,
            "passive_gpuh_day": passive_frac * n_gpus * 24.0,
            "pre_ckpt_gpuh_day": pre_ckpt_total * n_gpus * 24.0,
        })

    # Part C: Strategy comparison at K = 2000, Llama 3 rate (0.111/d) vs High-risk (1.0/d)
    # Strategies:
    # 1) Passive (wait for Loss Spike at K=2000)
    # 2) Pre-checkpoint lightweight probe (every 900 steps, 1.0 s = 0.5 step, p_d=0.85)
    # 3) Frequent lightweight probe (every 100 steps = 3.33 min, 1.0 s = 0.5 step, p_d=0.85)
    # 4) Always-on ATTNChecker ABFT (7.0% overhead per Liang et al. arXiv:2410.11720, p_d=0.95 on extreme)
    # 5) Full dual-execution / redundant step check (100% overhead, p_d=0.99)
    strat_cmp = []
    for rate_name, r_day in [("Llama 3 基准 0.111/天", 6.0 / 54.0), ("高发集群 1.0/天", 1.0)]:
        lam_s = r_day / steps_per_day
        s1 = lam_s * (k_ref + ckpt_interval_steps / 2.0 + r_step)
        s2 = (c_chk / ckpt_interval_steps) + lam_s * (
            p_d * (ckpt_interval_steps + r_step)
            + (1.0 - p_d) * (k_ref + ckpt_interval_steps / 2.0 + r_step)
        )
        s3 = (c_chk / 100.0) + lam_s * (
            p_d * (50.0 + ckpt_interval_steps / 2.0 + r_step)
            + (1.0 - p_d) * (k_ref + ckpt_interval_steps / 2.0 + r_step)
        )
        # Always-on ABFT 7% tax, catches extreme immediately (recompute 1 step)
        s4 = 0.07 + lam_s * (0.95 * 1.0 + 0.05 * (k_ref + ckpt_interval_steps / 2.0 + r_step))
        # Always-on full dual-run 100% tax (50% effective throughput lost), immediate step recompute
        s5 = 0.50 + lam_s * (0.99 * 1.0 + 0.01 * (k_ref + ckpt_interval_steps / 2.0 + r_step))
        strat_cmp.append({
            "rate": rate_name,
            "passive_pct": s1 * 100.0,
            "pre_ckpt_pct": s2 * 100.0,
            "freq100_pct": s3 * 100.0,
            "abft7_pct": s4 * 100.0,
            "dual_pct": s5 * 100.0,
            "passive_gpuh": s1 * n_gpus * 24.0,
            "pre_ckpt_gpuh": s2 * n_gpus * 24.0,
            "freq100_gpuh": s3 * n_gpus * 24.0,
            "abft7_gpuh": s4 * n_gpus * 24.0,
        })

    # Part D: Sweep patrol interval I (steps) for Figure 08 curve at 0.5/day & 1.0/day
    sweep_I = [50, 100, 200, 300, 450, 600, 900, 1_200, 1_800, 3_600]
    sweep_rows = []
    for i_val in sweep_I:
        rec = {"I": i_val, "I_min": (i_val * t_step_s) / 60.0}
        for tag, r_day in [("r011", 6.0 / 54.0), ("r050", 0.50), ("r100", 1.00)]:
            lam_s = r_day / steps_per_day
            tax = c_chk / i_val
            rb = lam_s * (
                p_d * (i_val / 2.0 + ckpt_interval_steps / 2.0 + r_step)
                + (1.0 - p_d) * (k_ref + ckpt_interval_steps / 2.0 + r_step)
            )
            rec[tag] = (tax + rb) * 100.0
        sweep_rows.append(rec)

    return {
        "steps_per_day": steps_per_day,
        "gpu_h_per_step": gpu_h_per_step,
        "r_step": r_step,
        "passive_rows": passive_rows,
        "patrol_rows": patrol_rows,
        "strat_cmp": strat_cmp,
        "sweep_rows": sweep_rows,
    }


if __name__ == "__main__":
    print("=== 1A. Single Straggler Barrel Effect (10,000 GPUs, T0=2.00s) ===")
    t0, rows = single_straggler_waste()
    for r in rows:
        print(
            f"{r['label']:<36} T={r['t_slow_s']:.3f}s (+{r['delta_pct']:5.2f}%) "
            f"eta={r['eta_pct']:5.2f}% waste={r['waste_pct']:5.2f}% "
            f"idle_GPUs={r['equiv_idle_gpus']:7.1f} waste_GPUh/d={r['wasted_gpu_h_day']:9.1f}"
        )

    print("\n=== 1B. Order-Statistic Jitter Inflation (mu=2.00s) ===")
    res, comb = order_stat_quantiles()
    for r in res:
        print(
            f"CV={r['cv']:.2f} N={r['n']:5d} | "
            f"Norm P50={r['norm_p50']:.3f}s (+{r['norm_p50_inf']:5.2f}%) P99={r['norm_p99']:.3f}s (+{r['norm_p99_inf']:5.2f}%) | "
            f"LogN P50={r['ln_p50']:.3f}s (+{r['ln_p50_inf']:5.2f}%) P99={r['ln_p99']:.3f}s (+{r['ln_p99_inf']:5.2f}%) "
            f"LogN_P50_waste={r['ln_p50_waste_gpuh']:8.1f} GPUh/d"
        )

    print("\n=== 1C. Combined: 1x +25% Straggler (2.50s) + (N-1) LogNormal(CV=0.05) ===")
    for c in comb:
        print(
            f"N={c['n']:5d} | Rest P50={c['rest_p50']:.3f}s P99={c['rest_p99']:.3f}s | "
            f"Comb P50={c['comb_p50']:.3f}s (+{c['comb_p50_inf']:5.2f}%) "
            f"P99={c['comb_p99']:.3f}s (+{c['comb_p99_inf']:5.2f}%) waste={c['comb_waste_p50_gpuh']:8.1f} GPUh/d"
        )

    print("\n=== 2. Pipeline Parallelism (1F1B) Single-Stage Straggler Bubble Propagation ===")
    for p, m in [(8, 16), (8, 32), (8, 64), (8, 128), (16, 32), (16, 64)]:
        for delta in [0.0, 0.20, 0.25, 0.50]:
            s = simulate_1f1b_pipeline(p, m, slow_stage=p // 2, slowdown_delta=delta)
            print(
                f"P={p:2d} M={m:3d} delta={s['delta_pct']:4.0f}% | "
                f"T={s['makespan_ms']:7.1f}ms (base {s['healthy_makespan_ms']:6.1f}ms, +{s['step_slowdown_pct']:5.2f}%) | "
                f"base_bub={s['healthy_bubble_pct']:5.2f}% -> healthy_idle={s['avg_healthy_idle_pct']:5.2f}% "
                f"(+{s['extra_bubble_pp']:5.2f}pp) useful={s['useful_work_pct']:5.2f}%"
            )

    print("\n=== 2B. Stage Position Sensitivity (P=8, M=32, delta=25%) ===")
    for pos in [0, 3, 7]:
        s = simulate_1f1b_pipeline(8, 32, slow_stage=pos, slowdown_delta=0.25)
        print(
            f"slow_stage={pos} | T={s['makespan_ms']:.1f}ms (+{s['step_slowdown_pct']:.2f}%) "
            f"healthy_idle={s['avg_healthy_idle_pct']:.2f}% useful={s['useful_work_pct']:.2f}%"
        )

    print("\n=== 3. Localization Latency vs Cumulative Waste (10,000 GPUs, +25% straggler) ===")
    for r in localization_waste():
        print(f"{r['label']:<44} {r['hours']:6.2f} h -> {r['wasted_gpu_h']:8.1f} GPU·h")

    print("\n=== 4. SDC Rollback Cost vs Periodic Online Lightweight Verification (16,384 GPUs) ===")
    sdc = sdc_rollback_and_patrol()
    print(f"steps/day={sdc['steps_per_day']:.0f}, GPUh/step={sdc['gpu_h_per_step']:.4f}, R_step={sdc['r_step']:.0f}")
    print("-- 4A. Passive Rollback across Latent K --")
    for r in sdc["passive_rows"]:
        print(
            f"K={r['K']:4d} ({r['latent_min']:5.1f}m) | wasted={r['wasted_steps']:6.0f} steps "
            f"({r['wasted_min']:5.1f}m, {r['wasted_gpu_h']:8.1f} GPUh) | daily_loss={r['daily_loss_pct']:.4f}%"
        )
    print("-- 4B. Optimal Patrol Interval I* (c_chk=0.5 step=1.0s, p_d=0.85, K_ref=2000) --")
    for r in sdc["patrol_rows"]:
        print(
            f"{r['label']:<38} I*={r['i_star_steps']:6.1f} steps ({r['i_star_min']:5.1f}m) | "
            f"passive={r['passive_pct']:.3f}% ({r['passive_gpuh_day']:6.1f} GPUh/d) | "
            f"I*_total={r['patrol_total_pct']:.3f}% | pre_ckpt(900)={r['pre_ckpt_total_pct']:.3f}% ({r['pre_ckpt_gpuh_day']:6.1f} GPUh/d)"
        )
    print("-- 4C. Strategy Comparison --")
    for r in sdc["strat_cmp"]:
        print(
            f"{r['rate']:<22} passive={r['passive_pct']:.3f}%({r['passive_gpuh']:.0f}h) "
            f"pre_ckpt={r['pre_ckpt_pct']:.3f}%({r['pre_ckpt_gpuh']:.0f}h) "
            f"freq100={r['freq100_pct']:.3f}%({r['freq100_gpuh']:.0f}h) "
            f"ABFT7%={r['abft7_pct']:.3f}%({r['abft7_gpuh']:.0f}h) dual={r['dual_pct']:.2f}%"
        )
    print("-- 4D. Patrol Interval Sweep --")
    for r in sdc["sweep_rows"]:
        print(
            f"I={r['I']:4d} ({r['I_min']:5.1f}m) | 0.111/d={r['r011']:.3f}% | 0.50/d={r['r050']:.3f}% | 1.00/d={r['r100']:.3f}%"
        )

