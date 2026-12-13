#!/usr/bin/env python3
"""AI-05 arithmetic: Distributed training fault-tolerance calculations.

Covers three core quantitative models plus NCCL timeout layering:
1. Job-level MTBI and 24-hour zero-interruption survival across GPU cluster scales
   (128 / 512 / 1,024 / 4,096 / 8,192 / 16,384 GPUs, 8 GPUs/node) under three
   published per-node failure-rate benchmarks (Meta RSC-2, Llama 3 405B, Meta RSC-1).
2. Spare pool sizing trade-off (0% / 2% / 5% / 10% spares) for an 8,192-GPU
   (1,024 active 8-GPU nodes) training job and a 16,384-GPU (2,048 active nodes)
   reference, quantifying spare-hit probability, expected replacement wait time,
   job ETTR, and net cluster Goodput ratio over total purchased GPUs.
3. Poison-node (intermittent Xid) repeat-restart waste arithmetic with vs. without
   pre-admission health checks (DCGM active diagnostics + NCCL all-reduce + Xid
   quarantine window) on a 1,024-GPU (128-node) training job.
"""

from __future__ import annotations

import math


def poisson_pmf(k: int, lam: float) -> float:
    """Exact Poisson PMF P(X = k) for rate lam."""
    if lam <= 0.0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))


def poisson_cdf(k: int, lam: float) -> float:
    """Cumulative Poisson probability P(X <= k)."""
    if k < 0:
        return 0.0
    return sum(poisson_pmf(i, lam) for i in range(k + 1))


def mtbi_vs_scale() -> None:
    """Example 1: Job-level MTBI, daily interruptions, and 24h survival vs. GPU scale.

    Sources:
    - Meta RSC-2 (arXiv:2410.21680): r_f = 2.34 failures per 1,000 node-days.
    - Meta Llama 3 405B (arXiv:2407.21783): 419 unexpected interruptions across
      2,048 8-GPU nodes over 54 days => r_f = 419 / (2048 * 54) * 1000 = 3.7887.
      Confirmed hardware subset: 324 interruptions => r_f = 2.9297.
    - Meta RSC-1 (arXiv:2410.21680): r_f = 6.50 failures per 1,000 node-days.

    Series-chain Poisson model (8 GPUs/node):
        Lambda(N) = N * (r_f / 1000) / 24   [failures / hour]
        MTBI(N)   = 1 / Lambda(N)           [hours]
        P_24h(N)  = exp(-24 / MTBI(N))
    """
    llama3_rf = 419 / (2048 * 54) * 1000.0
    llama3_hw_rf = 324 / (2048 * 54) * 1000.0
    benchmarks = [
        ("RSC-2 (轻载基准)", 2.34),
        ("Llama 3 405B (确认硬件)", llama3_hw_rf),
        ("Llama 3 405B (全量意外)", llama3_rf),
        ("RSC-1 (重载研究)", 6.50),
    ]
    scales = [128, 512, 1024, 4096, 8192, 16384]

    print("=== 1. MTBI & 24h Survival vs. GPU Scale (8 GPUs/node) ===")
    for label, rf in benchmarks:
        afr_events_per_yr = rf * 365.0 / 1000.0
        node_mttf_days = 1000.0 / rf
        print(
            f"\nBenchmark: {label} | r_f={rf:.3f}/1k-node-days | "
            f"annual={afr_events_per_yr:.3f} ev/node-yr | node MTTF={node_mttf_days:.1f} d"
        )
        print(f"{'GPUs':>7} {'Nodes':>6} {'MTBI(h)':>9} {'Int/day':>9} {'P(24h)':>9}")
        for gpus in scales:
            nodes = gpus // 8
            lam_day = nodes * rf / 1000.0
            mtbi_h = 24.0 / lam_day
            p_24h = math.exp(-lam_day)
            print(f"{gpus:7d} {nodes:6d} {mtbi_h:9.2f} {lam_day:9.2f} {p_24h*100:8.2f}%")

    # NCCL layered timeout math (NCCL docs + PyTorch docs)
    ib_single_s = 4.096e-6 * (2 ** 20)
    ib_total_s = ib_single_s * 7
    pt_default_s = 600.0
    hb_default_s = 480.0
    # Daily GPU-hours burned in detection wait on 16,384 GPUs at Llama 3 r_f
    int_per_day_16k = 2048 * llama3_rf / 1000.0
    burn_default_10m = int_per_day_16k * (pt_default_s / 3600.0) * 16384
    burn_fast_45s = int_per_day_16k * (45.0 / 3600.0) * 16384
    print("\n--- NCCL Timeout Layering & Detection Idle Burn (16,384 GPUs, Llama 3 r_f) ---")
    print(f"NCCL_IB_TIMEOUT=20 single={ib_single_s:.3f} s, x7 retries={ib_total_s:.2f} s")
    print(f"PyTorch default init_process_group timeout={pt_default_s:.0f} s, heartbeat={hb_default_s:.0f} s")
    print(f"16,384 GPUs int/day={int_per_day_16k:.2f}")
    print(f"Daily idle burn @ 600s detect={burn_default_10m:.1f} GPU-h/day")
    print(f"Daily idle burn @  45s detect={burn_fast_45s:.1f} GPU-h/day (saves {burn_default_10m - burn_fast_45s:.1f} GPU-h/day)")


def spare_pool_tradeoff() -> None:
    """Example 2: Spare pool ratio (0% / 2% / 5% / 10%) vs. wait time, ETTR, and Net Goodput.

    Model:
    - Active synchronous job uses N_active 8-GPU nodes (base: 1,024 nodes = 8,192 GPUs;
      also prints 2,048 nodes = 16,384 GPUs).
    - Per-node failure rate r_f = 3.7887 / 1,000 node-days (Llama 3 unexpected baseline).
    - Node hardware repair / RMA turnaround time T_rep = 7.0 days (also 14.0 days sensitivity).
    - Fixed overhead per interruption aside from spare wait:
      D = 2.0 min (fast watchdog + health detection) + R_ckpt = 8.0 min (reload + recompute)
      = 10.0 min; hot-spare swap & rendezvous adds t_hot = 3.0 min when a spare is available.
    - When a failure occurs while k other nodes are already in repair (Poisson M/M/inf steady
      state with mean mu = N_active * (r_f / 1000) * T_rep; active job stays pinned at N_active
      healthy nodes whenever k < S, and stalls waiting for repair completion when k >= S):
        * If k <= S - 1: a healthy spare is immediately available, wait = t_hot (3.0 min).
        * If k >= S: all S spares are exhausted; the job must wait for the earliest of the
          (k + 1) nodes currently in repair to return (exponential repair approximation:
          E[min wait | k] = T_rep / (k + 1), capped by a cold re-queue / degraded fallback
          if desired; here we compute exact M/M/inf residual wait T_rep / (k + 1) in minutes).
      Wait time per failure E[W_swap] = sum_{k=0}^{S-1} P(k)*t_hot + sum_{k=S}^{inf} P(k)*(t_hot + T_rep_min/(k+1)).
      Note: For S = 0 (no spares), every hardware failure requires waiting for either repair
      or cold scheduling replacement; we report exact repair-wait and also a 60-min cold-queue
      fallback scenario for contrast.
    - Job ETTR = MTBI / (MTBI + (D + R_ckpt + E[W_swap]) / 60).
    - Net Effective GPU-Hour Ratio (over purchased capacity N_active + S):
      Net_Eff = (N_active / (N_active + S)) * ETTR.
    """
    llama3_rf = 419 / (2048 * 54) * 1000.0
    d_plus_r_min = 10.0  # 2 min detection + 8 min checkpoint load & recompute
    t_hot_min = 3.0      # hot-spare swap & NCCL re-init

    print("\n=== 2. Spare Pool Ratio Trade-off (Llama 3 r_f=3.789/1k-node-days) ===")
    for n_active, t_rep_days in [(1024, 7.0), (1024, 14.0), (2048, 7.0)]:
        gpus_active = n_active * 8
        lam_day = n_active * llama3_rf / 1000.0
        mtbi_h = 24.0 / lam_day
        mu_rep = lam_day * t_rep_days
        t_rep_min = t_rep_days * 1440.0
        print(
            f"\nJob: {gpus_active} GPUs ({n_active} active nodes) | "
            f"T_rep={t_rep_days:.0f} d | MTBI={mtbi_h:.2f} h | mean_in_repair={mu_rep:.2f} nodes"
        )
        print(
            f"{'Ratio':>6} {'Spares':>6} {'P(hit)':>8} {'P(miss)':>8} "
            f"{'E[W](min)':>10} {'ETTR':>8} {'NetEff':>8} {'EffGPUh/d':>10}"
        )
        for ratio in [0.0, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10]:
            s = int(round(n_active * ratio))
            p_hit = min(1.0, poisson_cdf(s - 1, mu_rep)) if s > 0 else 0.0
            p_miss = max(0.0, 1.0 - p_hit)
            # Expected swap wait time in minutes
            e_wait = 0.0
            max_k = int(mu_rep + 10 * math.sqrt(mu_rep + 1) + 50)
            for k in range(max_k):
                pk = poisson_pmf(k, mu_rep)
                if k < s:
                    e_wait += pk * t_hot_min
                else:
                    e_wait += pk * (t_hot_min + t_rep_min / (k + 1))
            downtime_h = (d_plus_r_min + e_wait) / 60.0
            ettr = mtbi_h / (mtbi_h + downtime_h)
            net_eff = (n_active / (n_active + s)) * ettr
            eff_gpu_h_day = gpus_active * 24.0 * ettr
            print(
                f"{ratio*100:5.1f}% {s:6d} {p_hit*100:7.2f}% {p_miss*100:7.2f}% "
                f"{e_wait:10.2f} {ettr*100:7.2f}% {net_eff*100:7.2f}% {eff_gpu_h_day:10.0f}"
            )


def poison_node_precheck() -> None:
    """Example 3: Repeat-restart waste from a single intermittent-Xid poison node.

    Scenario (illustrative arithmetic grounded in Meta RSC lemon-node mechanism):
    - Training job size: 1,024 GPUs (128 x 8-GPU nodes).
    - One intermittent Xid poison node (e.g. Xid 79 / Xid 95 under sustained load)
      crashes after mean T_xid = 1.5 h of full-load training, then appears healthy
      after cold reboot / idle check.
    - Each crash costs:
      * Without fast watchdog tuning (legacy 10 min detect + 10 min rebuild/load + 5 min
        checkpoint rollback) => L_legacy = 25.0 min => 426.67 GPU-h wasted per crash.
      * With tuned control plane (2 min detect + 8 min rebuild/load + 5 min rollback)
        => L_tuned = 15.0 min => 256.00 GPU-h wasted per crash.
    - Without pre-admission health check & quarantine (e.g. node returned to pool of
      128 active + 4 spare = 132 nodes, re-selection prob p_re = 128 / 132 = 96.97%):
      Over M = 10 consecutive job restarts before manual intervention, expected crashes
      caused by the poison node and wasted GPU-hours.
    - With pre-admission health check (DCGM L2/L3 + NCCL all_reduce_perf + Xid history
      2-strike hard quarantine):
      * Pre-check catches the poison node BEFORE admission with probability d
        (evaluated at d = 0%, 50%, 80%, 90%, 95%).
      * If it slips past pre-check (prob 1 - d), it crashes once; post-crash epilogue
        runs DCGM L2 (10 min on 1 node = 1.33 GPU-h) with detection rate d_epi = d,
        and a 2-strike rule permanently quarantines any node failing 2 jobs within 24 h.
      * Thus max crashes from that poison node is capped at 2 (when 2-strike is active),
        with expected crashes E[C] = (1 - d) * (1 + (1 - d_epi)).
      * Pre-admission lightweight check cost (45 s on 128 nodes = 12.8 GPU-h per job
        start; or on 1 replacement node = 0.10 GPU-h).
    """
    gpus = 1024
    nodes = 128
    spares_small = 4
    p_reselect = nodes / (nodes + spares_small)
    t_xid_h = 1.5
    loss_legacy_min = 25.0
    loss_tuned_min = 15.0
    gpu_h_per_crash_legacy = gpus * (loss_legacy_min / 60.0)
    gpu_h_per_crash_tuned = gpus * (loss_tuned_min / 60.0)

    print("\n=== 3. Poison-Node Repeat-Restart Waste & Pre-Check ROI (1,024 GPUs / 128 Nodes) ===")
    print(f"Per-crash waste (25 min legacy): {gpu_h_per_crash_legacy:.2f} GPU-h")
    print(f"Per-crash waste (15 min tuned):  {gpu_h_per_crash_tuned:.2f} GPU-h")
    print(f"Small buffer re-selection prob (128/132): {p_reselect*100:.2f}%")

    print("\n--- 3A. No Pre-Check / No Quarantine: k Consecutive Poison Crashes (25 min/crash) ---")
    print(f"{'Crashes k':>10} {'Elapsed(h)':>11} {'Waste(GPU-h)':>13} {'Window ETTR':>12}")
    for k in [1, 2, 3, 5, 8, 10]:
        # Each cycle: 1.5h run (of which 5 min rolled back) + 20 min dead downtime
        # Effective training per cycle = 1.5h - 5/60 h; total cycle = 1.5h + 20/60 h
        # Equivalently: useful_min = 90 - 5 = 85 min, total_min = 90 + 20 = 110 min
        # Wait: let's keep consistent with L_legacy = 25 min waste out of (90 + 20) = 110 min wall time!
        # Let's verify: run for 90 min -> crash -> last 5 min lost (rollback) + 10 min detect + 10 min recover.
        # Wall time per cycle = 90 + 10 + 10 = 110 min; useful progress = 90 - 5 = 85 min; wasted = 25 min.
        wall_h = k * (110.0 / 60.0)
        useful_h = k * (85.0 / 60.0)
        waste_gpu_h = k * gpu_h_per_crash_legacy
        ettr = useful_h / wall_h
        print(f"{k:10d} {wall_h:11.2f} {waste_gpu_h:13.2f} {ettr*100:11.2f}%")

    # Also compare geometric expected crashes if only manual intervention after 10 restarts
    # vs. pre-check detection rate d with 2-strike hard quarantine
    print("\n--- 3B. Pre-Admission Check + Epilogue + 2-Strike Quarantine (vs. 8-crash unmanaged baseline) ---")
    baseline_crashes = 8
    baseline_waste = baseline_crashes * gpu_h_per_crash_legacy
    precheck_full_job_gpuh = gpus * (45.0 / 3600.0)  # 45s on all 1,024 GPUs
    epilogue_node_gpuh = 8 * (10.0 / 60.0)          # 10 min DCGM L2 on 1 node (8 GPUs)
    print(f"Unmanaged 8-crash baseline waste (25 min/crash): {baseline_waste:.2f} GPU-h")
    print(f"45s fleet pre-check cost (1,024 GPUs): {precheck_full_job_gpuh:.2f} GPU-h")
    print(f"10m single-node DCGM L2 epilogue cost (8 GPUs): {epilogue_node_gpuh:.2f} GPU-h")
    print(f"{'Catch d':>8} {'E[crashes]':>11} {'CrashWaste':>12} {'CheckCost':>10} {'TotalCost':>11} {'Saved':>11} {'ROI':>8}")
    for d in [0.0, 0.50, 0.80, 0.90, 0.95]:
        if d == 0.0:
            # 2-strike quarantine alone (no active pre-check, d=0): catches after 2 crashes
            e_crashes = 2.0
            check_cost = 0.0
        else:
            # Pre-check misses with (1-d) -> 1st crash -> epilogue misses with (1-d) -> 2nd crash -> 2-strike quarantine
            e_crashes = (1.0 - d) + (1.0 - d) * (1.0 - d)
            check_cost = precheck_full_job_gpuh + (1.0 - d) * epilogue_node_gpuh
        crash_waste = e_crashes * gpu_h_per_crash_legacy
        total_cost = crash_waste + check_cost
        saved = baseline_waste - total_cost
        roi = saved / check_cost if check_cost > 0 else float("inf")
        roi_str = f"{roi:7.1f}x" if math.isfinite(roi) else "    inf"
        print(
            f"{d*100:7.0f}% {e_crashes:11.3f} {crash_waste:12.2f} {check_cost:10.2f} "
            f"{total_cost:11.2f} {saved:11.2f} {roi_str}"
        )


if __name__ == "__main__":
    mtbi_vs_scale()
    spare_pool_tradeoff()
    poison_node_precheck()
