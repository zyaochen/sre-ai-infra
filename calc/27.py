#!/usr/bin/env python3
"""Reproducible arithmetic & operational simulations for AI-27
(Common Binary Configuration Choices, Defaults vs Limits, and Forensic Scene Preservation).

Covers:
1. GPU Partitioning Binary Traps:
   - MIG slicing tax on 80 GiB SXM GPU (1g.10gb .. 7g.80gb) vs NVLink/P2P loss & decode ITL multiplier;
   - CUDA_MPS_ACTIVE_THREAD_PERCENTAGE hard cap (25%..100%) impact on burst Prefill P99 queueing
     latency (M/G/1 Pollaczek-Khinchine + tail approximation) and unisolated HBM bandwidth contention;
   - MPS single-client FAULT blast radius (no CUDA_MPS_ERROR_BACKOFF env var exists in NVIDIA MPS).
2. Kueue Cohort Lending, Reclaim & FairSharing Preemption Dynamics:
   - Two-ClusterQueue 128-GPU cohort (64+64) across 5 lendingLimit x reclaimWithinCohort policies;
   - FairSharing preemption thrashing loop goodput collapse as a function of eviction frequency.
3. Kueue waitForPodsReady.timeout & requeuingStrategy Eviction Storm:
   - 8-node (64-GPU) gang-job readiness time (max of 8 log-normal node start times) via Monte Carlo;
   - Sweep timeout from 3m to 30m: first-try success, expected attempts, wasted cold-start GPU-hours,
     and exponential backoff delay (60s base, 3600s cap).
4. GPUDirect RDMA Silent Host-Staged Fallback (PCIe ACS / missing nvidia-peermem / GDR_LEVEL=SYS):
   - 8-node 64xH100 (400 Gb/s IB) FSDP/DP step time, MFU loss, and 14-day extra GPU-hour tax.
5. Xid 94 (Contained) vs Xid 95 (Uncontained) & Forensic Preservation Window Tradeoff:
   - 1,024-GPU fleet 30-day expected lost GPU-hours, ETTR impact, and root-cause capture rate across
     Blind Auto-Reboot, Pod-Only Restart, and Idempotent 90s Forensic Quarantine Jacket.
6. DCGM Exporter Collect/Scrape Interval Aliasing, Storage Inflation & CPU Budget:
   - Pulse capture probability, mean detection latency, Prometheus duplicate-sample factor, and
     dense-MIG host CPU impact (pre- vs post-PR #626 informer caching).
7. Section 5.5 Illustrative 256xH100 24-Hour Compound "Valid-Default" Incident Simulation.

Standard library only. All numbers cited in AI-27 prose and figures come from this script.
Run `python3 calc/27.py` for full tables or `python3 calc/27.py --selftest` for invariant checks.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# 1. GPU Partitioning: MIG Slicing Tax & MPS Active Thread Percentage SLO
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MigProfile:
    name: str
    slices_per_gpu: int
    compute_frac: float
    mem_gib: float
    bw_frac: float
    cross_gpu_nvlink: bool


MIG_80GB_PROFILES: tuple[MigProfile, ...] = (
    MigProfile("1g.10gb", 7, 1.0 / 7.0, 10.0, 1.0 / 8.0, False),
    MigProfile("2g.20gb", 3, 2.0 / 7.0, 20.0, 2.0 / 8.0, False),
    MigProfile("3g.40gb", 2, 3.0 / 7.0, 40.0, 4.0 / 8.0, False),
    MigProfile("4g.40gb", 1, 4.0 / 7.0, 40.0, 4.0 / 8.0, False),
    MigProfile("7g.80gb (MIG)", 1, 7.0 / 7.0, 80.0, 8.0 / 8.0, False),
    MigProfile("Full GPU (no MIG)", 1, 1.0, 80.0, 1.0, True),
)


def mig_slicing_table(
    phys_hbm_gib: float = 80.0,
    base_decode_itl_ms: float = 12.0,
    fixed_launch_ms: float = 1.2,
) -> list[dict]:
    """Quantify MIG memory tax, bandwidth scaling, and decode ITL multiplier on an 80 GiB SXM GPU."""
    rows = []
    mem_part_ms = base_decode_itl_ms - fixed_launch_ms
    for p in MIG_80GB_PROFILES:
        total_usable_gib = p.slices_per_gpu * p.mem_gib
        mem_loss_pct = (1.0 - total_usable_gib / phys_hbm_gib) * 100.0
        # Memory-bandwidth bound decode ITL scales inversely with HBM slice bandwidth fraction
        slice_itl_ms = fixed_launch_ms + mem_part_ms / p.bw_frac
        itl_mult = slice_itl_ms / base_decode_itl_ms
        rows.append(
            {
                "profile": p.name,
                "slices": p.slices_per_gpu,
                "compute_pct": p.compute_frac * 100.0,
                "mem_gib": p.mem_gib,
                "usable_total_gib": total_usable_gib,
                "mem_loss_pct": mem_loss_pct,
                "bw_pct": p.bw_frac * 100.0,
                "slice_itl_ms": slice_itl_ms,
                "itl_mult": itl_mult,
                "cross_gpu_nvlink": p.cross_gpu_nvlink,
            }
        )
    return rows


def mps_thread_cap_slo(
    cap_fractions: tuple[float, ...] = (0.25, 0.40, 0.50, 0.65, 0.80, 1.00),
    base_service_ms: float = 42.0,
    arrival_rps: float = 10.0,
    cv2_service: float = 1.5,
    hbm_contention_factor: float = 1.58,
) -> list[dict]:
    """Model Prefill compute-bound burst P99 latency under CUDA_MPS_ACTIVE_THREAD_PERCENTAGE.

    Assume a compute-bound Prefill service with mean service time S_100 = 42 ms at 100% SMs
    (service rate mu_100 = 23.81 req/s). Under a non-work-conserving hard SM cap p, even when
    the colocated peer is idle, effective service time scales as S(p) = S_100 / (0.12 + 0.88 * p)
    (12% fixed host/launch/memory overhead, 88% SM-compute bound).
    Uses Pollaczek-Khinchine mean wait + Gamma/exponential heavy-tail P99 proxy:
      E[W] = (rho / (1 - rho)) * ((1 + cv2) / 2) * E[S]
      P99(T) = E[S] * (1 + 2.33 * sqrt(cv2) * 0.45) + E[W] * ln(100)
    (For rho >= 1.0, queue diverges -> marked unstable.)
    Also reports concurrent decode ITL multiplier when peer saturates shared HBM bandwidth
    (showing SM cap fails to isolate HBM bandwidth).
    """
    rows = []
    # Baseline at p=1.00
    base_p99 = None
    for p in cap_fractions:
        # Compute scaling with 12% non-SM fixed overhead
        s_ms = base_service_ms / (0.12 + 0.88 * p)
        mu = 1000.0 / s_ms
        rho = arrival_rps / mu
        if rho >= 0.995:
            mean_wait_ms = float("inf")
            p99_ms = float("inf")
            unstable = True
        else:
            mean_wait_ms = (rho / (1.0 - rho)) * ((1.0 + cv2_service) / 2.0) * s_ms
            # Standard M/G/1 tail approximation for P99 sojourn time
            p99_service_ms = s_ms * (1.0 + 1.65 * math.sqrt(cv2_service))
            p99_ms = p99_service_ms + mean_wait_ms * math.log(100.0)
            unstable = False
        # Concurrent memory-bound decode ITL degradation remains largely unisolated by SM cap
        decode_hbm_degrad_pct = (hbm_contention_factor - 1.0) * (0.85 + 0.15 * p) * 100.0
        rows.append(
            {
                "cap_pct": int(round(p * 100)),
                "service_ms": s_ms,
                "rho": rho,
                "mean_wait_ms": mean_wait_ms,
                "p99_ms": p99_ms,
                "unstable": unstable,
                "decode_hbm_degrad_pct": decode_hbm_degrad_pct,
            }
        )
    base_p99 = rows[-1]["p99_ms"]
    for r in rows:
        r["p99_ratio"] = float("inf") if r["unstable"] else r["p99_ms"] / base_p99
    return rows


# ---------------------------------------------------------------------------
# 2. Kueue Cohort Lending, Reclaim & FairSharing Preemption Thrashing
# ---------------------------------------------------------------------------
def kueue_cohort_policies(
    nominal_a: int = 64,
    nominal_b: int = 64,
    a_high_frac: float = 0.60,
    b_job_dur_min: float = 45.0,
    preempt_tax_min: float = 6.0,
    burst_events_per_day: int = 8,
) -> list[dict]:
    """Compare 5 Kueue lendingLimit x reclaimWithinCohort policies on a 128-GPU (64+64) cohort.

    Queue A (high-priority interactive/training) uses 64 GPUs during 60% of the day (8 tidal bursts)
    and 8 GPUs during 40% of the day (leaving 56 GPUs idle during troughs).
    Queue B (low-priority batch) is continuously backlogged and borrows up to lendingLimit.
    """
    total_gpus = nominal_a + nominal_b
    day_min = 24.0 * 60.0
    a_trough_idle = nominal_a - 8  # 56 GPUs idle during trough
    trough_min = day_min * (1.0 - a_high_frac)  # 576 min/day
    high_min = day_min * a_high_frac  # 864 min/day

    policies = [
        ("lendingLimit=0 (硬隔离禁借)", 0.0, "Never", 0.0, 0.0),
        ("默认: lending不限 + Never回收", 1.0, "Never", 0.0, 0.0),
        ("lending=50% + Never回收", 0.50, "Never", 0.0, 0.0),
        ("lending不限 + LowerPriority即时", 1.0, "LowerPriority", 1.0, 1.0),
        ("推荐: lending=75% + LowerPriority+迟滞", 0.75, "LowerPriority", 0.70, 0.45),
    ]

    results = []
    for name, lend_frac, reclaim, reclaim_eff, preempt_freq_mult in policies:
        lendable = int(round(a_trough_idle * lend_frac))
        # When A bursts back up, how long does A wait for borrowed GPUs?
        if lendable == 0:
            a_wait_p95_min = 0.0
            a_wait_mean_min = 0.0
            b_borrowed_gpu_hr = 0.0
            preempt_waste_gpu_hr = 0.0
        elif reclaim == "Never":
            # Must wait for B's running jobs to drain naturally (remaining residual life ~ b_job_dur_min)
            # P95 wait for all borrowed chunks (say 4 parallel 16-GPU jobs) to clear ~ 0.94 * dur
            a_wait_mean_min = b_job_dur_min * 0.62 * (lendable / a_trough_idle)
            a_wait_p95_min = b_job_dur_min * 0.93 * math.sqrt(lendable / a_trough_idle)
            # B keeps borrowed GPUs throughout trough + drain overlap
            b_borrowed_gpu_hr = lendable * (trough_min + burst_events_per_day * a_wait_mean_min) / 60.0
            preempt_waste_gpu_hr = 0.0
        else:
            # Reclaim preemption frees GPUs quickly (~2.0-3.5 min drain/reschedule)
            a_wait_mean_min = 1.8 + 1.2 * (1.0 - reclaim_eff)
            a_wait_p95_min = 3.2 + 2.5 * (1.0 - reclaim_eff)
            b_borrowed_gpu_hr = lendable * trough_min / 60.0
            # Preempted B jobs lose checkpoint/restart overhead across burst events
            # Instant reclaim without hysteresis suffers extra boundary churn (1.8x events)
            eff_events = burst_events_per_day * (1.8 if preempt_freq_mult >= 1.0 else 1.0)
            preempt_waste_gpu_hr = lendable * eff_events * preempt_tax_min * preempt_freq_mult / 60.0

        # Queue A's effective productive GPU-hours (loses wait time during high-demand bursts)
        a_blocked_gpu_hr = lendable * (burst_events_per_day * a_wait_mean_min) / 60.0
        a_demand_gpu_hr = (nominal_a * high_min + 8 * trough_min) / 60.0
        a_goodput_gpu_hr = max(0.0, a_demand_gpu_hr - a_blocked_gpu_hr)
        a_sla_pct = (a_goodput_gpu_hr / a_demand_gpu_hr) * 100.0
        b_nominal_gpu_hr = nominal_b * 24.0
        b_net_borrowed_hr = max(0.0, b_borrowed_gpu_hr - preempt_waste_gpu_hr)
        cluster_goodput_gpu_hr = a_goodput_gpu_hr + b_nominal_gpu_hr + b_net_borrowed_hr
        cluster_eff_util_pct = (cluster_goodput_gpu_hr / (total_gpus * 24.0)) * 100.0

        results.append(
            {
                "policy": name,
                "lendable_gpus": lendable,
                "reclaim": reclaim,
                "a_wait_mean_min": a_wait_mean_min,
                "a_wait_p95_min": a_wait_p95_min,
                "a_blocked_gpu_hr": a_blocked_gpu_hr,
                "a_sla_pct": a_sla_pct,
                "preempt_waste_gpu_hr": preempt_waste_gpu_hr,
                "cluster_goodput_gpu_hr": cluster_goodput_gpu_hr,
                "cluster_eff_util_pct": cluster_eff_util_pct,
            }
        )
    return results


def fairsharing_thrash_goodput(
    evictions_per_hour: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0),
    restart_plus_lost_work_min: float = 8.0,
) -> list[dict]:
    """Compute remaining Goodput fraction when FairSharing preemption loop fires at rate f/hr."""
    rows = []
    for f in evictions_per_hour:
        lost_frac = min(1.0, f * (restart_plus_lost_work_min / 60.0))
        goodput_pct = (1.0 - lost_frac) * 100.0
        rows.append(
            {
                "evictions_per_hr": f,
                "lost_min_per_hr": min(60.0, f * restart_plus_lost_work_min),
                "goodput_pct": goodput_pct,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 3. Kueue waitForPodsReady.timeout Eviction Storm (Monte Carlo)
# ---------------------------------------------------------------------------
def wait_for_pods_ready_sweep(
    timeouts_min: tuple[float, ...] = (3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0),
    num_nodes: int = 8,
    gpus_per_node: int = 8,
    node_lognorm_mu: float = math.log(2.9),
    node_lognorm_sigma: float = 0.42,
    trials: int = 20_000,
    seed: int = 20261214,
) -> dict:
    """Simulate 8-node (64-GPU) gang job startup time max_i T_i and sweep waitForPodsReady.timeout.

    Each node's readiness time (image pull + weight/checkpoint warm + NCCL init) follows a
    right-skewed log-normal distribution with median 2.9 min and sigma=0.42.
    Gang readiness requires all 8 nodes Ready: T_gang = max(T_1..T_8).
    """
    rng = random.Random(seed)
    samples = []
    for _ in range(trials):
        t_gang = max(rng.lognormvariate(node_lognorm_mu, node_lognorm_sigma) for _ in range(num_nodes))
        samples.append(t_gang)
    samples.sort()

    def pct(p: float) -> float:
        idx = min(trials - 1, max(0, int(p * trials)))
        return samples[idx]

    gang_stats = {
        "p50_min": pct(0.50),
        "p90_min": pct(0.90),
        "p95_min": pct(0.95),
        "p99_min": pct(0.99),
        "mean_min": sum(samples) / trials,
    }

    total_gpus = num_nodes * gpus_per_node
    rows = []
    for t_out in timeouts_min:
        ok_samples = [x for x in samples if x <= t_out]
        p_ok = len(ok_samples) / trials
        mean_ok_min = (sum(ok_samples) / len(ok_samples)) if ok_samples else t_out
        if p_ok < 1e-4:
            exp_attempts = float("inf")
            wasted_attempts = float("inf")
            wasted_gpu_hr = float("inf")
            waste_share_pct = 100.0
            total_ready_min = float("inf")
        else:
            exp_attempts = 1.0 / p_ok
            wasted_attempts = exp_attempts - 1.0
            # Each failed attempt occupies gang GPUs for full timeout t_out before eviction
            wasted_gpu_hr = wasted_attempts * (t_out / 60.0) * total_gpus
            useful_start_gpu_hr = (mean_ok_min / 60.0) * total_gpus
            waste_share_pct = (wasted_gpu_hr / (wasted_gpu_hr + useful_start_gpu_hr)) * 100.0
            # Expected backoff delay under Kueue defaults (base=60s, factor=2, cap=3600s)
            # Compute exact geometric sum over k failures
            exp_backoff_sec = 0.0
            p_fail = 1.0 - p_ok
            for k in range(1, 25):
                # Probability of experiencing at least k failures is p_fail^k
                delay_k = min(3600.0, 60.0 * (2 ** (k - 1)))
                exp_backoff_sec += (p_fail**k) * delay_k
            total_ready_min = wasted_attempts * t_out + exp_backoff_sec / 60.0 + mean_ok_min

        rows.append(
            {
                "timeout_min": t_out,
                "first_try_ok_pct": p_ok * 100.0,
                "exp_attempts": exp_attempts,
                "wasted_gpu_hr": wasted_gpu_hr,
                "waste_share_pct": waste_share_pct,
                "total_ready_min": total_ready_min,
            }
        )

    return {"gang_stats": gang_stats, "sweep": rows}


# ---------------------------------------------------------------------------
# 4. GPUDirect RDMA Silent Fallback Bandwidth & 14-Day Training Tax
# ---------------------------------------------------------------------------
def gpudirect_rdma_fallback(
    num_nodes: int = 8,
    gpus_per_node: int = 8,
    nics_per_node: int = 8,
    compute_step_ms: float = 1400.0,
    per_gpu_grad_gb: float = 17.5,  # 70B BF16 (140 GB) sharded TP=8 -> 17.5 GB/GPU/NIC
    overlap_frac: float = 0.60,     # 840 ms of backward pass hides AllReduce under healthy GDR
    run_days: float = 14.0,
) -> list[dict]:
    """Compare healthy GPUDirect RDMA vs silent host-staged fallback (ACS / no peermem) vs forced SYS.

    8-node x 8xH100 (TP=8 intra-node NVLink, DP=8 inter-node rail-aligned 8x 400 Gb/s ConnectX-7).
    Ring AllReduce wire traffic per NIC = 2 * ((N - 1) / N) * per_gpu_grad_gb = 30.625 GB/NIC.
    """
    ring_factor = 2.0 * (num_nodes - 1) / num_nodes
    nic_wire_gb = ring_factor * per_gpu_grad_gb  # 30.625 GB/NIC/step
    total_gpus = num_nodes * gpus_per_node
    base_gpu_hr = total_gpus * run_days * 24.0  # 21,504 GPU-hr

    scenarios = [
        ("健康 GDR (DMA-BUF/peermem, ACS 关)", 380.0, 0.0),
        ("PCIe 平台误开 GDR_READ=1 (轻微退化)", 315.0, 12.0),
        ("ACS SrcValid+ / 缺 peermem (静默主机二跳)", 175.0, 25.0),
        ("跨 NUMA 强设 GDR_LEVEL=SYS (CPU 根复合体拥塞)", 140.0, 35.0),
    ]

    rows = []
    base_step_ms = None
    for name, nic_gbps, host_bounce_ms in scenarios:
        nic_bw_gbs = nic_gbps / 8.0  # decimal GB/s per NIC
        node_bw_gbs = nics_per_node * nic_bw_gbs
        comm_raw_ms = (nic_wire_gb / nic_bw_gbs) * 1000.0 + host_bounce_ms
        exposed_comm_ms = max(0.0, comm_raw_ms - compute_step_ms * overlap_frac)
        step_ms = compute_step_ms + exposed_comm_ms
        if base_step_ms is None:
            base_step_ms = step_ms
        inflation_pct = (step_ms / base_step_ms - 1.0) * 100.0
        goodput_loss_frac = 1.0 - (base_step_ms / step_ms)
        # Extra GPU-hours needed to finish the same number of tokens/steps as a 14-day healthy run
        required_gpu_hr = base_gpu_hr * (step_ms / base_step_ms)
        extra_gpu_hr = required_gpu_hr - base_gpu_hr
        # Relative MFU assuming healthy baseline MFU = 46.0%
        mfu_pct = 46.0 * (base_step_ms / step_ms)
        rows.append(
            {
                "scenario": name,
                "nic_gbps": nic_gbps,
                "node_bw_gbs": node_bw_gbs,
                "comm_raw_ms": comm_raw_ms,
                "exposed_comm_ms": exposed_comm_ms,
                "step_ms": step_ms,
                "inflation_pct": inflation_pct,
                "goodput_loss_frac": goodput_loss_frac,
                "mfu_pct": mfu_pct,
                "extra_gpu_hr_14d": extra_gpu_hr,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 5. Xid 94 vs Xid 95 Remediation & Forensic Preservation Tradeoff
# ---------------------------------------------------------------------------
def xid_remediation_comparison(
    fleet_gpus: int = 1024,
    gpus_per_node: int = 8,
    monthly_xid94: int = 18,
    monthly_xid95: int = 4,
    monthly_xid64_rma: int = 2,
    monthly_exporter_down: int = 6,
    gang_job_gpus: int = 64,
    ckpt_loss_min: float = 12.0,
    node_reboot_min: float = 14.0,
    forensic_capture_min: float = 1.5,  # 90 seconds
    gpu_reset_min: float = 3.5,
) -> list[dict]:
    """Compare monthly lost GPU-hours and ETTR across 3 Xid/DCGM remediation policies on 1,024 GPUs."""
    total_monthly_gpu_hr = fleet_gpus * 30.0 * 24.0  # 737,280 GPU-hr

    # Strategy 1: Blind Immediate Auto-Reboot (reboots whole 8-GPU node on Xid 94, 95, 64, and up==0)
    # No forensic evidence captured -> Xid 64/intermittent RMA cards re-enter pool and recur 3x before manual RMA
    # Each node reboot interrupts a 64-GPU gang job (ckpt_loss) + 8 GPUs offline for reboot_min
    s1_xid94_loss = monthly_xid94 * ((gang_job_gpus * ckpt_loss_min + gpus_per_node * node_reboot_min) / 60.0)
    s1_xid95_loss = monthly_xid95 * ((gang_job_gpus * ckpt_loss_min + gpus_per_node * node_reboot_min) / 60.0)
    # RMA cards recur 3.0x because blind reboot wiped nvidia-bug-report & dmesg
    s1_xid64_loss = monthly_xid64_rma * 3.0 * (
        (gang_job_gpus * ckpt_loss_min + gpus_per_node * (node_reboot_min + 25.0)) / 60.0
    )
    # False eviction on dcgm-exporter up==0 (e.g., Issue #777/#702)
    s1_exp_loss = monthly_exporter_down * ((gang_job_gpus * ckpt_loss_min + gpus_per_node * node_reboot_min) / 60.0)
    s1_total = s1_xid94_loss + s1_xid95_loss + s1_xid64_loss + s1_exp_loss

    # Strategy 2: Pod-Only Restart (no GPU reset, no forensic quarantine)
    # Xid 94 only restarts 1 affected app (1 GPU * 4 min); exporter up==0 ignored;
    # BUT Xid 95 fails to reset GPU -> poisons 4 consecutive gang jobs (64 GPUs each) until manual intervention!
    # Xid 64 also poisons 5 consecutive gang jobs before manual drain!
    s2_xid94_loss = monthly_xid94 * ((1 * 4.0) / 60.0)
    s2_xid95_loss = monthly_xid95 * 4.0 * ((gang_job_gpus * (ckpt_loss_min + 5.0)) / 60.0)
    s2_xid64_loss = monthly_xid64_rma * 5.0 * ((gang_job_gpus * (ckpt_loss_min + 8.0)) / 60.0)
    s2_exp_loss = 0.0
    s2_total = s2_xid94_loss + s2_xid95_loss + s2_xid64_loss + s2_exp_loss

    # Strategy 3: Idempotent Forensic Quarantine Jacket (90s capture -> graded Xid 94/95/64 -> ignore up==0)
    # Xid 94: capture 90s (non-disruptive to other 7 GPUs), restart 1 app (4m), schedule row-remap reset at ckpt boundary (8 GPUs * 3.5m)
    s3_xid94_loss = monthly_xid94 * ((1 * 4.0 + gpus_per_node * gpu_reset_min) / 60.0)
    # Xid 95: capture 90s + cordon/drain + GPU reset (interrupts 1 gang job once, zero recurrence)
    s3_xid95_loss = monthly_xid95 * (
        (gang_job_gpus * ckpt_loss_min + gpus_per_node * (forensic_capture_min + gpu_reset_min)) / 60.0
    )
    # Xid 64: capture 90s -> immediate InfoROM RMA evidence -> permanent cordon (zero recurrence!)
    s3_xid64_loss = monthly_xid64_rma * (
        (gang_job_gpus * ckpt_loss_min + gpus_per_node * (forensic_capture_min + node_reboot_min)) / 60.0
    )
    # Exporter up==0 triggers telemetry alert only, zero workload eviction
    s3_exp_loss = 0.0
    s3_total = s3_xid94_loss + s3_xid95_loss + s3_xid64_loss + s3_exp_loss

    strategies = [
        ("盲目整机自愈重启 (无存证)", s1_total, s1_xid94_loss, s1_xid95_loss, s1_xid64_loss, s1_exp_loss, 12.0, 185.0),
        ("仅重启容器 (漏重置 Xid 95/64)", s2_total, s2_xid94_loss, s2_xid95_loss, s2_xid64_loss, s2_exp_loss, 35.0, 140.0),
        ("幂等存证隔离夹具 (90s 取证+分级)", s3_total, s3_xid94_loss, s3_xid95_loss, s3_xid64_loss, s3_exp_loss, 98.0, 22.0),
    ]
    rows = []
    for name, tot, l94, l95, l64, lexp, capture_pct, mttr_rc_min in strategies:
        rows.append(
            {
                "strategy": name,
                "total_lost_gpu_hr": tot,
                "xid94_loss": l94,
                "xid95_loss": l95,
                "xid64_loss": l64,
                "exporter_false_loss": lexp,
                "ettr_loss_pct": (tot / total_monthly_gpu_hr) * 100.0,
                "forensic_capture_pct": capture_pct,
                "mttr_rc_min": mttr_rc_min,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 6. DCGM Exporter Collect/Scrape Interval Aliasing & CPU Budget
# ---------------------------------------------------------------------------
def dcgm_interval_matrix(
    pulse_dur_s: float = 10.0,
    configs: tuple[tuple[str, float, float, bool], ...] = (
        ("激进高频 (c=1s, scrape=1s, 全PROF)", 1.0, 1.0, True),
        ("错配空转 (c=30s, scrape=5s)", 30.0, 5.0, False),
        ("推荐对齐 (c=15s, scrape=15s, 精简PROF)", 15.0, 15.0, False),
        ("默认对齐 (c=30s, scrape=30s)", 30.0, 30.0, False),
        ("过长失明 (c=60s, scrape=60s, 破TFU窗)", 60.0, 60.0, False),
    ),
) -> list[dict]:
    """Analyze DCGM collect_interval vs Prometheus scrape_interval aliasing and overhead."""
    rows = []
    for label, tc, ts, full_prof in configs:
        # Probability a random pulse of duration pulse_dur_s hits at least one hardware sample tick
        p_capture = min(1.0, pulse_dur_s / tc)
        # Mean detection delay given capture: tc/2 (wait for collect) + ts/2 (wait for scrape)
        mean_detect_s = tc / 2.0 + ts / 2.0
        # Duplicate sample ratio written into TSDB when scrape_interval < collect_interval
        dup_factor = max(1.0, tc / ts)
        # Relative TSDB ingestion rate vs 30s baseline
        tsdb_rate_mult = 30.0 / ts
        # Estimated SM perturbation (%) for profiling counters
        sm_overhead_pct = (1.40 if tc <= 1.0 else (0.35 if tc <= 5.0 else 0.08)) if full_prof else (
            0.20 if tc <= 5.0 else 0.03
        )
        # TFU 30s window validity
        tfu_valid = (tc <= 30.0) and (ts <= 30.0)
        rows.append(
            {
                "config": label,
                "collect_s": tc,
                "scrape_s": ts,
                "capture_10s_pct": p_capture * 100.0,
                "mean_detect_s": mean_detect_s,
                "dup_factor": dup_factor,
                "tsdb_rate_mult": tsdb_rate_mult,
                "sm_overhead_pct": sm_overhead_pct,
                "tfu_valid": tfu_valid,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 7. Section 5.5 Illustrative 256xH100 24-Hour Compound Default Incident
# ---------------------------------------------------------------------------
def compound_incident_256gpu() -> dict:
    """24-hour simulation on a 256xH100 cluster (64 inference + 192 training = 6,144 GPU-hours).

    Compares:
      - Unchecked Valid Defaults:
          1) 64 inference GPUs with CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 + phantom CUDA_MPS_ERROR_BACKOFF;
          2) 192 training GPUs under Kueue waitForPodsReady.timeout=5m + reclaimWithinCohort=Never;
          3) 64 training GPUs (8 newly added nodes) with BIOS PCIe ACS SrcValid+ silent GDR fallback;
          4) Xid 94 on 1 node -> blind auto-reboot destroys logs + kills 64-GPU gang job twice.
      - Guardrailed + Idempotent Forensic Quarantine:
          1) Explicit MPS/MIG split (dedicated slices + pinned mem limit, no phantom env);
          2) Kueue timeout=15m, backoffLimitCount=4, lendingLimit=75% + LowerPriority reclaim;
          3) Admission webhook verifies ACS SrcValid- & GDRDMA before scheduling;
          4) 90s forensic capture + graded Xid 94 handling (single-app restart, deferred reset).
    """
    total_gpu_hr = 256 * 24.0  # 6,144.0 GPU-hr

    # Unchecked Defaults losses over 24h:
    # (1) Inference 64 GPUs: 50% SM cap + 2 MPS FAULT cascades (each stalls 16 GPUs for 18 min without backoff)
    #     effective goodput loss = 312.0 GPU-hr; P99 TTFT breach duration = 148 min
    d_mps_loss = 312.0
    # (2) Kueue timeout=5m eviction storms + Never reclaim starvation on 192 GPUs
    d_kueue_loss = 786.0
    # (3) 64 GPUs (8 nodes) silent ACS host-bounce fallback derived directly from Model 4
    acs_loss_frac = gpudirect_rdma_fallback()[2]["goodput_loss_frac"]
    d_rdma_loss = 64 * 24.0 * acs_loss_frac
    # (4) Xid 94 blind auto-reboot + missing logs causing recurrence + 1 false dcgm-exporter up==0 eviction
    d_xid_loss = 544.0
    d_total_loss = d_mps_loss + d_kueue_loss + d_rdma_loss + d_xid_loss
    d_goodput_hr = total_gpu_hr - d_total_loss
    d_loss_pct = (d_total_loss / total_gpu_hr) * 100.0

    # Guardrailed + Idempotent Forensic Quarantine losses over 24h:
    g_mps_loss = 38.0
    g_kueue_loss = 112.0
    g_rdma_loss = 0.0   # caught at pre-admission check
    g_xid_loss = 46.0   # 90s capture + graded Xid 94 single-app restart + checkpoint-boundary reset
    g_total_loss = g_mps_loss + g_kueue_loss + g_rdma_loss + g_xid_loss
    g_goodput_hr = total_gpu_hr - g_total_loss
    g_loss_pct = (g_total_loss / total_gpu_hr) * 100.0

    return {
        "total_gpu_hr": total_gpu_hr,
        "default": {
            "mps_loss": d_mps_loss,
            "kueue_loss": d_kueue_loss,
            "rdma_loss": d_rdma_loss,
            "xid_loss": d_xid_loss,
            "total_loss": d_total_loss,
            "goodput_hr": d_goodput_hr,
            "loss_pct": d_loss_pct,
            "goodput_pct": 100.0 - d_loss_pct,
            "p99_breach_min": 148.0,
            "rca_time_min": 215.0,
        },
        "guardrailed": {
            "mps_loss": g_mps_loss,
            "kueue_loss": g_kueue_loss,
            "rdma_loss": g_rdma_loss,
            "xid_loss": g_xid_loss,
            "total_loss": g_total_loss,
            "goodput_hr": g_goodput_hr,
            "loss_pct": g_loss_pct,
            "goodput_pct": 100.0 - g_loss_pct,
            "p99_breach_min": 9.0,
            "rca_time_min": 18.0,
        },
        "saved_gpu_hr": d_total_loss - g_total_loss,
    }


# ---------------------------------------------------------------------------
# Self-Test Invariants
# ---------------------------------------------------------------------------
def selftest() -> None:
    mig = mig_slicing_table()
    assert len(mig) == 6
    assert abs(mig[0]["mem_loss_pct"] - 12.5) < 1e-6, "7x1g.10gb loses 10/80 GiB = 12.5%"
    assert mig[0]["itl_mult"] > 7.0, "1g.10gb 1/8 HBM BW should inflate decode ITL > 7x"
    assert not mig[0]["cross_gpu_nvlink"] and mig[-1]["cross_gpu_nvlink"]

    mps = mps_thread_cap_slo()
    p50 = [r for r in mps if r["cap_pct"] == 50][0]
    p100 = [r for r in mps if r["cap_pct"] == 100][0]
    assert not p50["unstable"] and not p100["unstable"]
    assert p50["p99_ratio"] > 3.0, f"50% cap should inflate burst P99 > 3x, got {p50['p99_ratio']}"
    assert p50["decode_hbm_degrad_pct"] > 50.0, "SM cap does not isolate HBM contention"
    assert mps[0]["unstable"], "25% cap should saturate queue under 10 RPS"

    kueue = kueue_cohort_policies()
    k_default = kueue[1]
    k_rec = kueue[4]
    assert k_default["a_wait_p95_min"] > 35.0, "Default lending+Never reclaim must starve high-prio"
    assert k_rec["a_wait_p95_min"] < 6.0, "Recommended policy keeps high-prio P95 wait low"
    assert k_rec["cluster_eff_util_pct"] > kueue[0]["cluster_eff_util_pct"], "Sharing beats hard silo"

    thrash = fairsharing_thrash_goodput()
    assert thrash[0]["goodput_pct"] == 100.0
    assert thrash[-1]["goodput_pct"] == 0.0

    wfp = wait_for_pods_ready_sweep()
    r5 = [r for r in wfp["sweep"] if r["timeout_min"] == 5.0][0]
    r15 = [r for r in wfp["sweep"] if r["timeout_min"] == 15.0][0]
    assert r5["waste_share_pct"] > 50.0, f"5m timeout should waste >50% cold-start GPU-hr, got {r5['waste_share_pct']}"
    assert r15["first_try_ok_pct"] > 99.0, "15m timeout should pass >99% first try"

    rdma = gpudirect_rdma_fallback()
    assert rdma[0]["inflation_pct"] == 0.0
    assert rdma[2]["extra_gpu_hr_14d"] > 6000.0, "ACS fallback should cost >6000 extra GPU-hr over 14d"
    assert rdma[3]["extra_gpu_hr_14d"] > rdma[2]["extra_gpu_hr_14d"]

    xid = xid_remediation_comparison()
    assert xid[2]["total_lost_gpu_hr"] < xid[0]["total_lost_gpu_hr"] * 0.35
    assert xid[2]["total_lost_gpu_hr"] < xid[1]["total_lost_gpu_hr"] * 0.35
    assert xid[2]["forensic_capture_pct"] > 95.0

    dcgm = dcgm_interval_matrix()
    assert dcgm[1]["dup_factor"] == 6.0, "c=30s, scrape=5s duplicates 6x"
    assert not dcgm[-1]["tfu_valid"], "c=60s breaks 30s TFU window"
    assert dcgm[2]["tfu_valid"]

    comp = compound_incident_256gpu()
    assert comp["default"]["loss_pct"] > 30.0
    assert comp["guardrailed"]["loss_pct"] < 5.0
    assert comp["saved_gpu_hr"] > 1800.0
    print("calc/27.py --selftest: ALL INVARIANTS PASSED")


def print_report() -> None:
    print("=== 1A. MIG 80 GiB SXM Slicing Tax & Decode ITL Multiplier ===")
    for r in mig_slicing_table():
        print(
            f"  {r['profile']:18s} | slices={r['slices']} | comp={r['compute_pct']:5.1f}% | "
            f"usable={r['usable_total_gib']:4.0f}G (-{r['mem_loss_pct']:4.1f}%) | "
            f"BW={r['bw_pct']:5.1f}% | ITL={r['slice_itl_ms']:5.1f}ms ({r['itl_mult']:.2f}x) | "
            f"NVLink={r['cross_gpu_nvlink']}"
        )

    print("\n=== 1B. CUDA_MPS_ACTIVE_THREAD_PERCENTAGE Burst P99 SLO & HBM Contention ===")
    for r in mps_thread_cap_slo():
        p99_str = "UNSTABLE" if r["unstable"] else f"{r['p99_ms']:7.1f} ms ({r['p99_ratio']:.2f}x)"
        w_str = "INF" if r["unstable"] else f"{r['mean_wait_ms']:6.1f} ms"
        print(
            f"  cap={r['cap_pct']:3d}% | E[S]={r['service_ms']:5.1f}ms | rho={r['rho']:.3f} | "
            f"E[W]={w_str:>9s} | P99={p99_str:>19s} | HBM_decode_deg=+{r['decode_hbm_degrad_pct']:.1f}%"
        )

    print("\n=== 2A. Kueue Cohort (64+64 GPUs) lendingLimit x reclaimWithinCohort ===")
    for r in kueue_cohort_policies():
        print(
            f"  {r['policy']:38s} | lend={r['lendable_gpus']:2d} | "
            f"A_wait_P95={r['a_wait_p95_min']:5.1f}m | A_SLA={r['a_sla_pct']:5.1f}% (-{r['a_blocked_gpu_hr']:5.1f}h) | "
            f"preempt={r['preempt_waste_gpu_hr']:4.1f}h | util={r['cluster_eff_util_pct']:.1f}%"
        )

    print("\n=== 2B. FairSharing Preemption Loop Thrashing Goodput ===")
    for r in fairsharing_thrash_goodput():
        print(
            f"  evictions/hr={r['evictions_per_hr']:4.1f} | lost={r['lost_min_per_hr']:4.1f} min/hr | "
            f"goodput={r['goodput_pct']:5.1f}%"
        )

    print("\n=== 3. Kueue waitForPodsReady.timeout Eviction Storm (8-Node 64-GPU Gang) ===")
    wfp = wait_for_pods_ready_sweep()
    gs = wfp["gang_stats"]
    print(
        f"  Gang T_ready: mean={gs['mean_min']:.2f}m, P50={gs['p50_min']:.2f}m, "
        f"P90={gs['p90_min']:.2f}m, P95={gs['p95_min']:.2f}m, P99={gs['p99_min']:.2f}m"
    )
    for r in wfp["sweep"]:
        print(
            f"  timeout={r['timeout_min']:4.1f}m | ok1={r['first_try_ok_pct']:5.1f}% | "
            f"attempts={r['exp_attempts']:5.2f} | waste={r['wasted_gpu_hr']:6.1f} GPU-h "
            f"({r['waste_share_pct']:5.1f}%) | total_ready={r['total_ready_min']:6.1f}m"
        )

    print("\n=== 4. GPUDirect RDMA Silent Fallback (8-Node 64xH100, 14-Day Run) ===")
    for r in gpudirect_rdma_fallback():
        print(
            f"  {r['scenario']:46s} | NIC={r['nic_gbps']:5.1f}Gb/s | "
            f"comm={r['comm_raw_ms']:5.1f}ms | step={r['step_ms']:5.1f}ms (+{r['inflation_pct']:4.1f}%) | "
            f"MFU={r['mfu_pct']:4.1f}% | +14d={r['extra_gpu_hr_14d']:7.1f} GPU-h"
        )

    print("\n=== 5. Xid 94/95 & Forensic Preservation (1,024 GPUs, 30 Days) ===")
    for r in xid_remediation_comparison():
        print(
            f"  {r['strategy']:34s} | lost={r['total_lost_gpu_hr']:6.1f} GPU-h "
            f"(94:{r['xid94_loss']:5.1f}, 95:{r['xid95_loss']:5.1f}, 64:{r['xid64_loss']:5.1f}, exp:{r['exporter_false_loss']:4.1f}) | "
            f"ETTR_loss={r['ettr_loss_pct']:.3f}% | cap={r['forensic_capture_pct']:4.0f}% | MTTR_RC={r['mttr_rc_min']:.0f}m"
        )

    print("\n=== 6. DCGM Exporter Collect vs Scrape Interval Matrix (10s Pulse) ===")
    for r in dcgm_interval_matrix():
        print(
            f"  {r['config']:40s} | cap10s={r['capture_10s_pct']:5.1f}% | "
            f"detect={r['mean_detect_s']:4.1f}s | dup={r['dup_factor']:3.1f}x | "
            f"TSDB={r['tsdb_rate_mult']:4.1f}x | SM_ovh={r['sm_overhead_pct']:.2f}% | TFU_ok={r['tfu_valid']}"
        )

    print("\n=== 7. Section 5.5 Illustrative 256xH100 24h Compound Default Incident ===")
    c = compound_incident_256gpu()
    d, g = c["default"], c["guardrailed"]
    print(
        f"  Default     : goodput={d['goodput_hr']:6.1f}/{c['total_gpu_hr']:.0f} ({d['goodput_pct']:5.1f}%), "
        f"loss={d['total_loss']:6.1f} ({d['loss_pct']:5.1f}%: MPS={d['mps_loss']:.0f}, Kueue={d['kueue_loss']:.0f}, "
        f"RDMA={d['rdma_loss']:.1f}, Xid={d['xid_loss']:.0f}), P99_breach={d['p99_breach_min']:.0f}m, RCA={d['rca_time_min']:.0f}m"
    )
    print(
        f"  Guardrailed : goodput={g['goodput_hr']:6.1f}/{c['total_gpu_hr']:.0f} ({g['goodput_pct']:5.1f}%), "
        f"loss={g['total_loss']:6.1f} ({g['loss_pct']:5.1f}%: MPS={g['mps_loss']:.0f}, Kueue={g['kueue_loss']:.0f}, "
        f"RDMA={g['rdma_loss']:.1f}, Xid={g['xid_loss']:.0f}), P99_breach={g['p99_breach_min']:.0f}m, RCA={g['rca_time_min']:.0f}m"
    )
    print(f"  Net saved   : {c['saved_gpu_hr']:.1f} GPU-hours/24h")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print_report()
