#!/usr/bin/env python3
"""Reproducible arithmetic & simulations for SRE-AI Chapter 02:
Gang Scheduling & Multi-Tenant Quotas (Kueue, Volcano, DRF, Preemption).

Standard library only. All numbers cited in book/02-gang-scheduling-quotas.md
and figures/02-gang-scheduling-quotas/*.json are produced by this script.

Run:
    python3 calc/02.py
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Example 1: Per-Pod Scheduling Deadlock vs. Gang Scheduling on a 6-Node Cluster
# ---------------------------------------------------------------------------

def deadlock_waste_example(
    cluster_nodes: int = 6,
    gpus_per_node: int = 8,
    job_nodes: int = 4,
    job_duration_min: float = 120.0,
    timeout_windows_min: Tuple[float, ...] = (30.0, 120.0, 360.0, 1440.0),
) -> Dict[str, object]:
    """Compare per-Pod scheduling deadlock against Gang scheduling for two
    4-node (32-GPU) distributed training jobs on a 6-node (48-GPU) cluster.

    Without Gang scheduling, kube-scheduler alternates binding pods of Job A and
    Job B: each holds 3 nodes (24 GPUs) and blocks waiting for its 4th node.
    Neither job can initialize NCCL collective communication, so 100% of held
    GPU-hours produce 0 training progress until timeout/manual intervention.

    With Gang scheduling, Job A binds all 4 nodes first and runs for
    `job_duration_min`, then Job B runs for `job_duration_min` (makespan = 240 min),
    delivering 2 * 32 * 2 h = 128 effective GPU-hours out of 48 * 4 h = 192
    cluster GPU-hours (66.67% effective cluster utilization, 0 wasted hold time).
    """
    total_gpus = cluster_nodes * gpus_per_node
    job_gpus = job_nodes * gpus_per_node
    # Interleaved per-Pod binding splits 6 nodes into 3 + 3
    held_nodes_each = cluster_nodes // 2
    held_gpus_each = held_nodes_each * gpus_per_node
    held_gpus_total = held_gpus_each * 2

    deadlock_rows = []
    for t_min in timeout_windows_min:
        t_hr = t_min / 60.0
        wasted_gpu_hr = held_gpus_total * t_hr
        deadlock_rows.append({
            "timeout_min": t_min,
            "timeout_hr": t_hr,
            "wasted_gpu_hr": wasted_gpu_hr,
            "effective_gpu_hr": 0.0,
            "effective_util_pct": 0.0,
        })

    # Gang sequential execution of the same two jobs
    gang_makespan_min = 2.0 * job_duration_min
    gang_makespan_hr = gang_makespan_min / 60.0
    gang_effective_gpu_hr = 2.0 * job_gpus * (job_duration_min / 60.0)
    gang_cluster_cap_gpu_hr = total_gpus * gang_makespan_hr
    gang_util_pct = 100.0 * gang_effective_gpu_hr / gang_cluster_cap_gpu_hr
    # Idle capacity (2 remaining nodes = 16 GPUs) remains free for backfill
    gang_free_gpus = total_gpus - job_gpus
    gang_backfill_potential_gpu_hr = gang_free_gpus * gang_makespan_hr

    # If a 2-node (16-GPU) small job backfills while each 4-node job runs:
    gang_with_backfill_gpu_hr = gang_effective_gpu_hr + gang_backfill_potential_gpu_hr
    gang_with_backfill_util_pct = 100.0 * gang_with_backfill_gpu_hr / gang_cluster_cap_gpu_hr

    return {
        "cluster_nodes": cluster_nodes,
        "gpus_per_node": gpus_per_node,
        "total_gpus": total_gpus,
        "job_nodes": job_nodes,
        "job_gpus": job_gpus,
        "held_nodes_each": held_nodes_each,
        "held_gpus_each": held_gpus_each,
        "held_gpus_total": held_gpus_total,
        "deadlock_rows": deadlock_rows,
        "gang_makespan_min": gang_makespan_min,
        "gang_effective_gpu_hr": gang_effective_gpu_hr,
        "gang_cluster_cap_gpu_hr": gang_cluster_cap_gpu_hr,
        "gang_util_pct": gang_util_pct,
        "gang_free_gpus": gang_free_gpus,
        "gang_backfill_potential_gpu_hr": gang_backfill_potential_gpu_hr,
        "gang_with_backfill_gpu_hr": gang_with_backfill_gpu_hr,
        "gang_with_backfill_util_pct": gang_with_backfill_util_pct,
    }


def deadlock_probability_mc(
    cluster_nodes: int = 6,
    job_nodes: int = 4,
    n_jobs: int = 2,
) -> Dict[str, object]:
    """Exact combinatorial probability that random Pod arrival ordering of
    `n_jobs` identical jobs (each needing `job_nodes` nodes on a `cluster_nodes`
    cluster without Gang scheduling) deadlocks.

    Every sequence of `cluster_nodes` pod arrivals drawn from the `n_jobs` pools
    (each pool has `job_nodes` pods) binds the first `cluster_nodes` pods to the
    cluster. No deadlock occurs iff at least one job receives all `job_nodes`
    pods within the first `cluster_nodes` bindings.
    """
    from math import comb

    # Exact counting for n_jobs == 2:
    # Total ways to draw cluster_nodes pods from (job_nodes A + job_nodes B)
    # without replacement:
    total_draws = comb(2 * job_nodes, cluster_nodes)
    # Job A completes iff k_A == job_nodes (and k_B == cluster_nodes - job_nodes)
    # Job B completes iff k_B == job_nodes (symmetric)
    safe_ways = 2 * comb(job_nodes, job_nodes) * comb(job_nodes, cluster_nodes - job_nodes)
    deadlock_ways = total_draws - safe_ways
    deadlock_prob_pct = 100.0 * deadlock_ways / total_draws

    # Also compute for (N=12, k=8), (N=16, k=10), (N=32, k=20)
    sweep = []
    for c_n, j_n in [(6, 4), (12, 8), (16, 10), (32, 20)]:
        tot = comb(2 * j_n, c_n)
        # Safe if either job gets >= j_n pods in first c_n draws
        # Since 2*j_n > c_n, at most one job can reach j_n.
        safe = 2 * comb(j_n, j_n) * comb(j_n, c_n - j_n)
        dl = tot - safe
        sweep.append({
            "cluster_nodes": c_n,
            "job_nodes": j_n,
            "total_draws": tot,
            "deadlock_prob_pct": 100.0 * dl / tot,
        })

    return {
        "cluster_nodes": cluster_nodes,
        "job_nodes": job_nodes,
        "total_draws": total_draws,
        "safe_ways": safe_ways,
        "deadlock_ways": deadlock_ways,
        "deadlock_prob_pct": deadlock_prob_pct,
        "sweep": sweep,
    }


# ---------------------------------------------------------------------------
# Example 2: 3-Tenant Cohort Borrowing & Preemption (Hard Kill vs Graceful Ckpt)
# ---------------------------------------------------------------------------

def cohort_borrowing_and_preemption(
    gpus_per_node: int = 8,
    ckpt_interval_min: float = 60.0,
    graceful_save_min: float = 1.5,   # 90 s to flush incremental/sync checkpoint
    restart_overhead_min: float = 4.0, # 4 min pod reschedule + NCCL init + ckpt load
) -> Dict[str, object]:
    """Deterministic 24-hour tidal workload model for a 3-tenant Cohort on a
    24-node (192-GPU) cluster.

    Tenants & nominal quotas (total 24 nodes = 192 GPUs):
      - Tenant A (Pretrain):  nominal 8 nodes (64 GPUs)
      - Tenant B (Fine-tune): nominal 8 nodes (64 GPUs)
      - Tenant C (Eval/Batch):nominal 8 nodes (64 GPUs)

    24-hour cluster demand split into four 6-hour tidal phases (in nodes):
      Phase 1 (00:00-06:00, 6h): A demands 4, B demands 12, C demands 8
        -> B borrows 4 nodes from A's idle quota.
      Phase 2 (06:00-12:00, 6h): A bursts to 8 (reclaims 4 from B!), B demands 12, C demands 4
        -> At 06:00 A reclaims 4 nodes (32 GPUs) from B; meanwhile C drops to 4,
           so B re-borrows 4 nodes from C's idle quota (net 1 preemption of a
           4-node job of B at phase transition, or reclaim+reborrow).
           To keep the accounting crystal clear, we model explicit reclaim
           events per 24h cycle:
      Let's define a clean 6-phase (4h each, 24h total) tidal schedule with
      explicit reclaim events so every number is elementary and auditable!
    """
    # 6 phases of 4 hours each (total = 24 hours), cluster = 24 nodes (192 GPUs)
    # Nominal quota per tenant: A=8, B=8, C=8 nodes.
    # Each phase tuple: (label, hours, req_A, req_B, req_C, reclaim_jobs_nodes)
    # reclaim_jobs_nodes: list of (preemptor_nodes, victim_nodes) triggered at
    # the start of this phase when a tenant returns to reclaim its nominal quota.
    phases = [
        ("P1 00-04", 4.0,  4, 12,  8, []),          # B borrows 4 from A (total 24)
        ("P2 04-08", 4.0,  8, 12,  4, [(4, 4)]),    # A returns +4, reclaims 4 from B; B then uses 4 idle from C -> total 24
        ("P3 08-12", 4.0,  8,  4, 12, [(4, 4)]),    # C returns +8 (4 own + 4 from B idle), reclaims 4 from B -> total 24
        ("P4 12-16", 4.0, 12,  4,  8, [(4, 4)]),    # A bursts +4 borrowing from B; C drops to 8 (own) -> wait: A reclaims? No, C was borrowing 4 from B, so A borrows from B's idle; let's trigger 1 reclaim when B bursts in P5
        ("P5 16-20", 4.0, 12,  8,  4, [(4, 4)]),    # B returns to 8, reclaims 4 from A (which borrowed 4 from B in P4)
        ("P6 20-24", 4.0,  4, 12,  8, [(4, 4)]),    # C returns to 8, reclaims 4 from B? Wait: in P5 C was 4, B was 8, A was 12 (borrowing 4 from C). At P6 C returns to 8 -> reclaims 4 from A!
    ]
    # Let's verify every phase's exact quota accounting (nominal A=8, B=8, C=8):
    # P1: A=4 (lends 4), B=12 (borrows 4 from A), C=8 -> sum=24.
    # P2: A wants 8 (was 4) -> reclaims 4 from B! C drops 8->4 (lends 4). B keeps 8+4(from C)=12. Sum=24. Reclaim event: A(4n) preempts B(4n).
    # P3: C wants 12 (was 4) -> reclaims 4 from B! B drops 12->4 (lends 4 to C). A=8. Sum=24. Reclaim event: C(4n) preempts B(4n).
    # P4: A wants 12 (was 8), C drops 12->8, B stays 4 (lends 4 to A). No reclaim needed because C voluntarily released 4! Wait: let's track 4 exact reclaims or 6 reclaims per day.
    # Actually let's make P4 have 0 reclaims (voluntary release), so across 24h there are 4 clean reclaim events of 4-node (32-GPU) jobs, plus we can sweep preemption frequency (4, 8, 12, 16 events/day)!

    phases_clean = [
        ("P1 00-04", 4.0,  4, 12,  8, 0),  # B borrows 4 from A
        ("P2 04-08", 4.0,  8, 12,  4, 1),  # A reclaims 4 from B (C drops to 4)
        ("P3 08-12", 4.0,  8,  4, 12, 1),  # C reclaims 4 from B (B drops to 4)
        ("P4 12-16", 4.0, 12,  4,  8, 0),  # C voluntarily drops 12->8; A borrows 4 from B
        ("P5 16-20", 4.0, 12,  8,  4, 1),  # B returns 4->8, reclaims 4 from A (A keeps 4 from C)
        ("P6 20-24", 4.0,  4, 12,  8, 1),  # C returns 4->8, reclaims 4 from A (A drops to 4)
    ]

    cluster_nodes = 24
    cluster_gpus = cluster_nodes * gpus_per_node
    nominal_nodes = 8
    total_hours = sum(p[1] for p in phases_clean)
    cluster_cap_gpu_hr = cluster_gpus * total_hours  # 192 * 24 = 4608 GPU-hr

    # Mode 1: Hard Isolation (no borrowing -> each tenant capped at nominal 8 nodes)
    iso_gpu_hr = 0.0
    borrow_gross_gpu_hr = 0.0
    for _, hrs, ra, rb, rc, _ in phases_clean:
        iso_nodes = min(ra, nominal_nodes) + min(rb, nominal_nodes) + min(rc, nominal_nodes)
        iso_gpu_hr += iso_nodes * gpus_per_node * hrs
        borrow_nodes = min(ra + rb + rc, cluster_nodes)
        borrow_gross_gpu_hr += borrow_nodes * gpus_per_node * hrs

    iso_util_pct = 100.0 * iso_gpu_hr / cluster_cap_gpu_hr
    borrow_gross_util_pct = 100.0 * borrow_gross_gpu_hr / cluster_cap_gpu_hr

    # Preemption cost per 4-node (32-GPU) preemption event (preemptor=32 GPU, victim=32 GPU):
    # Average lost unsaved training progress on hard kill = ckpt_interval / 2
    victim_gpus = 4 * gpus_per_node      # 32 GPUs
    preemptor_gpus = 4 * gpus_per_node   # 32 GPUs
    avg_lost_min = ckpt_interval_min / 2.0

    # Hard kill loss per event (in GPU-hours):
    # Victim loses avg_lost_min of work + restart_overhead_min upon later resume
    hard_loss_per_event_gpu_hr = victim_gpus * (avg_lost_min + restart_overhead_min) / 60.0
    # Graceful checkpoint loss per event (in physical cluster GPU-hours):
    # During graceful_save_min, victim_gpus flush ckpt and max(0, preemptor_gpus - victim_gpus)
    # extra free GPUs wait for the gang (total max(preemptor_gpus, victim_gpus), no double-counting
    # of the contested GPUs), plus victim_gpus * restart_overhead_min upon later resume.
    graceful_loss_per_event_gpu_hr = (
        max(preemptor_gpus, victim_gpus) * graceful_save_min
        + victim_gpus * restart_overhead_min
    ) / 60.0

    # Evaluate across preemption intensities: 4 (tidal baseline), 12 (moderate churn), 24 (heavy churn) events/day
    # Also evaluate different checkpoint intervals: 30, 60, 120 min at 8 events/day (every 3 hours) and baseline 4/day.
    scenarios = []
    for n_events in (4, 12, 24, 48):
        hard_loss = n_events * hard_loss_per_event_gpu_hr
        grace_loss = n_events * graceful_loss_per_event_gpu_hr
        hard_goodput = borrow_gross_gpu_hr - hard_loss
        grace_goodput = borrow_gross_gpu_hr - grace_loss
        scenarios.append({
            "events_per_day": n_events,
            "hard_loss_gpu_hr": hard_loss,
            "hard_goodput_gpu_hr": hard_goodput,
            "hard_util_pct": 100.0 * hard_goodput / cluster_cap_gpu_hr,
            "hard_gain_vs_iso_pct": 100.0 * (hard_goodput - iso_gpu_hr) / iso_gpu_hr,
            "grace_loss_gpu_hr": grace_loss,
            "grace_goodput_gpu_hr": grace_goodput,
            "grace_util_pct": 100.0 * grace_goodput / cluster_cap_gpu_hr,
            "grace_gain_vs_iso_pct": 100.0 * (grace_goodput - iso_gpu_hr) / iso_gpu_hr,
            "saved_by_graceful_gpu_hr": hard_loss - grace_loss,
        })

    # Checkpoint interval sensitivity at 12 events/day (1 preemption every 2 hours across 3 tenants)
    ckpt_sweep = []
    for ckpt_m in (15.0, 30.0, 60.0, 120.0):
        h_ev = victim_gpus * (ckpt_m / 2.0 + restart_overhead_min) / 60.0
        g_ev = graceful_loss_per_event_gpu_hr
        h_tot = 12 * h_ev
        g_tot = 12 * g_ev
        ckpt_sweep.append({
            "ckpt_interval_min": ckpt_m,
            "hard_loss_per_event": h_ev,
            "hard_loss_12ev": h_tot,
            "hard_goodput_12ev": borrow_gross_gpu_hr - h_tot,
            "grace_loss_12ev": g_tot,
            "grace_goodput_12ev": borrow_gross_gpu_hr - g_tot,
        })

    return {
        "cluster_cap_gpu_hr": cluster_cap_gpu_hr,
        "iso_gpu_hr": iso_gpu_hr,
        "iso_util_pct": iso_util_pct,
        "borrow_gross_gpu_hr": borrow_gross_gpu_hr,
        "borrow_gross_util_pct": borrow_gross_util_pct,
        "gross_gain_gpu_hr": borrow_gross_gpu_hr - iso_gpu_hr,
        "gross_gain_pct": 100.0 * (borrow_gross_gpu_hr - iso_gpu_hr) / iso_gpu_hr,
        "victim_gpus": victim_gpus,
        "preemptor_gpus": preemptor_gpus,
        "ckpt_interval_min": ckpt_interval_min,
        "graceful_save_min": graceful_save_min,
        "restart_overhead_min": restart_overhead_min,
        "hard_loss_per_event_gpu_hr": hard_loss_per_event_gpu_hr,
        "graceful_loss_per_event_gpu_hr": graceful_loss_per_event_gpu_hr,
        "scenarios": scenarios,
        "ckpt_sweep": ckpt_sweep,
    }


def graceful_preemption_breakeven() -> List[Dict[str, float]]:
    """Breakeven checkpoint flush time t_save* where graceful preemption
    beats hard-kill preemption in total physical cluster GPU-seconds:

        Hard-kill loss:  G_v * (T_lost + t_restart)
        Graceful loss:   max(G_p, G_v) * t_save + G_v * t_restart
        Breakeven:       t_save* = (G_v / max(G_p, G_v)) * T_lost
                                 = min(1, 1 / R) * (T_ckpt / 2)
        where R = G_p / G_v is the preemptor-to-victim GPU ratio.
    """
    rows = []
    for ratio_label, gp, gv in [
        ("0.25x (8 vs 32)", 8, 32),
        ("0.5x (16 vs 32)", 16, 32),
        ("1.0x (32 vs 32)", 32, 32),
        ("2.0x (64 vs 32)", 64, 32),
        ("4.0x (128 vs 32)", 128, 32),
        ("8.0x (64 vs 8)", 64, 8),
        ("16.0x (128 vs 8)", 128, 8),
    ]:
        r = gp / gv
        frac = gv / max(gp, gv)
        rows.append({
            "label": ratio_label,
            "gp": gp,
            "gv": gv,
            "ratio": r,
            "t_save_30m_s": frac * (30.0 * 60.0 / 2.0),   # T_lost = 900s
            "t_save_60m_s": frac * (60.0 * 60.0 / 2.0),   # T_lost = 1800s
            "t_save_120m_s": frac * (120.0 * 60.0 / 2.0), # T_lost = 3600s
        })
    return rows


# ---------------------------------------------------------------------------
# Example 3: Dominant Resource Fairness (DRF) on 4-Dimensional AI Cluster
# ---------------------------------------------------------------------------

def drf_allocation_example() -> Dict[str, object]:
    """Progressive Dominant Resource Fairness (Ghodsi et al., NSDI 2011) on a
    4-dimensional heterogeneous AI cluster:
        Capacity C = (64 GPU, 512 CPU, 4096 GiB RAM, 64 RDMA NICs)
        (8 nodes x 8 GPUs/node, 64 CPUs/node, 512 GiB/node, 8 NICs/node)

    Three tenants with distinct task demand vectors:
      - Tenant A (LLM Pretrain):      (8 GPU, 32 CPU, 256 GiB, 8 NIC)
          per-task shares: GPU=12.50%, CPU=6.25%, RAM=6.25%, NIC=12.50% -> Dom: GPU/NIC (12.50%)
      - Tenant B (Data/Feature Prep): (1 GPU, 64 CPU, 512 GiB, 1 NIC)
          per-task shares: GPU=1.56%,  CPU=12.50%, RAM=12.50%, NIC=1.56% -> Dom: CPU/RAM (12.50%)
      - Tenant C (MoE Offload Train): (4 GPU, 32 CPU, 512 GiB, 4 NIC)
          per-task shares: GPU=6.25%,  CPU=6.25%,  RAM=12.50%, NIC=6.25% -> Dom: RAM (12.50%)

    Wait: let's make the per-task dominant shares slightly distinct so progressive
    DRF shows non-trivial multi-round scheduling AND let's compute exact continuous
    DRF equilibrium + discrete progressive DRF + Weighted DRF (2:1:1) + GPU-only quota!
    """
    cap = {"gpu": 64, "cpu": 512, "ram": 4096, "nic": 64}
    # Demands per task:
    # A (Dense Pretrain):  8 GPU, 32 CPU, 256 GiB, 8 NIC -> shares: 12.50%, 6.25%, 6.25%, 12.50% (dom GPU/NIC = 12.50%)
    # B (Multimodal ETL):  1 GPU, 64 CPU, 256 GiB, 1 NIC -> shares:  1.56%, 12.50%, 6.25%, 1.56% (dom CPU = 12.50%)
    # C (CPU-Offload FT):  4 GPU, 32 CPU, 512 GiB, 2 NIC -> shares:  6.25%, 6.25%, 12.50%, 3.125% (dom RAM = 12.50%)
    # Let's make B use 1 GPU, 64 CPU, 384 GiB, 1 NIC (dom CPU = 12.50%, RAM = 9.375%)
    # and C use 4 GPU, 32 CPU, 512 GiB, 4 NIC (dom RAM = 12.50%, GPU/NIC = 6.25%)
    # and A use 8 GPU, 32 CPU, 256 GiB, 8 NIC (dom GPU/NIC = 12.50%).
    demands = {
        "A": {"gpu": 8, "cpu": 32, "ram": 256, "nic": 8},
        "B": {"gpu": 1, "cpu": 64, "ram": 384, "nic": 1},
        "C": {"gpu": 4, "cpu": 32, "ram": 512, "nic": 4},
    }

    def run_drf(weights: Dict[str, float]) -> Dict[str, object]:
        used = {r: 0 for r in cap}
        tasks = {t: 0 for t in demands}
        alloc = {t: {r: 0 for r in cap} for t in demands}
        trace = []
        step = 0

        def dom_share(t: str) -> float:
            return max(alloc[t][r] / cap[r] for r in cap)

        def weighted_dom_share(t: str) -> float:
            return dom_share(t) / weights[t]

        active = set(demands.keys())
        while active:
            # Pick active tenant with lowest weighted dominant share (tie-break A < B < C)
            candidates = sorted(active, key=lambda t: (round(weighted_dom_share(t), 12), t))
            picked = None
            for t in candidates:
                if all(used[r] + demands[t][r] <= cap[r] for r in cap):
                    picked = t
                    break
                else:
                    active.discard(t)
            if picked is None:
                break
            step += 1
            tasks[picked] += 1
            for r in cap:
                used[r] += demands[picked][r]
                alloc[picked][r] += demands[picked][r]
            trace.append({
                "step": step,
                "tenant": picked,
                "tasks": dict(tasks),
                "dom_shares_pct": {t: round(100.0 * dom_share(t), 2) for t in ("A", "B", "C")},
                "used": dict(used),
            })

        util_pct = {r: 100.0 * used[r] / cap[r] for r in cap}
        final_dom = {t: 100.0 * dom_share(t) for t in ("A", "B", "C")}
        return {
            "weights": weights,
            "tasks": tasks,
            "alloc": alloc,
            "used": used,
            "util_pct": util_pct,
            "final_dom_pct": final_dom,
            "trace": trace,
        }

    # Baseline 1: Standard DRF (weights 1:1:1)
    drf_equal = run_drf({"A": 1.0, "B": 1.0, "C": 1.0})
    # Baseline 2: Weighted DRF (weights A=2, B=1, C=1)
    drf_weighted = run_drf({"A": 2.0, "B": 1.0, "C": 1.0})

    # Baseline 3: Naive GPU-only equal quota (each tenant tries to consume up to ~21 GPUs,
    # Tenant B arrives first and submits 8 ETL jobs consuming only 8 GPUs!)
    # If B submits 8 jobs (8 GPUs <= 21 GPU quota), B alone consumes 8*64 = 512 CPU (100% CPU!)
    # leaving 0 CPU for A and C despite 56 GPUs (87.5% of GPUs!) sitting completely idle!
    gpu_only_b_tasks = cap["cpu"] // demands["B"]["cpu"]  # 512 // 64 = 8 tasks
    gpu_only_used = {r: gpu_only_b_tasks * demands["B"][r] for r in cap}
    gpu_only_util = {r: 100.0 * gpu_only_used[r] / cap[r] for r in cap}

    # Baseline 4: Static Equal Partitioning (1/3 of every resource per tenant -> floor)
    static_cap = {r: cap[r] // 3 for r in cap}
    static_tasks = {}
    static_used = {r: 0 for r in cap}
    for t, d in demands.items():
        k = min(static_cap[r] // d[r] for r in cap)
        static_tasks[t] = k
        for r in cap:
            static_used[r] += k * d[r]
    static_util = {r: 100.0 * static_used[r] / cap[r] for r in cap}

    return {
        "cap": cap,
        "demands": demands,
        "drf_equal": drf_equal,
        "drf_weighted": drf_weighted,
        "gpu_only_starvation": {
            "b_tasks": gpu_only_b_tasks,
            "used": gpu_only_used,
            "util_pct": gpu_only_util,
            "idle_gpus": cap["gpu"] - gpu_only_used["gpu"],
        },
        "static_partition": {
            "static_cap_each": static_cap,
            "tasks": static_tasks,
            "used": static_used,
            "util_pct": static_util,
        },
    }


def kueue_issue_16666_verify() -> Dict[str, float]:
    """Verify the exact Kueue DRS arithmetic reproduced in Issue #16666
    (24 GPUs total across two flavors gpu-x and gpu-y):
      - Cohort A (a-train): quota 8 gpu-x, 8 gpu-y; running A1 (8 gpu-x)
      - Cohort B (b-owner: 8 gpu-x, 0 gpu-y; b-inf: 0, 0):
          running Y1 (6 gpu-y borrowed from A), I1 & I2 (4 gpu-x each = 8 gpu-x)
      - P (4 gpu-x) arrives in a-train:
          A with P borrows 4 gpu-x -> DRS(A+P) = 4 / 24 = 0.1667 (0.17)
          B after losing I1 still borrows 6 gpu-y -> DRS(B-I1) = 6 / 24 = 0.2500
          Since 0.1667 < 0.2500, I1 is evicted; on readmission, B uses 8/8 gpu-x
          (not borrowing on contested gpu-x) while A+P would borrow gpu-x, so I1
          wins admission over P -> infinite loop.
    """
    total_lendable = 24.0
    drs_a_with_p = 4.0 / total_lendable
    drs_b_without_i1 = 6.0 / total_lendable
    return {
        "total_lendable": total_lendable,
        "drs_a_with_p": drs_a_with_p,
        "drs_b_without_i1": drs_b_without_i1,
    }


def main() -> None:
    print("=" * 72)
    print("1. DEADLOCK WASTE ARITHMETIC (6 nodes x 8 GPUs, two 4-node jobs)")
    print("=" * 72)
    d1 = deadlock_waste_example()
    print(f"Cluster: {d1['cluster_nodes']} nodes ({d1['total_gpus']} GPUs), "
          f"2 jobs x {d1['job_nodes']} nodes ({d1['job_gpus']} GPUs each)")
    print(f"Deadlock split: {d1['held_nodes_each']}+{d1['held_nodes_each']} nodes "
          f"({d1['held_gpus_total']} GPUs held idle, 0% progress)")
    for row in d1["deadlock_rows"]:
        print(f"  Timeout {row['timeout_min']:6.0f} min ({row['timeout_hr']:4.1f} h): "
              f"wasted = {row['wasted_gpu_hr']:6.1f} GPU-h, effective = {row['effective_gpu_hr']:.1f} GPU-h")
    print(f"Gang sequential (makespan {d1['gang_makespan_min']:.0f} min = 4.0 h): "
          f"effective = {d1['gang_effective_gpu_hr']:.1f} / {d1['gang_cluster_cap_gpu_hr']:.1f} GPU-h "
          f"({d1['gang_util_pct']:.2f}%), free for backfill = {d1['gang_free_gpus']} GPUs "
          f"({d1['gang_backfill_potential_gpu_hr']:.1f} GPU-h -> up to {d1['gang_with_backfill_util_pct']:.2f}%)")

    p1 = deadlock_probability_mc()
    print(f"\nCombinatorial deadlock probability (2 jobs, random pod arrival):")
    for s in p1["sweep"]:
        print(f"  Cluster {s['cluster_nodes']:2d}n, Job {s['job_nodes']:2d}n: "
              f"P(deadlock) = {s['deadlock_prob_pct']:.2f}% (draws={s['total_draws']:,})")

    print("\n" + "=" * 72)
    print("2. 3-TENANT COHORT BORROWING & PREEMPTION (24 nodes = 192 GPUs, 24h)")
    print("=" * 72)
    d2 = cohort_borrowing_and_preemption()
    print(f"Cluster capacity: {d2['cluster_cap_gpu_hr']:.1f} GPU-h")
    print(f"Hard Isolation:   {d2['iso_gpu_hr']:.1f} GPU-h ({d2['iso_util_pct']:.2f}%)")
    print(f"Cohort Gross:     {d2['borrow_gross_gpu_hr']:.1f} GPU-h ({d2['borrow_gross_util_pct']:.2f}%), "
          f"gross gain = +{d2['gross_gain_gpu_hr']:.1f} GPU-h (+{d2['gross_gain_pct']:.2f}%)")
    print(f"Per 32-GPU preemption (ckpt=60m, save=1.5m, restart=4m): "
          f"Hard kill loss = {d2['hard_loss_per_event_gpu_hr']:.2f} GPU-h, "
          f"Graceful loss = {d2['graceful_loss_per_event_gpu_hr']:.2f} GPU-h")
    for s in d2["scenarios"]:
        print(f"  {s['events_per_day']:2d} ev/day | "
              f"HardKill: loss={s['hard_loss_gpu_hr']:6.2f}, goodput={s['hard_goodput_gpu_hr']:7.2f} "
              f"({s['hard_util_pct']:5.2f}%, {s['hard_gain_vs_iso_pct']:+6.2f}% vs iso) | "
              f"Graceful: loss={s['grace_loss_gpu_hr']:5.2f}, goodput={s['grace_goodput_gpu_hr']:7.2f} "
              f"({s['grace_util_pct']:5.2f}%, {s['grace_gain_vs_iso_pct']:+6.2f}% vs iso)")
    print("\nCheckpoint interval sensitivity @ 12 preemptions/day:")
    for c in d2["ckpt_sweep"]:
        print(f"  ckpt={c['ckpt_interval_min']:5.0f}m | hard loss/ev={c['hard_loss_per_event']:5.2f} GPU-h | "
              f"hard 12ev loss={c['hard_loss_12ev']:6.2f} -> goodput={c['hard_goodput_12ev']:7.2f} | "
              f"grace 12ev loss={c['grace_loss_12ev']:5.2f} -> goodput={c['grace_goodput_12ev']:7.2f}")

    print("\nGraceful preemption breakeven flush time t_save*:")
    for b in graceful_preemption_breakeven():
        print(f"  {b['label']:18s} | ckpt=30m: {b['t_save_30m_s']:6.1f}s | "
              f"ckpt=60m: {b['t_save_60m_s']:6.1f}s | ckpt=120m: {b['t_save_120m_s']:6.1f}s")

    print("\n" + "=" * 72)
    print("3. 4D DRF ALLOCATION (64 GPU, 512 CPU, 4096 GiB RAM, 64 RDMA NIC)")
    print("=" * 72)
    d3 = drf_allocation_example()
    for name, res in [("DRF Equal (1:1:1)", d3["drf_equal"]),
                      ("Weighted DRF (2:1:1)", d3["drf_weighted"])]:
        print(f"\n{name}:")
        print(f"  Tasks allocated: A={res['tasks']['A']}, B={res['tasks']['B']}, C={res['tasks']['C']}")
        print(f"  Final Dom Shares: A={res['final_dom_pct']['A']:.2f}%, "
              f"B={res['final_dom_pct']['B']:.2f}%, C={res['final_dom_pct']['C']:.2f}%")
        print(f"  Utilization: GPU={res['util_pct']['gpu']:.2f}%, CPU={res['util_pct']['cpu']:.2f}%, "
              f"RAM={res['util_pct']['ram']:.2f}%, NIC={res['util_pct']['nic']:.2f}%")
        print(f"  Used: {res['used']}")
        if name.startswith("DRF Equal"):
            print("  Step trace:")
            for tr in res["trace"]:
                print(f"    Step {tr['step']:2d}: +{tr['tenant']} -> tasks={tr['tasks']}, "
                      f"dom%={tr['dom_shares_pct']}, used={tr['used']}")

    sp = d3["static_partition"]
    print(f"\nStatic Equal Partitioning (each 1/3 -> {sp['static_cap_each']}):")
    print(f"  Tasks: {sp['tasks']}, Used: {sp['used']}")
    print(f"  Utilization: GPU={sp['util_pct']['gpu']:.2f}%, CPU={sp['util_pct']['cpu']:.2f}%, "
          f"RAM={sp['util_pct']['ram']:.2f}%, NIC={sp['util_pct']['nic']:.2f}%")

    go = d3["gpu_only_starvation"]
    print(f"\nGPU-only Quota Starvation (B submits {go['b_tasks']} ETL tasks):")
    print(f"  Used: {go['used']}, Idle GPUs: {go['idle_gpus']}/64 ({100.0*go['idle_gpus']/64:.2f}% idle!)")
    print(f"  Utilization: GPU={go['util_pct']['gpu']:.2f}%, CPU={go['util_pct']['cpu']:.2f}%, "
          f"RAM={go['util_pct']['ram']:.2f}%, NIC={go['util_pct']['nic']:.2f}%")

    k16 = kueue_issue_16666_verify()
    print(f"\nKueue #16666 DRS check: DRS(A+P)={k16['drs_a_with_p']:.4f} (0.17), "
          f"DRS(B-I1)={k16['drs_b_without_i1']:.4f} (0.25)")


if __name__ == "__main__":
    main()
