#!/usr/bin/env python3
"""Reproducible arithmetic for AI-01: GPU Pooling, Virtualization & Fragmentation.

Covers four models cited in book/01-gpu-pooling-fragmentation.md:
  1a. Static 64-node x 8-GPU (512-GPU) placement sweep: Spread (LeastAllocated)
      vs Random (Monte Carlo) vs Bin-packing (MostAllocated), measuring remaining
      whole-node 8-GPU capacity and 8-GPU fragmentation rate F_8.
  1b. Dynamic job-churn simulation on the 64-node x 8-GPU cluster comparing
      Spread (LeastAllocated), Bin-packing (MostAllocated), and Fragmentation
      Gradient Descent (FGD, Weng et al. USENIX ATC '23) under mixed 1/2/4/8-GPU
      workloads with host-CPU stranding.
  2.  NVIDIA A100 80GB SXM and H100 80GB SXM MIG 7x8 hardware geometry analysis
      (NVIDIA MIG User Guide Table 13 & Table 15).
  3.  Illustrative single-GPU (H100 80GB) sharing model comparing CUDA MPS vs
      CUDA Time-Slicing static VRAM overhead, max safe replicas, and burst P99
      latency as replica count N scales from 1 to 16.

Standard library only. Run directly:
  python3 calc/01.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 1a. Static 64-node x 8-GPU Cluster Fragmentation Sweep
# ---------------------------------------------------------------------------

def _place_static(
    num_nodes: int,
    gpus_per_node: int,
    jobs: List[int],
    policy: str,
    rng: random.Random | None = None,
) -> Tuple[int, int, int, float]:
    """Place a list of GPU job sizes on a homogeneous cluster.

    Formulas:
      free_total = sum(free_i)
      n8_avail   = count(i where free_i == gpus_per_node)
      frag_gpus  = sum(free_i % gpus_per_node) = free_total - n8_avail * gpus_per_node
      F_8        = frag_gpus / free_total   (0.0 if free_total == 0)

    Policies:
      - 'spread':      Kubernetes NodeResourcesFit LeastAllocated (pick max free_i)
      - 'binpack':     Kubernetes NodeResourcesFit MostAllocated  (pick min free_i >= req)
      - 'random':      Uniformly pick any feasible node
    """
    free = [gpus_per_node] * num_nodes
    for req in jobs:
        feasible = [i for i, f in enumerate(free) if f >= req]
        if not feasible:
            raise RuntimeError(f"Cannot place job of size {req} under policy={policy}")
        if policy == "spread":
            # Break ties by lowest index for determinism
            chosen = max(feasible, key=lambda i: (free[i], -i))
        elif policy == "binpack":
            # Prefer already-partially-used nodes with tightest fit
            chosen = min(feasible, key=lambda i: (free[i], i))
        elif policy == "random":
            assert rng is not None
            chosen = rng.choice(feasible)
        else:
            raise ValueError(f"Unknown policy: {policy}")
        free[chosen] -= req

    free_total = sum(free)
    n8_avail = sum(1 for f in free if f == gpus_per_node)
    frag_gpus = free_total - n8_avail * gpus_per_node
    f8 = (frag_gpus / free_total) if free_total > 0 else 0.0
    return free_total, n8_avail, frag_gpus, f8


def cluster_fragmentation_static(
    num_nodes: int = 64,
    gpus_per_node: int = 8,
    mc_trials: int = 1000,
) -> List[Dict[str, float]]:
    """Sweep scattered 1-GPU and 2-GPU workloads on a 64x8 (512-GPU) cluster.

    For each occupancy level G_occ in {0, 32, 64, 128, 192, 256, 320, 384}:
      - At G_occ = 32: 32 x 1-GPU jobs (6.25% allocation)
      - At G_occ = 64: 64 x 1-GPU jobs (12.50% allocation)
      - For G_occ >= 128: mix of 1-GPU and 2-GPU jobs (1/3 of GPUs from 1-GPU
        jobs and 2/3 from 2-GPU jobs, e.g. at 192 GPUs: 64 x 1-GPU + 64 x 2-GPU).
        Exact integer split: n2 = (G_occ * 2) // 6 rounded so n1 + 2*n2 == G_occ.

    Source: Kubernetes NodeResourcesFit MostAllocated vs LeastAllocated
    (kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/).
    """
    total_gpus = num_nodes * gpus_per_node
    levels = [0, 32, 64, 128, 192, 256, 320, 384]
    rows: List[Dict[str, float]] = []

    for g_occ in levels:
        if g_occ <= 64:
            n1, n2 = g_occ, 0
        else:
            # Target 1:1 count ratio between 1-GPU and 2-GPU jobs (each pair = 3 GPUs)
            # Adjust remainder with 1-GPU jobs so sum == g_occ exactly
            n2 = g_occ // 3
            n1 = g_occ - 2 * n2
        # Interleave 2-GPU and 1-GPU arrivals deterministically (realistic arrival order)
        jobs: List[int] = []
        i1, i2 = n1, n2
        while i1 > 0 or i2 > 0:
            if i2 > 0:
                jobs.append(2)
                i2 -= 1
            if i1 > 0:
                jobs.append(1)
                i1 -= 1

        free_total = total_gpus - g_occ
        ideal_n8 = free_total // gpus_per_node

        _, sp_n8, sp_frag, sp_f8 = _place_static(num_nodes, gpus_per_node, jobs, "spread")
        _, bp_n8, bp_frag, bp_f8 = _place_static(num_nodes, gpus_per_node, jobs, "binpack")

        rng = random.Random(42 + g_occ)
        rnd_n8_sum = 0.0
        rnd_frag_sum = 0.0
        rnd_f8_sum = 0.0
        for _ in range(mc_trials):
            _, rn8, rfrag, rf8 = _place_static(num_nodes, gpus_per_node, jobs, "random", rng)
            rnd_n8_sum += rn8
            rnd_frag_sum += rfrag
            rnd_f8_sum += rf8

        rows.append({
            "g_occ": g_occ,
            "n1": n1,
            "n2": n2,
            "alloc_pct": 100.0 * g_occ / total_gpus,
            "free_total": free_total,
            "ideal_n8": ideal_n8,
            "spread_n8": sp_n8,
            "spread_frag": sp_frag,
            "spread_f8_pct": 100.0 * sp_f8,
            "random_n8": rnd_n8_sum / mc_trials,
            "random_frag": rnd_frag_sum / mc_trials,
            "random_f8_pct": 100.0 * (rnd_f8_sum / mc_trials),
            "binpack_n8": bp_n8,
            "binpack_frag": bp_frag,
            "binpack_f8_pct": 100.0 * bp_f8,
        })
    return rows


# ---------------------------------------------------------------------------
# 1b. Dynamic Churn Simulation: Spread vs Bin-packing vs FGD
# ---------------------------------------------------------------------------

@dataclass
class Job:
    job_id: int
    gpus: int
    cpus: int
    duration: int
    node: int = -1
    end_step: int = -1


def _node_stat_frag(
    free_gpu: int,
    free_cpu: int,
    workload_dist: List[Tuple[int, int, float]],
) -> float:
    """Expected fragmented GPUs on a single node per Weng et al. USENIX ATC '23 (FGD).

    For each job type m = (req_gpu, req_cpu) with probability p_m in workload M:
      - If the node cannot host m (free_gpu < req_gpu or free_cpu < req_cpu),
        all free_gpu on this node are counted as fragmented for m.
      - Otherwise 0 GPUs on this node are fragmented for m.
    F_n(M) = sum_{m in M} p_m * (free_gpu if node cannot fit m else 0).
    """
    if free_gpu == 0:
        return 0.0
    frag = 0.0
    for req_g, req_c, prob in workload_dist:
        if free_gpu < req_g or free_cpu < req_c:
            frag += prob * free_gpu
    return frag


def cluster_fragmentation_churn(
    num_nodes: int = 64,
    gpus_per_node: int = 8,
    cpus_per_node: int = 96,
    steps: int = 1200,
    warmup: int = 200,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """Simulate continuous arrivals & completions on a 64-node x 8-GPU cluster.

    Each node has 8 GPUs and 96 host CPU cores (12 cores/GPU).
    Mixed workload M (illustrative production mix inspired by Alibaba PAI ATC '23
    & multi-GPU training clusters):
      - 40%: 1-GPU CPU-heavy preprocessing/inference (1 GPU, 20 CPUs, dur 20..50)
      - 25%: 2-GPU fine-tuning/serving               (2 GPUs, 24 CPUs, dur 30..70)
      - 15%: 4-GPU mid-size training/serving         (4 GPUs, 40 CPUs, dur 40..90)
      - 20%: 8-GPU whole-node distributed training   (8 GPUs, 80 CPUs, dur 50..110)

    Notice that 1-GPU tasks request 20 CPUs/GPU (> 12 CPUs/GPU host ratio), so
    packing 4 x 1-GPU tasks onto one node consumes 80/96 CPUs, leaving 4 GPUs
    with only 16 CPUs — causing CPU-induced GPU stranding (Weng et al. ATC '23).

    Compares three scheduling policies on the exact same arrival stream:
      - 'spread':  LeastAllocated (maximize remaining GPU ratio)
      - 'binpack': MostAllocated (minimize remaining GPU count, GPU-weighted)
      - 'fgd':     Fragmentation Gradient Descent (minimize delta F_n(M))
    """
    workload_dist: List[Tuple[int, int, float]] = [
        (1, 20, 0.40),
        (2, 24, 0.25),
        (4, 40, 0.15),
        (8, 80, 0.20),
    ]
    dur_ranges = {
        1: (20, 50),
        2: (30, 70),
        4: (40, 90),
        8: (50, 110),
    }

    # GPU-demand-weighted distribution for FGD (each job class weighted by share of GPU demand)
    total_gpu_weight = sum(g * p for g, _, p in workload_dist)
    fgd_weights: List[Tuple[int, int, float]] = [
        (g, c, (g * p) / total_gpu_weight) for g, c, p in workload_dist
    ]

    # Pre-generate identical arrival stream for fair comparison
    rng = random.Random(seed)
    arrivals_per_step: List[List[Tuple[int, int, int]]] = []
    # Mean GPU demand per job = 0.4*1 + 0.25*2 + 0.15*4 + 0.2*8 = 3.1 GPUs
    # Mean duration ~ 55 steps -> 2.25 arrivals/step => offered load ~ 75%
    for _ in range(steps):
        n_arr = 0
        for _k in range(6):
            if rng.random() < 2.25 / 6.0:
                n_arr += 1
        step_jobs: List[Tuple[int, int, int]] = []
        for _j in range(n_arr):
            u = rng.random()
            cum = 0.0
            chosen_g, chosen_c = 1, 20
            for g, c, p in workload_dist:
                cum += p
                if u <= cum:
                    chosen_g, chosen_c = g, c
                    break
            d_lo, d_hi = dur_ranges[chosen_g]
            dur = rng.randint(d_lo, d_hi)
            step_jobs.append((chosen_g, chosen_c, dur))
        arrivals_per_step.append(step_jobs)

    results: Dict[str, Dict[str, float]] = {}
    total_gpus = num_nodes * gpus_per_node

    # Sub-pool split for 'subpool': nodes 0..33 (34 nodes) reserved for 8-GPU jobs,
    # nodes 34..63 (30 nodes) host 1/2/4-GPU jobs with bin-packing (8-GPU may overflow
    # onto clean nodes in 34..63 if 0..33 are full).
    dedicated_8gpu_nodes = 34

    for policy in ("spread", "binpack", "fgd", "subpool"):
        free_g = [gpus_per_node] * num_nodes
        free_c = [cpus_per_node] * num_nodes
        running: List[Job] = []
        pending: List[Job] = []
        jid = 0

        # Steady-state accumulators (steps >= warmup)
        samples = 0
        alloc_gpu_sum = 0.0
        free_gpu_sum = 0.0
        f8_frag_gpu_sum = 0.0
        f8_rate_sum = 0.0
        stat_frag_sum = 0.0
        stranded_gpu_sum = 0.0
        pending_8gpu_sum = 0.0
        total_8_arrived = 0
        immediate_8_scheduled = 0
        completed_8 = 0
        completed_all = 0
        wait_8_sum = 0
        wait_8_cnt = 0

        arr_step_map: Dict[int, int] = {}

        def try_place(job: Job) -> int:
            if policy == "subpool":
                if job.gpus == 8:
                    # Prefer dedicated 8-GPU pool first, then clean nodes in shared pool
                    cand = [
                        i for i in range(dedicated_8gpu_nodes)
                        if free_g[i] >= job.gpus and free_c[i] >= job.cpus
                    ]
                    if not cand:
                        cand = [
                            i for i in range(dedicated_8gpu_nodes, num_nodes)
                            if free_g[i] >= job.gpus and free_c[i] >= job.cpus
                        ]
                    return cand[0] if cand else -1
                # Small/mid jobs stay inside shared sub-pool (34..63) with bin-packing
                cand = [
                    i for i in range(dedicated_8gpu_nodes, num_nodes)
                    if free_g[i] >= job.gpus and free_c[i] >= job.cpus
                ]
                if not cand:
                    return -1
                return min(cand, key=lambda i: (free_g[i], free_c[i], i))

            feasible = [
                i for i in range(num_nodes)
                if free_g[i] >= job.gpus and free_c[i] >= job.cpus
            ]
            if not feasible:
                return -1
            if policy == "spread":
                return max(feasible, key=lambda i: (free_g[i], free_c[i], -i))
            if policy == "binpack":
                return min(feasible, key=lambda i: (free_g[i], free_c[i], i))
            if policy == "fgd":
                def delta_frag(i: int) -> Tuple[float, int, int]:
                    before = _node_stat_frag(free_g[i], free_c[i], fgd_weights)
                    after = _node_stat_frag(
                        free_g[i] - job.gpus, free_c[i] - job.cpus, fgd_weights
                    )
                    return (after - before, free_g[i] - job.gpus, i)
                return min(feasible, key=delta_frag)
            raise ValueError(policy)

        for t in range(steps):
            # 1. Complete finished jobs
            still_running: List[Job] = []
            for job in running:
                if job.end_step <= t:
                    free_g[job.node] += job.gpus
                    free_c[job.node] += job.cpus
                    if t >= warmup:
                        completed_all += 1
                        if job.gpus == 8:
                            completed_8 += 1
                else:
                    still_running.append(job)
            running = still_running

            # 2. Enqueue new arrivals
            new_jobs: List[Job] = []
            for g, c, dur in arrivals_per_step[t]:
                jid += 1
                jb = Job(job_id=jid, gpus=g, cpus=c, duration=dur)
                arr_step_map[jid] = t
                new_jobs.append(jb)
                if t >= warmup and g == 8:
                    total_8_arrived += 1

            # Combine pending (FIFO with backfill up to queue cap 200 to prevent runaway)
            queue = pending + new_jobs
            next_pending: List[Job] = []
            for jb in queue:
                node = try_place(jb)
                if node >= 0:
                    free_g[node] -= jb.gpus
                    free_c[node] -= jb.cpus
                    jb.node = node
                    jb.end_step = t + jb.duration
                    running.append(jb)
                    if t >= warmup and jb.gpus == 8:
                        w = t - arr_step_map[jb.job_id]
                        wait_8_sum += w
                        wait_8_cnt += 1
                        if w == 0:
                            immediate_8_scheduled += 1
                else:
                    # Drop stale pending beyond cap 200 (simulated queue timeout)
                    if len(next_pending) < 200:
                        next_pending.append(jb)
            pending = next_pending

            # 3. Record steady-state metrics
            if t >= warmup:
                samples += 1
                ft = sum(free_g)
                alloc_gpu_sum += total_gpus - ft
                free_gpu_sum += ft
                n8 = sum(1 for fg, fc in zip(free_g, free_c) if fg == 8 and fc >= 80)
                f8_fg = ft - 8 * n8
                f8_frag_gpu_sum += f8_fg
                f8_rate_sum += (f8_fg / ft) if ft > 0 else 0.0
                stat_frag_sum += sum(
                    _node_stat_frag(free_g[i], free_c[i], workload_dist)
                    for i in range(num_nodes)
                )
                # Stranded GPUs: free GPUs on nodes with < 20 free CPUs (cannot fit even 1-GPU job)
                stranded_gpu_sum += sum(
                    free_g[i] for i in range(num_nodes) if free_g[i] > 0 and free_c[i] < 20
                )
                pending_8gpu_sum += sum(1 for jb in pending if jb.gpus == 8)

        avg_alloc_gpu = alloc_gpu_sum / samples
        avg_free_gpu = free_gpu_sum / samples
        avg_f8_frag_gpu = f8_frag_gpu_sum / samples
        avg_f8_pct = 100.0 * (f8_rate_sum / samples)
        avg_stat_frag = stat_frag_sum / samples
        avg_stranded = stranded_gpu_sum / samples
        results[policy] = {
            "alloc_pct": 100.0 * avg_alloc_gpu / total_gpus,
            "avg_free_gpus": avg_free_gpu,
            "unalloc_pct": 100.0 * avg_free_gpu / total_gpus,
            "avg_f8_frag_gpus": avg_f8_frag_gpu,
            "avg_f8_pct": avg_f8_pct,
            "avg_stat_frag_gpus": avg_stat_frag,
            "avg_stranded_gpus": avg_stranded,
            "avg_pending_8gpu": pending_8gpu_sum / samples,
            "total_8_arrived": total_8_arrived,
            "immediate_8_pct": 100.0 * immediate_8_scheduled / max(1, total_8_arrived),
            "avg_wait_8_steps": wait_8_sum / max(1, wait_8_cnt),
            "completed_8": completed_8,
            "completed_all": completed_all,
        }
    return results


# ---------------------------------------------------------------------------
# 2. A100 80GB SXM / H100 80GB SXM MIG 7x8 Hardware Geometry Arithmetic
# ---------------------------------------------------------------------------

def mig_geometry_analysis() -> List[Dict[str, object]]:
    """Compute SM, HBM capacity, HBM bandwidth, and L2 utilization for MIG layouts.

    Hardware reference (official NVIDIA specifications & MIG User Guide Table 13/15):
      - Geometry on both A100 80GB and H100 80GB:
        7 compute slices (SMs in 1/7 units), 8 memory slices (HBM/BW/L2 in 1/8 units).
      - Nominal HBM capacity: 80 GB (decimal; on-host nvidia-smi reports ~79.65 GiB / 81,559 MiB).
      - Peak HBM bandwidth:
          A100 80GB SXM: 2,039 GB/s  (HBM2e; PCIe is 1,935 GB/s)
          H100 80GB SXM: 3,350 GB/s  (3.35 TB/s HBM3)
      - Profile fractions from NVIDIA MIG User Guide Table 13 (H100 80GB) & Table 15 (A100):
          1g.10gb : 1/7 SM, 1/8 Mem, 1/8 L2 (max 7)
          1g.20gb : 1/7 SM, 2/8 Mem, 1/8 L2 on H100 / 2/8 L2 on A100 (max 4)
          2g.20gb : 2/7 SM, 2/8 Mem, 2/8 L2 (max 3)
          3g.40gb : 3/7 SM, 4/8 Mem, 4/8 L2 (max 2)
          4g.40gb : 4/7 SM, 4/8 Mem, 4/8 L2 (max 1)
          7g.80gb : 7/7 SM, 8/8 Mem, 8/8 L2 (max 1)
    """
    a100_bw = 2039.0  # GB/s
    h100_bw = 3350.0  # GB/s
    hbm_gb = 80.0     # Nominal GB (8 memory slices x 10 GB)

    # (label, instances, sm_slices_used, mem_slices_used, h100_l2_slices, a100_l2_slices)
    configs = [
        ("7 x 1g.10gb", 7, 7, 7, 7, 7),
        ("4 x 1g.20gb", 4, 4, 8, 4, 8),
        ("3 x 2g.20gb", 3, 6, 6, 6, 6),
        ("3 x 2g.20gb + 1 x 1g.10gb", 4, 7, 7, 7, 7),
        ("2 x 3g.40gb", 2, 6, 8, 8, 8),
        ("1 x 4g.40gb + 1 x 3g.40gb", 2, 7, 8, 8, 8),
        ("1 x 7g.80gb (整卡 MIG)", 1, 7, 8, 8, 8),
    ]

    rows: List[Dict[str, object]] = []
    for name, inst, sm_s, mem_s, l2_h, l2_a in configs:
        sm_pct = 100.0 * sm_s / 7.0
        sm_loss_pct = 100.0 - sm_pct
        mem_pct = 100.0 * mem_s / 8.0
        mem_loss_pct = 100.0 - mem_pct
        used_gb = hbm_gb * mem_s / 8.0
        lost_gb = hbm_gb - used_gb
        a100_used_bw = a100_bw * mem_s / 8.0
        a100_lost_bw = a100_bw - a100_used_bw
        h100_used_bw = h100_bw * mem_s / 8.0
        h100_lost_bw = h100_bw - h100_used_bw
        rows.append({
            "config": name,
            "instances": inst,
            "sm_frac": f"{sm_s}/7",
            "sm_pct": sm_pct,
            "sm_loss_pct": sm_loss_pct,
            "mem_frac": f"{mem_s}/8",
            "mem_pct": mem_pct,
            "mem_loss_pct": mem_loss_pct,
            "used_gb": used_gb,
            "lost_gb": lost_gb,
            "a100_bw_used": a100_used_bw,
            "a100_bw_lost": a100_lost_bw,
            "h100_bw_used": h100_used_bw,
            "h100_bw_lost": h100_lost_bw,
            "h100_l2_pct": 100.0 * l2_h / 8.0,
            "a100_l2_pct": 100.0 * l2_a / 8.0,
        })
    return rows


# ---------------------------------------------------------------------------
# 3. Illustrative MPS vs Time-Slicing Single-GPU Sharing Model
# ---------------------------------------------------------------------------

def mps_vs_timeslicing_model() -> List[Dict[str, float]]:
    """Illustrative VRAM static overhead & burst latency model on 1 x H100 80GB.

    Caliber:
      - Budget base: 80.0 GiB (H100 80GB on-host nvidia-smi ~81,559 MiB ≈ 79.65 GiB).
      - Workload per inference replica (e.g., 2B-3B model / encoder service):
          weights = 4.00 GiB, activation + KV buffer = 1.50 GiB -> 5.50 GiB net.
      - Static CUDA context overhead (illustrative):
          * Time-Slicing: each pod creates an independent full CUDA context
            (0.85 GiB/replica for CUDA runtime, cuBLAS/cuDNN handles & context storage).
            Total_VRAM_TS(N) = N * (5.50 + 0.85) = 6.35 * N GiB.
          * MPS (with CUDA_MPS_ACTIVE_THREAD_PERCENTAGE = floor(100/N)):
            NVIDIA MPS docs note client context storage scales down with active thread
            percentage. Model: shared MPS server 0.30 GiB + per-client context
            (0.20 + 0.65 / N) GiB -> Total_VRAM_MPS(N) = 0.30 + N * (5.50 + 0.20 + 0.65 / N)
            = 0.95 + 5.70 * N GiB.
      - Burst P99 latency model (illustrative, all N co-located replicas active):
          * Single-replica pure compute duration T_0 = 8.0 ms, saturating u_single = 20%
            of H100 SMs (consistent with low single-instance SM usage in inference/dev).
          * Time-Slicing: quantum q = 2.0 ms (K = T_0 / q = 4 quanta/req), context-switch
            + L2 cache flush penalty delta_cs = 0.25 ms per switch.
            For N = 1: T_ts(1) = 8.00 ms.
            For N >= 2: worst-case (P99) completion across N interleaved replicas:
              T_ts(N) = N * T_0 + (N * K - 1) * delta_cs.
            Aggregate throughput = N / (T_ts(N) / 1000) req/s.
          * MPS (spatial concurrency): overlaps up to 1/u_single = 5 replicas on idle SMs,
            with alpha_mem = 4% HBM/L2 contention per extra active replica and t_ipc = 0.15 ms
            client-server IPC overhead (for N >= 2):
              T_mps(1) = 8.00 ms
              T_mps(N) = T_0 * max(1.0, N * u_single) * (1 + alpha_mem * (N - 1)) + t_ipc.
    """
    vram_cap = 80.0
    net_per_rep = 5.50
    ts_ctx = 0.85
    mps_srv = 0.30
    mps_ctx_base = 0.20
    mps_ctx_scale = 0.65

    t0 = 8.0
    q = 2.0
    k_quanta = int(t0 / q)  # 4
    delta_cs = 0.25
    u_single = 0.20
    alpha_mem = 0.04
    t_ipc = 0.15

    ns = [1, 2, 4, 6, 8, 10, 12, 13, 14, 16]
    rows: List[Dict[str, float]] = []
    for n in ns:
        ts_vram = n * (net_per_rep + ts_ctx)
        ts_overhead = n * ts_ctx
        mps_vram = mps_srv + n * (net_per_rep + mps_ctx_base + mps_ctx_scale / n)
        mps_overhead = mps_srv + n * (mps_ctx_base + mps_ctx_scale / n)

        if n == 1:
            ts_lat = t0
            mps_lat = t0
        else:
            ts_lat = n * t0 + (n * k_quanta - 1) * delta_cs
            mps_lat = t0 * max(1.0, n * u_single) * (1.0 + alpha_mem * (n - 1)) + t_ipc

        ts_qps = n / (ts_lat / 1000.0)
        mps_qps = n / (mps_lat / 1000.0)
        rows.append({
            "n": n,
            "ts_vram": ts_vram,
            "ts_overhead": ts_overhead,
            "ts_oom": 1.0 if ts_vram > vram_cap else 0.0,
            "mps_vram": mps_vram,
            "mps_overhead": mps_overhead,
            "mps_oom": 1.0 if mps_vram > vram_cap else 0.0,
            "vram_saved": ts_vram - mps_vram,
            "ts_lat_ms": ts_lat,
            "mps_lat_ms": mps_lat,
            "speedup": ts_lat / mps_lat,
            "ts_qps": ts_qps,
            "mps_qps": mps_qps,
        })
    return rows


def main() -> None:
    print("=" * 96)
    print("1a. Static 64-Node x 8-GPU (512-GPU) Placement Sweep: Spread vs Random vs Bin-packing")
    print("=" * 96)
    print(
        f"{'Occ':>4} {'Alloc%':>7} {'Free':>4} {'Ideal8':>6} | "
        f"{'Sp_N8':>5} {'Sp_Frag':>7} {'Sp_F8%':>7} | "
        f"{'Rnd_N8':>6} {'Rnd_F8%':>7} | "
        f"{'BP_N8':>5} {'BP_Frag':>7} {'BP_F8%':>7}"
    )
    for r in cluster_fragmentation_static():
        print(
            f"{r['g_occ']:4.0f} {r['alloc_pct']:6.1f}% {r['free_total']:4.0f} {r['ideal_n8']:6.0f} | "
            f"{r['spread_n8']:5.0f} {r['spread_frag']:7.0f} {r['spread_f8_pct']:6.1f}% | "
            f"{r['random_n8']:6.1f} {r['random_f8_pct']:6.1f}% | "
            f"{r['binpack_n8']:5.0f} {r['binpack_frag']:7.0f} {r['binpack_f8_pct']:6.1f}%"
        )

    print("\n" + "=" * 96)
    print("1b. Dynamic Churn Simulation (64 Nodes x 8 GPUs, 96 CPUs/Node, 1000 Steady-State Steps)")
    print("=" * 96)
    churn = cluster_fragmentation_churn()
    print(
        f"{'Policy':<10} {'Alloc%':>7} {'Unalloc':>8} {'F8_Frag':>8} {'F8%':>7} "
        f"{'FGD_Stat':>9} {'Stranded':>9} {'Pend8':>6} {'Imm8%':>7} {'Wait8':>7} {'Done8':>6}"
    )
    for pol in ("spread", "binpack", "fgd", "subpool"):
        c = churn[pol]
        print(
            f"{pol:<10} {c['alloc_pct']:6.1f}% {c['avg_free_gpus']:7.1f}  {c['avg_f8_frag_gpus']:7.1f}  "
            f"{c['avg_f8_pct']:6.1f}% {c['avg_stat_frag_gpus']:9.1f} {c['avg_stranded_gpus']:9.1f} "
            f"{c['avg_pending_8gpu']:6.2f} {c['immediate_8_pct']:6.1f}% {c['avg_wait_8_steps']:7.2f} "
            f"{c['completed_8']:6d}"
        )

    print("\n" + "=" * 96)
    print("2. A100 80GB SXM (2,039 GB/s) & H100 80GB SXM (3,350 GB/s) MIG 7x8 Geometry Analysis")
    print("=" * 96)
    print(
        f"{'Config':<26} {'Inst':>4} {'SM':>4} {'SM%':>6} {'HBM':>4} {'HBM%':>6} "
        f"{'UsedGB':>6} {'LostGB':>6} {'A100_LostBW':>11} {'H100_LostBW':>11}"
    )
    for m in mig_geometry_analysis():
        print(
            f"{m['config']:<26} {m['instances']:4d} {m['sm_frac']:>4} {m['sm_pct']:5.1f}% "
            f"{m['mem_frac']:>4} {m['mem_pct']:5.1f}% {m['used_gb']:6.1f} {m['lost_gb']:6.1f} "
            f"{m['a100_bw_lost']:10.1f}  {m['h100_bw_lost']:10.1f}"
        )

    print("\n" + "=" * 96)
    print("3. Illustrative H100 80GB Sharing: Time-Slicing vs MPS (N = 1..16 Replicas)")
    print("=" * 96)
    print(
        f"{'N':>2} | {'TS_VRAM':>7} {'TS_OH':>6} {'OOM':>3} | "
        f"{'MPS_VRAM':>8} {'MPS_OH':>6} {'OOM':>3} {'Save':>5} | "
        f"{'TS_P99':>7} {'MPS_P99':>7} {'Ratio':>6} | {'TS_QPS':>6} {'MPS_QPS':>7}"
    )
    for s in mps_vs_timeslicing_model():
        print(
            f"{s['n']:2.0f} | {s['ts_vram']:6.2f}G {s['ts_overhead']:5.2f}G {'YES' if s['ts_oom'] else ' no':>3} | "
            f"{s['mps_vram']:7.2f}G {s['mps_overhead']:5.2f}G {'YES' if s['mps_oom'] else ' no':>3} {s['vram_saved']:4.2f}G | "
            f"{s['ts_lat_ms']:6.1f}ms {s['mps_lat_ms']:6.1f}ms {s['speedup']:5.2f}x | "
            f"{s['ts_qps']:6.1f} {s['mps_qps']:7.1f}"
        )


if __name__ == "__main__":
    main()
