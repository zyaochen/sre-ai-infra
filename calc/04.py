#!/usr/bin/env python3
"""Reproducible arithmetic for AI-04: Tidal Elasticity and Train-Infer Colocation.

Only uses Python standard library. Run directly to reproduce every table,
number, and chart value cited in book/04-train-infer-colocation.md.
"""

import math


def _bimodal_demand_ratio(hour: int, peak_valley_ratio: float) -> float:
    """Return normalized diurnal inference load in [1/PVR, 1.0] for hour 0..23.

    Two Gaussian peaks (11:00 work peak, 21:00 evening peak) over a constant
    nighttime floor, calibrated so max = 1.0 and min = 1.0 / peak_valley_ratio.
    """
    raw_vals = []
    for h in range(24):
        d1 = min(abs(h - 11), 24 - abs(h - 11))
        d2 = min(abs(h - 21), 24 - abs(h - 21))
        v = 0.88 * math.exp(-0.5 * (d1 / 3.2) ** 2) + 1.00 * math.exp(-0.5 * (d2 / 3.4) ** 2)
        raw_vals.append(v)
    lo, hi = min(raw_vals), max(raw_vals)
    norm = (raw_vals[hour] - lo) / (hi - lo)
    floor = 1.0 / peak_valley_ratio
    return floor + (1.0 - floor) * norm


def tidal_cluster_economics(
    total_nodes: int = 256,
    peak_demand_nodes: float = 204.0,
    gpus_per_node: int = 8,
    peak_valley_ratio: float = 3.6,
    headroom_pct: float = 0.15,
    gpu_hour_usd: float = 3.00,
    flip_roundtrip_min: float = 4.0,
    train_overhead_ratio: float = 0.05,
    min_loan_hours: int = 2,
) -> dict:
    """Compute 24h diurnal GPU utilization and cost savings under tidal node loaning.

    Fixed cluster size: total_nodes (256 x 8xH100 = 2,048 GPUs) sized for peak demand
    (204 nodes) plus up to 25% peak headroom (204 * 1.25 = 255 <= 256).
    Tidal policy: loan idle whole nodes whose contiguous idle run >= min_loan_hours to
    offline training/eval jobs, deducting round-trip node role flip time and training
    checkpoint/startup overhead.
    """
    hourly = []
    for h in range(24):
        ratio = _bimodal_demand_ratio(h, peak_valley_ratio)
        demand = peak_demand_nodes * ratio
        reserved = min(total_nodes, math.ceil(demand * (1.0 + headroom_pct)))
        idle_nodes = max(0, total_nodes - reserved)
        hourly.append({
            "hour": h,
            "demand_nodes": demand,
            "reserved_nodes": reserved,
            "idle_nodes": idle_nodes,
        })

    total_loaned_node_hours = 0.0
    total_flips = 0
    hourly_loaned = [0] * 24

    for k in range(total_nodes):
        mask = [1 if k >= row["reserved_nodes"] else 0 for row in hourly]
        if all(mask):
            for h in range(24):
                hourly_loaned[h] += 1
            total_loaned_node_hours += 24.0
            continue
        if not any(mask):
            continue
        first_zero = mask.index(0)
        rotated = mask[first_zero:] + mask[:first_zero]
        i = 0
        while i < 24:
            if rotated[i] == 1:
                j = i
                while j < 24 and rotated[j] == 1:
                    j += 1
                run_len = j - i
                if run_len >= min_loan_hours:
                    total_flips += 1
                    total_loaned_node_hours += run_len
                    for pos in range(i, j):
                        orig_h = (pos + first_zero) % 24
                        hourly_loaned[orig_h] += 1
                i = j
            else:
                i += 1

    for h in range(24):
        hourly[h]["loaned_nodes"] = hourly_loaned[h]

    total_gpu_hours = total_nodes * gpus_per_node * 24.0
    infer_demand_gpu_hours = sum(r["demand_nodes"] for r in hourly) * gpus_per_node
    infer_reserved_gpu_hours = sum(r["reserved_nodes"] for r in hourly) * gpus_per_node
    raw_idle_gpu_hours = total_gpu_hours - infer_demand_gpu_hours

    flip_loss_gpu_hours = total_flips * (flip_roundtrip_min / 60.0) * gpus_per_node
    raw_loaned_gpu_hours = total_loaned_node_hours * gpus_per_node
    net_train_gpu_hours = (raw_loaned_gpu_hours - flip_loss_gpu_hours) * (1.0 - train_overhead_ratio)

    util_dedicated = infer_demand_gpu_hours / total_gpu_hours
    util_tidal = (infer_demand_gpu_hours + net_train_gpu_hours) / total_gpu_hours
    equiv_train_gpus = net_train_gpu_hours / 24.0
    daily_idle_cost_usd = raw_idle_gpu_hours * gpu_hour_usd
    daily_savings_usd = net_train_gpu_hours * gpu_hour_usd
    annual_savings_usd = daily_savings_usd * 365.0

    return {
        "total_nodes": total_nodes,
        "peak_demand_nodes": peak_demand_nodes,
        "total_gpus": total_nodes * gpus_per_node,
        "peak_valley_ratio": peak_valley_ratio,
        "headroom_pct": headroom_pct,
        "hourly": hourly,
        "total_gpu_hours": total_gpu_hours,
        "infer_demand_gpu_hours": infer_demand_gpu_hours,
        "infer_reserved_gpu_hours": infer_reserved_gpu_hours,
        "raw_idle_gpu_hours": raw_idle_gpu_hours,
        "total_flips": total_flips,
        "flip_loss_gpu_hours": flip_loss_gpu_hours,
        "raw_loaned_gpu_hours": raw_loaned_gpu_hours,
        "net_train_gpu_hours": net_train_gpu_hours,
        "net_train_share_of_cluster": net_train_gpu_hours / total_gpu_hours,
        "util_dedicated": util_dedicated,
        "util_tidal": util_tidal,
        "equiv_train_gpus": equiv_train_gpus,
        "daily_idle_cost_usd": daily_idle_cost_usd,
        "daily_savings_usd": daily_savings_usd,
        "annual_savings_usd": annual_savings_usd,
    }


def _exact_periodic_ettr(mtbf_min: float, tau_min: float, delta_min: float, restart_min: float) -> float:
    """Exact renewal-theory ETTR under Poisson interruptions with periodic checkpointing.

    Each checkpoint interval requires tau_min useful compute + delta_min checkpoint write.
    Expected wall time to complete one tau_min interval is:
        E[T] = (mtbf_min + restart_min) * (exp((tau_min + delta_min) / mtbf_min) - 1)
    """
    tc = tau_min + delta_min
    x = tc / mtbf_min
    if x > 50.0:
        return 0.0
    expected_wall = (mtbf_min + restart_min) * math.expm1(x)
    return tau_min / expected_wall


def _graceful_notice_ettr(
    spot_mtbf_min: float,
    hw_mtbf_min: float,
    flush_min: float = 1.5,
    restart_min: float = 6.0,
    step_loss_min: float = 0.25,
    safety_ckpt_tau_min: float = 60.0,
    safety_ckpt_delta_min: float = 2.0,
) -> float:
    """ETTR when cloud notice (e.g. AWS 120s) allows graceful state flush on Spot reclaim.

    Uses the same 60-min safety checkpoint cadence as on-demand baseline for unannounced
    hardware faults (hw_mtbf_min), while planned Spot notices incur only flush + restart
    + 1 in-flight step instead of losing tau/2 rework.
    """
    hw_ettr = _exact_periodic_ettr(hw_mtbf_min, safety_ckpt_tau_min, safety_ckpt_delta_min, restart_min)
    spot_downtime = flush_min + restart_min + step_loss_min
    spot_avail = spot_mtbf_min / (spot_mtbf_min + spot_downtime)
    return hw_ettr * spot_avail


def spot_ettr_and_breakeven(spot_price_ratio: float = 0.30) -> dict:
    """Compute Spot GPU ETTR, on-demand price breakeven, and flush-window feasibility.

    Compares:
    - Single-node 8-GPU elastic job (N=1) vs 8-node 64-GPU synchronous job (N=8)
      vs 16-node 128-GPU synchronous job (N=16), where M_job = M_node / N.
    - Blind periodic checkpointing (tau=30 min, delta=2 min, R=6 min) vs
      Graceful notice checkpointing (120 s window, flush=1.5 min, R=6 min, step_loss=0.25 min).
    - On-demand baseline: hardware node MTBF = 720 h (30 days), tau = 60 min, delta = 2 min, R = 6 min.
    """
    tau_blind = 30.0
    delta = 2.0
    restart = 6.0
    hw_node_mtbf_min = 720.0 * 60.0

    ettr_od = {}
    for n_nodes in (1, 8, 16):
        ettr_od[n_nodes] = _exact_periodic_ettr(hw_node_mtbf_min / n_nodes, 60.0, delta, restart)

    mtbf_hours_list = [4, 8, 12, 24, 48, 72]
    tables = {}
    for n_nodes in (1, 8, 16):
        rows = []
        hw_job_min = hw_node_mtbf_min / n_nodes
        for m_h in mtbf_hours_list:
            m_job_h = m_h / n_nodes
            m_job_min = m_job_h * 60.0
            # Combined failure rate for blind mode (spot + hardware)
            comb_min = 1.0 / (1.0 / m_job_min + 1.0 / hw_job_min)
            ettr_b = _exact_periodic_ettr(comb_min, tau_blind, delta, restart)
            ettr_g = _graceful_notice_ettr(m_job_min, hw_job_min)
            be_b = ettr_b / ettr_od[n_nodes]
            be_g = ettr_g / ettr_od[n_nodes]
            save_b = 1.0 - (spot_price_ratio / be_b) if be_b > 0 else -1.0
            save_g = 1.0 - (spot_price_ratio / be_g) if be_g > 0 else -1.0
            rows.append({
                "node_mtbf_h": m_h,
                "job_mtbf_h": m_job_h,
                "ettr_blind": ettr_b,
                "ettr_graceful": ettr_g,
                "breakeven_blind": be_b,
                "breakeven_graceful": be_g,
                "net_saving_30pct_blind": save_b,
                "net_saving_30pct_graceful": save_g,
            })
        tables[n_nodes] = rows

    # State flush time vs cloud notice window (30s GCP/Azure default vs 120s AWS/GCP extended)
    gib_to_gb = (1024 ** 3) / (1000 ** 3)
    flush_cases = []
    scenarios = [
        ("单节点增量状态 (20 GiB)", 20.0),
        ("TP=4 70B 推理权重/状态 (131.42 GiB)", 131.42),
        ("8 卡节点完整优化器状态 (160 GiB)", 160.0),
    ]
    links = [
        ("10 Gbps 网卡 (1.25 GB/s)", 1.25),
        ("25 Gbps 网卡 (3.125 GB/s)", 3.125),
        ("100 Gbps 网卡 (12.5 GB/s)", 12.5),
        ("本地 NVMe RAID (20.0 GB/s)", 20.0),
    ]
    for s_name, size_gib in scenarios:
        size_gb = size_gib * gib_to_gb
        times = {}
        for l_name, bw_gbs in links:
            times[l_name] = size_gb / bw_gbs
        flush_cases.append({"scenario": s_name, "size_gib": size_gib, "times_s": times})

    return {
        "ettr_od": ettr_od,
        "spot_price_ratio": spot_price_ratio,
        "tables": tables,
        "flush_cases": flush_cases,
    }


def node_role_flip_budget(
    model_weights_gib: float = 131.42,
    ramp_rate_pct_per_min: float = 1.8,
) -> dict:
    """Break down node role-flip latency (Inference <-> Training) on an 8xH100 node.

    Model baseline: Llama 3.1 70B BF16 (131.42 GiB = 141.11 GB, aligned with AI-09).
    Compares cold path (remote image/object store over 25 Gbps) vs warm path
    (pre-staged container image, local NVMe/Host RAM cache over PCIe Gen5 effective 40 GB/s,
    and async training preemption).
    """
    weights_gb = model_weights_gib * (1024 ** 3) / (1000 ** 3)  # 141.11 GB

    reclaim_cold_steps = [
        ("等待训练同步写远端检查点", 90.0),
        ("销毁训练容器与清理显存/健康快检", 8.0),
        ("对象存储 25 Gbps 拉取 131.42 GiB 权重", weights_gb / 3.125),  # 45.2 s
        ("完整 CUDA Graph 捕获与 KV 池初始化", 25.0),
        ("推理探针与流量预热", 10.0),
    ]
    reclaim_warm_steps = [
        ("异步内存快照/立即驱逐训练进程", 10.0),
        ("显存释放与轻量健康快检", 4.0),
        ("主机内存/NVMe 经 PCIe Gen5 (40 GB/s) 直载权重", weights_gb / 40.0),  # 3.5 s
        ("精简 CUDA Graph 捕获与 KV 池初始化", 10.0),
        ("推理探针与流量预热", 3.0),
    ]

    loan_cold_steps = [
        ("网关摘流与在途长尾生成排空 (上限)", 90.0),
        ("卸载推理权重与释放显存", 6.0),
        ("拉取训练镜像与挂载远程 200 GiB 检查点 (25 Gbps)", 25.0 + (200.0 * 1.073741824) / 3.125),
        ("NCCL 建环与训练首步预热", 15.0),
    ]
    loan_warm_steps = [
        ("网关摘流与在途长尾排空 (优雅切移)", 45.0),
        ("卸载推理权重与释放显存", 4.0),
        ("本地预置镜像 + 本地 NVMe/并行存储载入 200 GiB (20 GB/s)", 5.0 + (200.0 * 1.073741824) / 20.0),
        ("NCCL 建环与训练首步预热", 12.0),
    ]

    reclaim_cold_total = sum(t for _, t in reclaim_cold_steps)
    reclaim_warm_total = sum(t for _, t in reclaim_warm_steps)
    loan_cold_total = sum(t for _, t in loan_cold_steps)
    loan_warm_total = sum(t for _, t in loan_warm_steps)

    extra_buffer_cold_pct = (reclaim_cold_total / 60.0) * ramp_rate_pct_per_min
    extra_buffer_warm_pct = (reclaim_warm_total / 60.0) * ramp_rate_pct_per_min

    return {
        "weights_gib": model_weights_gib,
        "weights_gb": weights_gb,
        "reclaim_cold_steps": reclaim_cold_steps,
        "reclaim_cold_total_s": reclaim_cold_total,
        "reclaim_warm_steps": reclaim_warm_steps,
        "reclaim_warm_total_s": reclaim_warm_total,
        "loan_cold_steps": loan_cold_steps,
        "loan_cold_total_s": loan_cold_total,
        "loan_warm_steps": loan_warm_steps,
        "loan_warm_total_s": loan_warm_total,
        "ramp_rate_pct_per_min": ramp_rate_pct_per_min,
        "extra_buffer_cold_pct": extra_buffer_cold_pct,
        "extra_buffer_warm_pct": extra_buffer_warm_pct,
    }


def colocation_interference_bounds() -> dict:
    """Quantify hard boundaries for same-GPU and same-node train/infer colocation.

    Hardware baseline: H100 SXM 80GB (80.0 GiB budget basis aligned with AI-09,
    0.90 cap = 72.0 GiB; PCIe Gen5 x16 effective 50.0 GB/s; HBM3 3.35 TB/s).
    Inference baseline: Llama 3.1 70B BF16 TP=4, 64 concurrent 4K Decode requests
    with step latency 26.2 ms (from AI-09: 2.0 ms fixed overhead + 24.2 ms memory-bound).
    """
    hbm_budget_gib = 80.0
    hbm_usable_gib = hbm_budget_gib * 0.90  # 72.0 GiB
    infer_weight_gib = 131.42 / 4.0         # 32.855 GiB
    infer_runtime_gib = 4.00
    infer_min_kv_gib = 24.00
    infer_total_gib = infer_weight_gib + infer_runtime_gib + infer_min_kv_gib
    spare_hbm_gib = hbm_usable_gib - infer_total_gib

    train_7b_adamw_gib = (7.0e9 * 16.0) / (1024 ** 3)  # 104.31 GiB
    train_7b_lora_gib = 18.5
    eval_small_gib = 6.0

    pcie_eff_gbs = 50.0
    kv_offload_gib = 1.25
    kv_offload_gb = kv_offload_gib * (1024 ** 3) / (1000 ** 3)  # 1.342 GB
    pcie_contention = []
    for train_pcie_gbs in [0.0, 15.0, 30.0, 40.0]:
        rem_bw = pcie_eff_gbs - train_pcie_gbs
        xfer_ms = (kv_offload_gb / rem_bw) * 1000.0
        slowdown = pcie_eff_gbs / rem_bw
        pcie_contention.append({
            "train_pcie_gbs": train_pcie_gbs,
            "infer_rem_gbs": rem_bw,
            "xfer_ms": xfer_ms,
            "slowdown": slowdown,
        })

    base_fixed_ms = 2.0
    base_mem_ms = 24.2
    base_step_ms = base_fixed_ms + base_mem_ms

    itl_scenarios = []
    configs = [
        ("纯在线推理基线 (独占卡)", 0.0, 0.0),
        ("MPS SM 70/30 + 轻度 HBM 争抢 (15% 带宽)", 0.15, 0.0),
        ("MPS SM 70/30 + 重度 HBM 争抢 (35% 带宽)", 0.35, 0.0),
        ("无切分同卡混部 + 15 ms 后台 GEMM Kernel", 0.25, 15.0),
        ("无切分同卡混部 + 30 ms 后台 GEMM Kernel", 0.35, 30.0),
        ("无切分同卡混部 + 60 ms 后台大算子/AllReduce", 0.35, 60.0),
    ]
    for label, hbm_loss, kernel_block_ms in configs:
        eff_mem_ms = base_mem_ms / (1.0 - hbm_loss)
        p99_itl_ms = base_fixed_ms + eff_mem_ms + kernel_block_ms
        ratio = p99_itl_ms / base_step_ms
        itl_scenarios.append({
            "label": label,
            "hbm_loss": hbm_loss,
            "kernel_block_ms": kernel_block_ms,
            "p99_itl_ms": p99_itl_ms,
            "ratio_vs_base": ratio,
        })

    return {
        "hbm_budget_gib": hbm_budget_gib,
        "hbm_usable_gib": hbm_usable_gib,
        "infer_weight_gib": infer_weight_gib,
        "infer_runtime_gib": infer_runtime_gib,
        "infer_min_kv_gib": infer_min_kv_gib,
        "infer_total_gib": infer_total_gib,
        "spare_hbm_gib": spare_hbm_gib,
        "train_7b_adamw_gib": train_7b_adamw_gib,
        "train_7b_lora_gib": train_7b_lora_gib,
        "eval_small_gib": eval_small_gib,
        "pcie_eff_gbs": pcie_eff_gbs,
        "kv_offload_gib": kv_offload_gib,
        "pcie_contention": pcie_contention,
        "base_step_ms": base_step_ms,
        "itl_scenarios": itl_scenarios,
    }


if __name__ == "__main__":
    print("=== 1. 24h Tidal Cluster Economics (256 x 8xH100 = 2,048 GPUs, peak demand = 204 nodes) ===")
    t_main = tidal_cluster_economics()
    print(f"Total GPU-hours/day        : {t_main['total_gpu_hours']:,.1f}")
    print(f"Infer demand GPU-hours/day : {t_main['infer_demand_gpu_hours']:,.1f}")
    print(f"Infer reserved GPU-h/day   : {t_main['infer_reserved_gpu_hours']:,.1f}")
    print(f"Raw idle GPU-hours/day     : {t_main['raw_idle_gpu_hours']:,.1f}")
    print(f"Dedicated utilization      : {t_main['util_dedicated']*100:.1f}%")
    print(f"Node flips/day             : {t_main['total_flips']}")
    print(f"Flip loss GPU-hours/day    : {t_main['flip_loss_gpu_hours']:,.1f}")
    print(f"Raw loaned GPU-hours/day   : {t_main['raw_loaned_gpu_hours']:,.1f}")
    print(f"Net train GPU-hours/day    : {t_main['net_train_gpu_hours']:,.1f} ({t_main['net_train_share_of_cluster']*100:.1f}% of cluster)")
    print(f"Tidal total utilization    : {t_main['util_tidal']*100:.1f}% (+{(t_main['util_tidal']-t_main['util_dedicated'])*100:.1f} pp)")
    print(f"Equivalent dedicated train : {t_main['equiv_train_gpus']:,.1f} GPUs ({t_main['equiv_train_gpus']/8:.1f} nodes)")
    print(f"Daily idle sunk cost       : ${t_main['daily_idle_cost_usd']:,.0f}")
    print(f"Daily / Annual savings     : ${t_main['daily_savings_usd']:,.0f}/day | ${t_main['annual_savings_usd']/1e6:.2f}M/yr")

    print("\nHourly profile (every 2h):")
    for r in t_main["hourly"]:
        if r["hour"] % 2 == 0:
            print(f"  {r['hour']:02d}:00 | demand={r['demand_nodes']:5.1f} | resv={r['reserved_nodes']:3d} | loaned={r['loaned_nodes']:3d}")

    print("\nSensitivity (PVR x Headroom, fixed 256-node cluster & 204-node peak):")
    for pvr in [2.0, 3.6, 5.0]:
        for hr in [0.10, 0.15, 0.25]:
            res = tidal_cluster_economics(peak_valley_ratio=pvr, headroom_pct=hr)
            print(
                f"  PVR={pvr:.1f}:1, HR={hr*100:2.0f}% | ded={res['util_dedicated']*100:4.1f}% "
                f"| tidal={res['util_tidal']*100:4.1f}% | train_share={res['net_train_share_of_cluster']*100:4.1f}% "
                f"| eq_gpus={res['equiv_train_gpus']:5.1f}"
            )

    print("\n=== 2. Spot GPU ETTR & Breakeven Analysis ===")
    sp = spot_ettr_and_breakeven()
    print(
        f"On-demand baseline ETTR: 1-node={sp['ettr_od'][1]*100:.2f}%, "
        f"8-node={sp['ettr_od'][8]*100:.2f}%, 16-node={sp['ettr_od'][16]*100:.2f}%"
    )
    for n_nodes, title in [(1, "Single-node 8-GPU elastic job"), (8, "8-node 64-GPU sync job"), (16, "16-node 128-GPU sync job")]:
        print(f"\n[{title}]")
        for r in sp["tables"][n_nodes]:
            print(
                f"  NodeMTBF={r['node_mtbf_h']:2d}h (Job={r['job_mtbf_h']:5.2f}h) "
                f"| blind ETTR={r['ettr_blind']*100:5.1f}% (BE={r['breakeven_blind']*100:5.1f}%, save@30%={r['net_saving_30pct_blind']*100:6.1f}%) "
                f"| graceful ETTR={r['ettr_graceful']*100:5.1f}% (BE={r['breakeven_graceful']*100:5.1f}%, save@30%={r['net_saving_30pct_graceful']*100:5.1f}%)"
            )
    print("\n[State Flush Time vs 30s / 120s Window]")
    for fc in sp["flush_cases"]:
        t_str = " | ".join(f"{k.split()[0]}={v:.1f}s" for k, v in fc["times_s"].items())
        print(f"  {fc['scenario']}: {t_str}")

    print("\n=== 3. Node Role Flip Latency Budget (8xH100, 70B BF16) ===")
    fl = node_role_flip_budget()
    print(f"Reclaim (Train -> Infer) Cold total: {fl['reclaim_cold_total_s']:.1f} s | extra buffer @ {fl['ramp_rate_pct_per_min']}%/min = {fl['extra_buffer_cold_pct']:.2f}%")
    for name, sec in fl["reclaim_cold_steps"]:
        print(f"  - {name}: {sec:.1f} s")
    print(f"Reclaim (Train -> Infer) Warm total: {fl['reclaim_warm_total_s']:.1f} s | extra buffer @ {fl['ramp_rate_pct_per_min']}%/min = {fl['extra_buffer_warm_pct']:.2f}%")
    for name, sec in fl["reclaim_warm_steps"]:
        print(f"  - {name}: {sec:.1f} s")
    print(f"Loan (Infer -> Train) Cold total   : {fl['loan_cold_total_s']:.1f} s")
    for name, sec in fl["loan_cold_steps"]:
        print(f"  - {name}: {sec:.1f} s")
    print(f"Loan (Infer -> Train) Warm total   : {fl['loan_warm_total_s']:.1f} s")
    for name, sec in fl["loan_warm_steps"]:
        print(f"  - {name}: {sec:.1f} s")

    print("\n=== 4. Same-GPU / Same-Node Colocation Interference Bounds ===")
    ci = colocation_interference_bounds()
    print(
        f"H100 80.0 GiB (0.90 cap = {ci['hbm_usable_gib']:.1f} GiB): "
        f"infer={ci['infer_total_gib']:.2f} GiB (wt={ci['infer_weight_gib']:.2f}, rt={ci['infer_runtime_gib']:.2f}, kv={ci['infer_min_kv_gib']:.2f}), "
        f"spare={ci['spare_hbm_gib']:.2f} GiB"
    )
    print(f"  vs 7B BF16 AdamW full train={ci['train_7b_adamw_gib']:.2f} GiB | 7B LoRA={ci['train_7b_lora_gib']:.1f} GiB | small eval={ci['eval_small_gib']:.1f} GiB")
    print("PCIe Gen5 x16 contention (1.25 GiB KV transfer):")
    for r in ci["pcie_contention"]:
        print(f"  train={r['train_pcie_gbs']:4.1f} GB/s -> infer_rem={r['infer_rem_gbs']:4.1f} GB/s | xfer={r['xfer_ms']:5.1f} ms ({r['slowdown']:.2f}x)")
    print("Decode ITL P99 impact (baseline 26.2 ms):")
    for r in ci["itl_scenarios"]:
        print(f"  {r['label']}: {r['p99_itl_ms']:.1f} ms ({r['ratio_vs_base']:.2f}x)")
