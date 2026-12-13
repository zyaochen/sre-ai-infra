#!/usr/bin/env python3
"""AI-07 可复算算术脚本：检查点编排、Young-Daly 最优周期、恢复风暴与 ETTR 优化。

只使用 Python 标准库。运行：
    python3 calc/07.py

所有模型参数与单位口径（遵循 MAINLINE.md 第 5 节）：
- 容量统一使用二进制单位（KiB / MiB / GiB / TiB，1 TiB = 1024^4 B = 1,099.5116 GB）；
- 存储与网络带宽使用十进制单位（GB/s = 10^9 B/s，TB/s = 10^12 B/s，Gbps = 10^9 bit/s）；
- 时间单位为秒（s）、分钟（min）、小时（h）。
"""

import math
from typing import Dict, List, Tuple

TIB_TO_GB = (1024**4) / (10**9)  # 1099.511627776 GB per TiB
GIB_TO_GB = (1024**3) / (10**9)  # 1.073741824 GB per GiB


def lambert_w0(z: float, tol: float = 1e-13, max_iter: int = 200) -> float:
    """Compute principal branch W_0(z) for z >= -1/e via Halley's method.

    Used for Daly (2006) exact optimal checkpoint compute interval:
        tau_exact = M * (1 + W_0(-exp(-(1 + delta / M))))
    """
    neg_inv_e = -math.exp(-1.0)
    if z < neg_inv_e - 1e-12:
        raise ValueError(f"z={z} < -1/e")
    if abs(z - neg_inv_e) <= 1e-12:
        return -1.0
    # Initial guess
    if z < -0.3:
        w = -1.0 + math.sqrt(2.0 * (math.e * z + 1.0))
    elif z < 1.0:
        w = z
    else:
        w = math.log(z) - math.log(math.log(z))
    for _ in range(max_iter):
        ew = math.exp(w)
        f = w * ew - z
        fp = ew * (w + 1.0)
        denom = fp - f * (w + 2.0) / (2.0 * (w + 1.0))
        dw = f / denom
        w -= dw
        if abs(dw) < tol * (1.0 + abs(w)):
            return w
    return w


def young_interval(delta_s: float, mtbi_s: float) -> float:
    """Young (1974) first-order optimum checkpoint compute interval: sqrt(2 * delta * M)."""
    return math.sqrt(2.0 * delta_s * mtbi_s)


def daly_perturbation_interval(delta_s: float, mtbi_s: float) -> float:
    """Daly (2006) higher-order perturbation optimum checkpoint compute interval.

    Reference: J. T. Daly, FGCS 22(3):303-312 (2006), DOI: 10.1016/j.future.2004.11.016.
    For delta < 2*M:
        tau* = sqrt(2*delta*M) * (1 + (1/3)*sqrt(delta/(2*M)) + (1/9)*(delta/(2*M))) - delta
    For delta >= 2*M:
        tau* = M
    """
    if delta_s >= 2.0 * mtbi_s:
        return mtbi_s
    r = math.sqrt(delta_s / (2.0 * mtbi_s))
    return math.sqrt(2.0 * delta_s * mtbi_s) * (1.0 + r / 3.0 + (r * r) / 9.0) - delta_s


def daly_exact_interval(delta_s: float, mtbi_s: float) -> float:
    """Exact optimal compute interval maximizing renewal-reward ETTR via Lambert W_0.

    Minimizes expected wall-clock time per unit useful work:
        E[W(tau)] / tau = (M * exp(R/M) * (exp((tau + delta)/M) - 1)) / tau
    Optimal tau satisfies:
        (tau/M - 1) * exp(tau/M - 1) = -exp(-(1 + delta/M))
    """
    z = -math.exp(-(1.0 + delta_s / mtbi_s))
    return mtbi_s * (1.0 + lambert_w0(z))


def exact_ettr(
    tau_s: float,
    delta_s: float,
    mtbi_s: float,
    restart_s: float,
    bg_drag: float = 0.0,
    t_persist_s: float = 0.0,
) -> Dict[str, float]:
    """Compute exact renewal-reward ETTR and component breakdown.

    Model (aligned with Daly 2006 and Meta RSC arXiv:2410.21680):
    - Failures follow a Poisson process with rate lambda = 1 / M.
    - Each cycle executes useful compute time `tau_s` followed by blocking checkpoint
      stall `delta_s` (total failure-exposed cycle length L = tau_s + delta_s).
    - If background async persistence runs for `t_persist_s` (<= tau_s) with
      throughput drag `bg_drag` (e.g., 0.05 = 5% step slowdown from GIL/PCIe contention),
      effective useful work completed in one cycle is:
          tau_useful = tau_s - bg_drag * min(t_persist_s, tau_s).
    - Expected total wall-clock time to complete one cycle (including restarts of
      duration `restart_s` where failures can also recur during restart, factor exp(R/M)):
          E[W_cycle] = M * exp(R / M) * (exp((tau_s + delta_s) / M) - 1)
    - Component breakdown (exact additive decomposition of E[W_cycle] / tau_useful - 1):
      * useful_ratio = tau_useful / E[W_cycle]   (= ETTR)
      * bg_drag_loss = (tau_s - tau_useful) / E[W_cycle]
      * ckpt_stall_loss = delta_s / E[W_cycle]   (blocking dump on successful cycle)
      * rollback_loss = (M * (exp(L/M) - 1) - L) / E[W_cycle]  (lost compute+dump on failed attempts)
      * restart_loss = (M * (exp(R/M) - 1) * (exp(L/M) - 1)) / E[W_cycle]
    """
    L = tau_s + delta_s
    exp_L = math.exp(L / mtbi_s)
    exp_R = math.exp(restart_s / mtbi_s)
    e_no_restart = mtbi_s * (exp_L - 1.0)
    e_total = e_no_restart * exp_R

    drag_time = bg_drag * min(t_persist_s, tau_s)
    tau_useful = max(tau_s - drag_time, 1e-9)

    ettr = tau_useful / e_total
    bg_loss = drag_time / e_total
    ckpt_loss = delta_s / e_total
    rollback_loss = (e_no_restart - L) / e_total
    restart_loss = (e_total - e_no_restart) / e_total
    return {
        "ettr": ettr,
        "bg_loss": bg_loss,
        "ckpt_loss": ckpt_loss,
        "rollback_loss": rollback_loss,
        "restart_loss": restart_loss,
        "e_total": e_total,
    }


def first_order_ettr(tau_s: float, delta_s: float, mtbi_s: float, restart_s: float) -> float:
    """First-order approximation ETTR = 1 / (1 + delta/tau + (tau + delta)/(2*M) + R/M)."""
    overhead = delta_s / tau_s + (tau_s + delta_s) / (2.0 * mtbi_s) + restart_s / mtbi_s
    return 1.0 / (1.0 + overhead)


# =============================================================================
# 算例 1：Young-Daly 最优周期与同步(120 s) vs 异步(阻塞 2 s)在多档 MTBI 下的 ETTR
# =============================================================================
def calc_example1_young_daly() -> None:
    print("=" * 78)
    print("算例 1：Young-Daly 公式与同步 (120 s) vs 异步 (阻塞 2 s) 最优周期与 ETTR")
    print("基线假设：重启恢复固定耗时 R = 300 s (5.0 min)，无额外队列等待")
    print("=" * 78)

    restart_s = 300.0
    mtbi_list = [
        ("3 h (10,800 s)", 3.0 * 3600.0),
        ("1 h (3,600 s)", 1.0 * 3600.0),
        ("20 min (1,200 s)", 20.0 * 60.0),
        ("5 min (300 s, 极端)", 5.0 * 60.0),
    ]
    modes = [
        ("同步写 δ=120 s", 120.0, 0.0, 0.0, 0.0),
        ("异步无下限 δ=2 s (理想)", 2.0, 0.0, 0.0, 0.0),
        ("异步受落盘窗约束 δ=2 s, T_persist=120 s (γ=1.25→τ≥150 s)", 2.0, 150.0, 0.0, 120.0),
        ("异步+5% GIL 拖慢 δ=2 s, τ≥150 s", 2.0, 150.0, 0.05, 120.0),
    ]

    for m_label, M in mtbi_list:
        print(f"\n--- MTBI = {m_label} ---")
        for mode_name, delta, tau_floor, bg_drag, t_persist in modes:
            t_y = young_interval(delta, M)
            t_d = daly_perturbation_interval(delta, M)
            t_ex = daly_exact_interval(delta, M)
            tau_used = max(t_ex, tau_floor)
            res = exact_ettr(tau_used, delta, M, restart_s, bg_drag=bg_drag, t_persist_s=t_persist)
            # Also evaluate Young formula directly in exact_ettr
            res_y = exact_ettr(max(t_y, tau_floor), delta, M, restart_s, bg_drag=bg_drag, t_persist_s=t_persist)
            print(
                f"  {mode_name}:\n"
                f"    tau_Young={t_y:6.1f} s ({t_y/60:5.2f} min) | "
                f"tau_Daly={t_d:6.1f} s | tau_Exact={t_ex:6.1f} s | tau_used={tau_used:6.1f} s ({tau_used/60:5.2f} min)\n"
                f"    ETTR={res['ettr']*100:6.2f}% (Young-ETTR={res_y['ettr']*100:6.2f}%) | "
                f"ckpt={res['ckpt_loss']*100:5.2f}% rollback={res['rollback_loss']*100:5.2f}% "
                f"restart={res['restart_loss']*100:5.2f}% bg_drag={res['bg_loss']*100:5.2f}%"
            )

    print("\n--- 算例 1B：固定检查点间隔扫频曲线（MTBI = 1 h, R = 300 s）---")
    M = 3600.0
    taus = [60, 120, 150, 240, 300, 480, 600, 900, 1200, 1800, 3600]
    print(f"{'tau(s)':>7} {'tau(m)':>7} | {'Sync120 ETTR':>12} {'Sync ckpt':>10} {'Sync rbk':>10} | {'Async2 ETTR':>12} {'Async2(R=60s)':>14}")
    for tau in taus:
        r_sync = exact_ettr(tau, 120.0, M, 300.0)
        r_async = exact_ettr(tau, 2.0, M, 300.0)
        r_async_fast = exact_ettr(tau, 2.0, M, 60.0)
        print(
            f"{tau:7d} {tau/60:7.1f} | {r_sync['ettr']*100:11.2f}% {r_sync['ckpt_loss']*100:9.2f}% "
            f"{r_sync['rollback_loss']*100:9.2f}% | {r_async['ettr']*100:11.2f}% {r_async_fast['ettr']*100:13.2f}%"
        )

    print("\n--- 算例 1C：同步写 δ/M 失效边界扫描（R = 0 s 纯检查点效率上限）---")
    M = 1200.0  # 20 min
    for delta in [2, 30, 60, 120, 240, 400, 600, 900, 1200]:
        t_y = young_interval(delta, M)
        t_d = daly_perturbation_interval(delta, M)
        t_ex = daly_exact_interval(delta, M)
        e_ex = exact_ettr(t_ex, delta, M, 0.0)["ettr"]
        e_y = exact_ettr(t_y, delta, M, 0.0)["ettr"]
        e_1st = first_order_ettr(t_y, delta, M, 0.0)
        print(
            f"  delta={delta:4d} s (delta/M={delta/M:5.3f}): "
            f"tau_Young={t_y:6.1f} s, tau_Daly={t_d:6.1f} s, tau_Exact={t_ex:6.1f} s | "
            f"ETTR_exact={e_ex*100:6.2f}%, ETTR_at_Young={e_y*100:6.2f}%, 1st_order_est={e_1st*100:6.2f}%"
        )


# =============================================================================
# 算例 2：1,024 节点（8,192 GPU）重启读取 4 TiB 检查点的恢复风暴算术
# =============================================================================
def calc_example2_recovery_storm() -> None:
    print("\n" + "=" * 78)
    print("算例 2：1,024 节点 (8,192 GPU) 重启读取 4 TiB 检查点的恢复耗时与 ETTR 损失")
    print("=" * 78)

    nodes = 1024
    gpus_per_node = 8
    ckpt_tib = 4.0
    ckpt_gb = ckpt_tib * TIB_TO_GB  # 4,398.05 GB
    dp_replicas = 16  # 1,024 节点 = 16 个 DP 副本组 × 64 节点/副本（例如 TP=8 × PP=64 或 FSDP 组内 64 节点）
    t_init_s = 120.0  # 调度替换、容器启动、NCCL 建环固定耗时 120 s (2 min)

    # 树状/环状 RDMA 广播参数：400 Gbps 单链路有效吞吐 40 GB/s (80% 利用率)
    # 16 个副本形成 4 跳二叉树，每节点需分发 4 TiB / 64 节点 = 64 GiB = 68.719 GB
    shard_per_replica_node_gib = (ckpt_tib * 1024.0) / (nodes / dp_replicas)  # 64 GiB
    shard_per_replica_node_gb = shard_per_replica_node_gib * GIB_TO_GB  # 68.72 GB
    rdma_eff_gbps = 40.0  # GB/s per node effective RDMA broadcast bandwidth
    # 流水线分块广播 (chunk=64 MiB): T_bcast = shard/BW + (ceil(log2(dp)) - 1) * chunk/BW + setup
    # 简化非流水线 4 跳二叉树最坏耗时 vs 流水线 Ring/Tree 耗时
    hops = int(math.log2(dp_replicas))  # 4 hops
    t_bcast_tree_nonpipe = hops * (shard_per_replica_node_gb / rdma_eff_gbps)
    t_bcast_tree_pipe = (shard_per_replica_node_gb / rdma_eff_gbps) + (hops - 1) * (0.064 * GIB_TO_GB / rdma_eff_gbps) + 1.5

    print(f"单份检查点体积: {ckpt_tib:.1f} TiB = {ckpt_gb:,.2f} GB (十进制)")
    print(f"1,024 节点全分片均摊: {ckpt_tib*1024/nodes:.2f} GiB/节点 ({ckpt_gb/nodes:.2f} GB/节点)")
    print(f"DP={dp_replicas} 副本（64 节点/副本）每节点分片: {shard_per_replica_node_gib:.1f} GiB ({shard_per_replica_node_gb:.2f} GB)")
    print(f"RDMA 40 GB/s 有效带宽下 4 跳树状广播: 非流水线 {t_bcast_tree_nonpipe:.2f} s | 流水线 {t_bcast_tree_pipe:.2f} s")

    # 场景定义：(名称, 共享存储总读量_GB, 并发带宽有效系数 eta, 额外集群内广播耗时_s)
    scenarios = [
        ("A1 全分片唯一读 (4 TiB, 理想 η=1.0)", ckpt_gb, 1.0, 0.0),
        ("A2 全分片唯一读 (4 TiB, 读风暴折损 η=0.35)", ckpt_gb, 0.35, 0.0),
        ("B1 DP=16 朴素全副本直读 (64 TiB, 满带宽 η=1.0)", ckpt_gb * dp_replicas, 1.0, 0.0),
        ("B2 DP=16 朴素全副本直读 (64 TiB, 读风暴折损 η=0.50)", ckpt_gb * dp_replicas, 0.50, 0.0),
        ("C1 单副本读(4 TiB, η=0.80) + 树状流水线广播", ckpt_gb, 0.80, t_bcast_tree_pipe),
        ("D1 Tier-2 对等内存热恢复 (仅 1 节点拉 64 GiB)", 0.0, 1.0, shard_per_replica_node_gb / rdma_eff_gbps + 1.0),
    ]

    for bw_label, bw_gbps in [("200 GB/s", 200.0), ("1 TB/s (1,000 GB/s)", 1000.0)]:
        print(f"\n--- 共享存储标称聚合带宽 = {bw_label} (固定初始化 T_init = {t_init_s:.0f} s, 异步写 δ=2 s, τ=300 s) ---")
        print(
            f"{'恢复场景':<44} {'读耗时(s)':>9} {'总R(s)':>8} | "
            f"{'ETTR(3h)':>9} {'ETTR(1h)':>9} {'ETTR(20m)':>10} {'R损(1h)':>8}"
        )
        for name, read_gb, eta, bcast_s in scenarios:
            t_read = (read_gb / (bw_gbps * eta)) if read_gb > 0 else 0.0
            t_io_total = t_read + bcast_s
            R_total = t_init_s + t_io_total
            e3 = exact_ettr(300.0, 2.0, 10800.0, R_total)
            e1 = exact_ettr(300.0, 2.0, 3600.0, R_total)
            em = exact_ettr(300.0, 2.0, 1200.0, R_total)
            print(
                f"{name:<44} {t_io_total:9.2f} {R_total:8.2f} | "
                f"{e3['ettr']*100:8.2f}% {e1['ettr']*100:8.2f}% {em['ettr']*100:9.2f}% {e1['restart_loss']*100:7.2f}%"
            )


# =============================================================================
# 算例 3：ETTR 四因子敏感度分析（单步时间、故障率、重启耗时、检查点耗时）
# =============================================================================
def calc_example3_sensitivity() -> None:
    print("\n" + "=" * 78)
    print("算例 3：四因子敏感度表（单步时间、故障率/MTBI、重启耗时、检查点阻塞耗时）")
    print("基线配置：8,192 GPU 作业，步长 t_step = 2.0 s，固定每 300 步存盘 (τ = 600 s)")
    print("          MTBI = 3.0 h (10,800 s, λ = 0.3333 /h)，重启 R = 300 s，阻塞 δ = 120 s (同步)")
    print("=" * 78)

    base = dict(t_step=2.0, save_steps=300, mtbi_s=10800.0, restart_s=300.0, delta_s=120.0)

    def eval_cfg(t_step: float, save_steps: int, mtbi_s: float, restart_s: float, delta_s: float) -> Tuple[float, Dict[str, float]]:
        # Wall-clock compute interval = save_steps * t_step; also account for average half-step in-flight loss
        # In exact renewal model, failure anywhere in [0, tau + delta] discards the current incomplete interval;
        # changing t_step at fixed save_steps shifts tau = save_steps * t_step.
        tau_s = save_steps * t_step
        res = exact_ettr(tau_s, delta_s, mtbi_s, restart_s)
        return tau_s, res

    base_tau, base_res = eval_cfg(**base)
    base_ettr = base_res["ettr"] * 100.0
    print(
        f"同步基线: tau={base_tau:.0f} s, ETTR={base_ettr:.2f}% "
        f"(ckpt={base_res['ckpt_loss']*100:.2f}%, rollback={base_res['rollback_loss']*100:.2f}%, "
        f"restart={base_res['restart_loss']*100:.2f}%)"
    )

    # Also compute async baseline for comparison
    async_base = dict(t_step=2.0, save_steps=150, mtbi_s=10800.0, restart_s=300.0, delta_s=2.0)
    _, async_res = eval_cfg(**async_base)
    print(
        f"异步基线 (save_steps=150→300 s, δ=2 s): ETTR={async_res['ettr']*100:.2f}% "
        f"(ckpt={async_res['ckpt_loss']*100:.2f}%, rollback={async_res['rollback_loss']*100:.2f}%, "
        f"restart={async_res['restart_loss']*100:.2f}%)\n"
    )

    factors = [
        ("单步时间 t_step (固定 300 步存盘)", "t_step", [(0.5, "0.5 s (τ=150 s)"), (1.0, "1.0 s (τ=300 s)"), (2.0, "2.0 s (基线 τ=600 s)"), (5.0, "5.0 s (τ=1500 s)"), (10.0, "10.0 s (τ=3000 s)")]),
        ("故障率 λ / MTBI", "mtbi_s", [(32400.0, "MTBI=9 h (λ=0.111/h)"), (10800.0, "MTBI=3 h (基线)"), (3600.0, "MTBI=1 h (λ=1.0/h)"), (1200.0, "MTBI=20 min (λ=3.0/h)")]),
        ("重启恢复耗时 R", "restart_s", [(60.0, "60 s (1 min 热恢复)"), (180.0, "180 s (3 min)"), (300.0, "300 s (基线 5 min)"), (600.0, "600 s (10 min)"), (1200.0, "1,200 s (20 min 读风暴)")]),
        ("检查点阻塞耗时 δ", "delta_s", [(2.0, "2 s (异步 D2H)"), (15.0, "15 s (本地 NVMe)"), (60.0, "60 s (并行 FS)"), (120.0, "120 s (基线同步)"), (300.0, "300 s (慢存储)")]),
    ]

    print(f"{'因子与取值':<38} {'τ(s)':>6} {'ETTR':>8} {'较基线':>9} | {'ckpt':>7} {'rbk':>7} {'restart':>8}")
    for fname, key, vals in factors:
        print(f"-- {fname} --")
        for val, label in vals:
            cfg = dict(base)
            cfg[key] = val
            tau_s, r = eval_cfg(**cfg)
            diff = r["ettr"] * 100.0 - base_ettr
            print(
                f"  {label:<36} {tau_s:6.0f} {r['ettr']*100:7.2f}% {diff:+8.2f}pp | "
                f"{r['ckpt_loss']*100:6.2f}% {r['rollback_loss']*100:6.2f}% {r['restart_loss']*100:7.2f}%"
            )

    # 弹性对比：在同步基线 vs 异步基线上，每个因子恶化 2 倍时的 ETTR 变化（百分点）
    print("\n--- 单因子恶化 2 倍（+100%）对 ETTR 的边际冲击（百分点 pp）---")
    for label_b, cfg_b in [("同步基线 (δ=120 s, τ=600 s)", base), ("异步基线 (δ=2 s, τ=300 s)", async_base)]:
        _, r0 = eval_cfg(**cfg_b)
        e0 = r0["ettr"] * 100.0
        impacts = []
        for fn, k, mult in [
            ("t_step ×2 (固定步数间隔翻倍)", "t_step", 2.0),
            ("故障率 λ ×2 (MTBI 减半)", "mtbi_s", 0.5),
            ("重启耗时 R ×2", "restart_s", 2.0),
            ("检查点阻塞 δ ×2", "delta_s", 2.0),
        ]:
            c2 = dict(cfg_b)
            c2[k] = cfg_b[k] * mult
            _, r2 = eval_cfg(**c2)
            impacts.append((fn, r2["ettr"] * 100.0 - e0))
        print(f"  {label_b} (起始 ETTR = {e0:.2f}%):")
        for fn, dp in impacts:
            print(f"    {fn:<32}: {dp:+6.2f} pp")


# =============================================================================
# 算例 4：分层检查点主机内存预算与多级恢复可用性算术
# =============================================================================
def calc_example4_host_memory_and_tiers() -> None:
    print("\n" + "=" * 78)
    print("算例 4：8×H100 节点主机内存预算（PyTorch DCP async_save 与 GKE MTC 6.6× 规则）")
    print("=" * 78)

    # 模型态体积参考：混合精度 AdamW 16 B/param (BF16 weights 2B + BF16 grad 2B? 注：保存检查点通常不含梯度，
    # 为 BF16/FP32 weights + Adam m/v = 14 B/param 或含 BF16+FP32 master+m+v = 14-16 B/param；
    # 沿用全系列 14 B/param 无梯度 vs 16 B/param 含梯度/余量口径明确区分)
    # 以 Llama 3 70B (70.55B 参数) 与 405B 模型在 FSDP/3D 并行下单节点落盘分片为例
    host_ram_gib = 2048.0  # 典型 8×H100 节点 2 TiB Host DRAM
    os_dataloader_gib = 450.0  # OS + PyTorch + DataLoader 预取缓冲 + 通信缓冲
    avail_ram_gib = host_ram_gib - os_dataloader_gib  # 1,598 GiB

    print(f"典型 8×H100 节点 Host DRAM = {host_ram_gib:.0f} GiB，扣除系统与 DataLoader {os_dataloader_gib:.0f} GiB，可用 {avail_ram_gib:.0f} GiB")

    # 按单节点需要暂存的本地检查点分片大小（GiB）计算：
    # 1) PyTorch DCP async_save 单次并发暂存：1× 本地分片（pinned memory）
    # 2) 若发生重叠 async_save（未等待上一次 Future）或 AArch64 跨线程释放滞留：2×–3× 分片
    # 3) GKE MTC GPU 单对等副本 Ramdisk 公式：6.6 × 本地检查点大小（来源：Google Cloud MTC 官方文档）
    # 4) 节点每 GPU 4 GiB（Llama 3 论文报告单 GPU 检查点状态 1 MB – 4 GB）→ 8 卡节点 = 32 GiB
    #    大单节点分片（如 70B 在 16 节点 FSDP/ZeRO-1 或 DP=16 405B 的单副本节点）→ 64 / 128 / 256 GiB
    print(f"\n{'单节点分片':>10} | {'单次DCP(1×)':>12} {'双并发/泄漏(2×)':>15} {'MTC GPU(6.6×)':>14} {'PCIe4 D2H(200GB/s)':>19} {'结论'}")
    for shard_gib in [32.0, 64.0, 128.0, 200.0, 256.0]:
        dcp_1x = shard_gib
        dcp_2x = 2.0 * shard_gib
        mtc_66 = 6.6 * shard_gib
        # 8 卡经 8 条 PCIe Gen5 x16 (或 Gen4 x16 有效 25 GB/s × 8 = 200 GB/s 聚合 D2H)
        d2h_s = (shard_gib * GIB_TO_GB) / 200.0
        status = "全Tier安全" if mtc_66 <= avail_ram_gib else ("仅单次DCP安全，MTC超限" if dcp_2x <= avail_ram_gib else "高OOM风险")
        print(
            f"{shard_gib:8.0f} GiB | {dcp_1x:10.1f} GiB {dcp_2x:13.1f} GiB {mtc_66:12.1f} GiB "
            f"{d2h_s:17.2f} s   {status}"
        )

    # Tier-2 对等内存副本在同时坏 k 台节点时的内存命中概率（GEMINI 组配对模型）
    # 假设 N=1,024 节点，每个检查点在本地 + (r-1) 个远端对等节点保存（总副本数 r）
    # 发生 k 台独立同时故障时，某一特定节点的所有 r 个副本全灭的概率近似：
    #   r=1 (仅本地): 100% 丢失（只要坏 1 台即无法从内存恢复）
    #   r=2 (本地+1对等): 1 台故障 100% 命中；2 台同时故障时恰好撞中配对节点的概率 = 1 / (N - 1)
    #   r=3 (本地+2对等): 1 或 2 台故障 100% 命中；3 台同时故障全灭概率 = 1 / C(N-1, 2)
    N = 1024
    print(f"\n--- N={N} 节点 Tier-2 内存副本数 r 与同时故障节点数 k 的内存恢复命中率 ---")
    for r in [1, 2, 3]:
        probs = []
        for k in [1, 2, 3]:
            if k < r:
                hit = 1.0
            else:
                # Probability that at least one of the N nodes has all r of its copies among the k failed nodes
                # For disjoint groups of size r (N/r groups), exact prob no group is fully wiped:
                # 1 - P(at least one group wiped) approx 1 - (N/r) * C(N-r, k-r) / C(N, k)
                groups = N // r
                # Inclusion-exclusion first term (exact for k < 2r)
                p_wipe_one = math.comb(N - r, k - r) / math.comb(N, k)
                p_miss = min(1.0, groups * p_wipe_one)
                hit = 1.0 - p_miss
            probs.append(f"k={k}: {hit*100:8.4f}%")
        print(f"  r={r} (本地+{r-1}对等): " + " | ".join(probs))


# =============================================================================
# 算例 5：综合演进路线——从同步直写到异步分层广播的 ETTR 跃升
# =============================================================================
def calc_example5_end_to_end_roadmap() -> None:
    print("\n" + "=" * 78)
    print("算例 5：1,024 节点 (8,192 GPU) 训练作业五阶段演进的 ETTR 与年化有效 GPU·h")
    print("假设：MTBI = 1.0 h (3,600 s，高故障率或 16K 级等价压力)，年化满载 8,192 × 8,760 = 71.76M GPU·h")
    print("=" * 78)

    M = 3600.0
    annual_gpu_h = 8192 * 8760
    stages = [
        ("S0 同步写(120 s) + DP=16 直读200GB/s风暴(R=824 s)", 120.0, 823.69, 0.0, 0.0, 600.0),
        ("S1 改用 Young-Daly 最优周期(τ=845 s, 仍同步+风暴)", 120.0, 823.69, 0.0, 0.0, None),
        ("S2 升级 2 阶段异步落盘(δ=2 s, τ=150 s, 5% GIL 拖慢)", 2.0, 823.69, 0.05, 120.0, 150.0),
        ("S3 进程隔离去 GIL + 单副本读广播(200GB/s→R=154 s)", 2.0, 154.0, 0.0, 67.0, 150.0),
        ("S4 Tier-2 对等内存热恢复(R=123 s) + 30 s 频次(δ=2 s)", 2.0, 122.72, 0.0, 10.0, None),
    ]

    print(f"{'演进阶段':<52} {'τ(s)':>6} {'ETTR':>8} {'ckpt':>6} {'rbk':>6} {'R损':>6} {'有效M GPU·h':>12}")
    for name, delta, R, drag, t_p, tau_fixed in stages:
        tau = tau_fixed if tau_fixed is not None else daly_exact_interval(delta, M)
        r = exact_ettr(tau, delta, M, R, bg_drag=drag, t_persist_s=t_p)
        eff_m = (annual_gpu_h * r["ettr"]) / 1e6
        print(
            f"{name:<52} {tau:6.1f} {r['ettr']*100:7.2f}% "
            f"{r['ckpt_loss']*100:5.2f}% {r['rollback_loss']*100:5.2f}% "
            f"{r['restart_loss']*100:5.2f}% {eff_m:10.2f} M"
        )


if __name__ == "__main__":
    calc_example1_young_daly()
    calc_example2_recovery_storm()
    calc_example3_sensitivity()
    calc_example4_host_memory_and_tiers()
    calc_example5_end_to_end_roadmap()
