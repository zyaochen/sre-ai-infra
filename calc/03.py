#!/usr/bin/env python3
"""AI-03 拓扑感知调度与异构集群算例复算脚本（仅使用 Python 标准库）。

涵盖四个核心算例：
1. allreduce_nvlink_vs_rdma:
   H100 节点内 NVLink (900 GB/s 双向 = 450 GB/s 单向) 与跨节点 400 Gbps RDMA
   (50 GB/s 单向) 在同 Leaf/同 Rail、跨 Rail、2:1 及 4:1 过订阅下的 Ring AllReduce
   耗时及对 70.55B 模型单步训练时间的放大倍数。
2. fragmented_placement_degradation:
   8 卡 TP=8 作业因节点碎片被迫拆分为 8、4+4、2+2+4 (同 Leaf / 跨 Leaf) 及 1x8 时的
   通信占比、单步时间、MFU 折损与等效健康 GPU 数量。
3. heterogeneous_barrel_and_inference:
   多代 GPU (A100/H100/H200/L40S) 混合同步训练的木桶效应折损，以及按模型规模分池
   的显存与带宽匹配算术。
4. erlang_c_pool_isolation_vs_overflow:
   两代 GPU 池独立 vs 合并池的精确 Erlang-C 排队等待时间对比，以及非对称负载下
   无保护溢出 vs 预留水位单向溢出的离散事件仿真对比。
"""

import heapq
import math
import random


# ---------------------------------------------------------------------------
# 硬件与模型基准参数（均对应 NVIDIA 官方规格与 Llama 3.1 70B 结构参数）
# ---------------------------------------------------------------------------
H100_BF16_DENSE_TFLOPS = 989.0      # NVIDIA H100 SXM 稀疏 1,979 TFLOPS -> 稠密 989 TFLOPS
H100_NVLINK_BI_GBS = 900.0          # 第四代 NVLink 双向 900 GB/s -> 单向 450 GB/s
H100_NVLINK_UNI_GBS = 450.0
RDMA_400G_UNI_GBS = 50.0            # ConnectX-7 NDR 400 Gbps = 50 GB/s 单向 (100 GB/s 双向)

A100_BF16_DENSE_TFLOPS = 312.0      # NVIDIA A100 SXM 稀疏 624 TFLOPS -> 稠密 312 TFLOPS
A100_HBM_BW_GBS = 2039.0            # 2,039 GB/s HBM2e
A100_NVLINK_BI_GBS = 600.0

H200_BF16_DENSE_TFLOPS = 989.0      # NVIDIA H200 SXM
H200_HBM_GB = 141.0                 # 141 GB HBM3e
H200_HBM_BW_GBS = 4800.0            # 4.8 TB/s

L40S_FP16_DENSE_TFLOPS = 362.05     # 官方规格：稠密 362.05 TFLOPS | 稀疏 733 TFLOPS
L40S_MEM_GB = 48.0                  # 48 GB GDDR6
L40S_MEM_BW_GBS = 864.0             # 864 GB/s
L40S_PCIE_BI_GBS = 64.0             # PCIe Gen4 x16 64 GB/s 双向

# 70.55B 稠密 Transformer 参数（L=80, H=8192, BF16）
MODEL_PARAMS = 70.55e9
MODEL_LAYERS = 80
MODEL_HIDDEN = 8192


def ring_allreduce_time_ms(
    msg_bytes: float,
    ranks: int,
    uni_bw_gbs: float,
    alpha_us: float,
    n_calls: int = 1,
) -> float:
    """Ring AllReduce 耗时模型（单位 ms）。

    公式（Rabenseifner / NCCL Ring）：
        T = n_calls * ( 2*(P-1) * alpha + 2 * ((P-1)/P) * M / B_uni )
    其中 M 为单次 AllReduce 消息字节数，B_uni 为瓶颈链路有效单向带宽（GB/s，按十进制 1e9 B/s 计，
    与 NVIDIA NVLink 900 GB/s 和 InfiniBand 400 Gbps = 50 GB/s 标称口径一致）。
    """
    latency_s = 2.0 * (ranks - 1) * (alpha_us * 1e-6)
    bw_s = 2.0 * ((ranks - 1) / ranks) * msg_bytes / (uni_bw_gbs * 1e9)
    return n_calls * (latency_s + bw_s) * 1e3


def allreduce_nvlink_vs_rdma():
    """算例 1：TP=8 激活 AllReduce 与 16 卡 DP+TP 在不同拓扑域下的通信耗时与单步时间放大。

    设定（示意算例）：
    - 模型：70.55B 稠密 Transformer（L=80, H=8,192, BF16）。
    - 微批：b=1, S=4,096 tok。单次 TP=8 激活张量 M_act = b * S * H * 2 B = 64 MiB (67.11 MB)。
    - Megatron-LM 每层前向 2 次 + 反向 2 次 = 4 次 AllReduce，80 层共 320 次/步，总通信消息 20.0 GiB。
    - 8×H100 SXM 纯计算时间：FLOPs = 6 * N * (b * S) = 1.734e15 FLOPs；
      以 50% 纯计算效率（494.5 TFLOPS/GPU，8 卡 3,956 TFLOPS）计，T_comp = 438.3 ms。
    - 重叠比例：假设 TP 通信中 20% 与计算重叠（ Megatron-LM 常规无异步细粒度切分时 TP 强同步）。
    """
    b, seq_len = 1, 4096
    m_act_bytes = b * seq_len * MODEL_HIDDEN * 2  # 64 MiB = 67,108,864 B
    n_calls = MODEL_LAYERS * 4  # 320 calls
    step_flops = 6.0 * MODEL_PARAMS * (b * seq_len)  # 1.7338e15 FLOPs
    peak_8gpu_tflops = 8 * H100_BF16_DENSE_TFLOPS  # 7,912 TFLOPS
    eff_compute_tflops = peak_8gpu_tflops * 0.50   # 3,956 TFLOPS (50% pure kernel eff)
    t_comp_ms = (step_flops / (eff_compute_tflops * 1e12)) * 1e3
    overlap = 0.20

    # 各拓扑层级有效单向带宽 (GB/s) 与单跳延迟 alpha (us)
    tiers = [
        ("节点内 NVLink (1 节点×8 卡)", 360.0, 2.0),         # 450 GB/s * 0.80 busbw
        ("跨节点同 Leaf / 同 Rail (400G RDMA)", 42.5, 8.0),  # 50 GB/s * 0.85 busbw
        ("跨 Spine / 跨 Rail 争抢 (1:1 无拥塞隔离)", 32.5, 14.0),  # 50 GB/s * 0.65
        ("跨 SU / AI Zone (2:1 过订阅)", 21.25, 20.0),      # 42.5 / 2
        ("跨 SU / 哈希碰撞重拥塞 (4:1 过订阅)", 10.625, 30.0),  # 42.5 / 4
    ]

    results = []
    base_step = None
    for name, bw, alpha in tiers:
        t_comm = ring_allreduce_time_ms(m_act_bytes, 8, bw, alpha, n_calls=n_calls)
        t_exposed = t_comm * (1.0 - overlap)
        t_step = t_comp_ms + t_exposed
        if base_step is None:
            base_step = t_step
        mfu = (step_flops / (t_step * 1e-3)) / (peak_8gpu_tflops * 1e12) * 100.0
        results.append({
            "tier": name,
            "bw_gbs": bw,
            "alpha_us": alpha,
            "t_comm_ms": t_comm,
            "t_exposed_ms": t_exposed,
            "t_step_ms": t_step,
            "step_ratio": t_step / base_step,
            "mfu_pct": mfu,
        })

    # 16 卡作业对照（TP=8 × DP=2，每步 2 个微批，总梯度分片 70.55B/8 * 2B = 17.64 GB，
    # 对比：2 整机同 Leaf Rail 对齐 vs 碎片化导致 TP 跨 Leaf 2:1 过订阅 + DP 跨 Rail）
    dp_msg_bytes = (MODEL_PARAMS / 8.0) * 2.0  # 17.6375 GB per TP rank (BF16 grad)
    t_dp_same_rail = ring_allreduce_time_ms(dp_msg_bytes, 2, 42.5, 8.0, n_calls=1)
    t_dp_cross_su = ring_allreduce_time_ms(dp_msg_bytes, 2, 21.25, 20.0, n_calls=1)
    # 16 卡总计算量 = 2 * step_flops，16 卡峰值 = 15,824 TFLOPS，纯计算耗时仍为 t_comp_ms (并行2路)
    # DP 梯度通信假设与反向计算重叠 65%
    dp_overlap = 0.65
    # 理想 16 卡（2 整机同 Leaf Rail 对齐）：TP 走 NVLink，DP 走同 Rail 400G
    t16_ideal = t_comp_ms + results[0]["t_exposed_ms"] + t_dp_same_rail * (1.0 - dp_overlap)
    # 跨 SU 仅 DP 跨 2:1 过订阅（TP 仍在机内 NVLink）：说明 3D 并行“机内 TP、跨机 DP”的韧性
    t16_dp_cross = t_comp_ms + results[0]["t_exposed_ms"] + t_dp_cross_su * (1.0 - dp_overlap)
    # 碎片化 16 卡（TP 被拆跨节点同 Leaf 400G，DP 跨 Rail 32.5 GB/s）
    t16_tp_cross_leaf = t_comp_ms + results[1]["t_exposed_ms"] + ring_allreduce_time_ms(dp_msg_bytes, 2, 32.5, 14.0) * (1.0 - dp_overlap)
    # 极端碎片 16 卡（TP 跨 2:1 过订阅 Spine，DP 跨 2:1 过订阅）
    t16_tp_cross_su = t_comp_ms + results[3]["t_exposed_ms"] + t_dp_cross_su * (1.0 - dp_overlap)

    peak_16_tflops = 16 * H100_BF16_DENSE_TFLOPS
    flops_16 = 2.0 * step_flops
    s16 = []
    for label, ts in [
        ("2 整机同 Leaf + Rail 对齐（TP 机内 NVLink，DP 同 Rail）", t16_ideal),
        ("2 整机跨 SU（TP 机内 NVLink，仅 DP 跨 2:1 Spine）", t16_dp_cross),
        ("碎片跨节点（TP 跨同 Leaf RDMA，DP 跨 Rail）", t16_tp_cross_leaf),
        ("重度碎片跨 SU（TP 与 DP 均跨 2:1 过订阅 Spine）", t16_tp_cross_su),
    ]:
        mfu16 = (flops_16 / (ts * 1e-3)) / (peak_16_tflops * 1e12) * 100.0
        s16.append({
            "label": label,
            "t_step_ms": ts,
            "ratio": ts / t16_ideal,
            "mfu_pct": mfu16,
        })

    return {
        "m_act_mib": m_act_bytes / (1024 ** 2),
        "n_calls": n_calls,
        "total_tp_msg_gib": (m_act_bytes * n_calls) / (1024 ** 3),
        "t_comp_ms": t_comp_ms,
        "tiers": results,
        "dp_msg_gb": dp_msg_bytes / 1e9,
        "t_dp_same_rail_ms": t_dp_same_rail,
        "t_dp_cross_su_ms": t_dp_cross_su,
        "scenarios_16gpu": s16,
    }


def fragmented_placement_degradation():
    """算例 2：8 卡 TP=8 作业因碎片被迫拆分（8 / 4+4 / 2+2+4 / 1x8）的步时与 MFU 折损。

    机制说明：
    - Ring AllReduce 同步屏障受限于环上最慢的一段链路（瓶颈单向带宽 B_eff）。
    - 8 (1 节点)：全部 8 条边走 NVLink，B_eff = 360.0 GB/s，alpha = 2 us。
    - 4+4 (2 节点同 Leaf Rail 对齐)：跨机边界仅 2 条边，均由各自本地 400G NIC 独占单向 42.5 GB/s，
      但整条 Ring 的稳态吞吐被该 42.5 GB/s 跨机边钳制；alpha 取加权跨机平均 5 us。
    - 2+2+4 (3 节点同 Leaf，GPU 编号错位无 PXN 对齐)：3 个节点上槽位分别落在 {0,1}、{2,3}、{4,5,6,7}，
      跨机边被迫跨 Rail 走 Spine（32.5 GB/s），且 4 卡节点两端跨机出口与跨 Rail 汇聚叠加抖动，
      取瓶颈带宽 28.0 GB/s，alpha = 14 us。
    - 2+2+4 (3 节点跨 2 个 Leaf / 2:1 过订阅 Spine)：瓶颈带宽降至 18.5 GB/s，alpha = 22 us。
    - 1×8 (8 节点各 1 卡，散落 4 个 Leaf 无 NVLink 可用)：全部 8 条边均走跨节点 RDMA 且跨 Rail，
      叠加大跨度 Spine 争抢，瓶颈带宽 16.0 GB/s，每跳延迟全为跨机 25 us。
    """
    b, seq_len = 1, 4096
    m_act_bytes = b * seq_len * MODEL_HIDDEN * 2
    n_calls = MODEL_LAYERS * 4
    step_flops = 6.0 * MODEL_PARAMS * (b * seq_len)
    peak_8gpu_tflops = 8 * H100_BF16_DENSE_TFLOPS
    t_comp_ms = (step_flops / (peak_8gpu_tflops * 0.50 * 1e12)) * 1e3
    overlap = 0.20

    layouts = [
        ("8 (1 节点整机 NVLink)", 1, 0, 360.0, 2.0),
        ("4+4 (2 节点同 Leaf 对齐)", 2, 2, 42.5, 5.0),
        ("2+2+4 (3 节点同 Leaf 错位)", 3, 3, 28.0, 14.0),
        ("2+2+4 (3 节点跨 2 Leaf)", 3, 3, 18.5, 22.0),
        ("1×8 (8 节点散落 4 Leaf)", 8, 8, 16.0, 25.0),
    ]

    rows = []
    base_step = None
    for name, nodes, cross_edges, bw, alpha in layouts:
        t_comm = ring_allreduce_time_ms(m_act_bytes, 8, bw, alpha, n_calls=n_calls)
        t_exposed = t_comm * (1.0 - overlap)
        t_step = t_comp_ms + t_exposed
        if base_step is None:
            base_step = t_step
        mfu = (step_flops / (t_step * 1e-3)) / (peak_8gpu_tflops * 1e12) * 100.0
        comm_share = (t_exposed / t_step) * 100.0
        equiv_gpus = 8.0 * (base_step / t_step)
        rows.append({
            "layout": name,
            "nodes": nodes,
            "cross_edges": cross_edges,
            "bw_gbs": bw,
            "t_comm_ms": t_comm,
            "t_exposed_ms": t_exposed,
            "t_step_ms": t_step,
            "slowdown": t_step / base_step,
            "comm_share_pct": comm_share,
            "mfu_pct": mfu,
            "equiv_gpus": equiv_gpus,
            "wasted_pct": (1.0 - equiv_gpus / 8.0) * 100.0,
        })
    return {"t_comp_ms": t_comp_ms, "rows": rows}


def heterogeneous_barrel_and_inference():
    """算例 3：异构多代 GPU 混跑同步训练木桶效应 + 推理按模型大小分池显存/带宽匹配。

    训练木桶效应设定（16 卡 DP 同步训练，单步总计算量等效 16×H100 @ 45% MFU 下 500 ms）：
    - 单卡有效 BF16 算力（均取 45% 利用率示意）：
      H100 SXM: 989 * 0.45 = 445.05 TFLOPS
      A100 SXM: 312 * 0.45 = 140.40 TFLOPS (算力比 H100:A100 = 3.17x)
    - 通信同步开销（固定 60 ms 示意）：每步总时间 = max_i(T_comp_i) + T_comm。
    - 比较 4 种 16 卡配置：
      1) 16×H100 均分微批（基准）
      2) 16×A100 均分微批
      3) 12×H100 + 4×A100 朴素均分微批（木桶效应：每卡相同工作量，12 张 H100 空等 4 张 A100）
      4) 12×H100 + 4×A100 按算力加权分配微批（异构感知调度 / Metis 思路：理想负载均衡，加 15 ms 协调开销）
    """
    h100_eff = H100_BF16_DENSE_TFLOPS * 0.45  # 445.05 TFLOPS
    a100_eff = A100_BF16_DENSE_TFLOPS * 0.45  # 140.40 TFLOPS
    compute_ratio = h100_eff / a100_eff       # 3.1699x

    # 设定每步全局总浮点量 W_total，使 16xH100 纯计算时间为 440 ms (+60 ms 通信 = 500 ms)
    t_comm_ms = 60.0
    w_total_tflop = 16.0 * h100_eff * 0.440  # 3,133.152 TFLOP

    configs = []
    # 1) 16x H100
    t_h = (w_total_tflop / 16.0) / h100_eff * 1e3 + t_comm_ms
    configs.append(("16×H100 均分微批", 16, 0, 440.0, t_h, 0.0, 16 * h100_eff))
    # 2) 16x A100
    t_a_comp = (w_total_tflop / 16.0) / a100_eff * 1e3
    t_a = t_a_comp + t_comm_ms
    configs.append(("16×A100 均分微批", 0, 16, t_a_comp, t_a, 0.0, 16 * a100_eff))
    # 3) 12x H100 + 4x A100 naive equal batch
    t_h_part = (w_total_tflop / 16.0) / h100_eff * 1e3  # 440 ms
    t_a_part = (w_total_tflop / 16.0) / a100_eff * 1e3  # 1394.7 ms
    t_mix_naive = max(t_h_part, t_a_part) + t_comm_ms
    h100_idle_pct = (1.0 - t_h_part / t_a_part) * 100.0
    agg_cap_mix = 12 * h100_eff + 4 * a100_eff
    configs.append(("12×H100+4×A100 朴素均分 (木桶)", 12, 4, t_a_part, t_mix_naive, h100_idle_pct, agg_cap_mix))
    # 4) 12x H100 + 4x A100 weighted batch (+15 ms 异构切分同步开销)
    t_mix_wt_comp = (w_total_tflop / agg_cap_mix) * 1e3
    t_mix_wt = t_mix_wt_comp + t_comm_ms + 15.0
    configs.append(("12×H100+4×A100 算力加权微批", 12, 4, t_mix_wt_comp, t_mix_wt, 0.0, agg_cap_mix))

    barrel_rows = []
    for name, nh, na, tc, ts, idle_h, agg_cap in configs:
        achieved_tflops = w_total_tflop / (ts * 1e-3)
        # 相对理论聚合有效算力的保留率
        cap_util_pct = achieved_tflops / agg_cap * 100.0
        # 相对 16xH100 的吞吐比
        rel_h100 = t_h / ts
        barrel_rows.append({
            "config": name,
            "n_h100": nh,
            "n_a100": na,
            "t_comp_ms": tc,
            "t_step_ms": ts,
            "h100_idle_pct": idle_h,
            "achieved_tflops": achieved_tflops,
            "cap_util_pct": cap_util_pct,
            "rel_to_16h100": rel_h100,
        })

    # 推理按模型大小分池表（显存按十进制 GB 标称对比，方便直对官方规格表；标注净余 KV 空间，
    # 预留 10% 运行时 + 激活开销）
    infer_rows = [
        # (模型, 权重GB, 推荐卡型与TP, 总显存GB, 聚合带宽TB/s, 权重占比%, 净余KV空间GB, 关键原因)
        ("8B (BF16)", 16.0, "1×L40S (PCIe)", 48.0, 0.864, "单卡装下且无须 NVLink，把 H100 留给大模型"),
        ("8B (BF16)", 16.0, "1×H100 SXM", 80.0, 3.35, "性能过剩，低并发下 HBM 带宽与算力闲置"),
        ("70B (BF16)", 141.1, "4×A100 80GB (TP=4)", 320.0, 8.156, "机内 NVLink 600 GB/s，可跑但 Decode 带宽较低"),
        ("70B (BF16)", 141.1, "4×H100 80GB (TP=4)", 320.0, 13.40, "机内 NVLink 900 GB/s，高吞吐主力档位"),
        ("70B (BF16)", 141.1, "2×H200 141GB (TP=2)", 282.0, 9.60, "卡数减半仍留 >110 GB KV，适合长上下文降本"),
        ("405B (FP8)", 405.0, "8×H100 80GB (TP=8)", 640.0, 26.80, "单机 8 卡装下，净余约 171 GB 供 KV Cache"),
        ("405B (FP8)", 405.0, "4×H200 141GB (TP=4)", 564.0, 19.20, "单机可放 2 副本，免跨机 TP 通信"),
    ]
    infer_out = []
    for model, w_gb, sku, tot_gb, bw_tbs, note in infer_rows:
        usable = tot_gb * 0.90
        kv_gb = usable - w_gb
        infer_out.append({
            "model": model,
            "weight_gb": w_gb,
            "sku": sku,
            "total_gb": tot_gb,
            "bw_tbs": bw_tbs,
            "kv_gb": kv_gb,
            "weight_pct": w_gb / tot_gb * 100.0,
            "note": note,
        })

    return {
        "compute_ratio_h100_a100": compute_ratio,
        "w_total_tflop": w_total_tflop,
        "barrel_rows": barrel_rows,
        "infer_rows": infer_out,
    }


def erlang_c(c: int, lam: float, mu: float):
    """精确 Erlang-C (M/M/c) 排队公式（仅标准库）。

    参数：
        c   : 服务台数量（如 8-GPU 节点数）
        lam : 到达率 (jobs/hour)
        mu  : 单服务台服务率 (jobs/hour)
    返回：
        (rho, p_wait, wq_hours, wq_minutes)
    """
    a = lam / mu
    rho = a / c
    if rho >= 1.0:
        return rho, 1.0, float("inf"), float("inf")
    # 使用递推计算 a^k / k! 避免大 c 溢出
    term = 1.0
    s = 1.0
    for k in range(1, c):
        term *= a / k
        s += term
    term_c = term * (a / c)
    num = term_c * (c / (c - a))
    p_wait = num / (s + num)
    wq_h = p_wait / (c * mu - lam)
    return rho, p_wait, wq_h, wq_h * 60.0


def simulate_two_gen_overflow(
    c_a: int,
    c_h: int,
    mu_a: float,
    mu_h_for_h: float,
    mu_h_for_a: float,
    lam_a: float,
    lam_h: float,
    reserve_h: int,
    n_jobs: int = 300000,
    seed: int = 42,
):
    """两代 GPU 池非对称溢出离散事件仿真（A100 池 c_a 节点，H100 池 c_h 节点）。

    - H100 专属作业（lam_h）：只能在 H100 池运行（如 FP8/大显存/高速互联需求），服务率 mu_h_for_h。
    - 通用/A100 作业（lam_a）：优先跑在 A100 池（服务率 mu_a）；当 A100 池满且 H100 池空闲节点数
      严格大于 reserve_h 时，允许溢出到 H100 池运行（服务率 mu_h_for_a，且不可抢占运行至结束）。
    - reserve_h >= c_h 表示完全隔离（禁止溢出）；reserve_h = 0 表示无保护完全共享溢出。
    """
    from collections import deque

    rng = random.Random(seed)
    lam_tot = lam_a + lam_h
    p_a = lam_a / lam_tot

    events = []
    t = 0.0
    busy_a = 0
    busy_h = 0
    q_a = deque()
    q_h = deque()

    waits_a = []
    waits_h = []
    overflow_count = 0
    warmup = 30000
    arrived = 0

    def push_arrival(curr_t):
        nonlocal arrived
        if arrived >= n_jobs:
            return
        dt = rng.expovariate(lam_tot)
        jtype = "A" if rng.random() < p_a else "H"
        arrived += 1
        heapq.heappush(events, (curr_t + dt, 1, (jtype, arrived)))

    def try_dispatch(curr_t):
        nonlocal busy_a, busy_h, overflow_count
        while q_h and busy_h < c_h:
            arr_t, jid = q_h.popleft()
            busy_h += 1
            if jid > warmup:
                waits_h.append(curr_t - arr_t)
            dur = rng.expovariate(mu_h_for_h)
            heapq.heappush(events, (curr_t + dur, 0, "H"))
        while q_a and busy_a < c_a:
            arr_t, jid = q_a.popleft()
            busy_a += 1
            if jid > warmup:
                waits_a.append(curr_t - arr_t)
            dur = rng.expovariate(mu_a)
            heapq.heappush(events, (curr_t + dur, 0, "A"))
        while q_a and (c_h - busy_h) > reserve_h:
            arr_t, jid = q_a.popleft()
            busy_h += 1
            if jid > warmup:
                waits_a.append(curr_t - arr_t)
                overflow_count += 1
            dur = rng.expovariate(mu_h_for_a)
            heapq.heappush(events, (curr_t + dur, 0, "H"))

    push_arrival(t)
    while events:
        t, etype, payload = heapq.heappop(events)
        if etype == 0:
            if payload == "A":
                busy_a -= 1
            else:
                busy_h -= 1
            try_dispatch(t)
        else:
            jtype, jid = payload
            if jtype == "H":
                q_h.append((t, jid))
            else:
                q_a.append((t, jid))
            try_dispatch(t)
            push_arrival(t)

    def pct(arr, p):
        if not arr:
            return 0.0
        s = sorted(arr)
        idx = min(len(s) - 1, int(len(s) * p))
        return s[idx]

    mean_a_m = (sum(waits_a) / len(waits_a)) * 60.0
    mean_h_m = (sum(waits_h) / len(waits_h)) * 60.0
    all_w = waits_a + waits_h
    mean_all_m = (sum(all_w) / len(all_w)) * 60.0
    return {
        "reserve_h": reserve_h,
        "mean_a_min": mean_a_m,
        "p95_a_min": pct(waits_a, 0.95) * 60.0,
        "mean_h_min": mean_h_m,
        "p95_h_min": pct(waits_h, 0.95) * 60.0,
        "mean_all_min": mean_all_m,
        "overflow_pct_of_a": overflow_count / len(waits_a) * 100.0,
    }


def erlang_c_pool_isolation_vs_overflow():
    """算例 4：独立池 vs 合并池 Erlang-C 理论曲线 + 两代非对称溢出仿真。

    A 部分（精确 Erlang-C）：
    - 两个独立池各 c=16 节点（共 32 节点、256 GPU），平均作业时长 1/mu = 1.5 h (mu = 2/3 job/h)。
    - 对比在相同利用率 rho = 0.60 .. 0.92 下，两个独立 16 节点池 vs 1 个统一 32 节点池的
      排队概率 P(wait) 与平均等待时间 Wq（分钟）。

    B 部分（两代异构非对称负载溢出）：
    - A100 池 c_a = 16 节点（128 GPU），通用作业 1/mu_a = 2.0 h (mu_a = 0.5/h)，
      到达率 lam_a = 7.20 job/h（独立池利用率 rho_a = 90.0%）。
    - H100 池 c_h = 16 节点（128 GPU），H100 专属作业 1/mu_h = 1.0 h (mu_h = 1.0/h)，
      到达率 lam_h = 12.80 job/h（独立池利用率 rho_h = 80.0%）；
      通用作业溢出到 H100 时获得 2.0x 端到端加速（1/mu_h_for_a = 1.0 h）。
    - 比较 3 种策略：
      1) 硬切分独立池（理论 Erlang-C + 仿真核验）
      2) 无保护单向溢出（reserve_h = 0）：A 队大降，但 H 队等待被拖长（逆向干扰）
      3) 水位保护单向溢出（reserve_h = 3，即 H100 至少保留 3 节点余量）：兼顾双池体验
    """
    mu = 1.0 / 1.5  # 1.5 h mean job time
    sweep = []
    for rho in [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92]:
        _, pw16, _, wq16 = erlang_c(16, rho * 16 * mu, mu)
        _, pw32, _, wq32 = erlang_c(32, rho * 32 * mu, mu)
        reduction = (1.0 - wq32 / wq16) * 100.0 if wq16 > 0 else 0.0
        sweep.append({
            "rho_pct": rho * 100.0,
            "pw16_pct": pw16 * 100.0,
            "wq16_min": wq16,
            "pw32_pct": pw32 * 100.0,
            "wq32_min": wq32,
            "wq_reduction_pct": reduction,
        })

    # B 部分理论基线（独立池）：A100 90% 高载、H100 80% 中高载
    c_a, c_h = 16, 16
    mu_a, mu_h, mu_h_for_a = 0.5, 1.0, 1.0
    lam_a, lam_h = 7.20, 12.80  # rho_a = 0.90, rho_h = 0.80
    _, pw_a_th, _, wq_a_th = erlang_c(c_a, lam_a, mu_a)
    _, pw_h_th, _, wq_h_th = erlang_c(c_h, lam_h, mu_h)
    wq_all_th = (lam_a * wq_a_th + lam_h * wq_h_th) / (lam_a + lam_h)

    sims = []
    for label, rsv in [
        ("完全隔离 (reserve=16, 禁止溢出)", 16),
        ("水位保护溢出 (reserve=3 节点)", 3),
        ("水位保护溢出 (reserve=2 节点)", 2),
        ("无保护自由溢出 (reserve=0)", 0),
    ]:
        res = simulate_two_gen_overflow(
            c_a, c_h, mu_a, mu_h, mu_h_for_a, lam_a, lam_h, reserve_h=rsv
        )
        res["label"] = label
        sims.append(res)

    return {
        "sweep": sweep,
        "isolated_theory": {
            "rho_a_pct": (lam_a / (c_a * mu_a)) * 100.0,
            "pw_a_pct": pw_a_th * 100.0,
            "wq_a_min": wq_a_th,
            "rho_h_pct": (lam_h / (c_h * mu_h)) * 100.0,
            "pw_h_pct": pw_h_th * 100.0,
            "wq_h_min": wq_h_th,
            "wq_all_min": wq_all_th,
        },
        "sims": sims,
    }


if __name__ == "__main__":
    print("=" * 72)
    print("1. AllReduce: NVLink vs 400G RDMA (TP=8 & 16-GPU DP+TP)")
    print("=" * 72)
    r1 = allreduce_nvlink_vs_rdma()
    print(f"单次激活消息: {r1['m_act_mib']:.1f} MiB, 步内调用: {r1['n_calls']} 次, 总量: {r1['total_tp_msg_gib']:.1f} GiB")
    print(f"8xH100 纯计算时间 T_comp: {r1['t_comp_ms']:.1f} ms")
    for row in r1["tiers"]:
        print(
            f"  {row['tier']:<32} BW={row['bw_gbs']:>6.2f} GB/s  "
            f"T_comm={row['t_comm_ms']:>7.1f} ms  T_exp={row['t_exposed_ms']:>7.1f} ms  "
            f"T_step={row['t_step_ms']:>7.1f} ms ({row['step_ratio']:.2f}x)  MFU={row['mfu_pct']:.1f}%"
        )
    print(f"\n16 卡 DP 梯度消息/TP-rank: {r1['dp_msg_gb']:.2f} GB, 同 Rail DP={r1['t_dp_same_rail_ms']:.1f} ms, 跨 SU DP={r1['t_dp_cross_su_ms']:.1f} ms")
    for s in r1["scenarios_16gpu"]:
        print(f"  {s['label']:<42} T_step={s['t_step_ms']:>7.1f} ms ({s['ratio']:.2f}x)  MFU={s['mfu_pct']:.1f}%")

    print("\n" + "=" * 72)
    print("2. 8 卡作业节点碎片化退化 (8 / 4+4 / 2+2+4 / 1x8)")
    print("=" * 72)
    r2 = fragmented_placement_degradation()
    for row in r2["rows"]:
        print(
            f"  {row['layout']:<28} BW={row['bw_gbs']:>5.1f} GB/s  "
            f"T_step={row['t_step_ms']:>7.1f} ms ({row['slowdown']:.2f}x)  "
            f"Comm={row['comm_share_pct']:>4.1f}%  MFU={row['mfu_pct']:>4.1f}%  "
            f"等效健康卡={row['equiv_gpus']:.2f}/8 (损耗 {row['wasted_pct']:.1f}%)"
        )

    print("\n" + "=" * 72)
    print("3. 异构多代 GPU 混跑木桶效应与推理分池")
    print("=" * 72)
    r3 = heterogeneous_barrel_and_inference()
    print(f"H100 / A100 稠密 BF16 算力比: {r3['compute_ratio_h100_a100']:.2f}x, 单步总量: {r3['w_total_tflop']:.1f} TFLOP")
    for row in r3["barrel_rows"]:
        print(
            f"  {row['config']:<30} T_comp={row['t_comp_ms']:>6.1f} ms  "
            f"T_step={row['t_step_ms']:>6.1f} ms  H100空等={row['h100_idle_pct']:>4.1f}%  "
            f"实得={row['achieved_tflops']:>7.1f} TFLOPS (保留率 {row['cap_util_pct']:>4.1f}%, 相对16xH100={row['rel_to_16h100']:.2f}x)"
        )
    print("\n推理按模型大小分池：")
    for row in r3["infer_rows"]:
        print(
            f"  {row['model']:<12} {row['sku']:<22} 总显存={row['total_gb']:>5.0f} GB  "
            f"带宽={row['bw_tbs']:>5.2f} TB/s  权重={row['weight_pct']:>4.1f}%  净余KV={row['kv_gb']:>5.1f} GB"
        )

    print("\n" + "=" * 72)
    print("4. Erlang-C 独立池 vs 合并池 & 两代异构溢出仿真")
    print("=" * 72)
    r4 = erlang_c_pool_isolation_vs_overflow()
    print("A. 同代独立两池 (2×16节点) vs 合并统一池 (32节点), 1/mu = 1.5 h:")
    for row in r4["sweep"]:
        print(
            f"  rho={row['rho_pct']:>4.0f}% | 16节点池: P(w)={row['pw16_pct']:>5.1f}%, Wq={row['wq16_min']:>6.1f} min | "
            f"32节点池: P(w)={row['pw32_pct']:>5.1f}%, Wq={row['wq32_min']:>5.1f} min | 降幅={row['wq_reduction_pct']:>4.1f}%"
        )
    th = r4["isolated_theory"]
    print(
        f"\nB. 两代非对称负载理论隔离基线: "
        f"A100(rho={th['rho_a_pct']:.0f}%) P(w)={th['pw_a_pct']:.1f}%, Wq={th['wq_a_min']:.1f} min; "
        f"H100(rho={th['rho_h_pct']:.0f}%) P(w)={th['pw_h_pct']:.1f}%, Wq={th['wq_h_min']:.1f} min; "
        f"加权均值={th['wq_all_min']:.1f} min"
    )
    for s in r4["sims"]:
        print(
            f"  {s['label']:<30} A100均值={s['mean_a_min']:>5.1f}m (P95={s['p95_a_min']:>5.1f}m) | "
            f"H100均值={s['mean_h_min']:>5.1f}m (P95={s['p95_h_min']:>5.1f}m) | "
            f"全局均值={s['mean_all_min']:>5.1f}m | A溢出率={s['overflow_pct_of_a']:>4.1f}%"
        )
