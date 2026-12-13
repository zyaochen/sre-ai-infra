#!/usr/bin/env python3
"""AI-19 可复算脚本：GPU 利用率陷阱、全口径 TCO、每百万 Token 成本、峰谷比混合策略、训练 ETTR 与硬件代际拐点。

仅使用 Python 标准库。所有公开云 GPU 定价与 API 定价核对于 2026 年 12 月：
- AWS US East (N. Virginia) Linux On-Demand 官方静态定价 JSON（p5/p5en/p6-b200/g6e/p4de）
- Azure East US Linux Retail Prices API（Standard_ND96isr_H100_v5）
- OpenAI / Anthropic 官方定价页与 NVIDIA H100/H200/L40S/DGX B200 规格及 MLPerf Inference v5.0 官方数据
自建集群折旧、电费、PUE、运维分摊及业务流量分布为可调示意参数。
"""

import math


def utilization_trap_comparison():
    """算例 1：四种均报 95%-100% nvidia-smi GPU-Util 的 H100 场景真实有效产出与单位成本对比。

    以 AWS p5.48xlarge (8xH100, $55.04/h -> $6.88/GPU·h) 为统一计费基线。
    展示 NVML GPU-Util（采样期内是否至少有 1 个 kernel 在运行）与 DCGM Profiling
    （SM_ACTIVE / PIPE_TENSOR_ACTIVE / DRAM_ACTIVE）及每百万有效 Token 成本之间的巨大背离。
    """
    gpu_hr_cost = 55.04 / 8.0  # $6.88 / GPU-hour (AWS p5.48xlarge us-east-1, Dec 2026)
    # 场景参数（示意对照，吞吐对齐 AI-09 4xH100 Llama 3.1 70B BF16 实算口径）：
    # B=8: 440 tok/s / 4 = 110.0 tok/s/GPU; B=64: 2443 tok/s / 4 = 610.75 tok/s/GPU
    scenarios = [
        {
            "name": "单 SM 空转/轮询微内核 (1/132 SM)",
            "gpu_util_pct": 100.0,
            "sm_active": 0.008,
            "tensor_active": 0.000,
            "dram_active": 0.010,
            "power_w": 115,
            "goodput_tok_s_gpu": 0.0,
        },
        {
            "name": "NCCL Spin-wait 通信等待 (掉队卡阻塞)",
            "gpu_util_pct": 100.0,
            "sm_active": 0.120,
            "tensor_active": 0.000,
            "dram_active": 0.030,
            "power_w": 185,
            "goodput_tok_s_gpu": 0.0,
        },
        {
            "name": "低批在线 Decode (Llama 3.1 70B, B=8, TP=4)",
            "gpu_util_pct": 96.0,
            "sm_active": 0.550,
            "tensor_active": 0.070,
            "dram_active": 0.580,
            "power_w": 390,
            "goodput_tok_s_gpu": 110.0,
        },
        {
            "name": "甜区混批 (Llama 3.1 70B, B=64 + Chunked Prefill)",
            "gpu_util_pct": 99.0,
            "sm_active": 0.910,
            "tensor_active": 0.420,
            "dram_active": 0.720,
            "power_w": 610,
            "goodput_tok_s_gpu": 610.75,
        },
    ]
    rows = []
    for s in scenarios:
        tps = s["goodput_tok_s_gpu"]
        if tps > 0:
            tokens_per_hr = tps * 3600.0
            cost_per_1m = gpu_hr_cost / (tokens_per_hr / 1e6)
        else:
            cost_per_1m = math.inf
        rows.append({**s, "gpu_hr_cost": gpu_hr_cost, "cost_per_1m_usd": cost_per_1m})
    return rows


def tco_breakdown_h100_node():
    """算例 2：自建 8xH100 SXM 节点全口径小时 TCO 拆解（示意参数），并与云租官方价对账。

    口径说明（全为示意工程预算）：
    - 8xH100 SXM 服务器 CapEx: $280,000（4 年直线折旧，残值 0，含 10% 资金成本折算系数 1.15 -> $322,000）
    - 高速 IB/RoCE 网络与共享并行存储分摊 CapEx: $56,000（4 年直线折旧，含资金系数 1.15 -> $64,400）
    - 节点满载 IT 功耗 10.2 kW（8x700W GPU + 2xCPU/NIC/内存/风扇），平均运行负载因子 0.80 -> 8.16 kW IT，
      机房 PUE = 1.25（热/液冷参考 FAC-20），电价 $0.10/kWh + 机柜托架/液冷设施分摊 $2.40/h（对应 ~$170/kW·月）
    - 运维人力、备件 RMA 池与软件栈分摊: $3.20/node·h（约 $28,032/node·年）
    - 物理可用率与冗余余量：计入 8% 维修/热备与 15% 峰值排队余量（合计可用有效工时占比 80% 时折算有效单价）
    """
    hours_per_year = 8760.0
    life_years = 4.0
    total_hours = hours_per_year * life_years  # 35,040 h

    server_capex = 280_000.0
    net_stor_capex = 56_000.0
    finance_factor = 1.15  # 4 年期资金成本/融资折算

    server_hr = (server_capex * finance_factor) / total_hours
    net_stor_hr = (net_stor_capex * finance_factor) / total_hours

    it_power_kw = 10.2 * 0.80  # 8.16 kW 平均 IT 实测功耗
    pue = 1.25
    elec_rate = 0.10  # USD / kWh
    power_hr = it_power_kw * pue * elec_rate  # $1.02 / h
    colo_cooling_hr = 10.2 * 170.0 / 730.0  # 按额定 10.2 kW 机柜配额 $170/kW·月分摊

    ops_spares_hr = 3.20  # 运维人力 + 备件 RMA 池分摊

    raw_node_hr = server_hr + net_stor_hr + power_hr + colo_cooling_hr + ops_spares_hr
    raw_gpu_hr = raw_node_hr / 8.0

    # 计入 15% 冗余与维护预留（有效可调度时间占比 85%）后的全口径有效单价
    effective_avail = 0.85
    eff_node_hr = raw_node_hr / effective_avail
    eff_gpu_hr = eff_node_hr / 8.0

    # 官方公开云价对账（2026 年 12 月核对）
    cloud_refs = {
        "自建 8xH100 (名义满时)": (raw_node_hr, raw_gpu_hr),
        "自建 8xH100 (含 15% 冗余余量)": (eff_node_hr, eff_gpu_hr),
        "Azure ND96isr_H100_v5 (3 年 RI, East US)": (1_134_310.0 / (3 * 8760.0), 1_134_310.0 / (3 * 8760.0 * 8)),
        "AWS p5.48xlarge (On-Demand, us-east-1)": (55.04, 55.04 / 8.0),
        "Azure ND96isr_H100_v5 (1 年 RI, East US)": (551_221.0 / 8760.0, 551_221.0 / (8760.0 * 8)),
        "Azure ND96isr_H100_v5 (On-Demand, East US)": (98.32, 98.32 / 8.0),
    }

    return {
        "server_hr": server_hr,
        "net_stor_hr": net_stor_hr,
        "power_hr": power_hr,
        "colo_cooling_hr": colo_cooling_hr,
        "ops_spares_hr": ops_spares_hr,
        "raw_node_hr": raw_node_hr,
        "raw_gpu_hr": raw_gpu_hr,
        "eff_node_hr": eff_node_hr,
        "eff_gpu_hr": eff_gpu_hr,
        "cloud_refs": cloud_refs,
    }


def cost_per_1m_tokens_matrix():
    """算例 3：每百万有效 Token 成本敏感度矩阵（GPU 小时单价 × 单卡有效吞吐 × 时间利用率）。

    公式：
        Cost_1M = C_gpu_hr / (TPS_gpu * u_time * 3600 / 1e6)
    其中 TPS_gpu 为单卡稳态有效输出吞吐（tokens/s/GPU），u_time 为全天时间加权负载率。
    """
    tco = tco_breakdown_h100_node()
    gpu_rates = [
        ("自建全口径(含冗余)", round(tco["eff_gpu_hr"], 2)),  # $2.59/GPU·h
        ("Azure 3年RI", round(1_134_310.0 / (3 * 8760.0 * 8), 2)),  # $5.40/GPU·h
        ("AWS P5按需", 6.88),
        ("Azure ND按需", 12.29),
    ]
    # 对齐 AI-09: 4xH100 Llama 3.1 70B BF16 在 B=8 为 110 tok/s/GPU, B=32 为 370 tok/s/GPU,
    # B=64 为 610.75 tok/s/GPU; FP8 满批约 1,200 tok/s/GPU; 轻量/FP4 达 2,500 tok/s/GPU
    tps_list = [110.0, 370.0, 610.75, 1200.0, 2500.0]

    # 满载稳态 (u_time = 1.0) 下的纯输出成本与实际 50% 均载 (u_time = 0.5) 下的真实账面成本
    matrix_full = []
    matrix_half = []
    for label, rate in gpu_rates:
        row_full = [label, rate]
        row_half = [label, rate]
        for tps in tps_list:
            c_full = rate / (tps * 3600.0 / 1e6)
            c_half = rate / (tps * 0.50 * 3600.0 / 1e6)
            row_full.append(c_full)
            row_half.append(c_half)
        matrix_full.append(row_full)
        matrix_half.append(row_half)

    # 给定 3:1 输入输出比（每产出 1 个输出 Token 对应 3 个输入 Token，共 4 个混合 Token），
    # 若推理端按 1M 输出等价成本换算到混合 Token（设 1 输出 Token 消耗成本约为 1 输入 Token 的 4 倍，
    # 与当前主流 API 如 OpenAI gpt-6.2-sol $2/$10 和 Claude Sonnet 5.5 $2/$10 的 5:1 接近）：
    # 以 AWS P5 按需 ($6.88/GPU·h)、610.75 tok/s/GPU、全天 60% 时间利用率为例：
    aws_out_cost = 6.88 / (610.75 * 0.60 * 3600.0 / 1e6)  # 仅计输出 Token 时的 $/1M output tokens
    return {
        "tps_list": tps_list,
        "matrix_full": matrix_full,
        "matrix_half": matrix_half,
        "aws_b64_60pct_output_usd_1m": aws_out_cost,
    }


def peak_to_avg_hybrid_economics():
    """算例 4：峰谷比 (Peak-to-Average = 1.5 / 3.0 / 5.0) 下纯自建、纯 API 与混合溢出月度总成本对比。

    示意场景：某中型企业 AI 平台月均有效输出吞吐需求为 20,000 output tokens/s（固定均值），
    对应 30 天（720 小时）共产生 51.84B（51,840M）output tokens（按输入输出 3:1，共 155.52B input tokens）。
    为构造解析可复算的日内潮汐曲线，用两段阶梯+平滑峰谷分布（共 24 小时）：
    - 令每个峰谷比 P/A 下，全天 24 小时负载倍率为分档时序（均值严格等于 1.0，峰值严格等于 P/A）：
      * P/A = 1.5: 8h 谷值 0.55x, 8h 平段 0.95x, 8h 峰值 1.50x  -> 均值 = (0.55+0.95+1.50)/3 = 1.000
      * P/A = 3.0: 12h 谷值 0.30x, 8h 平段 1.05x, 4h 峰值 3.00x -> 均值 = (12*0.3+8*1.05+4*3.0)/24 = (3.6+8.4+12)/24 = 1.000
      * P/A = 5.0: 14h 谷值 0.25x, 7h 平段 0.785714x, 3h 峰值 5.00x -> 均值 = (14*0.25 + 7*5.5/7 + 3*5.0)/24 = (3.5+5.5+15)/24 = 1.000
    成本口径：
    - 专用集群（按 4xH100 节点组，单卡有效稳态输出 610.75 tok/s/GPU，安全水位封顶 80% 即单卡额定承载 488.6 tok/s/GPU）：
      采用 3 年承诺/托管集群全口径单价 $5.40/GPU·h（对齐 Azure 3 年 RI，含全口径运维分摊后设 $6.00/GPU·h 示意专用价），
      按整 4 卡 TP=4 副本向上取整。
    - 托管 API（采用 2026 年 12 月核对的两档真实官方参考价）：
      * 档位 A（对标 OpenAI gpt-6.1-terra: $1.00 in / $5.00 out；3:1 输入输出下每 1M 输出等价消耗 3M in + 1M out = $8.00 / 1M 输出等价；
        若开启 50% Prompt Cache 命中（cached $0.05/1M），每 1M 输出等价为 1.5*$1.00 + 1.5*$0.05 + $5.00 = $6.575）
      * 档位 B（对标 OpenAI gpt-6.2-sol / Claude Sonnet 5.5: $2.00 in / $10.00 out；3:1 无缓存每 1M 输出等价 $16.00；
        50% 缓存命中（$0.10）为 1.5*$2.00 + 1.5*$0.10 + $10.00 = $13.15）
      * 档位 C（开源 70B 托管 Serverless 参考价 $0.90 in / $0.90 out，3:1 下每 1M 输出等价 3*$0.90 + $0.90 = $3.60）
      为突出自建 Llama 3.1 70B 与同级开源 70B API（$3.60 / 1M 输出等价）及商用中档 API（gpt-6.1-terra 50% 缓存 $6.575 / 1M 输出等价）的真实拐点，
      以每 1M 输出等价 $6.575（商用中档）为主对照，同时输出 $3.60（开源 70B 托管）对照！
    """
    avg_tps = 20_000.0  # 月均输出 tok/s
    days = 30
    hours_month = days * 24  # 720 h
    total_out_mtok = avg_tps * hours_month * 3600.0 / 1e6  # 51,840 M output tokens

    # 单卡安全承载（610.75 * 0.80 = 488.6 tok/s/GPU，为 KV 池留 20% 缓冲）
    safe_tps_per_gpu = 610.75 * 0.80
    dedicated_gpu_hr = 6.00  # 示意专用 H100 全口径小时成本（介于 Azure 3Y RI $5.40 与 AWS 按需 $6.88 之间）

    # 托管 API 每 1M output 等价单价（含 3M input，50% Prompt Cache 命中，全部核对于 2026-12 官方定价页）
    # 档位 A：OpenAI gpt-6.1-terra ($1.00 in / $0.05 cached / $5.00 out) -> 1.5*1.00 + 1.5*0.05 + 5.00 = $6.575
    # 档位 B：OpenAI gpt-6.2-sol & Claude Sonnet 5.5 ($2.00 in / $0.10 cached / $10.00 out) -> 1.5*2.00 + 1.5*0.10 + 10.00 = $13.150
    api_usd_per_m_out_mid = 1.5 * 1.00 + 1.5 * 0.05 + 5.00   # $6.575
    api_usd_per_m_out_high = 1.5 * 2.00 + 1.5 * 0.10 + 10.00  # $13.150

    # 3 组峰谷比日内负荷曲线 (hours, multiplier)
    profiles = {
        1.5: [(8, 0.55), (8, 0.95), (8, 1.50)],
        3.0: [(12, 0.30), (8, 1.05), (4, 3.00)],
        5.0: [(14, 0.25), (7, 5.5 / 7.0), (3, 5.00)],
    }

    results = []
    for pa, segments in profiles.items():
        # 验证均值 = 1.0
        mean_check = sum(h * m for h, m in segments) / 24.0
        assert abs(mean_check - 1.0) < 1e-9

        peak_tps = avg_tps * pa
        # 策略 A：纯专用集群按峰值配足（按 TP=4 向上取整）
        gpus_peak = math.ceil((peak_tps / safe_tps_per_gpu) / 4.0) * 4
        cost_pure_ded = gpus_peak * dedicated_gpu_hr * hours_month
        eff_util_pure_ded = avg_tps / (gpus_peak * 610.75)

        # 策略 B：纯托管 API（中档 $6.575 与主力档 $13.150）
        cost_pure_api_mid = total_out_mtok * api_usd_per_m_out_mid
        cost_pure_api_high = total_out_mtok * api_usd_per_m_out_high

        # 策略 C：基线自建 + 峰值溢出 API — 穷举最优基线 GPU 数（步长 4 卡）
        best_mid = None
        best_high = None
        for gpus in range(0, gpus_peak + 4, 4):
            cap_tps = gpus * safe_tps_per_gpu
            ded_cost = gpus * dedicated_gpu_hr * hours_month
            # 计算溢出输出 token 数
            spill_mtok_day = 0.0
            served_ded_mtok_day = 0.0
            for h, m in segments:
                demand = avg_tps * m
                spill = max(0.0, demand - cap_tps)
                served = demand - spill
                spill_mtok_day += spill * h * 3600.0 / 1e6
                served_ded_mtok_day += served * h * 3600.0 / 1e6
            spill_mtok_month = spill_mtok_day * days
            tot_mid = ded_cost + spill_mtok_month * api_usd_per_m_out_mid
            tot_high = ded_cost + spill_mtok_month * api_usd_per_m_out_high
            ded_time_util = (served_ded_mtok_day / (gpus * safe_tps_per_gpu * 24 * 3600 / 1e6)) if gpus > 0 else 0.0
            if best_mid is None or tot_mid < best_mid["total"]:
                best_mid = {
                    "gpus": gpus,
                    "ded_cost": ded_cost,
                    "api_cost": spill_mtok_month * api_usd_per_m_out_mid,
                    "total": tot_mid,
                    "spill_pct": spill_mtok_month / total_out_mtok * 100.0,
                    "base_load_util_pct": ded_time_util * 100.0,
                }
            if best_high is None or tot_high < best_high["total"]:
                best_high = {
                    "gpus": gpus,
                    "ded_cost": ded_cost,
                    "api_cost": spill_mtok_month * api_usd_per_m_out_high,
                    "total": tot_high,
                    "spill_pct": spill_mtok_month / total_out_mtok * 100.0,
                    "base_load_util_pct": ded_time_util * 100.0,
                }

        results.append({
            "pa": pa,
            "gpus_peak": gpus_peak,
            "cost_pure_ded": cost_pure_ded,
            "eff_util_pure_ded_pct": eff_util_pure_ded * 100.0,
            "cost_pure_api_mid": cost_pure_api_mid,
            "cost_pure_api_high": cost_pure_api_high,
            "hybrid_mid": best_mid,
            "hybrid_high": best_high,
            "save_vs_ded_mid_pct": (1.0 - best_mid["total"] / cost_pure_ded) * 100.0,
            "save_vs_api_mid_pct": (1.0 - best_mid["total"] / cost_pure_api_mid) * 100.0,
            "save_vs_ded_high_pct": (1.0 - best_high["total"] / cost_pure_ded) * 100.0,
        })

    # 解析临界溢出小时阈值 H*: 买 1 块固定 GPU 全月多花 dedicated_gpu_hr * 720,
    # 只要该卡每月被溢出流量填满 H* 小时就打平 API 成本
    h_star_mid = (dedicated_gpu_hr * hours_month) / (safe_tps_per_gpu * 3600.0 / 1e6 * api_usd_per_m_out_mid)
    h_star_high = (dedicated_gpu_hr * hours_month) / (safe_tps_per_gpu * 3600.0 / 1e6 * api_usd_per_m_out_high)

    return {
        "total_out_mtok": total_out_mtok,
        "safe_tps_per_gpu": safe_tps_per_gpu,
        "dedicated_gpu_hr": dedicated_gpu_hr,
        "api_mid_rate": api_usd_per_m_out_mid,
        "api_high_rate": api_usd_per_m_out_high,
        "h_star_mid_hr": h_star_mid,
        "h_star_mid_pct": h_star_mid / hours_month * 100.0,
        "h_star_high_hr": h_star_high,
        "h_star_high_pct": h_star_high / hours_month * 100.0,
        "rows": results,
    }


def training_ettr_cash_savings():
    """算例 5：训练集群 ETTR 从 75% 提升到 92% 的直接现金节省与 $/10^21 FLOPs_eff 算术。

    场景：1,024 张 H100 SXM（128 台 8 卡节点），单卡 BF16 稠密峰值 989 TFLOPS，
    稳态 MFU = 40%（参考 Llama 3 405B 预训练 38%-43% 区间）。
    目标：完成 1.2e24 FLOPs（即 1,200 ZFLOPs_eff，约 70B 模型 2.86T tokens 预训练，6ND = 6*70B*2.86T）。
    同时按固定 30 天（720 小时）租期计算不同 ETTR 下的浪费现金与每 ZFLOPs_eff (10^21 FLOPs) 单位成本。
    """
    n_gpus = 1024
    peak_bf16_tflops = 989.0  # H100 SXM dense BF16
    mfu = 0.40
    # 满 ETTR=100% 时每小时有效模型 FLOPs:
    eff_flops_per_hr_100 = n_gpus * (peak_bf16_tflops * 1e12) * mfu * 3600.0
    eff_zflops_per_hr_100 = eff_flops_per_hr_100 / 1e21  # 10^21 FLOPs / hr

    tco = tco_breakdown_h100_node()
    rates = {
        "AWS p5.48xlarge 按需 ($6.88/GPU·h)": 6.88,
        "自建全口径含冗余 ($2.59/GPU·h)": round(tco["eff_gpu_hr"], 2),
    }

    target_zflops = 1200.0  # 1.2e24 FLOPs
    ettr_levels = [0.75, 0.85, 0.92]
    fixed_hours = 720.0  # 30 天固定窗口

    rows = []
    for ettr in ettr_levels:
        zflops_hr = eff_zflops_per_hr_100 * ettr
        wall_hours_needed = target_zflops / zflops_hr
        wall_days_needed = wall_hours_needed / 24.0
        entry = {
            "ettr": ettr,
            "zflops_hr": zflops_hr,
            "wall_hours_needed": wall_hours_needed,
            "wall_days_needed": wall_days_needed,
            "fixed_30d_zflops": zflops_hr * fixed_hours,
        }
        for rname, rate in rates.items():
            cluster_hr_cost = n_gpus * rate
            cost_per_zflop = cluster_hr_cost / zflops_hr
            job_total_cost = cluster_hr_cost * wall_hours_needed
            wasted_30d_cash = cluster_hr_cost * fixed_hours * (1.0 - ettr)
            entry[rname] = {
                "cluster_hr_cost": cluster_hr_cost,
                "cost_per_zflop": cost_per_zflop,
                "job_total_cost": job_total_cost,
                "wasted_30d_cash": wasted_30d_cash,
            }
        rows.append(entry)

    # 计算 75% -> 92% 的直接差额
    r75, r92 = rows[0], rows[2]
    savings = {}
    for rname in rates:
        savings[rname] = {
            "job_cash_saved": r75[rname]["job_total_cost"] - r92[rname]["job_total_cost"],
            "job_days_saved": r75["wall_days_needed"] - r92["wall_days_needed"],
            "fixed_30d_waste_cut": r75[rname]["wasted_30d_cash"] - r92[rname]["wasted_30d_cash"],
            "unit_cost_drop_pct": (1.0 - r92[rname]["cost_per_zflop"] / r75[rname]["cost_per_zflop"]) * 100.0,
        }
    return {"eff_zflops_per_hr_100": eff_zflops_per_hr_100, "target_zflops": target_zflops, "rows": rows, "savings": savings}


def hardware_generation_inflection():
    """算例 6：硬件代际选型拐点——TPOT SLO 约束下 L40S / A100 / H100 / H200 / B200 真实单位 Token 成本。

    第一部分（解析模型）：Llama 3.1 70B（70.55B 参数，FP8 权重 70.55 GB，FP8 KV 160 KiB/tok，
    4K 上下文 -> 单请求 KV = 0.625 GiB = 0.671 GB），统一在 4 卡（TP=4）上运行：
    - 有效显存带宽按标称 70% 计，每步固定同步/kernel 开销：
      * PCIe 4xL40S: 3.5 ms（无 NVLink，AllReduce 走 PCIe）
      * NVLink 4xA100 / 4xH100 / 4xH200: 2.0 ms
      * NVLink 5th-gen 4xB200: 1.5 ms（FP4 权重减半至 35.28 GB，FP8 KV 0.671 GB）
    在严格 TPOT <= 35 ms 与严苛 TPOT <= 20 ms 两种在线 SLO 约束下，计算最大可行批大小 B_max、
    集群有效吞吐与 AWS us-east-1 官方按需单价折算的 USD / 1M output tokens。

    第二部分（MLPerf Inference v5.0 官方公开实测对账）：
    8xH200 (AWS p5en.48xlarge $63.296/h) vs 8xB200 FP4 (AWS p6-b200.48xlarge $113.9328/h)
    在 Llama 2 70B Server (33,072 vs 98,443 tok/s) 与 Offline (34,988 vs 98,858 tok/s) 的真实单位租金对比。
    """
    # AWS us-east-1 官方 Linux 按需单价（2026 年 12 月核对）
    # L40S 取 g6e.12xlarge (4xL40S) = $10.49264/h -> $2.623/GPU·h
    # 其余 8 卡机型均按 4 卡折半计费以便同为 TP=4 公平对比
    gpus = [
        {
            "name": "4x L40S (FP8, PCIe)",
            "vram_gb_gpu": 48.0,
            "bw_tb_s_gpu": 0.864,
            "weight_gb": 70.55,  # FP8
            "kv_gb_per_req": 4096 * 163840 / 1e9,  # 0.671 GB (FP8 KV)
            "overhead_ms": 3.5,
            "cost_4gpu_hr": 10.49264,  # AWS g6e.12xlarge
        },
        {
            "name": "4x A100 80GB (FP8/W8A16, NVLink)",
            "vram_gb_gpu": 80.0,
            "bw_tb_s_gpu": 2.039,
            "weight_gb": 70.55,
            "kv_gb_per_req": 4096 * 163840 / 1e9,
            "overhead_ms": 2.0,
            "cost_4gpu_hr": 27.44705 / 2.0,  # 0.5 * p4de.24xlarge
        },
        {
            "name": "4x H100 80GB (FP8, NVLink)",
            "vram_gb_gpu": 80.0,
            "bw_tb_s_gpu": 3.35,
            "weight_gb": 70.55,
            "kv_gb_per_req": 4096 * 163840 / 1e9,
            "overhead_ms": 2.0,
            "cost_4gpu_hr": 55.04 / 2.0,  # 0.5 * p5.48xlarge
        },
        {
            "name": "4x H200 141GB (FP8, NVLink)",
            "vram_gb_gpu": 141.0,
            "bw_tb_s_gpu": 4.80,
            "weight_gb": 70.55,
            "kv_gb_per_req": 4096 * 163840 / 1e9,
            "overhead_ms": 2.0,
            "cost_4gpu_hr": 63.296 / 2.0,  # 0.5 * p5en.48xlarge
        },
        {
            "name": "4x B200 180GB (FP4 权重, NVLink5)",
            "vram_gb_gpu": 180.0,
            "bw_tb_s_gpu": 8.00,
            "weight_gb": 35.28,  # NVFP4
            "kv_gb_per_req": 4096 * 163840 / 1e9,  # 仍用 FP8 KV 保精度
            "overhead_ms": 1.5,
            "cost_4gpu_hr": 113.9328 / 2.0,  # 0.5 * p6-b200.48xlarge
        },
    ]

    bw_eff = 0.70
    slo_targets_ms = [35.0, 20.0]
    analytical = []

    for g in gpus:
        agg_bw_gb_s = 4 * g["bw_tb_s_gpu"] * 1000.0 * bw_eff
        # 显存容量硬上限：总显存 * 0.90 - 4*4GB 运行时 - 权重
        avail_kv_gb = 4 * g["vram_gb_gpu"] * 0.90 - 16.0 - g["weight_gb"]
        b_mem_cap = max(0, int(avail_kv_gb // g["kv_gb_per_req"]))
        # 纯读权重单步下限时间（B=1）
        min_tpot_ms = (g["weight_gb"] / agg_bw_gb_s) * 1000.0 + g["overhead_ms"]

        row = {
            "name": g["name"],
            "cost_4gpu_hr": g["cost_4gpu_hr"],
            "agg_bw_eff_tb_s": agg_bw_gb_s / 1000.0,
            "b_mem_cap": b_mem_cap,
            "min_tpot_ms": min_tpot_ms,
            "slos": {},
        }
        for t_max in slo_targets_ms:
            rem_ms = t_max - g["overhead_ms"]
            if rem_ms <= 0:
                b_bw = 0
            else:
                max_bytes_gb = agg_bw_gb_s * (rem_ms / 1000.0)
                if max_bytes_gb <= g["weight_gb"]:
                    b_bw = 0
                else:
                    b_bw = int((max_bytes_gb - g["weight_gb"]) // g["kv_gb_per_req"])
            b_eff = min(b_mem_cap, b_bw)
            if b_eff > 0:
                step_ms = ((g["weight_gb"] + b_eff * g["kv_gb_per_req"]) / agg_bw_gb_s) * 1000.0 + g["overhead_ms"]
                tps = b_eff / (step_ms / 1000.0)
                usd_1m = g["cost_4gpu_hr"] / (tps * 3600.0 / 1e6)
            else:
                step_ms = min_tpot_ms
                tps = 0.0
                usd_1m = math.inf
            row["slos"][t_max] = {
                "b_eff": b_eff,
                "step_ms": step_ms,
                "tps": tps,
                "usd_1m": usd_1m,
            }
        analytical.append(row)

    # MLPerf Inference v5.0 官方公开数据对账（NVIDIA Blog, Apr 2025）+ AWS 实时按需价（Dec 2026）
    mlperf_h200_srv = 33_072.0
    mlperf_b200_srv = 98_443.0
    mlperf_h200_off = 34_988.0
    mlperf_b200_off = 98_858.0
    p5en_hr = 63.296
    p6b200_hr = 113.9328

    mlperf = {
        "h200_server_usd_1m": p5en_hr / (mlperf_h200_srv * 3600.0 / 1e6),
        "b200_server_usd_1m": p6b200_hr / (mlperf_b200_srv * 3600.0 / 1e6),
        "h200_offline_usd_1m": p5en_hr / (mlperf_h200_off * 3600.0 / 1e6),
        "b200_offline_usd_1m": p6b200_hr / (mlperf_b200_off * 3600.0 / 1e6),
        "price_ratio": p6b200_hr / p5en_hr,
        "server_speedup": mlperf_b200_srv / mlperf_h200_srv,
        "offline_speedup": mlperf_b200_off / mlperf_h200_off,
        "server_cost_drop_pct": (1.0 - (p6b200_hr / mlperf_b200_srv) / (p5en_hr / mlperf_h200_srv)) * 100.0,
        "offline_cost_drop_pct": (1.0 - (p6b200_hr / mlperf_b200_off) / (p5en_hr / mlperf_h200_off)) * 100.0,
    }
    return {"analytical": analytical, "mlperf": mlperf}


if __name__ == "__main__":
    print("=== 1. Utilization Trap Comparison (AWS H100 $6.88/GPU·h) ===")
    for r in utilization_trap_comparison():
        c = "INF" if math.isinf(r["cost_per_1m_usd"]) else f"${r['cost_per_1m_usd']:.2f}"
        print(
            f"  {r['name']:46s} | Util={r['gpu_util_pct']:5.1f}% | SM={r['sm_active']:.3f} "
            f"| Tensor={r['tensor_active']:.3f} | DRAM={r['dram_active']:.3f} | {r['power_w']}W "
            f"| {r['goodput_tok_s_gpu']:6.2f} tok/s | {c}/1M"
        )

    print("\n=== 2. 8xH100 Full TCO Breakdown (Self-Built vs Cloud) ===")
    tco = tco_breakdown_h100_node()
    print(f"  Server CapEx (4y+15% fin): ${tco['server_hr']:.2f}/node·h ({tco['server_hr']/tco['raw_node_hr']*100:.1f}%)")
    print(f"  Net & Storage CapEx:       ${tco['net_stor_hr']:.2f}/node·h ({tco['net_stor_hr']/tco['raw_node_hr']*100:.1f}%)")
    print(f"  Power (8.16kW*PUE1.25):    ${tco['power_hr']:.2f}/node·h ({tco['power_hr']/tco['raw_node_hr']*100:.1f}%)")
    print(f"  Colo/Liquid Cooling Quota: ${tco['colo_cooling_hr']:.2f}/node·h ({tco['colo_cooling_hr']/tco['raw_node_hr']*100:.1f}%)")
    print(f"  Ops & RMA Spares:          ${tco['ops_spares_hr']:.2f}/node·h ({tco['ops_spares_hr']/tco['raw_node_hr']*100:.1f}%)")
    print(f"  Raw Node / GPU-hr:         ${tco['raw_node_hr']:.2f}/node·h | ${tco['raw_gpu_hr']:.2f}/GPU·h")
    print(f"  Eff (85% avail) Node/GPU:  ${tco['eff_node_hr']:.2f}/node·h | ${tco['eff_gpu_hr']:.2f}/GPU·h")
    for k, (nh, gh) in tco["cloud_refs"].items():
        print(f"  [Ref] {k:42s}: ${nh:6.2f}/node·h | ${gh:5.2f}/GPU·h")

    print("\n=== 3. Cost per 1M Output Tokens Matrix ===")
    mat = cost_per_1m_tokens_matrix()
    print("  TPS/GPU:", mat["tps_list"])
    print("  [100% Time Util]")
    for row in mat["matrix_full"]:
        vals = " | ".join(f"${v:6.2f}" for v in row[2:])
        print(f"    {row[0]:18s} (${row[1]:5.2f}/h): {vals}")
    print("  [50% Time Util]")
    for row in mat["matrix_half"]:
        vals = " | ".join(f"${v:6.2f}" for v in row[2:])
        print(f"    {row[0]:18s} (${row[1]:5.2f}/h): {vals}")
    print(f"  AWS P5 B=64 (610.75 tok/s/GPU) @ 60% time util: ${mat['aws_b64_60pct_output_usd_1m']:.2f} / 1M output tokens")

    print("\n=== 4. Peak-to-Average Hybrid Economics (20,000 avg out tok/s, 51,840M out tok/mo) ===")
    hyb = peak_to_avg_hybrid_economics()
    print(f"  Safe cap/GPU={hyb['safe_tps_per_gpu']:.2f} tok/s | Ded=${hyb['dedicated_gpu_hr']:.2f}/GPU·h")
    print(f"  API Mid (gpt-6.1-terra 50% cache, 3:1)=${hyb['api_mid_rate']:.3f}/M out | H*={hyb['h_star_mid_hr']:.1f}h/mo ({hyb['h_star_mid_pct']:.1f}%)")
    print(f"  API High (gpt-6.2-sol/Sonnet 5.5 50% cache)=${hyb['api_high_rate']:.3f}/M out | H*={hyb['h_star_high_hr']:.1f}h/mo ({hyb['h_star_high_pct']:.1f}%)")
    for r in hyb["rows"]:
        hm = r["hybrid_mid"]
        hh = r["hybrid_high"]
        print(
            f"  P/A={r['pa']:.1f} | PeakGPUs={r['gpus_peak']:3d} (Util={r['eff_util_pure_ded_pct']:4.1f}%) "
            f"| PureDed=${r['cost_pure_ded']:,.0f} | PureAPI(Mid)=${r['cost_pure_api_mid']:,.0f} "
            f"| Hyb(Mid)=${hm['total']:,.0f} (Base={hm['gpus']}GPU, Spill={hm['spill_pct']:.1f}%, BaseUtil={hm['base_load_util_pct']:.1f}%, -{r['save_vs_ded_mid_pct']:.1f}% vs Ded)"
        )
        print(
            f"           | PureAPI(High)=${r['cost_pure_api_high']:,.0f} "
            f"| Hyb(High)=${hh['total']:,.0f} (Base={hh['gpus']}GPU, Spill={hh['spill_pct']:.1f}%, BaseUtil={hh['base_load_util_pct']:.1f}%, -{r['save_vs_ded_high_pct']:.1f}% vs Ded)"
        )

    print("\n=== 5. Training ETTR Cash Savings (1,024x H100, MFU=40%, Target=1,200 ZFLOPs) ===")
    tr = training_ettr_cash_savings()
    print(f"  100% ETTR effective rate: {tr['eff_zflops_per_hr_100']:.4f} ZFLOPs/h")
    for r in tr["rows"]:
        print(f"  ETTR={r['ettr']*100:.0f}% | {r['zflops_hr']:.4f} ZFLOPs/h | Wall={r['wall_days_needed']:.2f} days ({r['wall_hours_needed']:.1f}h)")
        for k in ("AWS p5.48xlarge 按需 ($6.88/GPU·h)", "自建全口径含冗余 ($2.59/GPU·h)"):
            d = r[k]
            print(f"    {k:34s}: ${d['cost_per_zflop']:,.2f}/ZFLOP | Job=${d['job_total_cost']:,.0f} | 30d Waste=${d['wasted_30d_cash']:,.0f}")
    for k, s in tr["savings"].items():
        print(f"  [75% -> 92%] {k}: JobSave=${s['job_cash_saved']:,.0f} ({s['job_days_saved']:.2f}d), 30dWasteCut=${s['fixed_30d_waste_cut']:,.0f}, UnitDrop=-{s['unit_cost_drop_pct']:.1f}%")

    print("\n=== 6. Hardware Generation Inflection (Llama 3.1 70B, 4-GPU TP=4, AWS us-east-1) ===")
    hw = hardware_generation_inflection()
    for r in hw["analytical"]:
        s35 = r["slos"][35.0]
        s20 = r["slos"][20.0]
        u35 = "FAIL" if math.isinf(s35["usd_1m"]) else f"${s35['usd_1m']:.2f}"
        u20 = "FAIL" if math.isinf(s20["usd_1m"]) else f"${s20['usd_1m']:.2f}"
        print(
            f"  {r['name']:34s} | ${r['cost_4gpu_hr']:6.2f}/4GPU·h | MinTPOT={r['min_tpot_ms']:4.1f}ms | MemCap={r['b_mem_cap']:3d} "
            f"| <=35ms: B={s35['b_eff']:3d}, {s35['tps']:6.0f} tok/s, {u35}/1M "
            f"| <=20ms: B={s20['b_eff']:3d}, {s20['tps']:6.0f} tok/s, {u20}/1M"
        )
    ml = hw["mlperf"]
    print(
        f"  [MLPerf v5.0 Llama 2 70B] PriceRatio(B200/H200)={ml['price_ratio']:.2f}x | "
        f"ServerSpeedup={ml['server_speedup']:.2f}x -> H200 ${ml['h200_server_usd_1m']:.2f}/1M vs B200 ${ml['b200_server_usd_1m']:.2f}/1M (-{ml['server_cost_drop_pct']:.1f}%) | "
        f"Offline: H200 ${ml['h200_offline_usd_1m']:.2f}/1M vs B200 ${ml['b200_offline_usd_1m']:.2f}/1M (-{ml['offline_cost_drop_pct']:.1f}%)"
    )
