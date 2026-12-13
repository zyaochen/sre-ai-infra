#!/usr/bin/env python3
"""AI-13 可复算算术脚本：流式 LLM SLO 分解、RPM 过载倍数、双阶段 Token 桶仿真与联合错误预算。

仅使用 Python 标准库。运行：
    python3 calc/13.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 共享硬件与模型基线（与 AI-09 对齐：4xH100 SXM, Llama 3.1 70B BF16, TP=4）
# ---------------------------------------------------------------------------
LLAMA70B_PARAMS = 70_553_706_496          # 70.55B 精确参数量
LLAMA70B_LAYERS = 80
LLAMA70B_HIDDEN = 8_192
LLAMA70B_KV_BYTES_PER_TOK = 327_680       # 320 KiB/tok (BF16, GQA n_kv=8, d_h=128)
H100_4X_EFF_TFLOPS = 1_978.0              # 4xH100 SXM 50% MFU 有效算力 (TFLOPS)
H100_4X_KV_POOL_TOKENS = 460_663          # TP=4 BF16 净余 KV 池 Token 数 (140.58 GiB)
DEFAULT_ITL_SEC = 0.030                   # 30 ms 典型 Decode ITL


def prefill_flops(s_in: int) -> float:
    """Llama 3.1 70B 单条长度为 s_in 的 Prefill 浮点运算量（FLOPs）。

    公式（同 AI-09 第 2.3 节）：
        FLOPs_pf(S) = 2 * N * S + 2 * L * H * S^2
    前项为线性投影，后项为因果自注意力（系数 2 计入 QK^T 与 PV 的半三角有效乘加）。
    """
    linear = 2.0 * LLAMA70B_PARAMS * s_in
    attn = 2.0 * LLAMA70B_LAYERS * LLAMA70B_HIDDEN * (s_in ** 2)
    return linear + attn


def kv_time_area_gib_s(s_in: int, l_out: int, itl_s: float = DEFAULT_ITL_SEC) -> float:
    """单请求全生命周期 KV 显存时间面积（GiB·s）。

    公式（同 AI-09 第 1.4 节）：
        A_KV = m_kv * ITL * (S_in * L_out + L_out * (L_out + 1) / 2)
    """
    token_steps = s_in * l_out + l_out * (l_out + 1) / 2.0
    bytes_s = LLAMA70B_KV_BYTES_PER_TOK * itl_s * token_steps
    return bytes_s / (1024.0 ** 3)


# ---------------------------------------------------------------------------
# 算例 1：整请求 E2EL 为何掩盖流式体验故障 + 人类阅读速度对照
# ---------------------------------------------------------------------------
def compare_e2e_aliasing() -> Dict[str, object]:
    """比较 4 条请求在 E2EL、TTFT、TPOT、ITL P99 与 Goodput 判定上的分歧。

    公式：
        E2EL = TTFT + (L_out - 1) * TPOT
    人类默读速度基准（Brysbaert 2019, 190 studies, N=18,573）：
        成人英文非虚构 238 wpm (3.97 words/s)，虚构 260 wpm (4.33 words/s)；
        按 1.35 tokens/word 换算分别约 5.36 tok/s (TPOT 186.7 ms) 与 5.85 tok/s (TPOT 170.9 ms)。
    """
    slo_ttft_s = 1.50
    slo_tpot_ms = 50.0
    slo_itl_p99_ms = 150.0
    slo_e2el_legacy_s = 15.0

    cases = [
        {
            "id": "A",
            "label": "正常长回复",
            "ttft_s": 0.45,
            "l_out": 500,
            "tpot_ms": 22.0,
            "itl_p99_ms": 35.0,
            "aborted": False,
        },
        {
            "id": "B",
            "label": "正常超长输出",
            "ttft_s": 0.60,
            "l_out": 2000,
            "tpot_ms": 20.0,
            "itl_p99_ms": 32.0,
            "aborted": False,
        },
        {
            "id": "C",
            "label": "首字卡死故障",
            "ttft_s": 10.20,
            "l_out": 60,
            "tpot_ms": 20.0,
            "itl_p99_ms": 30.0,
            "aborted": False,
        },
        {
            "id": "D",
            "label": "吐字间歇卡顿",
            "ttft_s": 0.50,
            "l_out": 250,
            "tpot_ms": 44.0,
            "itl_p99_ms": 1500.0,
            "aborted": False,
        },
    ]

    rows = []
    for c in cases:
        e2el_s = c["ttft_s"] + (c["l_out"] - 1) * (c["tpot_ms"] / 1000.0)
        tok_per_s = 1000.0 / c["tpot_ms"]
        legacy_pass = e2el_s <= slo_e2el_legacy_s
        stream_pass = (
            (not c["aborted"])
            and (c["ttft_s"] <= slo_ttft_s)
            and (c["tpot_ms"] <= slo_tpot_ms)
            and (c["itl_p99_ms"] <= slo_itl_p99_ms)
        )
        rows.append({
            **c,
            "e2el_s": round(e2el_s, 2),
            "tok_per_s": round(tok_per_s, 1),
            "legacy_pass": legacy_pass,
            "stream_pass": stream_pass,
        })

    # Brysbaert (2019) reading speed conversion
    tok_per_word = 1.35
    nonfic_wpm = 238.0
    fic_wpm = 260.0
    nonfic_tps = (nonfic_wpm / 60.0) * tok_per_word
    fic_tps = (fic_wpm / 60.0) * tok_per_word

    return {
        "slo": {
            "ttft_s": slo_ttft_s,
            "tpot_ms": slo_tpot_ms,
            "itl_p99_ms": slo_itl_p99_ms,
            "legacy_e2el_s": slo_e2el_legacy_s,
        },
        "rows": rows,
        "reading": {
            "nonfic_wpm": nonfic_wpm,
            "fic_wpm": fic_wpm,
            "tok_per_word": tok_per_word,
            "nonfic_tps": round(nonfic_tps, 2),
            "nonfic_tpot_ms": round(1000.0 / nonfic_tps, 1),
            "fic_tps": round(fic_tps, 2),
            "fic_tpot_ms": round(1000.0 / fic_tps, 1),
        },
    }


# ---------------------------------------------------------------------------
# 算例 2：混合流量下纯 RPM 限流导致的瞬时 Prefill 算力与 KV 过载倍数
# ---------------------------------------------------------------------------
def rpm_overload_mixed_traffic() -> Dict[str, object]:
    """恒定 300 RPM（5.0 req/s）下，短问答掺入长上下文请求引发的 Prefill 算力、TPM 与 KV 面积放大倍数。

    基线单请求（短问答）：S_in = 512, L_out = 256。
    对比长请求：8K RAG (8,192 / 512)、32K 总结 (32,768 / 1,024)、100K 全文分析 (100,000 / 1,024)。
    同时计算成本加权配额（输入权重 w_in=1, 输出权重 w_out=4，对齐主流闭源 API 与带宽占比口径）。
    """
    rpm_cap = 300
    rps_cap = rpm_cap / 60.0  # 5.0 req/s
    w_in, w_out = 1.0, 4.0

    profiles = {
        "short_qa": (512, 256),
        "rag_8k": (8_192, 512),
        "doc_32k": (32_768, 1_024),
        "doc_100k": (100_000, 1_024),
        "cot_long": (1_024, 4_096),
    }

    single_stats = {}
    base_pf = prefill_flops(*profiles["short_qa"][:1])
    base_kv = kv_time_area_gib_s(*profiles["short_qa"])
    for k, (si, lo) in profiles.items():
        pf = prefill_flops(si)
        pf_s = pf / (H100_4X_EFF_TFLOPS * 1e12)
        kv_a = kv_time_area_gib_s(si, lo)
        w_tok = w_in * si + w_out * lo
        single_stats[k] = {
            "s_in": si,
            "l_out": lo,
            "pf_tflops_s": round(pf / 1e12, 2),
            "pf_time_s": round(pf_s, 3),
            "pf_eq_short": round(pf / base_pf, 1),
            "kv_area_gib_s": round(kv_a, 2),
            "kv_eq_short": round(kv_a / base_kv, 1),
            "weighted_tok": int(w_tok),
            "weighted_eq_short": round(w_tok / (w_in * 512 + w_out * 256), 1),
        }

    # 恒定 300 RPM 下的 5 组混合流量场景
    mixes = [
        ("S0：100% 短问答 (512/256)", [("short_qa", 1.00)]),
        ("S1：90% 短问答 + 10% 8K RAG", [("short_qa", 0.90), ("rag_8k", 0.10)]),
        ("S2：95% 短问答 + 5% 32K 总结", [("short_qa", 0.95), ("doc_32k", 0.05)]),
        ("S3：98% 短问答 + 2% 100K 文档", [("short_qa", 0.98), ("doc_100k", 0.02)]),
        ("S4：90% 短问答 + 10% 100K 文档", [("short_qa", 0.90), ("doc_100k", 0.10)]),
        ("S5：90% 短问答 + 10% 4K 长思维链", [("short_qa", 0.90), ("cot_long", 0.10)]),
    ]

    base_pf_rate = rps_cap * base_pf  # FLOP/s
    base_itpm = rpm_cap * 512
    base_otpm = rpm_cap * 256
    base_tpm = base_itpm + base_otpm
    base_wtpm = rpm_cap * (w_in * 512 + w_out * 256)
    base_kv_rate = rps_cap * base_kv  # GiB/s * s = avg GiB occupied

    mix_rows = []
    for label, parts in mixes:
        pf_rate = sum(rps_cap * frac * prefill_flops(profiles[p][0]) for p, frac in parts)
        itpm = sum(rpm_cap * frac * profiles[p][0] for p, frac in parts)
        otpm = sum(rpm_cap * frac * profiles[p][1] for p, frac in parts)
        tpm = itpm + otpm
        wtpm = w_in * itpm + w_out * otpm
        avg_kv_gib = sum(rps_cap * frac * kv_time_area_gib_s(*profiles[p]) for p, frac in parts)
        pf_util = pf_rate / (H100_4X_EFF_TFLOPS * 1e12)  # 所需 4xH100 节点有效算力倍数
        kv_pool_gib = H100_4X_KV_POOL_TOKENS * LLAMA70B_KV_BYTES_PER_TOK / (1024.0 ** 3)
        kv_util = avg_kv_gib / kv_pool_gib
        mix_rows.append({
            "label": label,
            "itpm": int(round(itpm)),
            "otpm": int(round(otpm)),
            "tpm": int(round(tpm)),
            "wtpm": int(round(wtpm)),
            "tpm_mult": round(tpm / base_tpm, 2),
            "wtpm_mult": round(wtpm / base_wtpm, 2),
            "pf_mult": round(pf_rate / base_pf_rate, 2),
            "pf_util_pct": round(pf_util * 100.0, 1),
            "avg_kv_gib": round(avg_kv_gib, 1),
            "kv_mult": round(avg_kv_gib / base_kv_rate, 2),
            "kv_util_pct": round(kv_util * 100.0, 1),
        })

    return {
        "rpm_cap": rpm_cap,
        "rps_cap": rps_cap,
        "weights": {"w_in": w_in, "w_out": w_out},
        "single_stats": single_stats,
        "mix_rows": mix_rows,
    }


# ---------------------------------------------------------------------------
# 算例 3：双阶段 Token 桶（Pre-deduct + Reconcile）解析与离散事件仿真
# ---------------------------------------------------------------------------
@dataclass
class ReqEvent:
    req_id: int
    arrival_t: float
    prompt_tok: int
    actual_out: int
    max_tokens: int
    duration_s: float


def _generate_stream_workload(
    lam_rps: float,
    total_s: float,
    seed: int = 42,
    max_tokens_client: int = 4096,
    decode_tps: float = 50.0,
) -> List[ReqEvent]:
    """生成固定种子的重尾流式请求序列。

    输出分布（混合重尾）：
      - 65% 短回复 U[120, 320]（均值 220）
      - 25% 中回复 U[350, 750]（均值 550）
      - 10% 长尾回复 U[900, 2,400]（均值 1,650）
    总体均值约 445.5 tok，P90 约 900 tok，客户端统一申报 max_tokens=4096。
    """
    rng = random.Random(seed)
    t = 0.0
    reqs: List[ReqEvent] = []
    idx = 0
    while True:
        t += rng.expovariate(lam_rps)
        if t >= total_s:
            break
        u = rng.random()
        if u < 0.65:
            out_tok = rng.randint(120, 320)
        elif u < 0.90:
            out_tok = rng.randint(350, 750)
        else:
            out_tok = rng.randint(900, 2400)
        prompt_tok = rng.randint(400, 1200)
        ttft = 0.40
        dur = ttft + out_tok / decode_tps
        reqs.append(ReqEvent(idx, t, prompt_tok, out_tok, max_tokens_client, dur))
        idx += 1
    return reqs


def _sim_token_bucket(
    reqs: List[ReqEvent],
    otpm_limit: float,
    bucket_cap: float,
    mode: str,
    pred_reserve: float = 700.0,
    conc_cap: int | None = None,
    warmup_s: float = 60.0,
    total_s: float = 360.0,
) -> Dict[str, float]:
    """运行输出 Token 桶离散事件仿真（精确事件驱动：到达与流结束结算）。

    mode:
      - "post_response": 入场仅查 tokens > 0，流结束扣 actual_out（允许扣成负值，体现透支）。
      - "reserve_max":   入场按 req.max_tokens 预扣，流结束退还 (max_tokens - actual_out)（封顶至 bucket_cap）。
      - "reserve_pred":  入场按 pred_reserve 预扣，流结束结算退还或补扣 (pred_reserve - actual_out)。
      - "dual_gate":     入场同时受并发槽位 conc_cap 与 reserve_pred Token 桶双门禁约束。
    """
    refill_rate = otpm_limit / 60.0  # tok/s
    tokens = bucket_cap
    last_t = 0.0

    # 事件堆：(time, kind, req_id, req, reserved_amount)
    # kind: 0 = finish (先结算释放再处理同时刻到达), 1 = arrival
    import heapq
    heap: List[Tuple[float, int, int, ReqEvent, float]] = []
    for r in reqs:
        heapq.heappush(heap, (r.arrival_t, 1, r.req_id, r, 0.0))

    in_flight = 0
    max_in_flight = 0
    reserved_in_flight = 0.0
    over_reserved_in_flight = 0.0   # sum_i max(0, R_i - L_i): 必将退还的虚占额度
    under_reserved_in_flight = 0.0  # sum_i max(0, L_i - R_i): 尚未覆盖的在途欠账

    # 稳态统计窗口 [warmup_s, total_s)
    arrived = 0
    admitted = 0
    rejected_tok = 0
    rejected_conc = 0
    settled_out_in_win = 0.0

    # 时间加权积分统计
    stat_time = 0.0
    area_reserved = 0.0
    area_over_res = 0.0
    area_under_res = 0.0
    area_in_flight = 0.0
    max_overshoot_tok = 0.0
    finish_log: List[Tuple[float, int]] = []

    def advance(now: float) -> None:
        nonlocal tokens, last_t, stat_time, area_reserved, area_over_res, area_under_res, area_in_flight
        dt = now - last_t
        if dt > 0:
            seg_a = max(last_t, warmup_s)
            seg_b = min(now, total_s)
            if seg_b > seg_a:
                w = seg_b - seg_a
                stat_time += w
                area_reserved += reserved_in_flight * w
                area_over_res += over_reserved_in_flight * w
                area_under_res += under_reserved_in_flight * w
                area_in_flight += in_flight * w
            tokens = min(bucket_cap, tokens + refill_rate * dt)
            last_t = now

    while heap:
        ev_t, kind, _, req, res_amt = heapq.heappop(heap)
        if ev_t > total_s and kind == 1:
            break
        advance(ev_t)

        if kind == 0:
            in_flight -= 1
            reserved_in_flight -= res_amt
            over_reserved_in_flight -= max(0.0, res_amt - req.actual_out)
            under_reserved_in_flight -= max(0.0, req.actual_out - res_amt)
            if mode == "post_response":
                tokens -= req.actual_out
            else:
                delta = res_amt - req.actual_out
                tokens = min(bucket_cap, tokens + delta)
            if warmup_s <= ev_t < total_s:
                settled_out_in_win += req.actual_out
                if tokens < 0:
                    max_overshoot_tok = max(max_overshoot_tok, -tokens)
            if ev_t <= total_s:
                finish_log.append((ev_t, req.actual_out))
        else:
            in_window = warmup_s <= ev_t < total_s
            if in_window:
                arrived += 1

            if mode == "dual_gate" and conc_cap is not None and in_flight >= conc_cap:
                if in_window:
                    rejected_conc += 1
                continue

            if mode == "post_response":
                need = 0.0
                ok = tokens > 0.0
            elif mode == "reserve_max":
                need = float(req.max_tokens)
                ok = tokens >= need
            else:
                need = float(pred_reserve)
                ok = tokens >= need

            if not ok:
                if in_window:
                    rejected_tok += 1
                continue

            tokens -= need
            in_flight += 1
            if in_window:
                max_in_flight = max(max_in_flight, in_flight)
                admitted += 1
            reserved_in_flight += need
            over_reserved_in_flight += max(0.0, need - req.actual_out)
            under_reserved_in_flight += max(0.0, req.actual_out - need)
            heapq.heappush(heap, (ev_t + req.duration_s, 0, req.req_id, req, need))

    # 滑动 60 秒窗口内的实际计费输出峰值
    peak_60s_out = 0
    j = 0
    running_sum = 0
    for ft, tok in finish_log:
        running_sum += tok
        while finish_log[j][0] < ft - 60.0:
            running_sum -= finish_log[j][1]
            j += 1
        if ft >= warmup_s + 60.0:
            peak_60s_out = max(peak_60s_out, running_sum)

    win_dur = total_s - warmup_s
    achieved_otpm = (settled_out_in_win / win_dur) * 60.0
    avg_res = area_reserved / stat_time if stat_time > 0 else 0.0
    avg_over = area_over_res / stat_time if stat_time > 0 else 0.0
    avg_under = area_under_res / stat_time if stat_time > 0 else 0.0
    avg_conc = area_in_flight / stat_time if stat_time > 0 else 0.0

    return {
        "arrived": arrived,
        "admitted": admitted,
        "rejected_tok": rejected_tok,
        "rejected_conc": rejected_conc,
        "reject_pct": round((rejected_tok + rejected_conc) / arrived * 100.0, 1) if arrived else 0.0,
        "achieved_otpm": round(achieved_otpm, 0),
        "quota_util_pct": round(achieved_otpm / otpm_limit * 100.0, 1),
        "avg_reserved_tok": round(avg_res, 0),
        "avg_reserved_pct_bucket": round(avg_res / bucket_cap * 100.0, 1),
        "avg_phantom_tok": round(avg_over, 0),
        "avg_phantom_pct_bucket": round(avg_over / bucket_cap * 100.0, 1),
        "avg_under_tok": round(avg_under, 0),
        "avg_in_flight": round(avg_conc, 1),
        "max_in_flight": max_in_flight,
        "max_overshoot_tok": round(max_overshoot_tok, 0),
        "max_overshoot_pct": round(max_overshoot_tok / bucket_cap * 100.0, 1),
        "peak_60s_otpm": peak_60s_out,
        "peak_60s_vs_limit_pct": round(peak_60s_out / otpm_limit * 100.0, 1),
    }


def two_phase_token_bucket_sim() -> Dict[str, object]:
    """对比四种 Token 限流机制在高并发流式负载下的额度占用、误拒率、有效吞吐与透支上界。

    租户输出配额：OTPM = 120,000 tok/min（补充速率 2,000 tok/s），
    桶容 B = 60,000 tok（30 秒突发容量）。
    仿真时长 360 s（前 60 s 预热，后 300 s 稳态统计）。
    额定满载 lam = 4.5 req/s（期望需求 ~120,285 tok/min），
    2x 突发过载 lam = 9.0 req/s（240,570 tok/min）。
    """
    otpm_limit = 120_000.0
    bucket_cap = 60_000.0
    pred_p80 = 700.0

    # 1. 解析闭式公式（利特尔定律 + 长度偏置检查悖论）
    lam_nom = 4.0
    # 混合均匀分布 E[L] 与 E[L^2]：U[a,b] 的 E[L]=(a+b)/2, E[L^2]=(a^2+ab+b^2)/3
    segs = [(0.65, 120, 320), (0.25, 350, 750), (0.10, 900, 2400)]
    mean_out = sum(p * (a + b) / 2.0 for p, a, b in segs)
    mean_out_sq = sum(p * (a * a + a * b + b * b) / 3.0 for p, a, b in segs)
    mean_dur = 0.40 + mean_out / 50.0
    # E[T * L] = 0.40 * E[L] + E[L^2] / 50
    mean_tl = 0.40 * mean_out + mean_out_sq / 50.0
    inflight_nom = lam_nom * mean_dur
    res_max_nom = inflight_nom * 4096.0
    # 在途所有请求的真实总输出之和 = lam * E[T * L]
    inflight_actual_sum = lam_nom * mean_tl
    phantom_max_nom = res_max_nom - inflight_actual_sum
    res_pred_nom = inflight_nom * pred_p80

    # 2. 离散事件仿真：360 s（60 s 预热 + 300 s 稳态）
    # 额定高载 lam = 4.2 req/s（期望需求 ~4.2 * 445.5 * 60 = 112,266 tok/min，占配额 93.6%）
    reqs_rated = _generate_stream_workload(4.2, 360.0, seed=42)
    reqs_burst = _generate_stream_workload(9.0, 360.0, seed=42)

    outs = sorted(r.actual_out for r in reqs_rated)
    n = len(outs)
    sample_stats = {
        "count": n,
        "mean_out": round(sum(outs) / n, 1),
        "p50_out": outs[int(0.50 * n)],
        "p80_out": outs[int(0.80 * n)],
        "p90_out": outs[int(0.90 * n)],
        "p95_out": outs[int(0.95 * n)],
    }

    rated_results = {}
    burst_results = {}
    configs = [
        ("post_response", "事后计费 (Post-Response)", 0.0, None),
        ("reserve_max", "按 max_tokens=4096 预扣+退还", 4096.0, None),
        ("reserve_pred", "按预测 700 tok 预扣+结算", pred_p80, None),
        ("dual_gate", "双门禁 (预测 700 + 并发上限 40)", pred_p80, 40),
    ]
    for mode, label, p_res, c_cap in configs:
        rated_results[mode] = {
            "label": label,
            **_sim_token_bucket(reqs_rated, otpm_limit, bucket_cap, mode, p_res, c_cap),
        }
        burst_results[mode] = {
            "label": label,
            **_sim_token_bucket(reqs_burst, otpm_limit, bucket_cap, mode, p_res, c_cap),
        }

    # 3. 扫桶容 B = 30k / 60k / 120k（lam = 4.5 req/s）
    bucket_sweep = []
    for bcap in (30_000.0, 60_000.0, 120_000.0):
        rm = _sim_token_bucket(reqs_rated, otpm_limit, bcap, "reserve_max", 4096.0)
        rp = _sim_token_bucket(reqs_rated, otpm_limit, bcap, "reserve_pred", pred_p80)
        pr_burst = _sim_token_bucket(reqs_burst, otpm_limit, bcap, "post_response", 0.0)
        loss_pct = round((rp["achieved_otpm"] - rm["achieved_otpm"]) / rp["achieved_otpm"] * 100.0, 1)
        bucket_sweep.append({
            "bucket_cap": int(bcap),
            "window_s": int(bcap / (otpm_limit / 60.0)),
            "reserve_max_otpm": int(rm["achieved_otpm"]),
            "reserve_max_util_pct": rm["quota_util_pct"],
            "reserve_max_reject_pct": rm["reject_pct"],
            "reserve_pred_otpm": int(rp["achieved_otpm"]),
            "reserve_pred_util_pct": rp["quota_util_pct"],
            "reserve_pred_reject_pct": rp["reject_pct"],
            "post_burst_overshoot_tok": int(pr_burst["max_overshoot_tok"]),
            "max_vs_pred_loss_pct": loss_pct,
        })

    return {
        "params": {
            "otpm_limit": int(otpm_limit),
            "refill_tps": int(otpm_limit / 60.0),
            "bucket_cap": int(bucket_cap),
            "pred_reserve": int(pred_p80),
            "client_max_tokens": 4096,
        },
        "analytic_little": {
            "lam_rps": lam_nom,
            "mean_out": round(mean_out, 1),
            "mean_dur_s": round(mean_dur, 2),
            "in_flight": round(inflight_nom, 2),
            "in_flight_mean_out": round(mean_tl / mean_dur, 1),
            "reserve_max_locked_tok": int(round(res_max_nom)),
            "reserve_max_phantom_tok": int(round(phantom_max_nom)),
            "reserve_max_phantom_share_pct": round(phantom_max_nom / res_max_nom * 100.0, 1),
            "reserve_max_ratio_vs_actual": round(4096.0 / mean_out, 2),
            "reserve_pred_locked_tok": int(round(res_pred_nom)),
        },
        "sample_stats": sample_stats,
        "rated_4_5_rps": rated_results,
        "burst_9_0_rps": burst_results,
        "bucket_sweep": bucket_sweep,
    }


# ---------------------------------------------------------------------------
# 算例 4：流式多维 SLO 联合不良率上界与 MWMBR 烧毁率表
# ---------------------------------------------------------------------------
def streaming_slo_error_budget() -> Dict[str, object]:
    """计算四维流式 SLI 联合不良率的 Fréchet/Boole 界、独立联合率及 MWMBR 告警阈值。

    四项子不良事件（任一越界即计为不良请求）：
      B1: Stream Abort（5xx 或中途异常断流）
      B2: TTFT > 1.5 s
      B3: TPOT > 50 ms 或 ITL P99 > 150 ms
      B4: 无效截断 / 空响应（如格式损坏或零 Token）
    Fréchet / Boole 界：
      max_i(p_i) <= P(U B_i) <= min(1, sum_i p_i)
    独立联合率：
      P_ind = 1 - prod_i (1 - p_i)
    """
    # 场景 A：常见误区——4 项各设 0.40% 容忍度，试图守住 99.0% 联合 Goodput SLO
    naive_sub = {"stream_abort": 0.004, "ttft_breach": 0.004, "itl_breach": 0.004, "empty_trunc": 0.004}
    naive_boole = sum(naive_sub.values())
    naive_ind = 1.0 - math.prod(1.0 - p for p in naive_sub.values())
    naive_lower = max(naive_sub.values())
    slo_target = 0.990
    budget = 1.0 - slo_target  # 0.010

    # 场景 B：预算拆分后的稳健分配（Boole 上界严格 <= 1.00%）
    alloc_sub = {"stream_abort": 0.0010, "ttft_breach": 0.0040, "itl_breach": 0.0040, "empty_trunc": 0.0010}
    alloc_boole = sum(alloc_sub.values())
    alloc_ind = 1.0 - math.prod(1.0 - p for p in alloc_sub.values())
    alloc_lower = max(alloc_sub.values())

    # 场景 C：不同正相关程度下的实际联合不良率（以 alloc_sub 为边际，按最大重叠加权插值示意）
    # 当 TTFT 越界与 ITL 越界在过载时强共现（重叠系数 rho_ov = 0.70）：
    # P(B2 U B3) = 0.004 + 0.004 - 0.70 * 0.004 = 0.0052
    # 加上独立/互斥的 B1, B4 (0.002) -> 约 0.0072 (0.72%)
    corr_overlap_70 = 0.0010 + 0.0010 + (0.0040 + 0.0040 - 0.70 * 0.0040)

    # Google SRE Workbook 第 5 章 MWMBR 告警档位（30 天 = 720 小时窗口）
    tiers = [
        ("严重快烧 (Page)", 14.4, "1 h", "5 m", 1.0, 2.0),
        ("中速快烧 (Page)", 6.0, "6 h", "30 m", 6.0, 5.0),
        ("次缓消耗 (Ticket)", 3.0, "24 h", "2 h", 24.0, 10.0),
        ("慢速侵蚀 (Ticket)", 1.0, "3 d", "6 h", 72.0, 10.0),
    ]
    mwmbr_rows = []
    for name, br, lw, sw, lw_h, pct_b in tiers:
        exhaust_h = 720.0 / br
        mwmbr_rows.append({
            "tier": name,
            "burn_rate": br,
            "long_win": lw,
            "short_win": sw,
            "budget_consumed_pct": round(br * lw_h / 720.0 * 100.0, 1),
            "exhaust_hours": round(exhaust_h, 1),
            "thresh_99_0_pct": round(br * 0.010 * 100.0, 2),
            "thresh_99_5_pct": round(br * 0.005 * 100.0, 2),
            "thresh_99_9_pct": round(br * 0.001 * 100.0, 3),
        })

    # Chunk 级 vs 请求级 Stream Abort 统计偏差
    # 1,000 条 500-token 流式请求中，50 条在生成到第 400 token 时中途断连
    total_reqs = 1000
    aborted_reqs = 50
    toks_per_ok = 500
    toks_before_abort = 400
    req_abort_rate = aborted_reqs / total_reqs  # 5.0%
    total_chunks = (total_reqs - aborted_reqs) * toks_per_ok + aborted_reqs * (toks_before_abort + 1)
    failed_chunks = aborted_reqs  # 每条断流仅记 1 个错误帧
    chunk_err_rate = failed_chunks / total_chunks  # ~0.0101%

    return {
        "slo_target_pct": round(slo_target * 100.0, 1),
        "budget_pct": round(budget * 100.0, 2),
        "naive": {
            "sub": {k: round(v * 100, 2) for k, v in naive_sub.items()},
            "lower_pct": round(naive_lower * 100, 3),
            "ind_pct": round(naive_ind * 100, 3),
            "boole_pct": round(naive_boole * 100, 3),
            "burn_rate_boole": round(naive_boole / budget, 2),
            "exhaust_days_boole": round(30.0 / (naive_boole / budget), 1),
        },
        "allocated": {
            "sub": {k: round(v * 100, 2) for k, v in alloc_sub.items()},
            "lower_pct": round(alloc_lower * 100, 3),
            "corr_70_pct": round(corr_overlap_70 * 100, 3),
            "ind_pct": round(alloc_ind * 100, 3),
            "boole_pct": round(alloc_boole * 100, 3),
        },
        "mwmbr": mwmbr_rows,
        "chunk_vs_req_aliasing": {
            "total_reqs": total_reqs,
            "aborted_reqs": aborted_reqs,
            "req_abort_rate_pct": round(req_abort_rate * 100.0, 2),
            "chunk_err_rate_pct": round(chunk_err_rate * 100.0, 4),
            "undercount_factor": round(req_abort_rate / chunk_err_rate, 1),
        },
    }


def main() -> None:
    print("=== 算例 1：整请求 E2EL 掩盖流式体验与人类阅读速度对照 ===")
    r1 = compare_e2e_aliasing()
    print(f"人类阅读基准（Brysbaert 2019）：非虚构 {r1['reading']['nonfic_wpm']:.0f} wpm -> "
          f"{r1['reading']['nonfic_tps']} tok/s (TPOT {r1['reading']['nonfic_tpot_ms']} ms); "
          f"虚构 {r1['reading']['fic_wpm']:.0f} wpm -> "
          f"{r1['reading']['fic_tps']} tok/s (TPOT {r1['reading']['fic_tpot_ms']} ms)")
    for row in r1["rows"]:
        print(f"  {row['id']} ({row['label']}): TTFT={row['ttft_s']:.2f}s, L_out={row['l_out']}, "
              f"TPOT={row['tpot_ms']:.1f}ms ({row['tok_per_s']} tok/s), ITL_P99={row['itl_p99_ms']:.0f}ms, "
              f"E2EL={row['e2el_s']:.2f}s | 旧E2EL<=15s:{row['legacy_pass']} | 流式Goodput:{row['stream_pass']}")

    print("\n=== 算例 2：300 RPM 恒定限流下的混合流量 Prefill 算力与 KV 过载倍数 ===")
    r2 = rpm_overload_mixed_traffic()
    print("单请求对比（基准 = 短问答 512 in / 256 out）：")
    for k, s in r2["single_stats"].items():
        print(f"  {k:10s}: in={s['s_in']:6d}, out={s['l_out']:4d} | PF={s['pf_tflops_s']:8.2f} TFLOP ({s['pf_time_s']:5.3f}s, {s['pf_eq_short']:6.1f}x) | "
              f"KV_area={s['kv_area_gib_s']:7.2f} GiB·s ({s['kv_eq_short']:5.1f}x) | W_tok={s['weighted_tok']:7d} ({s['weighted_eq_short']:5.1f}x)")
    print("恒定 300 RPM（5.0 req/s）各混合场景：")
    for m in r2["mix_rows"]:
        print(f"  {m['label']:32s} | TPM={m['tpm']:9,d} ({m['tpm_mult']:5.2f}x) | WTPM={m['wtpm']:9,d} ({m['wtpm_mult']:5.2f}x) | "
              f"PF={m['pf_mult']:6.2f}x (算力需求 {m['pf_util_pct']:6.1f}%) | KV={m['avg_kv_gib']:6.1f} GiB ({m['kv_mult']:5.2f}x, 占池 {m['kv_util_pct']:5.1f}%)")

    print("\n=== 算例 3：双阶段 Token 桶（Pre-deduct + Reconcile）解析与仿真 ===")
    r3 = two_phase_token_bucket_sim()
    al = r3["analytic_little"]
    print(f"利特尔定律解析（lam={al['lam_rps']} req/s, 到达均值输出={al['mean_out']} tok, 在途长度偏置均值={al['in_flight_mean_out']} tok, 平均时长={al['mean_dur_s']} s, 在途={al['in_flight']} 条）：")
    print(f"  max_tokens=4096 预扣：在途锁死 {al['reserve_max_locked_tok']:,d} tok（虚占 {al['reserve_max_phantom_tok']:,d} tok，占锁死额度 {al['reserve_max_phantom_share_pct']}%，单条预扣为到达均值 {al['reserve_max_ratio_vs_actual']}x）")
    print(f"  预测 700 tok 预扣：   在途锁死 {al['reserve_pred_locked_tok']:,d} tok")
    st = r3["sample_stats"]
    print(f"仿真样本（n={st['count']}）：mean={st['mean_out']}, P50={st['p50_out']}, P80={st['p80_out']}, P90={st['p90_out']}, P95={st['p95_out']} tok")
    print("额定高载（lam=4.2 req/s, OTPM=120,000, 桶容=60,000, 300s 稳态）：")
    for k, v in r3["rated_4_5_rps"].items():
        print(f"  {v['label']:32s} | 实得OTPM={v['achieved_otpm']:8.0f} ({v['quota_util_pct']:5.1f}%) | "
              f"拒率={v['reject_pct']:4.1f}% (tok:{v['rejected_tok']}, conc:{v['rejected_conc']}) | "
              f"均锁桶={v['avg_reserved_pct_bucket']:5.1f}% (虚占={v['avg_phantom_pct_bucket']:5.1f}%) | "
              f"均在途={v['avg_in_flight']:4.1f} (峰{v['max_in_flight']:2d}) | 透支={v['max_overshoot_tok']:6.0f} ({v['max_overshoot_pct']:4.1f}%) | 60s峰={v['peak_60s_otpm']:7,d} ({v['peak_60s_vs_limit_pct']:5.1f}%)")
    print("2x 突发过载（lam=9.0 req/s, OTPM=120,000, 桶容=60,000, 300s 稳态）：")
    for k, v in r3["burst_9_0_rps"].items():
        print(f"  {v['label']:32s} | 实得OTPM={v['achieved_otpm']:8.0f} ({v['quota_util_pct']:5.1f}%) | "
              f"拒率={v['reject_pct']:4.1f}% (tok:{v['rejected_tok']}, conc:{v['rejected_conc']}) | "
              f"均在途={v['avg_in_flight']:4.1f} (峰{v['max_in_flight']:2d}) | 透支={v['max_overshoot_tok']:6.0f} ({v['max_overshoot_pct']:4.1f}%) | "
              f"60s峰={v['peak_60s_otpm']:7,d} ({v['peak_60s_vs_limit_pct']:5.1f}%)")
    print("不同桶容下 max_tokens=4096 预扣 vs 预测 700 预扣（lam=4.2 req/s）：")
    for s in r3["bucket_sweep"]:
        print(f"  桶容={s['bucket_cap']:7,d} ({s['window_s']:2d}s) | max预扣={s['reserve_max_otpm']:7,d} ({s['reserve_max_util_pct']:5.1f}%, 拒{s['reserve_max_reject_pct']:4.1f}%) | "
              f"预测预扣={s['reserve_pred_otpm']:7,d} ({s['reserve_pred_util_pct']:5.1f}%, 拒{s['reserve_pred_reject_pct']:4.1f}%) | "
              f"吞吐损失={s['max_vs_pred_loss_pct']:4.1f}% | 2x突发事后计费透支={s['post_burst_overshoot_tok']:,d}")

    print("\n=== 算例 4：流式多维 SLO 联合不良率上界与 MWMBR 烧毁率表 ===")
    r4 = streaming_slo_error_budget()
    nv = r4["naive"]
    al4 = r4["allocated"]
    print(f"误区（4 项各 0.40%，目标联合 99.0%）：下界={nv['lower_pct']}%, 独立联合={nv['ind_pct']}%, "
          f"Boole 上界={nv['boole_pct']}% -> 烧毁率={nv['burn_rate_boole']}x，{nv['exhaust_days_boole']} 天耗尽 30 天预算")
    print(f"稳健分配（0.10%/0.40%/0.40%/0.10%）：下界={al4['lower_pct']}%, 70%共现={al4['corr_70_pct']}%, "
          f"独立联合={al4['ind_pct']}%, Boole 上界={al4['boole_pct']}%")
    print("30 天 MWMBR 告警档位：")
    for row in r4["mwmbr"]:
        print(f"  {row['tier']:18s} | BR={row['burn_rate']:4.1f}x | 窗={row['long_win']:3s}/{row['short_win']:3s} | "
              f"耗预算={row['budget_consumed_pct']:4.1f}% | 耗尽={row['exhaust_hours']:5.1f}h | "
              f"99.0%阈={row['thresh_99_0_pct']:5.2f}% | 99.5%阈={row['thresh_99_5_pct']:5.2f}% | 99.9%阈={row['thresh_99_9_pct']:5.3f}%")
    ca = r4["chunk_vs_req_aliasing"]
    print(f"Chunk vs 请求口径偏差（{ca['aborted_reqs']}/{ca['total_reqs']} 条在第 400 token 断流）："
          f"请求断流率={ca['req_abort_rate_pct']}% vs Chunk 错误率={ca['chunk_err_rate_pct']}%（低估 {ca['undercount_factor']}x）")


if __name__ == "__main__":
    main()
