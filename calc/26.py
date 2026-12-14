#!/usr/bin/env python3
"""Reproducible incident-cost, physics, and game-day drill models for AI-26.

Covers the 8 classic LLM inference operations incident replays:
1. Case 1 (KV Cliff): llm-d + SGLang HiCache 16x/32x H200 L1 eviction cliff vs L2/L3 offloading.
2. Case 2 (Multi-Change Mode Regression): Anthropic Claude Code 47-day stacked changes & exposure.
3. Case 3 (Gradual Throughput/Hit-Rate Decay): SGLang #49550 prefix cache hit drop 97% -> 6%.
4. Case 4 (4x Coarse Pre-Reservation & Retry Storm, Illustrative): Gateway max_tokens lockup.
5. Case 5 (Heavy CPU/Regex Post-Processing): vLLM CVE-2025-48887 exponential ReDoS & KV lock.
6. Case 6 (Cluster Fragmentation, Illustrative): 64-node 512xH100 F_8=85.71% TP=8 stall.
7. Case 7 (Two-Hop PD Asymmetric Transfer): SGLang #15674 TP 2:1 Mooncake collision cascade.
8. Case 8 (Big-Bang Rollout Downtime): OpenAI 2026-09-03 routing outage vs 4-ring canary.

Also computes cross-case operational metrics:
- Per-minute & per-10-minute delay cost (USD, affected requests, 99.9% monthly error-budget burn);
- Ad-hoc triage (with false-hypothesis detour) vs Runbook fast-path MTTC/MTTR & savings;
- Five-factor drill difficulty rubric (Level L1-L4);
- Lightweight drill version vs Ultimate full-scale drill version (GPUs, duration, cost, fidelity, ROI).

Standard library only. All numbers cited in AI-26 prose and figures come from this script.
Run `python3 calc/26.py` for full tables or `python3 calc/26.py --selftest` for invariant checks.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

# Schematic H100/H200 cloud hourly reference pricing (aligned with AI-19/AI-23 conventions)
H100_USD_PER_GPU_HOUR = 3.50
H200_USD_PER_GPU_HOUR = 4.20
MONTHLY_999_ERROR_BUDGET_MIN = 43.2  # 30 days * 1440 min * 0.001


# ---------------------------------------------------------------------------
# 1. Per-Case Physics & Incident Dynamics Models
# ---------------------------------------------------------------------------
def model_case1_kv_cliff() -> dict[str, float]:
    """Case 1: llm-d + SGLang HiCache 16x/32x H200 L1 KV eviction cliff (Nov 2026)."""
    l1_tok_per_gpu = 261_000
    gpus_per_prefill_pod = 8
    l1_pod_tokens = l1_tok_per_gpu * gpus_per_prefill_pod  # 2,088,000 tokens
    repo_session_tokens = 80_000  # 70K-100K repo-scale agent session (20-30 fit L1)
    l1_max_sessions = l1_pod_tokens / repo_session_tokens

    # Published llm-d 16-GPU 1P1D concurrency-128 numbers
    l1_tps = 319.0
    l2_tps = 1_257.0
    l3_32gpu_tps = 1_903.0

    l1_ttft_s = 174.2
    l2_ttft_s = 20.1
    l3_32gpu_ttft_s = 3.43

    cold_before_ttft_s = 38.8
    cold_after_ttft_s = 16.8
    l3_failover_tokens = 1_080_000
    l3_failover_hit = 0.9994

    tps_gain_l2 = l2_tps / l1_tps
    ttft_reduction_l2 = 1.0 - (l2_ttft_s / l1_ttft_s)
    ttft_speedup_l3_vs_l2 = l2_ttft_s / l3_32gpu_ttft_s
    cold_reduction = 1.0 - (cold_after_ttft_s / cold_before_ttft_s)

    # Effective GPU waste while thrashing on 16x H200 ($4.20/GPU-h)
    fleet_usd_per_hour = 16 * H200_USD_PER_GPU_HOUR
    l1_usd_per_1m_out = (fleet_usd_per_hour / 3600.0) / l1_tps * 1_000_000
    l2_usd_per_1m_out = (fleet_usd_per_hour / 3600.0) / l2_tps * 1_000_000
    cost_inflation_l1_vs_l2 = l1_usd_per_1m_out / l2_usd_per_1m_out

    return {
        "l1_pod_tokens": float(l1_pod_tokens),
        "l1_max_sessions": l1_max_sessions,
        "tps_gain_l2": tps_gain_l2,
        "ttft_reduction_l2_pct": ttft_reduction_l2 * 100.0,
        "ttft_speedup_l3_vs_l2": ttft_speedup_l3_vs_l2,
        "cold_reduction_pct": cold_reduction * 100.0,
        "l3_failover_tokens": float(l3_failover_tokens),
        "l3_failover_hit_pct": l3_failover_hit * 100.0,
        "l1_usd_per_1m_out": l1_usd_per_1m_out,
        "l2_usd_per_1m_out": l2_usd_per_1m_out,
        "cost_inflation_l1_vs_l2": cost_inflation_l1_vs_l2,
    }


def model_case2_mode_regression() -> dict[str, float]:
    """Case 2: Anthropic Claude Code 3 stacked changes (Mar 4 - Apr 20, 2026)."""
    # Exact calendar durations from published April 23, 2026 postmortem
    c1_effort_days = 34.0  # Mar 4 -> Apr 7
    c2_cache_days = 15.0  # Mar 26 -> Apr 10
    c3_prompt_days = 4.0  # Apr 16 -> Apr 20
    total_span_days = 47.0  # Mar 4 -> Apr 20
    overlap_c1_c2_days = 12.0  # Mar 26 -> Apr 7

    # Schematic quota burn amplification when thinking cache clears every turn after 1h idle
    # Suppose 20-turn resumed session, base history 24,000 tok + 2,500 tok/turn
    # Cached read = 0.10x uncached input price; cache miss turns 100% into full uncached input
    turns = 20
    base_tok = 24_000
    delta_tok = 2_500
    total_input_tok = sum(base_tok + t * delta_tok for t in range(turns))
    # Normal: 90% prefix cached at 0.10x, 10% uncached at 1.0x
    eff_cost_normal = total_input_tok * (0.90 * 0.10 + 0.10 * 1.00)
    # Broken (re-cleared every turn): only 15% static system prompt cached, 85% uncached
    eff_cost_broken = total_input_tok * (0.15 * 0.10 + 0.85 * 1.00)
    quota_burn_mult = eff_cost_broken / eff_cost_normal

    return {
        "c1_effort_days": c1_effort_days,
        "c2_cache_days": c2_cache_days,
        "c3_prompt_days": c3_prompt_days,
        "total_span_days": total_span_days,
        "overlap_c1_c2_days": overlap_c1_c2_days,
        "total_input_tok_20turns": float(total_input_tok),
        "quota_burn_mult": quota_burn_mult,
    }


def model_case3_prefix_collapse() -> dict[str, float]:
    """Case 3: SGLang #49550 /v1/responses late system message prefix collapse (Nov 2026)."""
    # Exact production measurements from SGLang issue #49550
    prompt_tok = 75_000.0
    hit_rate_healthy = 0.97
    hit_rate_broken = 0.06
    uncached_healthy = 960.0
    uncached_broken = 68_903.0

    prefill_amp = uncached_broken / uncached_healthy

    # Schematic 8xH100 prefill throughput ~40,000 tok/s for DeepSeek-V4-Flash class MoE
    prefill_rate_tok_s = 40_000.0
    ttft_healthy_s = uncached_healthy / prefill_rate_tok_s
    ttft_broken_s = uncached_broken / prefill_rate_tok_s
    # Under 10 concurrent agent turns arriving in a burst window
    burst_conc = 10
    queue_ttft_healthy_s = ttft_healthy_s * burst_conc
    queue_ttft_broken_s = ttft_broken_s * burst_conc

    # Also compute capacity drop: max turns/s saturating prefill pool
    max_turns_s_healthy = prefill_rate_tok_s / uncached_healthy
    max_turns_s_broken = prefill_rate_tok_s / uncached_broken

    return {
        "prompt_tok": prompt_tok,
        "hit_rate_healthy_pct": hit_rate_healthy * 100.0,
        "hit_rate_broken_pct": hit_rate_broken * 100.0,
        "uncached_healthy": uncached_healthy,
        "uncached_broken": uncached_broken,
        "prefill_amp": prefill_amp,
        "ttft_healthy_s": ttft_healthy_s,
        "ttft_broken_s": ttft_broken_s,
        "queue_ttft_healthy_s": queue_ttft_healthy_s,
        "queue_ttft_broken_s": queue_ttft_broken_s,
        "max_turns_s_healthy": max_turns_s_healthy,
        "max_turns_s_broken": max_turns_s_broken,
    }


def model_case4_coarse_prereserve() -> dict[str, float]:
    """Case 4 (Illustrative): 4x coarse max_tokens pre-reservation & streaming retry storm."""
    # Cluster: 32x H100 (4 replicas x TP=8), steady output capacity 12,000 tok/s -> 720,000 tok/min
    replicas = 4
    gpus_total = 32
    steady_out_tps = 12_000.0
    tpm_bucket = steady_out_tps * 60.0  # 720,000 output tokens/min

    req_per_min = 1_200.0  # 20 req/s
    actual_mean_out = 380.0
    sdk_default_max_tok = 1_536.0
    p75_dynamic_reserve = 520.0

    over_reserve_ratio = sdk_default_max_tok / actual_mean_out  # 4.042x
    actual_tpm_demand = req_per_min * actual_mean_out  # 456,000 tok/min
    actual_util_pct = actual_tpm_demand / tpm_bucket * 100.0  # 63.33%

    coarse_reserved_tpm = req_per_min * sdk_default_max_tok  # 1,843,200 tok/min
    coarse_demand_ratio = coarse_reserved_tpm / tpm_bucket  # 2.56x bucket
    dead_air_frac = (sdk_default_max_tok - actual_mean_out) / sdk_default_max_tok  # 75.26%

    # Requests admitted under coarse bucket vs rejected with 429
    admitted_rpm_coarse = tpm_bucket / sdk_default_max_tok  # 468.75 req/min
    reject_rate_coarse = 1.0 - (admitted_rpm_coarse / req_per_min)  # 60.94%
    real_goodput_util_under_coarse = (admitted_rpm_coarse * actual_mean_out) / tpm_bucket

    # Client retries up to 2x on 429 without jitter -> average 1.97 extra attempts on rejected traffic
    retry_attempts_per_reject = 2.0
    total_ingress_rpm_storm = req_per_min * (1.0 + reject_rate_coarse * retry_attempts_per_reject)
    ingress_amp = total_ingress_rpm_storm / req_per_min  # 2.22x (up to 2.4x under bursts)

    # After fix: P75 dynamic pre-reservation (520 tok) + streaming release every 64 tok
    dynamic_reserved_tpm = req_per_min * p75_dynamic_reserve  # 624,000 tok/min <= 720,000
    dynamic_dead_air_frac = (p75_dynamic_reserve - actual_mean_out) / p75_dynamic_reserve
    dynamic_reject_rate = max(0.0, 1.0 - tpm_bucket / dynamic_reserved_tpm)

    return {
        "replicas": float(replicas),
        "gpus_total": float(gpus_total),
        "tpm_bucket": tpm_bucket,
        "actual_tpm_demand": actual_tpm_demand,
        "actual_util_pct": actual_util_pct,
        "over_reserve_ratio": over_reserve_ratio,
        "coarse_reserved_tpm": coarse_reserved_tpm,
        "coarse_demand_ratio": coarse_demand_ratio,
        "dead_air_pct": dead_air_frac * 100.0,
        "admitted_rpm_coarse": admitted_rpm_coarse,
        "reject_rate_coarse_pct": reject_rate_coarse * 100.0,
        "real_goodput_util_pct": real_goodput_util_under_coarse * 100.0,
        "total_ingress_rpm_storm": total_ingress_rpm_storm,
        "ingress_amp": ingress_amp,
        "dynamic_reserved_tpm": dynamic_reserved_tpm,
        "dynamic_dead_air_pct": dynamic_dead_air_frac * 100.0,
        "dynamic_reject_rate_pct": dynamic_reject_rate * 100.0,
    }


def model_case5_redos_cpu() -> dict[str, object]:
    """Case 5: vLLM GHSA-w6q7-j642-7c25 / CVE-2025-48887 ReDoS in pythonic_tool_parser.py."""
    # Exact published PoC measurements from GHSA-w6q7-j642-7c25
    poc_points = [
        (22, 0.0000),
        (38, 0.0010),
        (54, 0.0250),
        (70, 0.5185),
        (86, 13.2703),
        (102, 319.0717),
    ]
    step_ratios = [
        poc_points[i][1] / poc_points[i - 1][1]
        for i in range(2, len(poc_points))
    ]
    geo_mean_ratio_per_16 = math.prod(step_ratios) ** (1.0 / len(step_ratios))
    doubling_chars = 16.0 / math.log2(geo_mean_ratio_per_16)

    # Impact on an 8xH100 replica when a single 102-char malformed payload freezes asyncio loop
    replica_gpus = 8
    stall_seconds = poc_points[-1][1]
    replica_usd_per_hour = replica_gpus * H100_USD_PER_GPU_HOUR
    direct_idle_gpu_usd_per_hit = replica_usd_per_hour * (stall_seconds / 3600.0)
    # Normal replica throughput 3,000 tok/s -> tokens lost during single 319.07 s freeze
    lost_tokens_per_hit = 3_000.0 * stall_seconds

    return {
        "poc_points": poc_points,
        "step_ratios": step_ratios,
        "geo_mean_ratio_per_16": geo_mean_ratio_per_16,
        "doubling_chars": doubling_chars,
        "stall_seconds": stall_seconds,
        "direct_idle_gpu_usd_per_hit": direct_idle_gpu_usd_per_hit,
        "lost_tokens_per_hit": lost_tokens_per_hit,
    }


def model_case6_cluster_fragmentation() -> dict[str, float]:
    """Case 6 (Illustrative): 64-node 512xH100 inference cluster fragmentation F_8=85.71%."""
    # Node distribution: (node_count, used_gpus_per_node, free_gpus_per_node)
    before_dist = [
        (25, 8, 0),  # 25 full TP=8 nodes
        (32, 7, 1),  # 32 nodes each leaving 1 stranded GPU
        (4, 6, 2),   # 4 nodes each leaving 2 stranded GPUs
        (2, 4, 4),   # 2 nodes each leaving 4 stranded GPUs
        (1, 0, 8),   # 1 clean empty 8-GPU node
    ]
    total_nodes = sum(n for n, _, _ in before_dist)
    total_gpus = total_nodes * 8
    used_gpus = sum(n * u for n, u, _ in before_dist)
    free_gpus = sum(n * f for n, _, f in before_dist)
    alloc_rate_pct = used_gpus / total_gpus * 100.0

    theoretical_tp8_slots = free_gpus // 8
    usable_tp8_before = sum(n * (f // 8) for n, _, f in before_dist)
    stranded_gpus_before = sum(n * (f % 8) for n, _, f in before_dist)
    f8_before_pct = stranded_gpus_before / free_gpus * 100.0

    # After switching to MostAllocated + separating small-model pool + compacting 6 nodes
    # Same 456 used GPUs, 56 free GPUs packed into 6 full 8-GPU nodes + 1 node with 8/8?
    # Keep 1 residual partial node (4 nodes x 2 free = 8 stranded) to stay realistic:
    # 54 full nodes (432 used) + 3 nodes x 6 used (18 used, 6 free) + 1 node x 6 used (6 used, 2 free)
    # + 6 empty nodes (0 used, 48 free) -> used = 432+18+6 = 456, free = 6+2+48 = 56, nodes = 64
    after_dist = [
        (54, 8, 0),
        (4, 6, 2),
        (6, 0, 8),
    ]
    assert sum(n for n, _, _ in after_dist) == total_nodes
    assert sum(n * u for n, u, _ in after_dist) == used_gpus
    assert sum(n * f for n, _, f in after_dist) == free_gpus

    usable_tp8_after = sum(n * (f // 8) for n, _, f in after_dist)
    stranded_gpus_after = sum(n * (f % 8) for n, _, f in after_dist)
    f8_after_pct = stranded_gpus_after / free_gpus * 100.0

    monthly_hours = 720.0
    stranded_usd_month_before = stranded_gpus_before * H100_USD_PER_GPU_HOUR * monthly_hours
    stranded_usd_month_after = stranded_gpus_after * H100_USD_PER_GPU_HOUR * monthly_hours
    monthly_savings_usd = stranded_usd_month_before - stranded_usd_month_after

    return {
        "total_nodes": float(total_nodes),
        "total_gpus": float(total_gpus),
        "used_gpus": float(used_gpus),
        "free_gpus": float(free_gpus),
        "alloc_rate_pct": alloc_rate_pct,
        "theoretical_tp8_slots": float(theoretical_tp8_slots),
        "usable_tp8_before": float(usable_tp8_before),
        "stranded_gpus_before": float(stranded_gpus_before),
        "f8_before_pct": f8_before_pct,
        "usable_tp8_after": float(usable_tp8_after),
        "stranded_gpus_after": float(stranded_gpus_after),
        "f8_after_pct": f8_after_pct,
        "stranded_usd_month_before": stranded_usd_month_before,
        "stranded_usd_month_after": stranded_usd_month_after,
        "monthly_savings_usd": monthly_savings_usd,
    }


def model_case7_pd_asymmetric_tp() -> dict[str, float]:
    """Case 7: SGLang #15674 PD disaggregation asymmetric TP 2:1 Mooncake collision (Dec 2025)."""
    # Non-MLA Qwen3-32B: Prefill TP=2 -> Decode TP=1 vs symmetric TP=2 -> TP=2
    concurrency = 128
    prefill_tp = 2
    decode_tp = 1
    fan_in = prefill_tp // decode_tp  # 2x
    concurrent_conns_sym = concurrency  # 128
    concurrent_conns_asym = concurrency * fan_in  # 256

    # Aggressive session blacklisting threshold = 1 (conn.py:776-784)
    # Probability at least 1 connection collides and trips session blacklist in a single wave
    p_fail_low = 0.005
    p_fail_high = 0.010
    p_trip_wave_low = 1.0 - (1.0 - p_fail_low) ** concurrent_conns_asym
    p_trip_wave_high = 1.0 - (1.0 - p_fail_high) ** concurrent_conns_asym
    # Contrast with circuit breaker threshold = 5 over same 256 connections at p_fail = 0.01
    # Binomial tail P(X >= 5)
    lam = concurrent_conns_asym * p_fail_high  # 2.56
    p_trip_thresh5 = 1.0 - sum(
        math.comb(concurrent_conns_asym, k)
        * (p_fail_high**k)
        * ((1.0 - p_fail_high) ** (concurrent_conns_asym - k))
        for k in range(5)
    )

    return {
        "concurrency": float(concurrency),
        "fan_in": float(fan_in),
        "concurrent_conns_sym": float(concurrent_conns_sym),
        "concurrent_conns_asym": float(concurrent_conns_asym),
        "ttft_multiplier_low_qps": 2.0,
        "p_trip_wave_low_pct": p_trip_wave_low * 100.0,
        "p_trip_wave_high_pct": p_trip_wave_high * 100.0,
        "p_trip_thresh5_pct": p_trip_thresh5 * 100.0,
        "expected_collisions_per_wave": lam,
    }


def model_case8_bigbang_routing() -> dict[str, float]:
    """Case 8: OpenAI 2026-09-03 routing config big-bang push & recovery herd."""
    # Exact published timeline (Sep 3, 2026 PDT):
    # 07:43 investigating -> 08:17 mitigation applied (34 min) -> 08:20 broad mitigated (37 min)
    # -> 09:55 fully resolved (132 min total; 95 min returning-traffic tail)
    mitigation_apply_min = 34.0
    broad_mitigated_min = 37.0
    total_resolved_min = 132.0
    tail_herd_min = total_resolved_min - broad_mitigated_min  # 95 min
    affected_components = 17.0  # 13 ChatGPT + 4 Codex listed on status page

    # Fleet-equivalent downtime minutes:
    # Big-bang (100% instant): 100% * 37 min + 25% avg residual impact * 95 min = 60.75 fleet-min
    bigbang_fleet_min = 1.00 * broad_mitigated_min + 0.25 * tail_herd_min
    # 4-ring progressive rollout (Ring 0 = 1% traffic, auto-rollback on 404/5xx > 1% in 2 min)
    canary_frac = 0.01
    canary_detect_rollback_min = 2.0
    canary_fleet_min = canary_frac * canary_detect_rollback_min
    blast_reduction_factor = bigbang_fleet_min / canary_fleet_min

    return {
        "mitigation_apply_min": mitigation_apply_min,
        "broad_mitigated_min": broad_mitigated_min,
        "total_resolved_min": total_resolved_min,
        "tail_herd_min": tail_herd_min,
        "affected_components": affected_components,
        "bigbang_fleet_min": bigbang_fleet_min,
        "canary_fleet_min": canary_fleet_min,
        "blast_reduction_factor": blast_reduction_factor,
    }


# ---------------------------------------------------------------------------
# 2. Cross-Case Delay Cost, Drill Difficulty, and Lightweight vs Ultimate Model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CaseOpsProfile:
    case_id: str
    short_name: str
    tag: str
    # Schematic per-minute active-incident burn rate (GPU waste + Goodput/SLA loss)
    burn_usd_per_min: float
    bad_req_per_min: float
    eb_weight: float  # fraction of SLO availability impacted (0.0-1.0)
    # Ad-hoc triage without Runbook (minutes): MTTD + False-Hypothesis Detour + MTTC
    mttd_adhoc_min: float
    detour_min: float
    mttc_adhoc_min: float
    # Runbook fast-path triage (minutes): MTTD + MTTC
    mttd_rb_min: float
    mttc_rb_min: float
    # 5-factor drill difficulty (1-5 scale each)
    # (hw_scale, blast_risk, injection_complexity, signal_stealth, rollback_latency)
    diff_factors: tuple[int, int, int, int, int]
    # Lightweight drill version (gpus, duration_min, fidelity_pct, roles)
    light_gpus: int
    light_min: float
    light_fidelity_pct: int
    light_roles: int
    # Ultimate full-scale drill version (gpus, duration_min, fidelity_pct, roles)
    ult_gpus: int
    ult_min: float
    ult_fidelity_pct: int
    ult_roles: int


CASE_PROFILES: list[CaseOpsProfile] = [
    CaseOpsProfile(
        case_id="C1",
        short_name="KV 拐点 (L1 驱逐)",
        tag="厂商公告",
        burn_usd_per_min=85.0,
        bad_req_per_min=420.0,
        eb_weight=0.75,
        mttd_adhoc_min=8.0,
        detour_min=24.0,
        mttc_adhoc_min=16.0,
        mttd_rb_min=2.0,
        mttc_rb_min=6.0,
        diff_factors=(3, 3, 3, 2, 2),  # 2.6 -> L2
        light_gpus=2,
        light_min=30.0,
        light_fidelity_pct=82,
        light_roles=2,
        ult_gpus=16,
        ult_min=120.0,
        ult_fidelity_pct=98,
        ult_roles=4,
    ),
    CaseOpsProfile(
        case_id="C2",
        short_name="多次 Mode 回归",
        tag="公开事故",
        burn_usd_per_min=140.0,
        bad_req_per_min=950.0,
        eb_weight=0.35,
        mttd_adhoc_min=90.0,
        detour_min=120.0,
        mttc_adhoc_min=30.0,
        mttd_rb_min=15.0,
        mttc_rb_min=15.0,
        diff_factors=(2, 2, 3, 5, 2),  # 2.8 -> L2
        light_gpus=0,  # API/shadow eval replay without dedicated cluster
        light_min=40.0,
        light_fidelity_pct=85,
        light_roles=2,
        ult_gpus=8,
        ult_min=180.0,
        ult_fidelity_pct=96,
        ult_roles=4,
    ),
    CaseOpsProfile(
        case_id="C3",
        short_name="前缀塌缩 (命中下滑)",
        tag="公开事件·审计报告",
        burn_usd_per_min=115.0,
        bad_req_per_min=600.0,
        eb_weight=0.50,
        mttd_adhoc_min=25.0,
        detour_min=35.0,
        mttc_adhoc_min=20.0,
        mttd_rb_min=4.0,
        mttc_rb_min=8.0,
        diff_factors=(2, 2, 2, 4, 1),  # 2.2 -> L1
        light_gpus=1,
        light_min=25.0,
        light_fidelity_pct=90,
        light_roles=1,
        ult_gpus=8,
        ult_min=90.0,
        ult_fidelity_pct=98,
        ult_roles=3,
    ),
    CaseOpsProfile(
        case_id="C4",
        short_name="4× 粗预扣与重试",
        tag="示意",
        burn_usd_per_min=95.0,
        bad_req_per_min=731.0,  # 1200 * 60.94%
        eb_weight=0.61,
        mttd_adhoc_min=6.0,
        detour_min=28.0,
        mttc_adhoc_min=14.0,
        mttd_rb_min=2.0,
        mttc_rb_min=5.0,
        diff_factors=(1, 3, 2, 3, 1),  # 2.0 -> L1
        light_gpus=0,  # Gateway + mock streaming backend
        light_min=25.0,
        light_fidelity_pct=88,
        light_roles=2,
        ult_gpus=32,
        ult_min=120.0,
        ult_fidelity_pct=98,
        ult_roles=4,
    ),
    CaseOpsProfile(
        case_id="C5",
        short_name="后处理正则回溯",
        tag="厂商公告",
        burn_usd_per_min=70.0,
        bad_req_per_min=360.0,
        eb_weight=0.80,
        mttd_adhoc_min=5.0,
        detour_min=30.0,
        mttc_adhoc_min=15.0,
        mttd_rb_min=2.0,
        mttc_rb_min=6.0,
        diff_factors=(1, 2, 2, 4, 2),  # 2.2 -> L1
        light_gpus=1,
        light_min=20.0,
        light_fidelity_pct=95,
        light_roles=1,
        ult_gpus=8,
        ult_min=90.0,
        ult_fidelity_pct=99,
        ult_roles=3,
    ),
    CaseOpsProfile(
        case_id="C6",
        short_name="集群碎片 (F8 搁浅)",
        tag="示意",
        burn_usd_per_min=160.0,
        bad_req_per_min=540.0,
        eb_weight=0.45,
        mttd_adhoc_min=15.0,
        detour_min=45.0,
        mttc_adhoc_min=35.0,
        mttd_rb_min=3.0,
        mttc_rb_min=18.0,
        diff_factors=(4, 3, 3, 3, 4),  # 3.4 -> L3
        light_gpus=0,  # kwok / fake-node K8s scheduler simulator
        light_min=30.0,
        light_fidelity_pct=86,
        light_roles=2,
        ult_gpus=64,
        ult_min=180.0,
        ult_fidelity_pct=97,
        ult_roles=4,
    ),
    CaseOpsProfile(
        case_id="C7",
        short_name="非对称 TP 死锁 (PD 2:1)",
        tag="公开事件·审计报告",
        burn_usd_per_min=130.0,
        bad_req_per_min=880.0,
        eb_weight=0.90,
        mttd_adhoc_min=7.0,
        detour_min=32.0,
        mttc_adhoc_min=18.0,
        mttd_rb_min=2.0,
        mttc_rb_min=7.0,
        diff_factors=(4, 4, 4, 3, 3),  # 3.6 -> L3
        light_gpus=3,  # single-node TP=2 prefill + TP=1 decode
        light_min=35.0,
        light_fidelity_pct=92,
        light_roles=2,
        ult_gpus=16,
        ult_min=150.0,
        ult_fidelity_pct=99,
        ult_roles=4,
    ),
    CaseOpsProfile(
        case_id="C8",
        short_name="Bigbang 全局中断",
        tag="公开事故",
        burn_usd_per_min=420.0,
        bad_req_per_min=3_200.0,
        eb_weight=1.00,
        mttd_adhoc_min=12.0,
        detour_min=22.0,
        mttc_adhoc_min=28.0,
        mttd_rb_min=2.0,
        mttc_rb_min=6.0,
        diff_factors=(5, 5, 4, 2, 5),  # 4.2 -> L4
        light_gpus=0,  # staging ingress + synthetic traffic router drill
        light_min=45.0,
        light_fidelity_pct=80,
        light_roles=3,
        ult_gpus=32,
        ult_min=240.0,
        ult_fidelity_pct=95,
        ult_roles=5,
    ),
]


def difficulty_score(factors: tuple[int, int, int, int, int]) -> tuple[float, str]:
    """Compute weighted 5-factor difficulty score and L1-L4 grade."""
    weights = (0.20, 0.25, 0.20, 0.20, 0.15)
    score = sum(w * f for w, f in zip(weights, factors))
    if score < 2.40:
        level = "L1 入门沙箱"
    elif score < 3.10:
        level = "L2 单池灰度"
    elif score < 3.85:
        level = "L3 跨层联动"
    else:
        level = "L4 全栈红蓝"
    return score, level


def analyze_case_ops(p: CaseOpsProfile) -> dict[str, object]:
    """Compute delay cost, triage savings, difficulty level, and drill ROI for one case."""
    t_adhoc = p.mttd_adhoc_min + p.detour_min + p.mttc_adhoc_min
    t_rb = p.mttd_rb_min + p.mttc_rb_min
    saved_min = t_adhoc - t_rb
    time_reduction_pct = saved_min / t_adhoc * 100.0

    cost_10min_usd = p.burn_usd_per_min * 10.0
    eb_10min_pct = (10.0 * p.eb_weight / MONTHLY_999_ERROR_BUDGET_MIN) * 100.0

    adhoc_usd = t_adhoc * p.burn_usd_per_min
    rb_usd = t_rb * p.burn_usd_per_min
    saved_usd = adhoc_usd - rb_usd
    detour_usd = p.detour_min * p.burn_usd_per_min

    score, level = difficulty_score(p.diff_factors)

    # Drill compute + engineering time cost (schematic $80/eng-h + GPU $/h)
    eng_usd_per_hour = 80.0
    light_gpu_usd = p.light_gpus * H100_USD_PER_GPU_HOUR * (p.light_min / 60.0)
    light_eng_usd = p.light_roles * eng_usd_per_hour * (p.light_min / 60.0)
    light_total_usd = light_gpu_usd + light_eng_usd

    ult_gpu_usd = p.ult_gpus * H100_USD_PER_GPU_HOUR * (p.ult_min / 60.0)
    ult_eng_usd = p.ult_roles * eng_usd_per_hour * (p.ult_min / 60.0)
    ult_total_usd = ult_gpu_usd + ult_eng_usd

    # Annual drill program: 4x Lightweight (quarterly) + 1x Ultimate (annual)
    annual_drill_usd = 4.0 * light_total_usd + 1.0 * ult_total_usd
    roi_vs_1_incident = saved_usd / annual_drill_usd

    return {
        "case_id": p.case_id,
        "short_name": p.short_name,
        "tag": p.tag,
        "burn_usd_per_min": p.burn_usd_per_min,
        "cost_10min_usd": cost_10min_usd,
        "bad_req_10min": p.bad_req_per_min * 10.0,
        "eb_10min_pct": eb_10min_pct,
        "t_adhoc_min": t_adhoc,
        "detour_min": p.detour_min,
        "detour_usd": detour_usd,
        "t_rb_min": t_rb,
        "saved_min": saved_min,
        "time_reduction_pct": time_reduction_pct,
        "adhoc_usd": adhoc_usd,
        "rb_usd": rb_usd,
        "saved_usd": saved_usd,
        "diff_score": score,
        "diff_level": level,
        "light_gpus": p.light_gpus,
        "light_min": p.light_min,
        "light_total_usd": light_total_usd,
        "light_fidelity_pct": p.light_fidelity_pct,
        "ult_gpus": p.ult_gpus,
        "ult_min": p.ult_min,
        "ult_total_usd": ult_total_usd,
        "ult_fidelity_pct": p.ult_fidelity_pct,
        "annual_drill_usd": annual_drill_usd,
        "roi_vs_1_incident": roi_vs_1_incident,
    }


def summarize_all_cases() -> dict[str, float]:
    """Aggregate portfolio metrics across all 8 classic inference cases."""
    rows = [analyze_case_ops(p) for p in CASE_PROFILES]
    avg_adhoc = sum(float(r["t_adhoc_min"]) for r in rows) / len(rows)
    avg_rb = sum(float(r["t_rb_min"]) for r in rows) / len(rows)
    avg_reduction = sum(float(r["time_reduction_pct"]) for r in rows) / len(rows)
    total_saved_usd = sum(float(r["saved_usd"]) for r in rows)
    total_detour_usd = sum(float(r["detour_usd"]) for r in rows)
    total_light_usd = sum(float(r["light_total_usd"]) for r in rows)
    total_ult_usd = sum(float(r["ult_total_usd"]) for r in rows)
    total_annual_drill_usd = sum(float(r["annual_drill_usd"]) for r in rows)
    portfolio_roi = total_saved_usd / total_annual_drill_usd
    return {
        "avg_adhoc_min": avg_adhoc,
        "avg_rb_min": avg_rb,
        "avg_reduction_pct": avg_reduction,
        "total_saved_usd_8cases": total_saved_usd,
        "total_detour_usd_8cases": total_detour_usd,
        "total_light_usd_once": total_light_usd,
        "total_ult_usd_once": total_ult_usd,
        "total_annual_drill_usd": total_annual_drill_usd,
        "portfolio_roi": portfolio_roi,
    }


# ---------------------------------------------------------------------------
# 3. Selftest & Pretty Printing
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    """Verify all arithmetic invariants, bounds, and domain checks."""
    c1 = model_case1_kv_cliff()
    assert abs(c1["tps_gain_l2"] - 3.9404) < 0.01
    assert abs(c1["ttft_reduction_l2_pct"] - 88.46) < 0.1
    assert abs(c1["l1_pod_tokens"] - 2_088_000.0) < 1.0
    assert abs(c1["cold_reduction_pct"] - 56.70) < 0.1

    c2 = model_case2_mode_regression()
    assert c2["c1_effort_days"] == 34.0
    assert c2["c2_cache_days"] == 15.0
    assert c2["c3_prompt_days"] == 4.0
    assert c2["total_span_days"] == 47.0
    assert 4.0 < c2["quota_burn_mult"] < 5.0

    c3 = model_case3_prefix_collapse()
    assert abs(c3["prefill_amp"] - 71.774) < 0.01
    assert c3["queue_ttft_broken_s"] > 17.0

    c4 = model_case4_coarse_prereserve()
    assert abs(c4["over_reserve_ratio"] - 4.0421) < 0.01
    assert abs(c4["dead_air_pct"] - 75.26) < 0.05
    assert abs(c4["reject_rate_coarse_pct"] - 60.94) < 0.05
    assert c4["dynamic_reject_rate_pct"] == 0.0

    c5 = model_case5_redos_cpu()
    assert abs(float(c5["stall_seconds"]) - 319.0717) < 1e-4
    assert 20.0 < float(c5["geo_mean_ratio_per_16"]) < 26.0

    c6 = model_case6_cluster_fragmentation()
    assert c6["total_gpus"] == 512.0
    assert c6["used_gpus"] == 456.0
    assert abs(c6["alloc_rate_pct"] - 89.0625) < 1e-4
    assert abs(c6["f8_before_pct"] - 85.7143) < 0.01
    assert abs(c6["f8_after_pct"] - 14.2857) < 0.01
    assert abs(c6["monthly_savings_usd"] - 100_800.0) < 1.0

    c7 = model_case7_pd_asymmetric_tp()
    assert c7["concurrent_conns_asym"] == 256.0
    assert abs(c7["p_trip_wave_high_pct"] - 92.36) < 0.05
    assert c7["p_trip_thresh5_pct"] < 15.0

    c8 = model_case8_bigbang_routing()
    assert c8["broad_mitigated_min"] == 37.0
    assert c8["tail_herd_min"] == 95.0
    assert abs(c8["bigbang_fleet_min"] - 60.75) < 1e-4
    assert abs(c8["blast_reduction_factor"] - 3_037.5) < 0.1

    assert len(CASE_PROFILES) == 8
    tags = [p.tag for p in CASE_PROFILES]
    assert tags.count("公开事故") == 2
    assert tags.count("公开事件·审计报告") == 2
    assert tags.count("厂商公告") == 2
    assert tags.count("示意") == 2

    for p in CASE_PROFILES:
        r = analyze_case_ops(p)
        assert float(r["t_rb_min"]) < float(r["t_adhoc_min"])
        assert float(r["time_reduction_pct"]) > 65.0
        assert float(r["light_total_usd"]) < float(r["ult_total_usd"])
        assert float(r["roi_vs_1_incident"]) > 1.5

    agg = summarize_all_cases()
    assert agg["avg_reduction_pct"] > 80.0
    assert agg["portfolio_roi"] > 4.0
    print("AI-26 calc/26.py --selftest: ALL CHECKS PASSED (8 cases + cross-case models)")


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        run_selftest()
        return 0

    print("=== 1. Per-Case Physics & Quantified Dynamics ===")
    c1 = model_case1_kv_cliff()
    print(
        f"[C1 KV Cliff] L1 pod={c1['l1_pod_tokens']:,.0f} tok ({c1['l1_max_sessions']:.1f} sessions) | "
        f"L2 gain={c1['tps_gain_l2']:.2f}x, TTFT -{c1['ttft_reduction_l2_pct']:.1f}% | "
        f"L3/L2 TTFT={c1['ttft_speedup_l3_vs_l2']:.2f}x, cold -{c1['cold_reduction_pct']:.1f}% | "
        f"$/1M out: L1=${c1['l1_usd_per_1m_out']:.2f} vs L2=${c1['l2_usd_per_1m_out']:.2f} ({c1['cost_inflation_l1_vs_l2']:.2f}x)"
    )

    c2 = model_case2_mode_regression()
    print(
        f"[C2 Mode Reg] C1={c2['c1_effort_days']:.0f}d, C2={c2['c2_cache_days']:.0f}d, "
        f"C3={c2['c3_prompt_days']:.0f}d, span={c2['total_span_days']:.0f}d, "
        f"overlap(C1&C2)={c2['overlap_c1_c2_days']:.0f}d | "
        f"20-turn quota burn={c2['quota_burn_mult']:.2f}x ({c2['total_input_tok_20turns']:,.0f} in-tok)"
    )

    c3 = model_case3_prefix_collapse()
    print(
        f"[C3 Prefix Drop] hit {c3['hit_rate_healthy_pct']:.0f}%->{c3['hit_rate_broken_pct']:.0f}% | "
        f"uncached {c3['uncached_healthy']:.0f}->{c3['uncached_broken']:.0f} tok ({c3['prefill_amp']:.2f}x) | "
        f"10-conc queue TTFT: {c3['queue_ttft_healthy_s']:.2f}s -> {c3['queue_ttft_broken_s']:.2f}s"
    )

    c4 = model_case4_coarse_prereserve()
    print(
        f"[C4 4x Pre-Reserve] ratio={c4['over_reserve_ratio']:.2f}x, actual util={c4['actual_util_pct']:.2f}% | "
        f"dead-air={c4['dead_air_pct']:.2f}%, 429={c4['reject_rate_coarse_pct']:.2f}%, "
        f"goodput util={c4['real_goodput_util_pct']:.2f}%, retry amp={c4['ingress_amp']:.2f}x | "
        f"after fix: dead-air={c4['dynamic_dead_air_pct']:.2f}%, 429={c4['dynamic_reject_rate_pct']:.2f}%"
    )

    c5 = model_case5_redos_cpu()
    print(
        f"[C5 ReDoS] 102-char stall={c5['stall_seconds']:.4f}s | "
        f"geo growth/16ch={c5['geo_mean_ratio_per_16']:.2f}x (doubles every {c5['doubling_chars']:.2f} chars) | "
        f"1-hit idle GPU=${c5['direct_idle_gpu_usd_per_hit']:.2f}, lost={c5['lost_tokens_per_hit']:,.0f} tok"
    )

    c6 = model_case6_cluster_fragmentation()
    print(
        f"[C6 Fragmentation] {c6['used_gpus']:.0f}/{c6['total_gpus']:.0f} ({c6['alloc_rate_pct']:.2f}%) | "
        f"before: F8={c6['f8_before_pct']:.2f}%, usable TP8={c6['usable_tp8_before']:.0f}/{c6['theoretical_tp8_slots']:.0f}, "
        f"stranded=${c6['stranded_usd_month_before']:,.0f}/mo | "
        f"after: F8={c6['f8_after_pct']:.2f}%, usable TP8={c6['usable_tp8_after']:.0f}, "
        f"save=${c6['monthly_savings_usd']:,.0f}/mo"
    )

    c7 = model_case7_pd_asymmetric_tp()
    print(
        f"[C7 PD 2:1] conns {c7['concurrent_conns_sym']:.0f}->{c7['concurrent_conns_asym']:.0f} ({c7['fan_in']:.0f}x) | "
        f"trip prob/wave (thresh=1): p=0.5%->{c7['p_trip_wave_low_pct']:.2f}%, "
        f"p=1.0%->{c7['p_trip_wave_high_pct']:.2f}% vs thresh=5->{c7['p_trip_thresh5_pct']:.2f}%"
    )

    c8 = model_case8_bigbang_routing()
    print(
        f"[C8 Big-Bang] broad={c8['broad_mitigated_min']:.0f}m, tail={c8['tail_herd_min']:.0f}m, "
        f"total={c8['total_resolved_min']:.0f}m | fleet-min: BigBang={c8['bigbang_fleet_min']:.2f} vs "
        f"Canary(1%,2m)={c8['canary_fleet_min']:.2f} ({c8['blast_reduction_factor']:,.1f}x reduction)"
    )

    print("\n=== 2. Delay Cost & Ad-Hoc vs Runbook Triage Savings ===")
    print(
        f"{'ID':<4} {'Case':<20} {'$/10m':>7} {'EB/10m':>7} {'AdHoc':>7} {'Detour':>7} "
        f"{'RB':>5} {'SaveM':>6} {'Save%':>6} {'Save$':>9}"
    )
    for p in CASE_PROFILES:
        r = analyze_case_ops(p)
        print(
            f"{r['case_id']:<4} {str(r['short_name']):<20} {float(r['cost_10min_usd']):7.0f} "
            f"{float(r['eb_10min_pct']):6.1f}% {float(r['t_adhoc_min']):6.0f}m "
            f"{float(r['detour_min']):6.0f}m {float(r['t_rb_min']):4.0f}m "
            f"{float(r['saved_min']):5.0f}m {float(r['time_reduction_pct']):5.1f}% "
            f"${float(r['saved_usd']):8,.0f}"
        )

    print("\n=== 3. Drill Difficulty Level & Lightweight vs Ultimate Version ===")
    print(
        f"{'ID':<4} {'Score':>5} {'Level':<11} {'Light(GPU/m/$)':>18} {'Fid':>4} "
        f"{'Ult(GPU/m/$)':>19} {'Fid':>4} {'YrDrill$':>9} {'ROI':>6}"
    )
    for p in CASE_PROFILES:
        r = analyze_case_ops(p)
        lt = f"{r['light_gpus']}G/{int(float(r['light_min']))}m/${float(r['light_total_usd']):.0f}"
        ut = f"{r['ult_gpus']}G/{int(float(r['ult_min']))}m/${float(r['ult_total_usd']):.0f}"
        print(
            f"{r['case_id']:<4} {float(r['diff_score']):5.2f} {str(r['diff_level']):<11} "
            f"{lt:>18} {int(r['light_fidelity_pct']):3d}% "
            f"{ut:>19} {int(r['ult_fidelity_pct']):3d}% "
            f"${float(r['annual_drill_usd']):8,.0f} {float(r['roi_vs_1_incident']):5.1f}x"
        )

    agg = summarize_all_cases()
    print(
        f"\n[Portfolio] Avg Triage: {agg['avg_adhoc_min']:.1f}m -> {agg['avg_rb_min']:.1f}m "
        f"(-{agg['avg_reduction_pct']:.1f}%) | 8-Case Detour Waste=${agg['total_detour_usd_8cases']:,.0f} | "
        f"8-Case Saved=${agg['total_saved_usd_8cases']:,.0f} | "
        f"Once Light=${agg['total_light_usd_once']:,.0f} vs Once Ult=${agg['total_ult_usd_once']:,.0f} | "
        f"Annual Program=${agg['total_annual_drill_usd']:,.0f} (ROI {agg['portfolio_roi']:.2f}x)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
