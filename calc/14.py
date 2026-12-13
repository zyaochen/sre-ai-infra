#!/usr/bin/env python3
"""AI-14 Multi-Model Gateway, Dynamic Routing & Fallback Guardrails — Reproducible Arithmetic.

All calculations use Python standard library only. Output numbers match the
prose and figures in book/14-model-gateway-routing-fallback.md.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

MINUTES_PER_YEAR = 365.0 * 24.0 * 60.0  # 525,600 min/yr


# ---------------------------------------------------------------------------
# 1. Multi-Region / Dual-Provider Availability & Cross-Provider Discount
# ---------------------------------------------------------------------------
def calc_multi_provider_availability() -> Dict[str, object]:
    """Serial vs active-passive failover availability and cross-provider discount.

    Formulas:
      - Serial two-hop availability: A_serial = A_1 * A_2
      - Independent dual-provider failover: A_dual = 1 - (1 - A_1) * (1 - A_2)
      - Effective availability with gateway A_gw, prompt/tool compatibility eta_compat,
        and standby quota headroom eta_quota:
          c_eff = eta_compat * eta_quota
          A_eff = A_gw * (A_1 + (1 - A_1) * A_2 * c_eff)
      - Failover input cost multiplier under tokenizer inflation kappa and prompt-cache
        cold miss (cached fraction f_cache, cache discount d_cache):
          cost_normal = (1 - f_cache) + f_cache * (1 - d_cache)
          cost_failover = kappa * 1.0  (cold cache on secondary provider)
          mult = cost_failover / cost_normal
    """
    rows = []
    for a_single in (0.995, 0.999):
        down_single = (1.0 - a_single) * MINUTES_PER_YEAR
        a_serial = a_single * a_single
        down_serial = (1.0 - a_serial) * MINUTES_PER_YEAR
        a_dual_ideal = 1.0 - (1.0 - a_single) ** 2
        down_dual_ideal = (1.0 - a_dual_ideal) * MINUTES_PER_YEAR

        # Gateway single-point cap A_gw = 0.9995 (262.8 min/yr) vs HA gateway A_gw = 0.9999 (52.56 min/yr)
        discounts = []
        for label, a_gw, eta_compat, eta_quota in [
            ("理想独立双商（无网关损耗）", 1.0, 1.00, 1.00),
            ("同商跨区（高兼容、足配额）", 0.9999, 0.98, 0.95),
            ("异商切换（工具/提示折损+温备配额）", 0.9999, 0.88, 0.80),
            ("异商切换（冷备配额不足 50%）", 0.9999, 0.85, 0.50),
            ("单点网关拖累（A_gw=99.95%）", 0.9995, 0.95, 0.90),
        ]:
            c_eff = eta_compat * eta_quota
            a_eff = a_gw * (a_single + (1.0 - a_single) * a_single * c_eff)
            down_eff = (1.0 - a_eff) * MINUTES_PER_YEAR
            discounts.append(
                {
                    "label": label,
                    "a_gw": a_gw,
                    "eta_compat": eta_compat,
                    "eta_quota": eta_quota,
                    "c_eff": c_eff,
                    "a_eff": a_eff,
                    "down_min_yr": down_eff,
                }
            )
        rows.append(
            {
                "a_single": a_single,
                "down_single_min": down_single,
                "a_serial": a_serial,
                "down_serial_min": down_serial,
                "a_dual_ideal": a_dual_ideal,
                "down_dual_ideal_min": down_dual_ideal,
                "discounts": discounts,
            }
        )

    # Cross-provider billing & prompt-cache cold-miss multiplier
    # Baseline: f_cache = 0.75 of input tokens hit prefix cache with 90% discount (pay 10%)
    # Failover: cold cache (0% hit) + tokenizer inflation kappa in {1.00, 1.15, 1.25}
    f_cache = 0.75
    cache_pay_ratio = 0.10  # 90% discount on cached input tokens
    normal_input_factor = (1.0 - f_cache) + f_cache * cache_pay_ratio  # 0.325
    billing_rows = []
    for kappa, unit_price_ratio in [(1.00, 1.00), (1.15, 1.00), (1.25, 1.00), (1.20, 1.25)]:
        failover_factor = kappa * unit_price_ratio
        mult = failover_factor / normal_input_factor
        billing_rows.append(
            {
                "kappa": kappa,
                "unit_price_ratio": unit_price_ratio,
                "normal_input_factor": normal_input_factor,
                "failover_factor": failover_factor,
                "cost_multiplier": mult,
            }
        )

    return {"availability": rows, "billing": billing_rows}


# ---------------------------------------------------------------------------
# 2. SSE Streaming Mid-Stream Failure, Non-Idempotent Retry & Billing Multiplier
# ---------------------------------------------------------------------------
def calc_sse_retry_and_billing() -> Dict[str, object]:
    """Quantify duplicate upstream compute and billing across SSE failure phases.

    Uses representative 16,384-token input + 1,024-token output request at flagship
    API pricing ($5.00/1M input, $20.00/1M output).
    Compares:
      - Normal request (1 attempt)
      - LiteLLM #55036 pattern: connection drop after request read -> 2 retries on primary
        (3 total) + 1 fallback = 4 upstream requests (if primary already ran Prefill).
      - Mid-stream abort at 50% output (512 tok) with naive full regeneration vs
        client continuation (sending 16,384 + 512 input, generating remaining 512 output).
    """
    s_in = 16_384
    l_out = 1_024
    p_in = 5.0 / 1_000_000.0
    p_out = 20.0 / 1_000_000.0

    cost_in = s_in * p_in
    cost_out = l_out * p_out
    cost_normal = cost_in + cost_out

    # Scenario A: Connection drop after body read, 2 primary retries + 1 fallback (Issue #55036)
    # Primary bills input (Prefill) on all 3 dropped attempts + fallback bills full input + output
    upstream_hits_55036 = 4
    cost_55036_prefill_only = 3 * cost_in + cost_normal
    cost_55036_full_orphan = 3 * cost_normal + cost_normal

    # Scenario B: Mid-stream abort at 50% output (512 tokens already generated on primary)
    abort_frac = 0.50
    l_partial = int(l_out * abort_frac)
    cost_partial_primary = cost_in + l_partial * p_out
    # B1: Full restart on fallback (discard 512 tokens, regenerate 1,024)
    cost_midstream_restart = cost_partial_primary + cost_normal
    # B2: Continuation on fallback (send s_in + 512 input, generate remaining 512)
    cost_midstream_continue = (
        cost_partial_primary + (s_in + l_partial) * p_in + (l_out - l_partial) * p_out
    )

    # Scenario C: Pre-first-chunk timeout failover with 1 attempt per priority (Envoy AIGatewayRoute)
    # Primary may bill 1x input if request was already read, fallback bills normal
    cost_single_failover = cost_in + cost_normal

    return {
        "s_in": s_in,
        "l_out": l_out,
        "cost_in": cost_in,
        "cost_out": cost_out,
        "cost_normal": cost_normal,
        "upstream_hits_55036": upstream_hits_55036,
        "cost_55036_prefill_only": cost_55036_prefill_only,
        "mult_55036_prefill": cost_55036_prefill_only / cost_normal,
        "cost_55036_full_orphan": cost_55036_full_orphan,
        "mult_55036_full": cost_55036_full_orphan / cost_normal,
        "l_partial": l_partial,
        "cost_midstream_restart": cost_midstream_restart,
        "mult_midstream_restart": cost_midstream_restart / cost_normal,
        "cost_midstream_continue": cost_midstream_continue,
        "mult_midstream_continue": cost_midstream_continue / cost_normal,
        "cost_single_failover": cost_single_failover,
        "mult_single_failover": cost_single_failover / cost_normal,
    }


# ---------------------------------------------------------------------------
# 3. 16k Prefill TTFT Timeout Retry Storm — Compute Amplification & Goodput Collapse
# ---------------------------------------------------------------------------
def prefill_flops_llama70b(seq_len: int) -> float:
    """Exact Prefill FLOPs for Llama 3.1 70B (aligned with AI-09 calc/09.py).

    N = 70,553,706,496 params, L = 80 layers, H = 8,192 hidden dim.
    FLOPs_pf(S) = 2 * N * S + 2 * L * H * S^2
    """
    n_params = 70_553_706_496
    layers = 80
    hidden = 8_192
    return 2.0 * n_params * seq_len + 2.0 * layers * hidden * (seq_len ** 2)


def calc_prefill_unit_cost() -> Dict[str, float]:
    """Compare 2k / 8k / 16k / 32k Prefill compute on 4xH100 SXM (50% MFU = 1,978 TFLOPS)."""
    eff_tflops = 4.0 * 989.0 * 0.50  # 1,978 TFLOPS (matches AI-09)
    out = {}
    base_2k = prefill_flops_llama70b(2048)
    for s in (1024, 2048, 4096, 8192, 16384, 32768):
        flops = prefill_flops_llama70b(s)
        tflops_s = flops / 1e12
        sec = tflops_s / eff_tflops
        out[s] = {
            "tflops_total": tflops_s,
            "time_s": sec,
            "ratio_vs_2k": flops / base_2k,
        }
    return {"eff_tflops": eff_tflops, "lengths": out}


@dataclass
class RetrySimResult:
    policy: str
    offered_rps: float
    total_clients: int
    goodput_rps: float
    success_rate: float
    upstream_attempts: int
    compute_amp: float
    wasted_compute_pct: float
    retry_budget_drops: int
    shed_drops: int
    ttft_p50_ms: float
    ttft_p99_ms: float
    critical_success_rate: float
    sheddable_success_rate: float


def simulate_prefill_retry_storm(
    offered_rps: float,
    policy: str,
    sim_duration_s: float = 180.0,
    warmup_s: float = 30.0,
    n_replicas: int = 10,
    prefill_service_s: float = 1.347,
    ttft_timeout_s: float = 3.5,
    seed: int = 1401,
) -> RetrySimResult:
    """Discrete-event simulation of 16k-Prefill gateway retries & Goodput collapse.

    Model:
      - Cluster of `n_replicas` independent 4xH100 Prefill workers, each serving a 16k
        Prefill in `prefill_service_s` (~1.347 s, exact from Llama 3.1 70B @ 1,978 TFLOPS).
        Nominal cluster Prefill capacity C_0 = n_replicas / prefill_service_s (~7.42 req/s).
      - Arrival stream: Poisson at `offered_rps` (60% CRITICAL, 40% SHEDDABLE).
      - When a request waits + runs past `ttft_timeout_s`, the gateway times it out.
        Crucially, unless downstream cancellation is wired end-to-end, an already-queued
        or executing upstream Prefill continues consuming GPU compute (orphan compute).
      - Policies:
        * "no_retry": R=0, no shedding.
        * "retry_2_orphan": R=2 (up to 3 total attempts), backoff 0.25s/0.5s, orphan compute stays.
        * "stacked_retry_6x": Gateway R=2 + Client R=1 (up to 6 total attempts), orphan compute stays.
        * "budget_10_shed": Google SRE 10% retry budget + bounded per-replica queue (depth 2) +
          priority shedding (shed SHEDDABLE when queue >= 1, shed CRITICAL when queue >= 2) +
          cancel queued orphans on timeout.
    """
    rng = random.Random(seed)
    import heapq

    # Events: (time, seq, kind, payload)
    # kind: "arrive" | "retry" | "worker_done"
    ev = []
    seq = 0

    def push(t: float, kind: str, payload: dict) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(ev, (t, seq, kind, payload))

    # Generate Poisson client arrivals
    t = 0.0
    cid = 0
    while True:
        t += rng.expovariate(offered_rps)
        if t >= sim_duration_s:
            break
        cid += 1
        is_crit = rng.random() < 0.60
        push(
            t,
            "arrive",
            {
                "cid": cid,
                "t0": t,
                "is_crit": is_crit,
                "attempt": 0,
                "client_try": 0,
            },
        )

    # Replica state: busy flag + FIFO queue of (req_id, deadline, cancelled_flag)
    busy = [False] * n_replicas
    queues: List[List[dict]] = [[] for _ in range(n_replicas)]

    # Retry budget rolling counters (for budget_10_shed): window of last 100 attempts
    recent_orig = 0
    recent_retry = 0

    # Metrics over [warmup_s, sim_duration_s)
    stat_clients = 0
    stat_crit_total = 0
    stat_shed_total = 0
    stat_crit_ok = 0
    stat_shed_ok = 0
    stat_goodput_ok = 0
    stat_attempts = 0
    stat_useful_compute = 0.0
    stat_total_compute = 0.0
    stat_budget_drops = 0
    stat_shed_drops = 0
    ttfts_ms: List[float] = []

    client_done: Dict[int, bool] = {}
    next_jid = 0

    def max_gateway_retries() -> int:
        if policy == "no_retry":
            return 0
        if policy in ("retry_2_orphan", "stacked_retry_6x"):
            return 2
        if policy == "budget_10_shed":
            return 1
        return 0

    def dispatch_to_worker(now: float, item: dict) -> bool:
        nonlocal stat_shed_drops, stat_attempts, next_jid
        # Least-loaded replica (least in-flight = busy + queued)
        best_r = min(range(n_replicas), key=lambda r: (len(queues[r]) + (1 if busy[r] else 0), r))
        qlen = len(queues[best_r])
        busy_cnt = sum(1 for b in busy if b)

        if policy == "budget_10_shed":
            # Bounded queue aligned with TTFT SLO (1 running + 1 queued <= 2.69s < 3.5s)
            # Shed SHEDDABLE once queueing starts across the pool (total_inflight >= n_replicas)
            # or target replica already has a queued job; shed CRITICAL only when target replica
            # already has 1 queued job (preserving < 2.7s TTFT).
            total_inflight = sum((1 if busy[r] else 0) + len(queues[r]) for r in range(n_replicas))
            if not item["is_crit"] and (total_inflight >= n_replicas or qlen >= 1):
                if item["t0"] >= warmup_s:
                    stat_shed_drops += 1
                return False
            if qlen >= 1:
                if item["t0"] >= warmup_s:
                    stat_shed_drops += 1
                return False

        in_window = item["t0"] >= warmup_s
        if in_window:
            stat_attempts += 1

        next_jid += 1
        job = {
            "jid": next_jid,
            "cid": item["cid"],
            "t0": item["t0"],
            "t_submit": now,
            "deadline": now + ttft_timeout_s,
            "is_crit": item["is_crit"],
            "attempt": item["attempt"],
            "client_try": item["client_try"],
            "in_window": in_window,
            "replica": best_r,
        }

        if not busy[best_r]:
            busy[best_r] = True
            svc = prefill_service_s * rng.uniform(0.92, 1.08)
            job["svc"] = svc
            push(now + svc, "worker_done", job)
        else:
            queues[best_r].append(job)

        # Schedule timeout check at deadline
        push(now + ttft_timeout_s, "timeout_check", job)
        return True

    finished_jobs = set()

    while ev:
        now, _, kind, p = heapq.heappop(ev)
        if now > sim_duration_s + 30.0:
            break

        if kind == "arrive":
            if p["t0"] >= warmup_s:
                stat_clients += 1
                if p["is_crit"]:
                    stat_crit_total += 1
                else:
                    stat_shed_total += 1
            recent_orig += 1
            dispatch_to_worker(now, p)

        elif kind == "retry":
            if client_done.get(p["cid"]):
                continue
            if policy == "budget_10_shed":
                # Enforce 10% retry budget (Google SRE Ch. 21)
                if recent_orig > 0 and (recent_retry / max(1, recent_orig)) >= 0.10:
                    if p["t0"] >= warmup_s:
                        stat_budget_drops += 1
                    continue
                recent_retry += 1
            dispatch_to_worker(now, p)

        elif kind == "timeout_check":
            jid = p["jid"]
            if jid in finished_jobs or client_done.get(p["cid"]):
                continue
            # Timed out!
            if policy == "budget_10_shed":
                # Cancel queued orphan if still waiting in queue
                r = p["replica"]
                if p in queues[r]:
                    queues[r].remove(p)

            # Decide retry
            max_r = max_gateway_retries()
            if p["attempt"] < max_r:
                backoff = (0.25 * (2 ** p["attempt"])) * rng.uniform(0.5, 1.5)
                push(
                    now + backoff,
                    "retry",
                    {
                        "cid": p["cid"],
                        "t0": p["t0"],
                        "is_crit": p["is_crit"],
                        "attempt": p["attempt"] + 1,
                        "client_try": p["client_try"],
                    },
                )
            elif policy == "stacked_retry_6x" and p["client_try"] < 1:
                # Client SDK retries once after gateway exhausts its 2 retries -> up to 6 total attempts
                backoff = 0.5 * rng.uniform(0.5, 1.5)
                push(
                    now + backoff,
                    "retry",
                    {
                        "cid": p["cid"],
                        "t0": p["t0"],
                        "is_crit": p["is_crit"],
                        "attempt": 0,
                        "client_try": p["client_try"] + 1,
                    },
                )

        elif kind == "worker_done":
            jid = p["jid"]
            finished_jobs.add(jid)
            r = p["replica"]
            if p["in_window"]:
                stat_total_compute += p["svc"]

            # Did it finish before its attempt deadline and client not yet done?
            if now <= p["deadline"] and not client_done.get(p["cid"]):
                client_done[p["cid"]] = True
                if p["in_window"]:
                    stat_goodput_ok += 1
                    stat_useful_compute += p["svc"]
                    ttfts_ms.append((now - p["t0"]) * 1000.0)
                    if p["is_crit"]:
                        stat_crit_ok += 1
                    else:
                        stat_shed_ok += 1

            # Pop next queued job on replica r
            if queues[r]:
                nxt = queues[r].pop(0)
                svc = prefill_service_s * rng.uniform(0.92, 1.08)
                nxt["svc"] = svc
                push(now + svc, "worker_done", nxt)
            else:
                busy[r] = False

    win = sim_duration_s - warmup_s
    goodput = stat_goodput_ok / win
    succ_rate = stat_goodput_ok / max(1, stat_clients)
    amp = stat_attempts / max(1, stat_clients)
    wasted_pct = (
        100.0 * (stat_total_compute - stat_useful_compute) / stat_total_compute
        if stat_total_compute > 0
        else 0.0
    )
    ttfts_ms.sort()
    p50 = ttfts_ms[int(0.50 * len(ttfts_ms))] if ttfts_ms else 0.0
    p99 = ttfts_ms[min(len(ttfts_ms) - 1, int(0.99 * len(ttfts_ms)))] if ttfts_ms else 0.0
    return RetrySimResult(
        policy=policy,
        offered_rps=offered_rps,
        total_clients=stat_clients,
        goodput_rps=goodput,
        success_rate=succ_rate,
        upstream_attempts=stat_attempts,
        compute_amp=amp,
        wasted_compute_pct=wasted_pct,
        retry_budget_drops=stat_budget_drops,
        shed_drops=stat_shed_drops,
        ttft_p50_ms=p50,
        ttft_p99_ms=p99,
        critical_success_rate=stat_crit_ok / max(1, stat_crit_total),
        sheddable_success_rate=stat_shed_ok / max(1, stat_shed_total),
    )


def calc_retry_storm_sweep() -> Dict[str, List[RetrySimResult]]:
    """Run load sweep across 4.0..9.5 req/s (54%..128% of 7.42 req/s nominal capacity)."""
    rates = [4.0, 5.5, 6.5, 7.0, 7.5, 8.5, 9.5]
    policies = ["no_retry", "retry_2_orphan", "stacked_retry_6x", "budget_10_shed"]
    results: Dict[str, List[RetrySimResult]] = {p: [] for p in policies}
    for rps in rates:
        for pol in policies:
            results[pol].append(simulate_prefill_retry_storm(rps, pol))
    return results


# ---------------------------------------------------------------------------
# 4. Three-Tier Dynamic Routing (80% Small + 20% Large & 3-Tier Variants)
# ---------------------------------------------------------------------------
def calc_three_tier_routing() -> Dict[str, object]:
    """Cost and latency arithmetic for multi-tier dynamic routing and cascade misroutes.

    Representative illustrative pricing tiers (USD / 1M tokens) & latency profiles:
      - Tier 1 Small (8B/mini):   $0.15 in / $0.60 out, TTFT 180 ms, TPOT 12 ms/tok
      - Tier 2 Mid (balanced):    $1.00 in / $4.00 out, TTFT 380 ms, TPOT 22 ms/tok
      - Tier 3 Flagship:          $5.00 in / $20.00 out, TTFT 750 ms, TPOT 38 ms/tok
      - Router classifier (RouteLLM-style MF/BERT): 12 ms latency, $0.00001/req
    Workload: S_in = 2,000 tok, L_out = 400 tok, 10,000,000 req/month.
    """
    s_in = 2_000
    l_out = 400
    monthly_reqs = 10_000_000

    tiers = {
        "small": {"in": 0.15, "out": 0.60, "ttft_ms": 180.0, "tpot_ms": 12.0},
        "mid": {"in": 1.00, "out": 4.00, "ttft_ms": 380.0, "tpot_ms": 22.0},
        "flagship": {"in": 5.00, "out": 20.00, "ttft_ms": 750.0, "tpot_ms": 38.0},
    }

    def req_cost(t: dict) -> float:
        return (s_in * t["in"] + l_out * t["out"]) / 1_000_000.0

    def req_e2e_ms(t: dict) -> float:
        return t["ttft_ms"] + l_out * t["tpot_ms"]

    unit_costs = {k: req_cost(v) for k, v in tiers.items()}
    unit_e2e = {k: req_e2e_ms(v) for k, v in tiers.items()}

    router_lat_ms = 12.0
    router_cost = 0.00001  # $0.01 per 1,000 reqs

    configs = [
        ("全量旗舰（基线）", 0.00, 0.00, 1.00, False),
        ("两级路由（80% 小 + 20% 旗舰）", 0.80, 0.00, 0.20, True),
        ("三级路由 A（65% 小 + 20% 中 + 15% 旗舰）", 0.65, 0.20, 0.15, True),
        ("三级路由 B（80% 小 + 15% 中 + 5% 旗舰）", 0.80, 0.15, 0.05, True),
    ]

    baseline_cost = unit_costs["flagship"]
    baseline_e2e = unit_e2e["flagship"]
    baseline_ttft = tiers["flagship"]["ttft_ms"]

    summary = []
    for name, w_s, w_m, w_f, has_router in configs:
        c = w_s * unit_costs["small"] + w_m * unit_costs["mid"] + w_f * unit_costs["flagship"]
        ttft = w_s * tiers["small"]["ttft_ms"] + w_m * tiers["mid"]["ttft_ms"] + w_f * tiers["flagship"]["ttft_ms"]
        e2e = w_s * unit_e2e["small"] + w_m * unit_e2e["mid"] + w_f * unit_e2e["flagship"]
        if has_router:
            c += router_cost
            ttft += router_lat_ms
            e2e += router_lat_ms
        monthly = c * monthly_reqs
        save_pct = (1.0 - c / baseline_cost) * 100.0
        cost_factor = baseline_cost / c
        lat_save_pct = (1.0 - e2e / baseline_e2e) * 100.0
        summary.append(
            {
                "name": name,
                "weights": (w_s, w_m, w_f),
                "cost_per_req": c,
                "monthly_usd": monthly,
                "cost_save_pct": save_pct,
                "cost_reduction_x": cost_factor,
                "mean_ttft_ms": ttft,
                "mean_e2e_ms": e2e,
                "e2e_save_pct": lat_save_pct,
            }
        )

    # Cascade escalation penalty sensitivity (starting from 80% small + 20% flagship)
    # If fraction e_esc of the 80% small-routed requests fail quality check and escalate
    # sequentially to flagship (paying BOTH small + flagship cost & latency):
    cascade_rows = []
    for e_esc in (0.00, 0.05, 0.10, 0.20, 0.35, 0.50):
        # 20% direct flagship + 80% small + (80% * e_esc) escalated flagship
        c_casc = (
            router_cost
            + 0.80 * unit_costs["small"]
            + (0.20 + 0.80 * e_esc) * unit_costs["flagship"]
        )
        e2e_casc = (
            router_lat_ms
            + 0.80 * unit_e2e["small"]
            + (0.20 + 0.80 * e_esc) * unit_e2e["flagship"]
        )
        cascade_rows.append(
            {
                "escalate_rate": e_esc,
                "effective_flagship_share": 0.20 + 0.80 * e_esc,
                "cost_per_req": c_casc,
                "monthly_usd": c_casc * monthly_reqs,
                "cost_save_pct": (1.0 - c_casc / baseline_cost) * 100.0,
                "mean_e2e_ms": e2e_casc,
                "vs_baseline_e2e_ms": e2e_casc - baseline_e2e,
            }
        )

    return {
        "unit_costs": unit_costs,
        "unit_e2e": unit_e2e,
        "baseline_monthly_usd": baseline_cost * monthly_reqs,
        "baseline_ttft_ms": baseline_ttft,
        "baseline_e2e_ms": baseline_e2e,
        "summary": summary,
        "cascade": cascade_rows,
    }


# ---------------------------------------------------------------------------
# 5. Context Overflow & 4-Tier Degradation Ladder Economics
# ---------------------------------------------------------------------------
def calc_context_overflow_ladder() -> List[Dict[str, object]]:
    """Compare 4-tier degradation options for a 160k-token request when 128k primary overflows."""
    req_in = 160_000
    req_out = 1_000
    # Tier 0: Primary 128k (rejected with ContextWindowExceededError)
    # Tier 1: Long-context overflow model (200k window, $6.00 in / $24.00 out, TTFT 4.2s)
    # Tier 2: RAG / Map-Reduce compression to 16k input -> same-tier flagship ($5.00 in / $20.00 out) + 220ms retrieval
    # Tier 3: Light long-context fallback (200k window, $0.40 in / $1.60 out, TTFT 1.6s)
    # Tier 4: Deterministic template / retrieval-only snippet fallback ($0.0005, TTFT 80ms)
    tiers = [
        ("L1 跨区/长窗同档模型（200k）", req_in, req_out, 6.00, 24.00, 4200, "完整保留上下文，成本最高"),
        ("L2 压缩/检索裁剪至 16k + 同档模型", 16_000, req_out, 5.00, 20.00, 1150, "成本压低 89.8%，需防关键段漏召回"),
        ("L3 轻量长窗模型降级（200k）", req_in, req_out, 0.40, 1.60, 1600, "保长窗可达性，复杂推理质量下降"),
        ("L4 检索片段/模板兜底（无 LLM 生成）", 0, 0, 0.0, 0.0, 80, "零 GPU 算力依赖，守住核心业务可用"),
    ]
    out = []
    for name, s_in, s_out, pin, pout, ttft_ms, note in tiers:
        cost = (s_in * pin + s_out * pout) / 1_000_000.0 if s_in > 0 else 0.0005
        out.append(
            {
                "tier": name,
                "in_tok": s_in,
                "out_tok": s_out,
                "cost_usd": cost,
                "ttft_ms": ttft_ms,
                "note": note,
            }
        )
    return out


def main() -> None:
    print("=" * 72)
    print("1. MULTI-PROVIDER AVAILABILITY & CROSS-PROVIDER DISCOUNT")
    print("=" * 72)
    mp = calc_multi_provider_availability()
    for row in mp["availability"]:
        print(
            f"\nSingle A = {row['a_single']*100:.2f}% "
            f"(down {row['down_single_min']:.2f} min/yr = {row['down_single_min']/60:.2f} h/yr) | "
            f"Serial A^2 = {row['a_serial']*100:.4f}% (down {row['down_serial_min']:.2f} min/yr) | "
            f"Ideal Dual = {row['a_dual_ideal']*100:.6f}% (down {row['down_dual_ideal_min']:.2f} min/yr)"
        )
        for d in row["discounts"]:
            print(
                f"  - {d['label']}: A_gw={d['a_gw']*100:.2f}%, c_eff={d['c_eff']:.3f} -> "
                f"A_eff={d['a_eff']*100:.4f}% (down {d['down_min_yr']:.2f} min/yr)"
            )
    print("\nCross-provider failover input cost multiplier (75% cache hit @ 90% discount -> cold cache):")
    for b in mp["billing"]:
        print(
            f"  kappa={b['kappa']:.2f}, price_ratio={b['unit_price_ratio']:.2f}: "
            f"normal={b['normal_input_factor']:.3f} -> failover={b['failover_factor']:.3f} "
            f"({b['cost_multiplier']:.2f}x input cost)"
        )

    print("\n" + "=" * 72)
    print("2. SSE MID-STREAM FAILURE & NON-IDEMPOTENT RETRY BILLING")
    print("=" * 72)
    sse = calc_sse_retry_and_billing()
    print(
        f"16k in + 1k out flagship baseline: in=${sse['cost_in']:.5f}, out=${sse['cost_out']:.5f}, "
        f"total=${sse['cost_normal']:.5f}"
    )
    print(
        f"  Issue #55036 (3x primary + 1x fallback, primary bills prefill): "
        f"${sse['cost_55036_prefill_only']:.5f} ({sse['mult_55036_prefill']:.2f}x)"
    )
    print(
        f"  Issue #55036 (3x primary full orphan + 1x fallback): "
        f"${sse['cost_55036_full_orphan']:.5f} ({sse['mult_55036_full']:.2f}x)"
    )
    print(
        f"  Mid-stream abort @ 50% (512 tok) + full restart: "
        f"${sse['cost_midstream_restart']:.5f} ({sse['mult_midstream_restart']:.2f}x)"
    )
    print(
        f"  Mid-stream abort @ 50% (512 tok) + continuation: "
        f"${sse['cost_midstream_continue']:.5f} ({sse['mult_midstream_continue']:.2f}x)"
    )
    print(
        f"  Pre-TTFT single-attempt failover (1x primary prefill + 1x fallback): "
        f"${sse['cost_single_failover']:.5f} ({sse['mult_single_failover']:.2f}x)"
    )

    print("\n" + "=" * 72)
    print("3. 16K PREFILL COMPUTE & RETRY STORM SIMULATION (10 x 4xH100)")
    print("=" * 72)
    pf = calc_prefill_unit_cost()
    print(f"4xH100 SXM effective BF16 compute (50% MFU): {pf['eff_tflops']:.1f} TFLOPS")
    for s, v in pf["lengths"].items():
        print(
            f"  S_in={s:5d}: {v['tflops_total']:7.1f} TFLOPs, "
            f"time={v['time_s']:.3f} s ({v['ratio_vs_2k']:.2f}x of 2k)"
        )
    c0 = 10.0 / pf["lengths"][16384]["time_s"]
    print(f"Nominal 10-replica cluster capacity for 16k Prefill: {c0:.2f} req/s")

    sweep = calc_retry_storm_sweep()
    header = (
        f"{'RPS':>4} | {'Policy':<17} | {'Goodput':>7} | {'Succ%':>6} | "
        f"{'Amp':>5} | {'Waste%':>6} | {'P99ms':>6} | {'Crit%':>6} | {'Shed%':>6} | {'Drops(B/S)':>10}"
    )
    print("\n" + header)
    print("-" * len(header))
    for i in range(len(sweep["no_retry"])):
        for pol in ("no_retry", "retry_2_orphan", "stacked_retry_6x", "budget_10_shed"):
            r = sweep[pol][i]
            print(
                f"{r.offered_rps:4.1f} | {r.policy:<17} | {r.goodput_rps:7.2f} | "
                f"{r.success_rate*100:5.1f}% | {r.compute_amp:4.2f}x | {r.wasted_compute_pct:5.1f}% | "
                f"{r.ttft_p99_ms:6.0f} | {r.critical_success_rate*100:5.1f}% | "
                f"{r.sheddable_success_rate*100:5.1f}% | {r.retry_budget_drops:>4}/{r.shed_drops:<5}"
            )
        print("-" * len(header))

    print("\n" + "=" * 72)
    print("4. THREE-TIER DYNAMIC ROUTING & CASCADE ESCALATION ARITHMETIC")
    print("=" * 72)
    rt = calc_three_tier_routing()
    print(
        f"Unit costs (2k in, 400 out): small=${rt['unit_costs']['small']:.6f}, "
        f"mid=${rt['unit_costs']['mid']:.6f}, flagship=${rt['unit_costs']['flagship']:.6f}"
    )
    print(
        f"Unit E2E latency: small={rt['unit_e2e']['small']:.0f} ms, "
        f"mid={rt['unit_e2e']['mid']:.0f} ms, flagship={rt['unit_e2e']['flagship']:.0f} ms"
    )
    for row in rt["summary"]:
        print(
            f"  {row['name']}: ${row['cost_per_req']:.6f}/req, "
            f"${row['monthly_usd']:,.0f}/mo (save {row['cost_save_pct']:.1f}%, {row['cost_reduction_x']:.2f}x), "
            f"TTFT={row['mean_ttft_ms']:.1f} ms, E2E={row['mean_e2e_ms']:.0f} ms (save {row['e2e_save_pct']:.1f}%)"
        )
    print("\nCascade misroute escalation sensitivity (base 80% small + 20% flagship):")
    for row in rt["cascade"]:
        print(
            f"  esc={row['escalate_rate']*100:4.0f}% (eff_flagship={row['effective_flagship_share']*100:4.0f}%): "
            f"${row['monthly_usd']:,.0f}/mo (save {row['cost_save_pct']:5.1f}%), "
            f"E2E={row['mean_e2e_ms']:6.0f} ms ({row['vs_baseline_e2e_ms']:+6.0f} ms vs baseline)"
        )

    print("\n" + "=" * 72)
    print("5. 160K CONTEXT OVERFLOW 4-TIER DEGRADATION LADDER")
    print("=" * 72)
    for row in calc_context_overflow_ladder():
        print(
            f"  {row['tier']}: in={row['in_tok']:6d}, cost=${row['cost_usd']:.4f}/req, "
            f"TTFT={row['ttft_ms']:4d} ms | {row['note']}"
        )


if __name__ == "__main__":
    main()
