#!/usr/bin/env python3
"""Reproducible arithmetic for SRE-AI Chapter 18 (AI-18):
Agent Runtime Reliability, Quadratic Token Growth, Checkpoint Recovery, and Sandbox Warm-Pool Sizing.

Standard library only. All numbers cited in book/18-agent-runtime-reliability.md
and figures/18-agent-runtime-reliability/*.json come directly from this script.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple


def serial_reliability_and_retry() -> Dict[str, object]:
    """Model 1: Multi-step serial reliability decay p^k and per-step retry trade-offs.

    Formulas:
      - No retry:
          P_e2e(p, k) = p^k
          E[calls] = sum_{j=0}^{k-1} p^j = (1 - p^k) / (1 - p)
          Cost_per_success = E[calls] / P_e2e
      - 1 independent retry per step (transient failure):
          p_1 = 1 - (1 - p)^2 = p * (2 - p)
          P_e2e_r1 = p_1^k
          E[attempts_per_entered_step] = 1 + (1 - p) = 2 - p
          E[calls_r1] = (2 - p) * (1 - p_1^k) / (1 - p_1)
          Cost_per_success_r1 = E[calls_r1] / P_e2e_r1
      - 1 correlated retry per step (non-transient / deterministic tool error,
        retry conditional success p_cond = 0.10):
          p_corr = p + (1 - p) * p_cond
          P_e2e_corr = p_corr^k
          E[calls_corr] = (2 - p) * (1 - p_corr^k) / (1 - p_corr)
    """
    probs = [0.95, 0.98, 0.99]
    steps_list = [5, 10, 20, 30]
    p_cond_corr = 0.10
    rows = []
    for p in probs:
        p1 = 1.0 - (1.0 - p) ** 2
        p_corr = p + (1.0 - p) * p_cond_corr
        step_calls_r = 2.0 - p
        for k in steps_list:
            p_no = p ** k
            e_calls_no = (1.0 - p_no) / (1.0 - p)
            cps_no = e_calls_no / p_no

            p_r1 = p1 ** k
            e_calls_r1 = step_calls_r * (1.0 - p_r1) / (1.0 - p1)
            cps_r1 = e_calls_r1 / p_r1

            p_c = p_corr ** k
            e_calls_c = step_calls_r * (1.0 - p_c) / (1.0 - p_corr)
            cps_c = e_calls_c / p_c

            rows.append(
                {
                    "p": p,
                    "k": k,
                    "p_no": p_no,
                    "e_calls_no": e_calls_no,
                    "cps_no": cps_no,
                    "p1": p1,
                    "p_r1": p_r1,
                    "e_calls_r1": e_calls_r1,
                    "cps_r1": cps_r1,
                    "p_corr": p_corr,
                    "p_e2e_corr": p_c,
                    "e_calls_corr": e_calls_c,
                    "cps_corr": cps_c,
                }
            )
    return {"rows": rows, "p_cond_corr": p_cond_corr}


def quadratic_context_tokens_and_cost() -> Dict[str, object]:
    """Model 2: Quadratic O(k^2) cumulative input tokens and Prompt Caching cost comparison.

    Illustrative agent trajectory parameters:
      - S_0 = 4,000 tokens (system prompt + MCP tool JSON schemas + initial user request)
      - O = 300 output tokens per step (reasoning + tool call arguments)
      - R = 1,200 observation tokens per step (tool JSON/text output)
      - Delta = O + R = 1,500 tokens appended to message history each step
    Pricing baseline (Anthropic Claude Sonnet 4.6 public documentation, Ref [5]):
      - Base input: $3.00 / 1M tokens
      - Output: $15.00 / 1M tokens
      - 5-min Prompt Cache write: 1.25x base input = $3.75 / 1M tokens
      - 1-hour Prompt Cache write: 2.00x base input = $6.00 / 1M tokens
      - Prompt Cache read (hit): 0.10x base input = $0.30 / 1M tokens

    Formulas for k steps:
      - Input at step i (1..k): S_i = S_0 + (i - 1) * Delta
      - Cumulative input: T_in(k) = k * S_0 + k * (k - 1) / 2 * Delta
      - Cumulative output: T_out(k) = k * O
      - With 5-min cache hit every step:
          Write tokens = S_0 + (k - 1) * Delta (linear O(k))
          Read tokens  = (k - 1) * S_0 + (k - 1) * (k - 2) / 2 * Delta (quadratic, at 0.10x)
      - With cache busting (dynamic prefix invalidating cache every step while still paying 1.25x write):
          Write tokens = T_in(k), Read tokens = 0
      - With sliding-window / compaction cap (prefix capped at W_cap = 16,000 tokens after compaction):
          S_i_cap = min(S_0 + (i - 1) * Delta, W_cap)
    """
    s0 = 4_000
    out_step = 300
    obs_step = 1_200
    delta = out_step + obs_step  # 1,500
    w_cap = 16_000

    p_in = 3.00 / 1e6
    p_out = 15.00 / 1e6
    p_w5 = 3.75 / 1e6
    p_w1h = 6.00 / 1e6
    p_read = 0.30 / 1e6

    ks = [5, 10, 20, 30, 50, 100]
    rows = []
    for k in ks:
        t_in = k * s0 + (k * (k - 1) // 2) * delta
        t_out = k * out_step
        final_ctx = s0 + (k - 1) * delta

        # Uncached cost
        cost_uncached_in = t_in * p_in
        cost_out = t_out * p_out
        cost_uncached = cost_uncached_in + cost_out

        # 5-min cache hit every step
        w_toks = s0 + (k - 1) * delta
        r_toks = t_in - w_toks
        cost_c5_in = w_toks * p_w5 + r_toks * p_read
        cost_c5 = cost_c5_in + cost_out

        # 1-hour cache hit every step
        cost_c1h_in = w_toks * p_w1h + r_toks * p_read
        cost_c1h = cost_c1h_in + cost_out

        # Cache busted every step (dynamic timestamp in system prompt with cache_control enabled)
        cost_busted_in = t_in * p_w5
        cost_busted = cost_busted_in + cost_out

        # Context compaction capped at W_cap (no cache vs 5m cache after each 10-step compact)
        t_in_cap = sum(min(s0 + i * delta, w_cap) for i in range(k))
        cost_cap_uncached = t_in_cap * p_in + cost_out

        savings_in_pct = (1.0 - cost_c5_in / cost_uncached_in) * 100.0
        savings_total_pct = (1.0 - cost_c5 / cost_uncached) * 100.0

        rows.append(
            {
                "k": k,
                "final_ctx": final_ctx,
                "t_in": t_in,
                "t_out": t_out,
                "w_toks": w_toks,
                "r_toks": r_toks,
                "cost_uncached_in": cost_uncached_in,
                "cost_out": cost_out,
                "cost_uncached": cost_uncached,
                "cost_c5_in": cost_c5_in,
                "cost_c5": cost_c5,
                "cost_c1h": cost_c1h,
                "cost_busted": cost_busted,
                "t_in_cap": t_in_cap,
                "cost_cap_uncached": cost_cap_uncached,
                "savings_in_pct": savings_in_pct,
                "savings_total_pct": savings_total_pct,
            }
        )

    # Also evaluate runaway loop limits (OpenAI default 10, LangGraph legacy 25,
    # explicit guard 50, runaway 1,000, LangGraph #9416 bound 9,999 with 128K window cap)
    ctx_window = 128_000
    runaway_rows = []
    for k_lim in [10, 25, 50, 200, 1_000, 9_999]:
        t_in_win = sum(min(s0 + i * delta, ctx_window) for i in range(k_lim))
        t_out_win = k_lim * out_step
        cost_no_cache = t_in_win * p_in + t_out_win * p_out
        # Assume cache hits once context stabilizes if prefix unchanged, else uncached if sliding window shifts
        # Sliding window shifts prefix on every turn once ctx > 128K -> cache misses every turn!
        # Steps 1..n_grow grow monotonically (prefix cached); steps > n_grow shift sliding window (cache miss)
        n_grow = min(k_lim, (ctx_window - s0) // delta + 1)
        t_in_grow = sum(s0 + i * delta for i in range(n_grow))
        w_grow = s0 + (n_grow - 1) * delta if n_grow > 0 else 0
        r_grow = t_in_grow - w_grow
        n_slide = max(0, k_lim - n_grow)
        t_in_slide = n_slide * ctx_window
        cost_c5_slide = w_grow * p_w5 + r_grow * p_read + t_in_slide * p_in + t_out_win * p_out
        runaway_rows.append(
            {
                "k_lim": k_lim,
                "t_in_win": t_in_win,
                "t_out_win": t_out_win,
                "cost_no_cache": cost_no_cache,
                "cost_c5_slide": cost_c5_slide,
                "n_slide": n_slide,
            }
        )

    return {
        "params": {"s0": s0, "out_step": out_step, "obs_step": obs_step, "delta": delta, "w_cap": w_cap},
        "rows": rows,
        "runaway_rows": runaway_rows,
    }


def checkpoint_recovery_savings() -> Dict[str, object]:
    """Model 3: Durable Execution / Super-step Checkpoint recovery vs restart-from-step-1.

    Baseline: 20-step agent trajectory (S_0 = 4,000, Delta = 1,500, O = 300),
    wall-clock per step t_step = 4.0 s (2.5 s LLM + 1.5 s tool),
    sync Postgres checkpoint overhead t_ckpt = 0.025 s (25 ms) per step.
    Crash occurs mid-step c in {5, 10, 15, 19}.
      - No checkpoint: steps 1..c must be re-executed from scratch (wasted work = steps 1..c).
      - Sync super-step checkpoint: steps 1..c-1 are replayed from Event History / checkpointer
        at 0 LLM cost; only step c is retried (using idempotency key for side effects).
        Extra overhead across 20 steps = 20 * 0.025 s = 0.50 s.
    Also compute expected cost multiplier for a 20-step workflow under per-step worker crash rate
    q_crash in {0.005, 0.01, 0.02, 0.05}.
    """
    s0 = 4_000
    out_step = 300
    delta = 1_500
    t_step = 4.0
    t_ckpt = 0.025
    k_total = 20

    p_in = 3.00 / 1e6
    p_out = 15.00 / 1e6
    p_w5 = 3.75 / 1e6
    p_read = 0.30 / 1e6

    def step_cost_uncached(i: int) -> float:
        return (s0 + (i - 1) * delta) * p_in + out_step * p_out

    def step_cost_cached(i: int) -> float:
        if i == 1:
            return s0 * p_w5 + out_step * p_out
        prev = s0 + (i - 2) * delta
        return prev * p_read + delta * p_w5 + out_step * p_out

    base_uncached = sum(step_cost_uncached(i) for i in range(1, k_total + 1))
    base_cached = sum(step_cost_cached(i) for i in range(1, k_total + 1))
    base_time = k_total * t_step  # 80.0 s

    crash_rows = []
    for c in [5, 10, 15, 19]:
        # Restart from step 1 wastes steps 1..c
        waste_steps_no = c
        waste_time_no = c * t_step
        waste_tok_no = sum(s0 + (i - 1) * delta for i in range(1, c + 1))
        waste_uncached_no = sum(step_cost_uncached(i) for i in range(1, c + 1))
        waste_cached_no = sum(step_cost_cached(i) for i in range(1, c + 1))

        # Resume from checkpoint c-1 only retries step c (+ 0.5s total ckpt overhead across run)
        # Note: if crash happens after >5 min downtime, first resumed step re-writes prefix at 1.25x,
        # while fast worker failover (<5 min) hits 5-min cache. We compute fast-failover (hot cache)
        # and cold-cache resume explicitly.
        waste_time_ckpt = t_step + k_total * t_ckpt
        waste_tok_ckpt = s0 + (c - 1) * delta
        waste_uncached_ckpt = step_cost_uncached(c)
        waste_cached_ckpt_hot = step_cost_cached(c)
        waste_cached_ckpt_cold = (s0 + (c - 1) * delta) * p_w5 + out_step * p_out

        crash_rows.append(
            {
                "c": c,
                "waste_steps_no": waste_steps_no,
                "waste_time_no": waste_time_no,
                "waste_tok_no": waste_tok_no,
                "waste_uncached_no": waste_uncached_no,
                "waste_cached_no": waste_cached_no,
                "waste_time_ckpt": waste_time_ckpt,
                "waste_tok_ckpt": waste_tok_ckpt,
                "waste_uncached_ckpt": waste_uncached_ckpt,
                "waste_cached_ckpt_hot": waste_cached_ckpt_hot,
                "waste_cached_ckpt_cold": waste_cached_ckpt_cold,
                "time_saved_pct": (1.0 - waste_time_ckpt / waste_time_no) * 100.0,
                "cost_saved_uncached_pct": (1.0 - waste_uncached_ckpt / waste_uncached_no) * 100.0,
            }
        )

    # Expected total step executions to complete K=20 steps under per-step crash probability q:
    # - Without checkpoint (restart from step 1 on any step crash):
    #   Let p = 1 - q. E[attempts to reach K consecutive successes] = (1 - p^K) / (p^K * (1 - p))
    #   Wait: standard formula for expected steps executed until K consecutive successes:
    #   On each attempt starting from step 1, either succeeds all K steps (w.p. p^K, taking K steps)
    #   or fails at step j in 1..K (w.p. p^{j-1} q, taking j steps) and restarts.
    #   E[N] = (1 - p^K) / (q * p^K)  (verify: K=1 => (1-p)/(q*p) = 1/p, wait: for K=1, E[N]=1/p!
    #   Let's double-check: E[N] = sum_{j=1}^K j p^{j-1} q + K p^K + (1 - p^K) E[N]
    #   => p^K E[N] = sum_{j=1}^K p^{j-1} = (1 - p^K) / (1 - p) = (1 - p^K) / q
    #   => E[N] = (1 - p^K) / (q * p^K). For K=1: (1 - p)/(q*p) = q/(q*p) = 1/p. Exact!)
    # - With checkpoint (each step independently retried until success):
    #   E[N_ckpt] = K / p = K / (1 - q).
    expected_rows = []
    for q in [0.005, 0.01, 0.02, 0.05]:
        p = 1.0 - q
        e_steps_no = (1.0 - p ** k_total) / (q * (p ** k_total))
        e_steps_ckpt = k_total / p
        expected_rows.append(
            {
                "q": q,
                "p_zero_crash": p ** k_total,
                "e_steps_no": e_steps_no,
                "mult_no": e_steps_no / k_total,
                "e_steps_ckpt": e_steps_ckpt,
                "mult_ckpt": e_steps_ckpt / k_total,
                "ratio_no_over_ckpt": e_steps_no / e_steps_ckpt,
            }
        )

    return {
        "base_uncached": base_uncached,
        "base_cached": base_cached,
        "base_time": base_time,
        "crash_rows": crash_rows,
        "expected_rows": expected_rows,
    }


def sandbox_warm_pool_queueing() -> Dict[str, object]:
    """Model 4: Sandbox warm-pool sizing under bursty Agent concurrency & zombie accumulation.

    Parameters (grounded in Firecracker <=125 ms VMM boot, ~800 ms end-to-end control-plane
    cold start, 20 ms warm-pool lease claim, 512 MiB guest RAM limit / 128 MiB idle CoW RSS):
      - Steady arrival rate: lambda_base = 8.0 sandboxes/s
      - Mean hold time: H = 12.0 s -> steady active sandboxes = 96
      - Burst scenario: 3x surge (lambda_burst = 24.0 sandboxes/s) for D = 15.0 s (360 arrivals)
      - Cluster cold-boot replenish capacity: R_boot = 16.0 microVMs/s (8 hosts * 2/s steady pipeline,
        or parallel boot pipeline with T_cold = 800 ms and concurrency C_boot = 13 -> ~16.25/s;
        we use exact discrete-event pool with C_boot = 12 concurrent boot slots, T_cold = 0.80 s,
        giving exact max boot throughput R_boot = 12 / 0.80 = 15.0 VMs/s).
      - Warm claim latency: T_warm = 20 ms.
      - Idle warm sandbox host RSS (CoW snapshot): 128 MiB; nominal guest RAM quota: 512 MiB.
    """
    lambda_base = 8.0
    hold_time = 12.0
    active_steady = lambda_base * hold_time  # 96

    lambda_burst = 24.0
    burst_dur = 15.0
    n_burst = int(lambda_burst * burst_dur)  # 360 arrivals at t = i / 24.0 s
    t_warm_ms = 20.0
    t_cold_s = 0.80  # 800 ms end-to-end cold start
    c_boot = 12  # concurrent boot slots across cluster -> R_boot = 15.0 VMs/s
    r_boot = c_boot / t_cold_s  # 15.0 VMs/s
    rss_warm_mib = 128.0
    quota_mib = 512.0

    def sim_burst(pool_target: int) -> Dict[str, object]:
        # Deterministic uniform arrivals during 15 s burst: t_arr = i / 24.0 for i in 0..359
        # Initially warm pool holds `pool_target` ready sandboxes, all c_boot boot slots idle.
        # Whenever warm pool < pool_target (or a request is waiting), idle boot slots start booting
        # a new microVM taking t_cold_s = 0.80 s.
        import heapq

        warm_avail = pool_target
        # Min-heap of boot slot completion times for currently active boots
        boot_finish: List[float] = []
        # Requests waiting for a cold-booted sandbox: list of arrival times
        wait_q: List[float] = []
        latencies_ms: List[float] = []
        warm_hits = 0
        cold_misses = 0

        # Arrival times
        arrivals = [i / lambda_burst for i in range(n_burst)]
        arr_idx = 0

        def start_boots(now: float) -> None:
            nonlocal warm_avail
            # Number of VMs needed to satisfy waiters + refill pool to target
            in_flight = len(boot_finish)
            deficit = len(wait_q) + max(0, pool_target - warm_avail) - in_flight
            while deficit > 0 and len(boot_finish) < c_boot:
                heapq.heappush(boot_finish, now + t_cold_s)
                deficit -= 1

        while arr_idx < n_burst or wait_q:
            next_arr = arrivals[arr_idx] if arr_idx < n_burst else float("inf")
            next_boot = boot_finish[0] if boot_finish else float("inf")

            if next_boot <= next_arr:
                now = heapq.heappop(boot_finish)
                if wait_q:
                    t_a = wait_q.pop(0)
                    latencies_ms.append((now - t_a) * 1000.0 + t_warm_ms)
                else:
                    warm_avail += 1
                start_boots(now)
            else:
                now = next_arr
                arr_idx += 1
                if warm_avail > 0:
                    warm_avail -= 1
                    warm_hits += 1
                    latencies_ms.append(t_warm_ms)
                else:
                    cold_misses += 1
                    wait_q.append(now)
                start_boots(now)

        lat_sorted = sorted(latencies_ms)
        def pct(p: float) -> float:
            idx = min(len(lat_sorted) - 1, max(0, math.ceil(p * len(lat_sorted)) - 1))
            return lat_sorted[idx]

        return {
            "pool": pool_target,
            "warm_hits": warm_hits,
            "cold_misses": cold_misses,
            "warm_hit_pct": warm_hits / n_burst * 100.0,
            "p50_ms": pct(0.50),
            "p95_ms": pct(0.95),
            "p99_ms": pct(0.99),
            "max_ms": lat_sorted[-1],
            "idle_rss_gib": pool_target * rss_warm_mib / 1024.0,
            "quota_gib": pool_target * quota_mib / 1024.0,
        }

    pool_sizes = [0, 30, 60, 100, 140, 180]
    pool_rows = [sim_burst(w) for w in pool_sizes]

    # Zombie / leaked sandbox accumulation (Little's Law: L_zombie = lambda_leak * TTL)
    # Assume 2% leak rate on lambda_base = 8.0/s => lambda_leak = 0.16 leaked sandboxes/s
    leak_rate = 0.02
    lambda_leak = lambda_base * leak_rate  # 0.16 /s
    zombie_rows = []
    for label, ttl_s in [
        ("无心跳回收 (24h Pro 上限)", 86_400),
        ("默认 1h Hobby 上限", 3_600),
        ("硬 TTL 300 s (5 min)", 300),
        ("硬 TTL + 60 s 心跳收割", 60),
    ]:
        z_cnt = lambda_leak * ttl_s
        z_ram_gib = z_cnt * quota_mib / 1024.0
        zombie_rows.append(
            {
                "label": label,
                "ttl_s": ttl_s,
                "zombies": z_cnt,
                "ram_gib": z_ram_gib,
            }
        )

    return {
        "params": {
            "lambda_base": lambda_base,
            "hold_time": hold_time,
            "active_steady": active_steady,
            "lambda_burst": lambda_burst,
            "burst_dur": burst_dur,
            "n_burst": n_burst,
            "t_warm_ms": t_warm_ms,
            "t_cold_ms": t_cold_s * 1000.0,
            "c_boot": c_boot,
            "r_boot": r_boot,
        },
        "pool_rows": pool_rows,
        "zombie_rows": zombie_rows,
    }


def main() -> None:
    print("=== MODEL 1: SERIAL RELIABILITY & RETRY ===")
    m1 = serial_reliability_and_retry()
    print(f"{'p':>5} {'k':>3} | {'P_no':>7} {'E[c]':>6} {'c/suc':>6} | {'P_r1':>7} {'E[c]':>6} {'c/suc':>6} | {'P_corr':>7} {'E[c]':>6} {'c/suc':>6}")
    for r in m1["rows"]:
        print(
            f"{r['p']*100:4.0f}% {r['k']:3d} | "
            f"{r['p_no']*100:6.2f}% {r['e_calls_no']:6.2f} {r['cps_no']:6.2f} | "
            f"{r['p_r1']*100:6.2f}% {r['e_calls_r1']:6.2f} {r['cps_r1']:6.2f} | "
            f"{r['p_e2e_corr']*100:6.2f}% {r['e_calls_corr']:6.2f} {r['cps_corr']:6.2f}"
        )

    print("\n=== MODEL 2: QUADRATIC CONTEXT TOKENS & PROMPT CACHING ===")
    m2 = quadratic_context_tokens_and_cost()
    print(f"{'k':>3} {'FinalCtx':>9} {'CumIn':>10} {'CumOut':>7} | {'Uncached$':>9} {'5mCache$':>9} {'1hCache$':>9} {'Busted$':>9} {'Cap16K$':>9} | {'InSave%':>7} {'TotSave%':>8}")
    for r in m2["rows"]:
        print(
            f"{r['k']:3d} {r['final_ctx']:9,d} {r['t_in']:10,d} {r['t_out']:7,d} | "
            f"{r['cost_uncached']:9.4f} {r['cost_c5']:9.4f} {r['cost_c1h']:9.4f} {r['cost_busted']:9.4f} {r['cost_cap_uncached']:9.4f} | "
            f"{r['savings_in_pct']:6.1f}% {r['savings_total_pct']:7.1f}%"
        )

    print("\n--- Runaway Loop Limits (128K context cap) ---")
    print(f"{'k_lim':>6} {'CumIn':>14} {'CumOut':>10} {'NoCache$':>10} {'5mCache+Slide$':>15} {'SlideSteps':>10}")
    for r in m2["runaway_rows"]:
        print(
            f"{r['k_lim']:6,d} {r['t_in_win']:14,d} {r['t_out_win']:10,d} "
            f"{r['cost_no_cache']:10.2f} {r['cost_c5_slide']:15.2f} {r['n_slide']:10,d}"
        )

    print("\n=== MODEL 3: CHECKPOINT RECOVERY VS RESTART ===")
    m3 = checkpoint_recovery_savings()
    print(f"Baseline 20-step run: uncached=${m3['base_uncached']:.4f}, 5m_cached=${m3['base_cached']:.4f}, wall={m3['base_time']:.1f}s")
    print(f"{'c':>3} | {'NoCkptTok':>10} {'NoCkpt$':>8} {'NoCkpt5m$':>9} {'NoTime':>7} | {'CkptTok':>8} {'Ckpt$':>8} {'Hot5m$':>8} {'Cold5m$':>8} {'CkptT':>6} | {'CostSav%':>8} {'TimeSav%':>8}")
    for r in m3["crash_rows"]:
        print(
            f"{r['c']:3d} | {r['waste_tok_no']:10,d} {r['waste_uncached_no']:8.4f} {r['waste_cached_no']:9.4f} {r['waste_time_no']:6.1f}s | "
            f"{r['waste_tok_ckpt']:8,d} {r['waste_uncached_ckpt']:8.4f} {r['waste_cached_ckpt_hot']:8.4f} {r['waste_cached_ckpt_cold']:8.4f} {r['waste_time_ckpt']:5.1f}s | "
            f"{r['cost_saved_uncached_pct']:7.1f}% {r['time_saved_pct']:7.1f}%"
        )
    print("\n--- Expected Step Executions to Finish 20-Step Run under Per-Step Crash Rate q ---")
    for r in m3["expected_rows"]:
        print(
            f"q={r['q']*100:4.1f}% | P(0 crash)={r['p_zero_crash']*100:5.1f}% | "
            f"NoCkpt={r['e_steps_no']:6.2f} ({r['mult_no']:.2f}x) | "
            f"Ckpt={r['e_steps_ckpt']:5.2f} ({r['mult_ckpt']:.2f}x) | ratio={r['ratio_no_over_ckpt']:.2f}x"
        )

    print("\n=== MODEL 4: SANDBOX WARM POOL & ZOMBIE ACCUMULATION ===")
    m4 = sandbox_warm_pool_queueing()
    print(f"Steady: lambda={m4['params']['lambda_base']}/s, hold={m4['params']['hold_time']}s -> {m4['params']['active_steady']:.0f} active")
    print(f"Burst: {m4['params']['lambda_burst']}/s x {m4['params']['burst_dur']}s = {m4['params']['n_burst']} reqs, R_boot={m4['params']['r_boot']}/s (C={m4['params']['c_boot']}, T_cold={m4['params']['t_cold_ms']:.0f}ms)")
    print(f"{'Pool':>5} {'Hits':>5} {'Miss':>5} {'Hit%':>6} | {'P50ms':>7} {'P95ms':>7} {'P99ms':>7} {'Maxms':>7} | {'IdleRSS':>8} {'QuotaRAM':>9}")
    for r in m4["pool_rows"]:
        print(
            f"{r['pool']:5d} {r['warm_hits']:5d} {r['cold_misses']:5d} {r['warm_hit_pct']:5.1f}% | "
            f"{r['p50_ms']:7.1f} {r['p95_ms']:7.1f} {r['p99_ms']:7.1f} {r['max_ms']:7.1f} | "
            f"{r['idle_rss_gib']:6.2f}Gi {r['quota_gib']:7.2f}Gi"
        )
    print("\n--- Zombie Sandbox Accumulation (lambda=8/s, 2% leak => 0.16/s, 512 MiB quota) ---")
    for r in m4["zombie_rows"]:
        print(f"{r['label']:<28} TTL={r['ttl_s']:6d}s | zombies={r['zombies']:9.1f} | leaked RAM={r['ram_gib']:8.2f} GiB")


if __name__ == "__main__":
    main()
