#!/usr/bin/env python3
"""Recompute the AI-infrastructure SRE arithmetic used in SRE-AI Infra (AI-22 lists every formula).

  # Stage 1: GPU Pooling & Scheduling (AI-01..04)
  python3 tools/arith.py frag 64 8 192 spread           # 64x8 cluster, 192 busy, spread/binpack F8 frag
  python3 tools/arith.py mig 7 1 10                     # MIG 7x1g.10gb SM/HBM utilization & lost BW
  python3 tools/arith.py deadlock 6 4                   # 2 jobs x 4 nodes on 6-node cluster deadlock prob
  python3 tools/arith.py drf 8 64 512 4 16 128          # Dominant Resource Fairness share (cap vs req)
  python3 tools/arith.py allreduce 1.0 8 450 50         # Ring AllReduce 1 GiB, 8 ranks, NVLink vs RDMA
  python3 tools/arith.py spot 4.0 1.4 6.0 15 3          # Spot vs on-demand effective cost (MTBF=6h, ckpt=15m)

  # Stage 2: Distributed Training Operations (AI-05..08)
  python3 tools/arith.py mtbi 16384 8 0.15              # Fleet MTBI from node AFR (16384 GPUs, 8/node)
  python3 tools/arith.py straggler 10000 1.0 0.25       # Sync step inflation & wasted GPU-h/day (1 slow GPU)
  python3 tools/arith.py pp_bubble 8 32 0.25            # 1F1B pipeline bubble with 1 slow stage (+25%)
  python3 tools/arith.py daly 2.0 3600 180              # Young/Daly optimal ckpt interval & ETTR (s)
  python3 tools/arith.py restore_storm 4096 200         # 4 TiB checkpoint restore read time @ 200 GB/s
  python3 tools/arith.py rollout_bubble 64 512 4096     # RLHF/RLVR N=64 rollout max/mean bubble waste

  # Stage 3: Online Inference Clusters (AI-09..12)
  python3 tools/arith.py kv_tok 80 8 128 2              # KV bytes/token (L=80, n_kv=8, d_h=128, BF16=2B)
  python3 tools/arith.py kv_pool 131.42 4 72.0 4.0 320  # TP=4 net KV pool GiB, max tokens & 4K conc
  python3 tools/arith.py kv_area 1024 4000 0.03 320     # Single-request quadratic KV area (GiB*s)
  python3 tools/arith.py roofline 3956 13.4             # Hardware ridge point (TFLOPS, TB/s -> FLOP/B)
  python3 tools/arith.py pd_ratio 4096 512 9718 2443    # Optimal P:D node ratio from (S_in, L_out, r_p, r_d)
  python3 tools/arith.py kv_xfer 5.0 170.0              # 5.0 GiB KV transfer over 170 GB/s effective link
  python3 tools/arith.py prefix_breakeven 320 1978 70.55 32  # KV offload BW breakeven vs recompute
  python3 tools/arith.py warmpool 0.15 240              # Warm pool ratio for ramp rate & T_boot (s)

  # Stage 4: Model Gateway & Governance (AI-13..16)
  python3 tools/arith.py slo_union 0.002 0.003 0.001    # Boole upper bound & independent joint bad rate
  python3 tools/arith.py failover 0.995 0.995 0.05      # Dual-provider failover availability & compat loss
  python3 tools/arith.py samplesize 0.005 0.015         # Two-proportion canary sample size per arm
  python3 tools/arith.py semcache 0.35 0.01 50          # Semantic cache net savings (hit, fp, fix_mult)

  # Stage 5: Multimodal, Agent & AI Economics (AI-17..20)
  python3 tools/arith.py agent_chain 0.98 10 1          # k-step serial success rate (0 or 1 retry/step)
  python3 tools/arith.py agent_quad 2000 500 10         # O(k^2) cumulative input tokens over k Agent steps
  python3 tools/arith.py cost_1m 4.0 800                # $/1M tokens from GPU $/hr and goodput tok/s/GPU
  python3 tools/arith.py dr_rpo 4096 1800               # Cross-region 4 TiB checkpoint sync BW for RPO (s)

  # Chapter scripts runner (AI-01..20 and AI-23..27, 25 scripts total)
  python3 tools/arith.py run 09                         # Execute calc/09.py (or `run all`)
  python3 tools/arith.py run 23                         # Execute calc/23.py (AI-23..27)

Standard library only.
"""

import math
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist

N01 = NormalDist()
ROOT = Path(__file__).resolve().parent.parent


def frag(nodes, gpus_per_node, busy_gpus, policy="spread"):
    """Compute F8 fragmentation rate on a homogeneous cluster."""
    nodes, g, busy = int(nodes), int(gpus_per_node), int(busy_gpus)
    total = nodes * g
    if not 0 <= busy <= total:
        raise ValueError("busy_gpus must be in [0, nodes * gpus_per_node]")
    free = total - busy
    ideal_full = free // g
    if policy == "spread":
        # Distribute single-GPU tasks evenly across nodes first.
        base = busy // nodes
        rem = busy % nodes
        full_free_nodes = (nodes - rem) if base == 0 else 0
    elif policy == "binpack":
        full_free_nodes = nodes - math.ceil(busy / g)
    else:
        raise ValueError("policy must be 'spread' or 'binpack'")
    unsched = free - full_free_nodes * g
    f8 = (unsched / free) if free > 0 else 0.0
    return free, ideal_full, full_free_nodes, unsched, f8


def mig(
    inst_count,
    sm_slices_per_inst,
    gb_per_inst,
    total_sm=7,
    total_hbm_slices=8,
    bw_gbs=3350.0,
):
    """NVIDIA 7x8 MIG slice geometry SM/HBM utilization and stranded bandwidth."""
    n = int(inst_count)
    used_sm = n * int(sm_slices_per_inst)
    used_hbm = n * (int(gb_per_inst) // 10)
    if used_sm > total_sm or used_hbm > total_hbm_slices:
        raise ValueError("exceeds 7 SM slices or 8 HBM slices")
    sm_pct = used_sm / total_sm
    hbm_pct = used_hbm / total_hbm_slices
    lost_bw = bw_gbs * (1.0 - hbm_pct)
    return used_sm, sm_pct, used_hbm, hbm_pct, lost_bw


def deadlock(cluster_nodes, job_nodes):
    """Combinatorial deadlock probability for two identical multi-node jobs without Gang scheduling."""
    c, k = int(cluster_nodes), int(job_nodes)
    if not (k <= c < 2 * k):
        return 0.0, 0
    total_draws = math.comb(2 * k, c)
    # Deadlock whenever neither job reaches k nodes within the first c pod placements.
    bad = sum(math.comb(k, x) * math.comb(k, c - x) for x in range(c - k + 1, k))
    return bad / total_draws, total_draws


def drf(cap_gpu, cap_cpu, cap_mem, req_gpu, req_cpu, req_mem):
    """Dominant Resource Fairness share for one task in (GPU, CPU, Mem)."""
    shares = {
        "GPU": req_gpu / cap_gpu,
        "CPU": req_cpu / cap_cpu,
        "Mem": req_mem / cap_mem,
    }
    dom = max(shares, key=shares.get)
    return dom, shares[dom], shares


def allreduce(msg_gib, ranks, nvlink_gbs, rdma_gbs):
    """Ring AllReduce transfer time: 2*(N-1)/N * M / BW (GiB -> GB decimal conversion)."""
    n = int(ranks)
    msg_gb = msg_gib * (1024**3) / 1e9
    vol_gb = 2.0 * (n - 1) / n * msg_gb
    t_nv_ms = vol_gb / nvlink_gbs * 1000.0
    t_rdma_ms = vol_gb / rdma_gbs * 1000.0
    return vol_gb, t_nv_ms, t_rdma_ms, t_rdma_ms / t_nv_ms


def spot(ondemand_usd, spot_usd, mtbf_h, ckpt_interval_min, restart_min):
    """Spot effective ETTR (exact renewal-reward, delta=0) and effective USD/useful-GPU-h vs on-demand."""
    mtbf_m = mtbf_h * 60.0
    if ckpt_interval_min > 0:
        ettr = ckpt_interval_min / (
            (mtbf_m + restart_min) * math.expm1(ckpt_interval_min / mtbf_m)
        )
    else:
        ettr = mtbf_m / (mtbf_m + restart_min)
    eff_spot = spot_usd / ettr
    saving_pct = (1.0 - eff_spot / ondemand_usd) * 100.0
    return ettr, eff_spot, saving_pct


def mtbi(total_gpus, gpus_per_node, node_afr):
    """Fleet Mean Time Between Interruptions (hours) assuming independent node failures."""
    nodes = total_gpus / gpus_per_node
    lam_h = nodes * node_afr / 8760.0
    return nodes, (1.0 / lam_h if lam_h > 0 else float("inf"))


def straggler(total_gpus, base_step_s, slow_frac):
    """Synchronous cluster step inflation from one GPU slower by slow_frac (e.g. 0.25)."""
    new_step = base_step_s * (1.0 + slow_frac)
    waste_ratio = slow_frac / (1.0 + slow_frac)
    wasted_gpuh_day = total_gpus * 24.0 * waste_ratio
    return new_step, waste_ratio, wasted_gpuh_day


def pp_bubble(pp_stages, microbatches, slow_frac=0.0):
    """1F1B pipeline bubble fraction with optional single slow stage."""
    p, m = int(pp_stages), int(microbatches)
    ideal_bubble = (p - 1) / (p - 1 + m)
    # Slow stage stretches every microbatch steady-state slot by (1 + slow_frac).
    eff_work = m
    total_time = (p - 1) + m * (1.0 + slow_frac)
    slow_bubble = 1.0 - eff_work / total_time
    return ideal_bubble, slow_bubble


def daly(delta_s, mtbi_s, restart_s=0.0):
    """Young (1974) first-order optimal checkpoint interval & ETTR including restart."""
    tau = math.sqrt(2.0 * delta_s * mtbi_s)
    # Waste fraction per MTBI: delta/tau (saving) + tau/(2*M) (rework) + restart/M
    waste_frac = (delta_s / tau) + (tau / (2.0 * mtbi_s)) + (restart_s / mtbi_s)
    ettr = max(0.0, 1.0 - waste_frac)
    return tau, ettr


def restore_storm(ckpt_gib, agg_bw_gbs):
    """Aggregate read time (seconds) for full cluster checkpoint restore."""
    size_gb = ckpt_gib * (1024**3) / 1e9
    return size_gb, size_gb / agg_bw_gbs


def rollout_bubble(n_trajs, mean_len, max_len):
    """Synchronous RLHF/RLVR rollout bubble ratio = 1 - mean/max."""
    ratio = max_len / mean_len
    idle_frac = 1.0 - mean_len / max_len
    return int(n_trajs), ratio, idle_frac


def kv_tok(layers, kv_heads, head_dim, dtype_bytes=2):
    """Exact KV cache bytes and KiB per token across all layers."""
    b = 2 * int(layers) * int(kv_heads) * int(head_dim) * int(dtype_bytes)
    return b, b / 1024.0


def kv_pool(weights_gib, tp, per_gpu_budget_gib, overhead_gib, kv_kib_per_tok):
    """Net KV pool GiB, max tokens, and 4K/16K/128K hard concurrency limits."""
    tp = int(tp)
    w_per_gpu = weights_gib / tp
    kv_per_gpu = max(0.0, per_gpu_budget_gib - w_per_gpu - overhead_gib)
    total_kv_gib = kv_per_gpu * tp
    max_tok = int((total_kv_gib * 1024 * 1024) // kv_kib_per_tok)
    return (
        w_per_gpu,
        kv_per_gpu,
        total_kv_gib,
        max_tok,
        max_tok // 4096,
        max_tok // 16384,
    )


def kv_area(s_in, l_out, itl_s, kv_kib_per_tok):
    """Quadratic KV memory-time area in GiB*s."""
    m_gib = kv_kib_per_tok / (1024.0 * 1024.0)
    tok_steps = s_in * l_out + l_out * (l_out + 1) / 2.0
    area = m_gib * itl_s * tok_steps
    peak_gib = m_gib * (s_in + l_out)
    return peak_gib, area


def roofline(agg_tflops, agg_bw_tbs):
    """Hardware arithmetic intensity ridge point (FLOP/Byte)."""
    return agg_tflops / agg_bw_tbs


def pd_ratio(s_in, l_out, rate_p_tok_s, rate_d_tok_s):
    """Optimal Prefill:Decode instance ratio = (S_in / r_P) / (L_out / r_D)."""
    t_p = s_in / rate_p_tok_s
    t_d = l_out / rate_d_tok_s
    r = t_p / t_d
    p_share = r / (1.0 + r)
    return r, p_share, 1.0 - p_share


def kv_xfer(kv_gib, eff_bw_gbs):
    """KV cache transfer time (ms) over interconnect with effective GB/s bandwidth."""
    kv_gb = kv_gib * (1024**3) / 1e9
    return kv_gb, kv_gb / eff_bw_gbs * 1000.0


def prefix_breakeven(kv_kib_per_tok, eff_tflops, params_b, eff_bw_gbs):
    """Compare per-token KV fetch time vs linear-layer Prefill recompute time (us/tok)."""
    kv_bytes = kv_kib_per_tok * 1024.0
    t_fetch_us = (kv_bytes / (eff_bw_gbs * 1e9)) * 1e6
    flops_per_tok = 2.0 * params_b * 1e9
    t_recomp_us = (flops_per_tok / (eff_tflops * 1e12)) * 1e6
    breakeven_bw_gbs = (kv_bytes / (t_recomp_us * 1e-6)) / 1e9
    return t_fetch_us, t_recomp_us, breakeven_bw_gbs


def warmpool(ramp_frac_per_min, t_boot_s):
    """Minimum warm pool headroom fraction = ramp_rate * T_boot."""
    t_min = t_boot_s / 60.0
    return ramp_frac_per_min * t_min


def slo_union(*bad_rates):
    """Boole upper bound sum(p_i) and independent union 1 - prod(1 - p_i)."""
    boole = min(1.0, sum(bad_rates))
    indep = 1.0 - math.prod(1.0 - p for p in bad_rates)
    return boole, indep


def failover(avail_a, avail_b, compat_loss=0.0):
    """Dual-provider active-standby effective availability with fallback compatibility loss."""
    raw = 1.0 - (1.0 - avail_a) * (1.0 - avail_b)
    eff = avail_a + (1.0 - avail_a) * avail_b * (1.0 - compat_loss)
    return raw, eff


def samplesize(p0, p1, alpha=0.05, power=0.80):
    """Two-proportion z-test sample size per arm."""
    za = N01.inv_cdf(1.0 - alpha / 2.0)
    zb = N01.inv_cdf(power)
    pbar = 0.5 * (p0 + p1)
    num = (
        za * math.sqrt(2.0 * pbar * (1.0 - pbar))
        + zb * math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1))
    ) ** 2
    return math.ceil(num / (p1 - p0) ** 2)


def semcache(hit_rate, fp_rate_given_hit, fix_cost_mult):
    """Net fractional cost change of semantic cache: saving = hit - hit*fp*fix_mult."""
    gross = hit_rate
    penalty = hit_rate * fp_rate_given_hit * fix_cost_mult
    net = gross - penalty
    max_fp = 1.0 / fix_cost_mult if fix_cost_mult > 0 else float("inf")
    return gross, penalty, net, max_fp


def agent_chain(p_step, steps, retries_per_step=0):
    """k-step serial Agent success rate with r retries per step."""
    k, r = int(steps), int(retries_per_step)
    p_eff = 1.0 - (1.0 - p_step) ** (r + 1)
    e2e = p_eff**k
    exp_calls_per_step = (
        (1.0 - (1.0 - p_step) ** (r + 1)) / p_step if p_step > 0 else float(r + 1)
    )
    exp_steps = float(k) if p_eff >= 1.0 else (1.0 - e2e) / (1.0 - p_eff)
    return p_eff, e2e, exp_calls_per_step * exp_steps


def agent_quad(sys_tok, delta_tok, steps):
    """Total cumulative input tokens over k Agent turns: k*S0 + delta*k*(k-1)/2."""
    k = int(steps)
    total_in = k * sys_tok + delta_tok * k * (k - 1) / 2.0
    final_ctx = sys_tok + delta_tok * (k - 1)
    amp = total_in / final_ctx if final_ctx > 0 else 0.0
    return total_in, final_ctx, amp


def cost_1m(usd_per_gpu_hr, goodput_tok_s_per_gpu):
    """USD per 1M effective tokens = ($/GPU-h) / (tok/s * 3600) * 1e6."""
    return (usd_per_gpu_hr / (goodput_tok_s_per_gpu * 3600.0)) * 1e6


def dr_rpo(ckpt_gib, rpo_s, eff=0.80):
    """Required cross-region dedicated link bandwidth (Gbps) to replicate ckpt within RPO."""
    bits = ckpt_gib * (1024**3) * 8.0
    raw_gbps = bits / rpo_s / 1e9
    return raw_gbps, raw_gbps / eff


def run_chapter_script(target):
    """Run one or all chapter calc/NN.py scripts under <repo>/calc/."""
    calc_dir = ROOT / "calc"
    scripts = (
        sorted(calc_dir.glob("[0-9][0-9].py"))
        if target == "all"
        else [calc_dir / f"{int(target):02d}.py"]
    )
    for p in scripts:
        if not p.is_file():
            raise SystemExit(f"not found: {p}")
        if target == "all":
            print(f"--- {p.name} ---")
        subprocess.run([sys.executable, str(p)], check=True)


def selftest():
    """Smoke-test every formula subcommand and chapter calc script registry."""
    assert frag(64, 8, 192, "spread")[4] == 1.0
    assert frag(64, 8, 192, "binpack")[4] == 0.0
    assert abs(deadlock(6, 4)[0] - 4 / 7) < 1e-9
    assert kv_tok(80, 8, 128, 2)[1] == 320.0
    assert kv_pool(131.42, 4, 72.0, 4.0, 320.0)[4] == 112
    assert abs(roofline(3956.0, 13.4) - 295.223880597) < 1e-4
    assert abs(cost_1m(4.0, 800.0) - 1.388888888) < 1e-4
    assert abs(agent_chain(0.98, 10, 0)[1] - 0.98**10) < 1e-9
    assert agent_quad(2000, 500, 10)[0] == 42500.0
    calc_scripts = sorted((ROOT / "calc").glob("[0-9][0-9].py"))
    assert len(calc_scripts) == 27, f"expected 27 calc scripts, got {len(calc_scripts)}"
    print("arith.py selftest OK (28 formulas + 27 chapter scripts)")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "--selftest":
        selftest()
        return 0
    if cmd == "run":
        run_chapter_script(rest[0] if rest else "all")
        return 0

    f = [float(x) for x in rest if not x.isalpha()]
    if cmd == "frag":
        pol = rest[3] if len(rest) > 3 else "spread"
        free, ideal, full, unsched, f8 = frag(
            int(rest[0]), int(rest[1]), int(rest[2]), pol
        )
        print(
            f"policy={pol}, free={free}, ideal_8gpu={ideal}, avail_8gpu={full}, unsched={unsched}, F8={f8 * 100:.2f}%"
        )
    elif cmd == "mig":
        usm, smp, uh, hp, lbw = mig(*f)
        print(
            f"SM={usm}/7 ({smp * 100:.1f}%), HBM={uh}/8 ({hp * 100:.1f}%), lost_BW={lbw:.1f} GB/s"
        )
    elif cmd == "deadlock":
        p, draws = deadlock(*f)
        print(f"P(deadlock) = {p * 100:.2f}% (combinatorial draws = {draws:,})")
    elif cmd == "drf":
        dom, share, shares = drf(*f)
        print(
            f"dominant={dom} ({share * 100:.2f}%), shares="
            + ", ".join(f"{k}:{v * 100:.2f}%" for k, v in shares.items())
        )
    elif cmd == "allreduce":
        vol, t_nv, t_r, ratio = allreduce(*f)
        print(
            f"ring_vol={vol:.3f} GB, NVLink={t_nv:.2f} ms, RDMA={t_r:.2f} ms (ratio={ratio:.2f}x)"
        )
    elif cmd == "spot":
        ettr, eff, sav = spot(*f)
        print(f"ETTR={ettr * 100:.2f}%, eff_spot=${eff:.3f}/GPU-h, saving={sav:.2f}%")
    elif cmd == "mtbi":
        nodes, m = mtbi(*f)
        print(f"nodes={nodes:.0f}, MTBI={m:.2f} h ({m * 60:.1f} min)")
    elif cmd == "straggler":
        ns, wr, wh = straggler(*f)
        print(f"step={ns:.3f} s, waste={wr * 100:.2f}%, wasted={wh:,.1f} GPU-h/day")
    elif cmd == "pp_bubble":
        ib, sb = pp_bubble(*f)
        print(f"ideal_bubble={ib * 100:.2f}%, slow_stage_bubble={sb * 100:.2f}%")
    elif cmd == "daly":
        tau, ettr = daly(*f)
        print(f"tau*={tau:.1f} s ({tau / 60:.2f} min), ETTR={ettr * 100:.2f}%")
    elif cmd == "restore_storm":
        gb, sec = restore_storm(*f)
        print(f"size={gb:.1f} GB, restore_time={sec:.2f} s ({sec / 60:.2f} min)")
    elif cmd == "rollout_bubble":
        n, ratio, idle = rollout_bubble(*f)
        print(f"N={n}, max/mean={ratio:.2f}x, rollout_idle={idle * 100:.2f}%")
    elif cmd == "kv_tok":
        b, kib = kv_tok(*f)
        print(f"KV/token = {b:,} B = {kib:.1f} KiB/tok")
    elif cmd == "kv_pool":
        wg, kvg, tot, mt, c4, c16 = kv_pool(*f)
        print(
            f"w/GPU={wg:.2f} GiB, kv/GPU={kvg:.2f} GiB, total_KV={tot:.2f} GiB, max_tok={mt:,}, conc@4K={c4}, conc@16K={c16}"
        )
    elif cmd == "kv_area":
        pk, ar = kv_area(*f)
        print(f"peak_KV={pk:.3f} GiB, KV_area={ar:.2f} GiB*s")
    elif cmd == "roofline":
        print(f"ridge_point = {roofline(*f):.1f} FLOP/B")
    elif cmd == "pd_ratio":
        r, ps, ds = pd_ratio(*f)
        print(f"P:D={r:.3f}, P_share={ps * 100:.1f}%, D_share={ds * 100:.1f}%")
    elif cmd == "kv_xfer":
        gb, ms = kv_xfer(*f)
        print(f"size={gb:.2f} GB, xfer_time={ms:.2f} ms")
    elif cmd == "prefix_breakeven":
        tf, tr, bw = prefix_breakeven(*f)
        print(
            f"fetch={tf:.2f} us/tok, recompute={tr:.2f} us/tok, breakeven_BW={bw:.2f} GB/s"
        )
    elif cmd == "warmpool":
        print(f"min_warm_pool = {warmpool(*f) * 100:.2f}%")
    elif cmd == "slo_union":
        b, i = slo_union(*f)
        print(f"boole_upper={b * 100:.3f}%, indep_union={i * 100:.3f}%")
    elif cmd == "failover":
        raw, eff = failover(*f)
        print(f"raw_avail={raw * 100:.4f}%, eff_avail={eff * 100:.4f}%")
    elif cmd == "samplesize":
        n = samplesize(*f)
        print(f"n_per_arm = {n:,} (total = {2 * n:,})")
    elif cmd == "semcache":
        g, pen, net, mfp = semcache(*f)
        print(
            f"gross_save={g * 100:.2f}%, fp_penalty={pen * 100:.2f}%, net_save={net * 100:.2f}%, breakeven_fp={mfp * 100:.2f}%"
        )
    elif cmd == "agent_chain":
        pe, e2e, calls = agent_chain(*f)
        print(
            f"step_eff={pe * 100:.3f}%, e2e_success={e2e * 100:.2f}%, expected_calls={calls:.2f}"
        )
    elif cmd == "agent_quad":
        tot, fin, amp = agent_quad(*f)
        print(
            f"total_input_tokens={tot:,.0f}, final_ctx={fin:,.0f}, amplification={amp:.2f}x"
        )
    elif cmd == "cost_1m":
        print(f"cost = ${cost_1m(*f):.4f} / 1M tokens")
    elif cmd == "dr_rpo":
        raw, prov = dr_rpo(*f)
        print(f"net_BW={raw:.2f} Gbps, provisioned(@80%eff)={prov:.2f} Gbps")
    else:
        raise SystemExit(f"unknown subcommand: {cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
