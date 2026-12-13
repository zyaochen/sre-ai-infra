#!/usr/bin/env python3
"""AI-20: GPU fleet capacity planning and multi-region disaster recovery arithmetic.

All calculations use Python standard library only and produce the exact figures
and tables referenced in book/20-gpu-fleet-capacity-planning.md.
"""

import math


HOURS_PER_YEAR = 8760
GPUS_PER_NODE = 8
# Illustrative amortized 3-year reserved / self-built TCO for an 8xH100 node:
# $4.00 / GPU-hour -> $32.00 / node-hour -> $280,320 / node-year ($35,040 / GPU-year).
ILLUSTRATIVE_USD_PER_GPU_HOUR = 4.0
ILLUSTRATIVE_USD_PER_NODE_HOUR = ILLUSTRATIVE_USD_PER_GPU_HOUR * GPUS_PER_NODE


def calc_multiregion_dr_redundancy():
    """Compare 3-region single-region-loss (N-1) GPU redundancy strategies.

    Setup (illustrative):
      - 3 active inference regions (R1, R2, R3), each requiring N = 16 nodes
        (128 GPUs) for steady peak flagship load -> 48 active nodes (384 GPUs).
      - When 1 region fails, the remaining 2 regions must absorb 16 nodes of load.
      - Light model throughput multiplier K = 4x (same hardware serves 4x traffic
        when flagship 70B degrades to an 8B lightweight model).

    Formulas:
      - Equivalent internal takeover nodes:
          N_takeover = N * ((1 - p_deg - p_api) + p_deg / K)
      - Required standby per region (symmetric 3-region fleet, 2 survivors):
          N_stby_per_region = ceil(N_takeover / 2)
      - Total standby GPUs = 3 * N_stby_per_region * GPUS_PER_NODE
      - Annual hardware redundancy cost = Total standby GPUs * USD/GPU-h * 8760
      - Annual external API spillover cost (for H_outage hours/year at multiplier M_api):
          Cost_api = (N * p_api) * USD/node-h * M_api * H_outage
    """
    regions = 3
    survivors = regions - 1
    n_active_per_region = 16  # 128 GPUs per region
    active_nodes_total = regions * n_active_per_region
    active_gpus_total = active_nodes_total * GPUS_PER_NODE
    k_light = 4.0
    api_price_mult = 2.5
    outage_hours_per_year = 24.0  # illustrative annual regional incident + drill hours

    strategies = [
        ("A: 全量 N+1 跨区热备 (0% 降档)", 0.00, 0.00),
        ("B: 20% 流量降档至 4x 轻量模型", 0.20, 0.00),
        ("C: 50% 流量降档至 4x 轻量模型", 0.50, 0.00),
        ("D: 四层保底 (40% 轻量 + 20% API 溢出)", 0.40, 0.20),
    ]

    rows = []
    for name, p_deg, p_api in strategies:
        p_flag = 1.0 - p_deg - p_api
        n_takeover_exact = n_active_per_region * (p_flag + p_deg / k_light)
        stby_per_region_exact = n_takeover_exact / survivors
        stby_per_region = math.ceil(stby_per_region_exact)
        stby_nodes_total = regions * stby_per_region
        stby_gpus_total = stby_nodes_total * GPUS_PER_NODE
        total_gpus = active_gpus_total + stby_gpus_total
        redundancy_ratio = stby_gpus_total / active_gpus_total
        hw_cost_yr = stby_gpus_total * ILLUSTRATIVE_USD_PER_GPU_HOUR * HOURS_PER_YEAR
        api_nodes = n_active_per_region * p_api
        api_cost_yr = api_nodes * ILLUSTRATIVE_USD_PER_NODE_HOUR * api_price_mult * outage_hours_per_year
        total_dr_cost_yr = hw_cost_yr + api_cost_yr
        rows.append({
            "name": name,
            "p_flag": p_flag,
            "p_deg": p_deg,
            "p_api": p_api,
            "n_takeover_exact": n_takeover_exact,
            "stby_per_region_exact": stby_per_region_exact,
            "stby_per_region": stby_per_region,
            "stby_nodes_total": stby_nodes_total,
            "stby_gpus_total": stby_gpus_total,
            "total_gpus": total_gpus,
            "redundancy_ratio": redundancy_ratio,
            "hw_cost_yr": hw_cost_yr,
            "api_cost_yr": api_cost_yr,
            "total_dr_cost_yr": total_dr_cost_yr,
        })

    # Crossover hours where Strategy D's API spillover exceeds owning 3 extra nodes (Strategy C vs D)
    # Strategy C has 15 standby nodes; Strategy D has 12 standby nodes (diff = 3 nodes = 24 GPUs)
    # Annual hardware savings of D over C:
    hw_diff_c_d = (15 - 12) * GPUS_PER_NODE * ILLUSTRATIVE_USD_PER_GPU_HOUR * HOURS_PER_YEAR
    api_hourly_d = (n_active_per_region * 0.20) * ILLUSTRATIVE_USD_PER_NODE_HOUR * api_price_mult
    crossover_hours = hw_diff_c_d / api_hourly_d

    # Sensitivity on light-model multiplier K for 20% and 50% degradation
    k_sensitivity = []
    for k in (2.0, 4.0, 8.0):
        for p_deg in (0.20, 0.50):
            nt = n_active_per_region * ((1.0 - p_deg) + p_deg / k)
            sr = math.ceil(nt / survivors)
            tot_stby_gpus = regions * sr * GPUS_PER_NODE
            cost_yr = tot_stby_gpus * ILLUSTRATIVE_USD_PER_GPU_HOUR * HOURS_PER_YEAR
            k_sensitivity.append((k, p_deg, nt, sr, tot_stby_gpus, cost_yr))

    return {
        "active_nodes_total": active_nodes_total,
        "active_gpus_total": active_gpus_total,
        "rows": rows,
        "hw_diff_c_d": hw_diff_c_d,
        "api_hourly_d": api_hourly_d,
        "crossover_hours": crossover_hours,
        "k_sensitivity": k_sensitivity,
    }


def calc_lead_time_safety_stock():
    """Derive GPU expansion trigger utilization, safety stock, and rolling reorder point.

    Formulas (extending FAC-19's deterministic trigger u* = (1 + g)^(-L)):
      - Deterministic demand after lead time L months at monthly growth g:
          D(L) = D0 * (1 + g)^L
          u_det* = (1 + g)^(-L)
      - Combined uncertainty at delivery (first-order Gaussian approximation):
          Forecast error std:      sigma_f    = c_f * D(L)
          Lead-time slip std:      sigma_slip = D(L) * ln(1 + g) * sigma_L
          Total std at delivery:   sigma_tot  = D(L) * sqrt(c_f^2 + (ln(1 + g) * sigma_L)^2)
      - Safety stock at service level z (z = 1.645 for 95%, z = 2.326 for 99%):
          SS = z * sigma_tot
      - Rolling reorder trigger capacity (existing capacity C_curr at which to place order):
          C_trigger = D(L) + SS   =>   u_eff* = D0 / (D(L) + SS)
      - Late-order shortfall if team waits until utilization hits 80% (D0 = 0.80 * C_curr):
          At delivery t + L, demand reaches D0 * (1 + g)^L while capacity is still C_curr.
          Shortfall ratio = max(0, (0.80 * (1 + g)^L - 1.0)) of C_curr.
    """
    d0 = 200.0  # current GPU demand (illustrative)
    c_f = 0.10  # 10% demand forecast residual CV at horizon
    z_95 = 1.6448536
    z_99 = 2.3263479

    grid = []
    for l_months, sigma_l in [(3, 0.75), (6, 1.5), (9, 2.0), (12, 2.5)]:
        for g in (0.05, 0.08, 0.10, 0.12):
            growth_factor = (1.0 + g) ** l_months
            u_det = 1.0 / growth_factor
            d_at_l = d0 * growth_factor
            slip_cv = math.log(1.0 + g) * sigma_l
            tot_cv = math.hypot(c_f, slip_cv)
            ss_95 = z_95 * tot_cv * d_at_l
            ss_99 = z_99 * tot_cv * d_at_l
            u_eff_95 = d0 / (d_at_l + ss_95)
            u_eff_99 = d0 / (d_at_l + ss_99)
            # If team starts ordering only when utilization hits 80% (C_curr = d0 / 0.80 = 250 GPUs):
            c_at_80 = d0 / 0.80
            shortfall_at_80 = max(0.0, d_at_l - c_at_80)
            shortfall_pct_of_demand = (shortfall_at_80 / d_at_l) * 100.0
            # Months before capacity hits 100% from 80% trigger:
            months_to_wall = math.log(1.0 / 0.80) / math.log(1.0 + g)
            starvation_months = max(0.0, l_months - months_to_wall)
            grid.append({
                "L": l_months,
                "sigma_L": sigma_l,
                "g": g,
                "growth_factor": growth_factor,
                "u_det": u_det,
                "d_at_l": d_at_l,
                "tot_cv": tot_cv,
                "ss_95": ss_95,
                "ss_99": ss_99,
                "u_eff_95": u_eff_95,
                "u_eff_99": u_eff_99,
                "shortfall_at_80": shortfall_at_80,
                "shortfall_pct": shortfall_pct_of_demand,
                "months_to_wall": months_to_wall,
                "starvation_months": starvation_months,
            })
    return {"d0": d0, "c_f": c_f, "z_95": z_95, "z_99": z_99, "grid": grid}


def calc_checkpoint_replication_bandwidth():
    """Cross-region asynchronous checkpoint replication bandwidth and elastic resume math.

    Formulas:
      - Binary TiB to Gigabits (decimal network Gbps, 1 Gbps = 10^9 bit/s):
          Bits = S_TiB * 2^40 * 8
          BW_ideal (Gbps) = Bits / (RPO_sec * 10^9)
          BW_provisioned (Gbps) = BW_ideal / eta_wan   (eta_wan = 0.80)
      - Elastic scale-down resume vs waiting for full cluster recovery:
          Cluster = 1,024 GPUs ($4.00/GPU-h -> $4,096/h).
          Outage replacement time T_wait = 72 h.
          Surviving region immediately provides 512 GPUs (50% scale) at 46% effective
          full-cluster step throughput (accounting for smaller global batch / re-warm).
          Recovered compute-hours = T_wait * 0.46; recovered value = hours * 1024 * $4.
    """
    eta_wan = 0.80
    sizes_tib = [1.0, 4.0, 16.0]
    rpo_minutes_list = [15, 30, 60, 120, 240]

    matrix = []
    for s_tib in sizes_tib:
        bits = s_tib * (1024 ** 4) * 8
        gbits = bits / 1e9
        for rpo_min in rpo_minutes_list:
            rpo_sec = rpo_min * 60
            bw_ideal = gbits / rpo_sec
            bw_prov = bw_ideal / eta_wan
            matrix.append({
                "size_tib": s_tib,
                "gbits": gbits,
                "rpo_min": rpo_min,
                "bw_ideal_gbps": bw_ideal,
                "bw_prov_gbps": bw_prov,
            })

    # Lost work value per regional failure on 1,024-GPU job
    train_gpus = 1024
    hourly_train_cost = train_gpus * ILLUSTRATIVE_USD_PER_GPU_HOUR
    lost_work_30m = hourly_train_cost * 0.5
    lost_work_2h = hourly_train_cost * 2.0

    # Elastic scale-down resume on surviving 512 GPUs over 72 h replacement window
    wait_hours = 72.0
    elastic_eff_ratio = 0.46
    recovered_equiv_hours = wait_hours * elastic_eff_ratio
    recovered_value_usd = recovered_equiv_hours * hourly_train_cost
    idle_loss_value_usd = wait_hours * hourly_train_cost

    # DiLoCo cross-region sync reference: 500x communication reduction (arXiv:2311.08105)
    # Illustrative 70B model BF16 weights = 141.11 GB (~1,128.9 Gbit) synced every H=500 steps
    # Ring AllReduce transfers ~2x model size (2 * 1,128.9 Gbit) per sync; one-way delta is 1x (0.75 Gbps)
    diloco_model_gb = 141.11
    diloco_gbits = diloco_model_gb * 8.0
    diloco_window_s = 500 * 3.0  # 1,500 s (25 min)
    diloco_oneway_gbps = diloco_gbits / diloco_window_s
    diloco_avg_gbps = (2.0 * diloco_gbits) / diloco_window_s  # same 2x ring AllReduce caliber: 1.51 Gbps
    sync_every_step_gbps = (2.0 * diloco_gbits) / 3.0  # ring all-reduce ~2x model size per 3s step

    return {
        "eta_wan": eta_wan,
        "matrix": matrix,
        "train_gpus": train_gpus,
        "hourly_train_cost": hourly_train_cost,
        "lost_work_30m": lost_work_30m,
        "lost_work_2h": lost_work_2h,
        "wait_hours": wait_hours,
        "elastic_eff_ratio": elastic_eff_ratio,
        "recovered_equiv_hours": recovered_equiv_hours,
        "recovered_value_usd": recovered_value_usd,
        "idle_loss_value_usd": idle_loss_value_usd,
        "diloco_avg_gbps": diloco_avg_gbps,
        "sync_every_step_gbps": sync_every_step_gbps,
    }


def calc_joint_buffer_pool():
    """Compare siloed training/inference GPU pools vs a homogeneous joint buffer pool.

    Illustrative workload profile (homogeneous H100 8-GPU nodes):
      - Online inference: daytime peak 320 GPUs (14 h/day), nighttime trough 144 GPUs
        (10 h/day) -> daily mean active demand = (320*14 + 144*10)/24 = 246.67 GPUs.
        Required shock buffer = 25% of peak = 80 GPUs.
      - Training / post-training: step-function bursts up to 256 GPUs, average duty
        cycle 65% across experiment cycles -> mean demand = 166.40 GPUs.
      - Siloed deployment:
          Inference pool = 320 + 80 = 400 GPUs
          Training pool  = 256 GPUs
          Total          = 656 GPUs (82 nodes)
      - Joint homogeneous buffer pool:
          Inference peak floor        = 320 GPUs (nighttime frees 176 GPUs for 10 h/day)
          Reclaimed tidal capacity    = 176 * (10/24) * (1 - 0.12 switch/ckpt overhead) = 64.53 avg GPUs
          Shared shock-absorber pool  = 80 GPUs (covers inference spike OR burst training)
          Dedicated training floor    = 176 GPUs (peak burst = 176 + 80 shared = 256 GPUs)
          Total joint fleet           = 320 + 80 + 176 = 576 GPUs (72 nodes)
          Saved GPUs                  = 80 GPUs (10 nodes, 12.2%)
    """
    inf_peak = 320
    inf_trough = 144
    day_hours = 14
    night_hours = 10
    inf_mean = (inf_peak * day_hours + inf_trough * night_hours) / 24.0
    inf_buffer = 80  # 25% of peak

    train_peak = 256
    train_duty = 0.65
    train_mean = train_peak * train_duty

    # Siloed
    silo_inf = inf_peak + inf_buffer  # 400
    silo_train = train_peak           # 256
    silo_total = silo_inf + silo_train  # 656
    silo_inf_util = inf_mean / silo_inf
    silo_train_util = train_mean / silo_train
    silo_overall_util = (inf_mean + train_mean) / silo_total
    silo_cost_yr = silo_total * ILLUSTRATIVE_USD_PER_GPU_HOUR * HOURS_PER_YEAR

    # Joint homogeneous pool
    tidal_freed = inf_peak - inf_trough  # 176 GPUs during night
    switch_overhead = 0.12
    tidal_reclaimed_mean = tidal_freed * (night_hours / 24.0) * (1.0 - switch_overhead)
    shared_buffer = 80
    train_ded_floor = train_peak - shared_buffer  # 176
    joint_total = inf_peak + shared_buffer + train_ded_floor  # 576
    joint_saved_gpus = silo_total - joint_total  # 80
    joint_saved_pct = (joint_saved_gpus / silo_total) * 100.0
    joint_overall_util = (inf_mean + train_mean) / joint_total
    joint_cost_yr = joint_total * ILLUSTRATIVE_USD_PER_GPU_HOUR * HOURS_PER_YEAR
    joint_savings_yr = silo_cost_yr - joint_cost_yr

    # Max training throughput in joint pool during nighttime (dedicated floor + shared buffer + tidal)
    night_train_cap = train_ded_floor + shared_buffer + tidal_freed  # 432 GPUs

    return {
        "inf_mean": inf_mean,
        "train_mean": train_mean,
        "silo_inf": silo_inf,
        "silo_train": silo_train,
        "silo_total": silo_total,
        "silo_inf_util": silo_inf_util,
        "silo_train_util": silo_train_util,
        "silo_overall_util": silo_overall_util,
        "silo_cost_yr": silo_cost_yr,
        "tidal_freed": tidal_freed,
        "tidal_reclaimed_mean": tidal_reclaimed_mean,
        "shared_buffer": shared_buffer,
        "train_ded_floor": train_ded_floor,
        "joint_total": joint_total,
        "joint_saved_gpus": joint_saved_gpus,
        "joint_saved_pct": joint_saved_pct,
        "joint_overall_util": joint_overall_util,
        "joint_cost_yr": joint_cost_yr,
        "joint_savings_yr": joint_savings_yr,
        "night_train_cap": night_train_cap,
    }


if __name__ == "__main__":
    print("=== 1. Multi-Region N-1 DR Redundancy & Degradation Strategies ===")
    dr = calc_multiregion_dr_redundancy()
    print(f"Active fleet: {dr['active_nodes_total']} nodes ({dr['active_gpus_total']} GPUs) across 3 regions")
    for r in dr["rows"]:
        print(
            f"  {r['name']}: takeover={r['n_takeover_exact']:.1f}n, "
            f"stby/reg={r['stby_per_region']}n (exact {r['stby_per_region_exact']:.1f}), "
            f"tot_stby={r['stby_nodes_total']}n ({r['stby_gpus_total']} GPUs, {r['redundancy_ratio']*100:.2f}%), "
            f"total_gpus={r['total_gpus']}, hw=${r['hw_cost_yr']/1e6:.3f}M, "
            f"api=${r['api_cost_yr']:.0f}, total=${r['total_dr_cost_yr']/1e6:.3f}M"
        )
    print(f"Strategy D vs C hardware diff: ${dr['hw_diff_c_d']/1e6:.3f}M/yr, API hourly=${dr['api_hourly_d']:.0f}/h, crossover={dr['crossover_hours']:.1f} h/yr")
    print("K-multiplier sensitivity:")
    for k, p_deg, nt, sr, tot_g, cost in dr["k_sensitivity"]:
        print(f"  K={k:.0f}x, p_deg={p_deg*100:.0f}%: takeover={nt:.1f}n, stby/reg={sr}n, tot_stby={tot_g} GPUs, cost=${cost/1e6:.3f}M/yr")

    print("\n=== 2. Lead-Time Safety Stock & Rolling Reorder Trigger ===")
    lt = calc_lead_time_safety_stock()
    for row in lt["grid"]:
        if row["g"] in (0.05, 0.08, 0.12):
            print(
                f"  L={row['L']:2d}m (sigL={row['sigma_L']:.2f}), g={row['g']*100:4.0f}%/m: "
                f"mult={row['growth_factor']:.3f}x, u_det={row['u_det']*100:5.1f}%, "
                f"D(L)={row['d_at_l']:6.1f}, tot_cv={row['tot_cv']*100:4.1f}%, "
                f"SS95={row['ss_95']:5.1f}, u_eff95={row['u_eff_95']*100:5.1f}%, u_eff99={row['u_eff_99']*100:5.1f}%, "
                f"shortfall@80%={row['shortfall_at_80']:5.1f} GPUs ({row['shortfall_pct']:4.1f}%), "
                f"starve={row['starvation_months']:.2f}m"
            )

    print("\n=== 3. Cross-Region Checkpoint Replication Bandwidth & Elastic Resume ===")
    ck = calc_checkpoint_replication_bandwidth()
    for m in ck["matrix"]:
        if m["size_tib"] == 4.0 or m["rpo_min"] in (30, 120):
            print(
                f"  Size={m['size_tib']:4.1f} TiB ({m['gbits']:,.1f} Gbit), RPO={m['rpo_min']:3d}m: "
                f"ideal={m['bw_ideal_gbps']:6.2f} Gbps, prov@80%={m['bw_prov_gbps']:6.2f} Gbps"
            )
    print(f"1024-GPU train cost: ${ck['hourly_train_cost']:,.0f}/h; lost work RPO=30m=${ck['lost_work_30m']:,.0f}, RPO=2h=${ck['lost_work_2h']:,.0f}")
    print(f"Elastic 50% resume over {ck['wait_hours']:.0f}h: recovered={ck['recovered_equiv_hours']:.2f} equiv-h (${ck['recovered_value_usd']:,.0f}) vs idle loss ${ck['idle_loss_value_usd']:,.0f}")
    print(f"DiLoCo 70B ref: 500-step avg sync={ck['diloco_avg_gbps']:.2f} Gbps vs every-step all-reduce={ck['sync_every_step_gbps']:.1f} Gbps")

    print("\n=== 4. Joint Training + Inference Buffer Pool ===")
    jb = calc_joint_buffer_pool()
    print(
        f"Siloed: inf={jb['silo_inf']} (mean {jb['inf_mean']:.1f}, util {jb['silo_inf_util']*100:.1f}%), "
        f"train={jb['silo_train']} (mean {jb['train_mean']:.1f}, util {jb['silo_train_util']*100:.1f}%), "
        f"total={jb['silo_total']} GPUs, overall_util={jb['silo_overall_util']*100:.1f}%, cost=${jb['silo_cost_yr']/1e6:.3f}M/yr"
    )
    print(
        f"Joint:  inf_floor=320, shared_buf={jb['shared_buffer']}, train_floor={jb['train_ded_floor']}, "
        f"total={jb['joint_total']} GPUs, saved={jb['joint_saved_gpus']} GPUs ({jb['joint_saved_pct']:.1f}%), "
        f"tidal_reclaimed={jb['tidal_reclaimed_mean']:.1f} avg GPUs, night_train_cap={jb['night_train_cap']} GPUs, "
        f"overall_util={jb['joint_overall_util']*100:.1f}%, cost=${jb['joint_cost_yr']/1e6:.3f}M/yr, savings=${jb['joint_savings_yr']/1e6:.3f}M/yr"
    )
