# AI-24｜运维与治理｜推理训练统一观测与口径校准：DCGM/Prometheus/Grafana 与 vLLM/SGLang 指标对齐

> **一句话**：GPU 集群最危险的失明是底座、推理与训练三层各自报绿却口径打架——`nvidia-smi` 把空转与 NCCL 自旋标成 100%，DCGM 4.9/4.10 切换 23 项字段与 11 项量纲，vLLM 与 SGLang 默认桶把同批流量插值出 35.1% 的 P95 假差距，Rank-0 Loss 与全量重计算 HFU 掩盖掉队卡与单 Rank 损坏，高基数标签与同步 `/metrics` 抓取还会反噬业务。统一观测靠「DCGM 四维信号 + Recording Rules 校准 + 训练双轨归约与 Flight Recorder + 基数预算、三信号检测与迟滞 Flag 闭环」。
>
> 🎯 **这篇文档解决什么问题**：AI 平台值班常遇四个反直觉现象。512 卡 `GPU-Util` 贴满 98%，训练步时却暴涨 55.6%、全群浪费 35.6% 算力，或升至 DCGM Exporter 4.9/4.10 后旧告警静默停摆，空配置文件也能顶着绿探针输出 0 条指标；同批 20,000 条请求切给 vLLM v0.35 与 SGLang v1.0，默认桶让 vLLM 把 34.63 ms ITL P95 报成 46.77 ms（+35.1%）、127.80 ms TTFT P99 报成 209.07 ms（+63.6%），SGLang 把 135.60 ms ITL P99 报成 160.22 ms（+18.2%）；5 s 盲采对齐 30 s DCGM 造出 83.3% 重复样本，64× 租户/LoRA 标签让 512 卡活跃序列飙至 1,923,584、月费冲至 USD 49,859；高频 `/metrics` 轮询在 SGLang 阻塞 `asyncio` 饿死探针，在 vLLM 网络盘 `/tmp` 报 500，纯阈值告警在序列变 stale 后永久哑火。
>
> 使用方式：第 1 章讲 GPU 底座与 DCGM 4.9/4.10 校准；第 2 章对账 vLLM/SGLang `/metrics` 与桶误差；第 3 章讲训练双口径与 Flight Recorder；第 4 章量化采集成本、三层 Grafana、OTel GenAI、三信号检测与迟滞 Flag；第 5 章复盘三起公开案例与一组推演；第 6 章为 12 条带 PromQL 与 `kubectl` 的 Runbook。公开资料核对于 2026 年 12 月，算例由 `python3 calc/24.py` 复算。

## 导读 · 先给结论

- **GPU 底座弃用纯 `GPU-Util`，先过 DCGM 4.9/4.10 量纲与探活门禁**：NVML `nvmlUtilization_t.gpu` 仅测至少有 1 个 kernel 驻留的时间占比[[1]](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html)，无法区分矩阵满载与空转/自旋。底座须切 DCGM Profiling 四维信号并配功耗与 Xid/ECC/Row Remap[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)[[3]](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)[[5]](https://docs.nvidia.com/deploy/xid-errors/)。DCGM Exporter 4.9.0/4.10.0（2026-11）重命名 23 项字段（4.10.0 再改 4 项速率）、切换 11 项量纲（利用率 `0–100%`→`0–1`、显存 MiB→Bytes、时钟 MHz→Hz），并把探针迁至 9401 端口 `/healthz` 与 `/readyz`[[4]](https://github.com/NVIDIA/dcgm-exporter/releases)；混跑须先上 Recording Rules 对齐。
- **vLLM 与 SGLang `/metrics` 语义分歧，默认桶造出最高 63.6% 假偏差**：核验 vLLM v0.35.0[[6]](https://docs.vllm.ai/en/stable/usage/metrics/)[[7]](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/buckets.py) 与 SGLang v1.0.0[[8]](https://docs.sglang.ai/references/production_metrics.html)[[9]](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py)，两者在 KV 水位、前缀命中（双 Counter vs Gauge）、抢占、标签（`is_streaming` 翻倍）与桶边界均不同。`calc/24.py` 20,000 请求复算：交互 ITL 真值 P95 34.63 ms / P99 135.60 ms，vLLM 报 P95 46.77 ms（+35.1%），SGLang 报 P99 160.22 ms（+18.2%）；快前缀 TTFT 真值 P50 44.81 ms / P99 127.80 ms，SGLang 报 P50 51.90 ms（+15.8%），vLLM 报 P99 209.07 ms（+63.6%）。统一 16 桶将 P95 误差压至 7.3%，Native Histogram（`schema=3`）[[17]](https://prometheus.io/docs/specs/native_histograms/) 全分位误差锁在 -0.3% 至 +0.4%。
- **同步训练守住 MFU/HFU 分离、全局 Loss 归约与单卡掉队定界**：512×H100 跑 70.55B（4M Token/步、8.374 s）下，PaLM 真实 MFU（6ND）为 41.87%[[14]](https://arxiv.org/abs/2204.02311)，全量重计算（8ND）把 HFU 虚高至 55.83%（+13.96 pp）。单卡 NVLink 退化 1.75× 令步时涨至 13.02 s（+55.6%）、511 卡空等 4.65 s、35.6% 算力白烧。Rank-0 微批（`[1.946, 2.268]`）会漏单卡 18.5 损坏，须并录全局 AllReduce Loss（2.150→2.406）与 `max_rank_loss`，常驻 `StragglerDetector`[[10]](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/README_STRAGGLER.md) 与 Flight Recorder（`TORCH_FR_BUFFER_SIZE=2000`）[[13]](https://github.com/pytorch/pytorch/blob/main/docs/source/torch_nccl_environment_variables.md)。
- **采集成本受标签基数与抓取混叠支配，高基数把月费推高 63 倍**：按 Prometheus TSDB 1–2 B/sample（算例 1.5 B/sample、头块 4 KiB/序列、USD 0.15/1M 样本）[[16]](https://prometheus.io/docs/prometheus/latest/storage/)，512 卡治理基线（15 s、统一 16 桶）仅 30,528 序列、0.12 GiB 内存、7.4 GiB 落盘与 USD 791/月；5 s 盲采有 83.3% 重复样本（USD 5,355/月）；注入 64× 租户/LoRA 标签后序列冲至 1,923,584、内存 7.34 GiB、落盘 464.4 GiB、月费 USD 49,859（4,096 卡 16× 达 4,083,712 序列、USD 105,850/月）。
- **三信号挂死检测、活性门禁与迟滞 Flag 环消除误杀与抖动**：2,000 窗仿真显示，单看 `TENSOR < 0.05` 受 #662[[23]](https://github.com/NVIDIA/dcgm-exporter/issues/662) 污染精确率仅 59.7%（166 次误杀）；三信号复合规则（`Util>85% & Tensor<0.05 & Power<260 W`）精确率与召回率双达 100.0%（210 s），`Power>350 W & Tensor==0` 100.0% 锁回收，`up==0`（165 s）与 `absent()`（495 s）堵死静默失明；四项 KPI Flag 加迟滞与 5 分钟驻留把 60 分钟翻转从 22 次降至 8 次（-63.6%），均摊开销 1.244×。

本篇是全书「运维与治理」阶段首篇，收束底座（[AI-03](./03-topology-aware-placement.md)、[AI-06](./06-stragglers-silent-corruption.md)）、训练（[AI-05](./05-distributed-training-fault-tolerance.md)、[AI-07](./07-checkpoint-orchestration-ettr.md)）、推理（[AI-09](./09-inference-queueing-kv-memory.md)、[AI-13](./13-llm-slo-token-rate-limiting.md)）与经济性（[AI-19](./19-ai-finops-unit-economics.md)）的观测口径；底层硬件采集与 Agent 链路细节见 [OBS-18](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/) 与 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)，物理失效率见 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)。

![统一观测栈分四层：硬件遥测、引擎导出、口径校准与闭环控制](assets/24-llm-infra-observability/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · GPU 底座遥测 | `nvidia-smi` 为何失真，DCGM 4.9/4.10 改名换量纲怎么兼容 | NVML 时间占比、Profiling 四维、三代 NVLink 错包、23 项改名 | `dcgmi`、`dcgm-exporter`、Recording Rules |
| 第 2 章 · 推理引擎校准 | vLLM 与 SGLang 同跑看板，为何 P95/KV/命中率全对不上 | 默认桶插值偏差、Radix 可驱逐页、Counter vs Gauge、Native 直方图 | `calc/24.py`、`/metrics`、`llm_infer:*` |
| 第 3 章 · 训练双口径 | MFU 与 HFU 为何差 14pp，Rank-0 Loss 为何漏坏卡与慢卡 | 6ND vs 8ND、AllReduce 全局 Loss、木桶步时、Flight Recorder | `StragglerDetector`、DeepSpeed、`TORCH_FR_*` |
| 第 4 章 · 统一看板与闭环 | 高基数为何把月费推至 5 万美元，挂起告警与 Flag 怎样防抖 | TSDB 基数算术、抓取混叠、三层 Grafana、OTel GenAI、迟滞 Flag | Prometheus、Grafana、OTel Collector |
| 第 5 章 · 公开事故与审计 | 真实 GPU 云和引擎的监控系统是在哪些边界悄然失效的 | 温升无告警、CVE-2026-47483、OTLP 零 Span、`/metrics` 阻塞探针 | 官方复盘、MITRE CVE、GitHub Issues |
| 第 6 章 · Runbook | 值班遇到假满载、分位漂移、抓取 500 或 TSDB 暴涨先敲什么 | 12 条检查项（每条配可直接运行的 PromQL 与 `kubectl`） | `kubectl`、PromQL、`calc/24.py` |

## 第 1 章 · GPU 底座遥测：为什么 `nvidia-smi` 会撒谎，以及 DCGM 4.9/4.10 的字段与量纲校准

底座遥测一旦失真或断流，上层 SLO、FinOps 归因与自动隔离控制器全会输出错误动作。建立可信硬件底座的第一步，是淘汰 `nvidia-smi` 轮询，切换到 DCGM Profiling 四维信号，并处理 DCGM Exporter 4.9/4.10 的破坏性改名与量纲切换。

### 1.1 `nvidia-smi` 的四类生产盲区

`nvidia-smi` 适合单机交互速查，但作为集群监控源存在四处硬伤：

1. **布尔式时间占比掩盖真实算力**：`nvidia-smi` 的 `GPU-Util` 调 NVML `nvmlDeviceGetUtilizationRates`，官方文档定义 `nvmlUtilization_t.gpu` 为「过去采样周期（1/6 s 至 1 s）内至少有一个 kernel 正在执行的时间百分比」，`memory` 同样只是读写时间占比而非实际带宽利用率[[1]](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html)。132 SM 的 H100 上跑 1 个空转微内核或让 511 卡陷入 NCCL 自旋，NVML 照样报 100%（[AI-19](./19-ai-finops-unit-economics.md)）。
2. **轮询盲窗漏检脉冲与 Xid**：CLI 快照无法捕获两次 15 s 采样间的毫秒级功率微突发、短暂热限频或瞬间 NVLink 恢复；Xid 错误依赖驱动常驻回调，周期轮询极易丢现场[[5]](https://docs.nvidia.com/deploy/xid-errors/)。
3. **缺硬件性能计数器（DCP）与行重映射状态**：无法分辨计算满载（Prefill/训练）、显存带宽满载（Decode）与通信阻塞（Straggler）。
4. **高频子进程干扰业务**：在 8 卡节点上高频 `fork/exec` `nvidia-smi` 争抢驱动锁与宿主 CPU，会在万卡同步训练中制造人工慢节点（[AI-06](./06-stragglers-silent-corruption.md)）。

生产集群应统一部署 `nv-hostengine` 加 `dcgm-exporter`，经轻量硬件计数器周期汇总并注入 Kubernetes Pod/Container/DRA 标签[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)[[3]](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)。

### 1.2 DCGM 核心四维信号：Profiling、错误健康、NVLink 与热功率防伪

核对 `NVIDIA/dcgm-exporter` v4.10.0（内置 DCGM 4.8.0）随包的 `default-counters.csv`（4.9.0 起 `dcp-metrics-included.csv` 已弃用）[[3]](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)[[4]](https://github.com/NVIDIA/dcgm-exporter/releases)，训推集群最小必要字段组分为四维：

- **计算与显存流水（DCP Profiling）**：`DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO`（旧 `GR_ENGINE_ACTIVE`, ID 1001）、`SM_UTIL_RATIO`（旧 `SM_ACTIVE`, ID 1002，NVIDIA 提示等待显存返回的 warp 也计活跃，`< 0.5` 代表并行不足、`>= 0.8` 仅是必要条件[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)）、`TENSOR_UTIL_RATIO`（旧 `PIPE_TENSOR_ACTIVE`, ID 1004，训练/Prefill 健康线 `0.35–0.65`，低批 Decode `0.06–0.20`，NCCL 自旋近 `0`）与 `DRAM_UTIL_RATIO`（旧 `DRAM_ACTIVE`, ID 1005，实测可达峰值约 `0.80`[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)，Decode 池满载主标尺 `>= 0.60`）。
- **Xid、ECC 与行重映射**：保留 `DCGM_FI_DEV_XID_ERROR`（最近 Xid 码）的同时，告警必须绑定 Counter `DCGM_EXP_XID_ERRORS_TOTAL` 以防单抓取周期内连发漏计，并按 NVIDIA Xid 指南对 Xid 31（MMU 越界）、48（DBE）、63/64（行重映射）、79（掉总线）与 94/95（ECC 异常）分级处置[[5]](https://docs.nvidia.com/deploy/xid-errors/)；同步采 `ECC_SBE/DBE_VOL_TOTAL`、`ROW_REMAP_UNCORRECTABLE_TOTAL` 与 `ROW_REMAP_FAILED`（为 `1` 即备用行耗尽，立刻 cordon 报修，见 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)）。
- **NVLink 与 PCIe（三代芯片错包分叉）**：吞吐采 `DCGM_FI_PROF_NVLINK_{TX,RX}_BYTES_PER_SECOND`、`PCIE_{TX,RX}_BYTES_PER_SECOND`（18 条单通道 `L0..L17` 默认不启，防止每卡多 18 条序列）。错包计数器按代际分三套[[4]](https://github.com/NVIDIA/dcgm-exporter/releases)：Pre-Hopper（A100）用 `CRC_FLIT`/`CRC_DATA`/`REPLAY`/`RECOVERY_ERROR_TOTAL`；Hopper（H100/H200）用 `NVLINK_CRC_ERROR_TOTAL`、`REPLAY_TOTAL`、`RECOVERY_TOTAL`；Blackwell（B200/GB200）用 `NVLINK_RECOVERY_SUCCESSFUL/FAILED/EVENT_TOTAL` 与 `PPCNT_RECOVERY_LAST_GAP_SECONDS`。PCIe 侧盯 `PCIE_REPLAY_TOTAL`、`LINK_GEN` 与 `LINK_WIDTH`。
- **功耗、温度与限频（物理防伪线）**：采 `DCGM_FI_DEV_BOARD_POWER_WATTS`、`BOARD_POWER_LIMIT_ENFORCED_WATTS`、`GPU_TEMP_CELSIUS`、`MEMORY_TEMP_CELSIUS`、`GPU_TEMP_MARGIN_CELSIUS`（距降频温线余量，可直接做环境温升斜率告警）与分因限频秒数 `GPU_{POWER,THERMAL,RELIABILITY}_THROTTLE_SECONDS_TOTAL`。

### 1.3 DCGM Exporter 4.9.0 / 4.10.0 破坏性重命名与量纲校准

2026 年 11 月发布的 4.9.0（DCGM 4.7.0）与 4.10.0（DCGM 4.8.0）将 23 项默认与 Profiling 字段改为 OpenMetrics 规范名，其中 11 项同步换量纲——时钟 MHz→Hz（$`10^6\times`$）、能耗 mJ→J（$`10^{-3}\times`$）、利用率 `0–100%`→`0–1`、显存 MiB→Bytes（1,048,576×）、NVLink MB/s→B/s；4.10.0 再将 4 项 PCIe/NVLink Profiling 速率改为 `*_BYTES_PER_SECOND`，并将探针迁至独立 HTTP 端口（Helm 默认 9401 端口 `/healthz` 与 `/readyz`，删除旧 `/health`）[[4]](https://github.com/NVIDIA/dcgm-exporter/releases)。此前 4.8.3 已把标签 `Hostname` 改为小写 `hostname`。

![DCGM 4.9/4.10 重命名 23 项字段并切换 11 项量纲](assets/24-llm-infra-observability/fig-02.svg)

跨版本滚动升级时，若不经兼容层清洗，新节点的 `0–1` 比率会使旧 `> 85` 告警永久静默，旧节点偶发的 `GPU_UTIL = 4,294,967,295` 脏点（[AI-19](./19-ai-finops-unit-economics.md)）也会污染聚合。生产应在 Prometheus 入口统一产出版本无关的 `gpu:*` Recording Rules，并在 CI 中跑 4.10.0 新增的 `dcgm-exporter config validate` 校验配置：

```yaml
groups:
  - name: gpu_dcgm_caliber_normalization
    interval: 15s
    rules:
      - record: gpu:dev_util_ratio
        expr: |
          (DCGM_FI_DEV_GPU_UTIL_RATIO >= 0 and DCGM_FI_DEV_GPU_UTIL_RATIO <= 1)
          or ((DCGM_FI_DEV_GPU_UTIL >= 0 and DCGM_FI_DEV_GPU_UTIL <= 100) / 100)
      - record: gpu:prof_tensor_ratio
        expr: |
          (DCGM_FI_PROF_TENSOR_UTIL_RATIO >= 0 and DCGM_FI_PROF_TENSOR_UTIL_RATIO <= 1)
          or (DCGM_FI_PROF_PIPE_TENSOR_ACTIVE >= 0 and DCGM_FI_PROF_PIPE_TENSOR_ACTIVE <= 1)
      - record: gpu:prof_dram_ratio
        expr: |
          (DCGM_FI_PROF_DRAM_UTIL_RATIO >= 0 and DCGM_FI_PROF_DRAM_UTIL_RATIO <= 1)
          or (DCGM_FI_PROF_DRAM_ACTIVE >= 0 and DCGM_FI_PROF_DRAM_ACTIVE <= 1)
      - record: gpu:board_power_watts
        expr: DCGM_FI_DEV_BOARD_POWER_WATTS or DCGM_FI_DEV_POWER_USAGE
      - record: gpu:temp_celsius
        expr: DCGM_FI_DEV_GPU_TEMP_CELSIUS or DCGM_FI_DEV_GPU_TEMP
      - record: gpu:fb_used_bytes
        expr: DCGM_FI_DEV_FB_USED_BYTES or (DCGM_FI_DEV_FB_USED * 1048576)
```

## 第 2 章 · 推理引擎观测与口径校准：vLLM 与 SGLang `/metrics` 端点、KV 水位与分位数偏差

线上推理集群常同时部署 vLLM 与 SGLang，但两套引擎的 `/metrics` 在多进程汇聚、标签维、KV/缓存口径与直方图桶边界上处处不同；未经校准直接合盘，跨引擎延迟与容量对比必然失真。

### 2.1 多进程汇聚、标签拓扑与 NVLink/TP 联合定界

核验 vLLM v0.35.0（`vllm/v1/metrics/loggers.py`）[[6]](https://docs.vllm.ai/en/stable/usage/metrics/) 与 SGLang v1.0.0（`metrics_collector.py`）[[8]](https://docs.sglang.ai/references/production_metrics.html)[[9]](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py) 源码，导出路径有三点硬边界：

1. **多进程汇聚必须落本地内存盘**：TP>1 / DP>1 下两套引擎均靠 `prometheus_client` `MultiProcessCollector` 经 `PROMETHEUS_MULTIPROC_DIR`（默认 `/tmp`）汇总 worker 文件。若 `/tmp` 是网络卷或对象存储卷，vLLM `/metrics` 直接返回 500（#49983）[[25]](https://github.com/vllm-project/vllm/issues/49983)；外部路由器以 10–40 Hz 轮询 SGLang `/metrics` 时，同步汇总会锁死 Uvicorn `asyncio` 事件循环并饿死 `/health`（#28157 / #56832）[[27]](https://github.com/sgl-project/sglang/issues/28157)[[29]](https://github.com/sgl-project/sglang/issues/56832)。生产务必将多进程目录挂为 `emptyDir: {medium: Memory}` 并开启异步抓取卸载。
2. **标签不对等与序列翻倍**：vLLM 核心指标带 `model_name` 与 `engine`；SGLang 调度 Gauge 带 `model_name`、`engine_type`、`tp_rank`、`pp_rank`、`moe_ep_rank`（但 Attention-DP 下 Issue #47409 暴露缺失 `dp_rank` 且 `KvMetrics.data_parallel_rank` 恒 0[[30]](https://github.com/sgl-project/sglang/issues/47409)），而 TTFT/TPOT/E2E 直方图与 Token 计数器还附带 `is_streaming`（`"true"`/`"false"`）使对应序列翻倍（`inter_token_latency_seconds` 不带该标签）[[8]](https://docs.sglang.ai/references/production_metrics.html)。
3. **NVLink / TP 通信故障跨层关联**：排查 TP=4/8 Decode 步长突增时，将引擎 ITL 直方图与底座 `DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND` 及 `NVLINK_REPLAY/RECOVERY_TOTAL` 按 `(node, pod)` 关联。若单副本 KV < 60% 但 ITL 翻倍、且宿主机 NVLink 带宽跌半或错包递增，即坐实物理互联退化而非批拥堵（[AI-03](./03-topology-aware-placement.md)）。

### 2.2 KV 池利用率、排队、抢占与前缀缓存口径对账

| 观测维度 | vLLM v0.35.0 | SGLang v1.0.0 | 口径差异与校准要点 |
|---|---|---|---|
| KV 水位 | `vllm:kv_cache_usage_perc` (Gauge, `0..1`) | `sglang:token_usage` (`0..1`) + `kv_{used,evictable,available}_tokens` | vLLM 名带 `_perc` 实为 `0..1`；SGLang 拆出可驱逐 Radix 页，混合模型须另看 `full_token_usage`/`swa_token_usage`/`mamba_usage`[[9]](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py) |
| 运行与排队 | `num_requests_running` / `waiting`（含 `waiting_by_reason`）、`iteration_tokens_total` | `num_running_reqs` / `num_queue_reqs` / `num_grammar_queue_reqs`、`decode_sum_seq_lens` | SGLang 单列文法编译排队与在途总上下文；vLLM 用 `iteration_tokens_total` 刻画每步真实 Token 批 |
| 抢占 / 退回 | `vllm:num_preemptions_total` (Counter) | `sglang:num_retracted_reqs` (Gauge) + `num_retracted_requests_total` (Counter) | 均取 `rate(...[1m])`；持续 > `0.05 req/s` 即越过 [AI-09](./09-inference-queueing-kv-memory.md) KV 活锁拐点 |
| 前缀缓存 | `prefix_cache_hits_total` / `queries_total`（双 Counter） | `sglang:cache_hit_rate` (Gauge) + 按源拆 `cached_tokens` | vLLM 天然按 Token 速率加权；对 SGLang Gauge 直接跨 Pod `avg()` 会等权混算空载副本，须改按 Token 速率加权 |
| 引擎 MFU | `vllm:estimated_flops_per_gpu_total` | 引擎日志 + 外部 DCGM 联合计算 | vLLM #72594 证实 float64 累计值约 60 步越 $`2^{53}`$ 失真，只可用 `rate()` 不可读绝对值[[26]](https://github.com/vllm-project/vllm/issues/72594) |

SGLang 在 `page_size > 1` 下还曾曝出 #32475：`KvMetrics.kv_total_blocks` 与 `kv_active_blocks` 直接报成 Token 容量而非块容量[[28]](https://github.com/sgl-project/sglang/issues/32475)，接入外部路由前须核验 `kv_used + kv_evictable + kv_available` 等于启动日志总 Token 槽位。

### 2.3 TTFT / TPOT / ITL 默认直方图桶几何与插值偏差

Prometheus `histogram_quantile(q, ...)` 在目标桶内做均匀线性插值，SLO 敏感区的粗桶会凭空造出巨大假误差。直接核对两套引擎源码中的默认有限桶：
- **TTFT**：vLLM v0.35.0 含 22 个有限桶（`0.001..2560 s`），`100 ms` 后直跳 `250 ms`、`1.0 s` 直跳 `2.5 s`[[7]](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/buckets.py)；SGLang v1.0.0 含 18 个有限桶，首桶从 `0.1 s`（100 ms）起步[[9]](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py)。
- **ITL / TPOT**：vLLM 含 19 个有限桶，`10–50 ms` 内仅有 `10, 25, 50 ms` 三界[[7]](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/buckets.py)；SGLang 含 23 个有限桶，`10–40 ms` 每 5 ms 一档，但 `100 ms` 上直跨 `200 ms`[[9]](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py)。

运行 `python3 calc/24.py`，将同一批 20,000 条请求（负载 A 快前缀 TTFT；负载 B 带 3% 120 ms 尾的交互 ITL）送入四套桶及 Prometheus Native Histogram（`schema=3`，底数 $`2^{1/8} \approx 1.0905`$）[[17]](https://prometheus.io/docs/specs/native_histograms/)：

| 负载与分位 | 真实值 (ms) | vLLM v0.35 默认桶 (误差) | SGLang v1.0 默认桶 (误差) | 统一 16 桶 SLO (误差) | Native Histogram `s=3` (误差) |
|---|---:|---:|---:|---:|---:|
| 快前缀 TTFT · P50 | 44.81 | 45.95 (+2.6%) | 51.90 (+15.8%) | 44.85 (+0.1%) | 44.90 (+0.2%) |
| 快前缀 TTFT · P95 | 93.88 | 95.60 (+1.8%) | 98.61 (+5.0%) | 102.78 (+9.5%) | 94.11 (+0.2%) |
| 快前缀 TTFT · P99 | 127.80 | 209.07 (+63.6%) | 173.42 (+35.7%) | 144.26 (+12.9%) | 128.34 (+0.4%) |
| 交互 ITL · P50 | 18.18 | 18.91 (+4.0%) | 18.34 (+0.9%) | 18.34 (+0.9%) | 18.20 (+0.1%) |
| 交互 ITL · P95 | 34.63 | 46.77 (+35.1%) | 34.80 (+0.5%) | 37.16 (+7.3%) | 34.71 (+0.2%) |
| 交互 ITL · P99 | 135.60 | 139.22 (+2.7%) | 160.22 (+18.2%) | 139.22 (+2.7%) | 135.18 (-0.3%) |

同一批流量在 40 ms ITL P95 线下，SGLang 报 34.80 ms（达标）而 vLLM 报 46.77 ms（+35.1% 假违约）；在 150 ms ITL P99 线下角色反转，SGLang 报 160.22 ms（+18.2%）。Prometheus v3.x 优先切 Native Histograms（单复合序列且误差 < 0.5%）；经典直方图则两端显式注入同一套 16 桶 SLO 边界（TTFT 与 ITL 合计省 19.1% 序列，单指标省 9.5%–26.9%）。另须核验 SGLang PD 分离 Decode 是否透传 `x-override-pd-prefill-received-ts` 以对齐 TTFT 起点[[8]](https://docs.sglang.ai/references/production_metrics.html)。

![默认桶几何不同，同批流量在 vLLM 偏高 35.1%、SGLang 偏高 18.2%](assets/24-llm-infra-observability/fig-03.svg)

### 2.4 双引擎统一校准 Recording Rules

![vLLM 与 SGLang 指标同名不同义，直方图与缓存须经规则对齐](assets/24-llm-infra-observability/fig-04.svg)

```yaml
groups:
  - name: llm_inference_unified_caliber
    interval: 15s
    rules:
      - record: llm_infer:kv_active_ratio
        expr: |
          label_replace(vllm:kv_cache_usage_perc, "engine_kind", "vllm", "", "")
          or label_replace(sglang:token_usage, "engine_kind", "sglang", "", "")
      - record: llm_infer:reqs_waiting
        expr: |
          label_replace(vllm:num_requests_waiting, "engine_kind", "vllm", "", "")
          or label_replace(sglang:num_queue_reqs, "engine_kind", "sglang", "", "")
      - record: llm_infer:preempt_rate_1m
        expr: |
          label_replace(sum by (cluster, namespace, pod, model_name) (rate(vllm:num_preemptions_total[1m])), "engine_kind", "vllm", "", "")
          or label_replace(sum by (cluster, namespace, pod, model_name) (rate(sglang:num_retracted_requests_total[1m])), "engine_kind", "sglang", "", "")
      - record: llm_infer:itl_p95_seconds
        expr: |
          histogram_quantile(0.95, sum by (le, cluster, namespace, model_name) (rate(vllm:inter_token_latency_seconds_bucket[5m])))
          or histogram_quantile(0.95, sum by (le, cluster, namespace, model_name) (rate(sglang:inter_token_latency_seconds_bucket[5m])))
```

## 第 3 章 · 训练引擎观测与双口径信号：DeepSpeed、Megatron-LM、FSDP 步时拆解与 Loss 校准

同步预训练把数百至上万张 GPU 绑在同一条集合通信栅栏上。只看平均步时、HFU 或 Rank-0 本地日志，会把重计算开销包装成高效率，并漏掉单卡降频与非 NaN 数值污染。

### 3.1 迭代步时拆解、MFU vs HFU 双口径与单卡木桶放大

同步训练步时拆为四段：计算 $`T_{\text{comp}}`$、暴露通信 $`T_{\text{comm,exp}}`$、DataLoader 等待 $`T_{\text{data}}`$（[AI-08](./08-training-data-pipeline-posttrain.md)）与检查点阻塞 $`T_{\text{ckpt}}`$（[AI-07](./07-checkpoint-orchestration-ettr.md)）。PaLM 论文严格区分 MFU（仅计必需前反向 $`6 N D`$）与 HFU（叠加激活重计算，全量重算约 $`8 N D`$）[[14]](https://arxiv.org/abs/2204.02311)。运行 `python3 calc/24.py`，以 512×H100 SXM（BF16 989 TFLOPS/卡）跑 70.55B、4M Token/步、步时 8.374 s 对账：

| 激活重计算策略 | 硬件 FLOPs 倍数 | 实测步时 (s) | 真实 MFU (6ND) | 硬件 HFU | HFU 虚高幅度 |
|---|---:|---:|---:|---:|---:|
| 无激活重计算（6ND） | 1.000× | 8.374 | 41.87% | 41.87% | +0.00 pp |
| 选择性重计算（6.6ND） | 1.100× | 8.374 | 41.87% | 46.06% | +4.19 pp |
| 全量激活重计算（8ND） | 1.333× | 8.374 | 41.87% | 55.83% | +13.96 pp |

同一套有效产出，全量重计算把 HFU 虚高了 13.96 个百分点；看板须将 MFU（对齐工期与成本）与 HFU（看算子饱和）分列，并乘 ETTR（Meta Llama 3 405B 16,384 卡守住 >90%[[15]](https://arxiv.org/abs/2407.21783)）考核 $`\text{MFU} \times \text{ETTR}`$。

再算单颗慢卡的木桶放大：健康步 $`T_{\text{comp}}=6.20\text{ s}`$、$`T_{\text{comm,exp}}=1.80\text{ s}`$、$`T_{\text{data}}=0.37\text{ s}`$（总 8.37 s）；1 颗卡慢化 $`s`$ 倍后，其余 511 卡每步在 NCCL 自旋空等 $`(s - 1) T_{\text{comp}}`$：

| 512 卡单颗慢卡场景 | 慢卡倍率 $`s`$ | 整步耗时 (s) | 步时膨胀 | 511 卡 NCCL 自旋 (s) | 集群 MFU | 全群空转占比 |
|---|---:|---:|---:|---:|---:|---:|
| 健康基线 | 1.00× | 8.37 | +0.0% | 0.00 | 41.89% | 0.0% |
| 轻度热限频 | 1.15× | 9.30 | +11.1% | 0.93 | 37.70% | 10.0% |
| 功率降档 | 1.35× | 10.54 | +25.9% | 2.17 | 33.27% | 20.5% |
| NVLink 退化降速 | 1.75× | 13.02 | +55.6% | 4.65 | 26.93% | 35.6% |
| 单机 PCIe 降级 | 2.50× | 17.67 | +111.1% | 9.30 | 19.84% | 52.5% |

![单卡 NVLink 退化 1.75×，令 512 卡步时涨 55.6%、全群浪费 35.6%](assets/24-llm-infra-observability/fig-05.svg)

仅 1 颗 NVLink 退化 1.75× 的卡（占机群 0.2%）即可让 512 卡步时涨 55.6%、白烧 35.6% 算力，而全群 `GPU-Util` 依旧显示 98%–100%。

### 3.2 Loss 与梯度范数的双重口径

1. **Rank-0 本地微批 Loss vs 全局 AllReduce Loss + `max_rank_loss`**：`calc/24.py` 模拟 64 DP Rank、16 微批累积（基准 Loss 2.150）：Rank-0 微批本身在 `[1.946, 2.268]` 间锯齿波动（均值 2.095），且对远端完全失明；若 Rank 37 因坏块或硬件 SDC（[AI-06](./06-stragglers-silent-corruption.md)）输出合法有限值 `18.5`（非 `NaN`），Rank-0 本地曲线毫无波澜，全局 AllReduce Loss 则由 `2.150` 跳至 `2.406`（`+0.255`），`max_rank_loss` 直接飙至 `18.5` 锁定坏 Rank。生产须同步记录全局归约 Loss、`max_rank_loss`、`global_grad_norm`、`skipped_steps_total` 与动态 `loss_scale`。
2. **训练滑窗 Loss vs 固定验证集 Loss**：语料配比切换会令训练 Loss 自然阶跃，必须每隔 500–1,000 步在冻结确定性验证集跑 `val_loss` 作为收敛锚点。

![训练监控须守双口径：分离 MFU/HFU 并对齐全局归约 Loss](assets/24-llm-infra-observability/fig-06.svg)

### 3.3 Megatron-LM、DeepSpeed、FSDP 与 NCCL Flight Recorder 接入

- **Megatron-LM（`core_v0.20.1`）**：开启 `--log-throughput` 与 `--log-straggler` 启用 `StragglerDetector`（Rank-0 控制端口 65535 支持 `curl` 开关），每周期输出跨 Rank 的 `MnRtt/MxRtt`、`Pwr`、`Tmp`、`Clk`、`DRtt`（取批）与 `Etpt`（估算吞吐）及最慢 Top-N Rank 榜单[[10]](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/README_STRAGGLER.md)。
- **DeepSpeed（`v0.20.3`）**：`MonitorMaster` 默认仅在 Rank-0 写 TensorBoard/WandB/CSV，需外挂轻量导出器推 Prometheus；`FlopsProfiler` 仅在热身步抽样 1–2 步避免拖慢全训[[11]](https://www.deepspeed.ai/tutorials/flops-profiler/)。
- **PyTorch FSDP2（`fully_shard`，v2.15.0）与常驻 Flight Recorder**：FSDP2 逐参数分片并重叠 AllGather/ReduceScatter[[12]](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)，重点盯暴露通信比 `exposed_comm_ratio`（健康线 < 15%–20%）。所有百卡级训练必须常驻 PyTorch Flight Recorder 环形缓冲，确保挂死时自动落盘最近 2,000 条集合通信事件[[13]](https://github.com/pytorch/pytorch/blob/main/docs/source/torch_nccl_environment_variables.md)：

```bash
export TORCH_FR_BUFFER_SIZE=2000                  # main 新名（默认 2000，设 0 禁用）；v2.15 及之前用 TORCH_NCCL_TRACE_BUFFER_SIZE
export TORCH_FR_DUMP_ON_TIMEOUT=1                 # 集合通信超时/异常自动转储各 Rank 轨迹
export TORCH_NCCL_DUMP_ON_TIMEOUT=1               # 兼容 v2.15 及 nccl-legacy 后端别名
export TORCH_FR_DUMP_TEMP_FILE=/var/log/nccl-fr/trace_rank_  # v2.15 及之前用 TORCH_NCCL_DEBUG_INFO_TEMP_FILE
export TORCH_INCLUDE_STACK_TRACE=1                # 包含调用栈（超时自动无栈重试，main）
export TORCH_NCCL_ENABLE_MONITORING=1             # 独立心跳线程防看门狗自身卡死（nccl-legacy）
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=240       # 心跳超时（默认 480 s，nccl-legacy，建议收紧保 ETTR）
```

## 第 4 章 · 统一观测栈、Dashboard 规范、OTel 追踪与 KPI 自适应控制

统一观测栈上线后的核心挑战，是控住 Prometheus 基数成本、定好三层 Grafana 视觉规范、打通 OTel GenAI 链路，并堵住告警挂起与 Flag 抖动。

### 4.1 采集成本、基数门限与采样混叠算术

Prometheus TSDB 落盘压缩后平均仅占 1–2 字节/样本[[16]](https://prometheus.io/docs/prometheus/latest/storage/)，但 Head Block 内存与托管按量费用与活跃序列数和抓取频率线性挂钩。对 512 卡 H100 混合集群（64 节点：64 个 TP=4 推理副本 + 256 卡训练）与 4,096 卡集群，`python3 calc/24.py` 按 1.5 B/sample、4 KiB/序列头块内存（示意）与 USD 0.15/1M 样本（示意）算出六档成本：

| 集群与采集配置 | 活跃序列数 (DCGM / 推理 / 训练) | 摄取 (点/s) | 内存 (GiB) | 30 天落盘 (GiB) | 线带宽 (MB/s) | 托管月费 (USD) |
|---|---:|---:|---:|---:|---:|---:|
| 512 卡 · 精简治理基线 (15 s, 统一 16 桶) | 30,528 (17,920 / 8,000 / 4,608) | 2,035 | 0.12 | 7.4 | 0.04 | 791 |
| 512 卡 · 默认双引擎全量桶 (15 s) | 68,864 (33,280 / 29,440 / 6,144) | 4,591 | 0.26 | 16.6 | 0.09 | 1,785 |
| 512 卡 · 5 s 高频盲采 (DCGM 仍 30 s) | 68,864 (33,280 / 29,440 / 6,144) | 13,773 | 0.26 | 49.9 | 0.26 | 5,355 |
| 512 卡 · 高基数失控 (15 s, 64× 租户/LoRA) | 1,923,584 (33,280 / 1,884,160 / 6,144) | 128,239 | 7.34 | 464.4 | 2.44 | 49,859 |
| 4,096 卡 · 万卡级治理基线 (15 s) | 244,224 (143,360 / 64,000 / 36,864) | 16,282 | 0.93 | 59.0 | 0.31 | 6,330 |
| 4,096 卡 · 高基数失控 (15 s, 16× 标签) | 4,083,712 (266,240 / 3,768,320 / 49,152) | 272,247 | 15.58 | 985.8 | 5.17 | 105,850 |

![注入 64 倍租户标签让 512 卡序列暴涨 63 倍、月费冲至 5 万美元](assets/24-llm-infra-observability/fig-07.svg)

向推理直方图注入 64 倍租户或动态 LoRA 标签，会把 512 卡序列推高 63 倍、月费推至 USD 49,859；高基数维度必须严禁进入 Prometheus 标签，改走 OTel Trace 或结构化日志。同时须让 Prometheus `scrape_interval` 与 DCGM 内部采集间隔 `-c`（默认 30 s）严格对齐：

| `scrape_interval` | 对 30 s DCGM 重复样本率 | 8 s 瞬态尖刺漏检率 | 相对 15 s 成本 | 推荐档位 |
|---:|---:|---:|---:|---|
| 1 s | 96.7% | 0.0% | 15.00× | 短时定向排障（需配 `-c 1000`） |
| 5 s | 83.3% | 0.0% | 3.00× | 故障/高温提频档（配 `-c 5000`） |
| 15 s | 50.0% | 46.7% | 1.00× | 集群稳态基线（同步配 `-c 15000`） |
| 30 s | 0.0% | 73.3% | 0.50× | 离线批/节能训练档 |
| 60 s | 0.0% | 86.7% | 0.25× | 仅限长周期归档 |

### 4.2 三层 Grafana 面板、视觉规范与 OpenTelemetry GenAI 追踪路径

统一 Grafana 按三层变量下钻（`cluster` → `namespace/pool/job` → `node/pod/gpu`）：
- **L1 机群总览（≤ 12 面板）**：流式 Goodput、每百万 Goodput Token 成本、训练 `MFU × ETTR`、`up == 0` 失联数、Xid/DBE/Row Remap 坏卡数、最高温与温余量、三信号挂死卡数。
- **L2 推理池 / 训练作业视图**：推理全读 `llm_infer:*`，四宫格并排 TTFT/ITL P95&P99（附 SLO 虚线）、KV 活跃与可驱逐比、排队与抢占速率、加权前缀命中与抓取耗时；训练四宫格并排 MFU/HFU 双线、全局 Loss + `max_rank_loss` + `loss_scale`、步时四段拆解、最慢 Top-5 Rank RTT 与功耗散点。
- **L3 单机单卡下钻**：按 GPU UUID 呈现 SM/Tensor/DRAM 比率、功耗 vs 强制限功、NVLink 吞吐与错包、PCIe Replay 与 Gen/Width。颜色规范全站统一：绿=健康、琥珀=软预警（KV 75%–85%、温余量 10–15 °C）、红=硬违约或物理坏件；所有比率底层存 `0..1`、前端统一渲染 `0–100%`。

跨层定界依赖 `open-telemetry/semantic-conventions-genai` 规范[[18]](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md)：服务端指标为 `gen_ai.server.time_to_first_token`、`time_per_output_token` 与 `request.duration`；客户端 Token 计数为 `gen_ai.client.inference.usage.{input,output,cache_read.input,cache_write.input,reasoning.output}_tokens`。规范明令禁止不按 `gen_ai.operation.name` 过滤就直接对整条 Trace 求和 `gen_ai.usage.*`（防止 Agent 外层与内层调用双计），并要求 `gen_ai.agent.name` 保持低基数[[31]](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-token-metrics.md)。通过 W3C `traceparent` 与 Prometheus Exemplar，值班员可实现四跳闭环：Grafana L2 点延迟尖刺 Exemplar → Tempo/Jaeger 查 `trace_id` 定位慢段 → 取 Span `k8s.pod.name`/`k8s.node.name` 回跳 L3 → 核对同秒 DCGM Tensor、功耗与 NVLink 错包。

### 4.3 挂起告警防线、三信号复合检测与 KPI 迟滞 Flag 状态机

![三信号复合判据与迟滞 Flag 环把误报和抖动压到零](assets/24-llm-infra-observability/fig-08.svg)

`calc/24.py` 第 4 节对 2,000 个生产窗口（45% 健康训练/Prefill、35% 健康低批 Decode、12% 真实 NCCL 自旋/空转挂死、8% DCGM #662 静默归零[[23]](https://github.com/NVIDIA/dcgm-exporter/issues/662)）仿真验证：
- **单信号规则（`TENSOR < 0.05`）**：虽抓全 246 次真挂死，但把 166 次 #662 满载窗全部误报，精确率仅 59.7%。
- **三信号复合规则（`GPU_UTIL > 85% & TENSOR < 0.05 & POWER < 260 W`）**：246 次真挂死全中、0 误报，精确率 100.0%、召回率 100.0%，`for: 3m` 下检出耗时 210 s（3.50 min）。
- **遥测故障守卫与抓取兜底**：`POWER > 350 W & TENSOR == 0` 捕获 166/166（100.0%）静默归零并锁死自动回收；`up == 0`（`for: 2m`）165 s 捕获 `/metrics` 500 或阻塞超时；`absent(DCGM_FI_PROF_TENSOR_UTIL_RATIO)`（含 5 m staleness + `for: 3m`）495 s（8.25 min）捕获空文件静默启动（#788）[[22]](https://github.com/NVIDIA/dcgm-exporter/issues/788)。
- **训练步时 Page 单侧 CUSUM**：$`S_t = \max(0, S_{t-1} + z_t - k)`$（$`k=0.50, h=5.0`$），1,000 次仿真得 `ARL0 = 895.5` 步，`+1σ` 偏移仅 10.24 步（约 86 s）报警，`+2σ` 仅 4.05 步（约 34 s）报警。

在控制面叠加 KPI 驱动的四项自适应观测 Flag——`trace_boost`（ITL ≥ 50 ms 提采样至 25%、≤ 38 ms 退）、`metrics_light`（抓取 ≥ 200 ms 切轻量指标、≤ 120 ms 退）、`dcgm_fast`（温度 ≥ 80 °C 切 5 s、≤ 75 °C 退）与 `reclaim_lock`（归零即锁、3 m 恢复解锁），在 60 分钟四相振荡仿真中对比防抖效果：

| Flag 控制策略 | 总翻转次数 | `trace_boost` | `metrics_light` | `dcgm_fast` | `reclaim_lock` | 均摊采集成本系数 |
|---|---:|---:|---:|---:|---:|---:|
| 无迟滞朴素阈值 | 22 次 | 8 次 | 6 次 | 6 次 | 2 次 | 1.212× |
| 迟滞带 + 5 分钟最小驻留 | 8 次 (-63.6%) | 2 次 | 2 次 | 2 次 | 2 次 | 1.244× |

双边迟滞加 5 分钟最小驻留将翻转压低 63.6%（每开关仅 1 次进入、1 次退出），同时把均摊观测开销封在 1.244×。

## 第 5 章 · 典型故障与公开事故：有数无告警、Exporter 漏洞与引擎观测失明

下面核验三起 2026 年一手公开案例与一组由 `calc/24.py` 复算的 512 卡治理推演（图 9）。

![四起观测失效覆盖环境无告警、Exporter 暴露与引擎指标失明](assets/24-llm-infra-observability/fig-09.svg)

### 5.1 【公开事故】Nebius `us-central1` 2026 年 8 月 19 日冷却中断：温升有数无告警、同区监控共命运与误判健康检查

2026 年 8 月 27 日，Nebius 发布官方复盘《Incident post-mortem analysis: `us-central1` service disruption on August 19, 2026》[[19]](https://nebius.com/blog/posts/incident-post-mortem-analysis-us-central1-service-disruption-on-august-19)。8 月 19 日约 08:30 UTC，风暴相关事件同时导致设施 BMS 离线与冷水循环停摆，机房约两小时内过热至峰值进风 58.5 °C，触发宿主机、交换机与机柜配电热保护断电。状态页历时 21 小时 33 分钟（10:43 UTC 至次日 08:16 UTC）；全区约三分之一运行中虚拟机中断，Token Factory 推理 10:37–20:25 UTC 受阻（并拖累跨区部署扩缩），Managed K8s 于 21:58 UTC 恢复，预留 GPU 容量于次日 08:38 UTC 全部恢复[[19]](https://nebius.com/blog/posts/incident-post-mortem-analysis-us-central1-service-disruption-on-august-19)。

复盘揭示四重观测短板[[19]](https://nebius.com/blog/posts/incident-post-mortem-analysis-us-central1-service-disruption-on-august-19)：第一，BMS 既控冷源又担监控，风暴将其一并瘫痪，零设施告警发出；第二，内部监控其实从 09:15 UTC 起就记录了区域温度爬升，但未配趋势告警，09:40 UTC 起 IB 劣化与 GPU 过温堆积，直到 10:15 UTC 部件过温才首次呼醒值班——错过黄金 1 小时，待评估卸热时约四分之一受影响服务器已断电；第三，区域监控依赖故障区内部组件，急性期大片失明直至 14:50–16:03 UTC 才逐步恢复；第四，10:52 UTC 全局控制台已切离，11:01 UTC 错误的健康检查却把故障区误判为恢复、将流量灌回 7 分钟直至 11:08 UTC 人工剔除。这印证了环境温升斜率告警、异区独立监控栈与迟滞多维探活的不可替代性。

### 5.2 【厂商公告】NVIDIA DCGM Exporter `CVE-2026-47483`（CVSS 8.2）与 4.9.0/4.10.0 指标重构及启动缺陷

- **未鉴权 `/debug/pprof` DoS（`CVE-2026-47483`，2026-07-28 发布，CVSS 8.2 High）**：MITRE/NVIDIA CNA 披露默认暴露的 `/debug/pprof` 端点允许未认证并发请求耗尽资源，打崩 GPU 监控、冲击同机 AI 负载并泄露信息[[20]](https://cveawg.mitre.org/api/cve/CVE-2026-47483)。NVIDIA 自 `4.5.3-4.8.2` 起将其改为 `--enable-pprof` 显式 opt-in，生产须升级并加 NetworkPolicy 限制 9400 端口仅对 Prometheus 开放。
- **4.9.0/4.10.0 改名换量纲与未接 NVLink 崩溃（Issue #777，2026-11-21）**：除 23 项改名、11 项换单位与 4.10.0 剥离 `/health` 外[[4]](https://github.com/NVIDIA/dcgm-exporter/releases)，#777 记录在未装物理 NVLink 桥的 RTX A6000/A4500 节点上，4.9.0 只要 CSV 含 NVLink Profiling 字段即在初始化 NvLink 采集器时崩溃进入 `CrashLoopBackOff`，令整节点监控归零[[21]](https://github.com/NVIDIA/dcgm-exporter/issues/777)。
- **空指标文件绿探针静默上线（Issue #788，2026-12-08）**：4.10.0 传入空或纯注释 CSV 时，`config validate` 报合法、`/healthz` 与 `/readyz` 全绿，`/metrics` 却输出 0 条指标且无任何日志警告[[22]](https://github.com/NVIDIA/dcgm-exporter/issues/788)；叠加长跑静默归零 #662[[23]](https://github.com/NVIDIA/dcgm-exporter/issues/662)，必须用 `absent()` 与功耗交叉校验兜底。

### 5.3 【公开事件·审计报告】推理引擎观测路径失效群：vLLM OTLP 零 Span 与多进程 500、SGLang 抓取阻塞与容量错报

1. **vLLM OTLP 静默零 Span 排查（#56696，2026-09-13）**：v0.29.0 传 `--otlp-traces-endpoint` 与 `--collect-detailed-traces all` 后推理和 Prometheus 正常，但下游长期收不到 Span 且无报错（`force_flush()` 仅检未关闭即返回 `True`）；虽然报告者自身环境经实测排定为下游 OTel 侧问题并于 2026-09-14 关闭，排查过程却暴露了 vLLM 侧两处真实静默缺陷（PR #56719 待合）：一是默认 `VLLM_WORKER_MULTIPROC_METHOD=fork` 下 `AsyncLLM.__init__` 先于 `fork()` 调用 `init_tracer()`，致 OTel `set_tracer_provider` 单次标志被子进程继承、静默拒掉 worker 侧初始化；二是仅设 `OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf` 未设 `*_TRACES_PROTOCOL` 时静默回退 gRPC[[24]](https://github.com/vllm-project/vllm/issues/56696)。CI 必须实发带 `traceparent` 的探针并按 `trace_id` 端到端对账 Collector。
2. **vLLM `/tmp` 网络盘 `/metrics` 500（#49983，2026-07-27）与 MFU 超 $`2^{53}`$ 失真（#72594，2026-12-08）**：TP=4 下 `PROMETHEUS_MULTIPROC_DIR` 落入网络卷致 `/metrics` 持续 500[[25]](https://github.com/vllm-project/vllm/issues/49983)；MFU 累计 FLOPs 计数器按 float64 存储，70B 约 60 步越 $`2^{53}`$ 丢失整数精度，只能用 `rate()` 差分[[26]](https://github.com/vllm-project/vllm/issues/72594)。
3. **SGLang `/metrics` 阻塞事件循环（#28157，2026-06-13；#56832，2026-12-09）与容量/DP 标签错报（#32475；#47409）**：高频路由轮询下同步 `MultiProcessCollector` 锁死 FastAPI `asyncio` 循环，致 `/health` 超时并令 Decode 误判 Prefill 断连，#56832 推动并经 #56463 将抓取卸载至独立子进程解决[[27]](https://github.com/sgl-project/sglang/issues/28157)[[29]](https://github.com/sgl-project/sglang/issues/56832)；#32475 暴露 `page_size > 1` 错把 Token 容量报作块容量[[28]](https://github.com/sgl-project/sglang/issues/32475)，#47409 暴露 Attention-DP 漏标 `dp_rank`[[30]](https://github.com/sgl-project/sglang/issues/47409)。

### 5.4 【示意】512 卡 H100 训推混合集群的观测失真、高基数爆内存与多信号自愈推演

以下为按机制构造的示意场景，数字为 `python3 calc/24.py` 算例，不对应具名组织。64 台 8×H100 节点（512 卡）承载 64 个 TP=4 推理副本（vLLM/SGLang 混跑）与 256–512 卡 70.55B 训练：

1. **治理前四重失真**：向推理直方图注入 64× 租户/LoRA 标签令活跃序列冲至 1,923,584 条（内存 7.34 GiB、30 天落盘 464.4 GiB、月费 USD 49,859）；双引擎未校准桶使同批 34.63 ms 真实 ITL P95 在 vLLM 报 46.77 ms（+35.1%）、SGLang 报 34.80 ms；夜间 512 卡训练 1 颗 NVLink 退化 1.75× 慢卡拖长步时 55.6%、白烧 35.6% 算力而 `GPU-Util` 全绿；1 节点命中 #662 归零后旧单信号回收脚本误杀满载卡。
2. **四步统一收口**：实施标签白名单、对齐 15 s DCGM `-c 15000` 并切 16 桶统一 SLO 边界（或 Native Histogram），活跃序列降至 30,528 条（-98.4%）、内存 0.12 GiB、落盘 7.4 GiB、月费 USD 791，ITL P95 收敛至 37.16 ms（Native 34.71 ms）；上线 `gpu:*` 与 `llm_infer:*` Recording Rules；训练开启 `StragglerDetector`、全局 Loss + `max_rank_loss`、`TORCH_FR_BUFFER_SIZE=2000` 与 Page CUSUM，10 步定界慢卡；启用三信号复合挂死规则（100.0% 精度）、归零回收锁与 5 分钟迟滞 Flag 状态机（60 分钟翻转 22 次降至 8 次、均摊开销 1.244×）。

## 第 6 章 · Runbook：GPU、推理与训练统一观测排障清单

以下 12 条检查项每条均附可直接运行的 PromQL 与 `kubectl` 命令（命名空间示例为 `monitoring`/`ai-infer`/`ai-train`，按本地集群替换），阈值可用 `python3 calc/24.py` 重算。

- [ ] **1. 排查「高 GPU-Util、零有效计算」假满载与 NCCL 挂死**：执行 PromQL `(gpu:dev_util_ratio > 0.85) and (gpu:prof_tensor_ratio < 0.05) and (gpu:board_power_watts < 260)`（配合 `for: 3m`，精确率 100.0%），并定位宿主机 Pod：`kubectl get pods -A -o wide --field-selector spec.nodeName=gpu-node-01 | grep -E 'train|vllm|sglang'`。判据：训练命中即抓 Flight Recorder 隔离节点；Decode 池追加 `gpu:prof_dram_ratio < 0.15` 排除正常低批解码。
- [ ] **2. 核验 DCGM Profiling 静默归零并封锁误回收**：执行 PromQL `(gpu:board_power_watts > 350) and (gpu:prof_tensor_ratio == 0)`，并进容器实测硬件计数器：`kubectl -n monitoring exec daemonset/dcgm-exporter -- dcgmi dmon -e 1001,1002,1004,1005 -c 3`。判据：功耗 > 350 W 而 Profiling 全 0 持续 5 分钟即命中 #662，立即置位 `reclaim_lock` 封锁自动回收，并用 `dcgmi dmon -e 1001 -c 1` 重新激活 Profiling 会话或重启 `nv-hostengine`。
- [ ] **3. 审计 DCGM 4.9/4.10 升级后的空指标与 9401 探针**：执行 PromQL `up{job="dcgm-exporter"} == 0 or absent(gpu:prof_tensor_ratio)`，并核验独立健康端口与有效指标行数：`kubectl -n monitoring exec daemonset/dcgm-exporter -- sh -c 'wget -qO- http://127.0.0.1:9401/readyz && wget -qO- http://127.0.0.1:9400/metrics | grep -cv "^#"'`。判据：指标行数为 `0`（#788 空文件）或 9401 探针失败即阻断灰度并跑 `dcgm-exporter config validate`。
- [ ] **4. 拦截 `pprof` 暴露面（CVE-2026-47483）与溢出脏点**：执行 PromQL `count(DCGM_FI_DEV_GPU_UTIL > 100 or DCGM_FI_DEV_GPU_UTIL < 0)`，并审参数与网络策略：`kubectl -n monitoring get ds dcgm-exporter -o jsonpath='{.spec.template.spec.containers[0].args}'; kubectl -n monitoring get networkpolicy -l app=dcgm-exporter`。判据：含 `--enable-pprof` 或缺仅放行 Prometheus 的 NetworkPolicy 立即整改并升至 `4.8.2+`；脏点超 0.1% 强制经 `gpu:dev_util_ratio` 清洗。
- [ ] **5. 定界 Xid、ECC DBE、Row Remap 与机房温升斜率**：执行 PromQL `sum by (node, gpu) (increase(DCGM_EXP_XID_ERRORS_TOTAL[15m])) > 0 or DCGM_FI_DEV_ROW_REMAP_FAILED == 1 or deriv(gpu:temp_celsius[15m]) * 60 > 0.5`，并核节点污点与事件：`kubectl get nodes -l nvidia.com/gpu.present=true -o custom-columns=NODE:.metadata.name,TAINTS:.spec.taints && kubectl describe node gpu-node-01 | grep -iE 'xid|ecc|thermal|taint'`。判据：`ROW_REMAP_FAILED == 1`、致命 Xid（48/63/64/79/95）或温升 > `0.5 °C/min` 立刻 `kubectl cordon` 并联动设施核查冷源。
- [ ] **6. 核对推理 `/metrics` 可用性与本地内存盘挂载**：执行 PromQL `up{job=~"vllm|sglang"} == 0 or scrape_duration_seconds{job=~"vllm|sglang"} > 0.2`，并查 `PROMETHEUS_MULTIPROC_DIR` 介质：`kubectl -n ai-infer get pod -l app.kubernetes.io/part-of=llm-serving -o jsonpath='{range .items[*]}{.metadata.name}{" -> "}{.spec.volumes[*].emptyDir.medium}{"\n"}{end}'`。判据：报 500（#49983）或抓取 > 200 ms（#28157/#56832）即迁 `emptyDir.medium=Memory`、开异步抓取或切 `metrics_light`。
- [ ] **7. 校准双引擎直方图桶误差与 KV / 前缀口径**：执行 PromQL `abs(llm_infer:itl_p95_seconds - histogram_quantile(0.95, sum by (le, model_name) (rate(vllm:inter_token_latency_seconds_bucket[5m]))))`，并查启动参数：`kubectl -n ai-infer get deploy -l app.kubernetes.io/part-of=llm-serving -o yaml | grep -E 'bucket|page-size|enable-metrics|kv-cache'`。判据：跨引擎 P95 偏差超 5% 即统一 16 桶或切 Native Histogram；核对 SGLang `kv_used + evictable + available` 与总槽位及 `dp_rank`（#32475/#47409）。
- [ ] **8. 验证 OTel GenAI 链路端到端真出 Span（防 #56696）**：执行 PromQL `sum(rate(otelcol_receiver_accepted_spans_total{service_name=~"vllm.*|sglang.*"}[5m])) == 0`，并注入探针验 Collector：`kubectl -n ai-infer exec deploy/llm-gateway -- curl -sS -H "traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01" http://vllm-svc:8000/v1/models >/dev/null && kubectl -n monitoring logs deploy/otel-collector --tail=30 | grep -i '4bf92f3577'`。判据：有流量而 `accepted_spans_total` 增量为 0 即阻断发布并查 `VLLM_WORKER_MULTIPROC_METHOD`。
- [ ] **9. 排查同步训练单卡掉队、NVLink 退化与 MFU/HFU 混算**：执行 PromQL `(train_step_time_seconds - avg_over_time(train_step_time_seconds[1h])) / stddev_over_time(train_step_time_seconds[1h]) > 2.0 or sum by (node) (rate(DCGM_FI_DEV_NVLINK_RECOVERY_TOTAL[5m])) > 0`，并查 `StragglerDetector` 与链路态：`kubectl -n ai-train logs statefulset/pretrain-master-0 --tail=100 | grep -E 'MnRtt|MxRtt|Bottom .* Ranks' && kubectl -n ai-train exec statefulset/pretrain-worker-0 -- nvidia-smi nvlink -s | grep -i inactive`。判据：CUSUM 触发或 Bottom Rank 慢 > 15% 即隔离坏机，确认 MFU（6ND）与 HFU（8ND）分列。
- [ ] **10. 核查训练 Loss 双口径与常驻 Flight Recorder**：执行 PromQL `(train_loss_max_rank - train_loss_global) > 1.5 or train_loss_scale < 64`，并验环境变量与转储盘：`kubectl -n ai-train exec statefulset/pretrain-master-0 -- env | grep -E '^TORCH_(FR|NCCL)_' && kubectl -n ai-train exec statefulset/pretrain-master-0 -- ls -lt /var/log/nccl-fr | head -n 10`。判据：`max_rank_loss` 骤离全局均值立即定界坏 Rank 并回滚；缺 `TORCH_FR_BUFFER_SIZE` 或 `TORCH_FR_DUMP_ON_TIMEOUT=1` 禁跑百卡作业。
- [ ] **11. 审计 Prometheus 活跃序列基数爆炸与抓取混叠**：执行 PromQL `topk(10, count by (__name__) ({__name__=~"vllm:.*|sglang:.*|DCGM_.*"}))` 与 `prometheus_tsdb_head_series`，并核对周期：`kubectl -n monitoring get servicemonitor dcgm-exporter vllm-metrics sglang-metrics -o custom-columns=NAME:.metadata.name,INTERVAL:.spec.endpoints[0].interval && kubectl -n monitoring get ds dcgm-exporter -o yaml | grep -E 'collect-interval|-c'`。判据：512 卡序列超 10 万（基线 3.05 万）或见 `tenant_id`/`lora_adapter` 进直方图即用 relabel 剥离；对齐 `scrape_interval == dcgm_watch_interval`（推荐 15 s）。
- [ ] **12. 验证 KPI 自适应 Flag 迟滞防抖与异区监控独立性**：执行 PromQL `sum by (flag_name) (changes(obs_controller_flag_state[1h])) > 4 or absent(up{job="prometheus-remote-write-canary"})`，并查远写落点与迟滞配置：`kubectl -n monitoring get prometheus k8s -o jsonpath='{.spec.remoteWrite[*].url}{"\n"}' && kubectl -n monitoring get configmap obs-flag-controller -o yaml | grep -E 'enter|exit|min_dwell'`。判据：单 Flag 每小时翻转 > 4 次即拉宽迟滞带并强制 `min_dwell >= 5m`；核心告警与远写不得全留在单一故障区。

## 延伸阅读

- 📎 [AI-03｜算力池化与调度｜拓扑感知调度与异构集群](./03-topology-aware-placement.md) 与 [AI-05｜大规模训练运维｜大规模分布式训练容错](./05-distributed-training-fault-tolerance.md)：NVLink 拓扑退化映射与 Flight Recorder 自动摘除闭环。
- 📎 [AI-06｜大规模训练运维｜掉队节点、降频与静默数据损坏](./06-stragglers-silent-corruption.md)：单卡热限频、PCIe 降级与非 NaN SDC 巡检。
- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学](./09-inference-queueing-kv-memory.md) 与 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流](./13-llm-slo-token-rate-limiting.md)：KV 水位拐点与校准后的四维流式 Goodput SLO。
- 📎 [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学](./19-ai-finops-unit-economics.md)：基于 DCGM Profiling 剥离 `GPU-Util` 虚荣指标并核算每百万 Goodput 成本。
- 📎 [OBS-18](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)、[OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/) 与 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)：高频硬件/RDMA 采集管线、OTel GenAI Span 规范与硬件长期失效率。

## 参考文献

[1] NVIDIA. NVML API Reference — `nvmlUtilization_t` [https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html)

[2] NVIDIA. DCGM Documentation — Feature Overview [https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)

[3] NVIDIA. GPU Telemetry — DCGM Exporter [https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)

[4] NVIDIA. DCGM Exporter Releases (4.9.0 / 4.10.0). GitHub (2026) [https://github.com/NVIDIA/dcgm-exporter/releases](https://github.com/NVIDIA/dcgm-exporter/releases)

[5] NVIDIA. XID Errors Deployment Guide [https://docs.nvidia.com/deploy/xid-errors/](https://docs.nvidia.com/deploy/xid-errors/)

[6] vLLM Project. Production Metrics (v0.35.0, 2026) [https://docs.vllm.ai/en/stable/usage/metrics/](https://docs.vllm.ai/en/stable/usage/metrics/)

[7] vLLM Project. `vllm/v1/metrics/buckets.py`. GitHub (2026) [https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/buckets.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/buckets.py)

[8] SGLang Project. Production Metrics (v1.0.0, 2026) [https://docs.sglang.ai/references/production_metrics.html](https://docs.sglang.ai/references/production_metrics.html)

[9] SGLang Project. `metrics_collector.py`. GitHub (2026) [https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py)

[10] NVIDIA. Megatron-LM `StragglerDetector`. GitHub (2026) [https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/README_STRAGGLER.md](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/README_STRAGGLER.md)

[11] DeepSpeed Team. Flops Profiler & Monitor (2026) [https://www.deepspeed.ai/tutorials/flops-profiler/](https://www.deepspeed.ai/tutorials/flops-profiler/)

[12] PyTorch Authors. `fully_shard` (FSDP2) Docs (2026) [https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)

[13] PyTorch Authors. NCCL & Flight Recorder Env Vars. GitHub (2026) [https://github.com/pytorch/pytorch/blob/main/docs/source/torch_nccl_environment_variables.md](https://github.com/pytorch/pytorch/blob/main/docs/source/torch_nccl_environment_variables.md)

[14] A. Chowdhery et al. PaLM: Scaling Language Modeling with Pathways. arXiv:2204.02311 (2022) [https://arxiv.org/abs/2204.02311](https://arxiv.org/abs/2204.02311)

[15] Meta Llama Team. The Llama 3 Herd of Models. arXiv:2407.21783 (2024) [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[16] Prometheus Authors. Storage — TSDB Operational Aspects (2026) [https://prometheus.io/docs/prometheus/latest/storage/](https://prometheus.io/docs/prometheus/latest/storage/)

[17] Prometheus Authors. Native Histograms Specification (2026) [https://prometheus.io/docs/specs/native_histograms/](https://prometheus.io/docs/specs/native_histograms/)

[18] OpenTelemetry. GenAI Metrics Semantic Conventions. GitHub (2026) [https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md)

[19] Nebius. Incident post-mortem: `us-central1` disruption on August 19, 2026 (2026-08-27) [https://nebius.com/blog/posts/incident-post-mortem-analysis-us-central1-service-disruption-on-august-19](https://nebius.com/blog/posts/incident-post-mortem-analysis-us-central1-service-disruption-on-august-19)

[20] MITRE / NVIDIA CNA. CVE-2026-47483: DCGM Exporter `/debug/pprof` DoS (2026-07-28) [https://cveawg.mitre.org/api/cve/CVE-2026-47483](https://cveawg.mitre.org/api/cve/CVE-2026-47483)

[21] NVIDIA/dcgm-exporter. Issue #777: 4.9.0 CrashLoopBackOff on disconnected NVLink ports. GitHub (2026) [https://github.com/NVIDIA/dcgm-exporter/issues/777](https://github.com/NVIDIA/dcgm-exporter/issues/777)

[22] NVIDIA/dcgm-exporter. Issue #788: Empty metric file starts with 0 metrics and no warning. GitHub (2026) [https://github.com/NVIDIA/dcgm-exporter/issues/788](https://github.com/NVIDIA/dcgm-exporter/issues/788)

[23] NVIDIA/dcgm-exporter. Issue #662: `GR_ENGINE_ACTIVE` silently reports 0. GitHub (2026) [https://github.com/NVIDIA/dcgm-exporter/issues/662](https://github.com/NVIDIA/dcgm-exporter/issues/662)

[24] vLLM. Issue #56696: `--otlp-traces-endpoint` never sends spans. GitHub (2026) [https://github.com/vllm-project/vllm/issues/56696](https://github.com/vllm-project/vllm/issues/56696)

[25] vLLM. Issue #49983: `/metrics` 500 on network-backed `PROMETHEUS_MULTIPROC_DIR`. GitHub (2026) [https://github.com/vllm-project/vllm/issues/49983](https://github.com/vllm-project/vllm/issues/49983)

[26] vLLM. Issue #72594: MFU FLOPs/bytes counters lose precision above 2^53. GitHub (2026) [https://github.com/vllm-project/vllm/issues/72594](https://github.com/vllm-project/vllm/issues/72594)

[27] SGLang. Issue #28157: `/metrics` scrape starves prefill `/health`. GitHub (2026) [https://github.com/sgl-project/sglang/issues/28157](https://github.com/sgl-project/sglang/issues/28157)

[28] SGLang. Issue #32475: KV metrics report token capacity as block capacity (`page_size > 1`). GitHub (2026) [https://github.com/sgl-project/sglang/issues/32475](https://github.com/sgl-project/sglang/issues/32475)

[29] SGLang. Issue #56832: Offload `/metrics` scraping off asyncio event loop. GitHub (2026) [https://github.com/sgl-project/sglang/issues/56832](https://github.com/sgl-project/sglang/issues/56832)

[30] SGLang. Issue #47409: Attention-DP Prometheus series omit `dp_rank`. GitHub (2026) [https://github.com/sgl-project/sglang/issues/47409](https://github.com/sgl-project/sglang/issues/47409)

[31] OpenTelemetry. GenAI Inference Token Metrics Semantic Conventions. GitHub (2026) [https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-token-metrics.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-token-metrics.md)

---

上一篇：[AI-23｜在线推理集群｜投机解码线上化：草稿模型与 MTP/EAGLE 路线、接受率量化与发布门禁](./23-speculative-decoding-sre.md) · [目录](./README.md)
