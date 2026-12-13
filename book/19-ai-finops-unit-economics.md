# AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点

> **一句话**：GPU 是数据中心单价最高的资产，但 `nvidia-smi` 的 `GPU-Util` 是 AI 平台误导性最强的虚荣指标——单 SM 空转轮询、NCCL 通信自旋等待与低批在线 Decode 都能把设备利用率顶到 95%–100%，却产出极低甚至为零的有效吞吐。驱动架构与采购决策的口径只有两个：推理侧的每百万有效 Token 成本（USD / 1M Goodput Tokens）与训练侧的每 $`10^{21}`$ 有效 FLOPs 成本（USD / ZFLOPs_eff），二者由全口径小时 TCO、SLO 下的真实 Goodput 与业务峰谷比共同锁定。
>
> 🎯 **这篇文档解决什么问题**：AI 平台成本治理现场反复出现四个反直觉现象。第一，H100 的 `GPU-Util` 常年贴在 96%–100%，单 Token 成本却高出同档 API 数倍，打开 DCGM Profiling 才见 Tensor Core 活跃度不足 0.10 或陷入 NCCL 自旋等待；第二，自建 H100 含冗余仅 USD 2.59/GPU·h，比 AWS 按需（USD 6.88/GPU·h）低六成，峰谷比 5:1 时按峰值买卡月成本却是混合溢出的 3 倍；第三，1,024 卡 H100 的 ETTR 从 75% 提到 92%，单次 1,200 ZFLOPs 任务按需直省 142.8 万美元与 8.45 天；第四，小时价较 4×H200 低 66.8%（较 4×H100 低 61.9%）的 4×L40S 跑 70B 在线推理在 35 ms TPOT 下单价反达 4×H200 的 23 倍、20 ms 下不可达，而贵 1.80 倍的 8×B200 凭 FP4 把 MLPerf Server 单位租金压低 39.5%。
>
> 使用方式：第 1 章拆解利用率陷阱与 Goodput 口径；第 2 章做 8×H100 全口径 TCO 与单价敏感度矩阵；第 3 章算峰谷比混合拐点与训练 ETTR 现金；第 4 章量化 TPOT SLO 下的硬件代际拐点；第 5 章对照三起公开事件与一组示意推演；第 6 章为值班 Runbook。公开资料核对于 2026 年 12 月，算例由 `python3 calc/19.py` 复算。

## 导读 · 先给结论

- **NVML `GPU-Util` 只测时间占用、不测算力饱和**：NVIDIA NVML 文档定义 `nvmlUtilization_t.gpu` 为「过去采样周期内至少有一个 kernel 在 GPU 上执行的时间占比」[[1]](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html)。按 AWS `p5.48xlarge`（USD 6.88/GPU·h）计费，单 SM 轮询与 NCCL Spin-wait 均报 100% `GPU-Util` 而有效产出归零；Llama 3.1 70B 低批 Decode（$`B=8`$，110.0 tok/s/GPU）报 96% 利用率却耗去 USD 17.37 / 1M 输出 Token，是甜区混批（$`B=64`$，610.75 tok/s/GPU，USD 3.13 / 1M）的 5.5 倍。有效监控需切换到 DCGM Profiling 计数（`SM_ACTIVE`、`PIPE_TENSOR_ACTIVE`、`DRAM_ACTIVE`）并辅以板卡功耗与 PaLM 定义的 MFU[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)[[4]](https://arxiv.org/abs/2204.02311)。
- **全口径 TCO 中硬件折旧仅占半壁，时间利用率减半会抹平采购优势**：按 4 年直折加 15% 资金成本算例，自建 8×H100 名义小时成本 USD 17.62/node·h（USD 2.20/GPU·h），其中服务器折旧占 52.1%，运维备件（18.2%）、机柜液冷（13.5%）、网储分摊（10.4%）与 PUE 1.25 电费（5.8%）合计占 47.9%；计入 15% 冗余余量后有效单价为 USD 2.59/GPU·h。对照 2026 年 12 月官方云价，Azure `ND96isr_H100_v5` 3 年 RI 为 USD 5.40/GPU·h（按需 USD 12.29/GPU·h）[[11]](https://prices.azure.com/api/retail/prices?%24filter=armSkuName%20eq%20%27Standard_ND96isr_H100_v5%27%20and%20armRegionName%20eq%20%27eastus%27)，AWS `p5.48xlarge` 按需为 USD 6.88/GPU·h[[8]](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json)。时间利用率从 100% 跌到 50% 时，任意口径的单位成本都会翻倍。
- **峰谷比决定采购形态，临界满载时长 $`H^*`$ 划定混合边界**：对月均 20,000 output tok/s（51.84B 输出/月）服务，以专用卡 USD 6.00/GPU·h 对照 OpenAI `gpt-6.1-terra` 50% 缓存命中等价价 USD 6.575 / 1M 输出（输入输出 3:1）[[13]](https://developers.openai.com/api/docs/pricing)，单卡临界打平时长为 373.5 h/月（占全月 51.9%）。峰谷比 5.0 下，纯专用按峰值配足（208 卡，平均利用率 15.7%）月支出 USD 898,560，而「12 卡基线 + 73.2% 溢出 API」仅需 USD 301,346，较纯专用月省 66.5%、较纯 API（USD 340,848）再省 11.6%。
- **千卡训练集群里，ETTR 每一个百分点都是等比例现金**：1,024×H100（MFU 40%）完成 1,200 ZFLOPs 有效算力，将 ETTR 从 75% 提到 92%（对齐 Meta Llama 3 405B 论文 >90% 工程线[[5]](https://arxiv.org/abs/2407.21783)），单位有效算力成本下降 18.5%（AWS 按需由 USD 6,441.22 降至 USD 5,251.00 / ZFLOP），单任务直接省 USD 1,428,271 并提前 8.45 天交付；自建口径下亦省 USD 537,678。
- **TPOT SLO 锁死低带宽旧卡的并发上限，高带宽新卡反而更便宜**：在 Llama 3.1 70B（TP=4、4K 上下文、AWS 按需价）下，4×L40S（864 GB/s，USD 10.49/h）仅读 70.55 GB FP8 权重加 PCIe 开销就耗 32.7 ms，35 ms 线下单价达 USD 12.71 / 1M，20 ms 线下不可达；4×H200 仅比 4×H100 贵 15.0%（USD 31.65 vs USD 27.52/h）却把 20 ms 线压到 USD 0.69 / 1M，4×B200（FP4）进一步降至 USD 0.56 / 1M（较 4×A100 的 USD 1.59 降本 64.8%）。MLPerf Inference v5.0 公开数据同样证实：8×B200（FP4）在 Llama 2 70B Server 达 98,443 tok/s，是 8×H200（33,072 tok/s）的 2.98 倍，而 AWS 节点租金比仅 1.80 倍，实测硬件租金每百万 Token 从 USD 0.53 降至 USD 0.32（降幅 39.5%）[[19]](https://developer.nvidia.com/blog/nvidia-blackwell-delivers-massive-performance-leaps-in-mlperf-inference-v5-0/)。

本篇首次完整展开全书「效能与经济性」维度，并收束其余三维到同一套现金尺度：算力与拓扑层面，将多租户集群实证低效[[6]](https://www.usenix.org/conference/atc19/presentation/jeon)与卡型带宽拓扑折算为小时折旧；时延与显存层面，直接承接 [AI-09](./09-inference-queueing-kv-memory.md) 的 4×H100 Llama 3.1 70B 吞吐与 KV 池硬上限，量化 TPOT SLO 对允许批大小与单价的约束；正确性与韧性层面，将 [AI-07](./07-checkpoint-orchestration-ettr.md) 的 ETTR、网关缓存错算与无顶密钥失窃折算为现金风险。机房供电与 PUE 边界见 [FAC-19](https://zyaochen.github.io/sre-facility/19-power-capacity-supply-chain/) 与 [FAC-20](https://zyaochen.github.io/sre-facility/20-efficiency-sustainability/)，通用云账单治理见 [PLT-16](https://zyaochen.github.io/sre-platform/16-cloud-finops-unit-economics/)，后续 [AI-20](./20-gpu-fleet-capacity-planning.md) 承接多区域容量规划。

![每百万 Token 成本由单价、有效吞吐与利用率三层决定](assets/19-ai-finops-unit-economics/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 利用率陷阱与 Goodput 口径 | 为什么 `GPU-Util` 99% 却产出极低，FinOps 该盯哪几个指标 | NVML 时间占比定义、DCGM Profiling 四件套、Goodput/$ 与 $/ZFLOPs | `dcgmi dmon`、PromQL、`calc/19.py` |
| 第 2 章 · 全口径 TCO 与单价矩阵 | 自建 8×H100 真实每小时多少钱，吞吐与利用率怎样放大单价 | 4 年折旧 + 电冷网储运维 + 15% 冗余、2026-12 云与 API 定价对账 | `calc/19.py`、AWS/Azure 定价 API |
| 第 3 章 · 峰谷比拐点与训练 ETTR 现金 | 何时自建、纯用 API 或混合溢出，ETTR 提升能省多少现金 | 临界满载小时 $`H^*`$、峰谷比 1.5/3/5 混合寻优、MFU×ETTR 算术 | `calc/19.py`、网关溢出路由 |
| 第 4 章 · 硬件代际选型拐点 | 便宜旧卡为何在 TPOT SLO 下反而更贵，H200/B200 拐点在哪 | TPOT 带宽批大小封顶模型、MLPerf v5.0 实测对账与决策树 | `calc/19.py`、MLPerf 基准表 |
| 第 5 章 · 典型故障与公开事故 | 真实团队的 AI 费用和利用率报表是怎么失真的 | 无硬顶密钥失窃、LiteLLM 缓存计费双向失效、DCGM 归零与溢出 | 每日账单对账、预算熔断器 |
| 第 6 章 · Runbook | 做 AI FinOps 审计、排查虚高利用率与异常账单止损，先查什么 | 12 条量化检查项、PromQL 规则与预算止损命令 | `dcgmi`、PromQL、`calc/19.py` |

## 第 1 章 · GPU 利用率陷阱：从 `nvidia-smi` 虚荣指标到 Goodput 单位经济学

把 `nvidia-smi` 输出的 `GPU-Util` 当成 AI 平台效率标尺，往往直接导出错误的扩容或采购结论：一颗每秒执行零次有效矩阵乘法的 GPU，完全可以连续数小时汇报 100% 利用率。建立可信的 AI FinOps 体系，第一步是拆穿设备利用率的测量口径，换上直接对齐硬件流水线与有效产出的指标。

### 1.1 NVML `GPU-Util` 的测量陷阱：空转与通信等待都能报 100%

`nvidia-smi` 与 `dcgm-exporter` 默认导出的 `DCGM_FI_DEV_GPU_UTIL` 均来自 NVML 的 `nvmlDeviceGetUtilizationRates` 接口。NVIDIA 官方结构体文档对 `nvmlUtilization_t.gpu` 的精确定义是：「过去采样周期（依卡型不同为 1/6 秒至 1 秒）内，GPU 上有一个或多个 kernel 正在执行的时间百分比」；同结构体的 `memory` 字段测量的则是采样期内全局显存发生读写的时间占比，同样不反映实际打满的带宽比例[[1]](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html)。

这套布尔式时间占比定义在生产集群制造出三类典型幻觉：

1. **单 SM 轮询即可拉满 100%**：一颗 H100 SXM 拥有 132 个 SM。只要进程持续执行一个仅占 1 个 SM 的常驻微内核（如自定义轮询或未合并的小张量算子），采样期内每个微秒都有 kernel 驻留，NVML 便汇报 `GPU-Util = 100%`，其余 131 个 SM 完全闲置，真实算力占比不到 0.8%。
2. **NCCL 集合通信自旋等待伪装满载**：同步训练与张量并行推理依赖 NCCL 的 AllReduce / AllGather / ReduceScatter。当集群出现一颗降频慢卡（[AI-06](./06-stragglers-silent-corruption.md)）或网络拥塞时，提前到达栅栏的 GPU 上 NCCL 通信 kernel 会持续轮询等待对端数据。NVML 将通信 kernel 视同满载计算，所有被阻塞的 GPU 依然显示 99%–100% `GPU-Util`，有效推进却为零。
3. **小 Batch Decode 掩盖带宽与算力失衡**：如 [AI-09](./09-inference-queueing-kv-memory.md) 第 2 章所证，Decode 阶段天生受 HBM 带宽约束[[20]](https://arxiv.org/abs/2311.18677)。4×H100 跑 Llama 3.1 70B（4K 上下文）时，$`B=8`$ 低并发批每步耗时 18.2 ms，kernel 首尾相接使 `GPU-Util` 达 96%，但单卡输出吞吐仅 110.0 tok/s，Tensor Core 活跃度不足 10%。

Microsoft Research 在 USENIX ATC '19 对 Philly 多租户 GPU 集群轨迹的实证也指出，受 Gang Scheduling 刚性约束、局部性碎片与作业失败拖累，高分配率并不代表高真实硬件利用率[[6]](https://www.usenix.org/conference/atc19/presentation/jeon)（Alibaba PAI 碎片搁浅实证见 [AI-01](./01-gpu-pooling-fragmentation.md)）。把分配率或 NVML `GPU-Util` 写进部门考核，只会催生挂空脚本保配额的逆向行为。

### 1.2 四维真实硬件信号：DCGM Profiling 计数、板卡功耗与 MFU

剥离虚荣利用率需要切入硬件性能计数器层。NVIDIA DCGM Profiling 模块（采集管线见 [OBS-18](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)）经由低开销周期计数提供四个核心信号[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)[[3]](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)：

- **`DCGM_FI_PROF_SM_ACTIVE`（Field ID 1002）**：采样期内所有 SM 上至少有一个 warp 活跃的时间比例均值。NVIDIA 官方文档指出两点边界：等待显存返回的 warp 同样计为活跃，且 `0.8` 及以上仅是有效使用 GPU 的必要非充分条件，低于 `0.5` 通常意味并行度严重不足[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。
- **`DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`（Field ID 1004）**：Tensor Core 矩阵乘累加流水线处于活跃态的周期占比[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)[[3]](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)。该指标能一眼区分训练前反向计算、Prefill 与 NCCL 自旋等待；文档同时提醒如 `0.2` 的读数既可能指全 SM 20% 占空比也可能指 20% SM 满跑，需配合 `SM_ACTIVE` 联合判读[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。
- **`DCGM_FI_PROF_DRAM_ACTIVE`（Field ID 1005）**：设备 HBM 显存接口读写周期占比，工程实测可达成峰值约为 `0.8`（80%）[[2]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。在线 Decode 池的 Tensor Core 活跃度天生偏低，应改看 `DRAM_ACTIVE` 是否逼近 `0.60–0.75` 以及 `SM_OCCUPANCY`（ID 1003）。
- **板卡实时功耗（`DCGM_FI_DEV_POWER_USAGE`）作物理防伪线**：H100 SXM 最大 TDP 达 700 W[[15]](https://www.nvidia.com/en-us/data-center/h100/)。满负荷矩阵运算时功耗多在 550–680 W，而 NCCL 自旋或单 SM 空转即使 `GPU-Util` 报 100%，实时功耗也仅 110–220 W。把「高 `GPU-Util` + 低功耗 + 零 `PIPE_TENSOR_ACTIVE`」写成组合告警，数分钟即可捕获挂死训练或空转节点。

在训练侧还需引入系统无关的端到端标尺。Google Research 在 PaLM 540B 论文（6,144 颗 TPU v4）中正式提出模型浮点利用率（MFU），定义为观测训练吞吐与硬件峰值算力理论最大吞吐之比，分子只计必需前反向计算而剔除激活重计算（Rematerialization）的额外 FLOPs[[4]](https://arxiv.org/abs/2204.02311)。若只看含重计算的硬件浮点利用率（HFU），激进重计算反而会把 HFU 垫高，唯有 MFU 与有效训练进度成正比。

### 1.3 两套终极单位经济学口径：每百万 Goodput Token 与每 ZFLOP 有效算力

AI 平台 FinOps 需把成本分母从「分配卡时」切到两套有效产出口径：

1. **在线推理——每百万有效 Token 成本（USD / 1M Goodput Tokens）**：只计满足 TTFT 与 TPOT/ITL 双 SLO 的达标输出；超时丢弃的流式回复、KV 池满触发 `RECOMPUTE` 重算消耗（[AI-09](./09-inference-queueing-kv-memory.md) 过载时重算可达 +145%）、以及 Agent 死循环耗费的无效步骤（[AI-18](./18-agent-runtime-reliability.md)）均排除在分母之外：

$$\text{Cost}_{1\text{M}} = \frac{C_{\text{gpu,hr}}}{\text{TPS}_{\text{goodput,gpu}} \times u_{\text{time}} \times 3{,}600 / 10^6}$$

其中 $`C_{\text{gpu,hr}}`$ 为全口径单卡小时成本，$`\text{TPS}_{\text{goodput,gpu}}`$ 为单卡 SLO 达标吞吐，$`u_{\text{time}}`$ 为周期内时间加权负载占比。

2. **同步训练——每 $`10^{21}`$ 有效 FLOPs 成本（USD / ZFLOPs_eff）**：大规模预训练叠加有效训练时间比（ETTR，Meta Llama 3 405B 论文在 16,384 张 H100 上守住 >90%[[5]](https://arxiv.org/abs/2407.21783)，编排见 [AI-07](./07-checkpoint-orchestration-ettr.md)）：

$$\text{Cost}_{\text{ZFLOP}} = \frac{C_{\text{gpu,hr}}}{P_{\text{peak}} \cdot \text{MFU} \cdot \text{ETTR} \cdot 3.6 \times 10^{-18}}$$

其中 $`P_{\text{peak}}`$ 为单卡稠密峰值算力（单位 FLOPs/s，如 H100 SXM BF16 取 $`989 \times 10^{12}\text{ FLOPs/s}`$），训练单位成本与乘积 $`\text{MFU} \times \text{ETTR}`$ 严格成反比。运行 `python3 calc/19.py` 算例 1，统一按 AWS `p5.48xlarge`（USD 6.88/GPU·h[[8]](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json)）对比四种同样报 96%–100% `GPU-Util` 的 H100 负载（吞吐对齐 [AI-09](./09-inference-queueing-kv-memory.md) 4×H100 Llama 3.1 70B BF16 基线）：

| H100 负载场景（统一按 AWS USD 6.88/GPU·h） | `GPU-Util` | `SM_ACTIVE` | `TENSOR_ACTIVE` | `DRAM_ACTIVE` | 示意功耗 | 有效吞吐 (tok/s/GPU) | 单位成本 (USD/1M 输出) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 单 SM 空转/轮询微内核（1/132 SM） | 100.0% | 0.008 | 0.000 | 0.010 | 115 W | 0.00 | 无穷大 |
| NCCL Spin-wait 通信等待（掉队卡阻塞） | 100.0% | 0.120 | 0.000 | 0.030 | 185 W | 0.00 | 无穷大 |
| 低批在线 Decode（70B, TP=4, $`B=8`$） | 96.0% | 0.550 | 0.070 | 0.580 | 390 W | 110.00 | USD 17.37 |
| 甜区混批（70B, TP=4, $`B=64`$ + 分块 Prefill） | 99.0% | 0.910 | 0.420 | 0.720 | 610 W | 610.75 | USD 3.13 |

四行场景的 `GPU-Util` 全部落在 96%–100%，单位经济学却横跨无穷大、USD 17.37 与 USD 3.13 三个量级；仅因在线副本过度分散落入 $`B=8`$ 低批区，单位成本就放大至甜区混批的 5.55 倍。

![同样显示近 100% GPU-Util，有效产出与单位成本差出量级](assets/19-ai-finops-unit-economics/fig-02.svg)

## 第 2 章 · 全口径 TCO 拆解与每百万 Token 成本敏感度矩阵

对比自建 GPU 集群与云租或 API 时，仅拿裸机采购价除以 4 年会漏掉将近一半的真实成本。把折旧、高速网储、电力液冷、运维备件与可用性冗余放进同一套口径，再对照 2026 年 12 月官方云价与 API 价，才能算出可复核的每百万 Token 成本敏感度矩阵。

### 2.1 自建 8×H100 节点全口径 TCO 拆解（示意模型）

以标准 8×H100 SXM 80GB 节点为核算单元（4 年直折共 35,040 小时，残值按 0 计以对冲代际迭代），`calc/19.py` 算例 2 建立五项全口径示意预算：

1. **服务器 CapEx 折旧（含资金成本）**：整机示意采购价 USD 280,000，乘以 4 年期 1.15 资金折算系数（合 USD 322,000），摊至 USD 9.19/node·h（占名义成本 52.1%）。
2. **高速网络与共享存储分摊**：含每卡 400 Gbps IB/RoCE 网卡、光模块、叶脊交换机与并行存储分摊（[AI-03](./03-topology-aware-placement.md)、[AI-10](./10-prefill-decode-disaggregation.md)），示意 CapEx USD 56,000（含资金系数 USD 64,400），合 USD 1.84/node·h（10.4%）。
3. **电力消耗（含 PUE）**：单卡 H100 TDP 最高 700 W[[15]](https://www.nvidia.com/en-us/data-center/h100/)，整机满载额定 IT 功率 10.2 kW；按运行期 0.80 负载因子计平均 8.16 kW，乘以机房 PUE 1.25（口径见 [FAC-20](https://zyaochen.github.io/sre-facility/20-efficiency-sustainability/)）与工业电价 USD 0.10/kWh，得 USD 1.02/node·h（5.8%）。
4. **机柜托管与液冷配额**：机房按额定 10.2 kW 配电配额计费，覆盖配电、UPS、柴发与液冷折旧（[FAC-19](https://zyaochen.github.io/sre-facility/19-power-capacity-supply-chain/)）；按示意 USD 170/kW·月（730 h/月）折算，合 USD 2.38/node·h（13.5%）。
5. **运维人力与 RMA 备件池**：涵盖硬件巡检、坏卡/光模块备件池（失效率见 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)）与平台 SRE 人力分摊，示意 USD 3.20/node·h（18.2%）。

五项汇总得名义满时成本 USD 17.62/node·h（USD 2.20/GPU·h）。扣除硬件维修、固件升级与跨区冗余消耗的 15% 机时（85% 有效可调度时间），自建 8×H100 的全口径有效成本为 **USD 20.73/node·h（USD 2.59/GPU·h）**。裸机折旧仅占名义成本的 52.1%，计入冗余后的实际有效小时支出（USD 20.73/node·h）达到裸机折旧（USD 9.19/node·h）的 2.26 倍（只算裸机折旧会漏算 55.7% 的真实支出）。

### 2.2 云 GPU 与托管 API 官方公开定价对账（核对于 2026 年 12 月）

以下云 GPU 定价实时核对于 2026 年 12 月美国主力低价区 Linux 官方公开接口：AWS 数据取自官方 EC2 us-east-1 静态定价 JSON[[8]](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json)及 P5/P6 规格页[[7]](https://aws.amazon.com/ec2/instance-types/p5/)[[9]](https://aws.amazon.com/ec2/instance-types/p6/)，Azure 数据取自官方 East US Retail Prices API[[11]](https://prices.azure.com/api/retail/prices?%24filter=armSkuName%20eq%20%27Standard_ND96isr_H100_v5%27%20and%20armRegionName%20eq%20%27eastus%27)及 ND-H100-v5 文档[[10]](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ndh100v5-series)（Google Cloud 同代对应 A3 High/Mega 与 A3 Ultra 机型[[12]](https://cloud.google.com/compute/docs/accelerator-optimized-machines)）：

| 算力形态 / 官方实例 | GPU 规格与显存 | 节点小时价 (USD/h) | 单卡小时价 (USD/GPU·h) | 备注与口径（2026-12 核对） |
|---|---|---:|---:|---|
| 自建 8×H100（名义满时，示意） | 8× H100 SXM 80GB HBM3 | 17.62 | 2.20 | `calc/19.py` 4 年直折含电冷网储运维 |
| 自建 8×H100（含 15% 冗余，示意） | 8× H100 SXM 80GB HBM3 | 20.73 | 2.59 | 按 85% 有效可调度时间折算 |
| AWS `g6e.12xlarge`（按需） | 4× L40S 48GB GDDR6 | 10.49 | 2.62 | us-east-1 官方 Linux 按需 |
| AWS `p4de.24xlarge`（按需） | 8× A100 80GB HBM2e | 27.45 | 3.43 | us-east-1 官方 Linux 按需 |
| Azure `ND96isr_H100_v5`（3 年 RI） | 8× H100 80GB HBM3 | 43.16 | 5.40 | East US USD 1,134,310 / 3 年 |
| AWS `p5.48xlarge`（按需） | 8× H100 80GB HBM3 | 55.04 | 6.88 | us-east-1 官方 Linux 按需 |
| Azure `ND96isr_H100_v5`（1 年 RI） | 8× H100 80GB HBM3 | 62.92 | 7.87 | East US USD 551,221 / 1 年 |
| AWS `p5en.48xlarge`（按需） | 8× H200 141GB HBM3e | 63.30 | 7.91 | us-east-1 官方 Linux 按需 |
| Azure `ND96isr_H100_v5`（按需） | 8× H100 80GB HBM3 | 98.32 | 12.29 | East US 按需（Spot 参考 USD 18.17/h） |
| AWS `p6-b200.48xlarge`（按需） | 8× B200 180GB HBM3e | 113.93 | 14.24 | us-east-1 官方 Linux 按需 |

表内隐含一条决定选型的关键价差：AWS `p5en.48xlarge`（8×H200，USD 63.30/h）仅比 `p5.48xlarge`（8×H100，USD 55.04/h）贵 15.0%，单卡显存却扩大 76.3%（80 → 141 GB）且带宽提升 43.3%（3.35 → 4.80 TB/s）[[15]](https://www.nvidia.com/en-us/data-center/h100/)[[16]](https://www.nvidia.com/en-us/data-center/h200/)。

![自建 H100 含冗余为 $2.59/卡·时，较云按需低逾六成](assets/19-ai-finops-unit-economics/fig-03.svg)

同步核对 2026 年 12 月 OpenAI[[13]](https://developers.openai.com/api/docs/pricing) 与 Anthropic[[14]](https://platform.claude.com/docs/en/about-claude/pricing) 官方定价页（标准档，USD / 1M tokens；OpenAI 所列为 ≤272K 短上下文价，超 272K 按长上下文输入 2× / 输出 1.5× 计费）：

| 供应商与模型（2026-12 核对） | 标准输入 | 缓存读取 | 缓存写入 | 标准输出 | 异步 Batch / Flex（50% 折扣） |
|---|---:|---:|---:|---:|---|
| OpenAI `gpt-6.3-astra`（≤272K） | 8.00 | 0.40 | 10.00 (30m) / 20.00 (12h) | 40.00 | 4.00 / 20.00（仅 Batch，不支持 Flex） |
| OpenAI `gpt-6.2-sol`（≤272K） | 2.00 | 0.10 | 2.50 (30m) / 5.00 (12h) | 10.00 | 1.00 / 5.00（仅 Batch，不支持 Flex） |
| OpenAI `gpt-6.1-terra`（≤272K） | 1.00 | 0.05 | 1.25 (30m) / 2.50 (12h) | 5.00 | 0.50 / 2.50（Batch / Flex） |
| OpenAI `gpt-6-luna`（≤272K） | 0.10 | 0.01 | 0.125 (30m) / 0.25 (12h) | 0.50 | 0.05 / 0.25（Batch / Flex） |
| Anthropic `Claude Fable 5.2` | 8.00 | 0.20 | 10.00 (5m) / 16.00 (1h) | 40.00 | 4.00 / 20.00（仅 Batch） |
| Anthropic `Claude Opus 5.5` | 4.00 | 0.20 | 5.00 (5m) / 8.00 (1h) | 20.00 | 2.00 / 10.00（仅 Batch） |
| Anthropic `Claude Sonnet 5.5` | 2.00 | 0.10 | 2.50 (5m) / 4.00 (1h) | 10.00 | 1.00 / 5.00（仅 Batch） |
| Anthropic `Claude Haiku 5.5`（≤100K） | 0.10 | 0.01 | 0.125 (5m) / 0.20 (1h) | 0.50 | 0.05 / 0.25（仅 Batch） |

托管 API 定价有三项共同规律：输出单价普遍为标准输入的 5 倍，直接映射 Decode 带宽与 KV 驻留成本；Prompt Cache 读取折扣高达 90%–97.5%（前缀复用见 [AI-11](./11-kv-cache-prefix-routing.md)），一旦前缀被误改写，账单立刻跳升数倍；异步 Batch 统一五折，等价于用夜间低谷算力填谷。

### 2.3 每百万有效 Token 成本敏感度矩阵

将单卡小时价与 [AI-09](./09-inference-queueing-kv-memory.md) 的吞吐阶梯代入 `calc/19.py` 算例 3（覆盖 110.0 / 370.0 / 610.75 tok/s/GPU 的 BF16 批梯度，以及 1,200 FP8 高批与 2,500 小模型/FP4 档位），同时给出 100% 满载与 50% 全天均载断面（单位 USD / 1M output tokens）：

| 采购口径（单卡小时价） | 110 tok/s (满载 / 50%) | 370 tok/s (满载 / 50%) | 610.75 tok/s (满载 / 50%) | 1,200 tok/s (满载 / 50%) | 2,500 tok/s (满载 / 50%) |
|---|---:|---:|---:|---:|---:|
| 自建含冗余（USD 2.59/h） | 6.54 / 13.08 | 1.94 / 3.89 | 1.18 / 2.36 | 0.60 / 1.20 | 0.29 / 0.58 |
| Azure 3 年 RI（USD 5.40/h） | 13.64 / 27.27 | 4.05 / 8.11 | 2.46 / 4.91 | 1.25 / 2.50 | 0.60 / 1.20 |
| AWS P5 按需（USD 6.88/h） | 17.37 / 34.75 | 5.17 / 10.33 | 3.13 / 6.26 | 1.59 / 3.19 | 0.76 / 1.53 |
| Azure ND 按需（USD 12.29/h） | 31.04 / 62.07 | 9.23 / 18.45 | 5.59 / 11.18 | 2.84 / 5.69 | 1.37 / 2.73 |

矩阵凸显三条硬杠杆：第一，**批处理吞吐杠杆大于采购议价杠杆**——在 AWS P5 按需（USD 6.88/GPU·h）上将 70B 稳态并发从 $`B=8`$（110 tok/s/GPU）推到 $`B=64`$（610.75 tok/s/GPU），单价由 USD 17.37 降至 USD 3.13 / 1M，单靠引擎调度就降本 82.0%，超过云按需转自建的 62.4% 降幅。第二，时间利用率减半会直接抹平自建优势：自建在 50% 均载、$`B=32`$ 下为 USD 3.89 / 1M，反高于 AWS 按需满载 $`B=64`$ 的 USD 3.13 / 1M；AWS P5 在 610.75 tok/s/GPU、全天 60% 时间利用率下为 USD 5.22 / 1M 输出，已逼近 `gpt-6.1-terra` 标准输出价（USD 5.00 / 1M）。第三，跨云按需价差达 1.79 倍（USD 6.88 vs USD 12.29/GPU·h），采购评估需把按需、3 年承诺与业务潮汐放在同一模型下求解。

![吞吐从 110 提到 610.75 tok/s/GPU，单位成本降 82%](assets/19-ai-finops-unit-economics/fig-04.svg)

## 第 3 章 · 峰谷比决定盈亏拐点：自建、纯 API 与混合溢出 + 训练 ETTR 现金算术

在线推理的成本盈亏由潮汐峰谷比（Peak-to-Average, P/A）主导，大规模同步训练的成本盈亏则由有效训练时间比（ETTR）主导。下面分别给出可复算的拐点公式与现金对账。

### 3.1 临界满载小时 $`H^*`$：自建基线与 API 溢出的切分线

在线推理集群与电力系统同构：专用 GPU 是固定月费低边际成本的基荷机组，托管 API 是零固定成本高边际单价的调峰机组。为防撞上 [AI-09](./09-inference-queueing-kv-memory.md) 的 KV 抢占悬崖，单卡额定承载留出 20% 生长缓冲，安全上限取 $`\text{TPS}_{\text{safe}} = 0.80 \times 610.75 = 488.60\text{ tok/s/GPU}`$。

设专用集群全口径小时成本为示意值 $`C_{\text{ded}} = \text{USD } 6.00/\text{GPU}\cdot\text{h}`$（介于 Azure 3 年 RI USD 5.40 与 AWS 按需 USD 6.88 之间），托管 API 每百万输出 Token 等价单价为 $`P_{\text{api}}`$（按 3:1 输入输出比及 50% Prompt Cache 命中计入输入费）。新增 1 张专用卡（全月 720 小时固定花费 $`720 \cdot C_{\text{ded}}`$）比直接溢流 API 划算的临界满载小时数 $`H^*`$ 为：

$$H^* = \frac{720 \cdot C_{\text{ded}}}{\left(\text{TPS}_{\text{safe}} \times 3{,}600 / 10^6\right) \cdot P_{\text{api}}}$$

代入 2026 年 12 月官方核实的两档 API 定价（3:1 输入输出、50% 缓存命中）：
- **中档 API（OpenAI `gpt-6.1-terra`[[13]](https://developers.openai.com/api/docs/pricing)）**：输入 USD 1.00、缓存读 USD 0.05、输出 USD 5.00，每 1M 输出等价 $`1.5 \times 1.00 + 1.5 \times 0.05 + 5.00 = \text{USD } 6.575`$，得 $`H^*_{\text{mid}} = 373.5\text{ h/月}`$（占全月 51.9%）。月持续时间低于 373.5 小时的流量尖峰交给 API 更省钱。
- **主力 API（OpenAI `gpt-6.2-sol` / Anthropic `Claude Sonnet 5.5`[[13]](https://developers.openai.com/api/docs/pricing)[[14]](https://platform.claude.com/docs/en/about-claude/pricing)）**：输入 USD 2.00、缓存读 USD 0.10、输出 USD 10.00，每 1M 输出等价 USD 13.150，得 $`H^*_{\text{high}} = 186.8\text{ h/月}`$（占全月 25.9%，日均 6.2 小时）。

### 3.2 峰谷比 1.5 / 3.0 / 5.0 下的月度总成本对决

在 `calc/19.py` 算例 4 中，设定月均有效输出 20,000 tok/s（30 天共 51,840M 输出与 155,520M 输入），保持日均总量不变并构造三组日内曲线：P/A = 1.5（8 h 0.55× / 8 h 0.95× / 8 h 1.50×）、P/A = 3.0（12 h 0.30× / 8 h 1.05× / 4 h 3.00×）与 P/A = 5.0（14 h 0.25× / 7 h 0.786× / 3 h 5.00×）。对比策略 A（纯专用按峰值配足，TP=4 向上取整）、策略 B（纯 API）与策略 C（穷举最优基线卡数 + 峰值溢出 API）：

| 峰谷比 P/A | 纯专用峰值卡数 (平均利用率) | 纯专用月成本 | 纯 API 月成本（中档 / 主力） | 混合最优月成本（中档对照） | 混合基线卡数 / 溢出比 / 基线利用率 | 混合较纯专用省（中档 / 主力） |
|---:|---:|---:|---:|---:|---|---:|
| 1.5 | 64 卡 (51.2%) | USD 276,480 | USD 340,848 / 681,696 | USD 232,198 | 40 卡 / 17.4% / 84.5% | -16.0% / -3.4% |
| 3.0 | 124 卡 (26.4%) | USD 535,680 | USD 340,848 / 681,696 | USD 292,225 | 16 卡 / 65.5% / 88.4% | -45.4% / -23.7% |
| 5.0 | 208 卡 (15.7%) | USD 898,560 | USD 340,848 / 681,696 | USD 301,346 | 12 卡 / 73.2% / 91.4% | -66.5% / -44.5% |

对比清楚拆穿了「体量大就全量自建」的直觉：日均总量不变，峰谷比升至 5.0 时纯专用为 3 小时尖峰被迫配 208 卡，平均利用率跌至 15.7%，月支出由 USD 276,480（276.5 千美元）与 USD 535,680（535.7 千美元）一路增至 USD 898,560（898.6 千美元），达到中档纯 API（USD 340,848，即 340.8 千美元）的 2.64 倍（高出 1.64 倍），甚至高于主力纯 API（USD 681,696）。混合策略（对应 232.2 / 292.2 / 301.3 千美元）在 P/A=5.0 下仅留 12 张常驻卡（基线利用率 91.4%）、73.2% 流量溢流 API，月支出 USD 301,346，较纯专用省 66.5%、较纯 API 省 11.6%；主力 API 对照下（32 卡基线 + 52.8% 溢出，月支出 USD 498,471）亦省 44.5%。受合规限制不能外溢时，可按 [AI-04](./04-train-infer-colocation.md) 在夜间混部离线批与后训练 Rollout，或导入五折 Batch 队列削峰。

![峰谷比升至 5:1 时，混合溢出比按峰值自建月省 66.5%](assets/19-ai-finops-unit-economics/fig-05.svg)

### 3.3 训练集群 ETTR 从 75% 提到 92% 的现金算术

大规模同步预训练几乎 24×7 满载，其成本黑洞是 ETTR 损耗。Meta Llama 3 405B 论文报告在 16,384 张 H100 上以自动故障恢复守住 >90% ETTR[[5]](https://arxiv.org/abs/2407.21783)，而缺乏坏卡预检、异步检查点与热备池的集群 ETTR 常落在 70%–78%。

运行 `calc/19.py` 算例 5：1,024 张 H100 SXM（单卡 BF16 稠密 989 TFLOPS[[15]](https://www.nvidia.com/en-us/data-center/h100/)、稳态 MFU 40%，满 ETTR 时 1.4583 ZFLOPs/h）执行一次 1,200 ZFLOPs（$`1.2 \times 10^{24}\text{ FLOPs}`$，约对应 70B 模型 2.86T tokens 预训练）任务，不同 ETTR 下的工期、单位有效算力成本与现金支出如下：

| 集群 ETTR | 有效速率 (ZFLOPs/h) | 完成 1,200 ZFLOPs 工期 | AWS P5 按需单价 (USD/ZFLOP) | AWS P5 任务总现金 | AWS P5 固定 30 天浪费 | 自建全口径单价 (USD/ZFLOP) | 自建任务总现金 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 75% | 1.0938 | 45.71 天 (1,097.1 h) | USD 6,441.22 | USD 7,729,469 | USD 1,268,122 | USD 2,424.82 | USD 2,909,785 |
| 85% | 1.2396 | 40.34 天 (968.1 h) | USD 5,683.43 | USD 6,820,119 | USD 760,873 | USD 2,139.55 | USD 2,567,458 |
| 92% | 1.3417 | 37.27 天 (894.4 h) | USD 5,251.00 | USD 6,301,197 | USD 405,799 | USD 1,976.76 | USD 2,372,108 |
| 75% → 92% 收益 | +22.7% | 提前 8.45 天 | -18.5% | 直省 USD 1,428,271 | 少烧 USD 862,323 | -18.5% | 直省 USD 537,678 |

ETTR 推进 17 个百分点（AWS 按需任务成本从 7.73 百万美元、6.82 百万美元降至 6.30 百万美元，自建从 2.91 百万美元、2.57 百万美元降至 2.37 百万美元），按需单次预训练直省 USD 1,428,271、提前 8.45 天；自建直省 USD 537,678，固定 30 天少烧 USD 324,624。投入工程落地 [AI-05](./05-distributed-training-fault-tolerance.md)–[AI-07](./07-checkpoint-orchestration-ettr.md) 的自愈与异步检查点，半次训练即可回本。

![千卡训练 ETTR 从 75% 提到 92%，按需单任务省 142.8 万美元](assets/19-ai-finops-unit-economics/fig-06.svg)

## 第 4 章 · 硬件代际选型拐点：便宜旧卡为何在 TPOT SLO 下反而更贵

「旧卡每小时便宜一半，只要装得下权重就更省钱」在无状态 CPU 微服务上成立，却在自回归 LLM 在线推理中反复失灵：TPOT SLO 与显存带宽硬绑定，低带宽旧卡为守住吐字速度被迫大幅压缩并发批大小，把廉价小时租金摊在了极少的输出 Token 上。

### 4.1 五代 GPU 官方规格与 AWS 实时按需价对账

统一核对 NVIDIA 五代数据中心 GPU 规格与 2026 年 12 月 AWS us-east-1 按需目录价[[8]](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json)（8 卡实例折半按 4 卡 TP=4 口径对齐）：

| GPU 型号 | 显存容量与类型 | 单卡带宽 | 关键推理算力（标称稀疏） | TDP / 互联 | AWS 同家族实例 | 4 卡等价按需价 (USD/h) |
|---|---|---|---|---|---|---:|
| L40S[[17]](https://www.nvidia.com/en-us/data-center/l40s/) | 48 GB GDDR6 ECC | 864 GB/s | FP16 733 / FP8 1,466 TFLOPS | 350 W / PCIe Gen4 64 GB/s | `g6e.12xlarge` (4卡) | 10.49 |
| A100 80GB | 80 GB HBM2e | 2.04 TB/s | FP16 624 TFLOPS (312 稠密) | 400 W / NVLink 600 GB/s | `p4de.24xlarge` (8卡折半) | 13.72 |
| H100 SXM[[15]](https://www.nvidia.com/en-us/data-center/h100/) | 80 GB HBM3 | 3.35 TB/s | BF16 1,979 / FP8 3,958 TFLOPS | 700 W / NVLink 900 GB/s | `p5.48xlarge` (8卡折半) | 27.52 |
| H200 SXM[[16]](https://www.nvidia.com/en-us/data-center/h200/) | 141 GB HBM3e | 4.80 TB/s | BF16 1,979 / FP8 3,958 TFLOPS | 700 W / NVLink 900 GB/s | `p5en.48xlarge` (8卡折半) | 31.65 |
| B200[[18]](https://www.nvidia.com/en-us/data-center/dgx-b200/) | 180 GB HBM3e | 8.00 TB/s | FP4 18 / FP8 9 PFLOPS (单卡) | ~1,000 W / NVLink 1.8 TB/s | `p6-b200.48xlarge` (8卡折半) | 56.97 |

注：DGX B200 官方页给出 8 卡总计 1,440 GB HBM3e、64 TB/s 带宽、144 PFLOPS FP4（72 PFLOPS 稠密）、14.4 TB/s NVLink 与约 14.3 kW 最大系统功耗[[18]](https://www.nvidia.com/en-us/data-center/dgx-b200/)；AWS `p6-b200.48xlarge` 规格页标注总显存 1,432 GB HBM3e[[9]](https://aws.amazon.com/ec2/instance-types/p6/)。

### 4.2 TPOT SLO 约束下的带宽批大小封顶模型

Decode 阶段每生成 1 步需将全部模型权重 $`W_{\text{bytes}}`$ 与全部 $`B`$ 条在途请求的 KV Cache 扫过显存总线[[20]](https://arxiv.org/abs/2311.18677)。在有效聚合带宽 $`\text{BW}_{\text{eff}}`$（示意取标称 70%）、每步固定通信与 kernel 开销 $`t_{\text{ov}}`$（PCIe 4×L40S 取 3.5 ms，NVLink 4×A100/H100/H200 取 2.0 ms，NVLink5 4×B200 取 1.5 ms）与目标延迟 $`T_{\max}`$ 下，允许最大并发批大小受显存容量 $`B_{\text{mem}}`$ 与带宽预算双重封顶：

$$B_{\max}(T_{\max}) = \min\left( B_{\text{mem}},\; \left\lfloor \frac{\text{BW}_{\text{eff}} \cdot \max(0, T_{\max} - t_{\text{ov}}) - W_{\text{bytes}}}{S_{\text{ctx}} \cdot m_{\text{kv}}} \right\rfloor \right)$$

分子中的 $`- W_{\text{bytes}}`$ 决定了空载最小步耗时 $`T_{\min} = W_{\text{bytes}} / \text{BW}_{\text{eff}} + t_{\text{ov}}`$。运行 `calc/19.py` 算例 6，固定运行 Llama 3.1 70B（4K 上下文，L40S/H100/H200 用原生 FP8 权重 70.55 GB 与 FP8 KV 0.671 GB/req，A100 无原生 FP8 Tensor Core 而按 W8A16 权重量化/软件反量化同字节带宽口径估算；B200 用原生 FP4 权重 35.28 GB 与 FP8 KV），在交互线 TPOT ≤ 35 ms 与严苛代码/Agent 线 TPOT ≤ 20 ms 下对比单位成本：

| 4 卡 TP=4 配置（AWS 按需） | 空载 $`T_{\min}`$ | 显存并发上限 $`B_{\text{mem}}`$ | ≤35 ms 批 / 吞吐 | ≤35 ms 单位成本 | ≤20 ms 批 / 吞吐 | ≤20 ms 单位成本 |
|---|---:|---:|---:|---:|---:|---:|
| 4× L40S FP8 (USD 10.49/h) | 32.7 ms | 128 | 8 / 229 tok/s | USD 12.71 / 1M | 0 / 0 tok/s | 物理不可达 |
| 4× A100 W8A16 (USD 13.72/h) | 14.4 ms | 300 | 175 / 5,010 tok/s | USD 0.76 / 1M | 48 / 2,400 tok/s | USD 1.59 / 1M |
| 4× H100 FP8 (USD 27.52/h) | 9.5 ms | 300 | 300 / 9,682 tok/s | USD 0.79 / 1M | 146 / 7,312 tok/s | USD 1.05 / 1M |
| 4× H200 FP8 (USD 31.65/h) | 7.2 ms | 627 | 555 / 15,875 tok/s | USD 0.55 / 1M | 255 / 12,762 tok/s | USD 0.69 / 1M |
| 4× B200 FP4 (USD 56.97/h) | 3.1 ms | 889 | 889 / 29,924 tok/s | USD 0.53 / 1M | 564 / 28,239 tok/s | USD 0.56 / 1M |

三处选型拐点一目了然：第一，4×L40S 小时价最低（USD 10.49/h），但 864 GB/s GDDR6 带宽叠加 PCIe 开销令空载 $`T_{\min}`$ 高达 32.7 ms，35 ms 线下只能容纳 8 条并发（229 tok/s），单位成本升至 USD 12.71 / 1M（4×H200 的 23.1 倍），20 ms 线下物理不可达；L40S 适合 7B–14B 小模型、视觉编码或无紧 TPOT 约束的离线批（[AI-17](./17-multimodal-serving-pipelines.md)）。第二，35 ms 宽松线下，低价 4×A100（USD 0.76/1M）略胜触及 80 GB 显存上限的 4×H100（USD 0.79/1M）；收紧至 20 ms 后，A100 并发骤缩到 48 条（USD 1.59/1M），被 H100（USD 1.05/1M）立刻反超 34%。第三，4×H200 仅比 4×H100 贵 15.0%，却凭 141 GB 显存与 4.8 TB/s 带宽将 20 ms 线单价压至 USD 0.69 / 1M；4×B200（FP4，$`T_{\min}`$ 仅 3.1 ms）在 20 ms 线下仍跑出 28,239 tok/s、单价 USD 0.56 / 1M，较 4×A100 降本 64.8%。

### 4.3 MLPerf Inference v5.0 实测对账与决策树

用 NVIDIA 2025 年 4 月公布的 MLPerf Inference v5.0 Closed Division 审计实测（均过 MLPerf 精度门禁，精度回归治理见 [AI-15](./15-quantization-drift-eval-gates.md)）交叉核验上述解析拐点[[19]](https://developer.nvidia.com/blog/nvidia-blackwell-delivers-massive-performance-leaps-in-mlperf-inference-v5-0/)：
- **Llama 2 70B（8×H200 FP8 vs 8×B200 FP4）**：8×H200 Server 实测 33,072 tok/s、Offline 34,988 tok/s，按 AWS `p5en.48xlarge`（USD 63.296/h）满载折算硬件租金为 USD 0.53 / 1M（Server）与 USD 0.50 / 1M（Offline）；8×B200 Server 达 98,443 tok/s（2.98×）、Offline 达 98,858 tok/s（2.83×），而 AWS `p6-b200.48xlarge`（USD 113.9328/h）租金比仅 1.80×，将 Server 单位硬件租金压至 USD 0.32 / 1M（降幅 39.5%），Offline 同步降至 USD 0.32 / 1M（降幅 36.3%）[[8]](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json)[[19]](https://developer.nvidia.com/blog/nvidia-blackwell-delivers-massive-performance-leaps-in-mlperf-inference-v5-0/)。
- **高交互与超大模型延伸**：在更紧延迟约束的 Llama 2 70B Interactive 场景，8×B200 吞吐达 8×H200 的 3.1×；在 Llama 3.1 405B 上，机柜级 GB200 NVL72 单卡吞吐达 8×H200 的 3.4×[[19]](https://developer.nvidia.com/blog/nvidia-blackwell-delivers-massive-performance-leaps-in-mlperf-inference-v5-0/)。

硬件选型与采购由此收敛为四路决策树：峰谷比 ≥ 3 的在线推理走「基线专用 + 峰值溢出/夜间混部」；紧 TPOT ≤ 20 ms 的 70B+ 在线选 H200（FP8）或 B200（FP4）；无紧 TPOT 约束的小模型或离线批用五折 Batch API、L40S 或 Spot GPU；千卡同步训练走长租/自建叠加 ETTR ≥ 92% 治理。

![20 ms TPOT 约束下 L40S 不可达，B200 较 A100 降本 65%](assets/19-ai-finops-unit-economics/fig-07.svg)

![AI 算力采购与卡型选型按峰谷比与 TPOT SLO 分流](assets/19-ai-finops-unit-economics/fig-08.svg)

## 第 5 章 · 典型故障与公开事故：无硬顶失控、计费双向失真与遥测污染

AI 平台的真实 FinOps 事故大多源自运行期控制面失守：密钥缺硬消费上限、代理网关与云账单对缓存 Token 或结算实体口径脱节、以及底层 DCGM 遥测静默归零或数值溢出污染成本归因。

### 5.1 【公开事故】METR API 密钥暴露与无消费硬顶事件（2026 年 3 月，披露于 2026 年 8 月）：三周耗尽约 60 万美元额度

2026 年 8 月 31 日，模型评估机构 METR 在官方博客披露了 2026 年 3 月的一起公共模型 API 密钥失窃事件[[21]](https://metr.org/blog/2026-08-31-security-update/)。一名无敏感权限的研究人员在个人 EC2 实例上运行了快速生成的（「vibe-coded」）Agent 编排面板，本意是放在 Google 身份认证后对外访问，实例持有 METR 公共模型通用账号的 API 密钥。面板代码存在 fail-open 认证缺陷，鉴权被静默关闭，实例在公网暴露数日[[21]](https://metr.org/blog/2026-08-31-security-update/)。

METR 分析推测攻击者通过扫描证书透明度日志中含 LLM / Agent 关键词的新注册域名发现该面板，随即直接向运行中的 Agent 索要 API 密钥并写入 SSH 密钥持久化，在约三周内消耗了商业价值约 USD 600,000 的公共模型推理额度（该额度系模型开发商免费赠予，未产生直接现金账单，但形成等值算力消耗）[[21]](https://metr.org/blog/2026-08-31-security-update/)。

METR 复盘诚实拆解了三周未察觉的三层 FinOps 盲区[[21]](https://metr.org/blog/2026-08-31-security-update/)：团队日常运行海量 Token 评测且习惯了频繁出现的速率限制报错，异常流量混在噪声中；内部用量看板当时未向全部用户展示被限流请求数据；更重要的是，免费赠予额度缺乏自然预算上限，且事发时甚至尚无途径为该类密钥设置消费上限[[21]](https://metr.org/blog/2026-08-31-security-update/)。事后 METR 轮换凭证、关停并镜像涉事实例、加强异常监测，并在支持的密钥上补齐了消费告警。所有赠予额度、测试沙箱与临时 Agent 密钥同样需要配置硬消费上限与独立速率告警（Agent 步数与成本熔断见 [AI-18](./18-agent-runtime-reliability.md)）。

### 5.2 【公开事件·审计报告】`BerriAI/litellm` Issue #26807 与 #29145（2026 年 4–5 月）及 AWS Marketplace 结算边界：缓存计费双向失真击穿预算

多模型网关（[AI-14](./14-model-gateway-routing-fallback.md)）承担团队预算扣除与配额熔断时，本地花费计算与真实供应商账单一旦脱钩，整个成本控制面即告失效。2026 年 4 至 5 月，开源模型网关 LiteLLM 接连曝光两起方向相反的 Prompt Cache 计费缺陷（与 [AI-13](./13-llm-slo-token-rate-limiting.md) 的流式 TPM 漏计同属网关计量失真）：

- **自定义定价路径虚高 +66.6%（Issue #26807，2026-04-29 提交，2026-09-05 因超时由 bot 自动关闭为 `not_planned`，社区于 2026-10 在 v1.103.0 仍报告复现）**：在 LiteLLM v1.81.3 中，当 `litellm.completion_cost` 经由 `custom_cost_per_token` 传入自定义单价（含 `input_cost_per_token: 0.0000025`、`output_cost_per_token: 0.000015` 与 `cache_read_input_token_cost: 0.00000025`）时，自定义快捷分支绕过了缓存感知计算器，将 3,456 个已命中缓存的输入 Token（总输入 6,074、输出 285）按全额输入计费——返回 USD 0.01946 而非应计的 USD 0.011684，内部扣除虚高 +66.6%，误杀高缓存命中业务的正常额度[[26]](https://github.com/BerriAI/litellm/issues/26807)。
- **AWS Bedrock Converse 静默漏计 -62.3%（Issue #29145，2026-05-28 提交，已由 PR #30044 修复并关闭）**：波及 v1.84.1、v1.85.1、v1.86.1 与 v1.86.2。对启用 Prompt Caching 的 `bedrock_converse` 模型（如 `eu.anthropic.claude-*`），即便 `model_map_information` 中完整配置了 `cache_creation_input_token_cost`（4.125e-6）与 `cache_read_input_token_cost`（3.3e-7），计算器仍将两项缓存单价按 USD 0.00 忽略，同时对常规输入与输出也套用了错误基础单价。复现请求含 1 regular input、1,190 cache_creation、32,634 cache_read 与 672 completion tokens，应计 USD 0.026769，网关却仅上报 USD 0.010083（漏计 62.3%），令依赖网关累计额的团队预算封顶彻底失效[[27]](https://github.com/BerriAI/litellm/issues/29145)。

云账单侧同样存在结算实体边界。AWS 官方《Detecting unusual spend with AWS Cost Anomaly Detection》文档明确说明：Amazon Bedrock 上的第三方基础模型在 Cost Explorer 与账单中归属 AWS Marketplace 结算实体；Cost Anomaly Detection 默认不监控 AWS Marketplace 下的第三方产品与服务，仅将 Amazon Bedrock 第三方基础模型作为特例纳入监控，其余 Marketplace 支出仍需另建 AWS Budgets 覆盖[[22]](https://docs.aws.amazon.com/cost-management/latest/userguide/manage-ad.html)。因此，FinOps 管线需坚持每日网关 Spend Log 与云商原始账单自动对账，偏差超 3% 立即告警。

### 5.3 【公开事件·审计报告】`NVIDIA/dcgm-exporter` Issue #662 与 #418（2024–2026 年）：Profiling 静默归零与 `GPU-Util` 溢出污染归因

遥测采集链路本身的缺陷也会反向污染 FinOps 决策与自动化治理：

- **Profiling 计数长期静默归零（`NVIDIA/dcgm-exporter` Issue #662，2026-05-23 提交，10 月仍报告复现）**：4×A100 80GB PCIe Kubernetes 节点（DCGM 4.4.2、Exporter `4.4.2-4.7.0`）长跑数周后，`DCGM_FI_PROF_GR_ENGINE_ACTIVE`（ID 1001）对所有 GPU 持续回报 `0` 且无错误日志，同期 `DCGM_FI_DEV_GPU_UTIL` 却显示 99%–100% 满载[[23]](https://github.com/NVIDIA/dcgm-exporter/issues/662)。容器内手动执行 `dcgmi dmon -e 1001 -c 1` 即可不重启恢复非零读数；即便升级至维护者提示的 `4.6.0-4.8.3`，报告者于 2026 年 10 月仍在 `nv-hostengine` 日志中复现 profiling 模块失效并归零[[23]](https://github.com/NVIDIA/dcgm-exporter/issues/662)。仅凭 `PROF_* == 0` 触发闲置 GPU 回收器会把满载训练卡误判为空闲。
- **`DCGM_FI_DEV_GPU_UTIL` 溢出至十万乃至 UINT32 上限（`NVIDIA/dcgm-exporter` Issue #418 与 `NVIDIA/DCGM` Issue #199，2024-11 提交，持续开放）**：H100 80GB HBM3（驱动 550.90.07、`dcgm-exporter:3.3.5-3.4.1`）偶发输出远超 `0–100` 的脏点——#418 记录到单点 `113522`（另有用户在 300 卡 H100 集群的 exporter 输出中观测到约 8 亿级尖峰）[[24]](https://github.com/NVIDIA/dcgm-exporter/issues/418)，上游 #199 中社区报告者通过直接调用 `dcgmi` 也复现了同类越界值，异常点常见于 `1,000–200,000`，最高达 `4294967295`（UINT32 最大值；两个 Issue 均未关闭且尚无官方根因定论），且在 GPU 空闲（0%）前后同样出现[[25]](https://github.com/NVIDIA/DCGM/issues/199)。单个 `4294967295` 脏点混入按小时 `avg_over_time` 聚合，就会把整日闲置的卡洗成超高负载。

落地防线有两条：Recording Rule 入口强制过滤 `0 <= DCGM_FI_DEV_GPU_UTIL <= 100`；对 `PROF_*` 与功耗 `DCGM_FI_DEV_POWER_USAGE` 建立交叉校验（功耗 > 350 W 而 `PROF_* == 0` 持续 5 分钟即判为遥测故障，封锁回收与缩容动作）。

![FinOps 三层护栏拦截遥测失真、计费错配与无顶失控](assets/19-ai-finops-unit-economics/fig-09.svg)

### 5.4 【示意】峰谷比 5:1 的在线推理池按峰值包年部署与混合溢出改造推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/19.py` 算例 4）。某企业级 AI 助手服务单一时区，月均输出 20,000 tok/s（月产出 51.84B 输出、155.52B 输入），工作日上午 10:00–13:00 形成 3 小时 5× 尖峰（100,000 tok/s），夜间 14 小时跌至 0.25×（5,000 tok/s），峰谷比 5.0。

1. **初始陷阱（按峰值买足专用卡）**：团队仅凭满载单价算例（USD 2.46–3.13 / 1M）决定按峰值采购 208 张专用 H100（全口径 USD 6.00/GPU·h，安全承载 488.6 tok/s/GPU）。上线后全月固定支出 USD 898,560，平均利用率仅 15.7%，夜间逾九成算力空转，折合真实成本 USD 17.33 / 1M 输出，反比纯用中档 API（USD 6.575/1M 等价，全月 USD 340,848）贵 1.64 倍。
2. **第一阶段改造（$`H^*`$ 切分 + 网关溢出）**：按第 3.1 节算得临界时长 $`H^* = 373.5\text{ h/月}`$（51.9%），将常驻基线收敛至 12 张 H100（3 组 TP=4，基线安全利用率 91.4%），73.2% 昼间与尖峰流量经网关溢流至开启 Prompt Cache 的托管 API。月支出由 USD 898,560 降至 USD 301,346，单月释放 USD 597,214（-66.5%）。
3. **第二阶段增效（卡型升级与夜间混部）**：私有合规核心流量在换代周期将 H100 切换为 H200（按 AWS 目录价仅贵 15%、20 ms TPOT 线单价再降 34%），夜间 14 小时接入可抢占离线评测与批处理（[AI-04](./04-train-infer-colocation.md)），并给全部溢出 API 密钥绑定日消费硬顶与每日自动账单对账。

## 第 6 章 · Runbook：AI 平台 FinOps 审计、利用率核查与成本止损清单

以下 12 条检查项适用于月度 FinOps 审计、虚高利用率排查与异常账单止损。所有阈值均可通过 `python3 calc/19.py` 替换本机采购价与吞吐重算（全书收口后亦并入 `tools/arith.py`）。

- [ ] **1. 识别「高 GPU-Util、零有效计算」空转与通信卡死**：执行 PromQL `(DCGM_FI_DEV_GPU_UTIL > 85) and (DCGM_FI_PROF_PIPE_TENSOR_ACTIVE < 0.05) and (DCGM_FI_DEV_POWER_USAGE < 250)`（持续 10 分钟）。命中即判定为单 SM 空转、NCCL Spin-wait 或训练挂起，联动 [AI-05](./05-distributed-training-fault-tolerance.md) 抓 NCCL Flight Recorder 并终止或隔离异常作业。
- [ ] **2. 校验 DCGM Profiling 活性并防静默归零**：执行 PromQL `(DCGM_FI_DEV_POWER_USAGE > 350) and (DCGM_FI_PROF_GR_ENGINE_ACTIVE == 0)`（或对照 `DCGM_FI_PROF_SM_ACTIVE == 0` 持续 5 分钟）。命中说明触发类似 `dcgm-exporter` #662 的模块失活，立即封锁闲置回收动作，在容器内跑 `dcgmi dmon -e 1001,1002,1004,1005 -c 1` 探活并查 `nv-hostengine` 日志升级版本。
- [ ] **3. 清洗 `DCGM_FI_DEV_GPU_UTIL` 溢出脏点**：在 Recording Rule 与 FinOps ETL 入口过滤 `0 <= DCGM_FI_DEV_GPU_UTIL <= 100`（拦截 Issue #418 / #199 的 `113,522` 或 `4,294,967,295` 异常点）；单节点剔除占比超 0.1% 时标记驱动/DCGM 缺陷并排期升级。
- [ ] **4. 区分 Decode 池与 Prefill/训练池的健康基线**：训练与 Prefill 池盯 `DCGM_FI_PROF_SM_ACTIVE >= 0.80` 且 `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE >= 0.35`；Decode 池改盯 `DCGM_FI_PROF_DRAM_ACTIVE >= 0.60` 与 KV 水位 65%–75%，避免因 Decode Tensor Core 活跃度低（0.07–0.20）误触发缩容。
- [ ] **5. 每周核算每百万 Goodput Token 真实单位成本**：用周期内全口径 GPU 支出除以达标 TTFT/TPOT 的输出 Token 总量，对照 `python3 calc/19.py` 敏感度矩阵。若实际单价超满载甜区 2.5 倍，按批大小（是否落入 $`B < 16`$）与时间利用率（是否 < 40%）两轴排查并合并零散副本。
- [ ] **6. 按月重算专用基线与溢出 API 的临界满载时长 $`H^*`$**：导出过去 30 天小时级输出曲线，算出峰谷比 P/A 与各阶梯持续小时数，运行 `python3 calc/19.py` 更新 $`H^*`$。持续时长低于 $`H^*`$ 的峰值层切入网关溢出 API 或云按需弹性，高于 $`H^*`$ 的基线层锁入 1–3 年承诺或自建，将基线利用率稳守 80%–90%。
- [ ] **7. 审计千卡训练 MFU × ETTR 与现金损耗**：每周拉取 `effective_step_time / wall_clock_time`（ETTR）与实测 MFU。千卡作业 ETTR 连续两周低于 85% 时，用 `python3 calc/19.py` 算例 5 量化沉没现金，优先治理坏卡预检、慢卡在线剔除与异步检查点（[AI-05](./05-distributed-training-fault-tolerance.md)–[AI-07](./07-checkpoint-orchestration-ettr.md)）。
- [ ] **8. 扩容前跑通 TPOT SLO 硬件代际拐点测算**：新增 70B+ 在线推理集群前，用 `python3 calc/19.py` 算例 6 代入业务真实上下文与目标 TPOT。若候选卡型空载 $`T_{\min}`$ 超过目标 TPOT 的 60%（如 4×L40S 跑 70B 达 32.7 ms），驳回低带宽旧卡采购，改评估 H200（FP8）或 B200（FP4 + [AI-15](./15-quantization-drift-eval-gates.md) 精度门禁）。
- [ ] **9. 为全部 API 密钥绑定硬消费上限（含免费与测试额度）**：盘点组织、项目、研发沙箱及赠予额度密钥，逐一配置日/月硬性 Spend Cap 与 HTTP 429 阻断，杜绝无上限密钥（防范第 5.1 节 METR 式 60 万美元失控）；单密钥小时 Token 增速超 7 天 P95 基线 5 倍自动告警并支持一键吊销。
- [ ] **10. 每日执行网关计费与云商原始账单自动对账**：比对模型网关 Spend Log 与 OpenAI / Anthropic / AWS / Azure 账单 API（显式包含 AWS Marketplace 实体下的 Bedrock 第三方模型支出）。偏差超过 3% 触发 P1 审计，排查 `cache_read_input_tokens`、`cache_creation_input_tokens` 与自定义单价表是否命中类似 LiteLLM #26807 / #29145 的错算路径。
- [ ] **11. 监测 Prompt Cache 命中率大幅下滑与前缀破坏**：追踪主力模型 `cached_tokens / prompt_tokens` 比率。命中率较基线显著下滑超 20 个百分点时，排查近期系统提示变更是否把动态时间戳、请求 ID 或易变工具列表塞入前缀头部，修复以恢复 90%–97.5% 缓存读取折扣（[AI-11](./11-kv-cache-prefix-routing.md)、[AI-13](./13-llm-slo-token-rate-limiting.md)）。
- [ ] **12. 异步任务切入 Batch 通道并启用夜间潮汐混部**：梳理无交互实时约束的评测、摘要、标注与合成数据作业；走公有 API 的切换至 50% 折扣 Batch（或 OpenAI 支持该档位的 Flex）端点[[13]](https://developers.openai.com/api/docs/pricing)[[14]](https://platform.claude.com/docs/en/about-claude/pricing)，自有集群通过 Kueue / Volcano 在夜间低谷期混部进在线推理池（[AI-02](./02-gang-scheduling-quotas.md)、[AI-04](./04-train-infer-colocation.md)），把全天机群有效利用率拉过 65%。

## 延伸阅读

- 📎 [AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md)：数据合规限制外部 API 溢出时，用 Spot 弹性与夜间混部填谷的工程实现。
- 📎 [AI-07｜大规模训练运维｜检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化](./07-checkpoint-orchestration-ettr.md)：通过异步检查点与最优保存周期把千卡 ETTR 推过 92%。
- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：本篇 4×H100 Llama 3.1 70B 吞吐基线、KV 安全水位与重算损耗的来源。
- 📎 [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)：通过 Prefill 算力池与 Decode 带宽池异构分工进一步压低单位 Goodput 成本。
- 📎 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md)：把输入/输出与缓存 Token 权重转化为多租户限流与配额控制。
- 📎 [AI-18｜Agent 与 AI 经济性｜Agent 运行时可靠性与防失控：工具调用循环、步数/成本熔断、状态持久化与沙箱池化](./18-agent-runtime-reliability.md)：多步 Agent 死循环的二次方 Token 膨胀与步数/成本熔断设计。
- 📎 [AI-20｜Agent 与 AI 经济性｜GPU 机群容量规划与多区域容灾：交付周期、配额枯竭、跨区流量切换与架构演进](./20-gpu-fleet-capacity-planning.md)：从单集群单位经济学迈向跨区域、长交付周期的机群容量规划。
- 📎 [FAC-19｜AI 设施｜电力容量与供应链：电网接入、交付周期、选址约束与容量规划提前量](https://zyaochen.github.io/sre-facility/19-power-capacity-supply-chain/)：自建集群 TCO 中机柜电力配额与变压器交付周期的物理约束。
- 📎 [FAC-20｜AI 设施｜能效与可持续：PUE、WUE、碳强度口径与需求响应](https://zyaochen.github.io/sre-facility/20-efficiency-sustainability/)：PUE 边界口径、液冷能耗权衡与柔性算力参与电网需求响应。
- 📎 [PLT-16｜容量与经济性｜云平台 FinOps 与可靠性成本权衡：跨 AZ 流量费、预留承诺优化与单位业务成本](https://zyaochen.github.io/sre-platform/16-cloud-finops-unit-economics/)：通用云账单治理、预留实例组合优化与跨可用区流量成本控制。
- 📎 [OBS-18｜AI 遥测与成本｜万卡硬件与通信遥测：DCGM SM 有效利用率、毫秒级功率/PFC 微突发高频采样与训练慢节点（Straggler）定位](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)：DCGM Profiling 计数器、高频功率采样与硬件遥测采集管线细节。

## 参考文献

[1] NVIDIA. NVML API Reference Guide — `nvmlUtilization_t` Struct Reference (online documentation) [https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html)

[2] NVIDIA. NVIDIA DCGM Documentation — Feature Overview (Profiling Metrics) (online documentation) [https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)

[3] NVIDIA. NVIDIA GPU Telemetry Documentation — DCGM Exporter (online documentation) [https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)

[4] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, et al. PaLM: Scaling Language Modeling with Pathways. arXiv:2204.02311 (2022) [https://arxiv.org/abs/2204.02311](https://arxiv.org/abs/2204.02311)

[5] Meta Llama Team. The Llama 3 Herd of Models. arXiv:2407.21783 (2024) [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[6] Myeongjae Jeon, Shivaram Venkataraman, Amar Phanishayee, Junjie Qian, Wencong Xiao, Fan Yang. Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads. USENIX ATC '19 (2019) [https://www.usenix.org/conference/atc19/presentation/jeon](https://www.usenix.org/conference/atc19/presentation/jeon)

[7] Amazon Web Services. Amazon EC2 P5 Instances Specifications (online documentation) [https://aws.amazon.com/ec2/instance-types/p5/](https://aws.amazon.com/ec2/instance-types/p5/)

[8] Amazon Web Services. Amazon EC2 On-Demand Pricing Catalog — US East (N. Virginia) Linux (accessed December 2026) [https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json)

[9] Amazon Web Services. Amazon EC2 P6e-GB200 UltraServers and P6-B200 Instances Specifications (online documentation) [https://aws.amazon.com/ec2/instance-types/p6/](https://aws.amazon.com/ec2/instance-types/p6/)

[10] Microsoft Azure. ND-H100-v5 Size Series — Azure Virtual Machines Documentation (online documentation) [https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ndh100v5-series](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ndh100v5-series)

[11] Microsoft Azure. Azure Retail Prices API — `Standard_ND96isr_H100_v5` East US (accessed December 2026) [https://prices.azure.com/api/retail/prices?%24filter=armSkuName%20eq%20%27Standard_ND96isr_H100_v5%27%20and%20armRegionName%20eq%20%27eastus%27](https://prices.azure.com/api/retail/prices?%24filter=armSkuName%20eq%20%27Standard_ND96isr_H100_v5%27%20and%20armRegionName%20eq%20%27eastus%27)

[12] Google Cloud. Accelerator-Optimized Machine Family Documentation (A3 / A4 Series) (online documentation) [https://cloud.google.com/compute/docs/accelerator-optimized-machines](https://cloud.google.com/compute/docs/accelerator-optimized-machines)

[13] OpenAI. OpenAI API Pricing (accessed December 2026) [https://developers.openai.com/api/docs/pricing](https://developers.openai.com/api/docs/pricing)

[14] Anthropic. Claude Platform Documentation — Pricing (accessed December 2026) [https://platform.claude.com/docs/en/about-claude/pricing](https://platform.claude.com/docs/en/about-claude/pricing)

[15] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[16] NVIDIA. NVIDIA H200 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h200/](https://www.nvidia.com/en-us/data-center/h200/)

[17] NVIDIA. NVIDIA L40S GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/l40s/](https://www.nvidia.com/en-us/data-center/l40s/)

[18] NVIDIA. NVIDIA DGX B200 Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/dgx-b200/](https://www.nvidia.com/en-us/data-center/dgx-b200/)

[19] NVIDIA Technical Blog. NVIDIA Blackwell Delivers Massive Performance Leaps in MLPerf Inference v5.0 (2025) [https://developer.nvidia.com/blog/nvidia-blackwell-delivers-massive-performance-leaps-in-mlperf-inference-v5-0/](https://developer.nvidia.com/blog/nvidia-blackwell-delivers-massive-performance-leaps-in-mlperf-inference-v5-0/)

[20] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, Ricardo Bianchini. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. IEEE/ACM ISCA '24, arXiv:2311.18677 (2024) [https://arxiv.org/abs/2311.18677](https://arxiv.org/abs/2311.18677)

[21] METR. Update on Security at METR (2026) [https://metr.org/blog/2026-08-31-security-update/](https://metr.org/blog/2026-08-31-security-update/)

[22] Amazon Web Services. Detecting unusual spend with AWS Cost Anomaly Detection — AWS Billing and Cost Management User Guide (online documentation) [https://docs.aws.amazon.com/cost-management/latest/userguide/manage-ad.html](https://docs.aws.amazon.com/cost-management/latest/userguide/manage-ad.html)

[23] NVIDIA/dcgm-exporter Contributors. Issue #662: `DCGM_FI_PROF_GR_ENGINE_ACTIVE` silently reports 0 for all GPUs despite active workloads; recovers after `dcgmi dmon -e 1001` is run. GitHub (2026) [https://github.com/NVIDIA/dcgm-exporter/issues/662](https://github.com/NVIDIA/dcgm-exporter/issues/662)

[24] NVIDIA/dcgm-exporter Contributors. Issue #418: `DCGM_FI_DEV_GPU_UTIL` abnormal point. GitHub (2024) [https://github.com/NVIDIA/dcgm-exporter/issues/418](https://github.com/NVIDIA/dcgm-exporter/issues/418)

[25] NVIDIA/DCGM Contributors. Issue #199: Data Corruption on `dcgm_fi_dev_gpu_util` Metric. GitHub (2024) [https://github.com/NVIDIA/DCGM/issues/199](https://github.com/NVIDIA/DCGM/issues/199)

[26] BerriAI/litellm Contributors. Issue #26807: [Bug]: Cached prompt tokens billed as regular input in custom pricing cost path. GitHub (2026) [https://github.com/BerriAI/litellm/issues/26807](https://github.com/BerriAI/litellm/issues/26807)

[27] BerriAI/litellm Contributors. Issue #29145: [Bug]: bedrock Anthropic: `cache_creation_input_token_cost` and `cache_read_input_token_cost` silently billed at 0 USD. GitHub (2026) [https://github.com/BerriAI/litellm/issues/29145](https://github.com/BerriAI/litellm/issues/29145)

---

上一篇：[AI-18｜Agent 与 AI 经济性｜Agent 运行时可靠性与防失控：工具调用循环、步数/成本熔断、状态持久化与沙箱池化](./18-agent-runtime-reliability.md) · [目录](./README.md) · 下一篇：[AI-20｜Agent 与 AI 经济性｜GPU 机群容量规划与多区域容灾：交付周期、配额枯竭、跨区流量切换与架构演进](./20-gpu-fleet-capacity-planning.md)
