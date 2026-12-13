# AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离

> **一句话**：在线推理的昼夜双峰与离线训练天然互补，但合并 GPU 池的成败取决于四条硬边界：整节点借出的最小驻留窗口、云厂商 30–120 s Spot 通知窗口与落盘带宽比、早高峰抢回节点的冷热耗时，以及同卡共享下的 HBM 显存上限、PCIe/HBM 带宽争抢与 MPS 致命故障连坐域。生产集群的稳态主力解是整节点潮汐翻转配热路径直载，同卡切分仅用于小模型或同信任域轻量填缝。
>
> 🎯 **这篇文档解决什么问题**：算力混部与弹性池在生产中反复出现四个反直觉现象。第一，夜间大片推理 GPU 闲置，强行拉高借出比例后，早高峰节点抢回耗费近 3 分钟，在线排队反而恶化；第二，用 70% 折扣 Spot GPU 跑 128 卡同步训练，核对有效步数后单位产出成本反而比按需贵超一半；第三，把 70B 推理与离线任务塞进同张 80 GB 卡并设 CUDA MPS 比例，在线 ITL P99 仍从 26 ms 跳至近 100 ms，甚至离线越界写直接带崩同卡在线推理；第四，Karpenter 收到 AWS 2 分钟 Spot 通知排空，底层 EC2 已销毁，集群仍挂着 `NotReady` 僵尸节点超 16 分钟。
>
> 使用方式：第 1 章算整节点潮汐借出收益与缓冲代价；第 2 章算三大云 Spot 窗口落盘与 ETTR 盈亏平衡；第 3 章拆解角色翻转冷热预算；第 4 章划定同节点/同卡硬边界；第 5 章剖析两起开源公开事件与一组抢回推演。值班排障直翻第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **节点级潮汐填谷能把推理池利用率从 54.2% 拉到 89.5%，但过度保守缓冲会吞掉逾两成收益**：256 台 8×H100（2,048 卡）、峰值 204 节点、峰谷比 3.6:1、15% 缓冲的双峰算例（`calc/04.py`）下，纯专用池利用率仅 54.2%，每日 22,535.0 GPU-小时闲置（3.00 美元/卡·小时计日沉没 67,605 美元）。借出连续闲置 ≥ 2 小时整节点后，扣除 225 次翻转损耗（120.0 GPU-小时）与 5% 训练开销，日净释放 17,381.2 GPU-小时（35.4%，等效 724.2 卡），总利用率升至 89.5%，日省 52,144 美元（年省 1,903 万美元）。缓冲从 10% 抬到 25% 会让净释放从 776.0 卡降至 616.5 卡（少 159.5 卡）。
- **Spot 折扣能否省钱由节点数、中断频率与通知落盘比决定，128 卡同步作业盲跑反亏 50.6%**：AWS EC2 提供 2 分钟中断通知与 Rebalance 建议[[1]](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)[[2]](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/rebalance-recommendations.html)，GCP 默认 30 秒关机期（可配 120 秒元数据预通知）[[3]](https://cloud.google.com/compute/docs/instances/spot)，Azure 提供 30 秒通知[[4]](https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms)。单台 8 卡写 160 GiB 优化器状态经 25 Gbps 需 55.0 s，超 30 s 窗口；16 机 128 卡同步训练在单机 MTBF 4 h（作业 0.25 h）下，30 min 定期存盘盲跑 ETTR 跌至 19.0%，3 折 Spot 反比按需贵 50.6%；改用 120 s 优雅落盘后 ETTR 回升至 62.9%，转为净省 54.5%。
- **早高峰节点抢回是潮汐架构的 SLO 生死线，热路径把耗时从 178.2 s 压到 30.5 s**：8×H100 节点切回 Llama 3.1 70B BF16（131.42 GiB）推理时，冷路径等训练同步写远端检查点（90.0 s）加 25 Gbps 拉权重（45.2 s）与完整 CUDA Graph 捕获（25.0 s）共 178.2 s，在 1.8%/min 爬坡下多吃 5.34% 热备缓冲；热路径用 10.0 s 异步驱逐加本地 RAM/NVMe 经 PCIe Gen5（40 GB/s）3.5 s 直载（参考 ServerlessLLM[[18]](https://www.usenix.org/conference/osdi24/presentation/fu)），压至 30.5 s，额外缓冲仅 0.92%。
- **同卡训推混部受显存缝隙、共享带宽与 MPS 故障连坐三重硬约束，不作大规模主力解**：单张 H100（80.0 GiB 基数，0.90 上限 72.0 GiB）装下 70B TP=4 权重（32.85 GiB）、运行时（4.00 GiB）与最小安全 KV（24.00 GiB）后仅余 11.15 GiB，装不下 7B 全量训练（104.31 GiB）或 7B LoRA（18.5 GiB）；共享 50.0 GB/s PCIe Gen5 时，训练占 30.0 GB/s 令 1.25 GiB KV 卸载从 26.8 ms 放慢 2.50 倍至 67.1 ms；60 ms 后台不可抢占大算子叠加 35% HBM 争抢把 26.2 ms Decode ITL 推至 99.2 ms（3.79 倍）；且 NVIDIA MPS 下单客户端 `Xid 31` 会广播给同卡全部进程连坐退出[[6]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)[[23]](https://github.com/flashinfer-ai/flashinfer/issues/9484)。
- **控制面细节决定回收成败**：Karpenter Issue #3562 与 #3383 显示，长 `terminationGracePeriodSeconds`、阻断型 PDB 或 `do-not-evict` 会在 2 分钟 Spot 窗口内卡死排空并滞留僵尸节点超 16 分钟[[25]](https://github.com/aws/karpenter-provider-aws/issues/3562)[[26]](https://github.com/aws/karpenter-provider-aws/issues/3383)；FlashInfer Issue #9484 证实 CUDA MPS 缩减 SM 数与物理 `%smid` 失配会直接诱发 `Xid 31` 越界写[[23]](https://github.com/flashinfer-ai/flashinfer/issues/9484)[[24]](https://github.com/flashinfer-ai/flashinfer/pull/9499)。

本篇落点全书四个维度：算力与拓扑对比整节点池、MIG、MPS/Green Contexts 与算子级调度（承接 [AI-01](./01-gpu-pooling-fragmentation.md)、[AI-02](./02-gang-scheduling-quotas.md)、[AI-03](./03-topology-aware-placement.md)，节点硬件见 [SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)，CPU/内存混部见 [SYS-16](https://zyaochen.github.io/sre-system/16-colocation-isolation/)）；时延与显存核算权重直载、PCIe 卸载与非抢占 Kernel 对 ITL 的冲击（衔接 [AI-09](./09-inference-queueing-kv-memory.md)、[AI-12](./12-model-weight-distribution-scaling.md)）；正确性与韧性拆解 Spot 排空、优雅检查点与 MPS 故障域（衔接 [AI-05](./05-distributed-training-fault-tolerance.md)、[AI-07](./07-checkpoint-orchestration-ettr.md)、[CTL-19](https://zyaochen.github.io/sre-control/19-training-job-control/)）；效能与经济性以净 GPU-小时与 Goodput 单位成本取代纸面折扣（衔接 [AI-19](./19-ai-finops-unit-economics.md)）。

![潮汐弹性与训推混部有四层隔离边界，越向下干扰耦合越硬](assets/04-train-infer-colocation/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 昼夜潮汐算术 | 夜间闲置推理卡能榨出多少有效训练算力，缓冲该留多厚 | 双峰曲线、最小驻留窗口、翻转损耗与缓冲敏感性 | `calc/04.py`、Kueue/Volcano 弹性队列 |
| 第 2 章 · Spot 回收与盈亏平衡 | 30 s 与 120 s 通知够不够存盘，多大规模跑 Spot 会反亏 | 通知通道、带宽落盘校验、更新过程 ETTR 与冗余训练 | EventBridge/IMDS、SkyPilot、Karpenter |
| 第 3 章 · 节点角色翻转预算 | 早高峰抢回节点为什么慢，冷热切换差在哪里 | 异步驱逐、本地 NVMe/RAM 权重缓存、精简 Graph 预热 | `calc/04.py`、ServerlessLLM 本地缓存 |
| 第 4 章 · 同卡混部硬边界 | 为什么不把大模型训练和在线推理塞进同一张卡 | HBM 缝隙、PCIe 争抢、大算子阻塞与 MPS 故障连坐 | `nvidia-smi`、DCGM、Green Contexts |
| 第 5 章 · 典型故障与公开事故 | Spot 排空与 MPS 混部在生产中具体怎么翻车 | PDB/Finalizer 僵尸节点、MPS `%smid` 越界 Xid 31 | `kubectl describe node`、`dmesg`、Issue 日志 |
| 第 6 章 · Runbook | 值班与上线评审怎样校验潮汐、Spot 与混部护栏 | 12 条量化检查项、阈值与一键止损动作 | PromQL、`kubectl`、DCGM、`calc/04.py` |

## 第 1 章 · 昼夜潮汐弹性：从 54.2% 纯推理池到 89.5% 混合池的节点级借出算术

面向终端用户的在线推理集群普遍呈现鲜明的昼夜双峰，按峰值叠加安全冗余采购的专用池全天将近一半 GPU-小时在空转。将夜间闲置整节点借出给可抢占离线训练、批推理或评测，是隔离最彻底、回报最直接的池化手段。

### 1.1 24 小时双峰推理负载与专用池的沉没空闲

以一套 256 台 8×H100 SXM 节点的在线推理池为例（`calc/04.py` 的 `tidal_cluster_economics()`）：总计 2,048 张 GPU，单日物理总容量为 $`256 \times 8 \times 24 = 49{,}152.0`$ GPU-小时。峰值需求为 204.0 台节点，允许在峰值时刻保留最高 25% 冗余（$`204 \times 1.25 = 255 \le 256`$）。

模型采用标准双峰昼夜曲线（11:00 与 21:00 双峰，04:00 谷底），基准峰谷比（PVR）为 3.6:1，在线池按每小时预测需求的 15% 保留实时安全缓冲（`reserved = ceil(demand × 1.15)`）。24 小时内推理实际消耗 26,617.0 GPU-小时，含缓冲预留 30,688.0 GPU-小时，原始空闲 22,535.0 GPU-小时。纯专用推理池的日均真实利用率仅 54.2%，按单卡 3.00 美元/小时折旧与机房示意成本算，每日空闲沉没 67,605 美元（年化 2,468 万美元）。

### 1.2 节点级潮汐借出的最小驻留窗口与翻转损耗

AntMan（OSDI '20）在阿里巴巴数千张 GPU 生产集群上验证了按优先级共享空闲算力的路径[[11]](https://www.usenix.org/conference/osdi20/presentation/xiao)，微软 Singularity 进一步提出默认让作业可抢占、可迁移与可弹性伸缩的全局池化模型[[20]](https://arxiv.org/abs/2202.07848)。节点级潮汐借出落地时需守住两条规则，防止高频抖动吃光收益：

1. **最小驻留窗口约束**：仅当空闲节点在预测窗口内具备至少连续 2 小时（`min_loan_hours = 2`）的闲置期才触发角色翻转；不足 2 小时的零碎谷值留作额外在线缓冲。
2. **双程翻转与训练开销显式扣减**：每次借出加抢回双程计入 4.0 分钟不可用窗口，同时对借出时段扣减 5% 的训练检查点与启动开销。

按此规则对 256 台节点逐小时切分，`calc/04.py` 每 2 小时节点轨迹如下：

| 时刻 | 推理实际需求（台） | 推理预留含 15% 缓冲（台） | 潮汐借出训练（台） | 集群状态 |
|---|---:|---:|---:|---|
| 00:00 | 144.3 | 166 | 90 | 午夜回落，首批整节点借出 |
| 02:00 | 85.1 | 98 | 158 | 深度低谷，超六成池容转离线 |
| 04:00 | 56.7 | 66 | 187 | 全天谷底，单时刻借出峰值 187 台 |
| 06:00 | 73.0 | 84 | 172 | 黎明前维持高借出，准备回收 |
| 08:00 | 124.6 | 144 | 112 | 早高峰爬坡，加速分批抢回 |
| 10:00 | 174.2 | 201 | 55 | 接近早峰，仅余少量借出 |
| 12:00 | 178.7 | 206 | 50 | 午间小峰，保留 50 台离线槽位 |
| 14:00 | 145.6 | 168 | 88 | 午后浅谷，二次填谷窗口 |
| 16:00 | 129.5 | 149 | 104 | 午后谷底，百台弹性批处理 |
| 18:00 | 158.5 | 183 | 73 | 晚峰爬坡，提前触发抢回 |
| 20:00 | 198.1 | 228 | 28 | 晚间主峰，推理预留冲至 228 台 |
| 22:00 | 195.5 | 225 | 31 | 晚峰尾部，待 23:00 后释放 |

全天汇总清晰展现潮汐填谷净收益：24 小时共发生 225 次整节点翻转，双程损耗仅 120.0 GPU-小时（占总容量 0.24%）；原始借出 18,416.0 GPU-小时，扣除损耗与 5% 训练开销后净产出 17,381.2 GPU-小时/天（占集群 35.4%），集群总利用率从 54.2% 跃升至 89.5%（提升 35.4 个百分点），等效多出一套 724.2 卡（90.5 节点）的独立训练池，日省 52,144 美元，年省 1,903 万美元（19.03M 美元）。

![昼夜潮汐借出夜间节点，集群利用率从 54.2% 升至 89.5%](assets/04-train-infer-colocation/fig-02.svg)

### 1.3 峰谷比与安全缓冲的敏感性边界

固定 256 台节点与 204 台峰值需求不变，扫描跨时区（2.0:1）、单主时区（3.6:1）与强作息（5.0:1）三种峰谷比，以及 10%、15%、25% 三档安全缓冲，`calc/04.py` 敏感性矩阵如下：

| 峰谷比 (PVR) | 安全缓冲 | 纯专用利用率 | 潮汐总利用率 | 净训练占比 | 等效独立训练 GPU（卡） |
|---|---:|---:|---:|---:|---:|
| 2.0:1 | 10% | 62.0% | 91.8% | 29.8% | 610.9 |
| 2.0:1 | 15% | 62.0% | 88.8% | 26.8% | 549.6 |
| 2.0:1 | 25% | 62.0% | 83.0% | 20.9% | 429.0 |
| 3.6:1 | 10% | 54.2% | 92.0% | 37.9% | 776.0 |
| 3.6:1 | 15% | 54.2% | 89.5% | 35.4% | 724.2 |
| 3.6:1 | 25% | 54.2% | 84.3% | 30.1% | 616.5 |
| 5.0:1 | 10% | 51.4% | 92.2% | 40.8% | 834.7 |
| 5.0:1 | 15% | 51.4% | 89.6% | 38.2% | 782.9 |
| 5.0:1 | 25% | 51.4% | 84.8% | 33.4% | 683.7 |

跨时区平缓流量（2.0:1）已把纯专用池推到 62.0%，潮汐净释放缩窄至 20.9%–29.8%；单时区强作息（5.0:1）则可释放 33.4%–40.8%（683.7–834.7 卡）。更关键的是，安全缓冲厚度直接用训练算力买单：在 3.6:1 基准下，把缓冲从 10% 提到 25%，等效训练卡数从 776.0 降至 616.5，净少释放 159.5 张 H100。压缩早高峰节点抢回时间、缩小预测误差（[CTL-10](https://zyaochen.github.io/sre-control/10-predictive-scaling-headroom/)），才能把多扣的缓冲还给训练池。

![峰谷比越高潮汐收益越大，缓冲提到 25% 会少释放 159.5 卡](assets/04-train-infer-colocation/fig-03.svg)

## 第 2 章 · Spot 与可抢占 GPU：中断通知窗口、ETTR 盈亏平衡与弹性恢复架构

公有云将跨租户闲置算力打包为深度折扣的 Spot / Preemptible GPU（例如 Google Cloud Spot VMs 标称最高 91% 折扣[[3]](https://cloud.google.com/compute/docs/instances/spot)，Azure Spot VMs 按区域与 SKU 提供浮动折扣价[[4]](https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms)）。但云厂商随时回收实例会把低单价变成高回滚损耗，能否真正省钱取决于通知窗口长度、落盘带宽与同步作业规模三者的算术耦合。

### 2.1 三大云 Spot 中断窗口与信号交付机制

各云厂商的 Spot 回收契约差异显著，架构设计不能用同一套超时参数套用多云：

- **AWS EC2 Spot**：终止或停止前提供尽力而为的 2 分钟（120 s）中断通知（配置 Hibernate 休眠时虽发通知但休眠立即启动，无 2 分钟等待）[[1]](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)。通知经 EventBridge（`EC2 Spot Instance Interruption Warning`）和实例元数据服务（IMDS，官方建议每 5 秒轮询）双通道下发[[1]](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)；另有更早发出的 Rebalance Recommendation 信号，在实例处于高中断风险时提醒业务提前迁移[[2]](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/rebalance-recommendations.html)。
- **Google Cloud Spot VMs**：提供最高 91% 折扣且默认不设最短或最长运行时间上限，发 ACPI G2 Soft Off 后提供尽力而为的 30 秒关机窗口（超时即 ACPI G3 硬断电）[[3]](https://cloud.google.com/compute/docs/instances/spot)。建机时可显式指定 120 秒预通知时长（preemption notice duration）：Compute Engine 先将元数据 `preempted` 置为 `TRUE`，等待 120 秒后再发 ACPI G2 启动 30 秒关机期[[3]](https://cloud.google.com/compute/docs/instances/spot)。
- **Microsoft Azure Spot VMs**：经 Azure Scheduled Events 提供尽力而为的 30 秒驱逐通知，驱逐动作可选 Deallocate（默认）或 Delete；微软另在公测 Azure Spot Plus 以增强预警与运行连续性[[4]](https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms)。

Kubernetes 节点侧还有一道容易漏配的默认值：kubelet 的 `GracefulNodeShutdown` 虽自 1.21 默认开启特性门控，但 `shutdownGracePeriod` 与 `shutdownGracePeriodCriticalPods` 两个配置默认值均为 0，不显式设为非零值则宿主机关机不会给 Pod 留出受控终止宽限期[[10]](https://kubernetes.io/docs/concepts/cluster-administration/node-shutdown/)。EKS 上 Karpenter 通过监听 SQS 中断事件并行 Cordon 排空旧节点并拉起替补节点[[9]](https://karpenter.sh/docs/concepts/disruption/)。

### 2.2 落盘带宽物理校验：为什么 30 秒窗口保不住大模型训练状态

按 $`1\text{ GiB} = 1.07374\text{ GB}`$ 折算十进制网络速率，`calc/04.py` 核算三类状态体积在四种链路下的纯传输落盘耗时：

| 状态体积（每节点） | 10 Gbps (1.25 GB/s) | 25 Gbps (3.125 GB/s) | 100 Gbps (12.5 GB/s) | 本地 NVMe RAID (20.0 GB/s) | 30 s 窗口结论 | 120 s 窗口结论 |
|---|---:|---:|---:|---:|---|---|
| 单节点增量状态（20 GiB） | 17.2 s | 6.9 s | 1.7 s | 1.1 s | 均可落盘 | 充裕 |
| TP=4 70B 权重/状态（131.42 GiB） | 112.9 s | 45.2 s | 11.3 s | 7.1 s | 仅百 G/本地可行 | 25G+ 充裕 |
| 8 卡节点完整优化器状态（160 GiB） | 137.4 s | 55.0 s | 13.7 s | 8.6 s | 仅百 G/本地可行 | 25G+ 可行（余 65 s） |

GCP 默认 30 s 与 Azure 30 s 窗口下，25 Gbps 网卡写 160 GiB 完整优化器状态单传输就需要 55.0 s（尚未算序列化与元数据提交），超时强杀只会留下损坏半成品；即便在 AWS 120 s 窗口下，10 Gbps 低配实例写 160 GiB 仍需 137.4 s 超时。上线前需用 `calc/04.py` 校验有效写带宽与窗口扣除 20 s 控制面开销后的乘积是否覆盖单节点待刷状态体积。

![三大云 Spot 通知仅 30 到 120 秒，160 GiB 落盘需百 G 网卡](assets/04-train-infer-colocation/fig-04.svg)

### 2.3 多节点级联放大与 Spot-按需价格盈亏平衡曲线

紧耦合同步分布式训练中，由 $`N`$ 台 Spot 节点组成的作业只要任意 1 台被回收就触发整组回滚，在独立泊松中断假设下，作业级平均无中断时间按 $`1/N`$ 缩水：

$$M_{\text{job}} = \frac{M_{\text{node}}}{N}$$

采用定期检查点（每 $`\tau`$ 分钟有效计算写耗时 $`\delta`$ 分钟的检查点，中断后耗费 $`R`$ 分钟重申节点并重建通信组）时，由更新过程精确推导，完成一个 $`\tau`$ 周期的期望墙钟时间为 $`(M_{\text{job}} + R)(e^{(\tau + \delta)/M_{\text{job}}} - 1)`$，有效训练时间比（ETTR）为：

$$\text{ETTR}_{\text{blind}} = \frac{\tau}{(M_{\text{job}} + R)\left(e^{(\tau + \delta)/M_{\text{job}}} - 1\right)}$$

对比利用 120 s 通知窗口优雅落盘：平时保持与按需基线一致的 60 分钟硬件兜底检查点（单机硬件 MTBF 720 小时），收到 Spot 通知后在 90 s（1.5 min）内把最新步刷盘，进度损失压到仅最后 1 微步（0.25 min）外加 6.0 min 重调度恢复（共 7.75 min 不可用）。设按需基线在 1 / 8 / 16 节点下 ETTR 分别为 96.69% / 96.11% / 95.46%，盲跑定期存盘设 $`\tau = 30\text{ min}`$、$`\delta = 2\text{ min}`$、$`R = 6\text{ min}`$，并按 $`1/M_{\text{eff}} = 1/M_{\text{job}} + N/720\text{ h}`$ 叠加同口径硬件故障率代入上式。盈亏平衡价格比 $`\alpha_{\text{BE}} = \text{ETTR}_{\text{spot}} / \text{ETTR}_{\text{od}}`$，Spot 为按需价 30%（70% 折扣）时的净有效产出节省率为 $`1 - 0.30 / \alpha_{\text{BE}}`$。`calc/04.py` 完整结果如下：

| 作业规模 | 单节点 MTBF | 作业 MTBF | 盲跑 ETTR | 盲跑盈亏平衡 | 3 折盲跑净省 | 120 s 优雅 ETTR | 优雅盈亏平衡 | 3 折优雅净省 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 单机 8 卡 | 4 h | 4.00 h | 85.5% | 88.4% | +66.1% | 93.7% | 96.9% | +69.0% |
| 单机 8 卡 | 8 h | 8.00 h | 89.5% | 92.6% | +67.6% | 95.2% | 98.4% | +69.5% |
| 单机 8 卡 | 12 h | 12.00 h | 90.9% | 94.0% | +68.1% | 95.7% | 98.9% | +69.7% |
| 单机 8 卡 | 24 h | 24.00 h | 92.3% | 95.4% | +68.6% | 96.2% | 99.5% | +69.8% |
| 单机 8 卡 | 48 h | 48.00 h | 93.0% | 96.2% | +68.8% | 96.4% | 99.7% | +69.9% |
| 单机 8 卡 | 72 h | 72.00 h | 93.2% | 96.4% | +68.9% | 96.5% | 99.8% | +69.9% |
| 8 机 64 卡 | 4 h | 0.50 h | 43.5% | 45.3% | +33.8% | 76.4% | 79.5% | +62.3% |
| 8 机 64 卡 | 8 h | 1.00 h | 64.2% | 66.8% | +55.1% | 85.1% | 88.6% | +66.1% |
| 8 机 64 卡 | 12 h | 1.50 h | 72.9% | 75.8% | +60.4% | 88.5% | 92.1% | +67.4% |
| 8 机 64 卡 | 24 h | 3.00 h | 82.6% | 85.9% | +65.1% | 92.1% | 95.9% | +68.7% |
| 8 机 64 卡 | 48 h | 6.00 h | 87.8% | 91.4% | +67.2% | 94.1% | 97.9% | +69.4% |
| 8 机 64 卡 | 72 h | 9.00 h | 89.6% | 93.3% | +67.8% | 94.8% | 98.6% | +69.6% |
| 16 机 128 卡 | 4 h | 0.25 h | 19.0% | 19.9% | -50.6% | 62.9% | 65.9% | +54.5% |
| 16 机 128 卡 | 8 h | 0.50 h | 43.3% | 45.4% | +33.9% | 75.9% | 79.5% | +62.3% |
| 16 机 128 卡 | 12 h | 0.75 h | 56.3% | 59.0% | +49.1% | 81.4% | 85.3% | +64.8% |
| 16 机 128 卡 | 24 h | 1.50 h | 72.6% | 76.0% | +60.5% | 87.9% | 92.1% | +67.4% |
| 16 机 128 卡 | 48 h | 3.00 h | 82.2% | 86.1% | +65.2% | 91.5% | 95.9% | +68.7% |
| 16 机 128 卡 | 72 h | 4.50 h | 85.7% | 89.8% | +66.6% | 92.8% | 97.2% | +69.1% |

算术划出了清晰的生产红线：单机 8 卡弹性任务在 4 h 高频回收期盲跑 ETTR 仍达 85.5%（优雅 93.7%），3 折净省 66.1%–69.0%，是 Spot 的天然主力；16 机 128 卡同步作业在 4 h 节点 MTBF（作业 MTBF 仅 0.25 h = 15 min）下，30 min 定期存盘的盲跑 ETTR 跌至 19.0%（盈亏平衡 19.9%），即便 Spot 只要 3 折，折算每有效步反而比按需贵 50.6%，而接入 120 s 优雅落盘可把 ETTR 拉回 62.9%、转为净省 54.5%；超过 16 节点的紧耦合训练即便配优雅落盘，6 分钟重调度恢复也会在高频期吞噬大量时间，不宜裸跑纯 Spot。

![128 卡同步作业盲跑 Spot 在 4 小时回收期会反亏 50.6%](assets/04-train-infer-colocation/fig-05.svg)

### 2.4 超越定期检查点的四类 Spot 弹性系统

面对频繁回收，学术界与开源体系提供了四条互补演进路径：

- **跨区域/跨云经纪层（SkyPilot，NSDI '23）**：把多云多区抽象为统一算力经纪层，在 Spot 产能枯竭或被回收时自动跨区、跨云寻找低价池并恢复作业，论文评测较单云或单区最高节省 80% 成本、缩短 2.7× 耗时与 2× 完工时间（跨云 Spot 训练较按需降本 70%）[[14]](https://www.usenix.org/conference/nsdi23/presentation/yang-zongheng)。
- **通用网络弹性并行（Varuna，EuroSys '22）**：微软研究院的 Varuna 通过细粒度微批切分与弹性重配置随 Spot 节点增减动态调整并行度，展示了在便宜 5 倍的 Spot VM 上训练 200B 参数模型的能力[[19]](https://arxiv.org/abs/2111.04007)。
- **流水线气泡冗余计算（Bamboo，NSDI '23）**：针对频繁抢占令传统检查点吞吐大幅下滑的问题，Bamboo 把邻居流水线阶段的冗余计算塞进天然流水线气泡，单节点被回收时邻居直接接管而免停机重读检查点，吞吐较传统检查点提升 3.7 倍，较按需实例降本 2.4 倍[[15]](https://www.usenix.org/conference/nsdi23/presentation/thorpe)。
- **Spot 推理动态重并行（SpotServe，ASPLOS '24）**：面向 LLM 在线推理，随 Spot 节点变化用二分图匹配最小化迁移重并行通信开销，并借云端优雅通知窗口提交细粒度有状态推理进度[[16]](https://arxiv.org/abs/2311.15566)。

检查点最优周期与异步持久化工程细节见 [AI-07](./07-checkpoint-orchestration-ettr.md) 与 [CTL-19](https://zyaochen.github.io/sre-control/19-training-job-control/)；核心规律在于，**Spot 的成本红利不在折扣表上，而在通知窗口驱动的优雅撤离与免重启恢复能力上**。

## 第 3 章 · 节点级角色翻转：排空、权重切换与早高峰热抢回时间预算

潮汐架构最容易在生产翻车的时刻位于角色翻转瞬间，尤其是早高峰流量快速爬坡时能否在数十秒内把借出的训练节点翻回在线推理。

### 3.1 正向借出与反向抢回的不对称 SLO 约束

正向借出（推理 → 训练）的核心诉求是无损排空在途长尾请求：按 [AI-09](./09-inference-queueing-kv-memory.md) 算例，4,000 Token 重尾生成按 30 ms/tok 需 120 s，网关摘流后留 45–90 s 优雅排空上限对离线训练总产出几乎零影响。反向抢回（训练 → 推理）则是直接决定在线 TTFT 的生死线：每晚就绪 1 分钟，1.8%/min 的早高峰爬坡就会把额外近 2% 的并发灌进存量副本，极易冲破 KV 水位拐点诱发 RECOMPUTE 雪崩。

### 3.2 8×H100 节点 70B BF16 角色翻转的冷热时间预算

以一台 8×H100 SXM 节点在离线训练与 Llama 3.1 70B BF16（TP=4 权重 131.42 GiB / 141.11 GB）推理间翻转为例，`calc/04.py` 的 `node_role_flip_budget()` 拆解冷热路径逐阶段耗时：

| 翻转方向与阶段 | 冷路径 (s) | 热路径 (s) | 热路径工程手段 |
|---|---:|---:|---|
| 反向抢回（训练 → 推理）合计 | 178.2 | 30.5 | 压缩 82.9%（5.84× 加速） |
| ① 驱逐训练并保护进度 | 90.0 | 10.0 | 异步内存快照或立即驱逐，不等同步写远端 |
| ② 释放显存与健康快检 | 8.0 | 4.0 | 轻量 ECC/Xid 与显存清零校验 |
| ③ 加载 131.42 GiB 推理权重 | 45.2 | 3.5 | 从 25 Gbps 对象存储改为本地 RAM/NVMe 经 PCIe Gen5（40 GB/s）直载 |
| ④ CUDA Graph 与 KV 初始化 | 25.0 | 10.0 | 精简捕获档位或复用编译缓存 |
| ⑤ 探针校验与流量预热 | 10.0 | 3.0 | 短提示 Warmup 后即并入网关 |
| 正向借出（推理 → 训练）合计 | 204.7 | 76.7 | 压缩 62.5%（2.67× 加速） |
| ① 网关摘流与长尾排空 | 90.0 | 45.0 | 提前切走长上下文新流缩短尾部 |
| ② 卸载推理权重与释放显存 | 6.0 | 4.0 | 权重留驻本地 NVMe/主机内存不删除 |
| ③ 训练镜像与 200 GiB 检查点 | 93.7 | 15.7 | 预置训练镜像（5.0 s）+ 本地 20 GB/s 载入（10.7 s） |
| ④ NCCL 建环与首步预热 | 15.0 | 12.0 | 复用弹性通信组模板并预检 RDMA |

冷路径 178.2 s 里有 135.2 s（75.9%）耗在两处可消除瓶颈上：其一是同步等待训练写远端检查点（90.0 s），早高峰紧急抢回时在线 SLO 优先级远高于保留最后几分钟训练进度，改为 10.0 s 异步内存快照或直接驱逐即可切断阻塞；其二是经 25 Gbps 远端拉取 131.42 GiB 权重（45.2 s），PipeSwitch（OSDI '20）展示了 PCIe 流水线快速上下文切换的潜力[[12]](https://www.usenix.org/conference/osdi20/presentation/bai)，ServerlessLLM（OSDI '24）则通过加载优化格式与主机内存/本地 NVMe 多级近 GPU 缓存跑满 PCIe 带宽[[18]](https://www.usenix.org/conference/osdi24/presentation/fu)（镜像与权重分发见 [AI-12](./12-model-weight-distribution-scaling.md)），让 131.42 GiB 权重经 PCIe Gen5 有效 40 GB/s 通道 3.5 s 完成加载。

![热路径把早高峰节点抢回耗时从 178.2 秒压到 30.5 秒](assets/04-train-infer-colocation/fig-06.svg)

### 3.3 翻转提前量与热备缓冲的耦合算术

设早高峰流量爬升速率为 $`r = 1.8\%/\text{min}`$，为覆盖抢回窗口 $`T_{\text{reclaim}}`$ 内的新增并发，系统需额外预留的提前量缓冲比例为：

$$\Delta H_{\text{lead}} = \frac{T_{\text{reclaim}}}{60} \times r$$

- **冷路径（178.2 s）**：额外消耗 5.34% 热备缓冲，在 256 节点池里等价于多锁住约 14 台整节点（110 张卡）不敢借出；
- **热路径（30.5 s）**：额外缓冲压低至 0.92%，仅占约 2.4 台节点。

配合提前 5–10 分钟的历史周期预测预抢回（[CTL-10](https://zyaochen.github.io/sre-control/10-predictive-scaling-headroom/)），正常工作日可将切换隐藏在爬坡前，30.5 s 热切成为突发热点时的最终保险丝。

## 第 4 章 · 同节点与同卡训推混部的硬边界：显存、PCIe 带宽与 SM 尾延迟隔离

跨时区平缓池或白班低负载时段常诱使团队把离线任务塞进正在跑在线推理的同一节点甚至同一张 GPU。但不同于宿主机 DRAM 充裕且可换页的 CPU 混部（[SYS-16](https://zyaochen.github.io/sre-system/16-colocation-isolation/)），GPU 同卡混部卡在显存缝隙、共享带宽与故障域三道硬墙上。

### 4.1 显存硬上限：70B 在线推理单卡仅余 11.15 GiB 缝隙

沿用 [AI-09](./09-inference-queueing-kv-memory.md) 口径：NVIDIA H100 SXM 标称 80 GB HBM3[[8]](https://www.nvidia.com/en-us/data-center/h100/)（实机 `nvidia-smi` 约 79.65 GiB），算例以 80.0 GiB 为预算基数，按 0.90 上限划出单卡可用空间 72.0 GiB。承载 Llama 3.1 70B BF16（TP=4）在线推理时，单卡刚性显存占用包括 32.85 GiB 权重分片、4.00 GiB 运行时与 CUDA Graph、以及 24.00 GiB 最小安全 KV 池，合计 60.85 GiB，留给离线任务的物理缝隙仅 11.15 GiB（`calc/04.py`）。

对照常见离线负载单卡显存需求：7B BF16 AdamW 全量训练单静态参数与优化器状态即需每参数 16 字节，合 $`7 \times 10^9 \times 16 / 2^{30} = 104.31\text{ GiB}`$，根本装不下；7B LoRA 微调需约 18.5 GiB，同样溢出 11.15 GiB 缝隙；只有约 6.0 GiB 的轻量评测或小模型嵌入才能物理塞入。即使通过 CUDA MPS 的 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` 设显存上限[[6]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)，两方之和仍需留足驱动碎片边际，防止在线扩容 KV 时触发 OOM。

### 4.2 同节点 PCIe 根复合体与主机内存带宽争抢

即便退到同节点不同卡混部（例如 GPU 0–3 跑在线推理、GPU 4–7 跑离线训练），多卡常经 PCIe Switch 共享同一颗 CPU 的 PCIe Root Complex、NUMA 内存通道与宿主机网卡（[SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)）。当两侧共享 50.0 GB/s 有效 PCIe Gen5 x16 带宽，在线推理执行 1.25 GiB（1.342 GB）KV 分级卸载时，`calc/04.py` 算出的争抢放大如下：

| 离线训练占用 PCIe 带宽 | 在线剩余有效 PCIe 带宽 | 1.25 GiB KV 传输耗时 | 相对独占放慢倍数 |
|---:|---:|---:|---:|
| 0.0 GB/s（独占） | 50.0 GB/s | 26.8 ms | 1.00× |
| 15.0 GB/s（轻度 DataLoader） | 35.0 GB/s | 38.3 ms | 1.43× |
| 30.0 GB/s（异步 Checkpoint 落盘） | 20.0 GB/s | 67.1 ms | 2.50× |
| 40.0 GB/s（重 I/O 突发） | 10.0 GB/s | 134.2 ms | 5.00× |

离线刷盘吃走 30.0 GB/s 即令在线 KV 传输放慢 2.50 倍至 67.1 ms，40.0 GB/s 时放大到 5.00 倍（134.2 ms）；因此同节点不同卡混部仍需按 NUMA Socket 与 PCIe Root Complex 硬隔离，并分离网卡与本地 NVMe。

### 4.3 SM 算力抢占、HBM 带宽干扰与非抢占大 Kernel 的尾延迟冲击

将两类任务压入同一张 GPU 后，共享面下沉到 SM、L2 Cache 与 3.35 TB/s HBM3 内存控制器[[8]](https://www.nvidia.com/en-us/data-center/h100/)。GPU 硬件原生缺乏微秒级核函数抢占：后台一旦发射耗时 15–60 ms 的大 GEMM 或通信等待算子，正在以 26.2 ms 步进的在线 Decode（4×H100 64 并发 4K 基线：2.0 ms 固定开销 + 24.2 ms HBM3 带宽耗时，见 [AI-09](./09-inference-queueing-kv-memory.md)）将被阻塞整个残余时长。即便用 CUDA MPS 的 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 或 CUDA Driver API Green Contexts 将 SM 空间按 70/30 隔离[[5]](https://docs.nvidia.com/deploy/mps/index.html)[[7]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)，双方仍共享 L2 与 HBM3 带宽，对重度带宽受限的 Decode 造成 $`1/(1-\beta)`$ 的直接减速。`calc/04.py` 量化了六档场景下的在线 Decode ITL P99：

| 同卡运行场景（基线 26.2 ms） | HBM 带宽损失 | 后台 Kernel 阻塞 | 实算在线 ITL P99 | 相对基线放大 | 50 ms 红线判定 |
|---|---:|---:|---:|---:|---|
| 纯在线推理基线（独占卡） | 0% | 0.0 ms | 26.2 ms | 1.00× | 达标 |
| MPS SM 70/30 + 轻度 HBM 争抢 | 15% | 0.0 ms | 30.5 ms | 1.16× | 达标 |
| MPS SM 70/30 + 重度 HBM 争抢 | 35% | 0.0 ms | 39.2 ms | 1.50× | 逼近红线 |
| 无切分混部 + 15 ms 后台 GEMM | 25% | 15.0 ms | 49.3 ms | 1.88× | 擦线违约 |
| 无切分混部 + 30 ms 后台 GEMM | 35% | 30.0 ms | 69.2 ms | 2.64× | 违约 |
| 无切分混部 + 60 ms 后台大算子 | 35% | 60.0 ms | 99.2 ms | 3.79× | 严重违约 |

前沿软件方案在压低这一干扰上各具针对性：REEF（OSDI '22）改造调度器实现微秒级核函数抢占[[13]](https://www.usenix.org/conference/osdi22/presentation/han)；Orion（EuroSys '24）动态拦截 PyTorch CUDA 发射做算子级互补配对，可将平均 P99 增幅压在 15% 以内[[22]](https://anakli.inf.ethz.ch/papers/orion_eurosys24.pdf)；Tally（ASPLOS '25 / arXiv:2410.07381）通过无侵入线程块切分将高优先级 P99 延迟开销压至平均 7.2%[[21]](https://arxiv.org/abs/2410.07381)；MuxServe（ICML '24）面向多 LLM 端点通过统一显存池与 Prefill/Decode 分离调度提升 SLO 吞吐[[17]](https://arxiv.org/abs/2404.02015)。

然而软件隔离无法绕过驱动级故障域红线：NVIDIA MPS 官方文档明确规定其仅提供有限错误隔离，任一客户端触发致命 GPU 故障（如 `Xid 31`）都会被广播给共享该 GPU 子集的全部客户端，且不指明肇事者，所有受影响进程均需退出[[6]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。

![60 ms 后台不可抢占算子把在线 ITL 从 26.2 推到 99.2 ms](assets/04-train-infer-colocation/fig-08.svg)

### 4.4 整节点翻转与同卡切分的工程选型分界线

四种隔离方案的工程边界对照如下：

| 隔离方案 | 显存与带宽隔离 | 故障域隔离 | 核心工程代价 | 适用场景 |
|---|---|---|---|---|
| 整节点潮汐翻转（推荐） | 物理独占，零运行时争抢 | 节点级独立，无连坐 | 30.5 s 热切与 10%–15% 缓冲 | 70B+ 在线推理与大规模离线训练 |
| 硬件 MIG 切分 | 独立显存通道与 L2，最多 7 实例[[8]](https://www.nvidia.com/en-us/data-center/h100/) | 硬件级故障隔离 | 粒度固定，无跨片 NVLink TP | 7B 以下小模型与轻量评测（[AI-01](./01-gpu-pooling-fragmentation.md)） |
| CUDA MPS / Green Contexts | 仅 SM 与显存限额，L2/HBM 共享[[5]](https://docs.nvidia.com/deploy/mps/index.html)[[7]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html) | Xid 31 牵连同卡全部进程[[6]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html) | ITL 涨 16%–50%，驱动兼容敏感 | 同信任域小模型或短批填缝 |
| 细粒度算子调度（Orion / Tally / AntMan） | 算子级限流，尾延迟 7.2%–15%[[21]](https://arxiv.org/abs/2410.07381)[[22]](https://anakli.inf.ethz.ch/papers/orion_eurosys24.pdf) | 软件层无硬件隔离 | 需拦截 CUDA API 或改框架 | 自研全栈统一运行时集群 |

面向 70B 及以上大模型的生产集群，先落地整节点潮汐翻转与 30.5 s 热切就能收割最稳妥的 35.4% 闲置算力；同卡切分只适合小模型 MIG 硬切分，或在受控同信任域内做轻量缝隙填补。

![整节点翻转是训推混部主解，同卡切分仅作轻量填缝](assets/04-train-infer-colocation/fig-07.svg)

## 第 5 章 · 典型故障与公开事故：Spot 排空卡死、MPS 越界连坐与早高峰抢回失守

潮汐与混部在生产中高频暴露的故障集中在抢占回收窗口与共享隔离边界交界处。下面结合两起开源社区公开事件与一组早高峰推演，还原机制落地时的致命细节。

### 5.1 【公开事件·审计报告】Karpenter GPU Spot 节点中断后因 PDB 与 `do-not-evict` 阻塞导致滞留僵尸态（Issue #3562 与 #3383，2023 年）

2023 年 2 至 5 月，AWS Karpenter 社区连续披露并修复了两起 Spot 节点排空缺陷，暴露了 Kubernetes 控制面保护规则撞上云厂商 2 分钟硬回收窗口时的失控路径。

在 Issue #3562（2023 年 3 月 8 日提交，Karpenter v0.26.1 / EKS v1.24.10）中[[25]](https://github.com/aws/karpenter-provider-aws/issues/3562)，报告者在 `gpu-spot` Provisioner 上运行了配置最长 10 分钟优雅终止期及 `PodDisruptionBudget`（PDB）的 GPU 作业。节点真实事件序列如下：
- **T−22m**：收到 `InstanceSpotRebalanceRecommendation`；
- **T−19m**：AWS 发出 `InstanceSpotInterrupted`（2 分钟中断通知），kubelet 标记 `NodeNotSchedulable`；
- **T−17m**：满 2 分钟窗口后 EC2 强制终止实例，节点报 `NodeTerminatingOnInterruption`、`InstanceTerminating` 并转为 `NodeNotReady`；
- **T−16m 至快照时刻（约 16 分钟）**：底层 EC2 实例已在云控制台消失，Karpenter 仍因 PDB 阻断在 T−16m 记录 `FailedInflightCheck`（`Can't drain node, PDB foo/bar is blocking evictions`），并自 T−19m 起的 19 分钟内累计 10 次 `FailedDraining`；同期 `cloud-node-lifecycle-controller` 在 16 分钟内连续触发 145 次 `DeletingNode`，全被 Karpenter 的节点 Finalizer 拦截，节点滞留僵尸态（完整日志显示约 18 分钟后才被删掉）[[25]](https://github.com/aws/karpenter-provider-aws/issues/3562)。

社区用户 `liorfranko` 证实大规模 Spot 中断超过 PDB 容忍比例时会出现同样僵局，只能手动 `kubectl patch node <nodes> -p '{"metadata":{"finalizers":null}}' --type=merge` 强删 Finalizer 恢复[[25]](https://github.com/aws/karpenter-provider-aws/issues/3562)。更早的 Issue #3383（2023 年 2 月 10 日，Karpenter v0.23.0）则显示 `karpenter.sh/do-not-evict` 注解虽按文档仅阻止自愿缩容，在旧版里却同样拦住了非自愿 Spot 中断排空[[26]](https://github.com/aws/karpenter-provider-aws/issues/3383)。两起问题分别于 2023 年 2 月和 5 月在上游修复，现行文档亦明文规定 `do-not-disrupt` 与阻塞型 PDB 无法阻拦非自愿中断与修复，且排空不得越过节点 `terminationGracePeriod`[[9]](https://karpenter.sh/docs/concepts/disruption/)。部署 Spot GPU 负载时，Pod 优雅终止期需短于云中断窗口，且 PDB 不能卡死批量抢占。

![2 分钟 Spot 窗口遇 PDB 阻塞，已销毁节点卡死 16 分钟](assets/04-train-infer-colocation/fig-09.svg)

### 5.2 【公开事件·审计报告】FlashInfer 在 CUDA MPS 限额下按缩减 SM 数分配却按物理 `%smid` 写入触发 Xid 31（Issue #9484 与 PR #9499，2026 年 11–12 月）

2026 年 11 月 14 日，社区提交 FlashInfer Issue #9484，完整复现了 CUDA MPS 同卡限额下的底层越界崩塌[[23]](https://github.com/flashinfer-ai/flashinfer/issues/9484)。测试环境为 AWS `g7e.2xlarge` 单卡 NVIDIA RTX PRO 6000 Blackwell Server Edition（SM120，188 个物理 SM），宿主机开启 `nvidia-cuda-mps-control`、驱动 `615.71.09`（旧驱动 `595.112.07` 未触发），客户端以 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50` 运行 `vllm serve Qwen/Qwen3.6-27B-FP8`（vLLM 0.33.0、FlashInfer 0.7.2.post1）。

引擎调用 FlashInfer GDN Prefill 内核时触发 `RuntimeError: CUDA driver error: an illegal memory access was encountered`（`#9484` 贴出的堆栈为开启 `CUDA_LAUNCH_BLOCKING=1` 且关闭 vLLM CUDA Graph 的复现日志，其关联的上游 vLLM 报告默认启动时则在 CUDA Graph 捕获阶段即崩溃），宿主机 `dmesg` 记录 `NVRM: Xid (PCI:0000:2b:00): 31 ... MMU Fault: ENGINE GRAPHICS GPC6 GPCCLIENT_T1_12 faulted @ 0x7a02_1ae00000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_WRITE`[[23]](https://github.com/flashinfer-ai/flashinfer/issues/9484)。

根因是软硬件契约错位：FlashInfer GDN Prefill 包装层（`delta_rule_sm120.py` 及 `sm90` 变体）按进程可见 SM 数分配工作区 `workspace_size = get_device_sm_count(device) * 128`，50% MPS 下驱动汇报 `multi_processor_count = 94`，于是仅申请 $`94 \times 128 = 12{,}032`$ 字节（实分 12,288 字节，末址紧贴 `0x7a021ae00000`）；但内核按物理 `%smid` 寄存器寻址 `g_tensormaps.iterator + smid() * 128`。独立 CuPy 探针证实，驱动 `615.71.09` 在 50% / 25% / 10% MPS 限额下虽汇报 94 / 46 / 18 个 SM，实际调度线程块落在了物理 `%smid` 0–107 / 0–59 / 0–27（旧驱动 `595.112.07` 落在 0–93 / 0–45 / 0–17）[[23]](https://github.com/flashinfer-ai/flashinfer/issues/9484)。落在 96–107 号物理 SM 的写入直接越界，遇未映射页即报 `Xid 31`，若下一页已映射则演变为静默张量损坏。

2026 年 12 月 4 日合入的 PR #9499 通过设备侧单线程 NVRTC 探针读取硬件上界寄存器 `%nsmid` 替代 `multi_processor_count` 修复了该缺陷[[24]](https://github.com/flashinfer-ai/flashinfer/pull/9499)。该事件同时放大了第 4 章的架构警示：驱动升级会改变 MPS 下的物理 `%smid` 映射，而 NVIDIA MPS 会把致命 `Xid 31` 广播给同卡全部客户端[[6]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)，让一次离线或单租户核函数越界直接连坐同卡在线推理进程。

### 5.3 【示意】早高峰冷路径抢回超时叠加未隔离混部诱发的级联 SLO 违约

以下为按机制构造的示意场景，数字为算例（取自 `calc/04.py`）。某平台 256 台 8×H100 夜间借出 187 台跑离线训练，沿用 178.2 s 冷路径抢回，并在白班在线节点无切分同卡混部离线批处理。

1. **07:50 抢回受阻**：早高峰以 1.8%/min 爬坡，调度器抢回 60 台节点。训练侧同步把 160 GiB 优化器状态经 25 Gbps 刷回远端（传输 55.0 s、含协调 90.0 s），再远程拉 131.42 GiB 权重（45.2 s）与 Graph 捕获（25.0 s），耗时 178.2 s 才就绪，额外吃掉 5.34% 容量，将存量在线 KV 推过 85%。
2. **07:53 同卡混部雪上加霜**：并发抬升时，同卡未切分离线任务发射 60 ms 大 GEMM 并占走 35% HBM 带宽，在线 Decode ITL P99 从 26.2 ms 跃至 99.2 ms（3.79 倍）；同 Root Complex 刷盘占 30.0 GB/s PCIe，将 1.25 GiB KV 卸载拖慢 2.50 倍至 67.1 ms，诱发重试并致 12 分钟违约。
3. **止损与根治**：应急驱逐同卡离线进程并对阻塞抢回的训练强杀释放整机；根治撤销 70B 在线节点同卡混部，配本地 NVMe 缓存与 10 s 异步驱逐将抢回压至 30.5 s（额外缓冲 0.92%），并在 07:30 启用提前 10 分钟预测预抢回。

## 第 6 章 · Runbook：潮汐弹性、Spot 回收与训推混部排障清单

以下 12 条检查项覆盖潮汐池评审、Spot 自检、角色翻转与混部止损；换卡型或带宽前先跑 `python3 calc/04.py` 重算边界。

- [ ] **1. 核对最小驻留窗口与翻转频次**：查 `sum(increase(tidal_node_role_flips_total[24h]))` 与中位借出时长。单节点每 24 小时翻转超 3 次或中位驻留短于 2 小时则提高最小借出窗口至 2 小时以上并加 15 分钟迟滞带。
- [ ] **2. 校验早高峰抢回耗时与缓冲**：查 `histogram_quantile(0.95, sum by (le) (rate(tidal_reclaim_duration_seconds_bucket[7d])))`。超 45 s 则查是否等训练写远端检查点或远程拉权重，切为 10 s 异步驱逐配本地直载，达标前按 `T_reclaim / 60 * ramp_rate` 补足热备缓冲。
- [ ] **3. 核查 Spot 落盘带宽红线**：跑 `python3 calc/04.py` 核对 `state_GB / eff_BW_GBs > notice_window_s - 20`（如 160 GiB 经 25 Gbps 需 55.0 s 超 30 s 窗口），在 GCP 启 120 s 预通知、升 100 Gbps 实例或改增量检查点。
- [ ] **4. 拦截高风险裸跑 Spot 同步训练**：超 8 节点（64 卡）同步训练核查近 7 天单机 Spot MTBF；`MTBF_node / N < 1.0 h` 且无 120 s 优雅落盘或冗余容错时拦截（16 机 4 h MTBF 3 折盲跑反亏 50.6%），拆小规模或迁回潮汐/按需池。
- [ ] **5. 巡检 Spot 通知延迟与 kubelet 优雅关机**：查 AWS IMDS/SQS 延迟（超 5 s 则修代理）；节点执行 `kubectl get --raw /api/v1/nodes/<node>/proxy/configz | jq '{grace:.kubeletconfig.shutdownGracePeriod, critical:.kubeletconfig.shutdownGracePeriodCriticalPods}'`。默认 `0s` 时按云窗口设非零值（AWS `90s`/`30s`，GCP 默认 30 s 设 `25s`/`10s`）。
- [ ] **6. 审计 Spot 节点池 PDB 与终止宽限期**：跑 `kubectl get pods -A -o json | jq '.items[] | select(.spec.nodeSelector["karpenter.sh/capacity-type"]=="spot") | {ns:.metadata.namespace, name:.metadata.name, grace:.spec.terminationGracePeriodSeconds, dnd:.metadata.annotations["karpenter.sh/do-not-disrupt"]}'`。凡 `grace > 90`（AWS）或 `> 20`（30 s 窗口）或 `minAvailable: 100%` PDB 一律下调并给 NodePool 设有界 `terminationGracePeriod`。
- [ ] **7. 应急清理 Spot 僵尸节点**：`DeletingNode` 连续超 5 分钟且呈 `NotReady,SchedulingDisabled` 时，先用 `aws ec2 describe-instances --instance-ids <id>` 确认底层已 `terminated` 且无卷写入，再按 Karpenter 版本排查中断控制器或清 Finalizer。
- [ ] **8. 审计 70B+ 在线卡混入离线进程**：跑 `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv`。70B+ 在线卡现多于 1 个非推理进程且余显存不足 15 GiB 时驱逐离线进程，补加污点 `workload=online-inference:NoSchedule`。
- [ ] **9. 排查同节点 PCIe 带宽争抢**：跑 `nvidia-smi topo -m` 查在离线卡是否同挂 `PHB`/`PIX`，查 `DCGM_FI_PROF_PCIE_TX_BYTES` 与 `DCGM_FI_PROF_PCIE_RX_BYTES`（[OBS-18](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)）。同 Root Complex 超 30 GB/s 且 KV 卸载超 50 ms 时按 NUMA 迁离离线作业或限速刷盘。
- [ ] **10. 监测同卡混部 ITL P99 熔断**：PromQL 对比混部与独占节点的 `histogram_quantile(0.99, sum by (le) (rate(vllm:inter_token_latency_seconds_bucket[2m])))`。混部节点 ITL P99 高出基线 30% 或破 50 ms 即触发熔断驱逐同卡离线进程。
- [ ] **11. 驱动升级前做 MPS `%smid` 边界预检**：启 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE < 100` 的集群升级驱动或自定义核函数前，灰度机以 10%、25%、50% 限额跑 `%smid` 探针与 Graph 捕获压测，确认按 `%nsmid` 分配且零 `Xid 31`（防 Issue #9484）。
- [ ] **12. `Xid 31` 后 MPS 故障域隔离**：`dmesg` 现 `NVRM: Xid ... 31` 时将该卡同 MPS Server 全部客户端摘流重启；连现两次则打污点隔离、下线同卡混部并排查驱动/硬件（[SYS-20](https://zyaochen.github.io/sre-system/20-gpu-cluster-sre/)）。

## 延伸阅读

- 📎 [AI-01｜算力池化与调度｜GPU 算力池化、虚拟化与碎片算术：MIG、MPS、时间片与整卡装箱](./01-gpu-pooling-fragmentation.md)：MIG、MPS、时间片与碎片算术。
- 📎 [AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额：Kueue、Volcano、抢占公平性与死锁规避](./02-gang-scheduling-quotas.md)：潮汐借用队列配额与抢占公平性。
- 📎 [AI-03｜算力池化与调度｜拓扑感知调度与异构集群：NVLink 域、Rail 对齐与多代 GPU 混跑](./03-topology-aware-placement.md)：弹性训练的 NVLink 与 Rail 拓扑对齐。
- 📎 [AI-07｜大规模训练运维｜检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化](./07-checkpoint-orchestration-ettr.md)：异步检查点持久化与 Young/Daly 周期优化。
- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：70B 4×H100 显存预算与 26.2 ms Decode 基线推导。
- 📎 [AI-12｜在线推理集群｜大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩](./12-model-weight-distribution-scaling.md)：早高峰抢回的本地缓存与 P2P/RDMA 权重分发。
- 📎 [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md)：潮汐与 Spot 有效产出的单位现金成本折算。
- 📎 [SYS-16｜集群与混部｜在离线混部与干扰治理：L3 Cache/内存带宽隔离（RDT）、BPF 调度器与算力回收](https://zyaochen.github.io/sre-system/16-colocation-isolation/)：CPU/内存带宽隔离，与 GPU 侧边界互补。
- 📎 [SYS-18｜AI 系统｜AI 节点系统解剖：HGX/NVL72 机内拓扑、内核驱动、锁页内存风暴与统一内存](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)：PCIe Switch、NUMA 与锁页内存竞争原理。
- 📎 [SYS-20｜AI 系统｜异构调度与万卡节点 SRE：DRA/MIG、DCGM 遥测、Xid/ECC 自愈、降频与静默损坏](https://zyaochen.github.io/sre-system/20-gpu-cluster-sre/)：节点级 `Xid 31` 处置与坏卡自动隔离。
- 📎 [CTL-10｜伸缩与编排｜预测式扩缩与容量缓冲：预测误差、提前量、缓冲量算术与预测失效时的回退](https://zyaochen.github.io/sre-control/10-predictive-scaling-headroom/)：潮汐预测提前量、缓冲厚度与回退控制律。
- 📎 [CTL-19｜算力与流量护栏｜训练作业控制：慢节点检测、Checkpoint 间隔的 Young/Daly 公式与自动重启预算](https://zyaochen.github.io/sre-control/19-training-job-control/)：Young/Daly 公式与可抢占训练自动重启预算。
- 📎 [OBS-18｜AI 遥测与成本｜万卡硬件与通信遥测：DCGM SM 有效利用率、毫秒级功率/PFC 微突发高频采样与训练慢节点（Straggler）定位](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)：DCGM PCIe 带宽与 SM 活跃度定位混部干扰。

## 参考文献

[1] Amazon Web Services. Spot Instance interruption notices — Amazon EC2 User Guide (2026) [https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)

[2] Amazon Web Services. EC2 instance rebalance recommendations — Amazon EC2 User Guide (2026) [https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/rebalance-recommendations.html](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/rebalance-recommendations.html)

[3] Google Cloud. Spot VMs — Compute Engine Documentation (2026) [https://cloud.google.com/compute/docs/instances/spot](https://cloud.google.com/compute/docs/instances/spot)

[4] Microsoft Azure. About Azure Spot Virtual Machines — Microsoft Learn (2026) [https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms](https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms)

[5] NVIDIA. Multi-Process Service (MPS) Overview — NVIDIA GPU Management and Deployment Documentation (2026) [https://docs.nvidia.com/deploy/mps/index.html](https://docs.nvidia.com/deploy/mps/index.html)

[6] NVIDIA. When to Use MPS (Resource Provisioning & Error Containment) — NVIDIA MPS Documentation (2026) [https://docs.nvidia.com/deploy/mps/when-to-use-mps.html](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)

[7] NVIDIA. Green Contexts — CUDA Driver API Reference Manual (2026) [https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)

[8] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[9] Karpenter Authors. Disruption — Karpenter Documentation (2026) [https://karpenter.sh/docs/concepts/disruption/](https://karpenter.sh/docs/concepts/disruption/)

[10] Kubernetes Authors. Node Shutdowns — Kubernetes Documentation (2026) [https://kubernetes.io/docs/concepts/cluster-administration/node-shutdown/](https://kubernetes.io/docs/concepts/cluster-administration/node-shutdown/)

[11] Wencong Xiao, Shiru Ren, Yong Li, Yang Zhang, Pengyang Hou, Zhi Li, Yihui Feng, Wei Lin, Yangqing Jia. AntMan: Dynamic Scaling on GPU Clusters for Deep Learning. USENIX OSDI '20 (2020) [https://www.usenix.org/conference/osdi20/presentation/xiao](https://www.usenix.org/conference/osdi20/presentation/xiao)

[12] Zhihao Bai, Zhen Zhang, Yibo Zhu, Xin Jin. PipeSwitch: Fast Pipelined Context Switching for Deep Learning Applications. USENIX OSDI '20 (2020) [https://www.usenix.org/conference/osdi20/presentation/bai](https://www.usenix.org/conference/osdi20/presentation/bai)

[13] Mingcong Han, Hanze Zhang, Rong Chen, Haibo Chen. Microsecond-scale Preemption for Concurrent GPU-accelerated DNN Inferences (REEF). USENIX OSDI '22 (2022) [https://www.usenix.org/conference/osdi22/presentation/han](https://www.usenix.org/conference/osdi22/presentation/han)

[14] Zongheng Yang, Zhanghao Wu, Michael Luo, Wei-Lin Chiang, Romil Bhardwaj, Woosuk Kwon, Siyuan Zhuang, Frank Sifei Luan, Gautam Mittal, Scott Shenker, Ion Stoica. SkyPilot: An Intercloud Broker for Sky Computing. USENIX NSDI '23 (2023) [https://www.usenix.org/conference/nsdi23/presentation/yang-zongheng](https://www.usenix.org/conference/nsdi23/presentation/yang-zongheng)

[15] John Thorpe, Pengzhan Zhao, Jonathan Eyolfson, Yifan Qiao, Zhihao Jia, Minjia Zhang, Ravi Netravali, Guoqing Harry Xu. Bamboo: Making Preemptible Instances Resilient for Affordable Training of Large DNNs. USENIX NSDI '23 (2023) [https://www.usenix.org/conference/nsdi23/presentation/thorpe](https://www.usenix.org/conference/nsdi23/presentation/thorpe)

[16] Xupeng Miao, Chunan Shi, Jiangfei Duan, Xiaoli Xi, Dahua Lin, Bin Cui, Zhihao Jia. SpotServe: Serving Generative Large Language Models on Preemptible Instances. ACM ASPLOS '24, arXiv:2311.15566 (2024) [https://arxiv.org/abs/2311.15566](https://arxiv.org/abs/2311.15566)

[17] Jiangfei Duan, Runyu Lu, Haojie Duanmu, Xiuhong Li, Xingcheng Zhang, Dahua Lin, Ion Stoica, Hao Zhang. MuxServe: Flexible Spatial-Temporal Multiplexing for Multiple LLM Serving. ICML '24, arXiv:2404.02015 (2024) [https://arxiv.org/abs/2404.02015](https://arxiv.org/abs/2404.02015)

[18] Yao Fu, Leyang Xue, Yeqi Huang, Andrei-Octavian Brabete, Dmitrii Ustiugov, Yuvraj Patel, Luo Mai. ServerlessLLM: Low-Latency Serverless Inference for Large Language Models. USENIX OSDI '24 (2024) [https://www.usenix.org/conference/osdi24/presentation/fu](https://www.usenix.org/conference/osdi24/presentation/fu)

[19] Sanjith Athlur, Nitika Saran, Muthian Sivathanu, Ramachandran Ramjee, Nipun Kwatra. Varuna: Scalable, Low-cost Training of Massive Deep Learning Models. ACM EuroSys '22, arXiv:2111.04007 (2022) [https://arxiv.org/abs/2111.04007](https://arxiv.org/abs/2111.04007)

[20] Dharma Shukla, Muthian Sivathanu, Srinidhi Viswanatha, Bhargav Gulavani, Rimma Nehme, Amey Agrawal, Chen Chen, Nipun Kwatra, Ramachandran Ramjee, Pankaj Sharma, Atul Katiyar, Vipul Modi, Vaibhav Sharma, Abhishek Singh, Shreshth Singhal, Kaustubh Welankar, Lu Xun, Ravi Anupindi, Karthik Elangovan, Hasibur Rahman, Zhou Lin, Rahul Seetharaman, Cheng Xu, Eddie Ailijiang, Suresh Krishnappa, Mark Russinovich. Singularity: Planet-Scale, Preemptive and Elastic Scheduling of AI Workloads. arXiv:2202.07848 (2022) [https://arxiv.org/abs/2202.07848](https://arxiv.org/abs/2202.07848)

[21] Wei Zhao, Anand Jayarajan, Gennady Pekhimenko. Tally: Non-Intrusive Performance Isolation for Concurrent Deep Learning Workloads. ACM ASPLOS '25, arXiv:2410.07381 (2025) [https://arxiv.org/abs/2410.07381](https://arxiv.org/abs/2410.07381)

[22] Foteini Strati, Xianzhe Ma, Ana Klimovic. Orion: Interference-aware, Fine-grained GPU Sharing for ML Applications. ACM EuroSys '24 (2024) [https://anakli.inf.ethz.ch/papers/orion_eurosys24.pdf](https://anakli.inf.ethz.ch/papers/orion_eurosys24.pdf)

[23] FlashInfer Contributors. Issue #9484: [Bug] GDN prefill writes past its tensor-map workspace under CUDA MPS with a thread share below 100% (driver 615.71.09). GitHub (2026) [https://github.com/flashinfer-ai/flashinfer/issues/9484](https://github.com/flashinfer-ai/flashinfer/issues/9484)

[24] FlashInfer Contributors. Pull Request #9499: fix(gdn): size prefill tensor-map workspace by %nsmid under MPS (#9484). GitHub (2026) [https://github.com/flashinfer-ai/flashinfer/pull/9499](https://github.com/flashinfer-ai/flashinfer/pull/9499)

[25] AWS Karpenter Provider Contributors. Issue #3562: Karpenter takes a long time to delete nodes that have been removed by AWS via spot interruption. GitHub (2023) [https://github.com/aws/karpenter-provider-aws/issues/3562](https://github.com/aws/karpenter-provider-aws/issues/3562)

[26] AWS Karpenter Provider Contributors. Issue #3383: Karpenter doesn't completely drain nodes that receive a spot interruption warning when running pods with do-not-evict annotation. GitHub (2023) [https://github.com/aws/karpenter-provider-aws/issues/3383](https://github.com/aws/karpenter-provider-aws/issues/3383)

---

上一篇：[AI-03｜算力池化与调度｜拓扑感知调度与异构集群：NVLink 域、Rail 对齐与多代 GPU 混跑](./03-topology-aware-placement.md) · [目录](./README.md) · 下一篇：[AI-05｜大规模训练运维｜大规模分布式训练容错：NCCL 挂起、弹性重配置、健康预检与坏卡自动隔离](./05-distributed-training-fault-tolerance.md)
