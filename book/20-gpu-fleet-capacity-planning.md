# AI-20｜Agent 与 AI 经济性｜GPU 机群容量规划与多区域容灾：交付周期、配额枯竭、跨区流量切换与架构演进

> **一句话**：GPU 算力的长交付周期（机房供电与整机采购按月乃至按年计）、云上配额与物理容量的双层脱钩以及跨区卡型异构，让传统 CPU 机群「单区失联后临时在备区拉起 100% 算力」的容灾剧本失效。可落地的 GPU 机群韧性建立在两条算术之上：供给侧用滚动订货点与安全库存吸收交付延迟，并以同构训推联合缓冲池削峰填谷；容灾侧将训练拆成跨区异步检查点加弹性缩容续训，将在线推理拆成「薄热备 + 跨区路由 + 模型降档 + 外部 API 溢出」四层保底，以 25% 硬件冗余扛住单区失联。
>
> 🎯 **这篇文档解决什么问题**：线上 GPU 容量与多区容灾存在四个反直觉现象。云账号里获批了数百张 H100 配额，真到单区故障切流扩容时却接连收到容量不足报错，配额审批并不对应机房里的物理空卡；业务按 8% 月增速推进，沿用传统「利用率到 80% 再立项扩容」的习惯，面对 6 个月交付周期会在新卡到货前经历 3.1 个月算力饥饿；三区域推理集群按常规双活思路预留全量 N+1 跨区热备，单冗余硬件每年就耗资 6.728M USD，而允许单区失联期间把 40% 普通流量降档至轻量模型并由外部 API 兜底 20% 峰值，可将冗余卡数减半至 96 张且年溢出费仅 6,144 USD；即便数据面多区隔离，一次全局配额控制面空字段推送或单区 DNS 竞态引发的新机创建冻结，仍能把依赖按需扩容与自动健康切换的集群锁死数小时。
>
> 使用方式：第 1 章拆解 GPU 物理刚性与三大云配额预留规则；第 2 章给出交付提前期安全库存与滚动订货点算术；第 3 章量化跨区异步检查点带宽、弹性降规模续训与 DiLoCo 低通信岛；第 4 章建立在线推理四层保底与训推联合缓冲池模型；第 5 章对照两起真实云基础设施公开事故、一组 MultiKueue 开源缺陷与一个示意场景。值班巡检与演练可直接翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **云上 GPU 配额只是审批许可，不锁物理硅片**：Azure 文档明确将订阅配额（Quota）与物理容量（Capacity）拆成两道独立校验，其按需容量预留（ODCR）在 GPU 序列仅覆盖部分 NC/NV 机型，未纳入旗舰 H100[[6]](https://learn.microsoft.com/en-us/azure/virtual-machines/capacity-reservation-overview)[[7]](https://learn.microsoft.com/en-us/azure/quotas/regional-quota-requests)；AWS Capacity Blocks 最多提前 8 周锁定 UltraCluster 物理块，单块上限 64 台、组织同日上限 256 台，不可取消、迁移或拆分，末日 11:00 UTC 起即开始终止实例[[1]](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)；GCP Dynamic Workload Scheduler（DWS）Calendar 模式需至少提前 87 小时申请、最长 90 天（到期自动删除预留并按终止策略停止或删除实例），Flex-start 排队获批后最长连续运行 7 天[[4]](https://cloud.google.com/compute/docs/instances/create-future-reservations-calendar-mode)[[5]](https://cloud.google.com/compute/docs/instances/about-flex-start-vms)。
- **高增长叠加长交期，80% 利用率再扩容必然断档**：按 `calc/20.py` 示意算例，月增速 $`g = 8\%`$、交付期 $`L = 6`$ 个月（$`\sigma_L = 1.5`$ 个月）、预测残差 CV 10% 时，确定性触发利用率为 63.0%，计入 95% 保障安全库存后降至 50.4%（99% 保障为 46.5%）；沿用 80% 才下单的旧惯例将在到货前承受 3.10 个月算力饥饿，期末缺口 67.4 卡（占总需求 21.2%）。当 $`L = 12`$ 月且 $`g = 12\%`$ 时，95% 触发线更压低至 17.2%。
- **训练跨区容灾靠异步检查点专线与弹性降规模续训**：4 TiB（35,184.4 Gbit）检查点按 80% 跨区专线效率计，RPO 30 分钟需 24.43 Gbps 预算带宽（理想 19.55 Gbps），RPO 2 小时降至 6.11 Gbps（理想 4.89 Gbps），可依托 AWS S3 RTC（99.9% 对象 15 分钟内复制）或 GCS Turbo Replication（双区域 100% 对象 15 分钟 RPO）实现[[16]](https://docs.aws.amazon.com/AmazonS3/latest/userguide/replication-time-control.html)[[17]](https://cloud.google.com/storage/docs/availability-durability)。主区 1,024 卡训练遇 72 小时中断时，备区靠 `torchrun --nnodes=min:max` 用 512 卡以 46% 有效速率立刻续训，可挽回 33.12 等效满集群小时（135,660 USD，约 13.6 万美元），免于 294,912 USD（约 29.5 万美元）的全量空转[[15]](https://docs.pytorch.org/docs/2.15/elastic/run.html)；DeepMind 的 DiLoCo 将跨岛通信量压低 500 倍，按同一环形 AllReduce 口径，70B 模型 500 步平均同步带宽降至 1.51 Gbps（单向权重增量 0.75 Gbps，对比每步全同步 752.6 Gbps）[[14]](https://arxiv.org/abs/2311.08105)。
- **在线推理四层保底把跨区冗余卡数减半**：三区域各 16 台 8×H100 节点（384 活跃 GPU，示意按 4.00 USD/GPU-h、32.00 USD/节点-h 年化折算），承受单区失联的全量 N+1 热备需每区多备 8 节点、三区共 192 张冗余 GPU（50.00%），年冗余成本 6.728M USD。20% 流量降档至 4× 轻量模型可降至 168 卡（5.887M USD）；改用「每区 4 节点薄热备 + 跨区路由 + 40% 流量降档 + 20% 峰值外部 API 溢出」四层保底后，三区仅需 96 张冗余 GPU（25.00%），硬件加年 24 小时溢出费（6,144 USD，约 6.1k USD）合计 3.370M USD，较全量 N+1 节省 49.9%（年省 3.358M USD，约 3.36M USD），盈亏平衡拐点高达 3,285.0 小时/年。
- **训推同构联合缓冲池可省 12.2% 机群并拉高利用率**：推理（日峰 320 卡、夜谷 144 卡，加 80 卡缓冲）与训练（阶梯峰 256 卡、占空比 65.0%）孤岛部署共需 656 GPU（综合利用率 63.0%，年成本 22.986M USD）；同构合并为「320 推理基座 + 80 共享缓冲 + 176 训练底盘」后降至 576 GPU（省 80 卡，年成本 20.183M USD，年省 2.803M USD），综合利用率升至 71.7%，夜间可为训练释放至多 432 卡弹性算力。

本篇收束全书四个核心维度：算力与拓扑把单集群池化与潮汐混部（[AI-02](./02-gang-scheduling-quotas.md)、[AI-03](./03-topology-aware-placement.md)、[AI-04](./04-train-infer-colocation.md)）延伸到跨区配额池与联合缓冲架构；时延与显存将 KV 水位红线（[AI-09](./09-inference-queueing-kv-memory.md)）与冷启动耗时（[AI-12](./12-model-weight-distribution-scaling.md)）转化为跨区接管速率边界；正确性与韧性承接训练检查点（[AI-07](./07-checkpoint-orchestration-ettr.md)）与多商网关降级（[AI-14](./14-model-gateway-routing-fallback.md)），直面全局控制面单点；效能与经济性衔接 [AI-19](./19-ai-finops-unit-economics.md)，量化硬件冗余与降档体验的成本曲线。跨书边界上，电网接入与变压器交期见 [FAC-19](https://zyaochen.github.io/sre-facility/19-power-capacity-supply-chain/)，通用容灾与切流见 [SRE-11](https://zyaochen.github.io/sre-runbook/11-dr-objectives/)、[SRE-12](https://zyaochen.github.io/sre-runbook/12-multi-active-cells/)、[SRE-13](https://zyaochen.github.io/sre-runbook/13-traffic-failover/)，通用容量模型与区域冷启动见 [PLT-13](https://zyaochen.github.io/sre-platform/13-capacity-modeling-demand-forecast/)、[PLT-20](https://zyaochen.github.io/sre-platform/20-regional-cold-start-bootstrap/)；本篇聚焦 GPU 稀缺约束下的配额供给、多区降档与容量缓冲设计。

![GPU 容量与多区容灾由四层约束与保底闭环构成](assets/20-gpu-fleet-capacity-planning/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · GPU 供给物理刚性 | 获批云配额为何仍扩不出卡，跨区卡型异构卡在哪里 | 长交期、配额/容量双层校验、云预留边界 | 云预留 CLI、SKU 兼容矩阵 |
| 第 2 章 · 交付提前期与安全库存 | 利用率到多少就该下单扩容，交期延误怎么兜底 | 指数触发线、需求+交期安全库存、意图式规划 | `calc/20.py`、Auxon 意图模型 |
| 第 3 章 · 训练跨区域容灾 | 检查点跨区复制要多大专线，备区卡不够怎么续训 | RPO 专线算术、弹性缩容续训、DiLoCo 跨区岛 | S3 RTC / GCS Turbo、`torchrun` |
| 第 4 章 · 推理四层保底与联合池 | 如何不花 50% 硬件冗余扛单区失联，训推如何合并 | 四层保底算术、API 溢出拐点、同构联合缓冲池 | `calc/20.py`、模型网关、Kueue |
| 第 5 章 · 典型故障与公开事故 | 控制面冻结、全局配额故障与跨区派发缺口怎样击穿容灾 | 新机创建冻结、全局配额单点、MultiKueue 空窗 | 官方事后总结、GitHub Issue |
| 第 6 章 · Runbook | 容量评审、配额巡检与单区切流演练查什么、怎么判 | 12 项量化检查清单、命令与阈值处置 | 云 CLI、PromQL、`calc/20.py` |

## 第 1 章 · GPU 容量的物理刚性：长交付周期、云配额分离与区域卡型异构

普通无状态微服务的多区域容灾依赖一条隐含前提：计算节点高度同质且可在分钟级从公共云池弹起。高端 GPU 机群同时瓦解了供应速度、池化深度与硬件同质性三条前提。

### 1.1 为什么「单区故障、备区临时扩容 100%」在 GPU 上行不通

现代 AI 基础设施已演进为高密强耦合系统。Meta 在 2024 年 3 月披露了两套 24,576 GPU 规模的训练集群，并在 2024 年底路线图中规划部署 350,000 张 NVIDIA H100 及相当于近 600,000 张 H100 的总算力[[13]](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)。公有云侧，单台 AWS `p5.48xlarge` 封装 8 张 H100（640 GB HBM3）、192 vCPU、2 TiB 内存、900 GB/s NVSwitch 机内互联与 3,200 Gbps EFA 网络，多机依托无阻塞 UltraCluster 织网共置[[3]](https://aws.amazon.com/ec2/instance-types/p5/)。

极高功率密度与专用互联把供给拉成数月到数年的物理链条。园区上游的发电项目并网接入（中位数 61 个月）与大型变压器（80–210 周）详见 [FAC-19](https://zyaochen.github.io/sre-facility/19-power-capacity-supply-chain/)，单机柜供配电改造详见 [FAC-17](https://zyaochen.github.io/sre-facility/17-gpu-rack-power-density/)；即便在既有合规机房内新增整机柜或兑现云厂商大额预留合同，从立项签单、芯片与光模块齐套到织网验收，交付周期仍常落在 3 至 12 个月。受此制约，云厂商不会在单可用区长期空置数百台旗舰 GPU 裸机等待按需客户应急拉起；当单区突发事故引发全区租户同时向邻区扩容时，公共按需池在数秒内耗尽，指望「零热备、出事靠 Auto Scaling 补齐」的方案立刻撞上 `InsufficientInstanceCapacity` 或 `AllocationFailed`。

### 1.2 配额审批与物理锁卡的双层脱钩：三大云 GPU 预留机制对照

三大公有云均把配额审批（行政许可）、物理容量锁定与计费折扣拆成独立轨道，混淆三者是 GPU 容灾最常见的结构性误判：

- **AWS EC2 Capacity Blocks for ML 与 ODCR**：AWS 按需容量预留（ODCR）可即时锁定物理槽位，但处于 `assessing`、`scheduled`、`pending`、`active`、`delayed` 状态的预留均占用按需实例配额且空置照常计费；Savings Plans 与 Regional RI 仅提供账单折扣而不锁定容量[[2]](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-reservations.html)。面向稀缺 GPU（`p5`/`p5e`/`p5en`/`p6-b200`/`p6-b300`/`p6e-gb200`/`p7-rubin` 及 `trn1`/`trn2`）的 Capacity Blocks for ML 最多提前 8 周预订固定日期窗口并共置于 UltraCluster，单块上限 64 台、同一组织同日跨账号上限 256 台；但一经购买不可取消、不可迁移、不可拆分，UltraServer 块不可跨账号共享，末日 11:00 UTC 开始终止实例并于 11:30 UTC 结束（`P6e-GB200` UltraServer 要求至少提前 60 分钟主动终止）[[1]](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)。
- **Google Cloud Dynamic Workload Scheduler（DWS）**：DWS 提供 Calendar 与 Flex-start 两类模式[[4]](https://cloud.google.com/compute/docs/instances/create-future-reservations-calendar-mode)[[5]](https://cloud.google.com/compute/docs/instances/about-flex-start-vms)。Calendar 模式对 GPU/H4D 虚拟机可提前查看 60 天可用量（TPU 为 120 天），提交时开始时间距今至少 87 小时（3 天 15 小时），租期 24 小时至 90 天，到期自动删除预留并按终止策略停止或删除实例[[4]](https://cloud.google.com/compute/docs/instances/create-future-reservations-calendar-mode)。Flex-start 模式支持排队等待从专用容量池整组拨付，启动后可连续运行最长 7 天，超时自动停止或删除[[5]](https://cloud.google.com/compute/docs/instances/about-flex-start-vms)。
- **Microsoft Azure ODCR、两级配额与 Foundry 托管部署**：Azure 文档明确「Quota and capacity are separate checks」——配额按「区域总 vCPU 配额」与「机型家族 vCPU 配额」两级控制，不含物理承诺[[6]](https://learn.microsoft.com/en-us/azure/virtual-machines/capacity-reservation-overview)[[7]](https://learn.microsoft.com/en-us/azure/quotas/regional-quota-requests)。Azure ODCR 虽提供无年限绑定的 SLA 级锁卡，但其公开 GPU 支持列表仅含 `NCasT4_v3`、`NCADSA10_v4`、`NC_A100_v4` 及部分 `NV`/`NG` 机型，并未覆盖 `ND` 系列与 H100[[6]](https://learn.microsoft.com/en-us/azure/virtual-machines/capacity-reservation-overview)。在托管推理侧，Microsoft Foundry 按产品形态（Global / Data Zone / Regional Provisioned）与区域隔离计数配额，将部署拆为 Standard、Provisioned（PTU）与 Batch 三类，并支持通过 Spillover 在 PTU 返回 429 时把溢出流量转向同资源标准池[[8]](https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/provisioned-throughput)[[9]](https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/deployment-types)。

![三大云把 GPU 配额审批与物理容量拆成两道门](assets/20-gpu-fleet-capacity-planning/fig-02.svg)

容灾评审中，仅凭「配额已批」或「已购 RI / Savings Plans」都等同零物理保障；能计入 N-1 切流基数的容量，仅限已处于运行态的活跃热备或带 SLA 的物理容量预留。

### 1.3 跨区卡型异构与互换性折损

不同区域的机房改建与采购批次差异，常造成主区 8×H100 SXM（80 GB HBM3）、备区 8×A100 或 L40S、新区 H200（141 GB HBM3e）的异构格局。与 CPU 跨代仅有 20%–30% 算力差不同，GPU 跨区异构会触发四类硬断裂：

1. **精度指令集断裂**：H100 上部署的原生 FP8 70B 权重切到无原生 FP8 Tensor Core 的 A100 备区时无法直接复跑，软模拟或改加载 BF16 会翻倍显存需求并可能引入精度漂移（门禁见 [AI-15](./15-quantization-drift-eval-gates.md)）。
2. **显存与 TP 拓扑重排**：70B BF16 在 H200 上 TP=2 即可留足 KV 空间，在 H100 上需 TP=4，在 48 GB L40S 上则被迫扩至 TP=8 且失去 NVLink，尾延迟曲线完全不同。
3. **编译产物与镜像失效**：不同 SM 架构（SM80 / SM89 / SM90 / SM100）对应独立的 TensorRT-LLM 引擎与 `torch.compile` 缓存，备区未预构建对应产物会在切换瞬间陷入数分钟编译阻塞（见 [AI-12](./12-model-weight-distribution-scaling.md)）。
4. **同步训练不可混拼**：跨代节点并入同一 NCCL 通信域会被最慢卡型和互联拖成木桶（见 [AI-03](./03-topology-aware-placement.md)）。

因此，多区容量盘点按「同构可互换等价类」逐区建档，明确每个区域能无损承接的旗舰规格与异构备区对应的降档模型，而非简单把全网 GPU 卡数相加。

## 第 2 章 · 交付提前期与滚动订货点算术：安全库存、意图式规划与缺口量化

面对 3 至 12 个月的 GPU 交付周期，容量规划的核心问题转化为时间差算术：给定交付提前期 $`L`$（月）和月需求增速 $`g`$，现有集群用到多少利用率就该发出下一批订单，以及如何为预测残差和交期滑移留出安全库存。

### 2.1 从静态 80% 阈值到动态扩容触发线

设当前峰值 GPU 需求为 $`D_0`$，现有就绪容量为 $`C_{\text{curr}}`$，当前利用率 $`u_0 = D_0 / C_{\text{curr}}`$。按月复利增速 $`g`$ 增长，在经过交付提前期 $`L`$ 个月、新卡刚好通电验收时，需求达到 $`D(L) = D_0 (1 + g)^L`$。为使新卡抵达瞬间不打穿现役容量（$`D(L) = C_{\text{curr}}`$），确定性扩容触发利用率为（与 [FAC-19](https://zyaochen.github.io/sre-facility/19-power-capacity-supply-chain/) 电力提前量公式同构，此处应用于月度 GPU 机群滚动订货）：

$$u_{\text{det}}^* = \frac{D_0}{C_{\text{curr}}} = (1 + g)^{-L}$$

月增速 $`g = 8\%`$、交付期 $`L = 6`$ 个月时，$`(1.08)^6 = 1.587`$，即便零预测误差与零交付延误，利用率触及 63.0% 就已到最后下单点；交期拉长到 9 个月（$`1.999\times`$），利用率刚过 50.0% 就需启动采购。

### 2.2 计入需求误差与交期滑移的安全库存模型

真实 GPU 交付同时承受预测残差（端点相对标准差 $`c_f`$）与交期滑移（实际交期围绕均值 $`L`$ 呈标准差 $`\sigma_L`$ 波动）。对 $`D(L)`$ 关于交期做一阶展开，滑移 $`\Delta L`$ 带来的额外需求增量为 $`D(L)\ln(1+g)\Delta L`$。在两类扰动独立假设下，端点联合变异系数、目标保障分位数 $`z`$（95% 取 $`z_{95}=1.645`$，99% 取 $`z_{99}=2.326`$）对应的安全库存与有效触发利用率为：

$$\text{CV}_{\text{tot}} = \sqrt{c_f^2 + \bigl(\ln(1+g)\cdot\sigma_L\bigr)^2}, \qquad \text{SS}_z = z \cdot D(L)\cdot\text{CV}_{\text{tot}}, \qquad u_{\text{eff}}^* = \frac{(1+g)^{-L}}{1 + z\cdot\text{CV}_{\text{tot}}}$$

若团队固守 80% 利用率才下单（$`C_{\text{curr}} = D_0/0.80`$），从 80% 涨满 100% 仅需 $`T_{\text{wall}} = \ln(1/0.80)/\ln(1+g)`$ 个月，新卡到达前将遭遇 $`T_{\text{starve}} = \max(0, L - T_{\text{wall}})`$ 个月的硬性算力饥饿。下表由 `python3 calc/20.py` 输出（示意基线：$`D_0 = 200`$ 卡，$`c_f = 10\%`$）：

| 交期 $`L`$（$`\sigma_L`$） | 月增速 $`g`$ | 交期增长倍数 | 确定性触发 $`u_{\text{det}}^*`$ | 联合 $`\text{CV}_{\text{tot}}`$ | 95% 安全库存（卡） | 95% 触发线 $`u_{\text{eff,95}}^*`$ | 99% 触发线 $`u_{\text{eff,99}}^*`$ | 80% 才扩期末缺口 | 算力饥饿期（月） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 月（0.75） | 5% | 1.158× | 86.4% | 10.6% | 40.6 | 73.5% | 69.2% | 0.0 卡（0.0%） | 0.00 |
| 3 月（0.75） | 8% | 1.260× | 79.4% | 11.5% | 47.8 | 66.7% | 62.6% | 1.9 卡（0.8%） | 0.10 |
| 3 月（0.75） | 12% | 1.405× | 71.2% | 13.1% | 60.7 | 58.5% | 54.5% | 31.0 卡（11.0%） | 1.03 |
| 6 月（1.50） | 5% | 1.340× | 74.6% | 12.4% | 54.6 | 62.0% | 57.9% | 18.0 卡（6.7%） | 1.43 |
| 6 月（1.50） | 8% | 1.587× | 63.0% | 15.3% | 79.7 | 50.4% | 46.5% | 67.4 卡（21.2%） | 3.10 |
| 6 月（1.50） | 12% | 1.974× | 50.7% | 19.7% | 128.1 | 38.3% | 34.7% | 144.8 卡（36.7%） | 4.03 |
| 9 月（2.00） | 5% | 1.551× | 64.5% | 14.0% | 71.3 | 52.4% | 48.6% | 60.3 卡（19.4%） | 4.43 |
| 9 月（2.00） | 8% | 1.999× | 50.0% | 18.4% | 120.7 | 38.4% | 35.1% | 149.8 卡（37.5%） | 6.10 |
| 9 月（2.00） | 12% | 2.773× | 36.1% | 24.8% | 226.0 | 25.6% | 22.9% | 304.6 卡（54.9%） | 7.03 |
| 12 月（2.50） | 5% | 1.796× | 55.7% | 15.8% | 93.2 | 44.2% | 40.7% | 109.2 卡（30.4%） | 7.43 |
| 12 月（2.50） | 8% | 2.518× | 39.7% | 21.7% | 179.6 | 29.3% | 26.4% | 253.6 卡（50.4%） | 9.10 |
| 12 月（2.50） | 12% | 3.896× | 25.7% | 30.0% | 385.1 | 17.2% | 15.1% | 529.2 卡（67.9%） | 10.03 |

表中呈现两条清晰拐点：第一，交期从 3 个月跨到 6 个月后，80% 才下单的惯例立即崩塌——在 $`g = 8\%`$ 下，饥饿期从 0.10 月跳升至 3.10 月、期末欠卡 67.4 张（占总需求 21.2%）；在 $`L = 12`$ 月且 $`g = 12\%`$ 时，饥饿期长达 10.03 月、缺口高达 529.2 卡（67.9%）。第二，高增速下交期滑移项 $`\ln(1+g)\sigma_L`$ 反超预测残差（如 $`12\%`$ 与 2.5 月交期波动贡献 28.3%，推高联合 CV 至 30.0%、95% 安全库存达 385.1 卡），因此通过季度滚动分批锁单压低 $`\sigma_L`$，比单纯打磨需求预测更省安全库存。

![月增 8% 且交期 6 月时，50.4% 就需触发扩容](assets/20-gpu-fleet-capacity-planning/fig-03.svg)

### 2.3 从电子表格到意图式容量规划（Intent-Based Capacity Planning）

Google SRE 的 Auxon 案例指出，传统电子表格在规模扩大、效率回退或交付延误面前极易过期且缺乏校验；Auxon 将范式转为意图式容量规划——**声明需求与容灾约束而非手工拼装落地细节**（Specify the requirements, not the implementation），由求解器持续结合最新交付进度与效率指标自动生成分配和订货计划[[10]](https://sre.google/sre-book/software-engineering-in-sre/)。

在 GPU 机群落地意图式规划，需把输入拆成三条独立曲线：有机推理增长曲线（按 Token 面积外推并扣减量化/引擎提效）、非有机阶梯需求（百卡至千卡级新模型训练与大客户落地，经立项门禁提前 1–2 个交期录入）以及有效可用供给曲线（扣除在途交期、年度硬件 RMA 损耗，损耗统计见 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)，以及不可互换的异构孤岛）。将交期、容灾降档比率与保障水平写成 GitOps 可审计契约，配合周期性运行 `python3 calc/20.py`，即可在触及 `u_eff95` 当周自动触发滚动采购工单：

```yaml
apiVersion: capacity.sre-ai.io/v1alpha1
kind: GPUFleetIntent
metadata:
  name: llm-prod-serving-global
spec:
  equivalenceClass: hopper-80gb-fp8
  regions: [us-east, us-west, eu-central]
  survivalPolicy:
    failureDomain: region
    surviveLoss: 1
    degradationTier:
      flagshipShare: 0.40
      lightweightShare: 0.40
      lightweightSpeedup: 4.0
      externalApiSpilloverShare: 0.20
  supplyParameters:
    leadTimeMonthsMean: 6.0
    leadTimeMonthsStd: 1.5
    forecastResidualCV: 0.10
    fillRateTarget: 0.95
    rollingBatchMonths: 3
```

## 第 3 章 · 训练作业的跨区域容灾：异步检查点带宽算术、弹性降规模续训与低通信岛

训练作业容忍分钟至小时级中断，却卡在数 TB 检查点跨区搬运与备区无千卡闲置池两道硬约束上。现实解法是解耦「保进度（跨区异步检查点）」与「保推进（备区弹性缩容续训）」，并在更长周期向低通信跨区训练岛演进。

### 3.1 跨区异步检查点复制带宽预算与 RPO 权衡

单集群内的高频本地检查点与 ETTR 优化详见 [AI-07](./07-checkpoint-orchestration-ettr.md)，但同区并行存储与对象存储与计算集群共享区域故障域。构建跨区 RPO 需在本地落盘后启动异步跨区复制。按二进制体量 $`S_{\text{TiB}}`$（$`1\text{ TiB} = 2^{40}\text{ B}`$）、十进制网络带宽（$`1\text{ Gbps} = 10^9\text{ bit/s}`$）及广域网有效效率 $`\eta_{\text{wan}} = 0.80`$ 计算：

$$B_{\text{ideal}} = \frac{S_{\text{TiB}} \times 2^{40} \times 8}{\text{RPO}_{\text{s}} \times 10^9}\text{ Gbps}, \qquad B_{\text{prov}} = \frac{B_{\text{ideal}}}{\eta_{\text{wan}}}$$

以 4 TiB 检查点（35,184.4 Gbit，示意对应约 300B 模型含 FP32 优化器状态）为主基准，并对照 1 TiB 与 16 TiB，`python3 calc/20.py` 输出如下：

| 检查点体量 | 传输比特量（Gbit） | 目标 RPO | 理想净吞吐（Gbps） | 80% 效率预算带宽（Gbps） | 典型专线 / 链路档位 |
|---:|---:|---:|---:|---:|---|
| 1.0 TiB | 8,796.1 | 30 分钟 | 4.89 | 6.11 | 1×10G 专线 |
| 1.0 TiB | 8,796.1 | 2 小时 | 1.22 | 1.53 | 共享 10G 专线 |
| 4.0 TiB | 35,184.4 | 15 分钟 | 39.09 | 48.87 | 1×100G 专线 |
| 4.0 TiB | 35,184.4 | 30 分钟 | 19.55 | 24.43 | 40G/50G 或共享 100G |
| 4.0 TiB | 35,184.4 | 60 分钟 | 9.77 | 12.22 | 2×10G 或 25G 专线 |
| 4.0 TiB | 35,184.4 | 2 小时 | 4.89 | 6.11 | 1×10G 专线 |
| 4.0 TiB | 35,184.4 | 4 小时 | 2.44 | 3.05 | 共享 10G 专线 |
| 16.0 TiB | 140,737.5 | 30 分钟 | 78.19 | 97.73 | 2×100G 专线 |
| 16.0 TiB | 140,737.5 | 2 小时 | 19.55 | 24.43 | 40G/50G 专线 |

![4 TiB 检查点 RPO=30 分需 24.4 Gbps 专线](assets/20-gpu-fleet-capacity-planning/fig-04.svg)

使用云原生对象跨区复制时需盯住三项边界：第一，AWS S3 Replication Time Control（S3 RTC）承诺大多数对象数秒完成、99.9% 的对象在 15 分钟内跨区复制，但明确规定超出前缀请求速率性能指南或超出默认 1 Gbps 复制传输速率配额时 SLA 均不适用，多 Gbps 检查点复制既需打散前缀，也须提前通过 Service Quotas 申请提高 S3 RTC 传输速率配额[[16]](https://docs.aws.amazon.com/AmazonS3/latest/userguide/replication-time-control.html)；第二，Google Cloud Storage Turbo Replication 在双区域桶上提供 15 分钟内 100% 对象 RPO，而普通跨桶复制不提供 RPO 保障[[17]](https://cloud.google.com/storage/docs/availability-durability)；第三，数千个 DCP 分片在广域网乱序抵达，须待全部分片复制队列归零后最后写入 `_SUCCESS` manifest 作为备区唯一一致恢复切点。

从经济性对账看，1,024 卡训练每小时算力成本 4,096 USD（按 4.00 USD/GPU-h 示意）。把低频区域级灾难的跨区 RPO 从 2 小时（损失 8,192 USD）压缩到 30 分钟（损失 2,048 USD），单次仅少损 6,144 USD，却要把跨区复制带宽翻 4 倍（6.11 → 24.43 Gbps）。高频本地落盘（15–30 分钟抗单机故障）叠加低频跨区快照（1–2 小时或里程碑步抗区域灾难）才是均衡方案。

### 3.2 单区失联后的弹性降规模续训与多集群派发边界

主区发生多日级中断时，损失大头不在最后 1–2 小时进度回退，而在死等整集群补齐引发的全停。沿用 1,024 卡训练算例，若主区中断导致全量恢复耗时 72 小时，刚性 Gang 干等将造成 72 满集群小时、合 294,912 USD（约 29.5 万美元）空转沉没。若备区立即从联合缓冲池或低优队列借调 512 卡（50% 规模），经 PyTorch `torchrun --nnodes=min:max` 弹性拉起并做 DCP 重分片[[15]](https://docs.pytorch.org/docs/2.15/elastic/run.html)，按 46% 有效满集群推进速率计，72 小时可挽回 33.12 等效满集群小时（135,660 USD，约 13.6 万美元）：

```bash
torchrun \
  --nnodes=32:64 \
  --nproc-per-node=8 \
  --max-restarts=3 \
  --rdzv-id="${JOB_ID}" \
  --rdzv-backend=c10d \
  --rdzv-endpoint="${RDZV_HOST}:29400" \
  train.py \
    --resume-from-manifest "s3://ckpt-dr-west/run-42/step_084000/_SUCCESS" \
    --target-global-batch-tokens 16777216 \
    --auto-scale-grad-accum true
```

弹性续训需守住三条契约：检查点支持无关世界大小的重分片（[AI-07](./07-checkpoint-orchestration-ettr.md)）、按实际 `WORLD_SIZE` 自动反算梯度累积步以锁定全局批 Token 数、DataLoader 有状态采样器严格续传（[AI-08](./08-training-data-pipeline-posttrain.md)）。在多集群派发层，Kubernetes MultiKueue（自 Kueue v0.9 起 Beta 默认启用）经 Manager 与多区 Worker 集群支持 `AllAtOnce`、`Incremental` 与 `External` 派发，适合批处理与训练找空区落点[[19]](https://kueue.sigs.k8s.io/docs/concepts/multikueue/)；SkyPilot（USENIX NSDI '23）则作为跨云算力代理按可用性、合规与成本在 AWS/Azure/GCP 间自动选址并从对象存储检查点跨云续跑（Kubernetes 执行器为其后续扩展能力）[[18]](https://www.usenix.org/conference/nsdi23/presentation/yang-zongheng)。

![单区失联后弹性缩容续训可挽回 33.1 等效机时](assets/20-gpu-fleet-capacity-planning/fig-05.svg)

### 3.3 架构演进前沿：DiLoCo 跨区低通信岛训练

当单次预训练功耗逼近单个园区变电站上限（见 [FAC-19](https://zyaochen.github.io/sre-facility/19-power-capacity-supply-chain/)），跨区域联合训练成为供给刚需。传统数据并行每步执行全量梯度 AllReduce：对 70B BF16 模型（141.11 GB，约 1,128.9 Gbit），每步 3 秒时环形 AllReduce 平均带宽需求达 752.6 Gbps，难以跨越广域网。

Google DeepMind 的 DiLoCo（Distributed Low-Communication Training）将优化拆为双层：各算力岛内用 AdamW 独立迭代 $`H`$ 步（如 500 步），每 $`H`$ 步跨岛聚合参数增量并由外层 Nesterov 动量更新全局权重[[14]](https://arxiv.org/abs/2311.08105)。C4 数据集 8 岛实验表明，DiLoCo 保持与全同步相当的收敛质量而通信量下降 500 倍，并容忍各岛数据异构及个别算力岛动态离线或并入[[14]](https://arxiv.org/abs/2311.08105)。代入 70B 算例（500 步 × 3 秒 = 1,500 秒同步窗口），按同一 2× 环形 AllReduce 口径，平均跨区同步带宽从 752.6 Gbps 压低 500 倍至 1.51 Gbps（单向权重增量约 0.75 Gbps），使跨三区碎片集群拼出大训练并容忍单岛失联成为工程现实。

## 第 4 章 · 在线推理多区域四层保底与训推联合缓冲池设计

在线推理要求秒级到分钟级恢复，但为昂贵 GPU 堆 50% 跨区空转热备会让单位 Token 成本失去竞争力（参见 [AI-19](./19-ai-finops-unit-economics.md)）。解法是用模型分层降档与外部 API 溢出替换重资产热备，再以同构训推联合缓冲池消化剩余冗余。

### 4.1 三区域 N-1 容灾策略对比：全量热备、模型降档与四层保底算术

设 3 个独立推理区域（R1、R2、R3）各部署 $`N = 16`$ 台 8×H100 节点承接峰值旗舰流量（每区 128 卡，三区活跃 48 节点 / 384 GPU）。示意成本按 3 年预留/自建全口径折算 4.00 USD/GPU-h（32.00 USD/节点-h，年化 35,040 USD/GPU、280,320 USD/节点，8,760 h/年）。承受任意单区失联（N-1）时，若允许比例 $`p_{\text{deg}}`$ 的流量降档至 $`K = 4\times`$ 吞吐轻量模型（如 70B 切 8B），并将比例 $`p_{\text{api}}`$ 峰值溢出至外部多商 API，则失联区等效内部接管节点与每区对称冗余节点为：

$$N_{\text{takeover}} = N \cdot \left((1 - p_{\text{deg}} - p_{\text{api}}) + \frac{p_{\text{deg}}}{K}\right), \qquad N_{\text{stby/reg}} = \left\lceil \frac{N_{\text{takeover}}}{2} \right\rceil$$

按年累计 24 小时区域故障与演练、外部 API 单价取自有 2.5 倍溢价（每等效节点 80 USD/h），`python3 calc/20.py` 输出四种策略对比如下：

| 容灾策略 | 失联区等效接管（节点） | 每区冗余节点（卡） | 三区总冗余（GPU / 冗余率） | 机群总卡数 | 年冗余硬件（USD） | 年 API 溢出（24h） | 年冗余总计（USD） | 较策略 A 节省 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A：全量 N+1 热备（0% 降档） | 16.0 | 8（64） | 192（50.00%） | 576 | 6.728M | 0 | 6.728M | 基线 |
| B：20% 流量降档至 4× 轻量 | 13.6 | 7（56） | 168（43.75%） | 552 | 5.887M | 0 | 5.887M | -0.841M（-12.5%） |
| C：50% 流量降档至 4× 轻量 | 10.0 | 5（40） | 120（31.25%） | 504 | 4.205M | 0 | 4.205M | -2.523M（-37.5%） |
| D：四层保底（40% 轻量 + 20% API） | 8.0 | 4（32） | 96（25.00%） | 480 | 3.364M | 6,144 | 3.370M | -3.358M（-49.9%） |

![四层保底比全量 N+1 省 50% 冗余 GPU 与成本](assets/20-gpu-fleet-capacity-planning/fig-06.svg)

这组算术揭示三条关键工程结论：

1. **整机取整台阶效应**：20% 流量降档（策略 B）把理论每区冗余从 8.0 降至 6.8 节点，向上取整后仍需 7 节点，仅省 24 卡（0.841M USD/年）。敏感性分析显示，在 $`p_{\text{deg}} = 20\%`$ 时，轻量倍率从 4× 提到 8×（理论 13.2 节点）取整后依然需 7 节点（168 GPU、5.887M USD），退回 2×（理论 14.4 节点）则反弹至 8 节点（192 GPU、6.728M USD）。只有将降档比例扩大到 40%–50%（策略 C/D），才能稳定跨过整机台阶，省下 72–96 张 GPU。
2. **外部 API 溢出的高盈亏拐点**：策略 D 比策略 C 少养 3 台节点（24 GPU），每年稳省硬件成本 840,960 USD（0.841M USD），而 20% 流量（3.2 节点等效）以 2.5 倍溢价溢出外部 API 的小时费率仅 256 USD/h，两者盈亏平衡点为：

$$H_{\text{crossover}} = \frac{840{,}960\text{ USD/年}}{256\text{ USD/小时}} = 3{,}285.0\text{ 小时/年（占全年 37.5%）}$$

   只要年故障加演练低于 3,285 小时，用高单价外部 API 兜底最尖的 20% 峰值远比常年养空卡划算，真正要防的是行业共因 429 限流（解法见 [AI-14](./14-model-gateway-routing-fallback.md)）。
3. **业务关键度分级置换硬件冗余**：呼应 Google SRE《Handling Overload》中按关键度返回降级响应的原则[[11]](https://sre.google/sre-book/handling-overload/)，核心付费与 Agent 链路占 40% 留在旗舰池，普通问答与后台摘要占 40% 切轻量模型，20% 弹性溢出外部，在可接受体验退让下砍掉一半冗余开支（年省约 3.36M USD）。

### 4.2 四层接管状态机与防剩余区亚稳态雪崩

策略 D 落地需按递增水位逐级触发，严防盲目切流把剩余两区打进抢占雪崩：

1. **L1 薄热备常驻吸收（0–10 秒）**：两存活区各常驻 4 台热备节点（共 8 节点），预加载旗舰与轻量两套权重，不依赖故障后拉机。
2. **L2 容量感知跨区路由（10–30 秒）**：遵循 Google SRE 前端负载均衡原则，全局路由摘除故障区时结合各存活区实时 KV 余量与排队深度按比例分配，避免静态均分压垮高载区[[12]](https://sre.google/sre-book/load-balancing-frontend/)。
3. **L3 按请求关键度分级降档（30–60 秒）**：存活区热备利用率越过 75% 或 KV 水位越过 72% 时，网关依据 `x-criticality` 将 40% 普通流量切入 4× 轻量池（仅占 1.6 节点），使高优旗舰（6.4 节点）加轻量（1.6 节点）恰好填满 8.0 节点热备。
4. **L4 外部 API 溢出与 KV 熔断兜底**：剩余 20% 峰值转入至少两家异构外部 API（如 Microsoft Foundry Spillover[[8]](https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/provisioned-throughput) 或自建多商网关，见 [AI-14](./14-model-gateway-routing-fallback.md)）；入口硬锁 [AI-09](./09-inference-queueing-kv-memory.md) 验证的 82% KV 水位准入红线与有界队列，宁可快速 429 拒载或外溢，也不令引擎滑入 RECOMPUTE 抢占亚稳态。

![单区失联按热备、跨区、降档、API 溢出四步接管](assets/20-gpu-fleet-capacity-planning/fig-07.svg)

### 4.3 训推联合缓冲池：阶梯式训练与潮汐式推理的同构套利

推理负载呈连续增长加昼夜潮汐（`calc/20.py` 示意：白昼 14 小时峰 320 卡、夜间 10 小时谷 144 卡，日均 246.7 卡，单建池加 25% 缓冲需 400 卡、利用率 61.7%），训练负载呈阶梯突发（峰 256 卡、占空比 65.0%、日均 166.4 卡）。孤岛部署共需 656 GPU（82 节点，综合利用率 63.0%，年成本 22.986M USD）。

依托 [AI-02](./02-gang-scheduling-quotas.md) 配额借用与 [AI-04](./04-train-infer-colocation.md) 潮汐回收，将其改造成**同构联合缓冲池**：保留 320 卡推理基座（夜间释放 176 卡，扣 12% 切换损耗后日均回收 64.5 等效训练卡）、将 80 卡推理缓冲改为共享减震池（平时跑可抢占训练突发，容灾或推理尖峰时 2 分钟内回收）、训练底盘缩至 176 卡（白昼 176+80=256 卡满峰，夜间叠加潮汐可达 432 卡）：

| 部署模式 | 推理基座 | 共享缓冲 | 训练底盘 | 总卡数（节点） | 夜间训练上限 | 综合利用率 | 年化总成本（USD） | 年节省 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 训推孤岛独立池 | 400 GPU | 0 GPU | 256 GPU | 656（82） | 256 GPU | 63.0% | 22.986M | 基线 |
| 同构联合缓冲池 | 320 GPU | 80 GPU | 176 GPU | 576（72） | 432 GPU | 71.7% | 20.183M | -2.803M（-12.2%） |

![同构联合缓冲池省 80 卡，利用率由 63% 升至 71.7%](assets/20-gpu-fleet-capacity-planning/fig-08.svg)

联合缓冲池的三条硬前提缺一不可：其一，推理与训练卡型及互联同构（一旦推理换成 L40S 而训练用 NVL72，互换性即归零）；其二，共享池作业 100% 为支持 60–90 秒异步检查点优雅退出的可抢占载荷，不接纳不可抢占大训练；其三，共享节点本地 NVMe（如 `p5.48xlarge` 的 8×3.84 TB NVMe SSD[[3]](https://aws.amazon.com/ec2/instance-types/p5/)）常驻只读推理权重，避免回收瞬间回源拉对象存储引发冷启动风暴（见 [AI-12](./12-model-weight-distribution-scaling.md)）。

## 第 5 章 · 典型故障与公开事故：控制面冻结、全局配额失灵与跨区派发缺口

纸面完美的多区域方案，在真实生产中常栽在区域控制面冻结、全局共享配额单点与跨集群调度迁移空窗三类盲区上。前三节均严格取材于官方复盘与开源原始 Issue，第四节为按机制构造的示意场景。

### 5.1 【公开事故】AWS `us-east-1` DynamoDB DNS 竞态与 EC2 新机创建中断 8 小时（2025-10-19 至 2025-10-20）

2025 年 10 月 19 日 23:48 PDT 至 10 月 20 日 14:20 PDT，AWS 美东弗吉尼亚区域（`us-east-1`）发生历时约 14.5 小时的重大服务中断。据 AWS 官方事后总结[[22]](https://aws.amazon.com/message/101925/)，起因为 DynamoDB 自动 DNS 管理系统（DNS Planner 与三台冗余 DNS Enactor）中的潜在竞态：延迟执行的 Enactor 在另一台 Enactor 已落新方案并启动清理后覆写旧方案，随后清理流程删掉该旧方案，导致 `dynamodb.us-east-1.amazonaws.com` 留下空 DNS 记录（零 IP）且自动化无法自愈（DynamoDB 报错延续至 10 月 20 日 02:40 PDT）。

对 GPU 容量与容灾最刺痛的是随后的两波次生冲击[[22]](https://aws.amazon.com/message/101925/)：第一，EC2 宿主机租约核心 DropletWorkflow Manager（DWFM）陷入拥塞崩塌（congestive collapse），02:25 PDT 至 10:36 PDT 长达 8 小时 11 分钟内区域新建 EC2 实例持续失败，10:37 PDT 才恢复拉起且新建实例网络连通问题延续至 13:50 PDT；第二，05:30 PDT 至 14:09 PDT，网络状态传播延迟致 NLB 健康检查抖动并触发自动故障切换，反向加重剩余健康节点负载，直到 09:36 PDT 人工关闭 NLB 自动故障切换才稳住连接错误。

![AWS 控制面故障锁死新机拉起 8 小时，按需扩容失效](assets/20-gpu-fleet-capacity-planning/fig-09.svg)

两记教训直接落到 GPU 架构上：长达 8 小时的区域控制面禁拉新机窗口会让受影响区域内依赖事故后临时开机或扩容的方案失效，在故障窗口内只有已处于 Running 态并预热权重的薄热备（及跨区已有容量的备用池）靠得住；同时，跨区自动健康切换需要配置最大摘除速度与比例上限，防止健康检查抖动把仅存健康池逐个摘死。

### 5.2 【公开事故】Google Cloud Service Control 全局配额策略故障与 Cloudflare Workers AI 级联中断（2025-06-12）

2025 年 6 月 12 日的 Google Cloud 全局中断正面击穿了「数据面多区部署即可隔离全局故障」的假设。据 Google Cloud 官方事故报告[[23]](https://status.cloud.google.com/incidents/ow5i3PPK96RduMcb1SsW)：2025 年 5 月 29 日上线至 Service Control（区域 API 鉴权与配额核心组件）的新配额策略检查缺少错误处理与特性开关保护；6 月 12 日约 10:45 PDT，一条含意外空字段（unintended blank fields）的策略变更写入区域 Spanner 表并在数秒内全局复制，触发全球 Service Control 进程同步崩溃循环。10:49 PDT 起全球爆发 HTTP 503，波及 Vertex AI Search、Vertex AI Feature Store、Compute Engine 与 Cloud Storage 等数十项服务；工程团队 10 分钟定位根因、约 40 分钟完成「红按钮」旁路推送，除 `us-central1` 外其余区域于 12:48 PDT 缓解，核心事故于 13:49 PDT 结束（3 小时）。在 `us-central1`，因任务重启缺少随机指数退避触发 Spanner 重启惊群（herd effect），耗时约 2 小时 40 分钟才彻底恢复[[23]](https://status.cloud.google.com/incidents/ow5i3PPK96RduMcb1SsW)。

同期 Cloudflare 官方复盘披露，因支撑 Workers KV 的中央存储部分托管在该第三方云厂商上，引发 Cloudflare 全球中断 2 小时 28 分钟，波及 Workers KV、Workers AI、AutoRAG 与按 fail-closed 设计的 Access/Gateway[[24]](https://blog.cloudflare.com/cloudflare-service-outage-june-12-2025/)。这组双联复盘给出两条硬判据：第一，配额、鉴权与路由配置若经无灰度、秒级全局同步的单一控制面下发，一个空字段就能同时击倒全部区域；第二，外部溢出 API 与底层元数据存储需核查隐藏的同源上游云，防止主集群与备选 API 落在同一全局控制面的共因链条上。

### 5.3 【公开事件·审计报告】Kubernetes MultiKueue 跨集群配额回退与长驻推理迁移空窗（Issue #6118 / #8526，2025-07 至 2026-07）

直接审读 `kubernetes-sigs/kueue` 公开 Issue，可见 MultiKueue[[19]](https://kueue.sigs.k8s.io/docs/concepts/multikueue/) 在配额枯竭回退与在线服务切换上的真实边界：

1. **单队列缺少本地至远端配额枯竭自动回退（Issue #6118）**：2025 年 7 月 21 日提案指出，MultiKueue 要求静态区分本地与远端队列，单一 `ClusterQueue` 无法通过混配 ResourceFlavor 在本地 GPU 配额耗尽时自动回退至远端工作集群[[20]](https://github.com/kubernetes-sigs/kueue/issues/6118)。维护者于 2025 年 12 月标为 `important-longterm`，截至 2026 年 12 月核对仍未合入。
2. **推理服务跨集群迁移触发即时删除空窗（Issue #8526）**：2026 年 1 月 12 日社区报告指出，当推理服务或 `RayJob` 因 GPU 型号或配额变动跨集群迁移时，MultiKueue 会在配额移动瞬间立即删除旧实例，在新集群实例 `Ready` 前制造服务中断；该 Issue 于 2026 年 7 月 16 日被自动化机器人标为 `Not Planned` 关闭[[21]](https://github.com/kubernetes-sigs/kueue/issues/8526)。

由此可见，MultiKueue 适合训练与批任务的跨区寻址派发，但不宜直接承担在线推理集群的跨区热迁移；在线推理切流交由「各区独立常驻副本 + 上层全局模型网关权重渐进切换」承接才不留空窗。

### 5.4 【示意】热备蚕食与静态 50/50 切流引发的 N-1 连锁过载

以下为按机制构造的示意场景，数字为算例。

某平台按策略 D 在 R1、R2、R3 各部署 16 活跃加 4 薄热备节点（每区 20 节点 / 160 GPU）。因连续三个月无区域故障，R2 的 4 台热备有 2 台被临时工单借给不可抢占评测训练且未刷新容量控制面余量；同时 R2 的 40% 轻量降档池未做季度演练，模型镜像处于冷态。高峰期 R1 突发网络隔离，16 节点旗舰流量在 15 秒内按静态 50/50 灌入 R2 与 R3。R3 凭完整 4 台热备与热态轻量池自动触发 L3/L4，将 KV 水位压在 76%、ITL P99 稳在 45 ms；R2 仅余 2 台可用热备且轻量池拉权重超 3 分钟，涌入的 8 节点旗舰流量 20 秒内把 R2 全部 18 台在役节点 KV 水位推至 96%，诱发 RECOMPUTE 抢占与客户端重试放大近 2 倍，连带击垮 R2 本区原有用户。值班团队在第 4 分钟手动把 R2 权重压回本区基线、强杀借用训练并将溢出全量转往 R3 与外部 API 后方解除雪崩。该推演印证了三条红线：热备被不可抢占任务蚕食会令名义配额与实际可用脱节、降档池冷态会制造 L3 黑洞、静态均分加无 KV 拒载护栏会把单区故障放大成双区瘫痪。

## 第 6 章 · Runbook：GPU 容量规划、配额巡检与多区域容灾演练检查表

- [ ] **核对云上物理容量预留与审批配额的真实差额**：每月及发版前导出各区配额与带 SLA 的物理预留，不把「可用配额」计入 N-1 备灾容量。
  ```bash
  aws ec2 describe-capacity-reservations --region us-west-2 --filters Name=state,Values=active \
    --query 'CapacityReservations[*].[CapacityReservationId,InstanceType,AvailabilityZone,TotalInstanceCount,AvailableInstanceCount]' --output table
  gcloud compute future-reservations list --format="table(name,zone,status.procurementStatus,timeWindow.startTime,timeWindow.endTime)"
  az vm list-usage --location eastus --output table && az capacity reservation group list --output table
  ```
  阈值与处置：任意推理核心区「活跃卡 + 锁定热备卡」低于策略 D 的 125% 基线即标红，立即补买物理预留或将缺口临时挂入外部多商 API 保底额度。

- [ ] **每两周复算滚动订货触发利用率并拦截 80% 惯性陷阱**：更新过去 30 天月增速 $`g`$ 与供应商最新交期 $`L, \sigma_L`$，执行 `python3 calc/20.py` 核对 95% 保障触发线 $`u_{\text{eff,95}}^*`$。
  ```bash
  python3 calc/20.py
  ```
  阈值与处置：机群稳态峰值利用率超过 $`u_{\text{eff,95}}^*`$（如 $`g=8\%, L=6`$ 月为 50.4%）当周发起滚动锁单；越过 $`u_{\text{det}}^*`$（63.0%）仍未签单则冻结非核心新业务接入。

- [ ] **巡检固定租期容量块到期倒计时**：监控 AWS Capacity Blocks（末日 11:00 UTC 起终止，UltraServer 提前 60 分钟退出）、GCP Calendar（最长 90 天到期删预留并停/删实例）与 Flex-start（最长 7 天停删）的剩余租期。
  阈值与处置：建立到期前 7 天、48 小时、6 小时三级告警；最后 6 小时冻结新步长提交，提前 90 分钟完成一致检查点落盘与跨区校验。

- [ ] **核对跨区卡型等价类与异构镜像/权重就绪度**：按区域审计 GPU 型号、Compute Capability 与本地预热权重清单。
  ```bash
  kubectl get nodes -l nvidia.com/gpu.product \
    -o custom-columns=NAME:.metadata.name,ZONE:.metadata.labels.topology\.kubernetes\.io/zone,GPU:.metadata.labels.nvidia\.com/gpu\.product,COUNT:.status.allocatable.nvidia\.com/gpu
  ```
  阈值与处置：异构备区对应量化权重与编译缓存预构建时间超过 7 天未验证，移出自动切流白名单。

- [ ] **监控跨区异步检查点复制积压与 RPO 合规度**：采集 S3 RTC / GCS Turbo Replication 或专线链路的未完成队列与 `_SUCCESS` manifest 滞后。
  ```promql
  time() - max by (job_id, target_region) (ckpt_cross_region_manifest_timestamp_seconds)
  ```
  阈值与处置：4 TiB 检查点且目标 RPO=30 分钟（24.43 Gbps 预算）的任务滞后超 45 分钟或带宽持续低于 18 Gbps 触发 P2 告警，排查前缀限速或专线拥塞。

- [ ] **每月执行一次备区 50% 规模弹性续训干跑**：取最近跨区 `_SUCCESS` manifest，在备区以 50% 节点运行 `torchrun --nnodes=min:max` 校验重分片、自动梯度累积与 Loss 连续性（10 步即退）。
  阈值与处置：从下发到首步有效前向耗时超 15 分钟或相对主区 Loss 偏差超 2% 判不达标，阻断下阶段长跑立项。

- [ ] **审计 MultiKueue 队列配置与在线推理迁移隔离**：排查跨集群 `ClusterQueue` 与 `MultiKueueConfig`，防止在线推理挂入先删后建迁移链（规避 Issue #8526）。
  ```bash
  kubectl get clusterqueue,multikueueconfig,multikueuecluster -A
  ```
  阈值与处置：在线推理限定各区独立常驻部署并由全局网关控权切流；批任务跨区溢出在外层显式封装配额探测重投（规避 Issue #6118）。

- [ ] **校验推理四层保底水位阈值与 82% KV 熔断红线**：巡检网关与引擎配置及各存活区 P95 KV 水位。
  ```promql
  quantile by (region) (0.95, max_over_time(vllm:kv_cache_usage_perc[2m]))
  ```
  阈值与处置：热备利用率 > 75% 或 KV > 72% 切入 L3 轻量降档；轻量池 > 80% 切入 L4 外部溢出；任意实例 KV 达 82% 执行入口有界排队与快速 429 拒载。

- [ ] **审计 L4 外部溢出 API 的底层云同源性与配额热身**：登记所有外部备商底层托管云与区域，每小时发合成探针保活连接池与鉴权路径。
  阈值与处置：主集群与首选外部 API 不共享单一云全局控制面；备商实测配额低于单区峰值 20% 或探针连续 3 次 429/5xx 时，48 小时内增补第二家异构商。

- [ ] **核验训推联合缓冲池的可抢占性与排空时延**：扫描共享缓冲节点上的 Pod 优先级与防驱逐注解，确认 100% 可抢占。
  ```bash
  kubectl get pods -A -l pool=shared-gpu-buffer \
    -o custom-columns=NS:.metadata.namespace,NAME:.metadata.name,PRIO:.spec.priorityClassName,NODISRUPT:.metadata.annotations.karpenter\.sh/do-not-disrupt
  ```
  阈值与处置：发现不可抢占训练占用共享池立即清退；季度实测强回收，从触发抢占到推理从本地 NVMe 加载 Ready 超 180 秒即优化排空与镜像并行度。

- [ ] **为跨区自动健康切换配置最大摘除比例熔断**：核对全局流量调度器与健康检查的自动摘除上限（汲取 AWS 2025-10-20 NLB 抖动教训）。
  阈值与处置：单次自动摘除锁定不超过 1 个区域（≤35% 总算力）；5 分钟内超 2 个区域同时异常即冻结自动摘除并升级人工介入。

- [ ] **每季度执行真实单区断流降档演练（GameDay）**：平峰窗口真实摘除 1 个区域入口权重 30 分钟，验证 L1→L4 接管、轻量池热启动、外部溢出成功率与平滑回切。
  阈值与处置：高优旗舰 P99 ITL 漂移超 30%、L3 冷启动超 30 秒或存活区出现非零 RECOMPUTE 抢占，均判演练不通过并禁止下调热备水位。

## 延伸阅读

### 本书相邻篇

- [AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额：Kueue、Volcano、抢占公平性与死锁规避](./02-gang-scheduling-quotas.md) — 多租户借用与抢占基础，联合缓冲池调度底座。
- [AI-03｜算力池化与调度｜拓扑感知调度与异构集群：NVLink 域、Rail 对齐与多代 GPU 混跑](./03-topology-aware-placement.md) — 跨代异构卡型为何不能混拼同步通信域。
- [AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md) — 夜间潮汐回收与快速排空细节。
- [AI-07｜大规模训练运维｜检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化](./07-checkpoint-orchestration-ettr.md) — 本地异步 DCP 持久化与最优周期，衔接本篇跨区复制。
- [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md) — 82% KV 水位准入红线与防亚稳态护栏来源。
- [AI-12｜在线推理集群｜大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩](./12-model-weight-distribution-scaling.md) — 共享节点本地 NVMe 权重预热的冷启动量化依据。
- [AI-14｜模型网关与治理｜多模型网关、动态路由与降级护栏：多供应商容灾、上下文溢写与重试风暴防线](./14-model-gateway-routing-fallback.md) — L4 外部多商溢出与质量熔断的网关实现。
- [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md) — 单卡折算与硬件选型拐点，与本篇冗余算术互补。

### 兄弟书稿

- [FAC-19｜AI 设施｜电力容量与供应链：电网接入、交付周期、选址约束与容量规划提前量](https://zyaochen.github.io/sre-facility/19-power-capacity-supply-chain/) — 61 个月电网接入与 80–210 周变压器交期，本篇交付周期的物理上游。
- [FAC-18｜AI 设施｜GPU 机群硬件故障统计：公开训练报告中的中断来源、故障率与备机比例](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/) — 有效供给曲线扣除硬件 RMA 损耗的统计来源。
- [SRE-11｜韧性｜容灾的目标：RTO/RPO、容灾等级与成本](https://zyaochen.github.io/sre-runbook/11-dr-objectives/) — 通用容灾等级与 RTO/RPO 成本曲线。
- [SRE-12｜韧性｜多活与单元化：从主备到 cell 架构](https://zyaochen.github.io/sre-runbook/12-multi-active-cells/) — 通用多活与单元化故障域隔离。
- [SRE-13｜韧性｜流量调度与故障切换：DNS、Anycast、全局负载均衡与切流](https://zyaochen.github.io/sre-runbook/13-traffic-failover/) — 全局负载均衡与跨区切流机制。
- [PLT-13｜容量与经济性｜容量建模与需求预测：业务指标映射、季节性高峰、提前期安全库存与瓶颈木桶](https://zyaochen.github.io/sre-platform/13-capacity-modeling-demand-forecast/) — 通用服务容量建模与需求预测框架。
- [PLT-20｜混沌与冷启动｜区域级冷启动与零依赖 Bootstrap：Tier-0 依赖破环、启动顺序编排与从零恢复演练](https://zyaochen.github.io/sre-platform/20-regional-cold-start-bootstrap/) — 区域级零依赖冷启动与控制面破环。

## 参考文献

[1] Amazon Web Services. Capacity Blocks for ML — Amazon EC2 User Guide (2026) [https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)

[2] Amazon Web Services. Reserve compute capacity with EC2 On-Demand Capacity Reservations — Amazon EC2 User Guide (2026) [https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-reservations.html](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-reservations.html)

[3] Amazon Web Services. Amazon EC2 P5 Instances Specifications (2026) [https://aws.amazon.com/ec2/instance-types/p5/](https://aws.amazon.com/ec2/instance-types/p5/)

[4] Google Cloud. Create a future reservation request in calendar mode — Compute Engine Documentation (2026) [https://cloud.google.com/compute/docs/instances/create-future-reservations-calendar-mode](https://cloud.google.com/compute/docs/instances/create-future-reservations-calendar-mode)

[5] Google Cloud. About Flex-start VMs — Compute Engine Documentation (2026) [https://cloud.google.com/compute/docs/instances/about-flex-start-vms](https://cloud.google.com/compute/docs/instances/about-flex-start-vms)

[6] Microsoft Learn. On-demand capacity reservation in Azure — Azure Virtual Machines Documentation (2026) [https://learn.microsoft.com/en-us/azure/virtual-machines/capacity-reservation-overview](https://learn.microsoft.com/en-us/azure/virtual-machines/capacity-reservation-overview)

[7] Microsoft Learn. Increase regional vCPU quotas — Azure Quotas Documentation (2026) [https://learn.microsoft.com/en-us/azure/quotas/regional-quota-requests](https://learn.microsoft.com/en-us/azure/quotas/regional-quota-requests)

[8] Microsoft Learn. Provisioned throughput for Foundry Models — Microsoft Foundry Documentation (2026) [https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/provisioned-throughput](https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/provisioned-throughput)

[9] Microsoft Learn. Understanding deployment types in Microsoft Foundry Models — Microsoft Foundry Documentation (2026) [https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/deployment-types](https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/deployment-types)

[10] Dave Helstroom, Trisha Weir, Evan Leonard, Kurt Delimon. Software Engineering in SRE (Auxon Case Study) — Site Reliability Engineering. O'Reilly / Google (2016) [https://sre.google/sre-book/software-engineering-in-sre/](https://sre.google/sre-book/software-engineering-in-sre/)

[11] Alejandro Forero Cuervo. Handling Overload — Site Reliability Engineering. O'Reilly / Google (2016) [https://sre.google/sre-book/handling-overload/](https://sre.google/sre-book/handling-overload/)

[12] Piotr Lewandowski. Load Balancing at the Frontend — Site Reliability Engineering. O'Reilly / Google (2016) [https://sre.google/sre-book/load-balancing-frontend/](https://sre.google/sre-book/load-balancing-frontend/)

[13] Kevin Lee, Adi Gangidi, Mathew Oldham. Building Meta's GenAI Infrastructure. Engineering at Meta (2024) [https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)

[14] Arthur Douillard, Qixuan Feng, Andrei A. Rusu, Rachita Chhaparia, Yani Donchev, Adhiguna Kuncoro, Marc'Aurelio Ranzato, Arthur Szlam, Jiajun Shen. DiLoCo: Distributed Low-Communication Training of Language Models. arXiv:2311.08105 (2023) [https://arxiv.org/abs/2311.08105](https://arxiv.org/abs/2311.08105)

[15] PyTorch Contributors. torchrun (Elastic Launch) — PyTorch 2.15 Documentation (2026) [https://docs.pytorch.org/docs/2.15/elastic/run.html](https://docs.pytorch.org/docs/2.15/elastic/run.html)

[16] Amazon Web Services. Meeting compliance requirements with S3 Replication Time Control — Amazon S3 User Guide (2026) [https://docs.aws.amazon.com/AmazonS3/latest/userguide/replication-time-control.html](https://docs.aws.amazon.com/AmazonS3/latest/userguide/replication-time-control.html)

[17] Google Cloud. Data availability and durability (Turbo Replication & Cross-Bucket Replication) — Cloud Storage Documentation (2026) [https://cloud.google.com/storage/docs/availability-durability](https://cloud.google.com/storage/docs/availability-durability)

[18] Zongheng Yang, Zhanghao Wu, Michael Luo, Wei-Lin Chiang, Romil Bhardwaj, Woosuk Kwon, Siyuan Zhuang, Frank Sifei Luan, Gautam Mittal, Scott Shenker, Ion Stoica. SkyPilot: An Intercloud Broker for Sky Computing. USENIX NSDI '23 (2023) [https://www.usenix.org/conference/nsdi23/presentation/yang-zongheng](https://www.usenix.org/conference/nsdi23/presentation/yang-zongheng)

[19] Kubernetes SIG Scheduling. MultiKueue — Kueue Official Documentation (2026) [https://kueue.sigs.k8s.io/docs/concepts/multikueue/](https://kueue.sigs.k8s.io/docs/concepts/multikueue/)

[20] Kubernetes Kueue Contributors. Issue #6118: Dynamic Local/Remote Workload Placement in MultiKueue Using Resource Flavors. GitHub (2025) [https://github.com/kubernetes-sigs/kueue/issues/6118](https://github.com/kubernetes-sigs/kueue/issues/6118)

[21] Kubernetes Kueue Contributors. Issue #8526: [MultiKueue] Support Long running services. GitHub (2026) [https://github.com/kubernetes-sigs/kueue/issues/8526](https://github.com/kubernetes-sigs/kueue/issues/8526)

[22] Amazon Web Services. Summary of the Amazon DynamoDB Service Disruption in the Northern Virginia (US-EAST-1) Region. AWS Post-Event Summaries (2025) [https://aws.amazon.com/message/101925/](https://aws.amazon.com/message/101925/)

[23] Google Cloud. Incident Report: Multiple GCP products are experiencing Service issues (2025-06-12 Service Control Outage). Google Cloud Service Health (2025) [https://status.cloud.google.com/incidents/ow5i3PPK96RduMcb1SsW](https://status.cloud.google.com/incidents/ow5i3PPK96RduMcb1SsW)

[24] Jeremy Hartman, CJ Desai. Cloudflare service outage June 12, 2025. Cloudflare Blog (2025) [https://blog.cloudflare.com/cloudflare-service-outage-june-12-2025/](https://blog.cloudflare.com/cloudflare-service-outage-june-12-2025/)

---

上一篇：[AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md) · [目录](./README.md) · 下一篇：[AI-21｜索引｜AI 基础设施 Runbook 总表与公开事故案例库](./21-ai-runbook-index.md)
