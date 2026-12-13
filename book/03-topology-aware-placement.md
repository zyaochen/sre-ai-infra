# AI-03｜算力池化与调度｜拓扑感知调度与异构集群：NVLink 域、Rail 对齐与多代 GPU 混跑

> **一句话**：多卡作业性能不由分到的 GPU 总数决定，而由并行维度与物理互联带宽阶梯的对齐度决定。H100 机内 NVLink 单向带宽（450 GB/s）是单卡 400 Gbps RDMA（50 GB/s）的 9 倍；一旦碎片把张量并行拆出机内域或迫使流量跨轨折返过订阅脊层，同样 8 或 16 张卡会损耗一半至四分之三有效算力。多代集群下，朴素混跑触发木桶退化，完全硬隔离又放大高载排队，解法是硬约束锁死高频通信域，并建带预留水位的单向溢出与推理分池。
>
> 🎯 **这篇文档解决什么问题**：多租户 GPU 集群有四个反直觉现象。同一份 16 卡训练两次都拿到 16 张 H100，步时却相差 674.2 ms 与 2,215.3 ms；面板空着 8 张卡，8 卡作业却卡在 `Pending` 或跑起来后 MFU 从 41.4% 跌到 10.2%（等效不到 2 张健康卡）；12 张 H100 混 4 张 A100 跑同步训练，吞吐竟与 16 张 A100 相同，新卡空等近七成；两代卡硬切隔离后，A100 队列平均排队 44.4 分钟，隔壁 H100 却留着空机。
>
> 使用方式：第 1 章讲 NVLink 域、Rail-Optimized 织网、NCCL PXN 与 AllReduce 算术；第 2 章量化碎片折损并对比 Kueue TAS、Slurm 与 Volcano；第 3 章算清多代木桶与推理分池；第 4 章用 Erlang-C 与仿真对比硬切分与水位溢出；第 5 章复盘公开案例与示意场景。排障直翻第 6 章。公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **机内 NVLink 与跨机 400G RDMA 相差 9 倍带宽**：NVIDIA H100 SXM 第四代 NVLink 双向 900 GB/s（单向 450 GB/s）[[1]](https://www.nvidia.com/en-us/data-center/h100/)[[2]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)，单卡 400 Gbps ConnectX-7 RDMA 单向 50 GB/s[[2]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)。70.55B 模型 TP=8（320 次 64 MiB 激活 AllReduce、纯计算 438.3 ms）在机内步时 529.0 ms（MFU 41.4%）；跌出到同 Leaf 400G RDMA 升至 1,174.4 ms（2.22×，MFU 18.7%），跨 2:1 或 4:1 过订阅 SU 达 1,924.8 ms（3.64×）和 3,375.4 ms（6.38×）。16 卡（TP=8 × DP=2）仅 DP 跨 2:1 SU 步时仅增 22%（674.2 → 819.5 ms），TP 也跨出则跳至 2,215.3 ms（3.29×）。
- **节点碎片会把 8 卡作业压成不到 2 张健康卡**：DGX SuperPOD 以 32 节点 SU 做到同号 GPU 1 跳直达[[3]](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)，NCCL 2.12 PXN 经机内 NVLink 代理同轨出口避开 3 跳脊层[[8]](https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/)。但碎片把 8 卡 TP=8 拆成 4+4、2+2+4（同 Leaf 错位）、2+2+4（跨 2 Leaf）或 1×8（散落 4 Leaf）时，步时分别放大 2.20×、2.95×、4.05× 与 4.55×；其中 2+2+4 跨 2 Leaf 通信占比达 79.5%，MFU 跌至 10.2%，等效健康卡 1.98/8（损耗 75.3%）。
- **拓扑调度器在准入期锁域，但抢占与替换竞态是高发雷区**：Kueue TAS（v0.14 起默认 beta，v0.21 默认开启 `TASResidualPodAccounting`）以 `Topology` CRD 与 `required`/`preferred`/`unconstrained` 注解锁域[[12]](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)；Slurm 以 `topology/tree` 偏快装箱、`topology/block` 控碎片并适配 GB200 NVL72[[4]](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)[[13]](https://slurm.schedmd.com/topology.html)；Volcano 用 `HyperNode` CRD 建模树形拓扑[[15]](https://volcano.sh/en/docs/network_topology_aware_scheduling/)并在 v1.14 起支持子组分区亲和[[25]](https://volcano.sh/en/blog/volcano-1.14.0-release/)。社区 Issue #5243[[21]](https://github.com/kubernetes-sigs/kueue/issues/5243) 与 #10815[[22]](https://github.com/kubernetes-sigs/kueue/issues/10815) 显示，早期版本在碎片抢占或跨队列整块回收边界上容易引发幽灵准入或高优作业停滞。
- **跨代朴素同步混跑触发 68.5% 木桶空等，推理适合按模型分池**：H100 与 A100 稠密 BF16 算力比 3.17×（989 vs 312 TFLOPS）[[1]](https://www.nvidia.com/en-us/data-center/h100/)[[6]](https://www.nvidia.com/en-us/data-center/a100/)。12×H100 + 4×A100 朴素均分微批同步 DP 时，H100 空等 68.5%，实得算力 2,153.7 TFLOPS（与 16×A100 相同，保留率 36.5%）；算力加权微批或 Metis 类异构并行（ATC '24 加速 1.05×–8.43×[[19]](https://www.usenix.org/conference/atc24/presentation/um)）可拉回至 87.6%（5,171.5 TFLOPS）。推理侧将 8B 落到 48 GB L40S[[7]](https://www.nvidia.com/en-us/data-center/l40s/)、70B/405B 落到 H100/H200（141 GB、4.80 TB/s）[[5]](https://www.nvidia.com/en-us/data-center/h200/)，可免跨机 TP 并保留 102.6–171.0 GB 净余 KV 空间。
- **水位保护单向溢出兼得低排队与新卡保护**：精确 Erlang-C 显示，两座 16 节点池合并为 32 节点池后，85% 利用率下平均排队从 16.2 降至 5.3 分钟（-67.4%），92% 时从 46.6 降至 19.2 分钟（-58.9%）。在 A100 90% 高载、H100 80% 中高载的非对称仿真中，保留 3 节点余量的单向溢出仅让 7.8% 的 A100 作业借用 H100，就把 A100 均值从 43.6 压至 5.7 分钟（P95 175.9 → 37.7 分钟）、全局均值从 19.3 压至 6.6 分钟，而 H100 均值仅由 5.7 微升至 7.0 分钟。

本篇落在全书「算力与拓扑」核心维度，承接 [AI-01](./01-gpu-pooling-fragmentation.md) 碎片装箱与 [AI-02](./02-gang-scheduling-quotas.md) Gang 配额，衔接 [AI-05](./05-distributed-training-fault-tolerance.md) 训练容错替换、[AI-09](./09-inference-queueing-kv-memory.md) 与 [AI-10](./10-prefill-decode-disaggregation.md) 推理池规划，以及 [AI-19](./19-ai-finops-unit-economics.md) 单位算力经济性。单机硬件拓扑外链 [SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)，RDMA 与 Clos 协议外链 [NET-18](https://zyaochen.github.io/sre-network/18-ai-collective-traffic/)、[NET-19](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)、[NET-20](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/)，排队通式外链 [CTL-02](https://zyaochen.github.io/sre-control/02-queueing-for-controllers/)。

![GPU 拓扑四层带宽阶梯决定并行维度落点](assets/03-topology-aware-placement/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 物理拓扑与带宽悬崖 | 同样拿到 16 张 H100，为何步时差 3 倍以上 | NVLink 域、32 节点 SU 轨道对齐、NCCL PXN、Ring AllReduce | `calc/03.py`、`nvidia-smi topo -m` |
| 第 2 章 · 碎片退化与拓扑调度器 | 8 卡拆成 2+2+4 损耗多少，Kueue/Slurm/Volcano 怎么建模 | 瓶颈边钳制、Topology CRD、`topology/block`、`HyperNode` | `kubectl get topology`、`scontrol show topo` |
| 第 3 章 · 多代异构集群治理 | 跨代混跑为何拖慢全队，四代卡推理如何分池 | 同步木桶效应、加权微批、Gavel/Metis、显存带宽匹配 | `calc/03.py`、节点 SKU 标签审计 |
| 第 4 章 · 池切分与溢出的排队算术 | 两代池硬隔离还是合并，如何防旧队列挤占新卡 | Erlang-C 复用、水位保护单向溢出、Kueue Cohort 借用 | `calc/03.py`、ClusterQueue 配置 |
| 第 5 章 · 典型故障与公开事故 | 真实集群里拓扑调度怎样卡死抢占或排错节点 | 碎片误准入、Fair Sharing 冲突、节点替换错位、跨区最小割 | GitHub Issue、Kueue/Slurm 日志 |
| 第 6 章 · Runbook | 遇 Pending 卡死或步时退化，值班第一步查什么 | 12 条量化检查项、带宽实测与止损回队 | `nccl-tests`、`kubectl`、`sinfo` |

## 第 1 章 · 物理拓扑四层阶梯：NVLink 域、Rail-Optimized 织网与 AllReduce 带宽悬崖

GPU 集群与通用 CPU 集群的核心物理分界，在于节点内与节点间互联存在近一个数量级的带宽断层。只把 GPU 当作整数计数器的调度器无法区分「2 台同叶整机」与「跨 2 个过订阅汇聚层的 6 台残缺节点」，但对强同步集合通信而言，两者性能相距数倍。

### 1.1 单机内 Scale-Up 域：NVLink/NVSwitch 与机柜级域扩张

在 HGX / DGX 节点中，GPU 通过高速专用互联组成 Scale-Up 域（硬件微架构与锁页内存见 [SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)）。核对硬件规格需区分两套口径：HBM 显存按二进制（JEDEC）口径制造，标称 `80 GB`、`141 GB` 实对应 `80 GiB`、`141 GiB`（扣除 ECC 与固件预留后，`nvidia-smi` 在 H100 上报约 `81,559 MiB ≈ 79.65 GiB`；若是十进制 80 GB 则仅约 `74.51 GiB`），而互联与显存带宽采用十进制且 NVLink 标称为双向合计，Ring AllReduce 在全双工链路上同时收发，上限由单向带宽决定。

- **H100 / H200 8 卡机内域**：DGX H100 配备 8 张 H100 SXM（80 GB HBM3、3.35 TB/s 显存带宽）与 4 颗第三代 NVSwitch，每卡 18 条第四代 NVLink 链路提供 900 GB/s 双向（450 GB/s 单向）互联带宽，整机聚合双向 7.2 TB/s[[1]](https://www.nvidia.com/en-us/data-center/h100/)[[2]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)。HGX H200 保持 900 GB/s NVLink 与 989 TFLOPS 稠密 BF16 算力，将显存扩至 141 GB HBM3e、带宽提至 4.80 TB/s[[5]](https://www.nvidia.com/en-us/data-center/h200/)。
- **A100 8 卡机内域与 PCIe 卡型**：A100 SXM 80GB 采用第三代 NVLink（600 GB/s 双向、300 GB/s 单向）与 2,039 GB/s HBM2e[[6]](https://www.nvidia.com/en-us/data-center/a100/)；PCIe A100 与无 NVLink 的 L40S 仅靠 PCIe Gen4 x16（64 GB/s 双向、32 GB/s 单向），机内跨卡带宽低一个量级[[6]](https://www.nvidia.com/en-us/data-center/a100/)[[7]](https://www.nvidia.com/en-us/data-center/l40s/)。
- **GB200 NVL72 机柜级统一域**：第五代 NVLink 将 72 张 Blackwell GPU（18 块计算托盘）织成单一低延迟 NVLink 域，单卡互联 1.8 TB/s（单向 900 GB/s），整柜聚合 NVLink 带宽 130 TB/s、13.4 TB HBM3E（576 TB/s）[[4]](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)。高带宽原子域由此从单台主机扩张到整座机柜（`clique`）。

节点验收时，执行 `nvidia-smi topo -m` 可直接确认 NVSwitch 与 1:1 网卡亲和是否健康（全卡间为 `NV18`，每张 GPU 与本地 ConnectX-7 为 `PIX`）：

```text
        GPU0  GPU1  GPU2  GPU3  GPU4  GPU5  GPU6  GPU7  NIC0  NIC1 ...
GPU0     X    NV18  NV18  NV18  NV18  NV18  NV18  NV18  PIX   SYS  ...
GPU1    NV18   X    NV18  NV18  NV18  NV18  NV18  NV18  SYS   PIX  ...
```

若矩阵出现 `SYS` 或 NVLink 断链，说明物理链路或 PCIe ACS 异常，需立即摘除节点以免静默拖慢后续整机作业。

### 1.2 跨机 Scale-Out 织网：Rail-Optimized 拓扑、NCCL PXN 与拓扑层次演进

跨出机内域后，DGX H100 配置 8 路 400 Gbps ConnectX-7 NDR InfiniBand/RoCE 计算网口（1:1 对应 GPU），单卡理论单向带宽仅 $`400\text{ Gbps}/8 = 50\text{ GB/s}`$，是机内 NVLink 单向 450 GB/s 的 1/9，另配 2 块双口 ConnectX-7 隔离存储与管理流量[[2]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)。生产大规模织网主要围绕三类层次演进（底层 RDMA/PFC/ECN 见 [NET-19](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)，运维排障见 [NET-20](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/)）：

- **Rail-Optimized Fat-Tree（DGX SuperPOD）**：按 32 节点（256 卡）为 1 个可扩展单元（SU）的轨道架构设计，每 SU 配 8 台 64 端口 400G 叶交换机（参考架构中须移除 1 个计算节点位用于 UFM 接入，故单 SU 实配 31 台 DGX / 248 卡、4 SU 实配 127 台 / 1,016 卡）。每台节点的 `NIC k` 统一接入 `Leaf k`（Rail k），使 SU 内任意两台节点的同号 GPU 仅经 1 跳叶交换机直达，仅跨号（跨轨）或跨 SU 流量才上行脊层走 3 跳[[3]](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)。SuperPOD 文档要求即便机房未插满 32 台节点，也按完整 SU 铺设线缆留空位以保持路径对称[[3]](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)。
- **NCCL PXN 经机内 NVLink 规避跨轨 3 跳**：针对 MoE All-to-All 等跨卡号通信，NCCL 2.12 引入 PXN（PCI × NVLink）[[8]](https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/)：节点 A 的 `GPU 1` 给节点 B 的 `GPU 0` 发包时，先经机内 NVLink 写到本机 `GPU 0` 缓冲，再由 `NIC 0` 经 `Leaf 0` 1 跳直达，同时聚合最多 8 张本地卡发往同一目标轨的消息，避免跨 CPU Socket 与 3 跳脊层拥塞。但若碎片让节点只剩 1 张卡，机内无代理卡可用，PXN 便会失效。
- **过订阅多层 Clos、Dragonfly 与 Rail-only**：超算常用的低直径 Dragonfly 按组内直连、组间全局链路分层；云与互联网厂商则多采用域内无阻塞、跨域过订阅的多层 Clos。Meta 在 SIGCOMM 2024 工程报告中披露，其 RoCEv2 后端网络在单个 AI Zone（RTSW 叶层 + CTSW 深缓冲脊层）内无阻塞，跨出 AI Zone 经汇聚层（ATSW）时按设计存在过订阅，靠调度器求逻辑拓扑「最小割」与 rank 推荐压低跨区流量[[9]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。MIT 与 Meta 的 Rail-only 研究进一步表明，稠密 LLM 训练中超过 99% 的 GPU 对无直接流量、75% 以上通信留在机内高带宽域，去除脊层可在同等训练速度下节省 38%–77% 网络成本与 37%–75% 功耗（MoE 通过转发支持 All-to-All，对应 All-to-All 通信完成时间开销为 8.2%–11.2%）[[10]](https://arxiv.org/abs/2307.12169)。

![32 节点 SU 轨道对齐把同号卡跨机压成 1 跳](assets/03-topology-aware-placement/fig-02.svg)

### 1.3 AllReduce 跨 NVLink 与 400 Gbps RDMA 算术：为什么同样 16 张卡性能差数倍

Narayanan 等人在 SC 2021 的 Megatron-LM 论文中验证了 3D 并行的拓扑落点原则，并在 3,072 卡上以 502 PFLOPS（理论峰值 52%）训练万亿参数模型[[11]](https://arxiv.org/abs/2104.04473)：通信最密集且强同步的 TP 留在机内 NVLink 域，点对点 PP 与可大比例重叠的 DP 放到跨机 RDMA。

以 Rabenseifner / NCCL Ring AllReduce 模型复算（见 `python3 calc/03.py` 的 `allreduce_nvlink_vs_rdma`，基于 H100 官方规格的示意算例）：消息字节数 $`M`$、卡数 $`P`$、瓶颈单向带宽 $`B_{\text{uni}}`$（十进制 GB/s）、单跳延迟 $`\alpha`$、步内调用 $`K`$ 次，总通信耗时为：

$$T_{\text{comm}} = K \cdot \left( 2(P - 1)\alpha + 2 \cdot \frac{P - 1}{P} \cdot \frac{M}{B_{\text{uni}}} \right)$$

对 70.55B 稠密 Transformer（$`L=80`$、$`H=8{,}192`$、BF16）单微批（$`b=1`$、$`S=4{,}096`$）：单次 TP=8 激活消息 $`M_{\text{act}} = 64.0\text{ MiB}`$（67.11 MB），每层前反向共 4 次、80 层共 $`K=320`$ 次（总量 20.0 GiB）；8×H100 稠密峰值 7,912 TFLOPS，单微批计算量 $`1.734 \times 10^{15}\text{ FLOPs}`$，按 50% 核效率计纯计算 $`T_{\text{comp}} = 438.3\text{ ms}`$，TP 通信重叠取 20%。各层有效单向带宽分别取 NVLink 360.0 GB/s（80% 效率，$`\alpha=2\ \mu\text{s}`$）、同 Leaf 同轨 42.5 GB/s（85%，$`8\ \mu\text{s}`$）、跨 Spine 跨轨 32.5 GB/s（65%，$`14\ \mu\text{s}`$）、2:1 过订阅 21.25 GB/s（$`20\ \mu\text{s}`$）及 4:1 重拥塞 10.62 GB/s（$`30\ \mu\text{s}`$）：

| TP=8 拓扑落点层级 | 有效单向带宽 (GB/s) | AllReduce 耗时 (ms) | 暴露通信耗时 (ms) | 单步总耗时 (ms) | 相对基线 | 等效 MFU (%) |
|---|---:|---:|---:|---:|---:|---:|
| 节点内 NVLink（1 节点×8 卡） | 360.00 | 113.4 | 90.7 | 529.0 | 1.00× | 41.4% |
| 跨节点同 Leaf / 同 Rail（400G RDMA） | 42.50 | 920.1 | 736.1 | 1,174.4 | 2.22× | 18.7% |
| 跨 Spine / 跨 Rail 争抢（1:1 织网） | 32.50 | 1,219.1 | 975.2 | 1,413.5 | 2.67× | 15.5% |
| 跨 SU / AI Zone（2:1 过订阅） | 21.25 | 1,858.1 | 1,486.5 | 1,924.8 | 3.64× | 11.4% |
| 跨 SU / 哈希碰撞重拥塞（4:1 过订阅） | 10.62 | 3,671.4 | 2,937.1 | 3,375.4 | 6.38× | 6.5% |

TP=8 一旦跨出机内 NVLink，哪怕在无拥塞同 Leaf 下，暴露通信也从 90.7 ms 跳至 736.1 ms，步时放大 2.22×、MFU 从 41.4% 跌到 18.7%；落入 2:1 或 4:1 过订阅则拉长至 3.64× 与 6.38×（MFU 仅 11.4% 与 6.5%）。

![TP=8 跌出 NVLink 域后单步耗时放大 2.22 至 6.38 倍](assets/03-topology-aware-placement/fig-03.svg)

扩展到 16 卡（TP=8 × DP=2，每 TP 分片 BF16 梯度 17.64 GB，DP 通信与反向重叠 65%，同 Rail DP 415.0 ms、跨 2:1 SU 830.0 ms），四种排布直接拉开 3.29 倍差距：

| 16 卡（TP=8 × DP=2）排布场景 | 单步总耗时 (ms) | 相对基线 | 等效 MFU (%) |
|---|---:|---:|---:|
| 2 整机同 Leaf + Rail 对齐（TP 机内 NVLink，DP 同 Rail） | 674.2 | 1.00× | 32.5% |
| 2 整机跨 SU（TP 机内 NVLink，仅 DP 跨 2:1 Spine） | 819.5 | 1.22× | 26.7% |
| 碎片跨节点（TP 跨同 Leaf RDMA，DP 跨 Rail） | 1,364.3 | 2.02× | 16.1% |
| 重度碎片跨 SU（TP 与 DP 均跨 2:1 过订阅 Spine） | 2,215.3 | 3.29× | 9.9% |

第二行与第三行对比给出一项明确优先级：仅让 DP 跨过 2:1 过订阅 SU，步时仅多 1.22×（674.2 → 819.5 ms）；但只要碎片把 TP 拆跨节点，哪怕仍在同一 Leaf 下，步时也跃升至 1,364.3 ms（2.02×），再跨 SU 则达 2,215.3 ms（3.29×，MFU 9.9%）。守住单机 NVLink 域的收益远高于守住跨机同叶。

## 第 2 章 · 碎片引发的拓扑退化与调度器拓扑建模：Kueue TAS、Slurm 与 Volcano

多租户运行期里，1–4 卡开发与评测任务不断在 8 卡节点上凿出空洞（碎片算术见 [AI-01](./01-gpu-pooling-fragmentation.md)）。若调度器为了缩短排队盲目凑卡放行，表面分配率很高，实际有效算力却大幅萎缩。

### 2.1 节点碎片如何压垮 Ring AllReduce：8 卡作业拆成 4+4 与 2+2+4 的折损算术

Ring AllReduce 中 8 个 rank 同步推进分块收发，环上只要存在 1 条跨机 RDMA 边，整条环的稳态吞吐就被该瓶颈边锁死，走机内 NVLink 的边只能在屏障前空等。用 `python3 calc/03.py` 的 `fragmented_placement_degradation` 复算 8×H100 五种排布形态（沿用第 1 章 70.55B 438.3 ms 纯计算基线与 20% 重叠）：

1. **整机 `8`（1 节点，0 条跨机边）**：全走 NVLink（360.0 GB/s，$`\alpha=2\ \mu\text{s}`$），步时 529.0 ms，通信占 17.1%，MFU 41.4%，等效 8.00 张健康卡。
2. **双机 `4+4`（2 节点同 Leaf 对齐，2 条跨机边）**：瓶颈跌至 42.5 GB/s（$`5\ \mu\text{s}`$），步时 1,163.6 ms（2.20×），通信占 62.3%，MFU 18.8%，等效 3.64/8 卡（损耗 54.5%）。
3. **三机 `2+2+4`（3 节点同 Leaf 槽位错位，3 条跨机边）**：空洞通常落在不同卡号（如 `{0,1}`、`{2,3}`、`{4,5,6,7}`），跨机流量被迫跨轨上脊层并叠加汇聚争抢，瓶颈降至 28.0 GB/s（$`14\ \mu\text{s}`$），步时 1,562.2 ms（2.95×），通信占 71.9%，MFU 14.0%，等效 2.71/8 卡（损耗 66.1%）。
4. **三机 `2+2+4`（3 节点跨 2 Leaf，3 条跨机边）**：再叠 2:1 过订阅脊层，瓶颈跌至 18.5 GB/s（$`22\ \mu\text{s}`$），步时 2,142.3 ms（4.05×），通信占 79.5%，MFU 仅 10.2%，等效健康卡只剩 1.98/8（损耗 75.3%）。
5. **散落 `1×8`（8 节点跨 4 Leaf，8 条跨机边）**：完全丧失 NVLink 与 PXN 代理，瓶颈 16.0 GB/s（$`25\ \mu\text{s}`$），步时 2,406.9 ms（4.55×），通信占 81.8%，MFU 9.1%，等效 1.76/8 卡（损耗 78.0%）。

![8 卡作业拆成 2+2+4 跨 2 Leaf 只剩 1.98 张健康卡](assets/03-topology-aware-placement/fig-04.svg)

按此算术，一项整机耗时 4 小时的 8 卡作业若以 `2+2+4` 跨 2 Leaf 启动，运行时间会拖成 16.2 小时（多烧 97.6 卡时）；即便多排队 1 小时等整机，总完工时间也仅 5 小时。这正是大作业宁等整机也不盲目放宽主机约束的定量依据。

### 2.2 Kueue TAS 拓扑建模：Topology CRD、三级注解语义与残余 Pod 核算

默认 `kube-scheduler` 逐个为 Pod 选节点，既不做 Gang 准入（见 [AI-02](./02-gang-scheduling-quotas.md)），也缺少跨 Pod 的多级拓扑容量视图。Kueue 的 Topology-Aware Scheduling（TAS，自 v0.14 起为默认开启的 beta 特性）把拓扑求解前移到队列准入阶段[[12]](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)。

管理员通过 `Topology` CRD 按从粗到细声明节点标签层级，并由 `ResourceFlavor` 的 `.spec.topologyName` 引用[[12]](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)：

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: Topology
metadata:
  name: h100-su-topology
spec:
  levels:
    - nodeLabel: topology.ai/su          # 32 节点 SU（256 卡）
    - nodeLabel: topology.ai/rack        # 机柜 / Leaf 亲和组
    - nodeLabel: kubernetes.io/hostname  # 单台 8 卡 NVLink 节点
```

作业在 `PodTemplate` 注解中声明约束语义[[12]](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)：
- **`kueue.x-k8s.io/podset-required-topology`**：硬约束，要求全部 Pod 落在指定层级的单一域内（单机 TP=8 填 `kubernetes.io/hostname`，GB200 多机填 `nvidia.com/gpu.clique`），装不下即等待。
- **`kueue.x-k8s.io/podset-preferred-topology`**：软偏好，先试指定层级，装不下时沿 `spec.levels` 逐级向上放宽直至允许跨多域；适合 DP 扩展，不宜用于强同步机内 TP。
- **`kueue.x-k8s.io/podset-unconstrained-topology`**：无约束但纳入 TAS 追踪，优先把 1–2 卡零散作业回填到半空节点，保护完整空机留给大作业。
- **`kueue.x-k8s.io/podset-group-name`**：将 LeaderWorkerSet 等多 PodSet 捆为同一拓扑适配单元，确保同一副本不跨域裂开[[12]](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)。

准入通过后，Kueue 写入域亲和并置 `spec.suspend: false` 交由 `kube-scheduler` 绑定。针对旧作业退出期间 `Terminating` Pod 尚未释放物理卡导致的误准入，Kueue v0.21 默认开启 `TASResidualPodAccounting`（beta），将残余 TAS Pod 计入物理容量并在释放完成前推迟准入，减少多余抢占[[12]](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)。

![Kueue TAS 在准入期锁定拓扑域再放行 kube-scheduler](assets/03-topology-aware-placement/fig-06.svg)

### 2.3 Slurm `topology/tree` 与 `topology/block` 对比及 Volcano `HyperNode`

Slurm 未启用拓扑插件时把节点当一维数组做 best-fit；启用后在 `topology.conf`（Slurm 25.05 起也支持多分区 `topology.yaml`）中建模物理网络[[13]](https://slurm.schedmd.com/topology.html)[[14]](https://slurm.schedmd.com/topology.conf.html)：

- **`TopologyPlugin=topology/tree`**：以 `SwitchName`、`Switches` 与 `Nodes` 描述分层交换树（可选字段 `LinkSpeed` 在官方手册中注明当前尚未用于调度优化[[14]](https://slurm.schedmd.com/topology.conf.html)）。算法寻找容纳作业的最低层交换机并在下方叶间做 best-fit，偏向尽快分配可用节点，需靠 `--switches=<count>[@<max-time>]` 限制叶数量与最长等待[[13]](https://slurm.schedmd.com/topology.html)。
- **`TopologyPlugin=topology/block`**：以 `BlockName`、`Nodes` 与后续层级须为前一级 2 的幂倍的 `BlockSizes` 划分强制分层块（如官方示例 `30,120`），优先最小化碎片并把作业锁定在低延迟块内，适配 GB200 NVL72 等强块域；配合 `--segment=<N>` 可按固定段长切分分配且免除所有段必须落在同一高层块的限制（节点总数大于段长时须能被其整除，便于在块内留出节点冗余应对故障）[[13]](https://slurm.schedmd.com/topology.html)[[14]](https://slurm.schedmd.com/topology.conf.html)，配合 `--exclusive=topo`（或分区级 `ExclusiveTopo`）可独占基础块防止块内干扰[[26]](https://slurm.schedmd.com/slurm.conf.html)。

```ini
# 模式 A：TopologyPlugin=topology/tree（轨道优化 SU 抽象为逻辑叶，避免节点多属歧义）
SwitchName=su01 Nodes=h100-[001-032]
SwitchName=su02 Nodes=h100-[033-064]
SwitchName=spine00 Switches=su[01-02]

# 模式 B：TopologyPlugin=topology/block（优先控碎片，对齐 16/32/64 节点块）
BlockName=blk01 Nodes=h100-[001-016]
BlockName=blk02 Nodes=h100-[017-032]
BlockSizes=16,32,64
```

Kubernetes 侧的 Volcano 则以统一 CRD `HyperNode` 表达树形网络性能域（按 `tier` 分层，后续版本扩展按层级名 `highestTierName` 约束），支持对接 NVIDIA `ufm` 自动发现拓扑，并通过 `networkTopology` 提供 `hard`/`soft` 模式[[15]](https://volcano.sh/en/docs/network_topology_aware_scheduling/)；自 v1.14 起，Volcano Job 进一步提供 `partitionPolicy` 为 TP/PP/DP 子组施加差异化拓扑约束[[25]](https://volcano.sh/en/blog/volcano-1.14.0-release/)。

![Kueue TAS、Slurm 拓扑与 Volcano HyperNode 各守边界](assets/03-topology-aware-placement/fig-05.svg)

### 2.4 局部性约束与排队延迟的跷跷板：生产轨迹的经验教训

强化局部性必然换来排队权衡。微软 Philly 生产轨迹（USENIX ATC 2019，两月约十万级 DNN 作业）证实，整卡刚性与 Gang 调度下，严格局部性会拉长多卡作业排队，而放宽局部性则引入网络争抢与同机干扰、压低硬件利用率[[17]](https://www.usenix.org/conference/atc19/presentation/jeon)。上海人工智能实验室 Acme 数据中心轨迹（USENIX NSDI 2024，Seren 与 Kalos 共 4,704 张 A100、2023 年 3–8 月）进一步发现，受大量短评测与微调穿插影响，LLM 研发作业平均时长比传统 DL 轨迹短 2.7×–12.8×，需通过解耦评测调度防止短任务撕碎大作业拓扑[[16]](https://www.usenix.org/conference/nsdi24/presentation/hu)。阿里巴巴 PAI 异构轨迹（NSDI 2022）同样印证多租户碎片与局部性的张力（完整碎片案例见 [AI-01](./01-gpu-pooling-fragmentation.md) 第 5.1 节）[[20]](https://www.usenix.org/conference/nsdi22/presentation/weng)。落地时应只把硬约束锁在「跨出即翻倍退化」的机内/块内边界，把 1–2 卡短作业显式导向 `unconstrained` 或零散小池。

## 第 3 章 · 多代异构 GPU 集群：硬件差异、木桶效应与推理分池

受交付周期与折旧周期约束（容量规划见 [AI-20](./20-gpu-fleet-capacity-planning.md)），生产 AI 平台常年并存 A100、H100、H200 与 L40S 等多代 GPU。若调度器把它们当成同一种 `nvidia.com/gpu`，就会同时遭遇同步木桶效应与显存带宽错配。

### 3.1 四类主力卡型规格对照：算力、显存与互联的三重断层

汇总 NVIDIA 官方规格[[1]](https://www.nvidia.com/en-us/data-center/h100/)[[5]](https://www.nvidia.com/en-us/data-center/h200/)[[6]](https://www.nvidia.com/en-us/data-center/a100/)[[7]](https://www.nvidia.com/en-us/data-center/l40s/)（并列稠密与 2:4 稀疏算力，显存沿用官方标称 GB）：

| GPU 型号（形态） | 稠密 BF16/FP16 | 稀疏标称 | 显存容量与类型 | 显存带宽 | 机内互联（双向） | 最大 TDP | 典型定位 |
|---|---:|---:|---|---:|---|---:|---|
| A100 SXM (80GB) | 312 TFLOPS | 624 TFLOPS | 80 GB HBM2e | 2.04 TB/s (2,039 GB/s) | 600 GB/s NVLink | 400 W | 存量中模训练、常规推理 |
| H100 SXM (80GB) | 989 TFLOPS | 1,979 TFLOPS | 80 GB HBM3 | 3.35 TB/s | 900 GB/s NVLink | 700 W | 大规模预训练、主力推理 |
| H200 SXM (141GB) | 989 TFLOPS | 1,979 TFLOPS | 141 GB HBM3e | 4.80 TB/s | 900 GB/s NVLink | 700 W | 长上下文 Decode、减 TP 降本 |
| L40S PCIe (48GB) | 362.05 TFLOPS | 733 TFLOPS | 48 GB GDDR6 | 0.86 TB/s (864 GB/s) | 64 GB/s PCIe Gen4（无 NVLink） | 350 W | 8B–14B 推理、视觉/扩散编码 |

三道断层决定了调度边界：H100/H200 稠密 BF16 算力是 A100 的 3.17× 且支持原生 FP8；H200 显存与带宽分别是 H100 的 1.76× 与 1.43×、是 L40S 的 2.94× 与 5.56×（直接决定 Decode 吐字上限，见 [AI-09](./09-inference-queueing-kv-memory.md)）；L40S 缺 NVLink、PCIe 带宽仅 H100 NVLink 的 1/14.1，不宜承接多卡高频 TP。

### 3.2 混合卡型同步并行的木桶退化与异构感知规划

用 `python3 calc/03.py` 的 `heterogeneous_barrel_and_inference` 算清「12 张 H100 凑 4 张 A100 跑 16 卡同步 DP」的真实代价（示意算例：单步总计算量 3,133.2 TFLOP，两代卡核利用率 45% → H100 有效 445.05 TFLOPS、A100 有效 140.40 TFLOPS，步末通信 60.0 ms）：

| 16 卡同步 DP 配置 | 瓶颈纯计算 (ms) | 单步耗时 (ms) | H100 空等占比 | 实得聚合算力 (TFLOPS) | 理论有效算力保留率 | 相对 16×H100 |
|---|---:|---:|---:|---:|---:|---:|
| 16×H100 均分微批（基准） | 440.0 | 500.0 | 0.0% | 6,266.3 | 88.0% | 1.00× |
| 16×A100 均分微批 | 1,394.7 | 1,454.7 | 0.0% | 2,153.7 | 95.9% | 0.34× |
| 12×H100 + 4×A100 朴素均分（木桶） | 1,394.7 | 1,454.7 | 68.5% | 2,153.7 | 36.5% | 0.34× |
| 12×H100 + 4×A100 算力加权微批 | 530.8 | 605.8 | 0.0% | 5,171.5 | 87.6% | 0.83× |

常规 DDP/FSDP 均分微批下，12 张 H100 在 440.0 ms 算完后只能在屏障前干等 4 张 A100 到 1,394.7 ms，空等 68.5%，全组实得 2,153.7 TFLOPS 与纯 16×A100 无异（聚合有效算力保留率仅 36.5%）。若按 3.17× 算力比加权切分微批（计入 15.0 ms 异构协调开销），单步压回 605.8 ms，实得 5,171.5 TFLOPS（保留率 87.6%）。

![12 张 H100 混 4 张 A100 朴素均分让 H100 空等 68.5%](assets/03-topology-aware-placement/fig-07.svg)

学术与系统演进提供了两条不同层次的异构路线：集群级路由由 Gavel（OSDI 2020）代表，基于「有效吞吐」矩阵把不同加速比的作业路由到最划算的同代卡并按轮次兑现配额，将 Makespan 改善 1.4×、平均完工时间改善 3.5×[[18]](https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak)；作业内混跑由 Metis（USENIX ATC 2024）代表，联合优化剖析器、代价模型与规划器（在流水级内偏向 DP 而非 TP），在 GPT-3、MoE 与 Wide-ResNet 上相对传统方法取得 1.05×–8.43× 加速[[19]](https://www.usenix.org/conference/atc24/presentation/um)。对标准 Megatron-LM/FSDP 集群而言，未压测过非均匀微批前，用独立 `ResourceFlavor` 禁止单个同步作业跨代是最稳妥的防线。

### 3.3 推理集群按模型大小分池：8B / 70B / 405B 的显存与带宽落点

在线推理天然多副本扩展，适合按模型规模分池（跨卡 PD 分离见 [AI-10](./10-prefill-decode-disaggregation.md)）。沿用官方标称显存数值并与权重十进制 GB 直接估算（口径差异与运行时/激活开销统一由 10% 预留覆盖），`python3 calc/03.py` 输出如下：

| 模型规模与精度 | 权重体积 | 推荐卡型与并行度 | 总显存 (GB) | 聚合带宽 (TB/s) | 权重占比 | 净余 KV 空间 (GB) | 工程落点判断 |
|---|---:|---|---:|---:|---:|---:|---|
| 8B (BF16) | 16.0 GB | 1×L40S (PCIe) | 48 | 0.86 | 33.3% | 27.2 | 单卡免 NVLink，把 H100 腾给大模型 |
| 8B (BF16) | 16.0 GB | 1×H100 SXM | 80 | 3.35 | 20.0% | 56.0 | 低并发下算力带宽双闲置 |
| 70B (BF16) | 141.1 GB | 4×A100 80GB (TP=4) | 320 | 8.16 | 44.1% | 146.9 | 机内 NVLink 可跑，适合离线/常规推理 |
| 70B (BF16) | 141.1 GB | 4×H100 80GB (TP=4) | 320 | 13.40 | 44.1% | 146.9 | 高并发低 ITL 主力档位 |
| 70B (BF16) | 141.1 GB | 2×H200 141GB (TP=2) | 282 | 9.60 | 50.0% | 112.7 | 卡数减半仍余 112.7 GB KV，单机 4 副本 |
| 405B (FP8) | 405.0 GB | 8×H100 80GB (TP=8) | 640 | 26.80 | 63.3% | 171.0 | 单机 8 卡装下，免跨机 TP 通信 |
| 405B (FP8) | 405.0 GB | 4×H200 141GB (TP=4) | 564 | 19.20 | 71.8% | 102.6 | 单机 2 副本，减少 TP 同步开销 |

分池有两条杠杆：一是把 8B–14B 与视觉编码下沉到 L40S 池，释放 NVLink 整机；二是用 141 GB 的 H200 把 70B 从 TP=4 压到 TP=2（带宽 9.60 TB/s 仍高于 4×A100，净余 KV 112.7 GB），把 405B FP8 从 TP=8 压到 TP=4，同时为多卡副本强制锁定机内拓扑避免跨机 TP 拖垮 ITL。

## 第 4 章 · 硬切分与共享溢出的排队算术：Erlang-C 与水位保护策略

禁止单作业跨代混跑后，池子如何切分直接决定排队体验：硬切独立小池在高载下放大等待，无保护合并又会让旧队列挤占高端卡。

### 4.1 独立池 vs 合并池的精确 Erlang-C 对比

以单台 8 卡节点为 1 个服务台，到达率 $`\lambda`$、平均时长 $`1/\mu`$、话务强度 $`a = \lambda/\mu`$、利用率 $`\rho = a/c < 1`$，M/M/c Erlang-C 公式（推导见 [CTL-02](https://zyaochen.github.io/sre-control/02-queueing-for-controllers/)）为：

$$C(c, a) = \frac{\dfrac{a^c}{c!} \cdot \dfrac{c}{c - a}}{\displaystyle\sum_{k=0}^{c-1} \frac{a^k}{k!} + \frac{a^c}{c!} \cdot \frac{c}{c - a}}, \qquad W_q = \frac{C(c, a)}{c\mu - \lambda}$$

以 32 台 8 卡节点（256 GPU）、平均作业时长 $`1/\mu = 1.5\text{ h}`$ 为例，`python3 calc/03.py` 精确对比两个独立 16 节点池（各 128 GPU）与一个合并 32 节点池：

| 节点利用率 $`\rho`$ | 独立 16 节点池 $`P(\text{wait})`$ | 独立 16 节点池 $`W_q`$ (min) | 合并 32 节点池 $`P(\text{wait})`$ | 合并 32 节点池 $`W_q`$ (min) | 平均等待降幅 |
|---:|---:|---:|---:|---:|---:|
| 60% | 4.2% | 0.6 | 0.5% | 0.0 | 93.9% |
| 70% | 13.0% | 2.4 | 3.8% | 0.4 | 85.3% |
| 75% | 20.5% | 4.6 | 8.3% | 0.9 | 79.7% |
| 80% | 30.5% | 8.6 | 16.1% | 2.3 | 73.7% |
| 85% | 43.3% | 16.2 | 28.2% | 5.3 | 67.4% |
| 90% | 59.1% | 33.3 | 45.8% | 12.9 | 61.3% |
| 92% | 66.3% | 46.6 | 54.5% | 19.2 | 58.9% |

在 GPU 集群常见的 80%–92% 高载区间，统计复用红利极为可观：85% 利用率下合并池将排队概率从 43.3% 压到 28.2%、平均等待从 16.2 降至 5.3 分钟（-67.4%）；92% 时从 46.6 降至 19.2 分钟（-58.9%）。

![两池合并让 85% 利用率下的平均排队时间下降 67.4%](assets/03-topology-aware-placement/fig-08.svg)

### 4.2 两代卡池的非对称溢出仿真：无保护自由溢出 vs 水位保护单向溢出

在 A100 与 H100 共存集群中，H100 专属作业（FP8/大显存）不能回退 A100，而通用 BF16 作业可单向溢出到 H100 并获得约 2.0× 加速。`python3 calc/03.py` 的 `simulate_two_gen_overflow`（300,000 样本、30,000 预热；A100 16 节点、均值 2.0 h、7.20 job/h → 90% 利用率；H100 16 节点、均值 1.0 h、12.80 job/h → 80% 利用率；溢出作业不可抢占跑完，均值 1.0 h）对比四种预留水位 `reserve`（空闲 H100 严格大于 `reserve` 才允许溢出）：

| 溢出策略 | A100 均值 (min) | A100 P95 (min) | H100 均值 (min) | H100 P95 (min) | 全局均值 (min) | A100 溢出比例 |
|---|---:|---:|---:|---:|---:|---:|
| 完全隔离（`reserve=16`） | 43.6（理论 44.4） | 175.9 | 5.7（理论 5.7） | 33.3 | 19.3（理论 19.6） | 0.0% |
| 水位保护（`reserve=3` 节点） | 5.7 | 37.7 | 7.0 | 38.0 | 6.6 | 7.8% |
| 水位保护（`reserve=2` 节点） | 5.3 | 37.0 | 7.2 | 38.8 | 6.5 | 8.5% |
| 无保护自由溢出（`reserve=0`） | 3.3 | 23.2 | 7.9 | 39.6 | 6.2 | 9.9% |

完全隔离与精确 Erlang-C 理论高度吻合，但 A100 队列 P95 达 175.9 分钟；无保护自由溢出（`reserve=0`）虽把 A100 均值压到 3.3 分钟，却将 H100 专属队列均值推高 38.6% 至 7.9 分钟（P95 39.6 分钟）；预留 3 节点水位（保留 18.8% 缓冲）仅溢出 7.8% 的通用作业，就把 A100 均值从 43.6 压到 5.7 分钟（-86.9%，P95 降至 37.7 分钟）、全局均值从 19.3 压到 6.6 分钟（-65.8%），H100 均值仅增加 1.3 分钟。

### 4.3 在 Kueue Cohort 与 Slurm 分区中落地多代卡池溢出护栏

落地护栏守住三条原则：单作业不跨代、单向借用封顶保留高端缓冲、镜像覆盖多代 CUDA 架构（如 `sm_80` 与 `sm_90`）且借用卡时按弹性溢出单独计费归因（见 [AI-19](./19-ai-finops-unit-economics.md)）。Kueue 通过 `ClusterQueue` 顺序枚举 `flavors` 与 `borrowingLimit` 即可落地[[24]](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)：

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: general-bf16-cq
spec:
  cohortName: gpu-fleet-cohort
  flavorFungibility:
    whenCanBorrow: MayStopSearch    # A100 设 borrowingLimit=0 满载后顺移，H100 可借用即停
    whenCanPreempt: TryNextFlavor
  resourceGroups:
    - coveredResources: ["nvidia.com/gpu"]
      flavors:
        - name: a100-sxm-flavor
          resources:
            - name: "nvidia.com/gpu"
              nominalQuota: "128"
              borrowingLimit: "0"
        - name: h100-sxm-flavor     # 封顶借用 104 卡（留 24 卡 = 3 节点缓冲）
          resources:
            - name: "nvidia.com/gpu"
              nominalQuota: "0"
              borrowingLimit: "104"
```

Slurm 侧等效方案是为两代卡分建 `a100-pool` 与 `h100-pool`，另建低优先级、带 `PreemptMode=REQUEUE` 与 `MaxNodes` 上限的 `h100-overflow` 分区，通用作业提交 `-p a100-pool,h100-overflow`[[26]](https://slurm.schedmd.com/slurm.conf.html)。

## 第 5 章 · 典型故障与公开事故：碎片抢占死锁、节点替换误排与过订阅最小割

多租户生产集群的拓扑事故集中出现在抢占选 victim、节点故障替换与跨区过订阅三个边界。以下梳理三起公开记录与一组机制推演。

### 5.1 【公开事件·审计报告】Kueue TAS 碎片抢占误准入与跨队列 Fair Sharing 冲突（Issue #5243 与 #10815，2025–2026）

Kueue 社区先后披露两起「抢占规划未与拓扑求解打通」的典型缺陷[[21]](https://github.com/kubernetes-sigs/kueue/issues/5243)[[22]](https://github.com/kubernetes-sigs/kueue/issues/10815)：

- **碎片抢占致幽灵准入与队头阻塞（Issue #5243，2025-05-13 报告，2025-12-01 关闭）**：4 节点 × 8 GPU 集群挂载 `kubernetes.io/hostname` 拓扑。每节点运行 6 个 1-GPU 高优作业与 2 个 1-GPU 低优作业。提交 1 个标有 `podset-preferred-topology: kubernetes.io/hostname` 的高优 8-GPU 作业后，Kueue 驱逐了散落在 4 节点上的全部 8 个低优作业凑齐全局 8 卡配额并准入该作业；但无任何单机有 8 张空卡，作业永久 `Pending`，进而阻塞后续 1-GPU 高优作业（8 张物理卡闲置却无法准入）[[21]](https://github.com/kubernetes-sigs/kueue/issues/5243)。该问题随社区补充碎片抢占回归测试（PR #7991）关闭。
- **跨队列 Fair Sharing 与 GB200 16 节点 Clique 回收停滞（Issue #10815，2026-04-28 报告，截至 2026 年 12 月仍开放）**：`gec-kueue` 与 `unified-queue` 在 Kueue `v0.15.2` 上共享 `gb200` Flavor 并启用 `reclaimWithinCohort: Any`。`unified-queue` 超额借用期间，`gec-kueue` 提交需要单个 16 节点 `nvidia.com/gpu.clique`（64 卡）的高优作业并长期报 `quota-shortage` / `topology-fit` 停滞。报告者最初推测抢占规划器未感知拓扑导致选出的受害者散落于多 clique 而被 TAS 拒绝；维护者核查指出 TAS 抢占路径本身会校验拓扑约束，并怀疑该环境命中了已在 `v0.15.8` 经 PR #10193 修复的多资源 TAS 抢占候选不足缺陷，且日志中还叠加了节点亲和与不健康 taint 排除等因素（因后续缺乏复现补充，该 Issue 已被机器人标为 `lifecycle/rotten`）[[22]](https://github.com/kubernetes-sigs/kueue/issues/10815)。

两起缺陷表明，拓扑感知若只做正向准入不贯通逆向抢占，就会在碎片化借用下演变为死锁或回收失灵；高优整块队列需限制借用方对完整拓扑块的零散渗透。

### 5.2 【公开事件·审计报告】Kueue TAS 节点故障替换触发同节点双 Pod 误排布（Issue #9210，2026-02）

2026-02-13 报告、2026-02-16 经 PR #9211 修复的 Kueue Issue #9210 暴露了故障替换中的竞态误排[[23]](https://github.com/kubernetes-sigs/kueue/issues/9210)。在 `topology-block` → `topology-rack` → `hostname` 三层拓扑中，`node1`/`node2`/`node3` 同属 `b1/r1`，2-Pod JobSet 初始落在 `node1` 与 `node2`。`node1` 变 `NotReady` 后，`node_failure_controller` 选中 `node3` 顶替，把分配列表更新为 `[node2, node3]`。当旧 `Terminating` Pod 滞留在 `node1` 时，`topology_ungater.go` 按标签读 rank 失败回退贪心分配，反而正确落到 `[node2, node3]`；但若旧 Pod 被快速清理，读 rank 反而「成功」执行，把新替换的 `pod1` 误指派到正在跑 `pod2` 的 `node2`（`pod1 -> node2, pod2 -> node2`），新补入的 `node3` 空置[[23]](https://github.com/kubernetes-sigs/kueue/issues/9210)。节点自愈演练需同时覆盖 `Terminating` 滞留与快速消失两条路径，核查替换后各 rank 节点唯一性。

### 5.3 【厂商公告】Meta RoCE 跨 AI Zone 过订阅与最小割拓扑感知调度实践（SIGCOMM 2024）

Meta 在 2024 年 8 月配合 ACM SIGCOMM 2024 论文发布的工程报告中披露，其训练专用后端 RoCEv2 网络（BE）与前端数据/检查点网络（FE）物理分离[[9]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。单个 AI Zone 由 RTSW（叶层铜缆 DAC）与深缓冲 CTSW（脊层 400G 光纤）构成无阻塞 Clos；当 Llama 3.1 405B 等大作业突破单 AI Zone 规模时，跨区汇聚层（ATSW）按设计存在过订阅并通过 ECMP 均衡。为此 Meta 增强了训练调度器，让其掌握每台服务器在逻辑拓扑中的位置，在作业跨多 AI Zone 时求解「最小割（minimum cut）」并推荐最优 rank 映射，把高频通信留在区内置换，显著削减跨区拥塞[[9]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。这说明拓扑调度不止选节点，还需把逻辑 rank 顺序与物理域对齐。

### 5.4 【示意】跨 Rail 碎片排布叠加两代卡池误混跑引发的 MFU 坍缩与排队雪崩

以下为按机制构造的示意场景，数字为本文 `calc/03.py` 算例。某平台运行 16 台 8 卡 A100 与 16 台 8 卡 H100 节点，均采用 400G 轨道优化织网。一次夜间变更中，大量 2 卡微调任务未隔离直入主力 H100 队列，在 8 台整机上凿出 `2+2+4` 碎片；值班人员为消积压，将一项 8 卡 TP=8 任务从主机硬约束改为软偏好，又放开了一项 16 卡 DP 任务的跨代 Flavor 限制凑成 12×H100 + 4×A100。

15 分钟内双重退化同时显现：8 卡 TP=8 被拆为 `2+2+4` 跨 2 Leaf，通信占比跳至 79.5%，单步从 529.0 ms 放大 4.05× 至 2,142.3 ms，MFU 从 41.4% 跌至 10.2%，等效仅剩 1.98 张健康卡（损耗 75.3%），4 小时作业拖成 16.2 小时；16 卡混跑作业因 12 张 H100 空等 4 张 A100（68.5%），单步拉长至 1,454.7 ms，实得算力跌至 2,153.7 TFLOPS，反过来拖慢两代池释放速度。值班 SRE 中止退化作业、恢复主机 `required` 与单代 Flavor 约束、把 1–2 卡短任务收敛到 `unconstrained` 零散池，并为 A100 队列启用 `reserve=3` 节点（借用上限 104 卡）的 H100 单向溢出后，A100 均值排队由 43.6 降至 5.7 分钟，H100 整机 MFU 恢复 41.4%。

![拓扑失配与碎片阻塞排障先区分准入阻塞与运行退化](assets/03-topology-aware-placement/fig-09.svg)

## 第 6 章 · Runbook：拓扑感知调度与异构集群值班检查清单

值班遇「有空卡却长期 `Pending`」或「同规模作业步时翻倍、MFU 显著跌穿」时，按以下 12 项逐条定界：

- [ ] **检查 1：核验节点内 NVLink 健康**：在节点执行 `nvidia-smi topo -m` 与 `nvidia-smi nvlink -s`，确认 8 卡间全为 `NV18`（H100/H200）或 `NV12`（A100）且无 `Inactive` 链路；若退化为 `SYS`/`PHB` 或断链，立即打 taint 摘除转报修（硬件失效率见 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)）。
- [ ] **检查 2：核验节点拓扑标签完整度**：执行 `kubectl get nodes -L topology.ai/su,topology.ai/rack,nvidia.com/gpu.clique,nvidia.com/gpu.product`（Slurm 用 `scontrol show topology`）；可调度 GPU 节点缺失任意层级标签数量 > 0 时，暂停入池并修复标签同步。
- [ ] **检查 3：排查 8 卡 TP 作业跨节点拆分**：执行 `kubectl get pods -l job-name=<job> -o wide`；若 TP=8 落于 > 1 台节点（如 `4+4`、`2+2+4`，通信占比超 62.3%–79.5%），核查是否误配 `podset-preferred-topology`，改为 `podset-required-topology: kubernetes.io/hostname` 后重排。
- [ ] **检查 4：排查多机作业跨 SU 过订阅边界**：关联 Pod 所在节点的 `topology.ai/su` 标签（Slurm 用 `squeue -j <jobid> -O NodeList`）；16–256 卡作业无最小割映射而跨多 SU 时，评估 1.22×–3.29× 步时损耗，启用 `topology/block` 或上调 `required` 层级。
- [ ] **检查 5：核验 Rail 端口与 NCCL PXN**：执行 `ibstat` / `rdma link` 确认 8 口均 `Active` 且 400 Gbps；核对容器未设 `NCCL_PXN_DISABLE=1` 且 `NCCL_DEBUG=INFO` 显示走 IB/RoCE 与 PXN。实测跨机单向 busbw < 35 GB/s 时，转 [NET-20](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/) 查丢包、PFC 与哈希碰撞。
- [ ] **检查 6：复测机内与跨机 AllReduce 带宽**：跑 `nccl-tests`（单机 `all_reduce_perf -b 64M -e 64M -g 8`、双机 `-np 16`），对照 `python3 calc/03.py` 输出；H100 机内 < 300 GB/s 或跨机同 Rail < 35 GB/s 即判定物理互联劣化。
- [ ] **检查 7：定位有空卡却 `Pending` 与幽灵准入**：查 `kubectl describe workload <name>` 与节点空卡直方图；若全局空卡达标却无单域满足，或已准入但 Pod 永久 `Pending`（类 Issue #5243），确认 `TASResidualPodAccounting` 已启并清理/重排零散低优任务腾出整机。
- [ ] **检查 8：核查跨队列 Fair Sharing 回收停滞**：高优整块作业在低优队列超额借用下长期 `Pending` 时，检索 Kueue 事件与日志中的 `topology-fit`/`quota-shortage` 阻塞及节点 taint 排除记录，并核查版本是否包含 PR #10193（v0.15.8+）修复（类 Issue #10815）；必要时临时下调借用队列 `borrowingLimit` 或定向驱逐同一拓扑块内的借用作业。
- [ ] **检查 9：核验故障替换后 Pod 与 Rank 唯一性**：节点 `NotReady` 自动替换后，核对新旧 Pod 节点映射；若出现同节点双 Pod 冲突（类 Issue #9210）或 `Terminating` 滞留超 120 s，确认旧节点已彻底隔离后再清孤儿 Pod 并核对 Kueue 修复版本。
- [ ] **检查 10：审计同步训练跨代误混跑**：核查作业全部 Pod 所在节点的 `nvidia.com/gpu.product` 标签集合；若非异构加权作业出现 > 1 种卡型（H100 空等可达 68.5%），立即中止并锁定单代 `ResourceFlavor`。
- [ ] **检查 11：核查推理模型与卡池匹配度**：盘点推理服务所在节点池；8B–14B 占 H100/H200 SXM 时迁移至 L40S 池，70B BF16 结合 `python3 calc/03.py` 评估 2×H200（112.7 GB 净余 KV）替代 4×H100（146.9 GB）减卡降本。
- [ ] **检查 12：季度复算多代池排队与溢出水位**：取近 30 天各池 $`\lambda`$、$`1/\mu`$ 与 $`\rho`$ 代入 `python3 calc/03.py`；存量池利用率持续 > 85%（16 节点池 $`W_q > 16.2\text{ min}`$）且高端池 < 80% 时启用预留 15%–20%（如 3 节点）单向溢出，高端池排队抬升超基线 25% 即上调预留水位。

## 延伸阅读

- 📎 [AI-01｜算力池化与调度｜GPU 算力池化、虚拟化与碎片算术：MIG、MPS、时间片与整卡装箱](./01-gpu-pooling-fragmentation.md)
- 📎 [AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额：Kueue、Volcano、抢占公平性与死锁规避](./02-gang-scheduling-quotas.md)
- 📎 [AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md)
- 📎 [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)
- 📎 [NET-18｜AI 基础设施｜AI 负载改写网络：集合通信原语、同步屏障与 Scale-Up/Scale-Out 双平面](https://zyaochen.github.io/sre-network/18-ai-collective-traffic/)
- 📎 [NET-19｜AI 基础设施｜RDMA 与无损以太网：InfiniBand、RoCEv2、PFC 死锁、DCQCN 与轨道优化拓扑](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)
- 📎 [NET-20｜AI 基础设施｜万卡集群网络演进与运维：包喷洒、UEC、PD 分离 KV 网络、光模块闪断与慢节点定位](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/)
- 📎 [SYS-18｜AI 系统｜AI 节点系统解剖：HGX/NVL72 机内拓扑、内核驱动、锁页内存风暴与统一内存](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)
- 📎 [SYS-20｜AI 系统｜异构调度与万卡节点 SRE：DRA/MIG、DCGM 遥测、Xid/ECC 自愈、降频与静默损坏](https://zyaochen.github.io/sre-system/20-gpu-cluster-sre/)
- 📎 [CTL-02｜控制论底座｜排队论给控制器的约束：利特尔定律、利用率拐点、尾延迟放大与滞后信号](https://zyaochen.github.io/sre-control/02-queueing-for-controllers/)

## 参考文献

[1] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[2] NVIDIA. NVIDIA DGX H100 User Guide: Introduction to DGX H100 (online documentation) [https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)

[3] NVIDIA. NVIDIA DGX SuperPOD Reference Architecture (DGX H100): Network Fabrics (online documentation) [https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)

[4] NVIDIA. NVIDIA GB200 NVL72 Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/gb200-nvl72/](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)

[5] NVIDIA. NVIDIA H200 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h200/](https://www.nvidia.com/en-us/data-center/h200/)

[6] NVIDIA. NVIDIA A100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/a100/](https://www.nvidia.com/en-us/data-center/a100/)

[7] NVIDIA. NVIDIA L40S Data Center GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/l40s/](https://www.nvidia.com/en-us/data-center/l40s/)

[8] Karthik Mandakolathur, Sylvain Jeaugey. Doubling all2all Performance with NVIDIA Collective Communication Library 2.12. NVIDIA Technical Blog (2022) [https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/](https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/)

[9] Adi Gangidi, James Hongyi Zeng (Meta). RoCE networks for distributed AI training at scale. Engineering at Meta (2024) [https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)

[10] Weiyang Wang, Manya Ghobadi, Kayvon Shakeri, Ying Zhang, Naader Hasani. Rail-only: A Low-Cost High-Performance Network for Training LLMs with Trillion Parameters. arXiv:2307.12169 (2023/2024) [https://arxiv.org/abs/2307.12169](https://arxiv.org/abs/2307.12169)

[11] Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary, Vijay Anand Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti, Julie Bernauer, Bryan Catanzaro, Amar Phanishayee, Matei Zaharia. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. SC '21, arXiv:2104.04473 (2021) [https://arxiv.org/abs/2104.04473](https://arxiv.org/abs/2104.04473)

[12] Kubernetes SIG Scheduling. Topology-Aware Scheduling — Kueue Documentation (online documentation) [https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)

[13] SchedMD. Slurm Workload Manager — Topology Guide (online documentation) [https://slurm.schedmd.com/topology.html](https://slurm.schedmd.com/topology.html)

[14] SchedMD. Slurm Workload Manager — topology.conf (online documentation) [https://slurm.schedmd.com/topology.conf.html](https://slurm.schedmd.com/topology.conf.html)

[15] Volcano Authors. Network Topology Aware Scheduling — Volcano Documentation (online documentation) [https://volcano.sh/en/docs/network_topology_aware_scheduling/](https://volcano.sh/en/docs/network_topology_aware_scheduling/)

[16] Qinghao Hu, Zhisheng Ye, Zerui Wang, Guoteng Wang, Meng Zhang, Qiaoling Chen, Peng Sun, Dahua Lin, Xiaolin Wang, Yingwei Luo, Yonggang Wen, Tianwei Zhang. Characterization of Large Language Model Development in the Datacenter. USENIX NSDI '24 (2024) [https://www.usenix.org/conference/nsdi24/presentation/hu](https://www.usenix.org/conference/nsdi24/presentation/hu)

[17] Myeongjae Jeon, Shivaram Venkataraman, Amar Phanishayee, Junjie Qian, Wencong Xiao, Fan Yang. Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads. USENIX ATC '19 (2019) [https://www.usenix.org/conference/atc19/presentation/jeon](https://www.usenix.org/conference/atc19/presentation/jeon)

[18] Deepak Narayanan, Keshav Santhanam, Fiodar Kazhamiaka, Amar Phanishayee, Matei Zaharia. Heterogeneity-Aware Cluster Scheduling Policies for Deep Learning Workloads (Gavel). USENIX OSDI '20 (2020) [https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak](https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak)

[19] Taegeon Um, Byungsoo Oh, Minyoung Kang, Woo-Yeon Lee, Goeun Kim, Dongseob Kim, Youngtaek Kim, Mohd Muzzammil, Myeongjae Jeon. Metis: Fast Automatic Distributed Training on Heterogeneous GPUs. USENIX ATC '24 (2024) [https://www.usenix.org/conference/atc24/presentation/um](https://www.usenix.org/conference/atc24/presentation/um)

[20] Qizhen Weng, Wencong Xiao, Yinghao Yu, Wei Wang, Cheng Wang, Jian He, Yong Li, Liping Zhang, Wei Lin, Yu Ding. MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters. USENIX NSDI '22 (2022) [https://www.usenix.org/conference/nsdi22/presentation/weng](https://www.usenix.org/conference/nsdi22/presentation/weng)

[21] Kueue Contributors. Issue #5243: TAS: Resource Fragmentation Causing Admitted/Unschedulable Workload Despite Hostname Level Tag. GitHub (2025) [https://github.com/kubernetes-sigs/kueue/issues/5243](https://github.com/kubernetes-sigs/kueue/issues/5243)

[22] Kueue Contributors. Issue #10815: Fairsharing preemption conflict with TAS topology. GitHub (2026) [https://github.com/kubernetes-sigs/kueue/issues/10815](https://github.com/kubernetes-sigs/kueue/issues/10815)

[23] Kueue Contributors. Issue #9210: Wrong pod placement when node replacement is performed. GitHub (2026) [https://github.com/kubernetes-sigs/kueue/issues/9210](https://github.com/kubernetes-sigs/kueue/issues/9210)

[24] Kubernetes SIG Scheduling. ClusterQueue — Kueue Documentation (online documentation) [https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)

[25] Volcano Authors. Volcano v1.14 Released: Entering a New Era of Unified AI Scheduling. Volcano Blog (2026) [https://volcano.sh/en/blog/volcano-1.14.0-release/](https://volcano.sh/en/blog/volcano-1.14.0-release/)

[26] SchedMD. Slurm Workload Manager — slurm.conf (online documentation) [https://slurm.schedmd.com/slurm.conf.html](https://slurm.schedmd.com/slurm.conf.html)

---

上一篇：[AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额：Kueue、Volcano、抢占公平性与死锁规避](./02-gang-scheduling-quotas.md) · [目录](./README.md) · 下一篇：[AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md)
