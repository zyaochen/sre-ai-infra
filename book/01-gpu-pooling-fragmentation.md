# AI-01｜算力池化与调度｜GPU 算力池化、虚拟化与碎片算术：MIG、MPS、时间片与整卡装箱

> **一句话**：GPU 算力池化受制于两道物理边界：单卡内部的硬件切分与故障隔离决定共享能否承载多租户，集群层面的整机拓扑与装箱策略决定空卡能否拼出多卡作业。沿用 Kubernetes 默认 `LeastAllocated` 打散策略，在 12.5% 分配率时即把整机 8 卡容量清零；盲目用时间片或无界 MPS 超卖，会把单点 OOM 或非法访存放大成整卡连坐。先按整机训练池与零散共享池分治，再用 `MostAllocated`/FGD 压低碎片并匹配 MIG 或有界 MPS，才能把名义分配率转化为真实有效算力。
>
> 🎯 **这篇文档解决什么问题**：GPU 集群运维有四个反直觉现象。监控显示集群分配率 80%–92%、仍有上百张空卡，提交 8 卡训练作业却长期 Pending；小模型推理、评测与研发的 SM 占空比不足 10%，整卡独占让大半算力空转；启用 Time-Slicing 或 MPS 把单卡超卖给多个 Pod 后，单个租户 OOM 或非法访存会连坐打挂同卡邻居；改用 MIG 硬件隔离后，常见均匀切分又把 12.5%–42.9% 的显存、带宽或 SM 永久搁浅在硬件缝隙里，且重切分时无法保留在途任务。
>
> 使用方式：第 1 章拆解整卡低效实证与四种池化路线的故障隔离边界；第 2 章量化 A100/H100 80GB 的 MIG 7×8 几何折损与 GPU Operator 策略；第 3 章给出 MPS 与时间片的显存开销、突发延迟模型及 Kubernetes DRA 演进；第 4 章用 64 节点 × 8 卡（512 卡）静态扫描与动态仿真计算碎片率与装箱收益；第 5 章复盘大规模碎片实证、MIG 驱动漏洞、MPS 控制面缺陷与机制推演。值班排障可直接翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **整卡独占在研发与小推理中必然闲置，但粗放共享会催生碎片墙**：Alibaba PAI 6,742 卡生产集群（NSDI '22）实测单实例 SM 中位占用仅 0.042 卡，靠卡内共享平均节省 50% 请求卡数[[1]](https://www.usenix.org/conference/nsdi22/presentation/weng)；微软 Philly（ATC '19）在用 GPU 均值为 52%[[4]](https://www.usenix.org/conference/atc19/presentation/jeon)；Acme 半年 LLM 轨迹（NSDI '24）剖析的 7B HumanEval 评测案例显示，模型加载与数据预处理耗去 29.5% 时长致 GPU 空等[[5]](https://www.usenix.org/conference/nsdi24/presentation/hu)。但 Alibaba PAI 6,200+ 卡共享集群（ATC '23）也证实，无碎片感知的共享在 85%–90% 分配率即触顶，Cluster H 在 92% 分配率下仍有 500 张空卡无法调度[[2]](https://www.usenix.org/conference/atc23/presentation/weng)。
- **池化选型的分水岭在于故障域而非灵活度**：MIG 硬件切分 SM、HBM、内存控制器与 L2 缓存，单实例 Xid 94 错被隔断在本实例内[[6]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)[[21]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)；CUDA MPS 支持显存与线程上限，但同卡致命异常会波及全部共享客户端并令服务端进入 `FAULT` 态拒收新连接[[10]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)[[11]](https://docs.nvidia.com/deploy/mps/architecture.html)；Time-Slicing 无显存与故障隔离，单 Pod 泄漏即可连坐全卡 OOM[[13]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)。
- **A100/H100 80GB 的 MIG 采用 7 SM × 8 HBM 不对称几何，均匀切分必有折损**：按 NVIDIA 官方表[[7]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)，`7×1g.10gb` 满占 7/7 SM 却搁浅 1/8（12.5%、10.0 GB）显存与带宽（A100 SXM 损 254.9 GB/s，H100 SXM 损 418.8 GB/s）；`2×3g.40gb` 满占 80.0 GB 显存却搁浅 1/7（14.3%）SM；`3×2g.20gb` 双维搁浅 14.3% SM 与 25.0% 显存；`4×1g.20gb` 搁浅 42.9% SM。上述常见组合中，混切 `1×4g.40gb + 1×3g.40gb`（以及含 `3g.40gb` 的混切如官方 `all-balanced` `1×3g.40gb + 1×2g.20gb + 2×1g.10gb`、`1×3g.40gb + 2×2g.20gb`）或整卡 `7g.80gb` 才能令两维同时满载 100.0%。
- **低占空比下 MPS 突发延迟远优于时间片，但过载会撞上上下文与 L2 拐点**：单卡 H100 80GB（80.0 GiB 预算基数）示意模型中，单副本 8.0 ms（20% SM）并跑 $`N=4\text{–}8`$ 副本时，MPS 突发 P99 延迟为 9.1–16.5 ms，较 Time-Slicing（35.8–71.8 ms）压低 3.9–4.3 倍，$`N=12`$ 还可省 6.85 GiB 静态上下文显存；但超过 $`N=6`$（峰值 514.1 req/s）后 SM 饱和与 L2 竞争令吞吐回落[[10]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)[[12]](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)。
- **默认打散在 12.5% 分配率即清零 8 卡容量，治理靠装箱、FGD 与分池**：64 节点 × 8 卡（512 卡）集群中，放入 64 个 1 卡任务（12.5% 分配、448 空卡）时，`LeastAllocated`（Spread）就将 8 卡容量清零（$`F_8 = 100.0\%`$）；37.5% 分配率（192 卡占、320 空卡）下，`MostAllocated`（Bin-packing）保住全部 40 个整机槽（$`F_8 = 0.0\%`$），Random 仅余 8.3 个（$`F_8 = 79.3\%`$）。动态仿真中，独立整机池配合装箱将 8 卡排队缩短 8.7 倍；FGD 在 6,200+ 卡生产评估中将未分配 GPU 最多压低 49%，盘活 290 张卡[[2]](https://www.usenix.org/conference/atc23/presentation/weng)。

本篇首次展开全书「算力与拓扑」维度，并贯通其余三轴：算力与拓扑建立从单卡 7×8 MIG 切片、MPS/时间片到 512 卡装箱的定量链条（机内硬件物理拓扑见 [SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)，驱动与设备插件底座见 [SYS-20](https://zyaochen.github.io/sre-system/20-gpu-cluster-sre/)）；时延与显存量化上下文静态开销与切换延迟（衔接 [AI-09](./09-inference-queueing-kv-memory.md)）；正确性与韧性厘清 Xid 94/95、MPS `FAULT` 传染与 MIG 驱动重配漏洞；效能与经济性揭示不可调度空卡对单位成本的隐性吞噬（见 [AI-19](./19-ai-finops-unit-economics.md)）。后续 [AI-02](./02-gang-scheduling-quotas.md) 讲 Gang Scheduling 与配额，[AI-03](./03-topology-aware-placement.md) 讲跨机拓扑，[AI-04](./04-train-infer-colocation.md) 讲训推混部。

![算力池化决定四层隔离边界与碎片上限](assets/01-gpu-pooling-fragmentation/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 池化动因与隔离边界 | 整卡为何闲置，共享后单 Pod 为何打挂邻居 | SM 占空比实证、四路线对照、Xid 94/95 与 MPS `FAULT` | DCGM SM 指标、`nvidia-smi`、Xid 日志 |
| 第 2 章 · MIG 7×8 切分算术 | A100/H100 切 MIG 为何总有显存或 SM 用不满 | 7×8 几何折损、混切组合、`single`/`mixed` 与重配停机 | `calc/01.py`、`nvidia-smi mig -lgip` |
| 第 3 章 · MPS、时间片与 DRA | 同卡能装几个副本、延迟差多少，DRA 解决了什么 | 上下文开销、时间片切换模型、DRA `ResourceSlice`/`ResourceClaim` | `calc/01.py`、`kubectl get resourceslices` |
| 第 4 章 · 集群碎片与装箱算术 | 还有 320 空卡为何排不下 8 卡作业，调度器怎么配 | $`F_8`$ 碎片率、`MostAllocated`、FGD 梯度下降、分池隔离 | `calc/01.py`、`KubeSchedulerConfiguration` |
| 第 5 章 · 典型故障与公开事故 | 真实集群在碎片、MIG、MPS 上踩过哪些坑 | PAI 500 卡搁浅、CVE-2026-24197、Issue #1726/#1118 | 论文实证、CVE 公告、GitHub Issue |
| 第 6 章 · Runbook | 值班遇到 8 卡排队、碎片或 MPS 异常先查什么 | 12 条量化检查项、阈值与止损处置 | `kubectl`、`nvidia-smi`、PromQL |

## 第 1 章 · 整卡独占为何利用率低：异构负载特征与四种池化机制的隔离边界

把一张 80 GB 显存、数百 TFLOPS 算力的 GPU 独占给单个容器，在大模型分布式训练里合理，但在研发、评测与小模型推理中会造成大面积算力空转。试图通过共享挤出空闲算力时，不同虚拟化路线的隔离边界差异极大，选错路线会把成本优化变成故障放大器。

### 1.1 生产轨迹里的算力闲置：0.042 卡中位数与 29.5% 预处理空等

多份大规模集群实证轨迹一致印证了整卡独占在混合负载下的低效：

1. **小任务占主导，SM 中位消费极低**：Weng 等人（NSDI '22）分析 Alibaba PAI 覆盖 6,742 张 GPU、1,800+ 台节点与 1,300 名用户的两月轨迹，发现单实例 SM 使用量中位数仅为 0.042 张 GPU，仅 3% 实例的 GPU 实际用量超过其请求量；通过卡内空间显存切分与时间复用，PAI 平均节省 50% 请求卡数，且高利用率 GPU 中仅 4.5% 存在潜在 SM 竞争[[1]](https://www.usenix.org/conference/nsdi22/presentation/weng)。
2. **多租户训练集群的在用均值同样受拓扑制约**：Jeon 等人（ATC '19）在微软 Philly 集群两月追踪中测得在用 GPU 硬件均值仅 52%；多卡作业为缩减排队被迫跨机分散部署时，同步通信开销会进一步拖低利用率[[4]](https://www.usenix.org/conference/atc19/presentation/jeon)。
3. **LLM 研发周期的非计算空窗**：Hu 等人（NSDI '24）对 Acme 集群六个月 LLM 轨迹分析表明，以 7B 模型运行 HumanEval 评测为例，进入 GPU 推理前的模型加载与数据预处理阶段耗时超 1 分钟，占总评测时长的 29.5%（另有 19.0% 用于 CPU 侧代码正确性测试），期间占用的整卡处于空等状态[[5]](https://www.usenix.org/conference/nsdi24/presentation/hu)。

结合在线推理 Decode 阶段天生卡在 HBM 带宽斜坡（[AI-09](./09-inference-queueing-kv-memory.md)），只要集群承载小模型推理、评测与交互式开发，整卡独占必然沉淀过半算力。节点监控如何区分名义分配率与真实 `DCGM_FI_PROF_SM_ACTIVE` 见 [OBS-18](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)。

### 1.2 四条池化路线的能力边界：整卡、MIG、MPS 与 Time-Slicing

面向 NVIDIA 数据中心 GPU 的容器池化落为四条路径：整卡独占、MIG、CUDA MPS 与 Time-Slicing，沿「硬件切分 → 代理上下文并发 → 驱动时间片轮转」逐级提升灵活度、逐级削弱隔离性[[6]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)[[10]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)[[13]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)。

| 对比维度 | 整卡独占 | MIG 硬件切片 | CUDA MPS | Time-Slicing |
|---|---|---|---|---|
| 底层机制 | 设备直通单容器 | 物理切分 SM、HBM、内存控制器、L2 与拷贝引擎 | 单代理进程托管多客户端上下文，SM 空间并发 | 驱动按时间片轮转多个独立 CUDA 上下文 |
| SM 算力隔离 | 100% 物理独占 | 硬件硬隔离（1/7 切片） | 软上限（`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`） | 无比例保证，所有进程均分时间片 |
| 显存与带宽隔离 | 物理独占 | 容量/带宽/L2 全硬件 QoS（1/8 切片） | 显存软配额（`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`），共控制器 | 无显存隔离，共 HBM 与 L2，切换冲刷缓存 |
| 故障隔离域 | 单物理卡 | 单 GPU Instance（Xid 94 隔离） | 整张物理卡（致命异常连坐全卡客户端） | 整张物理卡（OOM 与 Xid 均波及全卡） |
| 单卡最大切分数 | 1 | A100/H100 最多 7 个（`1g.10gb`） | 默认连接数下最多 60 个上下文（受实机约束） | 由管理员配置 `replicas` 数量超卖 |
| 互斥与重配代价 | 无互斥；无需重配 | 重切需清空整卡 Pod；与 MPS 互斥 | 与 MIG、Time-Slicing 互斥；需重载守护进程 | 与 MPS 互斥，可叠在 `mixed` MIG 上；改 ConfigMap |

![四种 GPU 池化路线在隔离与弹性间不可兼得](assets/01-gpu-pooling-fragmentation/fig-02.svg)

三条易忽略的工程边界：第一，NVIDIA Device Plugin 规定节点级 Time-Slicing 与 MPS 互斥，且 MPS 不能叠在 MIG 实例上，而 Time-Slicing 可以叠在 `mixed` 策略暴露的 MIG 实例上[[13]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)[[15]](https://github.com/NVIDIA/k8s-device-plugin)。第二，Time-Slicing 下 Pod 申请 `nvidia.com/gpu: 2` 并不会获得 2 倍算力，GPU 仅对同卡所有进程均分时间片，需配合 `failRequestsGreaterThanOne: true` 拦截误申请[[13]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)。第三，CUDA 显存分配默认不清零，非硬件隔离的共享池跨安全租户复用还存在残留显存与 L2 侧信道风险。

### 1.3 故障域传染链：Xid 94/95 隔断、MPS `FAULT` 锁死与时间片 OOM 连坐

决定共享技术能否进入核心在线池的硬标尺，是单租户异常时的爆炸半径：

- **MIG 硬件切片（Xid 94 隔断 vs Xid 95 整卡重置）**：每个 GPU Instance（GI）独占物理 SM、HBM、内存控制器与 L2 分区[[6]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。从 A100 起，驱动将硬件错误分为两级[[21]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)：Xid 94（`ROBUST_CHANNEL_CONTAINED_ERROR`）被隔断在故障 GI 内（日志标明 `GPU-I:xx`），仅重启故障实例进程，同卡邻居无感；Xid 95（`ROBUST_CHANNEL_UNCONTAINED_ERROR`）波及同卡多个应用/实例，受影响 GPU 需排空任务后执行 `RESET_GPU` 重置才可恢复（不支持在线 GPU Reset 的平台才需重启节点，硬件失效率见 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)）。
- **CUDA MPS（广播报错 + `FAULT` 态阻塞恢复）**：尽管客户端拥有独立 GPU 虚拟地址空间，官方明确其错误隔离受限[[10]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)[[11]](https://docs.nvidia.com/deploy/mps/architecture.html)。单客户端触发致命 GPU 异常会向共享该卡的全部客户端广播报错且不指认肇事者（仅致命内存错在服务端日志记录 PID）；服务端随即由 `ACTIVE` 跌入 `FAULT` 态，拒绝所有新连接（`CUDA_ERROR_MPS_SERVER_NOT_READY`），直到所有受波及旧客户端全部退出后才重建上下文恢复[[11]](https://docs.nvidia.com/deploy/mps/architecture.html)。只要 1 个僵尸客户端捕获异常后卡死未退，整张卡就会长期锁死；未经同步强杀活跃客户端又可能令服务端与其他客户端挂起[[10]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。
- **Time-Slicing（零显存与故障隔离）**：所有副本共用同一物理 HBM 池，任一 Pod 显存突增或泄漏即连坐同卡邻居在下次分配时触发 `CUDA out of memory`，致命 Xid 同样直接击穿全卡[[13]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)[[15]](https://github.com/NVIDIA/k8s-device-plugin)。

![故障域决定共享卡能否承载跨租户在线业务](assets/01-gpu-pooling-fragmentation/fig-03.svg)

## 第 2 章 · MIG 硬件切分算术：A100 80GB 与 H100 80GB 的 7×8 几何折损与组合装箱

多租户推理池通常首选 MIG 拿硬件隔离，但不少集群在卡面排满同规格 MIG 后复盘发现，仍有 12.5%–42.9% 的 HBM 或 SM 凭空蒸发。根源来自硅片上的 `7 × 8` 物理切片几何。

### 2.1 7 个计算切片 × 8 个显存切片的物理不对称

据 NVIDIA MIG User Guide（Table 13 为 H100 80GB，Table 15 为 A100 并按 80GB 比例缩放命名）[[6]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)[[7]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)：A100 80GB 与 H100 80GB 均将计算划为 7 份等额 SM 切片（$`1/7`$），将显存与内存控制器带宽划为 8 份等额切片（$`1/8`$）。每个 GI 绑定连续 SM、显存、L2 与拷贝引擎；GI 下可再拆 Compute Instance（CI），但同 GI 内 CI 共享显存与引擎，因此多租户隔离最小单元是 GI。此外需注意命名陷阱：`MIG 1g.10gb` 在 80GB 卡上是最小片（1/8 显存，最多 7 个），在 A100 40GB 上则是双倍显存片（2/8 显存，最多 4 个）[[7]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)。

容量与带宽口径说明：NVIDIA 官方标称 A100 80GB SXM 为 80 GB HBM2e、2,039 GB/s（PCIe 为 1,935 GB/s）[[8]](https://www.nvidia.com/en-us/data-center/a100/)；H100 80GB SXM 为 80 GB HBM3、3.35 TB/s（3,350 GB/s）[[9]](https://www.nvidia.com/en-us/data-center/h100/)。实机 `nvidia-smi` 约报 81,559 MiB（≈ 79.65 GiB），开启 MIG 后的绝对 SM 数也随 SKU 略有差异，上线以实机 `nvidia-smi mig -lgip` 为准。下文 `calc/01.py` 采用官方精确切片分数 $`k/7`$ 与 $`m/8`$，按 80.0 GB、2,039 GB/s 与 3,350 GB/s 折算绝对损益。

### 2.2 算例：A100 80GB / H100 80GB 常见 MIG 组合的显存与带宽折损

整卡 SM 利用率 $`\eta_{\text{SM}} = (\sum s_i)/7`$，显存与带宽利用率 $`\eta_{\text{mem}} = (\sum m_i)/8`$。`python3 calc/01.py` 计算 7 种有效全卡组合如下：

| 整卡 MIG 切分组合 | 实例数 | SM 切片 | SM 利用率 | HBM 切片 | 显存/带宽利用率 | 有效显存 (GB) | 搁浅显存 (GB) | A100 SXM 搁浅带宽 (GB/s) | H100 SXM 搁浅带宽 (GB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `7 × 1g.10gb` | 7 | 7/7 | 100.0% | 7/8 | 87.5% | 70.0 | 10.0 | 254.9 | 418.8 |
| `4 × 1g.20gb` | 4 | 4/7 | 57.1% | 8/8 | 100.0% | 80.0 | 0.0 | 0.0 | 0.0 |
| `3 × 2g.20gb` | 3 | 6/7 | 85.7% | 6/8 | 75.0% | 60.0 | 20.0 | 509.8 | 837.5 |
| `3 × 2g.20gb + 1 × 1g.10gb` | 4 | 7/7 | 100.0% | 7/8 | 87.5% | 70.0 | 10.0 | 254.9 | 418.8 |
| `2 × 3g.40gb` | 2 | 6/7 | 85.7% | 8/8 | 100.0% | 80.0 | 0.0 | 0.0 | 0.0 |
| `1 × 4g.40gb + 1 × 3g.40gb` | 2 | 7/7 | 100.0% | 8/8 | 100.0% | 80.0 | 0.0 | 0.0 | 0.0 |
| `1 × 7g.80gb`（整卡 MIG） | 1 | 7/7 | 100.0% | 8/8 | 100.0% | 80.0 | 0.0 | 0.0 | 0.0 |

![7×8 硬件几何让均匀 MIG 组合搁浅 12.5%–42.9% 资源](assets/01-gpu-pooling-fragmentation/fig-04.svg)

四条落地判断：
1. **`7 × 1g.10gb` 永久搁浅 12.5% 显存与带宽**：7 个实例用光 7/7 SM 后，第 8 块显存片（10.0 GB 与 254.9 / 418.8 GB/s 带宽）无 SM 可配对，512 卡纯 `1g.10gb` 池等价锁死 64 张卡的显存与带宽。
2. **`3 × 2g.20gb` 是双维最重陷阱**：同时搁浅 14.3% SM 与 25.0%（20.0 GB）显存，H100 单卡白丢 837.5 GB/s 带宽；在余位补一个 `1g.10gb` 组成 `3×2g.20gb + 1×1g.10gb` 可收回 14.3% SM 与 10.0 GB 显存。若改切 `4 × 1g.20gb` 则搁浅 42.9% SM（且 H100 表 13 中 `1g.20gb` 仅分 1/8 L2，4 实例仅用 50.0% L2[[7]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)）。
3. **带宽受限推理优先 `2 × 3g.40gb` 或 `1 × 4g.40gb + 1 × 3g.40gb`**：`2 × 3g.40gb` 吃满 100.0% 显存、HBM 带宽与 L2 且规格对称；若节点混跑 Prefill/编码与 Decode 服务，混切 `4g.40gb + 3g.40gb` 是最简（双实例）且双维 100.0% 的零折损拆分（多实例零折损混切亦可选 `1×3g.40gb + 2×2g.20gb` 或官方 `all-balanced` 组合 `1×3g.40gb + 1×2g.20gb + 2×1g.10gb`）。
4. **防范实例内部二次碎片**：7B 模型需 22 GB 显存时，塞 `2g.20gb` 会 OOM，升档 `3g.40gb` 又留白 45%；硬件折损与实例留白相乘才是真实利用率。

### 2.3 GPU Operator 的 `single` / `mixed` 策略与静态重配代价

GPU Operator 通过 `nvidia-mig-manager` 监听 `nvidia.com/mig.config` 标签并调用 `mig-parted` 切分；从 `v26.3.0` 起启动时经 NVML 运行时生成 `<node-name>-mig-config` ConfigMap[[14]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)。两种策略权衡明显：`single` 将所有 MIG 伪装成 `nvidia.com/gpu`，业务无需改资源名，但要求全节点所有卡采用同一 Profile，否则 GFD 标为 `<model>-MIG-INVALID`；`mixed` 按规格上报独立资源名（如 `nvidia.com/mig-1g.10gb`、`nvidia.com/mig-3g.40gb`），支持混切但按资源种类裂变出新的碎片维度[[14]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)。

重配停机代价是静态 MIG 的主要短板：修改几何前目标 GPU 不能运行任何用户任务，MIG Manager 会临时停掉 Device Plugin、GFD 与 DCGM Exporter[[14]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)。A100 开关 MIG 需 GPU Reset（部分云主机需 `WITH_REBOOT=true` 重启节点）[[14]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)；H100 虽免 Reset，但模式不持久化至 InfoROM，重启后需重施加[[25]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html)。因此静态 MIG 适合按周/月规划推理子池，不适合追逐分钟级潮汐。

## 第 3 章 · MPS 与 Time-Slicing 共享算术：显存静态开销、上下文切换延迟与 Kubernetes DRA 演进

在同租户高密度小推理或不支持 MIG 的卡型（T4、L4、A16）上，需要评估 CUDA MPS 与 Time-Slicing；而要打破静态切分与整数计数枷锁，则要看 Kubernetes DRA。

### 3.1 MPS 空间并发、上下文硬上限与显存缩放机制

CUDA MPS 由 `nvidia-cuda-mps-control` 与 `nvidia-cuda-mps-server` 将多客户端 CUDA Stream 汇聚到同一硬件调度队列，使低占空比核函数并发填满空闲 SM[[11]](https://docs.nvidia.com/deploy/mps/architecture.html)。上线需盯三条硬约束：
1. **单卡上下文硬上限**：默认 `CUDA_DEVICE_MAX_CONNECTIONS=2` 时，单卡 MPS Server 最多支持 60 个客户端 CUDA 上下文（早期 Volta 文档为 48 个）；调高连接数上限会成比例缩减最大客户端数，超限后 `cuCtxCreate()` 报错[[10]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。
2. **显存与算力双上限**：`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` 封顶单客户端 CUDA 显存分配；`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 限制可用 SM 线程比例（内核按硬件 SM 粒度向上取整）[[10]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)[[12]](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)。
3. **缩窄线程比例可省静态显存**：NVIDIA 文档指出，每个 MPS 客户端独立分配的上下文存储随可用线程数缩放，默认 100% 开放会浪费大量上下文显存，收紧 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 可同时获得算力 QoS 与更小显存脚印[[10]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。

### 3.2 算例（示意）：MPS 与 Time-Slicing 共享单卡的显存开销与突发延迟模型

以下采用 `calc/01.py` 的示意模型（非特定驱动实机基准）。设定：单张 H100 80GB（80.0 GiB 预算基数，实机 `nvidia-smi` 约 79.65 GiB）部署 $`N \in \{1..16\}`$ 个小推理副本（单副本权重 4.00 GiB + 激活/KV 1.50 GiB = 5.50 GiB 净显存）。

显存静态开销（示意）：Time-Slicing 每副本维护完整独立上下文（0.85 GiB），总占 $`M_{\text{TS}}(N) = 6.35 N`$ GiB；MPS 设 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE = floor(100/N)` 后，单副本上下文缩为 $`0.20 + 0.65 / N`$ GiB，加 0.30 GiB 共享服务端基座：

$$M_{\text{MPS}}(N) = 0.30 + N \cdot \left(5.50 + 0.20 + \frac{0.65}{N}\right) = 0.95 + 5.70 N\text{ GiB}$$

突发延迟（示意）：单副本纯算耗时 $`T_0 = 8.0\text{ ms}`$，单副本仅占 $`u_{\text{single}} = 20\%`$ SM。Time-Slicing 设时间片 $`q = 2.0\text{ ms}`$（$`K=4`$ 片）与切换/L2 冷冲刷惩罚 $`\delta_{\text{cs}} = 0.25\text{ ms}`$；MPS 允许最多 5 副本在空闲 SM 重叠，每增 1 并发邻居计 $`\alpha_{\text{mem}} = 4\%`$ HBM/L2 争用与 $`t_{\text{ipc}} = 0.15\text{ ms}`$ 通信开销（$`N \ge 2`$）：

$$T_{\text{TS}}(N) = N T_0 + (N K - 1)\delta_{\text{cs}}, \qquad T_{\text{MPS}}(N) = T_0 \max(1.0,\, N u_{\text{single}})\left(1 + \alpha_{\text{mem}}(N - 1)\right) + t_{\text{ipc}}$$

`python3 calc/01.py` 输出对照如下：

| 副本数 $`N`$ | TS 总显存 (GiB) | TS 开销 (GiB) | MPS 总显存 (GiB) | MPS 开销 (GiB) | MPS 省显存 (GiB) | TS P99 (ms) | MPS P99 (ms) | 延迟比 | TS 吞吐 (req/s) | MPS 吞吐 (req/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.35 | 0.85 | 6.65 | 1.15 | -0.30 | 8.0 | 8.0 | 1.00× | 125.0 | 125.0 |
| 2 | 12.70 | 1.70 | 12.35 | 1.35 | 0.35 | 17.8 | 8.5 | 2.10× | 112.7 | 236.1 |
| 4 | 25.40 | 3.40 | 23.75 | 1.75 | 1.65 | 35.8 | 9.1 | 3.92× | 111.9 | 439.1 |
| 6 | 38.10 | 5.10 | 35.15 | 2.15 | 2.95 | 53.8 | 11.7 | 4.61× | 111.6 | 514.1 |
| 8 | 50.80 | 6.80 | 46.55 | 2.55 | 4.25 | 71.8 | 16.5 | 4.34× | 111.5 | 483.9 |
| 10 | 63.50 | 8.50 | 57.95 | 2.95 | 5.55 | 89.8 | 21.9 | 4.10× | 111.4 | 456.4 |
| 12 | 76.20 | 10.20 | 69.35 | 3.35 | 6.85 | 107.8 | 27.8 | 3.88× | 111.4 | 431.7 |
| 13 | 82.55 (OOM) | 11.05 | 75.05 | 3.55 | 7.50 | 116.8 | 30.9 | 3.77× | 111.3 | 420.2 |
| 14 | 88.90 (OOM) | 11.90 | 80.75 (OOM) | 3.75 | 8.15 | 125.8 | 34.2 | 3.68× | 111.3 | 409.4 |
| 16 | 101.60 (OOM) | 13.60 | 92.15 (OOM) | 4.15 | 9.45 | 143.8 | 41.1 | 3.50× | 111.3 | 389.2 |

![低占空比下 MPS 较时间片压低 3.9–4.6 倍突发延迟](assets/01-gpu-pooling-fragmentation/fig-05.svg)

三点量化边界：第一，Time-Slicing 在 $`N=12`$ 时静态开销达 10.20 GiB、总占 76.20 GiB（95.3%），$`N=13`$ 即 OOM；MPS 在 $`N=12`$ 仅耗 3.35 GiB 开销（省 6.85 GiB），至 $`N=14`$（80.75 GiB）才越顶，预留 15% 余量（68.0 GiB）下安全上限为 TS 10 副本、MPS 11 副本。第二，Time-Slicing 无法空间并行，切换惩罚令聚合吞吐从 125.0 跌至 111.4 req/s，突发 P99 升至 107.8 ms；MPS 在 $`N=4\text{–}6`$ 甜区 P99 仅 9.1–11.7 ms（压低 3.9–4.6 倍），聚合吞吐达 439.1–514.1 req/s（峰值 514 req/s）。第三，超过 $`N=6`$ 后 SM 已饱和，HBM/L2 争用令 MPS 吞吐从 514.1 回落到 $`N=12`$ 的 431.7 req/s、延迟升至 27.8 ms，因此同租户 MPS 副本数以 4–6 为甜区。

### 3.3 从 Device Plugin 到 Kubernetes DRA：动态声明与按需切片

传统 Device Plugin 只能上报不透明整数（`nvidia.com/gpu: 1`），调度器既看不到卡型/显存属性，也无法按需合并或拆分 MIG。Kubernetes Dynamic Resource Allocation（DRA，`resource.k8s.io/v1`）于 Kubernetes v1.34（2025 年 8 月）达 GA 并默认开启[[17]](https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/)，在最新官方文档中标注为自 v1.35 起全面 Stable[[16]](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/)。它用四个标准对象重构调度闭环：节点驱动发布带属性与容量的 `ResourceSlice`；管理员定义 `DeviceClass`；工作负载经 `ResourceClaim` / `ResourceClaimTemplate` 写 CEL 条件过滤；`kube-scheduler` 绑定后由 `kubelet` 调用驱动 `NodePrepareResources` 并经 CDI 挂载进容器[[16]](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/)。

![Kubernetes DRA 用声明式对象取代整数资源计数](assets/01-gpu-pooling-fragmentation/fig-06.svg)

DRA 池化生态有两块演进能力与明确边界：一是 v1.34 引入的 `DRAConsumableCapacity`（Alpha），允许驱动在 `ResourceSlice` 设置 `AllowMultipleAllocations: true` 使单设备或切片在调度器配额保护下被多个 `ResourceClaim` 共享，配合 Extended Resource Mapping（Alpha）让旧 Pod 语法平滑过渡[[17]](https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/)[[18]](https://kubernetes.io/blog/2025/09/18/kubernetes-v1-34-dra-consumable-capacity/)；二是迁入 Kubernetes SIGs 的 `kubernetes-sigs/dra-driver-nvidia-gpu` 提供的 `DynamicMIG`（Alpha，依赖 `DRAPartitionableDevices`），可按需创建销毁 MIG，但启用后需停用 `nvidia-mig-manager` 且不与旧版 Device Plugin 同节点共存，同时因单物理卡独立发布 `ResourceSlice`，尚不能自动做到跨物理卡严格装箱[[19]](https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu)。

## 第 4 章 · 集群级 GPU 碎片算术：不可调度空卡率、装箱策略与碎片梯度下降

单卡切分再精细，多节点放置策略选错仍会让数百张空卡拼不出一个 8 卡训练作业。8 台机器各空 1 张卡，总空卡是 8，但对单机 NVLink 8 卡作业而言有效容量是 0。

### 4.1 两种碎片率口径：整机 8 卡不可调度率 $`F_8`$ 与 FGD 统计碎片率

设集群有 $`M`$ 台 8 卡节点，节点 $`i`$ 空卡数 $`f_i \in \{0..8\}`$，总空卡 $`G_{\text{free}} = \sum f_i`$，干净整机数 $`N_8 = |\{i : f_i = 8\}|`$，零散残片 $`G_{\text{frag}} = \sum (f_i \bmod 8) = G_{\text{free}} - 8 N_8`$。面向 8 卡整机作业的不可调度空卡率定义为：

$$F_8 = \frac{G_{\text{frag}}}{G_{\text{free}}} = \frac{\sum_{i=1}^{M} (f_i \bmod 8)}{\sum_{i=1}^{M} f_i} \qquad (G_{\text{free}} > 0)$$

面对混合规格与 CPU/内存耦合，Weng 等人（ATC '23）进一步定义了面向任务分布 $`\mathcal{M}`$（每类规格 $`m`$ 权重 $`p_m`$）的统计碎片量 $`F_n(\mathcal{M})`$：若节点 $`n`$ 余卡不足（Deficient）或因宿主 CPU/内存耗尽致空卡搁浅（Stranded）而装不下 $`m`$，则节点全部空卡 $`u_n`$ 对 $`m`$ 计为碎片[[2]](https://www.usenix.org/conference/atc23/presentation/weng)：

$$F_n(\mathcal{M}) = \sum_{m \in \mathcal{M}} p_m \cdot u_n \cdot \mathbb{I}\left(\text{node } n \text{ cannot fit } m\right), \qquad f_n(\mathcal{M}) = \frac{F_n(\mathcal{M})}{u_n}$$

FGD（Fragmentation Gradient Descent）每次调度选择令节点碎片增量 $`\Delta F_n = F_n^{\text{after}} - F_n^{\text{before}}`$ 最小的节点，沿碎片梯度最陡下降方向装箱[[2]](https://www.usenix.org/conference/atc23/presentation/weng)[[3]](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2023)。

### 4.2 算例：64 节点 × 8 卡（512 卡）集群的 Spread、Random 与 Bin-packing 对照

Kubernetes `NodeResourcesFit` 默认采用 `LeastAllocated`（Spread），装箱需切换为 `MostAllocated` 或 `RequestedToCapacityRatio`[[20]](https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/)。用 `calc/01.py` 对 64 节点 × 8 卡（512 卡）集群做静态扫描（32、64 卡档位为纯 1 卡任务；128 卡起按 1:1 数量比交替投入 1 卡与 2 卡任务，如 192 卡为 64×1 卡 + 64×2 卡）：

| 零散占用卡数 | 分配率 | 空卡 | 理论 8 卡上限 | Spread 余 8 卡位 | Spread 搁浅 ($`F_8`$) | Random 余 8 卡位 | Random $`F_8`$ | Bin-packing 余 8 卡位 | Bin-packing $`F_8`$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0% | 512 | 64 | 64 | 0 (0.0%) | 64.0 | 0.0% | 64 | 0.0% |
| 32 | 6.2% | 480 | 60 | 32 | 224 (46.7%) | 38.6 | 35.7% | 60 | 0.0% |
| 64 | 12.5% | 448 | 56 | 0 | 448 (100.0%) | 23.3 | 58.3% | 56 | 0.0% |
| 128 | 25.0% | 384 | 48 | 0 | 384 (100.0%) | 16.3 | 66.0% | 48 | 0.0% |
| 192 | 37.5% | 320 | 40 | 0 | 320 (100.0%) | 8.3 | 79.3% | 40 | 0.0% |
| 256 | 50.0% | 256 | 32 | 0 | 256 (100.0%) | 3.9 | 87.8% | 32 | 0.0% |
| 320 | 62.5% | 192 | 24 | 0 | 192 (100.0%) | 1.8 | 92.7% | 24 | 0.0% |
| 384 | 75.0% | 128 | 16 | 0 | 128 (100.0%) | 0.6 | 96.4% | 16 | 0.0% |

![37.5% 分配率下 Spread 让 320 空卡拼不出 1 个 8 卡作业](assets/01-gpu-pooling-fragmentation/fig-07.svg)

在 37.5% 分配率（192 卡占、320 空卡）切面上：Spread 让全部 64 台节点各占 3 卡、余 5 卡，320 空卡全部搁浅，可用 8 卡作业为 0（$`F_8 = 100.0\%`$）——事实上早在 12.5% 分配率（64×1 卡）时 Spread 就已将 8 卡容量清零；Random（千次均值）仅保住 8.3 个整机位，253.8 空卡搁浅（$`F_8 = 79.3\%`$）；Bin-packing 将 192 卡紧压至 24 台满载节点，保住全部 40 个整机槽（$`F_8 = 0.0\%`$），到 75.0% 分配率仍保 16 个整机槽。

![零散占比仅 12.5% 时 Spread 已将 8 卡容量清零](assets/01-gpu-pooling-fragmentation/fig-08.svg)

### 4.3 动态抖动与 CPU 搁浅：从 `MostAllocated` 到 FGD 与分池

静态摆放无法反映短任务退出留下的空洞，以及 Alibaba PAI 观测到的高 CPU/GPU 比（8 卡机任务请求 CPU/GPU 比达硬件 1.9 倍[[1]](https://www.usenix.org/conference/nsdi22/presentation/weng)）引发的 CPU 搁浅。`calc/01.py` 对同一 64 节点 × 8 卡（96 CPU 核/节点）执行 1,200 步（200 步预热 + 1,000 步统计）动态到达-退出仿真（40% 1卡/20核、25% 2卡/24核、15% 4卡/40核、20% 8卡/80核），对比四策略：

| 调度策略 | 稳态分配率 | 平均空卡 | 8 卡碎片 ($`F_8`$) | FGD 统计碎片 | CPU 搁浅空卡 | 排队 8 卡作业 | 8 卡即刻调度率 | 8 卡平均排队步 | 完成 8 卡数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `spread` (`LeastAllocated`) | 88.7% | 57.7 | 57.7 (100.0%) | 35.3 | 24.2 | 13.11 | 0.0% | 29.77 | 427 |
| `binpack` (`MostAllocated`) | 88.9% | 56.8 | 43.6 (85.2%) | 32.4 | 28.4 | 2.08 | 38.8% | 4.74 | 435 |
| `fgd`（GPU 加权梯度下降） | 88.4% | 59.5 | 50.1 (90.5%) | 31.0 | 24.8 | 3.90 | 27.2% | 8.90 | 435 |
| `subpool`（34 整机池 + 30 装箱池） | 89.0% | 56.2 | 39.8 (80.4%) | 32.4 | 29.5 | 1.50 | 56.4% | 3.42 | 439 |

仿真揭示四点现实：其一，动态退出下 `binpack` 虽无法保持 0% 碎片（$`F_8=85.2\%`$），但把 8 卡排队较 `spread` 缩短 6.3 倍（4.74 vs 29.77 步），即刻调度率升至 38.8%。其二，纯 GPU 装箱把高 CPU 比 1 卡任务往同节点堆叠，CPU 搁浅空卡（28.4 张）反超 `spread`（24.2 张）。其三，`fgd` 拿到最低统计碎片（31.0 张）并将 CPU 搁浅压回 24.8 张，但在混跑池中为避搁浅偶尔会拆开干净整机。其四，「34 整机专属池 + 30 装箱共享池（允许 8 卡借用共享池干净节点）」的 `subpool` 拿到全场最优：89.0% 分配率、80.4% 最低 $`F_8`$、56.4% 即刻调度率与 3.42 步最短排队（较 `spread` 缩短 8.7 倍）。

落地第一步可在 `kube-scheduler` 的 `NodeResourcesFit` 启用 `MostAllocated` 并给 `nvidia.com/gpu` 设高权重（如 `10:1:1`）[[20]](https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/)，再对大训池加 Taint 阻挡零散任务渗入：

```yaml
apiVersion: kubescheduler.config.k8s.io/v1
kind: KubeSchedulerConfiguration
profiles:
- schedulerName: gpu-binpack-scheduler
  pluginConfig:
  - name: NodeResourcesFit
    args:
      scoringStrategy:
        type: MostAllocated
        resources:
        - { name: nvidia.com/gpu, weight: 10 }
        - { name: cpu, weight: 1 }
        - { name: memory, weight: 1 }
```

多机 Gang Scheduling、配额借还与防死锁抢占见 [AI-02](./02-gang-scheduling-quotas.md)，跨机 NVLink/Rail 拓扑感知见 [AI-03](./03-topology-aware-placement.md)。

## 第 5 章 · 典型故障与公开事故：大规模碎片搁浅、MIG 重配置漏洞与 MPS 控制面崩溃

池化与碎片故障很少表现为单一时间点的瞬时全断，更常见为持续数周的算力蒸发、动态切换引发的守护进程崩溃，或控制面漏洞击穿隔离边界。

### 5.1 【厂商公告】Alibaba PAI 生产集群碎片搁浅实证（NSDI '22 & ATC '23）：92% 分配率下 500 张空卡无法调度

Weng 等人联合 Alibaba Group 与香港科技大学在 NSDI '22 与 ATC '23 披露了 Alibaba PAI 生产 GPU 集群的一手测量[[1]](https://www.usenix.org/conference/nsdi22/presentation/weng)[[2]](https://www.usenix.org/conference/atc23/presentation/weng)。在 2020 年 6,742 卡集群启用共享压低单卡空转后，后续共享集群（`cluster-trace-gpu-v2023`）出现严重碎片墙：多集群分配率普遍在 85%–90%（极端超 80%）即开始任务积压[[2]](https://www.usenix.org/conference/atc23/presentation/weng)[[3]](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2023)。高负载集群 Cluster H（1,200+ 节点、6,200+ GPU、107k CPU 核）在调度 7.6k+ 任务后 GPU 分配率达 92%（CPU 75%），已完全无法接入新任务，而全集群仍有 500 张 GPU 空闲。

拆解剩余资源可见两重失配：约 92% 节点剩余不足 1 张 GPU，而 49% 排队任务请求 ≥ 1 张整卡（Deficient GPU）；另有部分节点因宿主 CPU/内存耗尽令空卡搁浅（Stranded GPU）[[2]](https://www.usenix.org/conference/atc23/presentation/weng)。这与微软 Philly（ATC '19）在整卡多租户训练中记录的局部性-排队权衡形成呼应[[4]](https://www.usenix.org/conference/atc19/presentation/jeon)。上线 FGD 调度插件后，在 6,200+ 卡生产轨迹仿真中未分配 GPU 较经典基线减少 33%–49%（盘活 150–290 张 GPU）；在共享任务占比为 40%、60%、80%、100% 的系列测试中，FGD 的未分配率分别为 6.0%、8.7%、10.9%、13.4%，各档位均低于五种对比基线[[2]](https://www.usenix.org/conference/atc23/presentation/weng)。

### 5.2 【厂商公告】NVIDIA Linux 驱动 MIG 分区管理漏洞 CVE-2026-24197（2026 年 5 月）：重配置路径缺陷可挂起整卡

2026 年 5 月 NVIDIA 安全公告（Bulletin 5821，MITRE/CNA 编号 CVE-2026-24197）表明硬件 MIG 隔离不覆盖内核驱动控制面重配路径[[22]](https://cveawg.mitre.org/api/cve/CVE-2026-24197)。NVIDIA Linux 显示驱动（含 Tesla 数据中心与 vGPU 分支）在 MIG 分区管理代码中存在内存子系统路由资源的不安全默认初始化缺陷（CWE-1188），在创建、销毁或变更 MIG 分区期间可触发数据损坏或 GPU 挂起导致拒绝服务（DoS）。该漏洞 CVSS v3.1 评分 6.5（Medium，向量 `AV:L/AC:L/PR:L/UI:N/S:C/C:N/I:N/A:H`），`Scope: Changed` 与 `Availability: High` 说明本地低权限触发即可波及整卡租户可用性，影响 R595 `< 595.71.05`、R580 `< 580.159.03` 与 R535 `< 535.309.01` 驱动分支[[22]](https://cveawg.mitre.org/api/cve/CVE-2026-24197)。生产多租户平台需将 MIG 分区变更权限收敛至高权限节点控制器并及时跟进驱动补丁。

### 5.3 【公开事件·审计报告】NVIDIA `k8s-device-plugin` MPS 动态切换崩溃与副本溢出（Issue #1726 & #1118，2025–2026 年）

NVIDIA Device Plugin 仍将 `sharing.mps` 标为实验性特性[[15]](https://github.com/NVIDIA/k8s-device-plugin)，社区两起一手 Issue 暴露了核心控制面与硬件配额风险：
- **Issue #1726（2026 年 4 月，PR #1822 修复）**：GPU Operator `v26.3.0`（`k8s-device-plugin:v0.19.0`）通过节点标签将未切分节点动态热切换至 MPS（如 `mps-10x`）时，`config-manager` 在 `findPidToSignal` 中遍历进程时未校验切片长度即索引 `cmdline[0]`，叠加上游 `SyncableConfig.Get()` 指针竞态，触发 `index out of range [0] with length 0` panic 并进入 `CrashLoopBackOff`（前代 `v25.10.1` 正常）[[23]](https://github.com/NVIDIA/k8s-device-plugin/issues/1726)。
- **Issue #1118（2025 年 1 月）**：跨卡型配置 MPS 副本时，A16 设 6 副本（5 副本正常）、T4 超 21 副本、A30 超 30 副本即报 `all CUDA-capable devices are busy or unavailable`，日志显示插件按副本数均分单客户端显存配额（A16 6 副本时为 `2559M`）与线程比例（`16%`）后在训练负载下触发 `Xid 69` 致命错误（该 Issue 后因无后续活动自动关闭，未获官方定论），提示实际可用副本数受单副本显存/线程配额与具体负载约束，可能远低于理论 60 上限，上线前需按目标卡型与负载逐档压测[[24]](https://github.com/NVIDIA/k8s-device-plugin/issues/1118)。

### 5.4 【示意】64 节点混跑集群默认 `LeastAllocated` 引发 8 卡饥饿与 MPS 故障连坐推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/01.py`）。某 64 节点 × 8 卡（512 卡）H100 80GB 混跑集群沿用默认 `LeastAllocated`，并在部分卡上以无界 MPS 共跑 8 个跨业务推理副本。

1. **碎片饥饿**：早高峰 64 个 1 卡调试容器与 64 个 2 卡服务（192 卡，占 37.5%）被 `LeastAllocated` 均匀撒入全部 64 台节点（每台占 3 余 5）。监控显示仍有 320 张空闲 H100，但随后提交的 10 个 8 卡训练全部 Pending（$`F_8 = 100.0\%`$，可用整机为 0）。
2. **MPS 连坐**：午高峰某共享 8 副本 H100 中 1 个新发版副本因算子越界触发致命 GPU 异常，同卡 8 副本同时报错，MPS Server 跌入 `FAULT` 态拒收新连接（`CUDA_ERROR_MPS_SERVER_NOT_READY`）；因 1 个旧副本卡死未退，整卡阻塞超 15 分钟连坐 7 个健康服务报 5xx。
3. **止损与治理**：紧急期 `cordon` 故障 MPS 节点并清退残留客户端恢复 `ACTIVE`，将零散调试容器迁至带 `MostAllocated` 的子池腾出 40 台干净整机；长期将跨业务推理迁入 `2×3g.40gb` 与 `4g+3g` MIG 池，同租户有界 MPS 控在 4–6 副本，划定 34 整机池 + 30 装箱池（稳态 8 卡平均排队缩短 8.7 倍）。

![按租户隔离边界与作业规模选定 GPU 池化路线](assets/01-gpu-pooling-fragmentation/fig-09.svg)

## 第 6 章 · Runbook：GPU 池化配置、隔离校验与碎片治理检查清单

以下 12 条检查项用于值班排障与上线验收；自定义规模或卡型先运行 `python3 calc/01.py`（收口后亦可经 `python3 tools/arith.py` 调用）重算基线。

- [ ] **1. 计算整机 8 卡不可调度空卡率 $`F_8`$**：对比 `kubectl get nodes -l nvidia.com/gpu.count=8 -o json` 与 `kubectl get pods -A -o json` 算出每节点空卡 $`f_i`$ 与 $`F_8 = \sum (f_i \bmod 8) / \sum f_i`$。分配率 `< 75%` 但 $`F_8 > 40\%`$，或 8 卡作业 Pending 且总空卡 ≥ 16 张时，判定进入碎片拥堵，核查第 2–4 项。
- [ ] **2. 核查 `kube-scheduler` 装箱策略与 GPU 权重**：执行 `kubectl -n kube-system get cm -o yaml | grep -A 15 NodeResourcesFit`。若缺省运行 `LeastAllocated` 或 GPU 权重未高于 CPU/内存，切为 `MostAllocated` 并配 `nvidia.com/gpu: 10`、`cpu: 1`、`memory: 1`，灰度重启。
- [ ] **3. 排查 CPU/内存耗尽导致的 Stranded GPU**：对有空卡却排不进任务的节点执行 `kubectl describe node <node>`。若空 GPU ≥ 1 但剩余 CPU `< 16–20` 核或内存 `< 32 GiB`，标记为 CPU 搁浅，限制高 CPU/GPU 比预处理任务进入训练池并引入多维均衡/FGD 评分。
- [ ] **4. 校验大训整机池与零散共享池污点边界**：执行 `kubectl get nodes -L pool,nvidia.com/mig.config --show-labels`。大训专属池配 `NoSchedule` 污点仅放行 8 卡整机作业；1/2/4 卡与 MIG/MPS 共享任务统一收口至零散子池。
- [ ] **5. 审计 MIG 切分折损与 `MIG-INVALID` 状态**：在节点跑 `nvidia-smi mig -lgip` 与 `-lgi`，并执行 `kubectl get nodes -o custom-columns=NAME:.metadata.name,P:.metadata.labels.nvidia\.com/gpu\.product | grep INVALID`。发现 `MIG-INVALID` 核对 `single`/`mixed` 策略；若大面积使用 `3×2g.20gb`（双维搁浅 14.3% SM + 25.0% 显存）或 `4×1g.20gb`（搁浅 42.9% SM），评估改用 `3×2g+1×1g`、`2×3g.40gb` 或 `4g+3g`。
- [ ] **6. 安全执行 MIG 重切分**：修改 `nvidia.com/mig.config` 标签前先 `kubectl cordon <node>` 并排空全部 GPU Pod，确认 `nvidia-smi pmon -c 1` 无残留进程再打标；A100 或云主机核对 `WITH_REBOOT`，待 `nvidia.com/mig.config.state=success` 且 DCGM 恢复后再 `uncordon`。
- [ ] **7. 审计 MIG 驱动安全基线（CVE-2026-24197）**：执行 `kubectl get nodes -o custom-columns=NAME:.metadata.name,DRV:.metadata.labels.nvidia\.com/cuda\.driver-version\.full`。R595 `< 595.71.05`、R580 `< 580.159.03` 或 R535 `< 535.309.01` 的多租户 MIG 节点列入高优升级，并收敛容器特权与 NVML 写权限。
- [ ] **8. 核查 MPS 副本上限、显存封顶与线程缩放**：核对 Device Plugin ConfigMap 与 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`、`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`。跨安全域租户不共卡 MPS；同租户副本控在 `floor(1/u_single)` 至 `1.2/u_single`（通常 4–6 副本），不超过卡型压测上限与 60 上下文硬限。
- [ ] **9. 解锁卡死在 `FAULT` 态的 MPS 节点**：遇 `CUDA_ERROR_MPS_SERVER_NOT_READY` 时查 `/var/log/nvidia-mps/` 并跑 `echo get_server_list | nvidia-cuda-mps-control`。确认 `FAULT` 态后先 `cordon`，终止所有卡死未退的旧客户端进程待 Server 重建回 `ACTIVE`（或重启 `mps-control-daemon`），压测通过再放流量。
- [ ] **10. 灰度校验 `k8s-device-plugin` 动态切 MPS 变更**：涉及 GPU Operator `v26.3.0`（`v0.19.0`）时检查 `kubectl -n gpu-operator get pods -l app=nvidia-device-plugin-daemonset` 确认 `config-manager` 无 `CrashLoopBackOff`（规避 Issue #1726，升至含 PR #1822 的 `v0.20.0+`）；打标切换先单节点灰度。
- [ ] **11. 封堵 Time-Slicing 多副本误申请与越界混跑**：核对 GPU Operator Time-Slicing ConfigMap 开启 `failRequestsGreaterThanOne: true`；将带严格 P99 SLO 或跨租户隔离要求的在线服务迁出 Time-Slicing 节点，仅保留研发 Notebook 与测试任务。
- [ ] **12. 巡检 Kubernetes DRA 切片与声明健康度**：在 `v1.34+` 集群执行 `kubectl get resourceslices,deviceclasses,resourceclaims -A`，核对 `ResourceSlice` 属性容量与实机一致、无孤儿 `Pending` 声明；试用 `dra-driver-nvidia-gpu` 的 `DynamicMIG`（Alpha）时确认未混装旧版 Device Plugin 与 `nvidia-mig-manager`，并监控跨物理卡零散切片分布。

## 延伸阅读

- 📎 [AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额：Kueue、Volcano、抢占公平性与死锁规避](./02-gang-scheduling-quotas.md)：队列配额、借还机制与成组调度消除多卡死锁与饥饿。
- 📎 [AI-03｜算力池化与调度｜拓扑感知调度与异构集群：NVLink 域、Rail 对齐与多代 GPU 混跑](./03-topology-aware-placement.md)：单机 8 卡边界之外的跨机 NVLink/IB Rail 拓扑对齐与多代卡混跑。
- 📎 [AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md)：潮汐回收与训推混部进一步拉高有效算力占比。
- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：单推理实例内部 KV Cache 显存池与 HBM 带宽并发上限。
- 📎 [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md)：把碎片率与切分折损折算成单位 Token 现金成本。
- 📎 [SYS-18｜AI 系统｜AI 节点系统解剖：HGX/NVL72 机内拓扑、内核驱动、锁页内存风暴与统一内存](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)：单节点内部 PCIe、NVLink、NUMA 与内核驱动机制。
- 📎 [SYS-20｜AI 系统｜异构调度与万卡节点 SRE：DRA/MIG、DCGM 遥测、Xid/ECC 自愈、降频与静默损坏](https://zyaochen.github.io/sre-system/20-gpu-cluster-sre/)：节点侧设备插件、CDI/DRA 驱动底座与 Xid 94/95 自愈。
- 📎 [OBS-18｜AI 遥测与成本｜万卡硬件与通信遥测：DCGM SM 有效利用率、毫秒级功率/PFC 微突发高频采样与训练慢节点（Straggler）定位](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)：区分分配率与真实 `DCGM_FI_PROF_SM_ACTIVE` 的遥测口径。
- 📎 [FAC-18｜AI 设施｜GPU 机群硬件故障统计：公开训练报告中的中断来源、故障率与备机比例](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)：GPU 硬件失效率与 Xid/ECC 统计实证。

## 参考文献

[1] Qizhen Weng, Wencong Xiao, Yinghao Yu, Wei Wang, Cheng Wang, Jian He, Yong Li, Liping Zhang, Wei Lin, Yu Ding. MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters. USENIX NSDI '22 (2022) [https://www.usenix.org/conference/nsdi22/presentation/weng](https://www.usenix.org/conference/nsdi22/presentation/weng)

[2] Qizhen Weng, Lingyun Yang, Yinghao Yu, Wei Wang, Xiaochuan Tang, Guodong Yang, Liping Zhang. Beware of Fragmentation: Scheduling GPU-Sharing Workloads with Fragmentation Gradient Descent. USENIX ATC '23 (2023) [https://www.usenix.org/conference/atc23/presentation/weng](https://www.usenix.org/conference/atc23/presentation/weng)

[3] Alibaba Cluster Trace Program. Alibaba Cluster Trace GPU v2023 (FGD Simulator & Trace). GitHub (2023) [https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2023](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2023)

[4] Myeongjae Jeon, Shivaram Venkataraman, Amar Phanishayee, Junjie Qian, Wencong Xiao, Fan Yang. Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads. USENIX ATC '19 (2019) [https://www.usenix.org/conference/atc19/presentation/jeon](https://www.usenix.org/conference/atc19/presentation/jeon)

[5] Qinghao Hu, Zhisheng Ye, Zerui Wang, Guoteng Wang, Meng Zhang, Qiaoling Chen, Peng Sun, Dahua Lin, Xiaolin Wang, Yingwei Luo, Yonggang Wen, Tianwei Zhang. Characterization of Large Language Model Development in the Datacenter. USENIX NSDI '24 (2024) [https://www.usenix.org/conference/nsdi24/presentation/hu](https://www.usenix.org/conference/nsdi24/presentation/hu)

[6] NVIDIA. NVIDIA Multi-Instance GPU (MIG) User Guide: Concepts (2026) [https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)

[7] NVIDIA. NVIDIA Multi-Instance GPU (MIG) User Guide: Supported MIG Profiles (2026) [https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)

[8] NVIDIA. NVIDIA A100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/a100/](https://www.nvidia.com/en-us/data-center/a100/)

[9] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[10] NVIDIA. Multi-Process Service (MPS): When to Use MPS & Limits (2026) [https://docs.nvidia.com/deploy/mps/when-to-use-mps.html](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)

[11] NVIDIA. Multi-Process Service (MPS): Architecture (2026) [https://docs.nvidia.com/deploy/mps/architecture.html](https://docs.nvidia.com/deploy/mps/architecture.html)

[12] NVIDIA. Multi-Process Service (MPS): Environment Variables (2026) [https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)

[13] NVIDIA. GPU Operator Documentation: Time-Slicing GPUs in Kubernetes (2026) [https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)

[14] NVIDIA. GPU Operator Documentation: GPU Operator with MIG (2026) [https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)

[15] NVIDIA. NVIDIA Kubernetes Device Plugin README. GitHub (2026) [https://github.com/NVIDIA/k8s-device-plugin](https://github.com/NVIDIA/k8s-device-plugin)

[16] Kubernetes Authors. Dynamic Resource Allocation (DRA) — Kubernetes Documentation (2026) [https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/)

[17] Kubernetes DRA Team. Kubernetes v1.34: DRA has graduated to GA. Kubernetes Blog (2025) [https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/](https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/)

[18] Kubernetes Authors. Kubernetes v1.34: DRA Consumable Capacity. Kubernetes Blog (2025) [https://kubernetes.io/blog/2025/09/18/kubernetes-v1-34-dra-consumable-capacity/](https://kubernetes.io/blog/2025/09/18/kubernetes-v1-34-dra-consumable-capacity/)

[19] Kubernetes SIGs. Kubernetes DRA Driver for NVIDIA GPUs (dra-driver-nvidia-gpu). GitHub (2026) [https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu](https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu)

[20] Kubernetes Authors. Resource Bin Packing — Kubernetes Documentation (2026) [https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/](https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/)

[21] NVIDIA. Xid Errors Catalog (Xid 94 / Xid 95) (2026) [https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)

[22] MITRE / NVIDIA CNA. CVE-2026-24197: NVIDIA Display Driver for Linux MIG Partition Management Vulnerability (2026) [https://cveawg.mitre.org/api/cve/CVE-2026-24197](https://cveawg.mitre.org/api/cve/CVE-2026-24197)

[23] NVIDIA k8s-device-plugin Contributors. Issue #1726: Panic: index out of range [0] in config-manager when dynamically switching to MPS mode. GitHub (2026) [https://github.com/NVIDIA/k8s-device-plugin/issues/1726](https://github.com/NVIDIA/k8s-device-plugin/issues/1726)

[24] NVIDIA k8s-device-plugin Contributors. Issue #1118: MPS use error: Failed to allocate device vector A (all CUDA-capable devices are busy or unavailable). GitHub (2025) [https://github.com/NVIDIA/k8s-device-plugin/issues/1118](https://github.com/NVIDIA/k8s-device-plugin/issues/1118)

[25] NVIDIA. NVIDIA Multi-Instance GPU (MIG) User Guide: Getting Started with MIG (2026) [https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html)

---

[目录](./README.md) · 下一篇：[AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额：Kueue、Volcano、抢占公平性与死锁规避](./02-gang-scheduling-quotas.md)
