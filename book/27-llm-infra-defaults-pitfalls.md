# AI-27｜运维与治理｜默认配置陷阱与故障现场保护：MIG/MPS、Kueue 队列、RDMA 退化与遥测错配

> **一句话**：AI 基础设施最昂贵的长尾损耗，常源于「语法合法、上线全绿、却在拐点反向放大」的默认配置与两难运维抉择——把 MIG 细切、MPS 线程硬顶与虚构 `CUDA_MPS_ERROR_BACKOFF`、Kueue Cohort 无限借出加 `Never` 回收、FairSharing 跨 Flavor 抢占循环、`waitForPodsReady` 双向悬崖、GPUDirect RDMA 静默主机二跳、Xid 94/95 粗暴处置与 DCGM 采样错配收束进「现状边界 → 现场复算 → 覆写门禁 → 事后核对」四步框架后，1,024 卡集群 30 天硬件容错损耗可从 518.7 压至 93.2 GPU-h（-82.0%）、取证率由 12% 升至 98%；256×H100 复合默认雪崩推演单日失血从 34.1% 降至 3.2%（净省 1,898.7 GPU-h）。
>
> 🎯 **这篇文档解决什么问题**：GPU 平台上线反复踩中七类合法默认与二分陷阱。80 GiB 卡切 7 份 `1g.10gb` 折损 12.5% 显存、把 Decode ITL 放大 7.30× 且全系 MIG 禁跨卡 NVLink；换 MPS 设 `50%` 线程硬顶把突发 Prefill P99 推高 5.04× 仍不隔 HBM 带宽，还写进根本不存在的 `CUDA_MPS_ERROR_BACKOFF` 致单端 FAULT 全卡连坐；Kueue 留空 `lendingLimit` 加 `Never` 回收让高优 P95 等 41.9 min，多 Flavor FairSharing 未修 `#16666` 时 6 次/h 抢占把 Goodput 打到 20%，`waitForPodsReady` 5 m 白烧 59.8% 冷启而 30 m 坏机锁配额半小时；BIOS PCIe ACS `SrcValid+` 或缺 `nvidia-peermem` 令 400 Gb/s IB 静默主机二跳（14 天多烧 8,985.6 GPU-h），强设 `GDR_LEVEL=SYS` 多烧 14,515.2 GPU-h；Xid 94/95 盲重启洗掉取证现场或仅重启容器反复毒杀后续作业；DCGM `-c 30000` 配 5 s 抓取造 6× 重复样本，60 s 直接打破 TFU 30 秒计数窗。
>
> 使用方式：第 1 章拆 GPU 切分与共享三类二分陷阱；第 2 章拆 Kueue 借用回收、FairSharing 区域边界与 `waitForPodsReady` 悬崖；第 3 章拆 GPUDirect RDMA 静默二跳、Xid 94/95/63/64 分级与 90 s 幂等存证夹具；第 4 章拆 DCGM 采样错配、高密 MIG PodMapper 与跨层准入覆写表；第 5 章复盘 3 起厂商公告、1 起公开事件·审计报告与 256 卡复合示意推演；第 6 章提供 12 项 Runbook。公开资料核对于 2026 年 12 月，算例由 `python3 calc/27.py` 复算。

## 导读 · 先给结论

- **MIG 吃带宽与 NVLink，MPS 硬顶吃突发尾延迟且无错误退避**：80 GiB SXM 卡切 7 份 `1g.10gb` 折损 12.5% 显存，1/8 带宽把 Decode ITL 从 12.0 ms 拉至 87.6 ms（7.30×），且全系 MIG（含 `7g.80gb`）禁跨卡 NVLink P2P[[1]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)。MPS 设 50% 非功保硬顶把 10 RPS 突发 Prefill P99 从 302.0 ms 推至 1,521.8 ms（5.04×），25% 发散（$`\rho=1.235`$），且不隔 HBM 带宽（同卡 Decode 退化 +51.5%–58.0%）；NVIDIA 官方仅 8 个 `CUDA_MPS_*` 变量，无 `CUDA_MPS_ERROR_BACKOFF`[[4]](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)，单端致命异常会触发全卡 FAULT[[3]](https://docs.nvidia.com/deploy/mps/architecture.html)。
- **Kueue 默认借用饥饿高优，多 Flavor FairSharing 须锁 PR `#16738`**：128 卡（64+64）Cohort 中，留空 `lendingLimit` + `Never` 回收让高优 P95 等 41.9 m、SLA 跌至 79.1%（-208.3 h）；即时无迟滞日损 80.6 GPU-h；`75%` + `LowerPriority` 迟滞把高优 P95 锁在 4.0 m、SLA 98.8%、日损降至 15.1 GPU-h、有效利用率 94.7%。多 Flavor 层次 FairSharing 未修 `#16666` 时会陷抢占循环（4 次/h 剩 46.7%、6 次/h 剩 20.0% Goodput）[[8]](https://github.com/kubernetes-sigs/kueue/issues/16666)[[9]](https://github.com/kubernetes-sigs/kueue/pull/16738)。
- **`waitForPodsReady.timeout` 避开 5 m 风暴与 30 m 坏机锁死**：20,000 次蒙特卡洛复算 8 节点 64 卡 Gang 就绪 P50 5.18 m、P95 8.20 m、P99 10.26 m。旧 5 m 首次仅 44.3% 成、重排 2.26 次、浪费 59.8%（6.7 GPU-h）；PR `#15701` 新默认 30 m 坏机锁配额半小时[[11]](https://github.com/kubernetes-sigs/kueue/pull/15701)；推荐 `15m`（首次 100.0%、耗时 5.4 m）配 `recoveryTimeout: 5m` 与 `backoffLimitCount: 4`[[10]](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)。
- **GPUDirect RDMA 静默二跳与盲目自愈制造万卡级失血**：8 节点 64×H100 70B 训练中，PCIe ACS `SrcValid+` 或缺 `peermem` 使 400 Gb/s IB 跌至 175 Gb/s，步时 +41.8%（1,985 ms）、MFU 46.0%→32.4%、14 天多烧 8,985.6 GPU-h；强设 `GDR_LEVEL=SYS` 更至 +67.5%（+14,515.2 GPU-h）[[12]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。1,024 卡 30 天对账：盲重启损 518.7 GPU-h（取证 12%），仅重启容器损 504.7 GPU-h；90 s 幂等存证夹具压至 93.2 GPU-h（-82.0%，取证 98%、MTTR 22 m）[[16]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。
- **DCGM 同频采样须 `<= 30s`，Exporter 活性与业务驱逐硬解耦**：`c=30s/s=5s` 造 6.0× 重复样本；`60s` 破坏 TFU 30 秒硬件窗[[19]](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/)；推荐 `c=15s/s=15s`（10 s 脉冲捕获 66.7%），高密 MIG 升 v4.8.2+（PR `#626`）降 CPU[[21]](https://github.com/NVIDIA/dcgm-exporter/pull/626)，解耦 `#777`/`#702` 类进程崩溃。

本篇收束 [AI-24](./24-llm-infra-observability.md)–[AI-26](./26-llm-infra-classic-cases.md) 与池化/调度/容错前文（[AI-01](./01-gpu-pooling-fragmentation.md)、[AI-02](./02-gang-scheduling-quotas.md)、[AI-03](./03-topology-aware-placement.md)、[AI-05](./05-distributed-training-fault-tolerance.md)、[AI-09](./09-inference-queueing-kv-memory.md)），每类陷阱均按「现状边界 → 踩坑复算 → 覆写门禁 → 事后核对」四步展开。

![七类合法默认与二分陷阱横跨算力、调度、通信与遥测四层](assets/27-llm-infra-defaults-pitfalls/fig-01.svg)

| 章节 | 覆盖主题 | 核心复算值（`calc/27.py`） | 图示 |
|---|---|---|---|
| 第 1 章 | MIG 细切、MPS 50% 硬顶、虚构 `ERROR_BACKOFF` | 1g.10gb ITL 7.30×；MPS 50% P99 5.04×；仅 8 项合法变量 | 图 2、3 |
| 第 2 章 | Cohort 借用回收、FairSharing 区域与循环、`waitForPodsReady` | 高优 P95 41.9 m；6 次/h 剩 20% 吞吐；5 m 浪费 59.8% | 图 4、5 |
| 第 3 章 | RDMA 二跳、`GDR_LEVEL=SYS`、Xid 94/95/64 与 90 s 夹具 | ACS +8,985.6 h；SYS +14,515.2 h；夹具月损降 82% | 图 6、7 |
| 第 4 章 | DCGM `-c`/抓取错配、TFU 30 s 窗、PodMapper、准入总表 | 30s/5s 6× 重复；60 s 破 TFU 窗；九项准入覆写表 | 图 8 |
| 第 5 章 | 3 起厂商公告 + 1 起公开事件·审计报告 + 256 卡复合推演 | Xid/MIG、Kueue、DCGM、NCCL #1392；日省 1,898.7 GPU-h | 图 9 |
| 第 6 章 | 默认配置覆写、二分门限与保护现场 12 项 Runbook | 12 条带 CLI/PromQL/红线的可执行检查单 | 收口 |

## 第 1 章 · GPU 切分与共享的二分选项：MIG、MPS 线程硬顶与虚构 `CUDA_MPS_ERROR_BACKOFF`

单张 80 GiB H100/A100 跑轻量推理、Embedding 或多租户评测时，整卡独占常导致算力闲置，团队必须在 MIG 硬件切分与 MPS 软件共享间做二分选择。两者的默认参数和流行经验值隐藏着三处高发失血点：MIG 显存与带宽折损及 NVLink 截断、MPS 非功保线程硬顶的排队悬崖，以及写进 YAML 却被静默忽略的 `CUDA_MPS_ERROR_BACKOFF`。

### 1.1 二分陷阱一：MIG 细切 vs 整卡——显存折损、1/8 带宽放大与全系禁跨卡 NVLink

#### 现状与通用适用边界

NVIDIA GPU 默认关闭 MIG，单作业独占全部 SM、L2 缓存、HBM 通道与跨卡 NVLink。启用 MIG 后，硬件在 SM 阵列、L2、内存控制器与 Crossbar 上实施物理切分，形成互相隔离的 GPU Instance（GI）与 Compute Instance（CI）[[1]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)。MIG 适用于跨租户零信任隔离、故障域硬切分（单 GI 软件异常或 Contained ECC 不波及邻居）及中小尺寸确定性负载（Embedding、Rerank、小视觉编码器）。

但隔离的硬代价落在通信拓扑上。NVIDIA MIG 部署指南明确规定：不同物理 GPU 的 MIG 实例之间、以及 MIG 实例与非 MIG GPU 之间均不支持 P2P，跨 GI 的 CUDA IPC 亦不可用（R570 驱动仅支持同物理卡内 MIG P2P），且必须禁用 Multi-Node NVLink（`NCCL_MNNVL_ENABLE=0`）[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)。只要物理卡开着 MIG——哪怕划成全卡大小的 `7g.80gb`——它就退出跨卡 NVLink P2P 拓扑，TP≥2 多卡推理或分布式集合通信立刻丧失高速直连。

#### 踩坑现场与 `calc/27.py` 复算

常见踩坑有两类：一是把 80 GiB SXM 卡满切 7 份 `1g.10gb` 跑 7B INT4/FP8 对话，只核算了权重进 10 GiB，忽略自回归 Decode 对 HBM 带宽的强依赖（[AI-09](./09-inference-queueing-kv-memory.md)）；二是在 70B TP=4 推理池保持 MIG 开启并切 `7g.80gb` 做「统一管理」，无意阉割了跨卡 NVLink。按 `calc/27.py` §1A 对 80 GiB SXM 卡（7 计算切片、8×10 GiB HBM 切片；整卡基线 Decode ITL `12.0 ms`，含 `1.2 ms` 固定开销与 `10.8 ms` 带宽时间）复算：

![MIG 1g.10gb 把 Decode 延迟放大 7.30×，且全系禁用跨卡 NVLink](assets/27-llm-infra-defaults-pitfalls/fig-02.svg)

| MIG 规格（80 GiB SXM） | 单卡份数 | 单份算力 | 单份显存 | 总可用显存（折损） | 单份 HBM 带宽 | Decode ITL（相对整卡） | 跨卡 NVLink P2P |
|---|---:|---:|---:|---:|---:|---:|---|
| `1g.10gb` | 7 | 14.3% | 10 GiB | 70 GiB (-12.5%) | 12.5% (1/8) | `87.6 ms` (`7.30×`) | 禁用 |
| `2g.20gb` | 3 | 28.6% | 20 GiB | 60 GiB (-25.0%) | 25.0% (2/8) | `44.4 ms` (`3.70×`) | 禁用 |
| `3g.40gb` | 2 | 42.9% | 40 GiB | 80 GiB (`0.0%`) | 50.0% (4/8) | `22.8 ms` (`1.90×`) | 禁用 |
| `4g.40gb` | 1 | 57.1% | 40 GiB | 40 GiB (-50.0%) | 50.0% (4/8) | `22.8 ms` (`1.90×`) | 禁用 |
| `7g.80gb (MIG 开)` | 1 | 100.0% | 80 GiB | 80 GiB (`0.0%`) | 100.0% (8/8) | `12.0 ms` (`1.00×`) | 禁用 |
| `Full GPU (关 MIG)` | 1 | 100.0% | 80 GiB | 80 GiB (`0.0%`) | 100.0% (8/8) | `12.0 ms` (`1.00×`) | 全通 |

对账结果划清三条硬界：`1g.10gb` 永久白丢 12.5% 显存且把 ITL 拉至 `87.6 ms`（7.30×，约 11.4 tok/s），`2g.20gb` 丢 25.0% 显存且 ITL 达 `44.4 ms`（3.70×），孤立 `4g.40gb` 直接浪费 50.0% 显存；唯有 `3g.40gb` 兼顾拆卡、0% 显存折损与 `22.8 ms`（1.90×）可用 ITL；而 `7g.80gb` 白白交出跨卡 NVLink，在多卡池里毫无收益。

#### 稳态指引、覆写门禁与事后核对

- **流式推理 MIG 底线锁死 `3g.40gb`**：`1g.10gb`/`2g.20gb` 仅允许承载 Embedding、Rerank、分类或离线测试；需要 TP≥2、EP 或分布式训练的节点池在准入层硬校验 `MIG Mode: Disabled`，禁止用 `7g.80gb` 充当逻辑整卡。
- **事后回放与 Runbook 核对**：压测对照实测 ITL 与 §1A 倍率，并核查 `nvidia-smi topo -m` 跨卡互联状态；变更 MIG 必须先排空至零进程（[AI-25](./25-llm-infra-runbook.md)），详见第 6 章 Runbook #1。

---

### 1.2 二分陷阱二：MPS `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`——默认 100% 争抢 vs 50% 硬顶拖爆 P99

#### 现状与通用适用边界

CUDA MPS 让多进程经 MPS Server 共享 GPU 上下文与 SM，既保留跨卡 NVLink，又能动态填补计算空隙[[3]](https://docs.nvidia.com/deploy/mps/architecture.html)。其核心限额 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 默认 100%（Work-Conserving 功保模式：同伴空闲时单客户端可用满 SM）[[4]](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)。面对「100% 怕被邻居打爆」与「设 50% 平分」的二选题，常见误区是直接设 50% 对称切分，忽略了该旋钮在 Volta/Ampere/Hopper 上为非功保硬上限——即便同伴此刻空闲，客户端仍被锁在 50% SM；更关键的是，MPS 不隔离共享 L2 缓存与 HBM 显存带宽[[3]](https://docs.nvidia.com/deploy/mps/architecture.html)。

#### 踩坑现场与 `calc/27.py` 复算

以突发计算密集型 Prefill 为例：100% SM 均服务耗时 $`E[S_{100}] = 42.0\text{ ms}`$（$`\mu_{100} = 23.81\text{ req/s}`$），12% 固定发射开销 + 88% SM 占比，硬顶比例 $`p`$ 下 $`E[S(p)] = S_{100} / (0.12 + 0.88\,p)`$。在 $`\lambda = 10.0\text{ req/s}`$、$`c_v^2 = 1.5`$ 突发到达下，按 M/G/1 Pollaczek-Khinchine 均值等待 $`E[W] = \frac{\rho}{1-\rho}\cdot\frac{1+c_v^2}{2}\cdot E[S]`$ 与重尾 P99 近似，`calc/27.py` §1B 扫出 `25%..100%` 六档结果：

![MPS 线程硬顶设 50% 把突发 Prefill P99 拉高 5.04×](assets/27-llm-infra-defaults-pitfalls/fig-03.svg)

| `ACTIVE_THREAD_PERCENTAGE` | 有效服务 $`E[S]`$ | 负载 $`\rho`$ | 平均排队 $`E[W]`$ | 突发 Prefill P99（相对 100%） | 并发 Decode HBM 退化 |
|---:|---:|---:|---:|---:|---:|
| `25%` | `123.5 ms` | `1.235` | 发散 | `UNSTABLE` (队散) | `+51.5%` |
| `40%` | `89.0 ms` | `0.890` | `898.4 ms` | `4,406.0 ms` (`14.59×`) | `+52.8%` |
| `50%` | `75.0 ms` | `0.750` | `281.2 ms` | `1,521.8 ms` (`5.04×`) | `+53.6%` |
| `65%` | `60.7 ms` | `0.607` | `117.1 ms` | `722.8 ms` (`2.39×`) | `+55.0%` |
| `80%` | `51.0 ms` | `0.510` | `66.2 ms` | `459.0 ms` (`1.52×`) | `+56.3%` |
| `100%`（默认） | `42.0 ms` | `0.420` | `38.0 ms` | `302.0 ms` (`1.00×`) | `+58.0%` |

50% 硬顶仅把 $`E[S]`$ 放慢 1.79×，却因 $`\rho`$ 从 0.420 跳到 0.750 使 $`E[W]`$ 放大 7.4×、突发 P99 暴涨至 `1,521.8 ms`（`5.04×`）；40% 更是飙到 `4,406.0 ms`（`14.59×`），25% 直接发散。同时右侧一列证实，即便把 SM 压到 25%，只要同伴跑大带宽访存，同卡并发 Decode 仍退化 `+51.5%–58.0%`——SM 硬顶伤了突发尾延迟，却隔不住 HBM 带宽干扰。

#### 稳态指引、覆写门禁与事后核对

- **非对称超售配显存硬限**：同信任域 MPS 混部时，在线主力设 `ACTIVE_THREAD_PERCENTAGE` 为 `80%–100%`（80% 仅放大 1.52×）配 `CUDA_MPS_CLIENT_PRIORITY=0`，仅把离线背景进程压至 `30%–40%`，且全员强制写明 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` 防显存互挤[[4]](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)。
- **带宽敏感主力不混高带宽邻居**：有严格 ITL P99 承诺的在线 Decode 走整卡或 `3g.40gb` MIG；压测回放须叠满邻居 HBM 访存干扰并核验 Runbook #2。

---

### 1.3 二分陷阱三：虚构的 `CUDA_MPS_ERROR_BACKOFF` 与单端 FAULT 全卡连坐

#### 现状与真实故障边界

不少部署模板里流传着 `CUDA_MPS_ERROR_BACKOFF=5`（或 `1000`），寄望单客户端崩溃时 MPS 自动退避保住同卡其他副本。核验 NVIDIA 官方 MPS 环境变量附录[[4]](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)，全部合法 `CUDA_MPS_*` 变量只有 8 项：`CUDA_MPS_PIPE_DIRECTORY`、`CUDA_MPS_LOG_DIRECTORY`、`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`、`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`、`CUDA_MPS_DEVICE_MEM_LIMIT`、`CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING`、`CUDA_MPS_CLIENT_PRIORITY` 与 `CUDA_MPS_SM_PARTITION`。`CUDA_MPS_ERROR_BACKOFF` 根本不存在，Linux 进程静默透传且零告警，成为典型的「安慰剂配置」。

NVIDIA MPS 架构文档明示：在 Volta 及后续架构上，虽各客户端拥有独立 GPU 地址空间，但任一客户端触发致命 GPU 异常（如越界写 Xid 31 MMU Fault 或硬件未隔离错）时，该异常会广播给共享该卡的全部客户端且不指明肇事者，MPS Server 立即切入 `FAULT` 态并以 `CUDA_ERROR_MPS_SERVER_NOT_READY` 拒绝新连接，直到所有受影响客户端退出断开后 Server 才恢复 `ACTIVE`（pre-Volta 则直接关闭并重建 Server）[[3]](https://docs.nvidia.com/deploy/mps/architecture.html)。第 5.5 节 256 卡推演中，仅两次单端 FAULT 连坐叠加 50% 硬顶，24 小时便损耗 `312.0 GPU-h`。

#### 稳态指引、覆写门禁与事后核对

- **白名单静态拦截**：在 CI 与 Admission Webhook 对 `^CUDA_MPS_` 执行 8 项官方白名单校验，命中 `CUDA_MPS_ERROR_BACKOFF` 等未登记变量直接拒发。
- **按信任域定 MIG/MPS 边界，退避做在编排层**：跨租户、自定义 CUDA 算子与实验容器严禁与 P0 同卡走 MPS；MPS 守护进程配独立探针与日志 `FAULT` 检测，由节点代理按指数退避重启并熔断连续崩溃的违规 Deployment（核对 Runbook #2）。

```bash
# 扫描全集群非 NVIDIA 官方 8 项白名单的 CUDA_MPS_* 环境变量（拦截虚构 ERROR_BACKOFF）
kubectl get deploy,sts,ds -A -o json | jq -r '
  ["CUDA_MPS_PIPE_DIRECTORY","CUDA_MPS_LOG_DIRECTORY","CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
   "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT","CUDA_MPS_DEVICE_MEM_LIMIT",
   "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING",
   "CUDA_MPS_CLIENT_PRIORITY","CUDA_MPS_SM_PARTITION"] as $allow
  | .items[] | .metadata as $m
  | (.spec.template.spec.containers[]? | .env[]? | select(.name | startswith("CUDA_MPS_"))
  | select(.name as $n | ($allow | index($n)) | not)
  | "\($m.namespace)/\($m.name) INVALID_MPS_ENV=\(.name)=\(.value // "")")'
```

## 第 2 章 · 队列调度、借用回收与 Gang 超时的二分陷阱：Kueue Cohort、FairSharing 与 `waitForPodsReady`

GPU 入池后，多团队配额调度多交由 Kueue 管理（[AI-02](./02-gang-scheduling-quotas.md)）。Kueue 为了小集群开箱即用，在 Cohort 借用回收、FairSharing 层次公平共享与 `waitForPodsReady` 超时三处留下的默认值，在百卡级潮汐生产池中极易触发高优饥饿、抢占震荡与冷启风暴。

### 2.1 二分陷阱四：Kueue Cohort `lendingLimit` 留空 + `reclaimWithinCohort: Never`

#### 现状与通用适用边界

同属一个 `Cohort` 的多个 `ClusterQueue` 可互相借用空闲 `nominalQuota`[[5]](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)。默认状态下两个字段叠加形成单边偏向：`lendingLimit` 留空（`nil`）意味着允许将 100% 空闲名义配额全部借出[[5]](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)；`preemption.reclaimWithinCohort` 默认为 `Never`，意味着配额所有者作业到来时不得抢占借走卡的低优在运作业，只能干等自然结束[[6]](https://kueue.sigs.k8s.io/docs/concepts/preemption/)。这只适合全员几分钟短作业且无 SLA 分级的测试池；一旦落入「高优潮汐队列（Queue A）+ 持续积压离线批处理（Queue B）」生产池，必然酿成高优饥饿。

#### 踩坑现场与 `calc/27.py` 复算

按 `calc/27.py` §2A 建模 128 卡双队列 Cohort（Queue A、Queue B 各 64 卡名义配额；Queue A 60% 时间/日均 8 次潮汐波峰用满 64 卡，40% 低谷仅用 8 卡释放 56 卡空闲；Queue B 常态积压、均值 45 min、单次抢占损失 6 min）：

![Kueue 默认借用加 Never 回收把高优 P95 拖至 41.9 分钟](assets/27-llm-infra-defaults-pitfalls/fig-04.svg)

| 借用与回收策略 | 可借出空卡 | Queue A P95 等待 | Queue A SLA 达标（阻塞） | 日抢占损耗 | 集群有效利用率 |
|---|---:|---:|---:|---:|---:|
| `lendingLimit=0`（硬隔离禁借） | 0 卡 | `0.0 min` | `100.0%` (-0.0 h) | `0.0 GPU-h` | `82.5%` |
| 默认：`lending` 不限 + `Never` 回收 | 56 卡 | `41.9 min` | `79.1%` (-208.3 h) | `0.0 GPU-h` | `100.0%`（假繁荣） |
| `lending=50%` + `Never` 回收 | 28 卡 | `29.6 min` | `94.8%` (-52.1 h) | `0.0 GPU-h` | `91.2%` |
| `lending` 不限 + `LowerPriority` 即时 | 56 卡 | `3.2 min` | `98.7%` (-13.4 h) | `80.6 GPU-h` | `96.9%` |
| 推荐：`lending=75%` + `LowerPriority` + 迟滞 | 42 卡 | `4.0 min` | `98.8%` (-12.1 h) | `15.1 GPU-h` | `94.7%` |

默认策略看似跑出 `100.0%` 利用率与零抢占，实则是用 Queue A 每天 `208.3 GPU-h` 排队阻塞和 `41.9 min` P95 换来的假繁荣；硬隔离禁借又白丢 17.5% 利用率（82.5%）；全量借出加无迟滞即时回收在峰谷边缘抖动（1.8× 事件）每天白烧 `80.6 GPU-h` 回滚税；而按空闲 56 卡的 75% 设绝对值 `lendingLimit: 42`（留 14 卡本地吸收毛刺，该字段为 Quantity 而非百分比）配 `LowerPriority` 迟滞把高优 P95 稳在 `4.0 min`、SLA 达 `98.8%`、日抢占损耗砍掉 81% 至 `15.1 GPU-h`，集群有效利用率达 `94.7%`（较硬隔离 +12.2 pp）。

#### 稳态指引、覆写门禁与事后核对

- **高优队列强制显式双配**：GitOps/OPA 门禁禁止加入 Cohort 的高优 `ClusterQueue` 留空 `lendingLimit` 或保留 `Never`，推荐按空闲峰谷差 `70%–80%` 设 `lendingLimit` 并启用 `reclaimWithinCohort: LowerPriority` + `withinClusterQueue: LowerPriority`；低优借用作业须绑定低 `WorkloadPriorityClass` 且支持检查点重入。
- **事后回放与 Runbook 核对**：每周对账 `kueue_admitted_workloads_total`、`kueue_evicted_workloads_total{reason="Preempted"}` 与高优 P95 等待，超 10 min 按 Runbook #3 审计。

---

### 2.2 FairSharing 借还区域讨论与跨 Flavor 抢占死循环（Kueue `#16666`）

#### 哪些区域宜开 FairSharing，哪些区域严禁无界混借

当多部门组成树状层次 Cohort 时，FIFO 会让先到者长期占尽闲卡，Kueue FairSharing 依据主导资源份额（DRS）优先准入低借用方、优先抢占高借用方[[7]](https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/)。是否开启借用与 FairSharing 必须按集群区域硬切边界：

| 集群区域类型 | 借用与 FairSharing 策略 | 边界条件与原因 |
|---|---|---|
| 同质算力批量训练/评测池（单 SKU + 检查点） | 推荐开启（单 Flavor + 显式 `weight`） | 同型卡按 DRS 公平分摊闲置算力，检查点把抢占税控在 5% 内 |
| 潮汐训推混部池（夜推借给离线训练） | 单向借出、禁反向借用 | 推理队列 `borrowingLimit: 0` + 显式 `lendingLimit`；训练只借不占底线 |
| 在线 P0 推理独占池 / 异构多 Flavor 层次树 | 默认禁跨 Flavor 混借 | 在线推理不耐 DRS 频发驱逐；异构多 Flavor 未修 `#16666` 触发抢占循环 |
| 跨机房 / 跨 IB Fabric 隔离池 | 严禁合入同一 Cohort | 逻辑共享配额但物理不可跨区通信，导致假空卡与拓扑劣化 |

#### 踩坑现场：DRS 与准入锦标赛分歧（Kueue `#16666`）

2026 年 10 月 5 日公开的 Kueue Issue `#16666` 披露：在启用 FairSharing、层次化 Cohort 且包含多个 ResourceFlavor（如 `gpu-x`、`gpu-y`）时，调度器会陷入无限「抢占 → 重准入」死循环[[8]](https://github.com/kubernetes-sigs/kueue/issues/16666)。根因是抢占与准入两阶段排序口径不一致：抢占侧按跨 Flavor 聚合 DRS 挑选被害者，即便某队列在当前争抢的 `gpu-x` 上根本没借卡，只要它在 `gpu-y` 上借用够多就会被选中并踢掉 `gpu-x` 作业；但被踢作业回到准入锦标赛时只比较当前 `gpu-x` 份额，反而胜出把刚抢占进来的新作业踢回队列。

按单次驱逐与检查点重启消耗 8 分钟计算，`calc/27.py` §2B 给出 Goodput 塌缩表：

| 抢占循环频率（次/小时） | 每小时损失时长 | 剩余有效 Goodput | 线上表现 |
|---:|---:|---:|---|
| `0.0` | `0.0 min/h` | `100.0%` | 稳态满速推进 |
| `0.5` | `4.0 min/h` | `93.3%` | 正常潮汐回收可接受 |
| `1.0` | `8.0 min/h` | `86.7%` | 吞吐可感知下滑 |
| `2.0` | `16.0 min/h` | `73.3%` | 检查点存储带宽承压 |
| `4.0` | `32.0 min/h` | `46.7%` | Goodput 腰斩 |
| `6.0` | `48.0 min/h` | `20.0%` | 集群沦为重启空转 |
| `10.0`（≥7.5） | `60.0 min/h` | `0.0%` | 彻底活锁，零产出 |

#### 稳态指引、覆写门禁与事后核对

- **多 Flavor FairSharing 强制卡 PR `#16738`**：Kueue 已于 2026 年 10 月 9 日合入 PR `#16738`，在挑选抢占目标前剪枝「未在当前争抢 Flavor 超借的队列」[[9]](https://github.com/kubernetes-sigs/kueue/pull/16738)。未升级至含该修复的版本前，一律按 SKU 拆独立根 Cohort。
- **配置抢占频次熔断**：对 `sum by (cluster_queue)(rate(kueue_evicted_workloads_total{reason="Preempted"}[30m])) * 3600 > 2` 设高优告警，超线即暂停跨队抢占（详见 Runbook #4）。

---

### 2.3 二分陷阱五：Kueue `waitForPodsReady.timeout` 与 `requeuingStrategy` 双向悬崖

#### 现状与通用适用边界

`waitForPodsReady` 用于防 Gang 作业部分 Pod 卡住时其余 GPU 长期空烧：准入后若超过 `timeout` 未全员 `PodsReady`，Kueue 整批驱逐并按 `requeuingStrategy` 指数退避（默认 `backoffBaseSeconds: 60`、`backoffMaxSeconds: 3600`、`backoffLimitCount` 留空即无限重试）[[10]](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)。Kueue 旧版 Helm/配置示例默认 `timeout: 5m`、`recoveryTimeout: 3m`；2026 年 9 月 17 日 PR `#15672`/`#15701` 将示例默认统一上调为 `timeout: 30m`、`recoveryTimeout: 5m`[[11]](https://github.com/kubernetes-sigs/kueue/pull/15701)。运维面对的是两端皆崖的二分选择：5 分钟对多机大模型冷启太短，30 分钟对坏机/坏镜像锁配额太长。

#### 踩坑现场与 `calc/27.py` 复算

8 节点 64 卡 Gang 就绪时间为极大值 $`T_{\text{gang}} = \max_{1 \le i \le 8} T_i`$。即便单机中位仅 `2.9 min`（对数正态 $`\sigma=0.42`$），`calc/27.py` §3 20,000 次蒙特卡洛复算得整群就绪均值 `5.44 min`、P50 `5.18 min`、P90 `7.36 min`、P95 `8.20 min`、P99 `10.26 min`。扫过 7 档超时：

![8 节点 Gang 就绪 P99 达 10.26 分钟，5 分钟超时白烧 59.8%](assets/27-llm-infra-defaults-pitfalls/fig-05.svg)

| `waitForPodsReady.timeout` | 首次就绪成功率 | 期望尝试次数 | 冷启浪费 GPU-h（占比） | 端到端就绪耗时 | 风险画像 |
|---:|---:|---:|---:|---:|---|
| `3.0 min` | `0.7%` | `150.38` | `478.0 GPU-h` (`99.4%`) | `1,486.3 min` | 灾难性驱逐风暴 |
| `5.0 min`（旧示例默认） | `44.3%` | `2.26` | `6.7 GPU-h` (`59.8%`) | `17.2 min` | 过半健康作业在最后 1 分钟被误杀 |
| `7.0 min` | `86.6%` | `1.15` | `1.2 GPU-h` (`17.8%`) | `6.3 min` | 镜像尾延迟仍致 13.4% 误驱逐 |
| `10.0 min` | `98.8%` | `1.01` | `0.1 GPU-h` (`2.3%`) | `5.5 min` | 紧贴 P99，缺抖动余量 |
| `15.0 min`（生产甜蜜点） | `100.0%` | `1.00` | `0.0 GPU-h` (`0.1%`) | `5.4 min` | 覆盖 P99 + 1.5× 抖动，坏机损控 15 m |
| `20.0 min` | `100.0%` | `1.00` | `0.0 GPU-h` (`0.0%`) | `5.4 min` | 仅限 64+ 节点超大池 |
| `30.0 min`（新默认） | `100.0%` | `1.00` | `0.0 GPU-h` (`0.0%`) | `5.4 min` | 坏机/错镜像白锁 64 卡配额半小时 |

旧 5 分钟恰好压在 P50（5.18 min）之下，55.7% 正常作业刚拉完镜像就被整批重排，浪费 59.8% 冷启算力；新 30 分钟配默认无限重试则在坏节点场景持续锁死配额。

#### 稳态指引、覆写门禁与事后核对

- **按 `1.5 × P99` 定制超时并封顶重试**：8–16 节点常规池显式设 `timeout: 15m`、`recoveryTimeout: 5m`、`blockAdmission: false`、`timestamp: Eviction`、`backoffBaseSeconds: 60`、`backoffMaxSeconds: 1800`、`backoffLimitCount: 4`（连败 4 次自动 `Deactivate` 转排查）；冷启过慢优先治镜像预热与 P2P/NVMe 加载（[AI-12](./12-model-weight-distribution-scaling.md)），详见 Runbook #5。

```yaml
# Kueue v1beta2 controller_manager_config.yaml 推荐片段（v1beta2 默认启用，无 enable 字段；旧 v1beta1 才需 enable: true）
waitForPodsReady:
  timeout: 15m
  recoveryTimeout: 5m
  blockAdmission: false
  requeuingStrategy:
    timestamp: Eviction
    backoffLimitCount: 4
    backoffBaseSeconds: 60
    backoffMaxSeconds: 1800
```

## 第 3 章 · 跨机通信与硬件容错的二分陷阱：GPUDirect RDMA 静默二跳、Xid 94/95 与保护现场

作业落地节点后，两类「进程没崩、状态全绿」的底层机制最容易制造万卡级失血：跨机 GPUDirect RDMA 静默回退到宿主内存中转，以及 GPU 报 Xid 94/95/64 时盲目自愈毁现场与只重启容器漏 Reset 的两难。

### 3.1 二分陷阱六：GPUDirect RDMA 静默主机二跳（PCIe ACS / 缺 `peermem` / `GDR_LEVEL=SYS`）

#### 现状与通用适用边界

8×H100 + 8×400 Gb/s IB/RoCE 节点靠 GPUDirect RDMA（DMA-BUF 或 `nvidia-peermem`）让 NIC 直连 GPU HBM[[14]](https://docs.nvidia.com/cuda/gpudirect-rdma/)。NCCL 默认「保活优先」：遇 BIOS 遗留 PCIe ACS `SrcValid+` 强制将 P2P 绕回 CPU Root Complex，或内核漏载 `nvidia-peermem` 且未走通 DMA-BUF 时，作业不报错退出，只在日志打印 `GPU Direct RDMA Disabled` 并静默退回宿主内存二跳[[13]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)[[15]](https://github.com/NVIDIA/nccl/issues/1392)。

对称的误区是盲抄过时环境变量：NVIDIA NCCL 手册指出，留空 `NCCL_NET_GDR_LEVEL` 时 NCCL 按物理拓扑自动择优，强配 `SYS` 会逼迫跨 NUMA 流量挤爆 CPU 根复合体；`NCCL_NET_GDR_READ=1` 在部分 PCIe 拓扑上反而劣化读路径[[12]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。同时，`NCCL_IB_HCA` 默认做前缀匹配，`mlx5_1` 会把 `mlx5_10`、`mlx5_11`（异交换机或管理网口）一并拉入通信，必须加 `=` 精确前缀才安全[[12]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)[[15]](https://github.com/NVIDIA/nccl/issues/1392)。

#### 踩坑现场与 `calc/27.py` 复算

以 8 节点 64×H100（机内 TP=8 NVLink、机间 DP=8 8×400 Gb/s IB）训练 70B BF16（梯度 140 GB 切分后每卡 17.5 GB，Ring AllReduce 单 NIC 线速流量 $`2 \times \frac{7}{8} \times 17.5 = 30.625\text{ GB/step}`$，计算步时 `1,400 ms`，反向重叠隐藏 `60%` = `840 ms`）为例，`calc/27.py` §4 复算 14 天训练（基线 `21,504 GPU-h`、健康 MFU `46.0%`）的额外算力税：

![ACS 与缺 peermem 静默主机二跳，14 天多烧 8,986 GPU-h](assets/27-llm-infra-defaults-pitfalls/fig-06.svg)

| 跨机通信路径场景 | 单 NIC 带宽 | 原始通信 | 外露通信 | 单步总耗时（膨胀） | 有效 MFU | 14 天多烧算力税 |
|---|---:|---:|---:|---:|---:|---:|
| 健康 GDR（DMA-BUF/`peermem`，ACS 关） | `380.0 Gb/s` | `644.7 ms` | `0.0 ms` | `1,400.0 ms` (`+0.0%`) | `46.0%` | `0.0 GPU-h` |
| PCIe 平台误开 `GDR_READ=1`（轻度退化） | `315.0 Gb/s` | `789.8 ms` | `0.0 ms` | `1,400.0 ms` (`+0.0%`) | `46.0%` | `0.0 GPU-h`（贴 840 ms 崖边） |
| ACS `SrcValid+` / 缺 `peermem`（静默二跳） | `175.0 Gb/s` | `1,425.0 ms` | `585.0 ms` | `1,985.0 ms` (`+41.8%`) | `32.4%` | `+8,985.6 GPU-h` |
| 跨 NUMA 强设 `GDR_LEVEL=SYS`（RC 拥塞） | `140.0 Gb/s` | `1,785.0 ms` | `945.0 ms` | `2,345.0 ms` (`+67.5%`) | `27.5%` | `+14,515.2 GPU-h` |

840 ms 重叠窗造出了欺骗性悬崖：轻度退化（789.8 ms）暂不露头，一旦新机 BIOS 留着 ACS `SrcValid+` 或漏装 `peermem`，带宽跌至 175 Gb/s、通信外露 585.0 ms，整群步时拉长 `41.8%`、MFU 跌至 `32.4%`，14 天无声多烧 `8,985.6 GPU-h`；误配 `GDR_LEVEL=SYS` 更把步时推到 `2,345.0 ms`（`+67.5%`），多烧 `14,515.2 GPU-h`。

#### 稳态指引、覆写门禁与事后核对

- **入池三联硬检**：新上架或换 BIOS/内核节点须过 ① `lspci -vvv` 全桥 `ACSCtl: SrcValid-`，② `nvidia_peermem` 或 DMA-BUF 通路验通，③ 双机 `all_reduce_perf` 实测带宽达标且 `NCCL_DEBUG=INFO` 含 `GDRDMA`、不含 `Disabled`，未过即打污点拒接。
- **精简 NCCL 环境变量**：移除照抄的 `NCCL_NET_GDR_LEVEL=SYS` 与 `NCCL_NET_GDR_READ=1`；限定网卡时一律加 `=` 精确前缀（`NCCL_IB_HCA==mlx5_0,...`），日志按 `nccl-debug-%h-%p.log` 分进程隔离；详见 Runbook #6。

---

### 3.2 Xid 94（Contained）与 Xid 95（Uncontained）及 Xid 63/64 的 ECC 边界

从 A100 起，NVIDIA 引入硬件错误隔离（Error Containment）与动态行重映射（Row Remapping）[[17]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html)。核对 NVIDIA 官方 Xid 目录[[16]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)与健康校验规范[[24]](https://docs.nvidia.com/health-validation/v0.4/reference/checks/xid)，五类核心 Xid 必须分层响应，不可混为一谈：

| Xid 编号 | 官方符号名 | 隔离语义 | 官方即时动作 | 后续动作 | 误判典型后果 |
|---|---|---|---|---|---|
| Xid 94 | `ROBUST_CHANNEL_CONTAINED_ERROR` | 错误严格限于单受损应用通道，同机余 7 卡健康 | `RESTART_APP` | `IGNORE`（伴 Xid 63 则检查点边界 Reset） | 整机重启无辜打断 64 卡训练 |
| Xid 95 | `ROBUST_CHANNEL_UNCONTAINED_ERROR` | 错误越界或落共享路径，全卡上下文已污染 | `RESET_GPU` | `IGNORE`（Reset 后过 `dcgmi diag` 复池） | 仅重启 Pod 漏 Reset，毒杀后续 4 个 Gang |
| Xid 63 | `INFOROM_DRAM_RETIREMENT_EVENT` | 硬件登记待重映射行，待下次 Reset 生效 | `RESET_GPU_DEFERRED` | `RESET_GPU_DEFERRED` | 长期忽视拖成 Xid 64 |
| Xid 64 | `INFOROM_DRAM_RETIREMENT_FAILURE` | 备用行耗尽或重映射失败（`DCGM_FI_DEV_ROW_REMAP_FAILED==1`） | `RESET_GPU` 后禁回池 | `CONTACT_SUPPORT`（带证送 RMA） | 盲重启洗日志，坏卡回流复发 3–5 次 |
| Xid 154 | `GPU_RECOVERY_ACTION_CHANGED` | 伴随其他 Xid 的统一恢复指令汇总 | 覆盖单条旧规则执行 | 留存原始伴随 Xid 审计 | 忽略 Xid 154 导致处置降级 |

---

### 3.3 保护现场与自动自愈的二分对立：90 秒幂等存证隔离夹具

#### 踩坑现场与 `calc/27.py` §5 1,024 卡 30 天对账

自愈平台常走两个极端：要么「盲目整机自愈重启」——见 Xid 94/95/64 甚至 `dcgm-exporter up==0` 就立刻 `drain --force` + BMC 硬重启，瞬间清空易失 `dmesg`、Flight Recorder 与 InfoROM 证据，令 Xid 64 坏卡因无证无法 RMA 而回流复发 3 次，同时误杀 Xid 94 同机 7 张健康卡与健康 Exporter 节点；要么「仅重启容器」——避开误杀却放任 Xid 95/64 污染卡反复毒杀 4–5 个 64 卡 Gang。

按 `calc/27.py` §5 在 1,024 卡集群（月容量 `737,280 GPU-h`；月均 18 次 Xid 94、4 次 Xid 95、2 次 Xid 64 RMA、6 次 Exporter 进程异常；64 卡检查点损 12 m、整机重启 14 m、GPU Reset 3.5 m、抢救存证 90 s = 1.5 m）复算：

![幂等存证隔离夹具用 90 秒换 98% 取证率，月损压降 82%](assets/27-llm-infra-defaults-pitfalls/fig-07.svg)

| 硬件容错与存证策略 | 30 天总损 GPU-h | Xid 94 | Xid 95 | Xid 64 | Exporter 误杀 | ETTR 损失 | 取证率 | 根因 MTTR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 盲目整机自愈重启（无存证） | `518.7 GPU-h` | `264.0` | `58.7` | `108.0` (3×) | `88.0` | `0.070%` | `12%` | `185 min` |
| 仅重启容器（漏重置 Xid 95/64） | `504.7 GPU-h` | `1.2` | `290.1` (4×) | `213.3` (5×) | `0.0` | `0.068%` | `35%` | `140 min` |
| 幂等存证隔离夹具（90s+分级） | `93.2 GPU-h` | `9.6` | `53.9` | `29.7` (0 复发) | `0.0` | `0.013%` | `98%` | `22 min` |

花 90 秒限时存证再分级处置，将月损耗压降 `82.0%`（518.7 → `93.2 GPU-h`，ETTR 损失 `0.013%`），取证率从 `12%` 跃升至 `98%`，根因 MTTR 由 `185 min` 缩至 `22 min`（-88.1%）：Xid 94 误杀降 96.4%（264.0 → 9.6），Xid 64 首次带证锁死 RMA 阻断 3× 回流（108.0 → 29.7），Exporter 误杀清零（88.0 → 0.0）。

#### 稳态指引：幂等存证隔离夹具三段规范

1. **事件哈希幂等锁与止入污点**：以 `sha256(node + gpu_uuid + xid_code + floor(ts/300))` 写入节点 Annotation/Lease，防 NPD、DCGM Alert 与作业心跳多路并发抢跑；首获锁即打 `ai.sre/forensic-quarantine=true:NoSchedule` 止入。
2. **90 秒硬熔断存证四件套**：所有命令套 `timeout -k`，回传独立取证桶 `s3://gpu-forensics/<node>/<event_id>/` 后即释放：① `dmesg -T` / `journalctl -k`（10 s）；② `nvidia-smi -q` 与 ECC/Row Remap CSV（15 s）；③ `nvidia-bug-report.sh --safe-mode`（45 s，避开读死卡寄存器进内核 D 态挂死）；④ Flight Recorder dump 与容器尾日志。
3. **分级闭环与事后核对**：有 Xid 154 先遵 Xid 154[[24]](https://docs.nvidia.com/health-validation/v0.4/reference/checks/xid)；纯 Xid 94 仅单启并在检查点窗口延迟 Reset；Xid 95 排空 `nvidia-smi --gpu-reset` 并过 `dcgmi diag -r 2` 再摘污点；Xid 64 永久留污点携证据链提 RMA。每季在隔离机演练 `nvidia-smi` 挂起注入验 90 s 熔断（Runbook #7–#8）。

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
# 幂等 90 秒 GPU 故障存证四件套（外层须配事件哈希锁与对象存储回传）
NODE="${1:?node name required}"
EVENT_ID="${2:?event id required}"
OUT_DIR="/var/lib/gpu-forensics/${NODE}/${EVENT_ID}"
mkdir -p "${OUT_DIR}"

timeout -k 3 10 dmesg -T > "${OUT_DIR}/dmesg.txt" 2>&1 || true
timeout -k 3 10 journalctl -k --since "-15 min" --no-pager > "${OUT_DIR}/kernel.log" 2>&1 || true
timeout -k 3 15 nvidia-smi -q > "${OUT_DIR}/nvidia-smi-q.txt" 2>&1 || true
timeout -k 3 10 nvidia-smi --query-gpu=index,uuid,pci.bus_id,ecc.errors.uncorrected.volatile.total,remapped_rows.pending,remapped_rows.failure --format=csv > "${OUT_DIR}/ecc-remap.csv" 2>&1 || true
timeout -k 5 45 nvidia-bug-report.sh --safe-mode --output-file "${OUT_DIR}/nvidia-bug-report.log" >/dev/null 2>&1 || true

ls -lh "${OUT_DIR}" > "${OUT_DIR}/manifest.txt"
echo "captured_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${OUT_DIR}/DONE"
```

## 第 4 章 · 遥测采样周期的二分陷阱：DCGM Exporter `collect_interval`、抓取错配与 TFU 30 秒硬窗

第 3 章分级处置依赖准确区分硬件故障、性能退化与遥测失联。DCGM Exporter 的采样周期默认与 Pod 映射方式隐藏着直接影响算力效率对账与控制面稳定的三处陷阱（联动 [AI-24](./24-llm-infra-observability.md)）。

### 4.1 二分陷阱七：DCGM `-c` 与 Prometheus `scrape_interval` 错配及 TFU 30 秒窗

#### 现状与 TFU 30 秒硬约束

DCGM Exporter 的内部采集周期 `-c` / `--collect-interval` 默认为 `30000` ms（30 秒）[[18]](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)，独立于 Prometheus `ServiceMonitor` 的 `scrape_interval`。2026 年 12 月 4 日 NVIDIA 发布 Tensor Flop Utilization（TFU，配套论文 `arXiv:2605.20799`，在 6,144 卡 GB200 预训练上与 MFU 误差 `<= 1 pp`、相关性 `r = 0.98`）[[19]](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/)[[20]](https://arxiv.org/abs/2605.20799)：

$$\text{TFU} = \text{TPA} \times \min\!\left(1,\; \frac{f_{\text{SM}}}{f_{\text{SM,ref}}}\right)$$

其中 $`\text{TPA}`$ 为 Tensor Core 活动度（DCGM Exporter 4.9.0 前为 `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`，4.9.0+/4.10 改名并与 Hz 单位变更联动，见 [AI-24](./24-llm-infra-observability.md)）。NVIDIA 明确警示：DCGM Tensor Core 活动度硬件计数器最长按 30 秒窗口求平均，因此 `-c` 与 `scrape_interval` 必须同时 `<= 30s`；设到 60 秒会退化为子窗口均值的二次采样，直接破坏 TFU 物理有效性[[19]](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/)。

#### 踩坑现场与 `calc/27.py` §6 复算

`calc/27.py` §6 对五档组合在 10 秒硬件脉冲下核算捕获率、平均检出延迟（$`t_c/2 + t_s/2`$）、重复样本因子（$`\max(1, t_c/t_s)`$）、相对 30 s 的 TSDB 写入倍率、SM Profiling 扰动与 TFU 窗有效性：

![DCGM 采集与抓取错配造出 6× 重复样本，60 秒直接破 TFU 窗](assets/27-llm-infra-defaults-pitfalls/fig-08.svg)

| 采集 / 抓取组合 | 10s 脉冲捕获 | 平均检出延迟 | 重复样本因子 | TSDB 写入倍率 | SM 扰动 | TFU 30s 窗有效 |
|---|---:|---:|---:|---:|---:|---|
| 激进高频（`c=1s, s=1s`，全 PROF） | `100.0%` | `1.0 s` | `1.0×` | `30.0×` | `1.40%` | 有效（代价过高） |
| 错配空转（`c=30s, s=5s`） | `33.3%` | `17.5 s` | `6.0×` | `6.0×` | `0.03%` | 有效（6× 白烧） |
| 推荐对齐（`c=15s, s=15s`，精简 PROF） | `66.7%` | `15.0 s` | `1.0×` | `2.0×` | `0.03%` | 有效（最佳平衡） |
| 默认对齐（`c=30s, s=30s`） | `33.3%` | `30.0 s` | `1.0×` | `1.0×` | `0.03%` | 有效（离线节能档） |
| 过长失明（`c=60s, s=60s`） | `16.7%` | `60.0 s` | `1.0×` | `0.5×` | `0.03%` | 无效（破 30s 窗） |

错配 `c=30s, s=5s` 以 6 倍 TSDB 写入代价反复落盘相同缓存值，10 s 脉冲捕获仍停在 `33.3%`；1 s 全 PROF 不仅将 TSDB 推至 `30.0×`，更带来 `1.40%` SM 计数扰动；60 s 直接打破 TFU 30 s 窗。`c=15s, s=15s` 配精简核心 PROF 字段将捕获率翻倍至 `66.7%`、零重复样本、SM 扰动仅 `0.03%`，是生产默认最佳对齐点。

---

### 4.2 高密度 MIG 宿主 CPU 陷阱与 Exporter 活性解耦

- **高密度 MIG PodMapper 同步 API 风暴（PR `#626`）**：8×A100/H100 切 56 份 MIG 并开 `-k` Pod 映射时，旧版 `PodMapper` 每次抓取都对节点上每个 Pod 顺序发起同步 `CoreV1().Pods(...).Get(...)` 调用且局部 `metadataCache` 随抓取消毁，单机吃满 10+ 核 CPU 并冲击 API Server[[21]](https://github.com/NVIDIA/dcgm-exporter/pull/626)。NVIDIA 于 2026 年 2 月合入 PR `#626`（随 `v4.5.3-4.8.2` 发布）改用 `SharedInformer` 持久缓存，把宿主 CPU 压回 2–3 核[[21]](https://github.com/NVIDIA/dcgm-exporter/pull/626)。
- **Exporter 活性严禁联动业务驱逐（Issue `#777`、`#702`）**：`dcgm-exporter v4.9.0` 在无 NVLink 桥接端口的 RTX A6000/A4500 上启用 `DCGM_FI_PROF_NVLINK_{RX,TX}_BYTES` 时触发初始化崩溃进入 `CrashLoopBackOff`（Issue `#777`）[[22]](https://github.com/NVIDIA/dcgm-exporter/issues/777)；`v4.4.2-4.7.1`（DCGM 4.4.2 / Exporter 4.7.1）因内存泄漏在 24–48 h 内 `anon-rss` 冲至 517 MB 撞破 512 MiB 限额周期性 OOMKilled（Issue `#702`）[[23]](https://github.com/NVIDIA/dcgm-exporter/issues/702)。两起缺陷印证 `up{job="dcgm-exporter"} == 0` 只能触发遥测守卫告警并冻结自动扩缩/回收，严禁联动业务节点驱逐。

---

### 4.3 跨层默认配置覆写总表与准入护栏

| 层级 | 配置项 / 开关 | 危险默认或误配 | 生产强制覆写值 | 门禁校验手段 |
|---|---|---|---|---|
| GPU 切分 | MIG 规格与开启态 | `1g.10gb` 跑对话 / 多卡开 `7g.80gb` | 流式底线 `3g.40gb`；TP≥2 强制 `MIG=Disabled` | 节点标签准入 + `topo -m` |
| GPU 共享 | `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` | 在线主力设 `50%` 对称硬顶 | 在线 `80%–100%` + `PINNED_DEVICE_MEM_LIMIT` | OPA/Kyverno 准入 |
| GPU 共享 | `CUDA_MPS_ERROR_BACKOFF` | 写虚构变量充当单端容错 | 静态拦截删除；跨信任域改 MIG/整卡 | `^CUDA_MPS_` 8 项白名单 |
| 队列借用 | `lendingLimit` + `reclaimWithinCohort` | 留空（无限借）+ `Never` | `lendingLimit`（按空闲 75% 设绝对数量）+ `LowerPriority` 迟滞 | ClusterQueue GitOps 校验 |
| 公平共享 | Kueue FairSharing（多 Flavor 树） | 异构多 Flavor 未修 `#16666` | 锁含 PR `#16738` 版本或按 SKU 拆根 Cohort | 镜像版本门禁 + 抢占告警 |
| 整批就绪 | `waitForPodsReady` & `backoffLimitCount` | 旧 `5m` 或新 `30m` + 无限重试 | `timeout: 15m`、`recovery: 5m`、`limit: 4` | Kueue ConfigMap + P99 对账 |
| 跨机通信 | ACS / `peermem` / `GDR_LEVEL` / `IB_HCA` | `SrcValid+` / 缺模块 / `SYS` / 无 `=` | `SrcValid-`、验 GDRDMA、删 `SYS`、`IB_HCA==` | 上架预检 + 首 10 步断言 |
| 容错存证 | Xid 94/95/64 & Exporter 断流自愈 | 盲重启或仅重启容器 | 幂等锁 + 90 s 四件套 + 分级 + `up==0` 零驱逐 | 自愈状态机单测 + 演练 |
| 遥测采样 | DCGM `-c` 与 `scrape_interval` | `30s/5s` 错配或 `60s` 破 TFU 窗 | 同频 `c=15000` + `scrape: 15s`（v4.8.2+） | DaemonSet 与 SM 联检 |

## 第 5 章 · 公开案例与复合推演（3 起厂商公告 + 1 起公开事件·审计报告 + 1 组 256 卡示意推演）

### 5.1 【厂商公告】NVIDIA Xid 94/95/63/64/154 分级与 MIG/MPS 隔离边界

NVIDIA Xid 目录[[16]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)、A100+ 内存错误管理[[17]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html)与健康校验规范[[24]](https://docs.nvidia.com/health-validation/v0.4/reference/checks/xid)确立两条硬件铁律：ECC 故障按 Xid 94（`RESTART_APP`）、Xid 63（`RESET_GPU_DEFERRED`）、Xid 95（`RESET_GPU`）与 Xid 64（`CONTACT_SUPPORT` RMA）四级响应，同窗出现 Xid 154 时无条件以 Xid 154 动作封顶；MIG 全系不支持跨卡 P2P 且须关 MNNVL[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)，MPS 单端异常触发全卡 `FAULT` 且官方 8 项变量不含 `CUDA_MPS_ERROR_BACKOFF`[[3]](https://docs.nvidia.com/deploy/mps/architecture.html)[[4]](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)。

### 5.2 【厂商公告】Kueue `waitForPodsReady` 默认演进（PR `#15701`）与 FairSharing 死循环（`#16666` / `#16738`）

2026 年 9 月 17 日 Kueue PR `#15672`/`#15701` 将 Helm `values.yaml` 与控制器示例默认 `waitForPodsReady.timeout` 由 `5m` 上调至 `30m`、`recoveryTimeout` 由 `3m` 调至 `5m`[[11]](https://github.com/kubernetes-sigs/kueue/pull/15701)，证实旧 5 m 严重误杀大模型冷启，但生产仍须自配 `15m` + `backoffLimitCount: 4` 防止坏机锁配额；10 月 5 日 Issue `#16666` 揭露层次 Cohort 多 Flavor FairSharing 因跨 Flavor DRS 抢占与单 Flavor 准入排序冲突陷入无限循环[[8]](https://github.com/kubernetes-sigs/kueue/issues/16666)，10 月 9 日 PR `#16738` 经候选剪枝修复[[9]](https://github.com/kubernetes-sigs/kueue/pull/16738)。

### 5.3 【厂商公告】NVIDIA DCGM Exporter PodMapper（PR `#626`）、TFU 30 秒窗与活性缺陷（`#777`、`#702`）

2026 年 DCGM Exporter 三项公开记录覆盖遥测全链：PR `#626`（v4.8.2）用 `SharedInformer` 替代逐 Pod 同步 `Pods.Get()` 化解高密 MIG 吃满 10+ 核 CPU[[21]](https://github.com/NVIDIA/dcgm-exporter/pull/626)；12 月 4 日 TFU 公告与 `arXiv:2605.20799` 将采集/抓取硬锁在 `<= 30s`[[19]](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/)[[20]](https://arxiv.org/abs/2605.20799)；Issue `#777`（v4.9.0 无 NVLink 桥接端口采 1011/1012 致 `CrashLoopBackOff`）与 `#702`（v4.4.2-4.7.1，即 DCGM 4.4.2 / Exporter 4.7.1 内存泄漏周期 OOM）确立了 Exporter `up==0` 严禁联动节点驱逐的红线[[22]](https://github.com/NVIDIA/dcgm-exporter/issues/777)[[23]](https://github.com/NVIDIA/dcgm-exporter/issues/702)。

### 5.4 【公开事件·审计报告】Kubernetes 多机训练 RDMA 静默退化与 `NCCL_IB_HCA` 误配（`NVIDIA/nccl#1392`）

2024 年 8 月 `NVIDIA/nccl#1392` 记录了 Kubernetes 双机 16×A100（8 卡 + 8 IB HCA/机）运行 Accelerate/DeepSpeed 的双重默认坑[[15]](https://github.com/NVIDIA/nccl/issues/1392)：缺 `nvidia-peermem` 时作业零报错推进，但仅用 4 张 HCA 且 `NCCL_DEBUG=INFO` 全口报 `GPU Direct RDMA Disabled` 静默主机二跳；随后设 `NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3` 因默认前缀匹配误将 `mlx5_10`（100G 异交换机）与 `mlx5_11`（管理以太网）拉入通信，经维护者指正须加 `=` 精确限定并按 `%h-%p` 隔离 `NCCL_DEBUG_FILE`[[12]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

### 5.5 【示意】256×H100 集群 24 小时复合「合法默认」雪崩与护栏推演

以下为按公开机理与 `calc/27.py` §7 构造的示意推演（不对应具名组织）。256×H100 集群（24 h 容量 `6,144.0 GPU-h`）拆为 64 卡 MPS 在线推理池与 192 卡 Kueue 训练池（含新扩容 8 节点 64 卡），全量 YAML 语法合法却在峰值日四箭齐发：

![256 卡复合默认雪崩 24 小时失血 34.1%，护栏净省 1,899 GPU-h](assets/27-llm-infra-defaults-pitfalls/fig-09.svg)

| 故障维度（256×H100，24 h = 6,144 GPU-h） | 未设护栏（合法默认） | 显式护栏 + 幂等夹具 | 单日净省 |
|---|---:|---:|---:|
| Kueue `timeout=5m` 风暴 + `Never` 饥饿（192 卡） | `786.0 GPU-h` | `112.0 GPU-h` | `+674.0 h` |
| Xid 94 盲重启复发 + Exporter `up==0` 误驱逐 | `544.0 GPU-h` | `46.0 GPU-h` | `+498.0 h` |
| 新机 8 节点（64 卡）ACS `SrcValid+` 静默二跳 | `452.7 GPU-h` | `0.0 GPU-h` | `+452.7 h` |
| 推理 64 卡 MPS 50% 硬顶 + 虚构 `BACKOFF` 2 次 FAULT | `312.0 GPU-h` | `38.0 GPU-h` | `+274.0 h` |
| 24 h 总损耗（占总容量比） | `2,094.7 GPU-h` (`34.1%`) | `196.0 GPU-h` (`3.2%`) | `+1,898.7 h` |
| 集群有效 Goodput | `4,049.3 GPU-h` (`65.9%`) | `5,948.0 GPU-h` (`96.8%`) | `+30.9 pp` |
| 推理 P99 越线时长 / 根因定位耗时（RCA） | `148 min` / `215 min` | `9 min` / `18 min` | `-93.9%` / `-91.6%` |

1. **未设护栏（失血 34.1%，RCA 215 m）**：早高峰训练池撞上 `timeout=5m` 与 `Never` 饥饿耗 `786.0 GPU-h`；新 8 节点因 BIOS ACS `SrcValid+` 按 `29.47%` 损率静默吞掉 `452.7 GPU-h`；午后 Xid 94 盲重启洗现场叠加 Exporter OOM 误驱逐损 `544.0 GPU-h`、RCA 耗 215 m；晚高峰 MPS 50% 硬顶叠两次无退避 FAULT 损 `312.0 GPU-h`、P99 越线 148 m。
2. **显式护栏 + 幂等夹具（失血 3.2%，净省 1,898.7 GPU-h）**：准入清虚构变量并拆信任域（MPS 降至 38.0 h，P99 越线 9 m）；Kueue 切 `15m`/`limit=4` 与 `75%` + `LowerPriority` 迟滞（降至 112.0 h）；预检关 ACS 使 RDMA 损耗归零（0.0 h）；90 s 夹具分级处置 Xid 94 且 `up==0` 零驱逐（降至 46.0 h，RCA 18 m）。Goodput 升至 `96.8%`，按 H100 USD 3.50/h 折合日省约 USD 6,645。

## 第 6 章 · Runbook：默认配置覆写、二分门限与保护现场 12 项检查清单

以下 12 项清单覆盖七类默认配置审计、保护现场幂等夹具与准入/复盘闭环（阈值由 `python3 calc/27.py --selftest` 复算，写操作须经测试节点验证并遵守 [AI-25](./25-llm-infra-runbook.md) 变更冻结）。

- [ ] **1. MIG 规格折损与多卡池 NVLink 审计**：跑 `kubectl get nodes -l nvidia.com/gpu.present=true -o custom-columns=NODE:.metadata.name,MIG:.metadata.labels.nvidia\.com/mig\.config,POOL:.metadata.labels.ai\.sre/pool` 与 `nvidia-smi -q | grep -E 'MIG Mode|Current'` 及 `nvidia-smi topo -m`。判据：流式 LLM 池见 `1g.10gb`/`2g.20gb`/`4g.40gb`，或 TP≥2/训练池 `MIG Mode: Enabled`（含 `7g.80gb`）即拦发；重划前须排空零进程。
- [ ] **2. MPS 线程硬顶与 `CUDA_MPS_*` 白名单清零**：跑第 1.3 节 `jq` 校验脚本并核查 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 与 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`。判据：出现 `CUDA_MPS_ERROR_BACKOFF` 等非官方 8 项白名单变量即删拦；在线主力线程上限 `< 80%`、缺显存硬限或与不可信作业同卡混跑即打回。
- [ ] **3. Kueue Cohort `lendingLimit` 与 `reclaimWithinCohort` 审计**：跑 `kubectl get clusterqueues -o json | jq -r '.items[] | "\(.metadata.name) cohort=\(.spec.cohortName // .spec.cohort // "none") reclaim=\(.spec.preemption.reclaimWithinCohort // "Never") lend=\([.spec.resourceGroups[].flavors[].resources[] | "\(.name):\(.lendingLimit // "UNLIMITED")"] | join(","))"'`。判据：高优生产队列留空 `lendingLimit` 或维持 `Never` 即按空闲峰谷差 75% 折算绝对卡数覆写 `lendingLimit`（Quantity 类型）+ `LowerPriority` 迟滞回收。
- [ ] **4. Kueue FairSharing 版本基线（PR `#16738`）与抢占震荡熔断**：查 `kubectl -n kueue-system get deploy kueue-controller-manager -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}'` 与 PromQL `sum by (cluster_queue)(rate(kueue_evicted_workloads_total{reason="Preempted"}[30m])) * 3600`。判据：多 Flavor 层次 Cohort 未含 `#16738` 剪枝修复即按 SKU 拆独立根 Cohort；任一队列抢占 `> 2 次/小时` 立即告警熔断。
- [ ] **5. Kueue `waitForPodsReady.timeout` 与退避上限对账**：查 `kubectl -n kueue-system get cm kueue-manager-config -o yaml | grep -A12 waitForPodsReady` 并核对近 7 天 Gang 就绪 P99。判据：`timeout <= 5m` 或 `>= 30m` 且缺 `backoffLimitCount` 即覆写为 `timeout: 15m`、`recoveryTimeout: 5m`、`timestamp: Eviction`、`backoffLimitCount: 4`、`backoffMaxSeconds: 1800`。
- [ ] **6. 节点入池 GPUDirect RDMA、PCIe ACS 与 `NCCL_IB_HCA` 硬检**：新机跑 `lspci -vvv | grep -E '^[0-9a-f]|ACSCtl:' | grep -B1 'SrcValid+'`、`lsmod | grep nvidia_peermem` 与双机 `NCCL_DEBUG=INFO all_reduce_perf -b 64M -e 2G -f 2 -g 8 | grep -E 'GDRDMA|Disabled|Avg bus bandwidth'`。判据：现 `SrcValid+`、`GPU Direct RDMA Disabled`、`GDR_LEVEL=SYS` 或 `NCCL_IB_HCA` 缺 `=` 精确前缀即打污点拒接。
- [ ] **7. 90 秒幂等存证夹具核验与挂起熔断演练**：核验自愈控制器启用事件哈希幂等锁及第 3.3 节四件套脚本（`dmesg` 10 s、`smi -q` 15 s、`bug-report --safe-mode` 45 s，总预算 `<= 90 s`）并回传 `s3://gpu-forensics/`。判据：任何重置/重启链路未落盘 `DONE` 或缺 `timeout -k` 熔断即禁上线。
- [ ] **8. Xid 94 / 95 / 63 / 64 / 154 分级响应与复池验收**：跑 `nvidia-smi -q | grep -E 'GPU Recovery Action|Remapped Rows|Pending|Failure Occurred'` 与 `dmesg -T | grep -E 'NVRM: Xid.*(63|64|94|95|154)'`。判据：有 Xid 154 先遵其指令；纯 Xid 94 单启加检查点延迟 Reset；Xid 95 存证排空 `gpu-reset` 过 `dcgmi diag -r 2` 复池；Xid 64 携证永久 RMA。
- [ ] **9. DCGM `-c` 与 Prometheus `scrape_interval` 同频及 TFU 30 秒窗审计**：查 `kubectl -n monitoring get ds dcgm-exporter -o yaml | grep -E 'collect-interval|-c|image:'` 与 `servicemonitor dcgm-exporter` `interval`。判据：两者错配（如 `30000` 配 `5s`）或任一 `> 30s`（破 TFU 窗）即阻断，主力池对齐 `c=15000` + `scrape: 15s`。
- [ ] **10. 高密 MIG PodMapper 版本基线与 Exporter 活性解耦**：核验 `dcgm-exporter >= 4.8.2`（PR `#626`），无 NVLink 桥接卡移除 `1011/1012` 防 `#777`、设内存监控防 `#702`；审计自愈规则确保 `up{job="dcgm-exporter"} == 0` 仅发遥测告警、零业务驱逐。
- [ ] **11. OPA/Kyverno 九项准入护栏负向注入演练**：在预发集群用违规样本（`CUDA_MPS_ERROR_BACKOFF`、`reclaimWithinCohort: Never`、`timeout: 5m`、`GDR_LEVEL=SYS`、多卡池 `7g.80gb`）做负向测试。判据：9 类违规样本 100% 在准入阶段被拒并返回修复指引。
- [ ] **12. 季度复合默认复盘与 `calc/27.py` 算术对账**：每季代入真实 Xid 频次、Gang P99、抢占次数与实测 RDMA 带宽跑 `python3 calc/27.py --selftest` 并重算第 5.5 节对账表；单项月损耗 `> 1%` 或取证率 `< 95%` 须沉淀新门禁后方结单。

## 延伸阅读

- 📎 [AI-24｜运维与治理｜推理训练统一观测与口径校准](./24-llm-infra-observability.md)：DCGM 4.9/4.10 量纲校准、双引擎直方图误差与遥测守卫。
- 📎 [AI-25｜运维与治理｜GPU 线上值班运行手册](./25-llm-infra-runbook.md) 与 [AI-26｜运维与治理｜八起经典推理运维事故回放](./26-llm-infra-classic-cases.md)：上线三段预授权、八类首查三联、故障节点切换与七步战情室回放。
- 📎 [AI-01｜算力池化与调度｜GPU 算力池化、虚拟化与碎片算术](./01-gpu-pooling-fragmentation.md) 与 [AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额](./02-gang-scheduling-quotas.md)：MIG/MPS 碎片与多租户配额基础。
- 📎 [AI-03｜算力池化与调度｜拓扑感知调度与异构集群](./03-topology-aware-placement.md)、[AI-05｜大规模训练运维｜大规模分布式训练容错](./05-distributed-training-fault-tolerance.md) 与 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学](./09-inference-queueing-kv-memory.md)：Rail 对齐、Flight Recorder 与显存队列模型。

## 参考文献

[1] NVIDIA. MIG User Guide — Supported Profiles [https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)

[2] NVIDIA. MIG User Guide — Deployment Considerations [https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)

[3] NVIDIA. CUDA MPS — Architecture [https://docs.nvidia.com/deploy/mps/architecture.html](https://docs.nvidia.com/deploy/mps/architecture.html)

[4] NVIDIA. CUDA MPS — Environment Variables [https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)

[5] SIG Scheduling. Kueue — ClusterQueue [https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)

[6] SIG Scheduling. Kueue — Preemption [https://kueue.sigs.k8s.io/docs/concepts/preemption/](https://kueue.sigs.k8s.io/docs/concepts/preemption/)

[7] SIG Scheduling. Kueue — Fair Sharing [https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/](https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/)

[8] Kueue Issue #16666 (2026-10-05) [https://github.com/kubernetes-sigs/kueue/issues/16666](https://github.com/kubernetes-sigs/kueue/issues/16666)

[9] Kueue PR #16738 (2026-10-09) [https://github.com/kubernetes-sigs/kueue/pull/16738](https://github.com/kubernetes-sigs/kueue/pull/16738)

[10] SIG Scheduling. Kueue — `waitForPodsReady` [https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)

[11] Kueue PR #15701 (2026-09-17) [https://github.com/kubernetes-sigs/kueue/pull/15701](https://github.com/kubernetes-sigs/kueue/pull/15701)

[12] NVIDIA. NCCL — Environment Variables [https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

[13] NVIDIA. NCCL — GPU Troubleshooting (ACS & GPUDirect RDMA) [https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)

[14] NVIDIA. GPUDirect RDMA Guide [https://docs.nvidia.com/cuda/gpudirect-rdma/](https://docs.nvidia.com/cuda/gpudirect-rdma/)

[15] NVIDIA/nccl Issue #1392 (2024-08-06) [https://github.com/NVIDIA/nccl/issues/1392](https://github.com/NVIDIA/nccl/issues/1392)

[16] NVIDIA. XID Errors Catalog (63/64/94/95/154) [https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)

[17] NVIDIA. A100 Memory Error Management [https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html)

[18] NVIDIA. DCGM Exporter Guide [https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)

[19] NVIDIA Blog. Tensor Flop Utilization (2026-12-04) [https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/)

[20] C. Pedersen et al. Instant GPU Efficiency Visibility (arXiv:2605.20799, 2026) [https://arxiv.org/abs/2605.20799](https://arxiv.org/abs/2605.20799)

[21] NVIDIA/dcgm-exporter PR #626 (v4.8.2, 2026-02-25) [https://github.com/NVIDIA/dcgm-exporter/pull/626](https://github.com/NVIDIA/dcgm-exporter/pull/626)

[22] NVIDIA/dcgm-exporter Issue #777 (2026-11-21) [https://github.com/NVIDIA/dcgm-exporter/issues/777](https://github.com/NVIDIA/dcgm-exporter/issues/777)

[23] NVIDIA/dcgm-exporter Issue #702 (2026-06-29) [https://github.com/NVIDIA/dcgm-exporter/issues/702](https://github.com/NVIDIA/dcgm-exporter/issues/702)

[24] NVIDIA. Health Validation — Xid Checks (Xid 64/94/95/154) [https://docs.nvidia.com/health-validation/v0.4/reference/checks/xid](https://docs.nvidia.com/health-validation/v0.4/reference/checks/xid)

---

上一篇：[AI-26｜运维与治理｜八起经典推理运维事故回放：从现场定界、弯路复盘到架构修复](./26-llm-infra-classic-cases.md) · [目录](./README.md)
