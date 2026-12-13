# AI-07｜大规模训练运维｜检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化

> **一句话**：千卡至万卡同步训练的检查点编排是一道动态耦合最优化问题：高频同步落盘直接冻结全群算力，稀疏落盘在小时级中断下把大量步数回滚作废，未隔离的异步写盘与千节点并发冷恢复又会把主机内存、CPython GIL 与共享存储元数据同时打满；唯有将 Young-Daly 周期算术、持久化窗口下界、独立进程异步分层落盘与单副本树状广播连成闭环，才能把万卡有效训练时间比（ETTR）推过 90%。
>
> 🎯 **这篇文档解决什么问题**：大规模训练集群常见四个反直觉现象。单次同步检查点耗时 120 s 看似可控，当作业故障间隔缩至 1 h 时，即使调到理论最优间隔 851.3 s，ETTR 也被锁死在 70.25%；开启线程异步把 GPU 阻塞压到不足 1 s 后，后台写盘期训练吞吐仍持续下跌，重叠触发还会把元数据写坏；共享存储具备 200 GB/s 带宽，1,024 节点重启同时拉取 4 TiB 检查点却因副本重复读与元数据拥塞耗掉 703.7 s，单重启吞掉 20.45% 有效时间；按固定 300 步存盘的作业在单步从 2.0 s 加速到 0.5 s 后，ETTR 反而下跌 25.02 个百分点。
>
> 使用方式：第 1 章推导 Young-Daly 公式与异步窗口失效边界；第 2 章拆解进程隔离异步落盘、三层分层内存算术与分片重切分；第 3 章量化 1,024 节点恢复读风暴与单副本树状广播；第 4 章给出 ETTR 四因子敏感度与五阶段演进；第 5 章复盘公开训练实践、厂商实测与开源并发缺陷。值班排障直翻第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **同步落在小时级中断下存在硬天花板，异步化加持久化窗口下界才是解**：按 Young (1974)[[1]](https://doi.org/10.1145/361147.361115)与 Daly (2006)[[2]](https://doi.org/10.1016/j.future.2004.11.016)精确更新回报模型（`python3 calc/07.py`），在重启耗时 $`R=300\text{ s}`$、`MTBI = 1 h` 下，120 s 同步写最优间隔 851.3 s 的 ETTR 封顶 70.25%；改用 2 s 阻塞异步落盘升至 88.97%（若再把 $`R`$ 压到 60 s 可达 95.11%）。但 `MTBI = 20 min` 下盲套理论 68.0 s 而后台落盘需 120 s 会导致保存重叠，可行间隔受下界 $`\tau_{\text{async}}^* = \max(\tau_{\text{Daly}}^*, \gamma T_{\text{persist}})`$ 约束。
- **进程隔离与缓存保存计划消除异步落盘的隐性 GIL 拖慢**：CheckFreq（FAST '21）证明两阶段流水化可将恢复从小时压至秒级且开销在 3.5% 内[[3]](https://www.usenix.org/conference/fast21/presentation/mohan)；Orbax 异步保存令 8B 与 340B 模型阻塞分别降约 85% 与 97%[[17]](https://orbax.readthedocs.io/en/latest/guides/checkpoint/async_checkpointing.html)；Meta 与 Crusoe 在 1,856 张 H200 上实测 PyTorch DCP，GPU 暂存仅 0.78 s，切为进程模式并缓存保存计划后，后台落盘从约 436 s 压缩 6.5 倍至约 67 s[[13]](https://pytorch.org/blog/6x-faster-async-checkpointing/)。
- **三层分层检查点解耦高频恢复与远端归档，但需严算主机内存水线**：GEMINI（SOSP '23）借主机 CPU 内存对等副本实现超 13 倍恢复加速[[5]](https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints)；Google GKE Multi-Tier Checkpointing 在本机 RAM、对等节点与 Cloud Storage 间分层，规定带单对等副本的 GPU 内存盘按本地检查点 6.6 倍规划[[16]](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/machine-learning/training/multi-tier-checkpointing)。1,024 节点下总副本 $`r=2`$ 对单机故障内存命中率达 100.0000%，双机同时故障达 99.9022%。
- **重启加载卡在关键路径，单副本读加树状广播把读风暴压低 95.6%**：1,024 节点加载 4 TiB 检查点时，DP=16 朴素直读（总读 64 TiB）叠 50% 并发折损在 200 GB/s 存储上耗时 703.7 s（总 $`R=823.7\text{ s}`$），将 `MTBI = 1 h` 的 ETTR 压至 75.75%（`20 min` 跌至 43.98%）。采用 MegaScale（NSDI '24）单副本读取加集群高速广播[[6]](https://arxiv.org/abs/2402.15627)，4 跳 400G RDMA 流水线广播仅 3.2 s，200 GB/s 加载压至 30.7 s（ETTR 91.32%），1 TB/s 压至 8.7 s（ETTR 91.88%）。
- **异步化完成后瓶颈迁移，故障率与重启耗时取代写盘成为主导**：8,192 GPU 同步基线（ETTR 78.38%）下检查点阻塞 $`\delta`$ 恶化 2 倍冲击 -11.57 pp；异步基线（95.27%）下 $`\delta \times 2`$ 仅损 -0.64 pp，头号与次要瓶颈转为故障率 $`\lambda`$（-3.91 pp）与重启 $`R`$（-2.61 pp）。五阶段演进（`MTBI = 1 h`、200 GB/s）将总损耗 40.12%（ETTR 59.88%）压低至 6.54%（ETTR 93.46%），年化有效算力从 42.97M 增至 67.07M GPU·h。

本篇将全书四个核心维度落到大规模训练的状态持久化与恢复编排层：算力与拓扑量化保存周期、后台争抢与 DP 重切分对 ETTR 的约束（故障检测与热备见 [AI-05](./05-distributed-training-fault-tolerance.md)，慢卡见 [AI-06](./06-stragglers-silent-corruption.md)）；时延与显存核算 D2H 暂存、6.6× 主机内存水线与跨线程释放滞留；正确性与韧性剖析 `async_save` 并发损坏、原子提交与多版本回滚；效能与经济性以年化有效 GPU·h 评估升级回报。跨书边界：单机 I/O 栈、GDS 与并行文件系统内部见 [SYS-19](https://zyaochen.github.io/sre-system/19-ai-storage-checkpoint/)，步级控制环见 [CTL-19](https://zyaochen.github.io/sre-control/19-training-job-control/)，对象存储纠删码见 [DATA-18](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)，硬件失效率见 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)；本篇专注集群级编排、最优周期数学、恢复风暴抑制与 ETTR 优化。

![同步写叠恢复风暴，吃掉千卡作业四成有效算力](assets/07-checkpoint-orchestration-ettr/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 最优周期与失效边界 | 多久存一次最省算力，公式在万卡下何时失效 | Young/Daly 精确更新回报、异步落盘窗口下界 | `calc/07.py`、作业事件日志 |
| 第 2 章 · 异步、分层与分片编排 | 异步为何仍拖慢训练，三层检查点留多少主机内存 | 进程去 GIL、Cached Plans、Tier-1/2/3、DCP / UCP | PyTorch DCP、NVRx、GKE MTC |
| 第 3 章 · 恢复读风暴与广播分发 | 千节点重启为何打死共享存储，如何压低加载耗时 | DP 副本放大、MDS 拥塞、单副本读 + RDMA 树广播 | `calc/07.py`、MegaScale / Orbax |
| 第 4 章 · ETTR 拆解与敏感度 | 异步之后下一步投存储、降故障还是改重启 | RSC ETTR 模型、四因子弹性、墙钟触发修正 | `calc/07.py`、Prometheus |
| 第 5 章 · 典型故障与公开事故 | 真实集群与开源异步保存踩过哪些坑 | OPT-175B、1,856 卡 GIL、DCP 并发与内存缺陷 | 论文、博客、GitHub Issue |
| 第 6 章 · Runbook | 值班遇到存盘超窗、重启超时或加载损坏先查什么 | 12 条量化检查项、阈值与处置 | `calc/07.py`、PromQL、`kubectl` |

## 第 1 章 · Young-Daly 最优周期公式与大规模训练下的失效边界

检查点过密会直接吞掉计算时间，过疏则在故障后把数十分钟步数回滚作废。当集群扩至千卡乃至万卡、期望中断间隔缩进小时级时，周期设定与写盘模式直接决定三成以上的有效算力。

### 1.1 从 Young 一阶近似到 Daly 精确更新回报模型

设同步训练作业的集群级故障服从泊松过程，失效率 $`\lambda = 1/M`$（$`M`$ 为期望中断间隔 MTBI，多规模推导见 [AI-05](./05-distributed-training-fault-tolerance.md)）。每完成时长 $`\tau`$ 有效计算后，作业发起阻塞时长 $`\delta`$ 的检查点保存；遇故障则消耗重启恢复时长 $`R`$，再重算未持久化步数。

Young（1974）在 $`\delta \ll M`$ 且单周期至多故障一次的假设下，将单位有效计算的写盘加平均半周期回滚损耗写为 $`f(\tau) = \delta/\tau + \tau/(2M)`$，求导得一阶最优间隔[[1]](https://doi.org/10.1145/361147.361115)：

$$\tau_{\text{Young}}^* = \sqrt{2 \delta M}$$

一阶近似忽略了写盘阶段 $`\delta`$ 自身也会被故障打断，且未计入高失效率下单周期反复失败的指数惩罚。Daly（2006）建立精确更新回报模型[[2]](https://doi.org/10.1016/j.future.2004.11.016)：记单次存活周期 $`L = \tau + \delta`$，单次尝试存活概率 $`p = e^{-L/M}`$，成功前期望失败次数 $`\mathbb{E}[N_{\text{fail}}] = (1-p)/p = e^{L/M} - 1`$；截断指数分布下每次失败期望耗时 $`\mathbb{E}[X \mid X < L] = M - L/(e^{L/M}-1)`$。将失败尝试与末次成功相加，$`-L`$ 与 `$+L`$ 精确抵消，不含重启的期望耗时化简为 $`M(e^{L/M}-1)`$。计入故障同样可能在重启期 $`R`$ 复发（因子 $`e^{R/M}`$），完成时长 $`\tau`$ 有效计算的总期望墙钟与精确 ETTR 为：

$$\mathbb{E}[W(\tau)] = M \, e^{R/M} \left(e^{\frac{\tau + \delta}{M}} - 1\right), \qquad \text{ETTR}(\tau) = \frac{\tau}{\mathbb{E}[W(\tau)]}$$

最大化 ETTR 等价于最小化 $`\left(e^{(\tau+\delta)/M} - 1\right)/\tau`$：固定重启耗时 $`R`$ 压低绝对 ETTR 上限，但不改变最优间隔 $`\tau^*`$。求导得 $`(\tau/M - 1) e^{\tau/M - 1} = -e^{-(1 + \delta/M)}`$，由此得到 Lambert $`W_0`$ 精确解与 Daly 高阶扰动式（$`\delta < 2M`$，超出取 $`M`$）[[2]](https://doi.org/10.1016/j.future.2004.11.016)：

$$\tau_{\text{exact}}^* = M \left(1 + W_0\!\left(-e^{-(1 + \delta/M)}\right)\right)$$

$$\tau_{\text{Daly}}^* = \sqrt{2 \delta M}\left(1 + \frac{1}{3}\sqrt{\frac{\delta}{2M}} + \frac{1}{9}\frac{\delta}{2M}\right) - \delta \quad (\delta < 2M)$$

展开前两项为 $`\sqrt{2\delta M} - \frac{2}{3}\delta + \cdots`$，精确最优间隔恒短于 Young 一阶值且严格满足 $`0 < \tau_{\text{exact}}^* < M`$，以抑制写盘中途撞故障的指数惩罚。

### 1.2 算例 1：同步写与异步落盘在多档 MTBI 下的最优周期与 ETTR

用 `python3 calc/07.py`（算例 1），固定重启 $`R = 300\text{ s}`$（5.0 min），对比同步写（$`\delta = 120\text{ s}`$）、理想异步（$`\delta = 2\text{ s}`$）、受后台 120 s 落盘窗约束的异步（$`\gamma = 1.25 \to \tau \ge 150\text{ s}`$）及叠 5% 后台 GIL 拖慢四类策略：

| MTBI 档位 | 模式 | Young $`\tau^*`$ (s) | Daly 精确 $`\tau^*`$ (s) | 工程 $`\tau`$ (s) | 精确 ETTR | 写盘损耗 | 回滚损耗 | 重启损耗 | 后台拖慢 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 h (10,800 s) | 同步写 $`\delta=120\text{ s}`$ | 1,610.0 | 1,531.0 | 1,531.0 | 83.47% | 6.54% | 7.24% | 2.74% | 0.00% |
| 3 h (10,800 s) | 异步理想 $`\delta=2\text{ s}`$ | 207.8 | 206.5 | 206.5 | 95.40% | 0.92% | 0.94% | 2.74% | 0.00% |
| 3 h (10,800 s) | 异步 + 5% GIL 拖慢 | 207.8 | 206.5 | 206.5 | 92.63% | 0.92% | 0.94% | 2.74% | 2.77% |
| 1 h (3,600 s) | 同步写 $`\delta=120\text{ s}`$ | 929.5 | 851.3 | 851.3 | 70.25% | 9.90% | 11.85% | 8.00% | 0.00% |
| 1 h (3,600 s) | 异步理想 $`\delta=2\text{ s}`$ | 120.0 | 118.7 | 118.7 | 88.97% | 1.50% | 1.53% | 8.00% | 0.00% |
| 1 h (3,600 s) | 异步受窗 ($`\tau\ge 150\text{ s}`$) | 120.0 | 118.7 | 150.0 | 88.89% | 1.19% | 1.93% | 8.00% | 0.00% |
| 1 h (3,600 s) | 异步受窗 + 5% GIL | 120.0 | 118.7 | 150.0 | 85.33% | 1.19% | 1.93% | 8.00% | 3.56% |
| 20 min (1,200 s) | 同步写 $`\delta=120\text{ s}`$ | 536.7 | 459.8 | 459.8 | 48.04% | 12.54% | 17.31% | 22.12% | 0.00% |
| 20 min (1,200 s) | 异步理想 $`\delta=2\text{ s}`$ | 69.3 | 68.0 | 68.0 | 73.47% | 2.16% | 2.25% | 22.12% | 0.00% |
| 20 min (1,200 s) | 异步受窗 ($`\tau\ge 150\text{ s}`$) | 69.3 | 68.0 | 150.0 | 72.09% | 0.96% | 4.83% | 22.12% | 0.00% |
| 20 min (1,200 s) | 异步受窗 + 5% GIL | 69.3 | 68.0 | 150.0 | 69.21% | 0.96% | 4.83% | 22.12% | 2.88% |
| 5 min (300 s) | 同步写 $`\delta=120\text{ s}`$ | 268.3 | 195.0 | 195.0 | 12.87% | 7.92% | 16.00% | 63.21% | 0.00% |
| 5 min (300 s) | 异步受窗 ($`\tau\ge 150\text{ s}`$) | 34.6 | 33.3 | 150.0 | 27.88% | 0.37% | 8.54% | 63.21% | 0.00% |

数据指向三个结论：在接近 Llama 3 16,384 卡意外间隔（3.09 h[[7]](https://arxiv.org/abs/2407.21783)）的 `MTBI = 3 h` 档，120 s 同步写封顶 83.47%，2 s 异步将其抬到 95.40%（+11.93 pp）；当 `MTBI` 跌至 `1 h` 与 `20 min` 时，同步写跌至 70.25% 与 48.04%，异步仍守住 88.89% 与 72.09%；到了 `5 min` 极端档，重启 $`R=300\text{ s}`$ 与 $`M`$ 持平，单重启吃掉 63.21%，此时靠检查点已救不回作业，需先隔离坏机或缩小 World Size（见 [AI-05](./05-distributed-training-fault-tolerance.md)）。

算例 1B 在 `MTBI = 1 h` 下扫频 $`\tau \in [60\text{ s}, 3{,}600\text{ s}]`$，量化偏离最优间隔的代价：

| 间隔 $`\tau`$ | 同步 120 s ETTR | 同步写盘 | 同步回滚 | 异步 2 s ($`R=300\text{ s}`$) | 异步 2 s ($`R=60\text{ s}`$) |
|---|---:|---:|---:|---:|---:|
| 60 s (1 m) | 29.91% | 59.82% | 2.28% | 88.27% | 94.36% |
| 120 s (2 m) | 44.49% | 44.49% | 3.03% | 88.97% | 95.11% |
| 150 s (2.5 m) | 49.22% | 39.38% | 3.41% | 88.89% | 95.02% |
| 240 s (4 m) | 58.32% | 29.16% | 4.52% | 88.21% | 94.29% |
| 300 s (5 m) | 61.96% | 24.78% | 5.26% | 87.62% | 93.66% |
| 480 s (8 m) | 67.64% | 16.91% | 7.45% | 85.63% | 91.53% |
| 600 s (10 m) | 69.26% | 13.85% | 8.89% | 84.25% | 90.05% |
| 900 s (15 m) | 70.22% | 9.36% | 12.42% | 80.78% | 86.35% |
| 1,200 s (20 m) | 69.24% | 6.92% | 15.84% | 77.37% | 82.70% |
| 1,800 s (30 m) | 65.29% | 4.35% | 22.36% | 70.81% | 75.69% |
| 3,600 s (60 m) | 50.82% | 1.69% | 39.49% | 53.50% | 57.19% |

同步写曲线在左侧（过频 60 s 跌至 29.91%）比右侧更陡峭；异步 2 s 曲线在 60–300 s 宽平台内稳守 87.62%–88.97%（快恢复 $`R=60\text{ s}`$ 达 93.66%–95.11%），但若沿用每 30–60 分钟存盘旧习，ETTR 同样跌回 70.81% 与 53.50%——异步释放的收益需配合加密保存周期才能兑现。

![同步写卡在 70.25% 天花板，异步把上限推到 88.97%](assets/07-checkpoint-orchestration-ettr/fig-02.svg)

### 1.3 千卡与万卡下的两条失效边界

第一条边界是同步写 $`\delta/M`$ 失稳边界。算例 1C 固定 `MTBI = 20 min`（1,200 s）、$`R=0\text{ s}`$ 扫描 $`\delta`$：

| 同步 $`\delta`$ (s) | $`\delta/M`$ | Young $`\tau^*`$ (s) | Daly 精确 $`\tau^*`$ (s) | 一阶估算 ETTR | 精确最优 ETTR | 按 Young 真实 ETTR |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.002 | 69.3 | 68.0 | 94.47% | 94.34% | 94.34% |
| 30 | 0.025 | 268.3 | 248.7 | 80.90% | 79.27% | 79.23% |
| 60 | 0.050 | 379.5 | 340.6 | 74.56% | 71.62% | 71.50% |
| 120 | 0.100 | 536.7 | 459.8 | 66.79% | 61.68% | 61.39% |
| 240 | 0.200 | 758.9 | 608.1 | 57.72% | 49.32% | 48.69% |
| 400 | 0.333 | 979.8 | 733.3 | 50.42% | 38.89% | 37.84% |
| 600 | 0.500 | 1,200.0 | 837.9 | 44.44% | 30.17% | 28.72% |
| 900 | 0.750 | 1,469.7 | 941.3 | 38.47% | 21.56% | 19.74% |
| 1,200 | 1.000 | 1,697.1 | 1,009.7 | 34.31% | 15.86% | 13.89% |

当 $`\delta/M`$ 从 0.10 升至 0.50（落盘 600 s），真实 ETTR 上限从 61.68% 跌破 31% 至 30.17%，而一阶公式仍高估为 44.44%；到 $`\delta = M = 1{,}200\text{ s}`$ 时真实最高进度仅剩 15.86%（一阶误估为 34.31%）。线上同步写一旦越过 $`\delta/M > 0.05`$，调周期已无退路，需转向异步落盘。

![落盘耗时逼近故障间隔，有效进度跌到 15.86%](assets/07-checkpoint-orchestration-ettr/fig-03.svg)

第二条边界是异步落盘的持久化窗口下界。两阶段异步把 GPU 阻塞压到 $`\delta_{\text{stage}} = 2\text{ s}`$，但后台刷盘耗时 $`T_{\text{persist}}`$ 仍需 60–120 s（未优化时甚至 436 s[[13]](https://pytorch.org/blog/6x-faster-async-checkpointing/)）。在 `MTBI = 20 min` 下盲套 $`\delta_{\text{stage}} = 2\text{ s}`$ 算出 68.0 s 并按此触发，会导致前后两次 `async_save` 并发重叠，既撑爆主机内存又诱发集合通信交错损坏（见第 5.3 节 Issue `#207723`[[20]](https://github.com/pytorch/pytorch/issues/207723)）。因此生产异步间隔受硬下界约束：

$$\tau_{\text{async}}^* = \max\!\left(\tau_{\text{Daly}}^*(\delta_{\text{stage}}, M),\; \gamma \cdot T_{\text{persist,p95}}\right), \qquad \gamma \in [1.2, 1.5]$$

在算例 1 中，施加 $`\tau \ge 150\text{ s}`$ 约束在 `MTBI = 1 h` 下仅让渡 0.08 pp（88.97% → 88.89%）、`20 min` 下让渡 1.38 pp（73.47% → 72.09%），即可大幅降低常规保存并发重叠概率（尾部抖动超窗仍需运行时串行门控兜底）。想继续把保存加密到亚分钟级，唯有借 Tier-2 对等内存复制压低 $`T_{\text{persist}}`$ 本身。

## 第 2 章 · 异步持久化、分层检查点与分片编排

把写盘移出关键路径需同步破解三道工程题：隔离后台写盘避免 GIL 拖慢训练、在主机内存预算内构建三层分层持久性、以及支持跨并行拓扑重切分与原子提交。

### 2.1 两阶段异步检查点与 Python GIL 隐性拖慢

CheckFreq（USENIX FAST '21）提出两阶段流水线：`snapshot()` 将模型与优化器状态从 GPU 显存拷入主机 CPU 内存并与计算流水化重叠，同时记录可恢复数据迭代器位点；`persist()` 后台落盘，在 3.5% 开销上限内将恢复耗时从小时级压至秒级[[3]](https://www.usenix.org/conference/fast21/presentation/mohan)。DataStates-LLM（ACM HPDC '24）进一步利用前反向只读窗口执行惰性异步拷贝与多级刷盘，检查点运行时提速 3×–4.2×、端到端训练提速 1.3×–2.2×[[10]](https://arxiv.org/abs/2406.10707)。工程侧，PyTorch DCP 自 2.4.0 起提供 `async_save`[[11]](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)[[12]](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)；Google Orbax 默认异步保存，将 300M、8B、340B 模型阻塞时间分别削减约 40%、85% 与 97%[[17]](https://orbax.readthedocs.io/en/latest/guides/checkpoint/async_checkpointing.html)；NVIDIA NVRx 默认通过 `PersistentAsyncCaller` 常驻子进程配合 `FileSystemWriterAsync` 多线程落盘并复用元数据[[14]](https://nvidia.github.io/nvidia-resiliency-ext/checkpointing/async/usage_guide.html)。

但在 Python 训练栈中，默认线程级异步存在隐蔽陷阱：后台线程做元数据集合通信与上传时会持续与负责发射 CUDA kernel 的主线程争抢 CPython GIL。Meta 与 Crusoe（2025）在 1,856 张 H200 训练 Llama 3 70B 时测得，线程模式下 GPU 暂存虽仅 0.78 s，后台落盘却耗约 436 s 并在期间持续压低训练 QPS；引入缓存保存计划（Cached Save Plans）与独立进程模式去 GIL 后，后台耗时压至约 67 s（约 6.5 倍提速），吞吐峰值跌落由 315 tps 收窄至 372 tps 且受压窗口大幅缩短后迅速恢复满速[[13]](https://pytorch.org/blog/6x-faster-async-checkpointing/)。算例 1 显示，即便 5% 的 GIL 拖慢在 `MTBI = 1 h` 下也会吃掉 3.56 pp ETTR（88.89% → 85.33%），在 8,192 卡集群等价损失 292 张满载 GPU。

下面给出遵循四条安全护栏（独立 `gloo` 通信组、Rank 0 墙钟广播、单在途 Future 串行门控、原子目录重命名与 LKG 指针）的 PyTorch DCP 异步编排骨架[[11]](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)[[12]](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)：

```python
import os, time, torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

ckpt_pg = dist.new_group(backend="gloo")  # 独立通信组，规避 Issue #123447
ckpt_future, last_ckpt_ts = None, time.monotonic()

def maybe_async_checkpoint(step, state_dict, ckpt_root, target_s=150.0):
    global ckpt_future, last_ckpt_ts
    flag = torch.tensor([1 if (dist.get_rank() == 0 and time.monotonic() - last_ckpt_ts >= target_s) else 0], device="cuda")
    dist.broadcast(flag, src=0)  # 全群统一步边界，防时钟漂移死锁
    if flag.item() == 0:
        return
    if ckpt_future is not None and not ckpt_future.done():  # 串行门控，规避 Issue #207723
        if dist.get_rank() == 0:
            print(f"[WARN] step={step}: previous async_save still running, skip")
        return
    tmp_dir, final_dir = f"{ckpt_root}/step_{step:08d}.tmp", f"{ckpt_root}/step_{step:08d}"
    ckpt_future = dcp.async_save(state_dict=state_dict, checkpoint_id=tmp_dir, process_group=ckpt_pg)
    def _commit(fut):
        fut.result()
        if dist.get_rank() == 0:
            os.rename(tmp_dir, final_dir)
            with open(f"{ckpt_root}/LKG.tmp", "w") as f:
                f.write(final_dir + "\n")
            os.replace(f"{ckpt_root}/LKG.tmp", f"{ckpt_root}/LKG")
    ckpt_future.add_done_callback(_commit)
    last_ckpt_ts = time.monotonic()
```

![两阶段异步把停顿压到 2 秒，进程隔离消除 GIL 拖慢](assets/07-checkpoint-orchestration-ettr/fig-04.svg)

### 2.2 三层分层检查点架构与主机内存水线算术

后台直写共享存储仍受远端写带宽限制，使 $`T_{\text{persist}}`$ 卡在分钟级，且单机故障仍要回共享存储全量读取。三层分层检查点（Multi-Tier Checkpointing）把高频恢复与远端归档拆成三条路径：

- **Tier-1（本机 Pinned DRAM / Ramdisk / NVMe）**：承接 GPU 0.78–2 s D2H 暂存，延迟与集群规模解耦。
- **Tier-2（集群对等节点内存/SSD 复制）**：GEMINI（ACM SOSP '23）用近最优对等放置与网络流量交错调度将检查点存于对等主机 CPU 内存，实现超 13 倍故障恢复加速[[5]](https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints)。工程上，NVIDIA NVRx `LocalCheckpointManager` 支持本地 SSD/内存盘加跨机对等复制，重启时以 `find_latest` 定位最新完整版本并补齐缺失分片[[15]](https://nvidia.github.io/nvidia-resiliency-ext/checkpointing/local/usage_guide.html)；Google GKE Multi-Tier Checkpointing（需 GKE `1.32.4-gke.1415000`+）由节点 Replicator 与 CSI 内存盘串联本机 RAM、对等节点与 Cloud Storage，应用通过 `replicator.yaml` 动态控制备份节奏[[16]](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/machine-learning/training/multi-tier-checkpointing)。
- **Tier-3（并行文件系统 / 对象存储）**：以 15–30 min 粗粒度异步归档，兜底整机柜掉电、多机关联故障与训练后评测（存储引擎见 [SYS-19](https://zyaochen.github.io/sre-system/19-ai-storage-checkpoint/) 与 [DATA-18](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)）。

![分层检查点把高频暂存与远端兜底拆成三条独立路径](assets/07-checkpoint-orchestration-ettr/fig-05.svg)

分层检查点高度依赖主机内存规划。PyTorch 教程指出暂存增加约 `checkpoint_size_per_rank × ranks_per_node` CPU 内存且锁页内存稀缺[[12]](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)；Google GKE MTC 文档明确要求本地 Ramdisk 按本地检查点体积的 2.2 倍（TPU）或 6.6 倍（带单对等副本的 GPU）分配[[16]](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/machine-learning/training/multi-tier-checkpointing)。算例 4（`python3 calc/07.py`）对典型 8×H100 节点（2,048 GiB Host DRAM，扣系统与 DataLoader 450 GiB 后可用 1,598 GiB；Llama 3 实测单 GPU 检查点 1 MB–4 GB[[7]](https://arxiv.org/abs/2407.21783)，折合 8 卡节点上限约 32 GB / 29.8 GiB，下表从 32 GiB 分片起按档测算）做内存对账：

| 单节点分片 | 单次 DCP (1×) | 重叠/滞留 (2×) | GKE MTC GPU (6.6×) | 200 GB/s D2H 耗时 | 内存结论 |
|---:|---:|---:|---:|---:|---|
| 32 GiB | 32.0 GiB | 64.0 GiB | 211.2 GiB | 0.17 s | 全 Tier 安全 |
| 64 GiB | 64.0 GiB | 128.0 GiB | 422.4 GiB | 0.34 s | 全 Tier 安全 |
| 128 GiB | 128.0 GiB | 256.0 GiB | 844.8 GiB | 0.69 s | 全 Tier 安全 |
| 200 GiB | 200.0 GiB | 400.0 GiB | 1,320.0 GiB | 1.07 s | 全 Tier 安全（余 278 GiB） |
| 256 GiB | 256.0 GiB | 512.0 GiB | 1,689.6 GiB | 1.37 s | 仅单次 DCP 安全，MTC 6.6× 超限 |

单节点分片达 256 GiB 时，6.6× 内存盘（1,689.6 GiB）超限，需把 Tier-1/2 下沉至本地 NVMe 阵列，Host DRAM 只留 1× D2H 暂存。算例 4 同时给出 $`N=1{,}024`$ 节点下总内存副本数 $`r`$ 抗 $`k`$ 台独立同时故障的内存命中率（单组全灭概率 $`\binom{N-r}{k-r}/\binom{N}{k}`$）：

| 总副本数 $`r`$ | $`k=1`$ 台故障 | $`k=2`$ 台同时故障 | $`k=3`$ 台同时故障 | 适用定位 |
|---|---:|---:|---:|---|
| $`r=1`$（仅本机） | 0.0000% | 0.0000% | 0.0000% | 故障必退回 Tier-3 |
| $`r=2`$（本机 + 1 对等） | 100.0000% | 99.9022% | 99.7067% | 跨机柜配对的性价比甜区 |
| $`r=3`$（本机 + 2 对等） | 100.0000% | 100.0000% | 99.9998% | 强防关联故障兜底 |

$`r=2`$ 跨机柜/跨 ToR 配对即可让单机故障 100% 命中内存恢复、双机同时故障命中 99.9022%；$`r=3`$ 仅在存在同机柜关联掉电风险时启用。

### 2.3 分片保存、增量持久化与跨拓扑重切分

热备枯竭缩容续训或调整 TP/PP/DP 配比时，按 Rank 编号硬编码落盘的文件会因维度不匹配无法加载。主流系统通过全局逻辑张量视图与分层解耦应对：

| 系统 / 方案 | 异步与隔离 | 分层与对等复制 | 重切分 / 增量能力 | 核心运维约束 |
|---|---|---|---|---|
| PyTorch DCP[[11]](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)[[13]](https://pytorch.org/blog/6x-faster-async-checkpointing/) | D2H + 线程/进程 + Cached Plans | 需配合外部本地层 | 原生 `ShardedTensor`/`DTensor` 加载时重切分 | 独立 PG、串行单 Future、盯 ARM RSS |
| NVIDIA NVRx[[14]](https://nvidia.github.io/nvidia-resiliency-ext/checkpointing/async/usage_guide.html)[[15]](https://nvidia.github.io/nvidia-resiliency-ext/checkpointing/local/usage_guide.html) | 远端用 `PersistentAsyncCaller` 常驻子进程（本地异步须设 `persistence=False`） | 本地 SSD/Ramdisk + 对等复制 | 对接 `torch_dist` 分片与元数据复用 | 对等拓扑跨机柜反亲和；本地路径与常驻子进程互斥 |
| Orbax + GKE MTC[[16]](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/machine-learning/training/multi-tier-checkpointing)[[17]](https://orbax.readthedocs.io/en/latest/guides/checkpoint/async_checkpointing.html) | D2H + 服务级 Replicator | 三层 RAM → Peer → GCS | 单副本广播恢复 + PyTree 重切分 | GPU 单对等需 `6.6×` Ramdisk |
| DeepSpeed UCP[[18]](https://www.deepspeed.ai/tutorials/universal-checkpointing/) | 可配异步 I/O | 偏重格式解耦 | 跨 TP/PP/DP/ZeRO（含 AutoTP/AutoEP）重切分 | 需通用布局转换 |
| CheckFreq / DataStates-LLM[[3]](https://www.usenix.org/conference/fast21/presentation/mohan)[[10]](https://arxiv.org/abs/2406.10707) | 流水化与前反向惰性重叠 | 多级刷盘 | 可恢复数据迭代器精确一次语义 | 严控只读窗口防覆写竞态 |
| Check-N-Run / GEMINI[[4]](https://www.usenix.org/conference/nsdi22/presentation/eisenman)[[5]](https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints) | 内存暂存 + 交错网络调度 | CPU 内存近最优多副本 | Check-N-Run 针对稀疏嵌入增量差分+量化 | 稠密 LLM 全参数更新，仍以分片为主 |

稀疏参数模型（如万亿推荐嵌入表）可借 Check-N-Run 增量差分与量化把写带宽压低一个数量级，30 分钟周期吞吐损耗低于 0.4%[[4]](https://www.usenix.org/conference/nsdi22/presentation/eisenman)；稠密 LLM 每步更新全部权重与 AdamW 状态，重点落在 DCP/UCP 分片并行与两阶段原子提交——先写 `.tmp` 临时目录，全局校验分片数与元数据完整后再原子 `rename` 并刷新 LKG 指针，远端至少保留最近 3 个不可变 LKG 版本。

## 第 3 章 · 大规模重启的恢复读风暴与广播分发算术

异步检查点移走了写盘阻塞，但故障重启后的检查点加载始终卡在关键路径上：所有节点越过加载屏障前，算力产出恒为零。

### 3.1 恢复读风暴的两股放大力量

Llama 3 16,384 卡集群虽配有 2 TB/s 持续、7 TB/s 峰值存储织网，仍将短时突发检查点列为核心挑战[[7]](https://arxiv.org/abs/2407.21783)。在 200 GB/s–1 TB/s 常规共享存储上，千节点重启常由两股放大力量酿成恢复读风暴：

1. **DP 副本重复读放大**：1,024 节点按 `DP = 16` 副本（每副本 64 节点）组织时，若全群各自直读共享存储，单份 4 TiB 检查点会被重复拉取 16 遍，总读量膨胀至 64 TiB（70,368.74 GB）。
2. **千节点元数据惊群与尾节点木桶效应**：即便全分片唯一读取（总读 4 TiB = 4,398.05 GB，每节点 4.00 GiB），8,192 个进程同时打开全局 `.metadata` 与分片文件会瞬间打满 MDS RPC 队列并因单 OST 掉队拖慢全局屏障，将有效聚合读带宽折损至标称值的 35%–50%。

### 3.2 算例 2：1,024 节点读取 4 TiB 检查点的耗时与 ETTR 损失

口径：容量采用二进制 `4.0 TiB`（4,398.05 GB 十进制），带宽采用十进制 `200 GB/s` 与 `1 TB/s`（1,000 GB/s）。用 `python3 calc/07.py`（算例 2），设 1,024 节点、异步 $`\delta=2\text{ s}`$、$`\tau=300\text{ s}`$、固定初始化 $`T_{\text{init}}=120\text{ s}`$，对比六种恢复场景：

| 共享存储带宽 | 恢复模式与总读量 | 纯加载 (s) | 总 $`R`$ (s) | ETTR (3 h) | ETTR (1 h) | ETTR (20 m) | 重启损 (1 h) |
|---|---|---:|---:|---:|---:|---:|---:|
| 200 GB/s | A1 全分片唯一读 (4 TiB, $`\eta=1.0`$) | 22.0 | 142.0 | 96.68% | 91.55% | 77.61% | 3.87% |
| 200 GB/s | A2 全分片唯一读 (4 TiB, 风暴 $`\eta=0.35`$) | 62.8 | 182.8 | 96.31% | 90.51% | 75.02% | 4.95% |
| 200 GB/s | B1 DP=16 朴素直读 (64 TiB, $`\eta=1.0`$) | 351.8 | 471.8 | 93.77% | 83.53% | 58.96% | 12.28% |
| 200 GB/s | B2 DP=16 朴素直读 (64 TiB, 风暴 $`\eta=0.50`$) | 703.7 | 823.7 | 90.76% | 75.75% | 43.98% | 20.45% |
| 200 GB/s | C1 单副本读 (4 TiB, $`\eta=0.80`$) + 树广播 | 30.7 | 150.7 | 96.60% | 91.32% | 77.05% | 4.10% |
| 200 GB/s | D1 Tier-2 对等内存热恢复 (1 机拉 64 GiB) | 2.7 | 122.7 | 96.85% | 92.04% | 78.87% | 3.35% |
| 1 TB/s | A1 全分片唯一读 (4 TiB, $`\eta=1.0`$) | 4.4 | 124.4 | 96.83% | 91.99% | 78.76% | 3.40% |
| 1 TB/s | A2 全分片唯一读 (4 TiB, 风暴 $`\eta=0.35`$) | 12.6 | 132.6 | 96.76% | 91.79% | 78.22% | 3.62% |
| 1 TB/s | B1 DP=16 朴素直读 (64 TiB, $`\eta=1.0`$) | 70.4 | 190.4 | 96.24% | 90.32% | 74.55% | 5.15% |
| 1 TB/s | B2 DP=16 朴素直读 (64 TiB, 风暴 $`\eta=0.50`$) | 140.7 | 260.7 | 95.62% | 88.58% | 70.30% | 6.99% |
| 1 TB/s | C1 单副本读 (4 TiB, $`\eta=0.80`$) + 树广播 | 8.7 | 128.7 | 96.79% | 91.88% | 78.48% | 3.51% |
| 1 TB/s | D1 Tier-2 对等内存热恢复 (1 机拉 64 GiB) | 2.7 | 122.7 | 96.85% | 92.04% | 78.87% | 3.35% |

对照表清晰展示软件编排相对盲目扩容的优势：200 GB/s 遇 B2 风暴纯加载耗 703.7 s（精确 703.69 s、总 $`R=823.7\text{ s}`$），把 `1 h` ETTR 压到 75.75%、`20 min` 压到 43.98%；花 5 倍预算把存储扩到 1 TB/s，B2 仍耗 140.7 s（`1 h` ETTR 88.58%）；而在原有 200 GB/s 上改用 C1 单副本读加树广播，纯加载压降 95.6% 至 30.7 s（精确 30.71 s），`1 h` ETTR 跃至 91.32%，反超 1 TB/s 朴素直读 2.74 pp。一旦加载压入 30 s 内，120 s 固定初始化便占重启总时长八成以上（压至 1 TB/s C1 的 8.7 s 与 D1 的 2.7 s 时更分别占 93.2% 与 97.8%，两者 ETTR 91.88% 与 92.04% 仅差 0.16 pp），因此 NVRx 等框架在本地检查点之外另提供作业内重启（InJob restart）等机制以压缩故障重启初始化耗时[[15]](https://nvidia.github.io/nvidia-resiliency-ext/checkpointing/local/usage_guide.html)。

![单副本读加树状广播把 703.7 秒读风暴压到 30.7 秒](assets/07-checkpoint-orchestration-ettr/fig-06.svg)

### 3.3 单副本读取、RDMA 树状广播与全分片拓扑缓解

训练节点内部配有远超外部存储网的 400 Gbps RDMA 计算织网（见 [NET-18](https://zyaochen.github.io/sre-network/18-ai-collective-traffic/)），恢复风暴治理的核心是用集群内高速计算网承接扇出复制。MegaScale（Jiang 等人，USENIX NSDI '24 第 4.4 节）在每个共享状态分片的 DP 组内仅指定 1 名 Worker 读 HDFS，使存储读负载按副本数线性下降，再由该 Worker 向组内其余节点广播[[6]](https://arxiv.org/abs/2402.15627)；Google Orbax 亦提供同源单副本恢复，流式分块广播以防 HBM OOM。

在算例 2 的 C1 中，仅 64 台主读节点访问共享存储（元数据并发降 16 倍、有效利用率维持 $`\eta=0.80`$），每节点读 64.0 GiB（68.72 GB），200 GB/s 存储读取 4,398.05 GB 仅需 27.5 s（精确 27.49 s，1 TB/s 下 5.5 s）。随后 16 个 DP 副本组经 4 跳（$`\log_2 16 = 4`$）400G RDMA（有效 40 GB/s）以 64 MiB 流水线分块广播：

$$T_{\text{bcast,pipe}} = \frac{68.72}{40.0} + (4 - 1)\frac{0.064 \times 1.0737}{40.0} + 1.5 \approx 3.22\text{ s}$$

即便非流水线 4 跳串行树广播也仅 6.87 s。合并读取与流水线广播（约 3.2 s），200 GB/s 总加载 30.7 s，1 TB/s 仅 8.7 s。按并行拓扑分流治理：
- **3D 并行 / HSDP（有 DP 冗余）**：单副本读加 RDMA 树广播，并由 Rank 0 单点读 `.metadata` 后广播，消除 8,192 进程同开一文件的 MDS 热点。
- **全群 ZeRO-3 / FSDP（无 DP 冗余）**：单机故障重启时由 1,023 台健康节点直接校验并复用本地 NVMe/RAM 分片，仅新替补节点拉取 4–64 GiB 缺失分片，逼近 D1 的 2.7 s（精确 2.72 s）热恢复；全群冷启动则按机柜分批错峰 `open()`。
- **读风暴快筛口径**：出口带宽打满且总读量远超单份体积属 DP 重复读；出口带宽低于标称 30% 且 MDS 队列高企属元数据惊群；Rank 加载 P50 15 s 而 P99 180 s 属单 OST 或 NIC 掉队（见 [SYS-19](https://zyaochen.github.io/sre-system/19-ai-storage-checkpoint/) 与 [AI-06](./06-stragglers-silent-corruption.md)）。

![单副本读加四跳 RDMA 广播，避免千节点打垮元数据](assets/07-checkpoint-orchestration-ettr/fig-07.svg)

## 第 4 章 · ETTR 全链路拆解、四因子敏感度与端到端演进

单环节耗时很容易制造局部优化幻觉；终极裁判是把排队、故障率、写盘、回滚与重启统一起来的全链路 ETTR。

### 4.1 全链路 ETTR 口径与四段损耗分解

Llama 3 405B 报告（16,384 张 H100、54 天 466 次中断含 47 次计划维护与 419 次意外中断，仍保持 >90% 有效训练时间）[[7]](https://arxiv.org/abs/2407.21783)与 Meta RSC 可靠性论文（Kokolis 等人，2025）[[8]](https://arxiv.org/abs/2410.21680)将 ETTR 定义为有效推进时间 $`R_{\text{prod}}`$ 与可用墙钟总时间 $`W`$ 之比：

$$\text{ETTR} = \frac{R_{\text{prod}}}{R_{\text{prod}} + U + Q}$$

其中 $`Q`$ 为排队等待时间（受热备池支配，见 [AI-05](./05-distributed-training-fault-tolerance.md)），非生产调度时间 $`U`$ 拆为检查点开销、回滚追赶与重启开销三项；论文并给出基于 Jensen 不等式的期望下界 $`\mathbb{E}[\text{ETTR}] \ge 1/(1 + \mathbb{E}[(U+Q)/R_{\text{prod}}])`$[[8]](https://arxiv.org/abs/2410.21680)。在满配热备（$`Q \approx 0`$）下，叠加后台拖慢系数 $`\alpha_{\text{bg}}`$，精确更新回报模型满足：

$$\text{ETTR} + L_{\text{ckpt}} + L_{\text{bg}} + L_{\text{rollback}} + L_{\text{restart}} = 100\%$$

### 4.2 算例 3：四因子敏感度表与「固定步数存盘」漂移陷阱

用 `python3 calc/07.py`（算例 3），在 8,192 GPU 同步基线（$`t_{\text{step}}=2.0\text{ s}`$、固定每 300 步即 $`\tau=600\text{ s}`$、`MTBI = 3 h`、$`R=300\text{ s}`$、$`\delta=120\text{ s}`$，起始 ETTR = 78.38%）下扫描四因子：

| 因子与测试取值 | $`\tau`$ (s) | ETTR | 相对基线 | 写盘损耗 | 回滚损耗 | 重启损耗 |
|---|---:|---:|---:|---:|---:|---:|
| 单步 $`t_{\text{step}} = 0.5\text{ s}`$（固定 300 步） | 150 | 53.36% | -25.02 pp | 42.69% | 1.21% | 2.74% |
| 单步 $`t_{\text{step}} = 1.0\text{ s}`$（固定 300 步） | 300 | 68.13% | -10.25 pp | 27.25% | 1.88% | 2.74% |
| 单步 $`t_{\text{step}} = 2.0\text{ s}`$（基线） | 600 | 78.38% | +0.00 pp | 15.68% | 3.21% | 2.74% |
| 单步 $`t_{\text{step}} = 5.0\text{ s}`$（固定 300 步） | 1,500 | 83.47% | +5.09 pp | 6.68% | 7.11% | 2.74% |
| 单步 $`t_{\text{step}} = 10.0\text{ s}`$（固定 300 步） | 3,000 | 80.66% | +2.28 pp | 3.23% | 13.37% | 2.74% |
| `MTBI = 9 h` ($`\lambda=0.111/\text{h}`$) | 600 | 81.65% | +3.27 pp | 16.33% | 1.10% | 0.92% |
| `MTBI = 1 h` ($`\lambda=1.000/\text{h}`$) | 600 | 69.26% | -9.12 pp | 13.85% | 8.89% | 8.00% |
| `MTBI = 20 min` ($`\lambda=3.000/\text{h}`$) | 600 | 47.37% | -31.01 pp | 9.47% | 21.04% | 22.12% |
| 重启 $`R = 60\text{ s}`$ | 600 | 80.14% | +1.76 pp | 16.03% | 3.28% | 0.55% |
| 重启 $`R = 600\text{ s}`$ | 600 | 76.23% | -2.15 pp | 15.25% | 3.12% | 5.40% |
| 重启 $`R = 1{,}200\text{ s}`$（读风暴） | 600 | 72.11% | -6.27 pp | 14.42% | 2.95% | 10.52% |
| 阻塞 $`\delta = 2\text{ s}`$（异步 D2H） | 600 | 94.26% | +15.88 pp | 0.31% | 2.69% | 2.74% |
| 阻塞 $`\delta = 15\text{ s}`$（本地 NVMe） | 600 | 92.21% | +13.83 pp | 2.31% | 2.74% | 2.74% |
| 阻塞 $`\delta = 300\text{ s}`$（慢存储） | 600 | 62.18% | -16.20 pp | 31.09% | 4.00% | 2.74% |

固定步数 `--save-interval 300` 暗藏严重漂移：当算子优化将单步从 2.0 s 提速到 0.5 s 时，墙钟间隔悄悄缩至 150 s，写盘损耗升至 42.69%，ETTR 反降 25.02 pp 至 53.36%；单步拉长到 10.0 s 时又把间隔拉成 3,000 s，回滚升至 13.37%。因此生产触发优先采用墙钟周期（由 Rank 0 判定后广播决策张量，避免跨机时钟漂移引发集合通信死锁），仅在评测里程碑叠加步数触发。

对照「单因子恶化 2 倍」在同步基线（78.38%）与异步基线（$`\delta=2\text{ s}`$、$`\tau=300\text{ s}`$、95.27%）上的边际冲击（图 08）：
- **同步基线**：$`\delta \times 2`$ 冲击 -11.57 pp 居首，远大于 $`\lambda \times 2`$（-4.69 pp）与 $`R \times 2`$（-2.15 pp）；$`t_{\text{step}} \times 2`$ 因接近最优间隔反而 +4.75 pp。
- **异步基线**：主瓶颈彻底迁移，$`\delta \times 2`$ 仅 -0.64 pp，头号与次要冲击变为 $`\lambda \times 2`$（-3.91 pp）与 $`R \times 2`$（-2.61 pp），$`t_{\text{step}} \times 2`$ 影响 -1.01 pp。

未异步化前优先消灭写盘阻塞；异步化后把 D2H 从 2 s 抠到 0.5 s 边际极小，工程投入转向降故障率（[AI-05](./05-distributed-training-fault-tolerance.md)）与压重启耗时 $`R`$。

![异步化后检查点退居次因，故障率与重启接管瓶颈](assets/07-checkpoint-orchestration-ettr/fig-08.svg)

### 4.3 算例 5：五阶段演进算术与分规模选型基线

算例 5 将全部手段串在 8,192 GPU 作业上（`MTBI = 1.0 h`、200 GB/s 存储、年化满载 71.76M GPU·h）：

| 演进阶段 | $`\tau`$ (s) | ETTR | 写盘/拖慢 | 回滚损耗 | 重启损耗 | 年化有效 (M GPU·h) |
|---|---:|---:|---:|---:|---:|---:|
| S0 同步 (120 s) + DP=16 读风暴 ($`R=823.7\text{ s}`$) | 600.0 | 59.88% | 11.98% | 7.69% | 20.45% | 42.97 |
| S1 仅调 Young-Daly 周期 (仍同步 + 风暴) | 851.3 | 60.74% | 8.56% | 10.25% | 20.45% | 43.59 |
| S2 线程异步 (2 s) + 5% GIL (仍读风暴) | 150.0 | 73.78% | 1.02% + 3.07% | 1.67% | 20.45% | 52.95 |
| S3 进程去 GIL + 单副本广播 ($`R=154.0\text{ s}`$) | 150.0 | 92.57% | 1.23% | 2.01% | 4.19% | 66.43 |
| S4 Tier-2 对等内存热恢复 ($`R=122.7\text{ s}`$) | 118.7 | 93.46% | 1.58% | 1.61% | 3.35% | 67.07 |

仅调周期（S0 → S1）只涨 0.86 pp；上线线程异步（S1 → S2）涨至 73.78% 仍被读风暴与 GIL 拖住；同步消除 GIL 与读风暴（S2 → S3）单步跃升 +18.79 pp 至 92.57%，叠加 Tier-2 热恢复（S4）达 93.46%，全链路年化净增 24.10M GPU·h（约合 2,751 张满载 GPU 全年算力）。

![异步、广播与热恢复叠用，ETTR 从 59.88% 提到 93.46%](assets/07-checkpoint-orchestration-ettr/fig-09.svg)

分规模编排选型参考基线如下：

| 作业规模 | 典型 MTBI | 推荐检查点架构 | 建议墙钟周期 | 目标 $`R`$ | 目标 ETTR |
|---|---|---|---|---|---|
| 128–512 GPU | 2–16 d | 进程异步直写 Tier-3 | 15–30 min | < 5 min | > 97% |
| 1,024–4,096 GPU | 7–50 h | 进程异步 + Cached Plans + 单副本 RDMA 广播 | 5–15 min | < 3 min | > 94% |
| 8,192–16,384+ GPU | 1–6 h | 三层分层（Tier-2 $`r=2`$ + Tier-3）+ 广播 + 热重启 | Tier-2: 2–5 m / Tier-3: 15–30 m | < 2.5 min | > 90% |

## 第 5 章 · 典型故障与公开事故：重启消耗、异步并发缺陷与恢复风暴

真实训练平台的检查点事故多发于高频重启叠加人工停顿、异步线程 GIL 争抢、并发窗口重叠与跨线程内存滞留。（Llama 3 405B 419 次意外中断与 MegaScale 万卡自愈已由 [AI-05](./05-distributed-training-fault-tolerance.md) 第 5 章完整复盘，本节聚焦检查点持久化与并发缺陷本身。）

### 5.1 【公开事故】Meta OPT-175B 预训练（2021 年 11 月–2022 年 1 月）：百余台节点轮换、上百次重启与多版本检查点回滚

Meta AI 在 OPT-175B 论文中完整披露了在 992 张 80 GB A100 GPU 上历时约 2 个月预训练 175B 模型（FSDP + Megatron-LM TP，峰值 147 TFLOPS/GPU）的故障恢复记录[[9]](https://arxiv.org/abs/2205.01068)。硬件故障直接导致至少 35 次人工重启与超过 100 台宿主机轮换，结合轮换数与人工重启差值推算期间另发生 70 次以上自动硬件重启[[9]](https://arxiv.org/abs/2205.01068)。每次人工重启都要暂停作业、逐机诊断隔离再从最近检查点重载，拉长重启耗时 $`R`$；同时训练多次出现 Loss 发散（伴随动态 loss scalar 跌零与末层激活 $`L_2`$ 范数突刺），迫使团队调低学习率并回滚至更早的健康检查点[[9]](https://arxiv.org/abs/2205.01068)。该实践直接奠定两条准则：诊断隔离与重载全自动化以压缩 $`R`$，以及 Tier-3 至少保留 3–5 份不可变历史版本应对数值发散与静默损坏（见 [AI-06](./06-stragglers-silent-corruption.md)）。

### 5.2 【厂商公告】Meta 与 Crusoe 1,856 张 H200 异步 DCP 实测（2025 年 4 月）：线程模式 GIL 拖慢与 436 秒长尾持久化

2025 年 4 月 30 日，Meta 与 Crusoe 团队在 PyTorch 官方博客公布了 Crusoe 2K H200 集群 1,856 卡规模训练 Llama 3 70B（TorchTitan）的异步 DCP 剖析[[13]](https://pytorch.org/blog/6x-faster-async-checkpointing/)。启用默认线程异步后，GPU D2H 暂存阻塞虽已压至 0.78 s，但训练吞吐在暂存结束后仍出现持续二次下跌，单次后台处理长达约 436 s（首次无缓存保存计划时尤为明显）[[13]](https://pytorch.org/blog/6x-faster-async-checkpointing/)。根因在于后台线程的分布式元数据集合通信与上传持续与主训练线程争抢 CPython GIL，抑制 GPU kernel 发射，同时每轮重算保存计划拉长了后台窗口。启用缓存保存计划（Cached Save Plans）并切为进程模式去 GIL 后，后台耗时从约 436 s 降至约 67 s（约 6.5 倍提速），GPU 阻塞保持 0.78 s，吞吐峰值跌落从 315 tps 收窄至 372 tps（基准约 700 tps），受压窗口缩至约 1 分钟后迅速回到满速[[13]](https://pytorch.org/blog/6x-faster-async-checkpointing/)。

### 5.3 【公开事件·审计报告】PyTorch DCP `async_save` 三类并发与内存滞留缺陷（Issue #123447、#187996 / PR #191558、#207723，2024–2026 年）

2024 至 2026 年，PyTorch 仓库围绕 `torch.distributed.checkpoint.async_save` 暴露了三起互补的一手工程缺陷：

1. **共用进程组引发集合通信死锁（Issue `#123447`，2024 年 4 月）**：调用 `async_save` 后主线程执行 `dist.barrier()` 直接挂死，源于后台线程与主训练线程共用默认进程组违反通信域线程安全；为异步保存创建独立专用进程组可缓解[[19]](https://github.com/pytorch/pytorch/issues/123447)。
2. **跨线程释放暂存缓冲触发 AArch64 内存滞留（Issue `#187996` / PR `#191558`，2026 年 6–7 月，截至 2026 年 12 月 Issue 仍未关闭）**：GB200（AArch64）节点上 `TestDTensorStateDictStager.test_async_save_no_memory_leak` 失败，Issue 讨论将根因指向 `mimalloc` 跨线程释放不缩减已提交内存行为[[21]](https://github.com/pytorch/pytorch/issues/187996)；候选修复 PR `#191558`（未合入，已于 2026 年 10 月因长期未更新自动关闭）指出 CPU 暂存缓冲由主调用线程分配、最终引用却由上传工作线程释放，导致 AArch64 分配器每次保存滞留约一份完整暂存缓冲（测试实测增长 662–680 MiB），长周期运行下可能引发 RSS 持续增长直至 OOM[[22]](https://github.com/pytorch/pytorch/pull/191558)。
3. **重叠 `async_save` 引发元数据交错与静默损坏（Issue `#207723`，2026 年 12 月）**：默认线程模式下若上一次保存未完成便触发第二次 `async_save`，即便已建独立进程组，两次调用仍在同一组上交错执行集合通信，按时序造成挂死、Gloo 消息长度中止，或两份 `Future` 均报成功但首个检查点元数据混入第二次保存的 Rank 1 条目导致加载失败[[20]](https://github.com/pytorch/pytorch/issues/207723)。维护者明确确认并发多路保存既争内存又争存储带宽，不应放行重叠[[20]](https://github.com/pytorch/pytorch/issues/207723)。

### 5.4 【示意】千节点异步间隔越过落盘窗叠加 DP 读风暴的级联失稳推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/07.py` 算例 1、2 与 4）。某 1,024 节点（8,192 GPU、16 个 DP 副本组）预训练作业，检查点 4.0 TiB（每副本节点 64.0 GiB），挂载 200 GB/s 共享存储。因 `MTBI` 跌至 `1.0 h`，同步 120 s 写盘使 ETTR 跌至 59.88%，团队仓促开启线程异步并将间隔压至 70 s，却未加串行门控也未改加载路径：

1. **触发（重叠与崩溃）**：后台落盘实耗 $`T_{\text{persist}} = 120\text{ s}`$，第 70 s 二次 `async_save` 抢跑使单机暂存翻倍至 128.0 GiB，GIL 拖慢叠加集合通信交错触发 Gloo 中止，制造额外软件中断。
2. **放大（64 TiB 读风暴）**：自动重启后 16 个 DP 副本同时直读共享存储，有效带宽折损至 100 GB/s（$`\eta=0.50`$），加载耗 703.7 s（总 $`R=823.7\text{ s}`$），单重启吃掉 20.45% 有效时间，全链路 ETTR 锁在 73.78% 以下。
3. **止损与根治**：应急先加 `if ckpt_future and not ckpt_future.done(): skip` 串行门控并将间隔调回 150 s（$`1.25 \times 120\text{ s}`$）；中期切进程隔离去 GIL 并上线单副本读加 4 跳 RDMA 广播（加载压至 30.7 s、$`R=150.7\text{ s}`$），ETTR 跃至 92.65%（表 5 阶段 S3 预留约 3.3 s 协调余量取 $`R=154.0\text{ s}`$ 时为 92.57%）；长期在宿主可用内存（1,598 GiB > 64 × 6.6 = 422.4 GiB）内启用 $`r=2`$ Tier-2 对等内存复制，单机故障加载压至 2.7 s，ETTR 稳守 93.46%。

## 第 6 章 · Runbook：检查点编排与 ETTR 排障清单

以下 12 条检查项面向千卡至万卡训练集群；变更规模、故障率或存储带宽后先运行 `python3 calc/07.py` 重算基线。

- [ ] **1. 校验同步阻塞比值 $`\delta/M`$**：统计近 24 h 实测 `MTBI` 与单次阻塞 `delta`，运行 `python3 calc/07.py` 核对 `delta / M`。同步写若 `delta / M > 0.05`，立刻规划切换两阶段异步，不要仅靠拉长同步周期硬撑。
- [ ] **2. 核查持久化窗口下界，阻断重叠 `async_save`**：用 PromQL `histogram_quantile(0.95, sum by (le) (rate(train_ckpt_persist_duration_seconds_bucket[6h])))` 取 `T_persist_p95`。若墙钟间隔 `tau < 1.25 * T_persist_p95`，立刻调大间隔并加 `if prev_future and not prev_future.done(): skip_and_alert()` 串行门控（规避 Issue `#207723`）。
- [ ] **3. 将固定步数存盘改为墙钟时间触发**：执行 `grep -E 'save[-_]interval|ckpt' train.sh` 检查配置；单步时间 `t_step` 波动超 `±30%` 时切换为「Rank 0 墙钟判定 + `dist.broadcast` 同步」触发，防止算子提速导致过频写盘或慢步拉长回滚。
- [ ] **4. 排查异步落盘期的后台 GIL 拖慢**：对比暂存后 `0–120 s` 窗口步时 `avg_over_time(train_step_time_seconds[2m])` 与稳态基线。若步时持续抬升 `> 3%`，确认是否处于线程模式；切进程隔离模式（PyTorch DCP 进程模式或 NVRx `PersistentAsyncCaller`）并开启 Cached Save Plans。
- [ ] **5. 验证异步专用通信进程组隔离**：审计代码确认 `dcp.async_save(..., process_group=ckpt_pg)` 使用独立 `gloo` 组而非默认训练组；若 `dist.barrier()` 在保存后挂死，立刻拆分进程组（Issue `#123447`）。
- [ ] **6. 监控主机内存水线与跨次保存 RSS 斜率**：执行 `kubectl top node` 并查 `node_memory_MemAvailable_bytes` 与 `process_resident_memory_bytes`。可用 Host RAM 低于 `2 * node_shard_size + 256 GiB`（Tier-2 GPU 内存盘低于 `6.6 * node_shard_size`）即扩容或下沉本地 NVMe；连续 5 次 `async_save` 后 RSS 单调阶梯上涨且不回落，优先排查 AArch64 跨线程释放滞留（Issue `#187996` / PR `#191558`）。
- [ ] **7. 审计恢复读放大倍数与共享存储有效带宽**：计算重启日志中 `total_storage_read_bytes / logical_ckpt_bytes` 与有效吞吐。读放大 `> 1.5` 或有效读带宽低于标称 `50%` 且加载 `> 60 s` 时，启用单副本读加 RDMA 树广播，并改由 Rank 0 单点读 `.metadata` 广播。
- [ ] **8. 校验原子提交协议与历史版本保留数**：执行 `ls -la <ckpt_root>` 确认写入走 `.tmp` 临时目录加原子 `rename`、恢复只认 `LKG` 指针文件而非按时间取最新目录；核对远端至少保留最近 `3` 个完整历史 LKG 版本。
- [ ] **9. 核查 Tier-2 对等副本拓扑反亲和性**：导出本地/对等检查点 `peer_map` 并比对 `kubectl get nodes -L topology.kubernetes.io/rack`；若主备节点落于同一机柜或同 ToR 交换机，按机柜标签重新打散配对。
- [ ] **10. 演练跨并行拓扑重切分恢复（Resharding）**：大作业开训前在测试集群对 DCP `.distcp` 或 DeepSpeed Universal 检查点做降容 10% 节点加载演练；加载报错或耗时超常态 2 倍即在上线前补齐转换流程。
- [ ] **11. 周度拆解线上 ETTR 四段占比**：按第 4.1 节恒等式对账 `ETTR`、`L_ckpt`、`L_bg`、`L_rollback`、`L_restart` 与 `Q`。`ETTR < 90%` 时直击最大项：`L_ckpt + L_bg > 3%` 治进程异步、`L_rollback > 3%` 加密频次或上 Tier-2、`L_restart > 5%` 治读风暴与初始化、`Q > 3%` 调热备水位（[AI-05](./05-distributed-training-fault-tolerance.md)）。
- [ ] **12. 校验恢复后的数据游标与首步收敛**：每次续训重启前 `10` 步自动核对 Resumable DataLoader 样本哈希/步号连续性及首步 Loss 相对故障前差值；若 Loss 跳变超 `3σ` 或游标回退重复消费，立即暂停排查迭代器状态是否漏入 `state_dict`。

## 延伸阅读

- 📎 [AI-05｜大规模训练运维｜大规模分布式训练容错：NCCL 挂起、弹性重配置、健康预检与坏卡自动隔离](./05-distributed-training-fault-tolerance.md)：串联 MTBI 算术、热备池排队等待与坏卡自愈控制面，对应 ETTR 公式里的故障率 $`\lambda`$ 与队列等待 $`Q`$。
- 📎 [AI-06｜大规模训练运维｜掉队节点、降频与静默数据损坏：木桶效应放大、SDC 检出与在线巡检](./06-stragglers-silent-corruption.md)：慢卡拖长单步时间 $`t_{\text{step}}`$ 与加载尾延迟，以及静默损坏如何倒逼多版本检查点回滚。
- 📎 [AI-08｜大规模训练运维｜训练数据供给与后训练编排：DataLoader 饥饿、RLHF/RLVR 异步生成-训练耦合与长尾步](./08-training-data-pipeline-posttrain.md)：承接 Resumable DataLoader 状态一致性与后训练异步架构中的权重同步与状态持久化。
- 📎 [SYS-19｜AI 系统｜AI 存储与 Checkpoint 工程：数据供给瓶颈、GPUDirect Storage 与百 GB 秒级落盘](https://zyaochen.github.io/sre-system/19-ai-storage-checkpoint/)：单机 Linux 存储栈、GPUDirect Storage（GDS）PCIe P2P 零拷贝与 Lustre/`3FS` 并行文件系统内部工程。
- 📎 [CTL-19｜算力与流量护栏｜训练作业控制：慢节点检测、Checkpoint 间隔的 Young/Daly 公式与自动重启预算](https://zyaochen.github.io/sre-control/19-training-job-control/)：从反馈控制环视角剖析步级控制、Young-Daly 闭环自适应与自动重启熔断预算。
- 📎 [FAC-18｜AI 设施｜GPU 机群硬件故障统计：公开训练报告中的中断来源、故障率与备机比例](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)：万卡集群硬件故障分布、器件失效率与机房物理层 RMA 周期。
- 📎 [DATA-18｜AI 数据底座｜超大规模对象存储与缓存加速：纠删码重建带宽、强一致元数据、前缀限流与 JuiceFS/Alluxio 预热](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)：Tier-3 远端对象存储前缀限流、元数据扩展性与缓存预热底座。
- 📎 [NET-18｜AI 基础设施｜AI 负载改写网络：集合通信原语、同步屏障与 Scale-Up/Scale-Out 双平面](https://zyaochen.github.io/sre-network/18-ai-collective-traffic/)：支撑单副本树状广播与对等内存复制的 RDMA 集合通信平面特征。

## 参考文献

[1] John W. Young. A first order approximation to the optimum checkpoint interval. Communications of the ACM, 17(9):530–531 (1974) [https://doi.org/10.1145/361147.361115](https://doi.org/10.1145/361147.361115)

[2] J. T. Daly. A higher order estimate of the optimum checkpoint interval for restart dumps. Future Generation Computer Systems, 22(3):303–312 (2006) [https://doi.org/10.1016/j.future.2004.11.016](https://doi.org/10.1016/j.future.2004.11.016)

[3] Jayashree Mohan, Amar Phanishayee, Vijay Chidambaram. CheckFreq: Frequent, Fine-Grained DNN Checkpointing. USENIX FAST '21 (2021) [https://www.usenix.org/conference/fast21/presentation/mohan](https://www.usenix.org/conference/fast21/presentation/mohan)

[4] Assaf Eisenman, Kiran Kumar Matam, Steven Ingram, Dheevatsa Mudigere, Raghuraman Krishnamoorthi, Krishnakumar Nair, Misha Smelyanskiy, Murali Annavaram. Check-N-Run: a Checkpointing System for Training Deep Learning Recommendation Models. USENIX NSDI '22 (2022) [https://www.usenix.org/conference/nsdi22/presentation/eisenman](https://www.usenix.org/conference/nsdi22/presentation/eisenman)

[5] Zhuang Wang, Zhen Jia, Shuai Zheng, Zhen Zhang, Xinwei Fu, T. S. Eugene Ng, Yida Wang. GEMINI: Fast Failure Recovery in Distributed Training with In-Memory Checkpoints. ACM SOSP '23, pp. 364–381 (2023) [https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints](https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints)

[6] Ziheng Jiang, Haibin Lin, Yinmin Zhong, et al. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. USENIX NSDI '24, arXiv:2402.15627 (2024) [https://arxiv.org/abs/2402.15627](https://arxiv.org/abs/2402.15627)

[7] Meta Llama Team. The Llama 3 Herd of Models. arXiv:2407.21783 (2024) [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[8] Apostolos Kokolis, Michael Kuchnik, John Hoffman, et al. Revisiting Reliability in Large-Scale Machine Learning Research Clusters. arXiv:2410.21680 (2025) [https://arxiv.org/abs/2410.21680](https://arxiv.org/abs/2410.21680)

[9] Susan Zhang, Stephen Roller, Naman Goyal, et al. OPT: Open Pre-trained Transformer Language Models. arXiv:2205.01068 (2022) [https://arxiv.org/abs/2205.01068](https://arxiv.org/abs/2205.01068)

[10] Avinash Maurya, Robert Underwood, M. Mustafa Rafique, Franck Cappello, Bogdan Nicolae. DataStates-LLM: Lazy Asynchronous Checkpointing for Large Language Models. ACM HPDC '24, arXiv:2406.10707 (2024) [https://arxiv.org/abs/2406.10707](https://arxiv.org/abs/2406.10707)

[11] PyTorch Authors. Distributed Checkpoint (`torch.distributed.checkpoint`). PyTorch Stable Documentation (2026) [https://docs.pytorch.org/docs/stable/distributed.checkpoint.html](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)

[12] PyTorch Authors. Asynchronous Saving with Distributed Checkpoint (DCP). PyTorch Tutorials (2026) [https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)

[13] Less Wright, Meet Vadakkanchery, Saurabh Mishra, et al. 6x faster Async Checkpointing in PyTorch, using Cached Plans, no GIL contention. PyTorch Blog (2025) [https://pytorch.org/blog/6x-faster-async-checkpointing/](https://pytorch.org/blog/6x-faster-async-checkpointing/)

[14] NVIDIA. Async Checkpointing Usage Guide — nvidia-resiliency-ext Documentation (2026) [https://nvidia.github.io/nvidia-resiliency-ext/checkpointing/async/usage_guide.html](https://nvidia.github.io/nvidia-resiliency-ext/checkpointing/async/usage_guide.html)

[15] NVIDIA. Local Checkpointing Usage Guide — nvidia-resiliency-ext Documentation (2026) [https://nvidia.github.io/nvidia-resiliency-ext/checkpointing/local/usage_guide.html](https://nvidia.github.io/nvidia-resiliency-ext/checkpointing/local/usage_guide.html)

[16] Google Cloud. Train large-scale machine learning models on GKE with Multi-Tier Checkpointing. Google Cloud Documentation (2026) [https://docs.cloud.google.com/kubernetes-engine/docs/how-to/machine-learning/training/multi-tier-checkpointing](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/machine-learning/training/multi-tier-checkpointing)

[17] Google Orbax Authors. Asynchronous Checkpointing — Orbax Documentation (2026) [https://orbax.readthedocs.io/en/latest/guides/checkpoint/async_checkpointing.html](https://orbax.readthedocs.io/en/latest/guides/checkpoint/async_checkpointing.html)

[18] Microsoft DeepSpeed Team. Universal Checkpointing with DeepSpeed: A Practical Guide. DeepSpeed Tutorials (2025) [https://www.deepspeed.ai/tutorials/universal-checkpointing/](https://www.deepspeed.ai/tutorials/universal-checkpointing/)

[19] PyTorch Contributors. Issue #123447: `dist.barrier()` hangs after calling `async_save`. GitHub (2024) [https://github.com/pytorch/pytorch/issues/123447](https://github.com/pytorch/pytorch/issues/123447)

[20] PyTorch Contributors. Issue #207723: [DCP] Overlapping `async_save` calls in thread mode interleave their collectives (hang, gloo abort, or checkpoints that don't load). GitHub (2026) [https://github.com/pytorch/pytorch/issues/207723](https://github.com/pytorch/pytorch/issues/207723)

[21] PyTorch Contributors. Issue #187996: `TestDTensorStateDictStager.test_async_save_no_memory_leak` fails on GB200. GitHub (2026) [https://github.com/pytorch/pytorch/issues/187996](https://github.com/pytorch/pytorch/issues/187996)

[22] PyTorch Contributors. Pull Request #191558: [dcp] Fix async checkpoint memory retention by releasing staged data on the caller thread. GitHub (2026) [https://github.com/pytorch/pytorch/pull/191558](https://github.com/pytorch/pytorch/pull/191558)

---

上一篇：[AI-06｜大规模训练运维｜掉队节点、降频与静默数据损坏：木桶效应放大、SDC 检出与在线巡检](./06-stragglers-silent-corruption.md) · [目录](./README.md) · 下一篇：[AI-08｜大规模训练运维｜训练数据供给与后训练编排：DataLoader 饥饿、RLHF/RLVR 异步生成-训练耦合与长尾步](./08-training-data-pipeline-posttrain.md)
