# AI-08｜大规模训练运维｜训练数据供给与后训练编排：DataLoader 饥饿、RLHF/RLVR 异步生成-训练耦合与长尾步

> **一句话**：大规模训练进入百卡预训练与后训练强化学习（RLHF/RLVR）阶段后，算力损耗从核函数计算转向两端的供给与编排：预训练端由对象存储小文件限流、浅预取队列抖动与续读漂移吞噬 MFU 与正确性；后训练端则因自回归 Rollout 重尾输出、同步屏障木桶效应、百 GB 权重同步与共置显存切换，让超八成生成算力空转或触发静默挂起与 OOM。
>
> 🎯 **这篇文档解决什么问题**：大规模训练与后训练集群有四个反直觉现象。聚合读带宽仅 4.47 GB/s、远未打满网卡与磁盘，640 卡作业却触发 S3 503 限流；平均数据加载 1.08 s 低于 GPU 步时 1.20 s，浅预取队列在 3% 限流毛刺下仍吃掉 6.8 个百分点 MFU；启用有状态 DataLoader 续训后日志零报错、游标正常推进，样本排列却静默偏离基线；切入长思维链 RLVR 后，64 条并行轨迹里 63 条在干等 1 条长尾，且共置唤醒或超长轨迹回传稍有疏漏即引发乱码、死锁或 180 GB 卡 OOM。
>
> 使用方式：第 1 章讲 DataLoader 饥饿、有界预取队列与小文件前缀限流；第 2 章对比有状态续读与弹性供给；第 3 章量化同步长尾气泡、Partial Rollout 与异步陈旧度；第 4 章比较权重同步路径、vLLM Sleep Mode 与共置/分离选型；第 5 章复核三组开源缺陷与一组推演。值班排障可直翻第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **数据供给毛刺会击穿表面充裕的平均带宽**：大规模深度学习集群依赖 DSI 管线托管 EB 级语料并以每秒数十 TB 速率喂数[[1]](https://arxiv.org/abs/2108.09373)；Google 对超 200 万个 ML 作业的分析表明输入管线普遍受限，Plumber 修复误配管线最高加速 47×[[2]](https://arxiv.org/abs/2111.04131)。`calc/08.py` 仿真显示，即便均值加载（1.08 s）低于 GPU 步时（1.20 s），叠加 3% 的 4.0 s 限流退避后，队列 $`Q=2`$ 仍将有效 MFU 从 48.0% 压至 41.2%（损失 6.8 个百分点），扩至 $`Q=16`$ 才将等待压到 2.4%（MFU 46.9%）；640 卡直读 128 KiB 小文件聚合带宽仅 4.47 GB/s，请求率却达 34,133.3 req/s（超 S3 单前缀 11,000 GET/s 基准 3.1 倍[[3]](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html)），打包为 64 MiB 顺序分片可压低 512 倍至 66.7 req/s。
- **断点续读漏存排列或 RNG 状态会制造静默样本漂移**：PyTorch 原生 `DataLoader` 无状态[[4]](https://docs.pytorch.org/docs/stable/data.html)，即便改用 TorchData `StatefulDataLoader`[[5]](https://meta-pytorch.org/data/main/torchdata.stateful_dataloader.html)，社区仍在 2026 年复现漏存 `epoch` 致回放首轮排列[[17]](https://github.com/huggingface/accelerate/issues/4195)、未迭代重存丢位[[18]](https://github.com/meta-pytorch/data/issues/1555)及共享 `Generator` 改写序列[[19]](https://github.com/meta-pytorch/data/issues/1561)；跨卡数弹性续训（如 24→16 卡）需转向算术分片或 CPU/GPU 解耦流水线[[6]](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/elastic_determinism.html)[[7]](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/fast_resumption.html)[[8]](https://docs.ray.io/en/latest/data/internals.html)。
- **重尾长思维链使同步 RLVR 七成以上生成算力空转**：后训练进入 DeepSeek-R1 式规则验证（RLVR / GRPO）后[[10]](https://arxiv.org/abs/2501.12948)，同批轨迹呈重尾分布。中位数 1,024 Token、上限 32,768 Token 的 10,000 次仿真中，64 条轨迹同步等待吞掉 69.9%–86.8% 算力（典型 CoT 对数正态 $`\sigma=1.0`$ 气泡 83.3%，$`N=256`$ 达 89.6%）；Kimi k1.5 式 Partial Rollout（2,048–4,096 Token 截断）[[11]](https://arxiv.org/abs/2501.12599)将气泡压至 41.7%–63.1%（提速 2.22×–3.51×），全异步系统 AReaL 最高测得 2.77× 端到端加速[[13]](https://arxiv.org/abs/2505.24298)。
- **权重同步路径与共置休眠决定切换损耗与双端显存安全**：Llama 3.1 70B（BF16 141.11 GB / 131.42 GiB）走 S3 检查点中转耗 26.81 s（相对 60 s 推训主体外加同步总步长占 30.9%），RDMA NCCL 广播压至 3.15 s（5.0%），共置 HybridFlow 3D-HybridEngine NVLink 重分片仅 0.74 s（1.2%）[[9]](https://arxiv.org/abs/2409.19256)。共置 80 GiB HBM 卡直接常驻双引擎以 118.86 GiB OOM，vLLM Sleep Mode Level 2 与分步唤醒将训练期残留显存压至 1.40 GiB、主机缓冲约 2.0 GiB[[15]](https://docs.vllm.ai/en/stable/features/sleep_mode/)[[16]](https://vllm.ai/blog/2025-10-26-sleep-mode)（旧版 vLLM 曾漏备份非参数缓冲致唤醒乱码，需升级至修复版本或手动回填[[20]](https://github.com/vllm-project/vllm/issues/16564)）。
- **长周期 Agent 强化学习把显存天花板传回训练端 Logits**：多轮 Agent 轨迹达 32K–65K Token、词表 248,320 时，训练端全量 `[seq_len, vocab]` 转 FP32 单张量即占 30.3–60.6 GiB（叠梯度 121 GiB），令 178.34 GiB B200 在 ZeRO-3、micro-batch 1 下 OOM[[22]](https://github.com/OpenRLHF/OpenRLHF/issues/1422)。

本篇贯通全书四维：算力与拓扑量化喂数带宽与推训卡池对 MFU 和 ETTR 的约束；时延与显存拆解预取队列、重尾步长、Sleep Mode 双水位与大词表 Logits；正确性与韧性覆盖续读确定性、Level 2 缓冲保护、微批归零死锁与陈旧度护栏；效能与经济性以有效生成利用率与同步占比取代原始吞吐。对象存储与数据湖见 [DATA-18](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)、[DATA-19](https://zyaochen.github.io/sre-data/19-lakehouse-training-data/)，单节点 I/O 见 [SYS-19](https://zyaochen.github.io/sre-system/19-ai-storage-checkpoint/)，检查点承接 [AI-07](./07-checkpoint-orchestration-ettr.md)，推理队列衔接 [AI-09](./09-inference-queueing-kv-memory.md)。

![训练数据与后训练编排在四个节点拖垮集群有效算力](assets/08-training-data-pipeline-posttrain/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 数据供给边界 | 带宽未满为何 503 与饥饿，预取队列设多深 | 步时双约束、有界队列、S3 前缀与分片 | `calc/08.py`、PyTorch Profiler |
| 第 2 章 · 续读与弹性供给 | 重启为何样本漂移，改卡数如何一致续训 | 续读三缺口、算术分片、Ray Data 背压 | TorchData、Streaming、Ray Data |
| 第 3 章 · 后训练长尾步 | 同步 Rollout 为何空转八成，截断与异步怎么选 | 重尾顺序统计、Partial Rollout、陈旧度 $`\eta`$ | `calc/08.py`、轨迹长度直方图 |
| 第 4 章 · 耦合与内存编排 | 权重同步选 S3/RDMA 还是 NVLink，休眠防 OOM | 3D-HybridEngine、vLLM Sleep L1/L2 | `calc/08.py`、NCCL/显存剖析 |
| 第 5 章 · 典型故障案例 | 开源框架在续读、唤醒、多机与长轨迹如何出事 | 游标漂移、缓冲丢失、微批归零、Logits OOM | GitHub 复现、`py-spy`、分配器日志 |
| 第 6 章 · Runbook | 遇数据饥饿、长尾步或静默挂起先查什么 | 12 条量化检查项、阈值与止损处置 | `python3 calc/08.py`、PromQL |

## 第 1 章 · 训练数据供给的物理边界：DataLoader 饥饿、预取排队与对象存储小文件限流

千卡集群里最易被低估的算力流失不在集合通信调优，而在喂数管线。一旦数据侧单步耗时超过 GPU 计算步时，Tensor Core 便周期性停步；更隐蔽的是，平均数据加载耗时看似充裕，生产里的解码重尾与对象存储限流毛刺依然会反复掏空浅预取队列，持续剥离 6–15 个百分点有效 MFU。

### 1.1 稳态 MFU 折损与生产集群的喂数现状

同步分布式训练中，每步墙钟时间由计算与数据供给的较慢者决定。记无等待单步计算耗时为 $`T_{\text{comp}}`$、理想基线为 $`\text{MFU}_0`$，稳态数据耗时为 $`T_{\text{data}}`$，则实际步时、等待占比与有效 MFU 满足：

$$T_{\text{step}} = \max(T_{\text{comp}}, T_{\text{data}}), \qquad \text{MFU}_{\text{eff}} = \text{MFU}_0 \cdot \frac{T_{\text{comp}}}{T_{\text{step}}}, \qquad f_{\text{wait}} = \frac{T_{\text{step}} - T_{\text{comp}}}{T_{\text{step}}}$$

在 $`T_{\text{data}} / T_{\text{comp}} \le 1.0`$ 区间，异步加载被计算完全掩盖；越过 1.0 后，多出的每毫秒都直接转化为同步空等。以 `calc/08.py` 设 $`\text{MFU}_0 = 48.0\%`$、$`T_{\text{comp}} = 1.20\text{ s}`$ 扫描比值 $`r = T_{\text{data}} / T_{\text{comp}}`$：

| 比值 $`T_{\text{data}} / T_{\text{comp}}`$ | 数据耗时 $`T_{\text{data}}`$ (s) | 实际步时 $`T_{\text{step}}`$ (s) | GPU 等待占比 | 有效 MFU | MFU 损失 (百分点) |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.60 | 1.20 | 0.0% | 48.0% | 0.0 |
| 0.80 | 0.96 | 1.20 | 0.0% | 48.0% | 0.0 |
| 1.00 | 1.20 | 1.20 | 0.0% | 48.0% | 0.0 |
| 1.15 | 1.38 | 1.38 | 13.0% | 41.7% | 6.3 |
| 1.35 | 1.62 | 1.62 | 25.9% | 35.6% | 12.4 |
| 1.60 | 1.92 | 1.92 | 37.5% | 30.0% | 18.0 |
| 2.00 | 2.40 | 2.40 | 50.0% | 24.0% | 24.0 |
| 2.50 | 3.00 | 3.00 | 60.0% | 19.2% | 28.8 |

比值仅超出 15%（1.38 s）就会造成 13.0% 等待与 6.3 个百分点 MFU 损失；若因视频解码或远端拥堵升至 2.40 s（2.0×），有效 MFU 直接掉到 24.0%。Zhao 等人对 Meta 数据存储与摄取（DSI）管线的实证研究指出，超大规模训练集群需托管 EB 级语料并以每秒数十 TB 的聚合吞吐持续供数，存储与摄取已成为与算力并重的核心瓶颈[[1]](https://arxiv.org/abs/2108.09373)。Kuchnik 等人在 Plumber 中分析了 Google 数据中心超过 200 万个 ML 作业，证实大量训练任务受输入管线制约，针对五类典型管线修复误配后最高取得 47× 加速[[2]](https://arxiv.org/abs/2111.04131)。

### 1.2 均值假象：有界预取队列在 3% 限流抖动下的饥饿动力学

线上排障常误用平均数据耗时判定无瓶颈。PyTorch `torch.utils.data.DataLoader` 默认参数保守：`num_workers=0`、`pin_memory=False`、`prefetch_factor=None`（仅在 `num_workers > 0` 时默认为 `2`）、`persistent_workers=False`、`drop_last=False`[[4]](https://docs.pytorch.org/docs/stable/data.html)。`num_workers=0` 时加载在主进程串行执行（等价预取深度 $`Q=0`$）；即便开启多 Worker，若受限于 CPU 或内存仅保留浅队列（$`Q = \text{prefetch\_factor} \times \text{num\_workers} = 2\text{ 或 }4`$），仍顶不住偶发 I/O 尖刺。

`calc/08.py` 以 20,000 步离散事件仿真（`seed=42`，扣除前 500 步预热）检验队列深度：设 $`T_{\text{comp}} = 1.20\text{ s}`$、基线 MFU 48.0%；单批常规加载耗时服从均值 1.08 s（名义余量 10%）、$`\sigma=0.65`$ 的对数正态分布，叠加 3% 概率的 4.0 s 对象存储 `503 SlowDown` 退避。叠加后单批实测均值 1.206 s、P99 达 5.41 s。有界队列（$`Q > 0`$）的递归事件关系为：

$$t^{\text{prod}}_k = \max\!\left(t^{\text{prod}}_{k-1},\; t^{\text{gpu\_start}}_{k-Q}\right) + d_k, \qquad t^{\text{gpu\_start}}_k = \max\!\left(t^{\text{gpu\_end}}_{k-1},\; t^{\text{prod}}_k\right)$$

队列满时生产者被迫停等，队列被 5.41 s 毛刺掏空时 GPU 立停，且同步训练中任意 1 个 Rank 饥饿都会借 AllReduce 屏障拖住全群（慢节点放大机制见 [AI-06](./06-stragglers-silent-corruption.md) 与 [NET-18](https://zyaochen.github.io/sre-network/18-ai-collective-traffic/)）。不同队列深度 $`Q`$ 的稳态仿真结果如下：

| 预取队列深度 $`Q`$（批次数） | 实测均值 I/O (s) | P99 I/O (s) | 稳态步时 (s) | 触发等待步占比 | 稳态等待时间占比 | 有效 MFU |
|---:|---:|---:|---:|---:|---:|---:|
| 0（同步主进程） | 1.206 | 5.41 | 2.404 | 100.0% | 50.1% | 24.0% |
| 2 | 1.206 | 5.41 | 1.397 | 16.0% | 14.1% | 41.2% |
| 4 | 1.206 | 5.41 | 1.309 | 9.4% | 8.3% | 44.0% |
| 8 | 1.206 | 5.41 | 1.259 | 5.2% | 4.7% | 45.8% |
| 16 | 1.206 | 5.41 | 1.229 | 2.7% | 2.4% | 46.9% |
| 32 | 1.206 | 5.41 | 1.215 | 1.5% | 1.2% | 47.4% |

无预取（$`Q=0`$）使步时翻倍至 2.404 s，有效 MFU 折半到 24.0%；浅队列 $`Q=2`$ 仍有 16.0% 的步触发等待（时间占比 14.1%），有效 MFU 停在 41.2%，比 48.0% 净损 6.8 个百分点；加深至 $`Q=4, 8, 16`$ 后 MFU 逐级回升至 44.0%、45.8%、46.9%（此时等待降至 2.4%、平均步时 1.229 s）；再翻倍到 $`Q=32`$ 仅多收回 0.5 个百分点（47.4%、等待 1.2%），内存开销却翻倍。

工程经验上，队列深度至少覆盖单次毛刺消费批数 $`\lceil T_{\text{spike}} / T_{\text{comp}} \rceil`$ 并留 2×–3× 余量（本例取 $`Q=12\text{–}16`$），同时核算宿主机内存：单批解压张量 1.5 GiB、8 卡节点各持 $`Q=16`$ 批锁页内存（`pin_memory=True`）即占 192 GiB 不可换出内存，叠加写时复制与异步检查点易触发宿主机 OOM（[SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)、[AI-07](./07-checkpoint-orchestration-ettr.md)）。此外，未开 `persistent_workers=True` 会在每轮结尾重建全部 Worker 进程，周期性制造饥饿槽口[[4]](https://docs.pytorch.org/docs/stable/data.html)。

![浅预取队列在 3% 限流抖动下仍吃掉 6.8 个百分点 MFU](assets/08-training-data-pipeline-posttrain/fig-02.svg)

### 1.3 对象存储前缀限流算术：为什么 4.47 GB/s 就触发 503 SlowDown

限流毛刺最常见的源头，是多模态或图文语料以「单样本一文件」散存在同一对象存储前缀下，再由数百张 GPU 随机 `GET`。AWS 官方文档指出，Amazon S3 对单个已分区前缀支持至少 3,500 req/s 的写请求或 11,000 req/s 的 `GET/HEAD` 请求（历史基准为 5,500 GET/s），流量攀升会自动分区扩容，但拆分完成前会返回 `503 SlowDown` 迫使客户端退避重试[[3]](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html)（对象存储分区与缓存预热详见 [DATA-18](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)）。

用 `calc/08.py` 对比三种对象粒度：设每卡每步 64 样本、步时 1.20 s、单条压缩样本 128 KiB。64 卡时吞吐 3,413.3 samples/s、带宽 0.45 GB/s；扩至 640 卡时聚合读带宽仍仅 4.47 GB/s，但每秒请求率分化出三个数量级：

| 数据存储布局 | 单对象样本数 | 64 卡 QPS (req/s) | 640 卡 QPS (req/s) | 640 卡相对 S3 11k 倍数 | 640 卡最少独立前缀数 |
|---|---:|---:|---:|---:|---:|
| 原始随机小文件（128 KiB/对象） | 1 | 3,413.3 | 34,133.3 | 3.10× | 4 |
| 中等分片（4 MiB/对象） | 32 | 106.7 | 1,066.7 | 0.10× | 1 |
| 标准顺序分片（64 MiB/对象） | 512 | 6.7 | 66.7 | 0.01× | 1 |

640 卡直读 128 KiB 小文件制造 34,133.3 req/s，超 S3 单前缀 11,000 GET/s 基准 3.1 倍（至少需 4 个独立热前缀分摊），同时大量小请求叠加元数据查找与首字节抖动。合并为 4 MiB 分片（32 样本）即可将 640 卡 QPS 降至 1,066.7 req/s；按主流 WebDataset / MDS / Parquet 惯例打成 64 MiB 顺序分片（512 样本），请求率直接压低 512 倍至 66.7 req/s，同时获得顺序大块读吞吐优势（语料格式与小文件合并见 [DATA-19](https://zyaochen.github.io/sre-data/19-lakehouse-training-data/)）。

![128 KiB 随机小文件请求率超 S3 单前缀基准 3.1 倍](assets/08-training-data-pipeline-posttrain/fig-03.svg)

## 第 2 章 · 有状态断点续读与弹性数据供给：游标一致性、跨卡数复现与 CPU/GPU 解耦

解决吞吐抖动后，百卡训练下一关是故障重启与弹性扩缩的数据正确性（[AI-05](./05-distributed-training-fault-tolerance.md)、[AI-07](./07-checkpoint-orchestration-ettr.md)）。数据游标持久化若有缺口，重启后模型会重读旧语料或静默乱序，日志零报错却劣化评测。

### 2.1 有状态 DataLoader 的保存机制与三类静默状态缺口

原生 `DataLoader` 无状态，续训只能按步数空转快进。TorchData `StatefulDataLoader` 提供 `state_dict()` 与 `load_state_dict()`，在检查点汇总已交付批次与各 Worker 迭代位置并丢弃未消费预取残留，支持固定拓扑 epoch 中段恢复[[5]](https://meta-pytorch.org/data/main/torchdata.stateful_dataloader.html)。

但在分布式流水线中，仅存 `state_dict()` 并不等于逐样本严格一致，社区已复现三类静默漂移缺口：

1. **漏存 epoch 计数致回放首轮排列（Accelerate #4195）**：DDP 下开启 `use_stateful_dataloader=True` 与 `shuffle=True` 时，分片路径用 `DataLoaderShard.iteration`（经 `set_epoch` 传播）为洗牌设种子，但该计数器未入检查点；重启后 `iteration` 归零，拿着旧游标在第 0 轮排列上快进，造成位置对而样本错[[17]](https://github.com/huggingface/accelerate/issues/4195)。
2. **共享 RNG Generator 改写后续序列（TorchData #1561）**：`RandomSampler` 与 `StatefulDataLoader` 共享同一个 `torch.Generator` 时，采样器先记初始状态，加载器初始化又消耗该生成器取基础种子；恢复检查点后丢失中间推进，导致后续序列分叉[[19]](https://github.com/meta-pytorch/data/issues/1561)。
3. **加载后未消费即重存丢失游标（TorchData #1555）**：配合 `StatefulDistributedSampler` 时，`load_state_dict()` 恢复后未拉取新批次即再次 `state_dict()` 落盘会丢失已载位置，二次恢复重复吐出旧批次[[18]](https://github.com/meta-pytorch/data/issues/1555)。

![断点续读漏存 epoch 计数或共享 RNG 会导致静默样本漂移](assets/08-training-data-pipeline-posttrain/fig-04.svg)

工程防线明确：数据游标随权重与优化器在同一检查点屏障原子落盘，并在 CI 跑通「连续跑」与「中断—加载—二次落盘—续跑」的逐批样本 ID 哈希对账。

### 2.2 弹性确定性与零遍历快恢复：算术分片为何优于本地游标

训练接入节点缩容或潮汐扩缩（[AI-04](./04-train-infer-colocation.md)、[AI-05](./05-distributed-training-fault-tolerance.md)）时，`StatefulDataLoader` 游标绑定固定 `world_size` 与 `num_workers`，改卡数即无法重分。MosaicML `StreamingDataset` 用确定性算术分片解开了耦合[[6]](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/elastic_determinism.html)[[7]](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/fast_resumption.html)：
- **索引化 MDS 分片**：语料预打成数十 MiB 分片与 `index.json` 偏移索引，样本顺序由 `(epoch, sample_in_epoch)`、`shuffle_seed` 与 `num_canonical_nodes` 共同唯一确定。
- **跨卡数弹性确定性**：在保持 `num_canonical_nodes` 不变且全局批大小恒定并能被前后各 GPU 数整除的前提下，24 张 GPU 停机后可直接切 16 张 GPU 续跑并再切其他规模，全局样本序列与连续运行严格一致[[6]](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/elastic_determinism.html)。
- **轻量 JSON 游标直跳**：恢复时按元数据直跳目标分片字节偏移免快进遍历，并用本地盘 LRU 控盘上限[[7]](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/fast_resumption.html)。

### 2.3 CPU/GPU 解耦流水线与三类供给方案选型

视频抽帧与高分辨率增强等 CPU 重负载绑在 GPU 宿主机上易致 CPU 满载、GPU 饥饿。Ray Data 流式执行器将预处理拆到独立 CPU 节点池，经共享对象存储向 GPU 供数[[8]](https://docs.ray.io/en/latest/data/internals.html)。其默认将块大小约束在 1 MiB 到 128 MiB（经 `target_min_block_size` 与 `target_max_block_size` 调节），仅在算子有输入、资源充足且未背压时调度，多算子就绪时优先调度输出队列最小者，借背压防对象存储落盘溢写[[8]](https://docs.ray.io/en/latest/data/internals.html)；生产中需避开误调 `materialize()` 或全量洗牌击穿流式背压。

![弹性扩缩容需依赖算术分片，单靠本地游标无法跨卡数续训](assets/08-training-data-pipeline-posttrain/fig-05.svg)

| 维度 | PyTorch `StatefulDataLoader` | MosaicML `StreamingDataset` | Ray Data 流式管线 |
|---|---|---|---|
| 跨卡数弹性 | 弱：绑定原 `world_size` 与 Worker 数 | 强：算术分片支持 24→16 卡一致[[6]](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/elastic_determinism.html) | 强：CPU 预处理池与 GPU 池独立伸缩[[8]](https://docs.ray.io/en/latest/data/internals.html) |
| 续读方式 | 聚合 Worker 游标；默认快进遍历[[5]](https://meta-pytorch.org/data/main/torchdata.stateful_dataloader.html) | 轻量 JSON 直跳字节偏移[[7]](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/fast_resumption.html) | 外部检查点记录块/上游偏移 |
| 内存与背压 | `prefetch_factor * num_workers` 有界队列 | 分片流式拉取 + 本地 LRU 缓存 | 1–128 MiB 块边界 + 最小出队背压[[8]](https://docs.ray.io/en/latest/data/internals.html) |
| 主要风险 | `epoch`/RNG/重存三类漂移[[17]](https://github.com/huggingface/accelerate/issues/4195)[[18]](https://github.com/meta-pytorch/data/issues/1555)[[19]](https://github.com/meta-pytorch/data/issues/1561) | 需前置转码 MDS；本地盘容量争抢 | 误调物化触发对象存储磁盘溢写 |
| 适用场景 | 固定规模 SFT / 轻量微调 | 百卡至万卡预训练与弹性续训 | 多模态解码、异构预处理与 RL 流 |

## 第 3 章 · 后训练长尾步动力学：同步 Rollout 气泡算术、Partial Rollout 截断与异步陈旧度边界

进入后训练强化学习（RLHF、PPO、GRPO 与 RLVR）后，训练循环从静态语料喂数变成在线自生成闭环：策略模型先由推理引擎对一批提示自回归解码生成响应轨迹（Rollout），再交奖励模型或规则校验器（Verifier）打分，回灌训练引擎更新参数并把新权重同步回推理引擎[[9]](https://arxiv.org/abs/2409.19256)[[10]](https://arxiv.org/abs/2501.12948)[[14]](https://arxiv.org/abs/2410.18252)。在 DeepSeek-R1 与 Kimi k1.5 式长思维链（Long-CoT）训练中，生成阶段常吞去整步 65%–85% 的墙钟时间，核心症结正是重尾轨迹制造的同步长尾步。

### 3.1 同步 On-Policy 屏障时间线：63 条轨迹为何干等 1 条长尾

传统在线 On-Policy RLHF 串联「Actor 生成 → Reference/Reward 打分 → Critic 估价值 → 策略更新与同步」四阶段[[9]](https://arxiv.org/abs/2409.19256)[[14]](https://arxiv.org/abs/2410.18252)。DeepSeek-R1-Zero 采用的 GRPO 加规则奖励（Accuracy 与 Format 奖励）省掉了独立神经 Critic 与 Reward 模型，改为对同提示采样一组轨迹做组内相对优势归一化[[10]](https://arxiv.org/abs/2501.12948)，显存更轻，却把更高比例的算力压到了并发 Rollout 与代码校验沙箱上（沙箱池化见 [AI-18](./18-agent-runtime-reliability.md)）。

同步屏障的物理代价直观而剧烈：同一批次 $`N=64`$ 条并发轨迹需等到最慢那条吐出 EOS 或撞上长度上限才能统一交棒。在典型长思维链分布（LogNormal $`\sigma=1.0`$、中位轨 1,037 Token、P90 轨约 3,690 Token 即 3.7K）下，64 条轨迹里平均最长轨会拉到 11,715 Token——中位轨在跑完 1,037 Token 后便释放计算却只能随同其余 62 条轨迹在同步屏障前干等超过一万步，导致单步空转气泡高达 83.3%。而 Kimi k1.5 提出的 Partial Rollout 为每轮设置固定输出预算（例如 2,048 Token，2K 同步点），超预算的未完轨迹暂停并存入回放缓冲区，在下一轮从前缀缓存续跑（如续跑至 4,096 乃至 8,192 Token），立竿见影地把同步空转压半[[11]](https://arxiv.org/abs/2501.12599)。

![同步屏障让 63 条轨迹干等 1 条长尾，截断续跑把气泡压半](assets/08-training-data-pipeline-posttrain/fig-06.svg)

### 3.2 重尾顺序统计量：多分布同步 Rollout 气泡扫描

设同批 $`N`$ 条轨迹长度独立同分布为 $`L_1, \dots, L_N`$、解码速率相近，同步屏障下的墙钟耗时由最大值 $`L_{\max} = \max_i L_i`$ 决定，有效生成总量仅为 $`N\bar{L}`$，空转气泡与有效生成利用率为：

$$\text{Bubble}_{\text{sync}} = 1 - \frac{\bar{L}}{\max_{1 \le i \le N} L_i}, \qquad U_{\text{rollout}} = \frac{\bar{L}}{L_{\max}}$$

`calc/08.py` 以 10,000 次蒙特卡洛实验（`seed=2026`），将各重尾分布统一校准到中位数 1,024 Token、上限 32,768 Token，测得同步空转气泡如下：

| 轨迹长度分布与同步规模 | 均值 (tok) | 中位数 (tok) | 平均最长轨 (tok) | 最长 / 中位 | 触顶 32K 率 | 同步气泡 | 有效利用率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogNormal（$`\sigma=0.6`$，轻尾短答，$`N=64`$） | 1,224 | 1,027 | 4,331 | 4.24× | 0.0% | 69.9% | 30.1% |
| Pareto（$`\alpha=2.5`$，中等重尾，$`N=64`$） | 1,290 | 1,028 | 5,935 | 5.77× | 0.6% | 72.9% | 27.1% |
| Pareto（$`\alpha=2.0`$，代码/数学，$`N=64`$） | 1,435 | 1,031 | 9,415 | 9.14× | 3.5% | 79.5% | 20.5% |
| LogNormal（$`\sigma=1.0`$，典型 CoT，$`N=64`$） | 1,687 | 1,037 | 11,715 | 11.50× | 1.7% | 83.3% | 16.7% |
| Pareto（$`\alpha=1.5`$，极重尾长思维链，$`N=64`$） | 1,750 | 1,032 | 16,293 | 15.83× | 16.2% | 85.8% | 14.2% |
| LogNormal（$`\sigma=1.2`$，强重尾推理，$`N=64`$） | 2,070 | 1,040 | 18,088 | 17.85× | 12.1% | 86.8% | 13.2% |
| Pareto（$`\alpha=2.0`$，跨节点 $`N=256`$） | 1,433 | 1,026 | 16,682 | 16.27× | 12.3% | 89.2% | 10.8% |
| LogNormal（$`\sigma=1.0`$，跨节点 $`N=256`$） | 1,685 | 1,026 | 18,119 | 17.75× | 6.5% | 89.6% | 10.4% |

算例揭示两条反常识规律：第一，即便在轻尾短答（$`\sigma=0.6`$）下，64 条并发的平均最长轨仍有 4,331 Token（4.24× 中位数），吞掉 69.9% 算力；步入重尾长 CoT 后气泡迅速攀至 79.5%–86.8%（触顶 32K 概率达 12.1%–16.2%）。第二，扩大同步批次规模无法摊薄长尾，反而按极值统计规律把气泡推高——同样的 LogNormal $`\sigma=1.0`$ 分布从 $`N=64`$ 扩到跨节点 $`N=256`$ 时，最长轨均值由 11,715 升至 18,119 Token（17.75× 中位数），空转气泡恶化到 89.6%（Pareto $`\alpha=2.0`$ 升至 89.2%），每十张卡有近九张在等长尾。

![64 条重尾 Rollout 同步等待吞掉 70% 至 87% 生成算力](assets/08-training-data-pipeline-posttrain/fig-07.svg)

### 3.3 Partial Rollout 预算扫描与全异步陈旧度护栏

为量化 Kimi k1.5 式 Partial Rollout 的工程甜区[[11]](https://arxiv.org/abs/2501.12599)，`calc/08.py` 在 LogNormal $`\sigma=1.0`$、$`N=64`$ 上连续仿真 4,200 步（扣除前 200 步预热，统计后 4,000 步稳态回放混合队列）：

| 每步 Token 预算 $`B`$ | 稳态步最长轨均值 (tok) | 跨步结转占比 | 稳态空转气泡 | 有效生成利用率 | 相对 32K 同步加速 |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 2,048 | 29.1% | 41.7% | 58.3% | 3.51× |
| 4,096 | 4,095 | 10.1% | 63.1% | 36.9% | 2.22× |
| 8,192 | 7,846 | 2.2% | 78.8% | 21.2% | 1.28× |
| 16,384 | 10,958 | 0.3% | 83.2% | 16.8% | 1.01× |
| 32,768（全同步对照） | 11,784 | 0.0% | 83.4% | 16.6% | 1.00× |

2,048 Token 预算将气泡从 83.4% 压至 41.7%（利用率 58.3%，生成提速 3.51×），代价是 29.1% 轨迹跨版本结转；4,096 Token 档位把结转压至 10.1%，仍保有 2.22× 提速（气泡 63.1%）；预算放宽到 16,384 以上已覆盖 99.7% 轨迹，提速退回 1.01×。

若要彻底抹除轮次级屏障，则进入 Noukhovitch 等人与 AReaL 推进的全异步解耦 RL[[13]](https://arxiv.org/abs/2505.24298)[[14]](https://arxiv.org/abs/2410.18252)：推理池与训练池分占独立 GPU 子群，推理池用 Continuous Batching 持续吐出完成轨迹并即时补位新提示，训练池凑满即更新并异步推送权重。AReaL 在数学与代码推理任务上相对同卡数同步系统测得最高 2.77× 训练加速且保持或提升最终性能[[13]](https://arxiv.org/abs/2505.24298)。

全异步系统把核心风险转化为策略陈旧度（Staleness）失控：记训练参数版本为 $`v_{\text{train}}`$、生成轨迹所用版本为 $`v_{\text{gen}}`$，陈旧度定义为 $`\eta = v_{\text{train}} - v_{\text{gen}}`$。一旦长轨迹横跨过多训练步导致 $`\eta`$ 失控，旧策略分布与当前策略偏离过远，重要性采样比率剧烈震荡并诱发熵塌陷与奖励发散。上线前需落实三条护栏：
1. **硬限陈旧度上限 $`\eta_{\max}`$**：按 AReaL 范式约束在途与队列轨迹相对当前策略版本的最大允许陈旧度（AReaL 通过 Rollout Controller 执行 $`\lfloor(N_r - 1)/B\rfloor \le i + \eta`$，当生成超前触顶时拒绝新生成请求实施背压，防止快生慢训堆积过期样本；实验默认代码任务取 $`\eta=4`$、数学任务取 $`\eta=8`$，并指出 $`\eta \le 8`$ 对最终效果影响极小）[[13]](https://arxiv.org/abs/2505.24298)；
2. **解耦离策略损失与稳定监控**：配套解耦 PPO 裁剪目标，将回放队列 $`\eta`$ 分位数（P50 / P99）、KL 散度、策略熵与 Clip Fraction 并列告警；
3. **在途权重热更新对齐**：长轨迹跨版本续写时按新权重重算前缀或分段记录行为策略版本，避免把错位行为概率代入梯度。

## 第 4 章 · 生成-训练耦合与内存编排：权重同步链路、vLLM Sleep Mode 与共置/分离架构选型

解决长尾步后，后训练编排剩下两道系统层硬约束：一是每轮参数更新后把百 GB 权重高速灌回推理引擎；二是共置架构下，训练与推理如何在单卡 80 GiB HBM 中轮番上台而不撞爆 GPU 显存或宿主机 RAM。

### 4.1 四类权重同步路径算术：从 26.81 s 压到 0.74 s

训练端常用 FSDP / ZeRO-3 或 3D 并行切分参数，推理引擎（vLLM / SGLang）多用机内 Tensor Parallel（如 TP=8），每轮更新均需完成权重重分片与同步[[9]](https://arxiv.org/abs/2409.19256)。`calc/08.py` 针对 7B（BF16 14.00 GB / 13.04 GiB）、32B（65.00 GB / 60.54 GiB）与 Llama 3.1 70B（70.55B 参数，BF16 141.11 GB / 131.42 GiB，口径对齐 [AI-09](./09-inference-queueing-kv-memory.md)），在示意 64×H100（8 节点×8 卡）下对比四条路径（示意有效带宽：S3 按 15 GB/s 写 + 15 GB/s 读 + 8.0 s 重载；PFS 按 40 GB/s 写 + 40 GB/s 读 + 4.0 s 元数据；分离 RDMA NCCL 广播按端到端流水 60 GB/s + 0.8 s 屏障；共置 3D-HybridEngine 按机内 NVLink 320 GB/s 聚合重分片 $`\frac{7}{8}W/320`$ + 0.35 s 切换元数据）：

| 模型（BF16 体积） | 同步路径 | 单次耗时 (s) | 60 s 推训外加同步占比 | 120 s 推训外加同步占比 | 300 s 推训外加同步占比 |
|---|---|---:|---:|---:|---:|
| 7B（14.00 GB / 13.04 GiB） | 对象存储检查点中转（S3） | 9.87 | 14.1% | 7.6% | 3.2% |
| 7B（14.00 GB / 13.04 GiB） | 并行文件系统检查点中转（PFS） | 4.70 | 7.3% | 3.8% | 1.5% |
| 7B（14.00 GB / 13.04 GiB） | 分离部署 RDMA NCCL Broadcast | 1.03 | 1.7% | 0.9% | 0.3% |
| 7B（14.00 GB / 13.04 GiB） | 共置 3D-HybridEngine NVLink 重分片 | 0.39 | 0.6% | 0.3% | 0.1% |
| 32B（65.00 GB / 60.54 GiB） | 对象存储检查点中转（S3） | 16.67 | 21.7% | 12.2% | 5.3% |
| 32B（65.00 GB / 60.54 GiB） | 并行文件系统检查点中转（PFS） | 7.25 | 10.8% | 5.7% | 2.4% |
| 32B（65.00 GB / 60.54 GiB） | 分离部署 RDMA NCCL Broadcast | 1.88 | 3.0% | 1.5% | 0.6% |
| 32B（65.00 GB / 60.54 GiB） | 共置 3D-HybridEngine NVLink 重分片 | 0.53 | 0.9% | 0.4% | 0.2% |
| Llama 3.1 70B（141.11 GB / 131.42 GiB） | 对象存储检查点中转（S3） | 26.81 | 30.9% | 18.3% | 8.2% |
| Llama 3.1 70B（141.11 GB / 131.42 GiB） | 并行文件系统检查点中转（PFS） | 11.06 | 15.6% | 8.4% | 3.6% |
| Llama 3.1 70B（141.11 GB / 131.42 GiB） | 分离部署 RDMA NCCL Broadcast | 3.15 | 5.0% | 2.6% | 1.0% |
| Llama 3.1 70B（141.11 GB / 131.42 GiB） | 共置 3D-HybridEngine NVLink 重分片 | 0.74 | 1.2% | 0.6% | 0.2% |

70B 规模下，经 S3 落盘中转单次耗 26.81 s（占 60 s 步长 30.9%、120 s 步 18.3%、300 s 步 8.2%），PFS 仍需 11.06 s（15.6%），且与容错检查点争抢存储元数据（[AI-07](./07-checkpoint-orchestration-ettr.md)）。切换至分离部署的 Ray + 独立 NCCL 通信组 RDMA 广播（如 OpenRLHF 基于 Ray 与 vLLM 构建的分离式推训权重同步架构[[12]](https://arxiv.org/abs/2405.11143)，工程实现通过 NCCL 集合通信或 CUDA IPC 直传），耗时压至 3.15 s（60 s 步 5.0%、120 s 步 2.6%、300 s 步 1.0%）；若采用 HybridFlow（EuroSys '25，开源实现 veRL）的 3D-HybridEngine 机内 NVLink 零冗余重分片（论文实测相对基线提速 1.53×–20.57×）[[9]](https://arxiv.org/abs/2409.19256)，单次切换仅 0.74 s（60 s 步 1.2%、120 s 步 0.6%、300 s 步 0.2%）。

![70B 权重走 S3 中转耗 26.81 s，NVLink 重分片压至 0.74 s](assets/08-training-data-pipeline-posttrain/fig-08.svg)

### 4.2 共置显存与主机内存双预算：vLLM Sleep Mode Level 1 与 Level 2

口径说明：H100 SXM 厂商标称 80 GB HBM3，实机 `nvidia-smi` 约 81,559 MiB（约 79.65 GiB）；本节与 `calc/08.py` 统一以 80.0 GiB 作为单卡显存预算基数，与 [AI-09](./09-inference-queueing-kv-memory.md) 一致。

64×H100 共置运行 Llama 3.1 70B（131.42 GiB BF16 权重）的两阶段单卡峰值如下：
- **策略训练（64 卡 FSDP）**：参数分片 2.05 GiB + 梯度 2.05 GiB + FP32 主权重与 Adam 状态 12.32 GiB = 16.43 GiB 静态，叠 34.0 GiB 激活值，峰值 50.43 GiB/GPU。
- **Rollout 推理（机内 vLLM TP=8）**：权重 16.43 GiB + KV Cache 池 48.0 GiB + CUDA Graph 与运行时 4.0 GiB，峰值 68.43 GiB/GPU。

双引擎直接常驻需 118.86 GiB > 80 GiB 当场 OOM；若销毁重启进程又会白耗数十秒冷启。vLLM Sleep Mode 通过底层 `CuMemAllocator` 释放物理显存页，同时保留分配器、CUDA Graphs、Python/CUDA 进程状态与内核 JIT 缓存[[15]](https://docs.vllm.ai/en/stable/features/sleep_mode/)[[16]](https://vllm.ai/blog/2025-10-26-sleep-mode)，提供两档模式：

| 共置内存管理模式（8×H100 节点，Llama 3.1 70B） | 训练期 vLLM 残留 HBM | 合并 HBM 峰值 | 装入 80 GiB | 每节点 vLLM 主机 RAM | 切换行为与风险 |
|---|---:|---:|:---:|---:|---|
| 不休眠直接共置（No Sleep） | 68.43 GiB | 118.86 GiB | 否 | 0.0 GiB | 118.86 GiB 超限直接 OOM |
| vLLM Sleep Level 1（权重卸载 CPU） | 1.40 GiB | 51.83 GiB | 是 | 131.42 GiB | 每节点多占 131.42 GiB 主机内存，叠加训练 offload 易主机 OOM |
| vLLM Sleep Level 2 + 标签分步唤醒 | 1.40 GiB | 51.83 GiB | 是 | 2.0 GiB | 释放旧权重与 KV，仅留约 2.0 GiB 缓冲；先 `wake_up(weights)` 载权再 `wake_up(kv_cache)` |

Level 1 把即将作废的 131.42 GiB 旧权重卸载进主机 RAM，极易与优化器 offload、DataLoader 预取队列和异步检查点暂存抢爆宿主机内存；Level 2 直接丢弃旧权重与 KV 物理页，仅留约 2.0 GiB 缓冲与 1.40 GiB 显存元数据，训练峰值稳控在 51.83 GiB，随后按 `wake_up(tags=["weights"])` → 灌入新权重 → `wake_up(tags=["kv_cache"])` 分步唤醒[[15]](https://docs.vllm.ai/en/stable/features/sleep_mode/)。需特别留意版本差异：早期 vLLM 的 Level 2 曾一并清空 `named_buffers()`（如 RoPE `cos/sin` 缓存），而 `load_weights()` 只写 `named_parameters()`，漏做缓冲备份回填会导致唤醒后输出乱码（见第 5.2 节[[20]](https://github.com/vllm-project/vllm/issues/16564)）；上游合入 PR #16889 后，现行稳定版 Level 2 已自动将加载期分配的非参数缓冲备份到 CPU 内存并在原地址恢复[[15]](https://docs.vllm.ai/en/stable/features/sleep_mode/)。

### 4.3 共置重分片、分离截断与全异步解耦的工程选型

![重尾长推理下异步解耦消气泡，共置重分片适合中等同步步](assets/08-training-data-pipeline-posttrain/fig-09.svg)

三种架构按业务特征分层落位：
1. **中小规模或轻尾强 On-Policy（回复 P95/P50 < 3）**：选共置休眠重分片（veRL / HybridFlow 3D-HybridEngine + Sleep L2 分步唤醒）[[9]](https://arxiv.org/abs/2409.19256)[[15]](https://docs.vllm.ai/en/stable/features/sleep_mode/)。全部 GPU 复用无需调配静态推训池比，70B NVLink 重分片仅 0.74 s；代价是面对重尾长 CoT 仍受 70%–87% 同步气泡困扰。
2. **百卡以上长思维链（8K–32K）稳态生产起点**：选分离部署加 Partial Rollout 截断（OpenRLHF + Kimi k1.5 预算控制）[[11]](https://arxiv.org/abs/2501.12599)[[12]](https://arxiv.org/abs/2405.11143)。推训池物理隔离零显存冲突，RDMA 同步 3.15 s，2K–4K 截断把生成提速 2.22×–3.51× 且结转比例可控（10.1%–29.1%）；推训卡比按两阶段实测 GPU-秒比配置（长 CoT 常见 2:1 至 3:1）。
3. **超长 CoT（32K–64K+）与多轮工具调用 Agent RL 极致吞吐**：演进至全异步流式解耦（AReaL 范式）[[13]](https://arxiv.org/abs/2505.24298)[[14]](https://arxiv.org/abs/2410.18252)。在途热更新配合陈旧度 $`\eta`$ 硬限流消除气泡并冲刺最高 2.77× 加速，前提是算法与平台已完成离策略目标与热更新对齐验证。

## 第 5 章 · 典型故障与公开事故：续读漂移、唤醒乱码、静默挂起与全词表显存爆炸

训练数据管线与后训练编排故障极少直接向外部暴露 HTTP 5xx，多以静默样本漂移、零报错挂死与微批 1 显存溢出出现。以下三组案例取自 2024–2026 年主流开源仓库的一手缺陷复现，末节附端到端机制推演。

### 5.1 【公开事件·审计报告】HuggingFace Accelerate #4195 与 TorchData #1555 / #1561（2026 年 8–10 月）：有状态 DataLoader 断点续读的三类静默漂移

2026 年 8–10 月，社区在 `accelerate 1.13.0` 与 `torchdata 0.11.0` / `main`（搭配 `torch 2.8.0`、`2.13.0` 与 `2.14.1`）上接连复现三起有状态续读缺陷，均表现为「零报错静默样本偏离」：
- **漏存 epoch 计数（`huggingface/accelerate#4195`，2026 年 8 月 30 日报出，10 月 13 日因超时无活动由机器人自动关闭）**[[17]](https://github.com/huggingface/accelerate/issues/4195)：2 进程分布式下启用 `use_stateful_dataloader=True` 与 `shuffle=True`，第 1 轮消费 3 批落盘重启后，游标虽停在第 3 批，样本顺序却全错。复现确认根因是 `DataLoaderShard.iteration`（经 `set_epoch` 传播的 epoch 计数器）未写入检查点，新进程以 `iteration=0` 重启并在第 0 轮排列上快进；社区提出的 PR #4238 建议持久化 `_iteration`（并指出精确恢复洗牌还需开启 `use_seedable_sampler=True`），但该 PR 已于 2026 年 9 月 25 日未合入关闭。
- **加载后未迭代重存丢位（`meta-pytorch/data#1555`，2026 年 9 月 30 日提交，截至 2026 年 12 月仍处于 open，最小复现，作者注明非生产事故报告）**[[18]](https://github.com/meta-pytorch/data/issues/1555)：配合 `StatefulDistributedSampler` 时，`load_state_dict()` 恢复后尚未消费新批次便再次 `state_dict()` 落盘，会丢失已加载的采样器位置，导致二次检查点恢复时重复消费旧批次。
- **共享 Generator 改写后续序列（`meta-pytorch/data#1561`，2026 年 10 月 20 日提交，截至 2026 年 12 月仍处于 open，最小复现）**[[19]](https://github.com/meta-pytorch/data/issues/1561)：`RandomSampler` 与 `StatefulDataLoader` 共享同一个 `torch.Generator` 时，DataLoader 初始化消耗生成器推进状态但采样器快照未保留该推进，恢复后后续批次偏离基线（复现输出中续跑后索引 `expected[4]` 即剩余第 5 批由预期 `[4, 9]` 漂移为 `[3, 5]`）。

三起案例共同指向同一门禁：采样器与加载器使用独立 `Generator`，并将「中断—恢复—二次落盘—续跑」逐批样本 ID 哈希比对纳入 CI。

### 5.2 【公开事件·审计报告】vLLM #16564 与 veRL #12（2024 年 11 月–2025 年 4 月）：Sleep Level 2 唤醒乱码与 8 节点 Rollout 静默挂起

第一起是 `vllm-project/vllm#16564`（2025 年 4 月 14 日报出，4 月 20 日关闭；8×A800-SXM4-80GB、PyTorch 2.6.0+cu124）[[20]](https://github.com/vllm-project/vllm/issues/16564)。用户从 vLLM Level 2 休眠唤醒并调用 `model.load_weights()` 后，模型输出全部乱码。讨论确认该缺陷波及 veRL 与 OpenRLHF 下游用户，迫使大量作业退回高内存占用的 Level 1。维护者（`@youkaichao`）查明根因：Level 2 释放物理显存页时一并清空非参数 `named_buffers()`（如 RoPE `cos-sin` 缓存），而 `load_weights()` 仅恢复 `named_parameters()`；在休眠前克隆备份 `named_buffers()` 并在唤醒后 `copy_` 回填即恢复正常[[20]](https://github.com/vllm-project/vllm/issues/16564)（随后上游于 4 月 21 日合入 PR #16889 将该缓冲恢复内置到 Level 2 流程中）。

第二起是 `verl-project/verl#12`（2024 年 11 月 12 日报出，2025 年 2 月 27 日关闭）[[21]](https://github.com/verl-project/verl/issues/12)。作业在 2 节点 Qwen2-7B 正常，扩至 8 节点（64 卡）跑 Qwen2.5-32B PPO 时于 vLLM Rollout 阶段静默挂死，日志停在 `Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 103.0 tokens/s, Running: 2 reqs, GPU KV cache usage: 11.0%`。逐行定位暴露两类扩节点后触发的并行陷阱：(1) 单控制器参数 `config.rollout.log_prob_micro_batch_size` 传入 FSDP Worker 时按 `device_mesh.shape[0]`（`world_size`）整除，扩至 8 节点后小于 `world_size` 时商归 `0`，令 `TensorDict.split(0)` 陷入无限 `while` 死循环；(2) 验证集样本数不能被 `world_size` 整除且开启 vLLM TP 时，各 Rank 张量形状不齐，导致 TP 组 `torch.distributed.all_gather()` 永久阻塞[[21]](https://github.com/verl-project/verl/issues/12)。

### 5.3 【公开事件·审计报告】OpenRLHF #1422（2026 年 11 月）：长周期 Agent 异步 RL 的全词表 FP32 Logits 显存爆炸

2026 年 11 月 19 日，`OpenRLHF/OpenRLHF#1422` 记录了一起在 8×NVIDIA B200（每卡可用 178.34 GiB）上运行多轮终端 Agent 异步强化学习的训练端 OOM 调查[[22]](https://github.com/OpenRLHF/OpenRLHF/issues/1422)。作业运行 OpenRLHF v0.11.2（4 卡 vLLM + 4 卡 DeepSpeed ZeRO-3，`--train.async_enable`、micro-batch 1、开启梯度检查点），训练 9B 模型 `Qwen/Qwen3.5-9B`（词表 248,320），轨迹上限 65,536 Token。

第 1 步 128 条 Rollout（均值 33.3K Token，半数 ≥ 32,768 Token）进入首次反向传播即 OOM：试图申请 30.31 GiB 时仅余 16.81 GiB（已用 161.53 GiB，PyTorch 预留未分配碎片仅 169.35 MiB）；追加 `--ds.adam_offload` 释放约 12.6 GiB 后，仍在同处申请 30.29 GiB 失败（余 30.21 GiB）。同模型家族 2B 版本在 18,432 Token 上也在 ~16.5 GB（16,607,346,688 B）请求上分别触发 22 次与 3 次分配器 OOM 重试[[22]](https://github.com/OpenRLHF/OpenRLHF/issues/1422)。

根因算术直截了当：`Actor.forward` 将完整 `[seq_len, vocab]` Logits 强转 `float32` 算对数概率。对 248,320 词表：

$$M_{\text{logits,fp32}}(L) = \frac{L \times 248{,}320 \times 4\text{ B}}{1024^3} \approx 0.925\text{ GiB / 1,000 tokens}$$

每千 Token 仅 FP32 副本即占 0.93 GiB（BF16 占 0.46 GiB）：32,768 Token 单张量 30.3 GiB（吻合 30.31 GiB 报错），65,536 Token 达 60.6 GiB，叠 FP32 梯度合计 121 GiB（未计权重与激活）；而 `--ds.use_liger_kernel` 因模型带 `vision_config`（`is_vlm=True`）被拒绝，Ring Attention 又强制开启在 Qwen3.5 上存在状态泄漏的 `--ds.packing_samples`[[22]](https://github.com/OpenRLHF/OpenRLHF/issues/1422)。长轨迹大词表 RL 需在训练端全面启用分块 Log-Prob（2K–4K 块局部计算 `hidden @ lm_head.T`）或融合线性交叉熵，消除 $`O(L \cdot V)`$ 全词表物化峰值。

### 5.4 【示意】640 卡小文件限流与 64 卡长 CoT 后训练治理推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/08.py`）。某多模态大模型团队在预训练与长 CoT RLVR 两阶段连续遭遇算力流失：
1. **预训练止损**：640 卡直读单前缀 128 KiB 小文件，带宽仅 4.47 GB/s 却打出 34,133.3 req/s（超 S3 11,000 GET/s 基准 3.1 倍），诱发 3% 批次 4.0 s `503` 退避；$`Q=2`$ 下 16.0% 训练步停顿、等待 14.1%，有效 MFU 跌至 41.2%（净损 6.8 个百分点）。重打包 64 MiB 顺序分片（512 样本/片）将 QPS 压低 512 倍至 66.7 req/s，扩至 $`Q=16`$ 并开 `persistent_workers=True`，等待降至 2.4%、MFU 回到 46.9%。
2. **后训练提效**：64×H100 跑 Llama 3.1 70B（141.11 GB / 131.42 GiB）同步 RLVR，64 条长 CoT（LogNormal $`\sigma=1.0`$、中位 1,037、最长 11,715 Token）制造 83.3% 气泡，叠 S3 权重中转每 60 s 步再耗 26.81 s（30.9%）。切换分离池加 RDMA NCCL 广播将同步压至 3.15 s（5.0%）；启用 4,096 Token Partial Rollout 将气泡压至 63.1%（提速 2.22×，结转 10.1%），2,048 Token 档压至 41.7%（提速 3.51×）；训练端改分块 Log-Prob 消除长序列 OOM，端到端有效吞吐提升超 2.5 倍。

## 第 6 章 · Runbook：训练数据供给与后训练编排排障清单

以下 12 条检查项覆盖喂数饥饿、对象存储限流、续读校验、RLHF/RLVR 长尾步与内存护栏；核心物理边界与算例可运行 `python3 calc/08.py` 按实际集群参数重算（其中长尾气泡公式亦已集成至 `python3 tools/arith.py rollout_bubble`），其余百分比警戒线为工程经验值。

- [ ] **1. 拆分步时数据等待占比**：采集 `wait_frac = data_loading_time_s / step_total_time_s`，连续 5 分钟超 `5%` 预警、超 `10%` 判定饥饿（13.0% 等待损 6.3 个百分点 MFU）；核查 `num_workers=0`、`pin_memory=False` 与 `persistent_workers=False`。
- [ ] **2. 监控对象存储 503 与单前缀 QPS**：按 `QPS = (N_gpus * samples_per_gpu_per_step / step_s) / samples_per_obj` 核对（`python3 calc/08.py`）；单前缀超 `8,000 GET/s` 或 `503` 超 `0.5%` 时改用 `32–128 MiB` 顺序分片并打散前缀或接入缓存层（[DATA-18](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)）。
- [ ] **3. 按 I/O P99 校准预取深度与内存上限**：按 `Q >= ceil(2.5 * P99_io_s / T_comp_s)` 核定 `prefetch_factor * num_workers`（`5.41 s / 1.20 s` 取 $`Q=12\text{–}16`$）；校验 `gpus_per_node * Q * unpacked_batch_gib + checkpoint_staging_gib < 0.70 * host_ram_gib` 防宿主机 OOM。
- [ ] **4. 执行有状态续读逐样本哈希对账（含二次落盘）**：CI 对照「连续 2 epoch + 10 步」与「落盘 → 加载 → 未迭代二次落盘 → 重启续跑」，任意 1 批样本 ID 哈希不符即拦截，排查 `set_epoch`（`accelerate#4195`）、共享 `Generator`（`data#1561`）与重存丢位（`data#1555`）。
- [ ] **5. 弹性扩缩容核查算术分片与本地盘 LRU**：涉及 Spot 回收或改卡数时停用本地游标加载器，切至算术分片（如 MDS `StreamingDataset`），校验 `cache_limit` 不超 NVMe 可用空间 75%。
- [ ] **6. 巡检 Ray Data 流式背压与落盘**：查看 `Object Store Memory` 与 `Spilled to Disk`；持续 `Spilled > 0` 且吞吐下滑时排查误调 `materialize()` 或全量洗牌，确认块大小在 `1–128 MiB` 区间并收紧上游并发。
- [ ] **7. 监控 Rollout 气泡与长尾比**：每步上报 `bubble = 1 - mean(L) / max(L)` 与 `max(L) / median(L)`；稳态 `bubble > 65%` 或 `max / median > 5`（长 CoT 可达 83.3%）时启用 2,048–4,096 Token Partial Rollout 或切换全异步。
- [ ] **8. 联动监控全异步陈旧度 $`\eta`$ 与稳定性**：并列告警 `staleness = v_train - v_gen`（P50 / P99）、KL 散度、Clip Fraction 与策略熵；`staleness P99 > eta_max`（通常 2–4 步）或 Clip Fraction 超 `25%` 时对训练端背压并扩容推理池。
- [ ] **9. 核算权重同步占比并淘汰落盘中转**：核对 `weight_sync_time_s / step_total_time_s`（`python3 calc/08.py`）；超 `5%` 或 70B 单次超 `5 s` 时查是否退回 S3/PFS 中转或 NCCL 走 TCP，切至 RDMA 广播或共置 NVLink 重分片。
- [ ] **10. 审计 Sleep Mode 级别与唤醒探针**：排查是否误用 Level 1 令每节点主机 RAM 多占整份权重（70B 占 131.42 GiB），升级支持 `named_buffers()` 回填的 vLLM 后改 Level 2 分步唤醒（`weights` → 灌权 → `kv_cache`），唤醒后跑 1 条温度 `0` 探针 Prompt 校验乱码（防 `vllm#16564`）。
- [ ] **11. 作业提交前校验并行整除与静默挂起抓取**：入口断言 `log_prob_micro_batch_size >= fsdp_world_size`、`global_batch_size % world_size == 0` 及验证集按 `world_size` 对齐（防 `verl#12` 归零死循环与不均等 `all_gather`）；遇 `0.0 tokens/s` 静默挂起先跑 `py-spy dump --pid <pid>` 并查 NCCL 飞行记录（[AI-05](./05-distributed-training-fault-tolerance.md)）。
- [ ] **12. 核对长序列大词表 Logits 峰值显存**：上线 16K–64K 轨迹或 ≥ 128K–250K 词表前按 `seq_len * vocab_size * 4 B * 2` 估算 FP32 Logits 叠梯度峰值（248K 词表 32K 单份 30.3 GiB、64K 达 60.6 GiB）；超单卡显存 25% 即启用分块 Log-Prob、融合线性交叉熵（核查 VLM 误拦截，见 `OpenRLHF#1422`）或序列并行。

## 延伸阅读

- 📎 [AI-05｜大规模训练运维｜大规模分布式训练容错：NCCL 挂起、弹性重配置、健康预检与坏卡自动隔离](./05-distributed-training-fault-tolerance.md)：弹性重配置、NCCL 挂起排查与坏卡摘除。
- 📎 [AI-06｜大规模训练运维｜掉队节点、降频与静默数据损坏：木桶效应放大、SDC 检出与在线巡检](./06-stragglers-silent-corruption.md)：同步屏障木桶效应与慢节点定位。
- 📎 [AI-07｜大规模训练运维｜检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化](./07-checkpoint-orchestration-ettr.md)：检查点与数据游标落盘、主机内存争抢与 ETTR。
- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：Rollout 引擎内部连续批、KV 池与抢占动力学。
- 📎 [AI-18｜Agent 与 AI 经济性｜Agent 运行时可靠性与防失控：工具调用循环、步数/成本熔断、状态持久化与沙箱池化](./18-agent-runtime-reliability.md)：多轮 Agent RL 的沙箱池化与长轨迹边界。
- 📎 [DATA-18｜AI 数据底座｜超大规模对象存储与缓存加速：纠删码重建带宽、强一致元数据、前缀限流与 JuiceFS/Alluxio 预热](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)：对象存储前缀分裂、503 退避与缓存预热。
- 📎 [DATA-19｜AI 数据底座｜数据湖仓与训练语料供给：Parquet/Lance 列式布局、Iceberg 小文件合并、百 TB Shuffle 与样本可复现](https://zyaochen.github.io/sre-data/19-lakehouse-training-data/)：列式分片格式、百 TB 洗牌与可复现。
- 📎 [SYS-19｜AI 系统｜AI 存储与 Checkpoint 工程：数据供给瓶颈、GPUDirect Storage 与百 GB 秒级落盘](https://zyaochen.github.io/sre-system/19-ai-storage-checkpoint/)：单节点存储栈、锁页内存与直通路径。
- 📎 [CTL-19｜算力与流量护栏｜训练作业控制：慢节点检测、Checkpoint 间隔的 Young/Daly 公式与自动重启预算](https://zyaochen.github.io/sre-control/19-training-job-control/)：步级训练控制环与恢复预算。

## 参考文献

[1] Mark Zhao, Niket Agarwal, Aarti Basant, Bugra Gedik, Satadru Pan, Mustafa Ozdal et al. Understanding Data Storage and Ingestion for Large-Scale Deep Recommendation Model Training. arXiv:2108.09373 (2021) [https://arxiv.org/abs/2108.09373](https://arxiv.org/abs/2108.09373)

[2] Michael Kuchnik, Ana Klimovic, Jiri Simsa, Virginia Smith, George Amvrosiadis. Plumber: Diagnosing and Removing Performance Bottlenecks in Machine Learning Data Pipelines. arXiv:2111.04131 (2021) [https://arxiv.org/abs/2111.04131](https://arxiv.org/abs/2111.04131)

[3] Amazon Web Services. Best practices design patterns: optimizing Amazon S3 performance. AWS Documentation (2026) [https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html)

[4] PyTorch Contributors. torch.utils.data — PyTorch Stable Documentation (2026) [https://docs.pytorch.org/docs/stable/data.html](https://docs.pytorch.org/docs/stable/data.html)

[5] PyTorch TorchData Contributors. StatefulDataLoader — TorchData Documentation (2026) [https://meta-pytorch.org/data/main/torchdata.stateful_dataloader.html](https://meta-pytorch.org/data/main/torchdata.stateful_dataloader.html)

[6] MosaicML. Elastic Determinism — MosaicML Streaming Documentation (2025) [https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/elastic_determinism.html](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/elastic_determinism.html)

[7] MosaicML. Fast Resumption — MosaicML Streaming Documentation (2025) [https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/fast_resumption.html](https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/fast_resumption.html)

[8] Ray Team. Ray Data Internals — Ray Documentation (2026) [https://docs.ray.io/en/latest/data/internals.html](https://docs.ray.io/en/latest/data/internals.html)

[9] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang et al. HybridFlow: A Flexible and Efficient RLHF Framework. ACM EuroSys '25, arXiv:2409.19256 (2024) [https://arxiv.org/abs/2409.19256](https://arxiv.org/abs/2409.19256)

[10] DeepSeek-AI, Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang et al. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948 (2025) [https://arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)

[11] Kimi Team, Angang Du, Bofei Gao, Bowei Xing, Changjiu Jiang, Cheng Chen et al. Kimi k1.5: Scaling Reinforcement Learning with LLMs. arXiv:2501.12599 (2025) [https://arxiv.org/abs/2501.12599](https://arxiv.org/abs/2501.12599)

[12] Jian Hu, Xibin Wu, Wei Shen, Jason Klein Liu, Zilin Zhu, Weixun Wang et al. OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework. arXiv:2405.11143 (2024) [https://arxiv.org/abs/2405.11143](https://arxiv.org/abs/2405.11143)

[13] Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, Zhiyu Mei, Chuyi He et al. AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning. arXiv:2505.24298 (2025) [https://arxiv.org/abs/2505.24298](https://arxiv.org/abs/2505.24298)

[14] Michael Noukhovitch, Shengyi Huang, Sophie Xhonneux, Arian Hosseini, Rishabh Agarwal, Aaron Courville. Asynchronous RLHF: Faster and More Efficient Off-Policy RL for Language Models. arXiv:2410.18252 (2024) [https://arxiv.org/abs/2410.18252](https://arxiv.org/abs/2410.18252)

[15] vLLM Authors. Sleep Mode — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/sleep_mode/](https://docs.vllm.ai/en/stable/features/sleep_mode/)

[16] vLLM Team. Zero-Reload Model Switching with vLLM Sleep Mode. vLLM Blog (2025) [https://vllm.ai/blog/2025-10-26-sleep-mode](https://vllm.ai/blog/2025-10-26-sleep-mode)

[17] HuggingFace Accelerate Contributors. Issue #4195: use_stateful_dataloader under multi-process training restores the cursor, not the shuffle order. GitHub (2026) [https://github.com/huggingface/accelerate/issues/4195](https://github.com/huggingface/accelerate/issues/4195)

[18] PyTorch TorchData Contributors. Issue #1555: StatefulDistributedSampler loses loaded progress when re-saved before iteration. GitHub (2026) [https://github.com/meta-pytorch/data/issues/1555](https://github.com/meta-pytorch/data/issues/1555)

[19] PyTorch TorchData Contributors. Issue #1561: StatefulDataLoader resume changes samples when sampler and loader share a generator. GitHub (2026) [https://github.com/meta-pytorch/data/issues/1561](https://github.com/meta-pytorch/data/issues/1561)

[20] vLLM Contributors. Issue #16564: After wake up from level 2 sleep, model cannot load weights properly. GitHub (2025) [https://github.com/vllm-project/vllm/issues/16564](https://github.com/vllm-project/vllm/issues/16564)

[21] veRL Contributors. Issue #12: Hangs during vllm rollout, no error message. GitHub (2024) [https://github.com/verl-project/verl/issues/12](https://github.com/verl-project/verl/issues/12)

[22] OpenRLHF Contributors. Issue #1422: Actor.forward materializes full-vocab fp32 logits for the whole sequence: 32-65k-token agent samples OOM on Qwen3.5. GitHub (2026) [https://github.com/OpenRLHF/OpenRLHF/issues/1422](https://github.com/OpenRLHF/OpenRLHF/issues/1422)

---

上一篇：[AI-07｜大规模训练运维｜检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化](./07-checkpoint-orchestration-ettr.md) · [目录](./README.md) · 下一篇：[AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)
