# AI-29｜大规模训练运维｜RL 后训练与在线 Rollout 稳定性：长尾气泡、训推切换与权重热同步

> 大规模推理模型的强化学习后训练（PPO、GRPO 与 DAPO）把在线自回归推理、沙箱程序校验与大规模分布式训练紧耦合进同一个分钟级迭代循环。生产集群里决定有效算力与作业存活的不再是单步矩阵乘利用率，而是四道耦合边界：重尾思维链在同步屏障下制造的七成以上 Rollout 气泡、共置时分与训推分离池的显存切换税与动态配比漂移、百 GB 至 TB 级参数的在线热同步阻塞，以及代码校验沙箱超时风暴、训推对数概率失配与分布式通讯组死锁。本文基于 `calc/29.py` 建立全链路可复算模型，系统拆解 Rollout 削尾调度、Sleep/Wake 显存编排、弹性 R:T 卡池平衡、分桶热同步协议与数值稳定性早停，并给出 12 条值班检查清单（公开资料核对于 2026 年 12 月）。

## 核心结论

- **重尾思维链叠加同步屏障会吞掉七成以上 Rollout 算力，长度排序无法突破单条物理下界**：在 DeepSeek-R1 与 DAPO 式规则验证强化学习中[[4]](https://arxiv.org/abs/2501.12948)[[5]](https://arxiv.org/abs/2503.14476)，单步输出呈重尾分布。`calc/29.py` 标定截断对数正态分布（均值 3,107.2、P50 为 1,988、P99 为 17,689、上限 32,768 Token）并在 4×H100 70B BF16 连续批处理模型下仿真：1,024 条轨迹、16 个 Rollout 副本（64 卡）时，纯同步 FIFO 步屏障达 534.8 s，GPU 气泡 76.5%（利用率 23.5%）。长度分桶加 LPT 全局工作窃取仅压至 518.7 s（24.2%、1.03×），因单条 32,768 Token 以 65 tok/s 解码的物理下界已锁死在 504.1 s。唯有 Kimi k1.5 式 Partial Rollout（8K/4K 切片利用率升至 55.9%/60.4%、提速 2.38×/2.57×，重预填占 2.3%–7.0%）[[6]](https://arxiv.org/abs/2501.12599)，或 AReaL 式 1 步异步 Off-Policy 流式管线（扣 5% 陈旧丢弃税后净利用率 87.4%、3.73×）[[10]](https://arxiv.org/abs/2505.24298)，方能打破屏障地板。
- **共置时分胜在零配比漂移，百卡以上长思维链需靠弹性训推分离拿下九成效能**：共置时分经 vLLM Sleep Mode Level 2 丢弃推理权重并由 NVLink 原地重填，将 256 卡 70B BF16 单步 PCIe Gen5 切换从 Level 1 的 2.79 s 压至 1.07 s（FP8 1.03 s、671B MoE 2.64 s），显存残留 1.4 GiB[[16]](https://docs.vllm.ai/en/stable/features/sleep_mode/)。256×H100 跑 70B BF16（均值 4K、1,024 轨迹）共置纯同步总效能仅 36.3%（171.6 s、42.72 美元/步），叠加 4K Partial Rollout 升至 72.6%（85.8 s、21.35 美元/步）。转入分离池加 1 步异步后，最优 Rollout 占比随思维链从 1K 的 43.6%（112R:144T）涨至 16K 的 75.9%（196R:60T）；静态 128R:128T 在 16K 损失 31.6 个百分点（步时 794.4 s），动态弹性重配比则将 4K 端到端效能推至 91.4%（68.1 s、16.96 美元/步）。
- **权重热同步严禁对象存储中转，FP8 16 桶流式广播把 671B 跨机同步压至 2.93 s**：`calc/29.py` 核算 32B（61.02 GiB）、70B（131.42 GiB）与 671B MoE（1,249.84 GiB）在 16 副本下的五条路径：对象存储中转耗 14.01 s、27.87 s 与 248.03 s（120 s 步长同步税 10.5%–67.4%）。400G IB 独立 NCCL 组全量 BF16 广播压至 2.54 s、2.74 s 与 11.44 s；叠加上游 FSDP AllGather 与 FP8 分桶流水后缩至 0.87 s、0.93 s 与 2.93 s（120 s 税 0.7%–2.4%，300 s 税 0.3%–1.0%）；共置 NVLink 3D-HybridEngine 在 32B/70B 仅 0.75 s/0.78 s[[7]](https://arxiv.org/abs/2409.19256)，LoRA 增量低于 0.13 s。
- **代码沙箱 1% 死循环即可放大步耗时近九倍，长思维链训推失配会摧毁整句重要性采样**：2,048 次代码验证由 128 个沙箱 Worker 执行（正常 80 ms），无超时仅 1.41 s；10 s 超时上限下 1% 死循环即飙至 11.28 s（8.81×），5% 达 12.60 s，10% 达 21.47 s。收紧至 3 s 硬超时并配 gVisor/cgroups v2 隔离[[20]](https://gvisor.dev/docs/architecture_guide/security/)，5% 超时立降 56.5% 至 5.48 s。数值侧，BF16 训 / FP8 推在高熵分叉词上的微差（有效标准差 0.0556）在 16K 序列累加至 7.11，令整句重要性采样 ESS 坍塌至 0.09%（MoE 失配 0.05%）；改用 Token 级截断 IS（TIS）可将 ESS 守在 98.36%–99.69%。
- **Ray 对象存储背压、DAPO 空 DP 秩过滤与非对称 NCCL 入组是静默挂起三大元凶**：DAPO 零方差占比达 50% 时过采样翻倍至 2.00×，未全局补齐直接切 DP=8 时单步空秩概率达 40.33%（65% 时达 79.26%）。生产必须同步落实全局补齐、独立无状态 NCCL 同步组配 PyTorch Flight Recorder[[19]](https://pytorch.org/docs/stable/distributed.html)、Ray 禁传完整 Logits[[17]](https://docs.ray.io/en/latest/ray-core/objects/object-spilling.html)与四维数值早停。

本篇聚焦「大规模训练运维」的 RL 后训练子域，与兄弟篇分工如下：[AI-08](./08-training-data-pipeline-posttrain.md) 统筹数据供给与后训练概览，本篇将 RL Rollout、训推切换与热同步拆深；潮汐与 PCIe 干扰见 [AI-04](./04-train-infer-colocation.md)，容错与慢节点见 [AI-05](./05-distributed-training-fault-tolerance.md)、[AI-06](./06-stragglers-silent-corruption.md)，检查点见 [AI-07](./07-checkpoint-orchestration-ettr.md)，推理排队与 PD 配比沿用 [AI-09](./09-inference-queueing-kv-memory.md)、[AI-10](./10-prefill-decode-disaggregation.md)，量化漂移与单位成本对照 [AI-15](./15-quantization-drift-eval-gates.md)、[AI-19](./19-ai-finops-unit-economics.md)。

![RL 后训练稳定性靠削尾、弹性配比与热同步四层协同](assets/29-rl-posttrain-rollout-sre/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 长尾气泡算术 | 同步 Rollout 为何空转七成，LPT/切片/异步差在哪 | 重尾顺序统计、连续批队列、Partial Rollout、DAPO 过采样 | `calc/29.py`、轨迹长度分位监控 |
| 第 2 章 · 训推切换与配比 | 共置时分与训推分离怎么选，思维链变长为何池饥饿 | Sleep Mode L1/L2、PCIe Gen5 切换税、Roofline 弹性 R:T | `calc/29.py`、vLLM Sleep API |
| 第 3 章 · 权重热同步 | 百 GB 到 TB 级参数如何秒级热推，为何禁 S3 中转 | NVLink 3D 重分片、400G IB FP8 16 桶流式、无状态通讯组 | NCCL、`update_weights` 遥测 |
| 第 4 章 · 沙箱与数值早停 | 代码超时风暴怎样拖垮整步，FP8 推/BF16 训为何掉点 | gVisor/cgroups v2、3 s 硬超时、KL/熵早停、Token 级 TIS | Prometheus、沙箱队列指标 |
| 第 5 章 · 死锁与复合推演 | Ray 与 NCCL 握手如何静默挂死，多重失衡怎样叠加 | Plasma 背压、非对称入组、Flight Recorder、256 卡推演 | `py-spy`、Flight Recorder、`ray memory` |
| 第 6 章 · Runbook | 线上排障、准入压测与紧急止损按什么顺序执行 | 12 条量化检查项、自动早停阈值与检查点回滚 | PromQL、`calc/29.py`、CLI 核对 |

## 第 1 章 · RL 后训练执行拓扑与长尾 Rollout 气泡算术：为什么同步屏障会吃掉七成生成算力

预训练计算图高度规则：固定序列长、固定微批与均衡规约，损耗主要来自硬件故障与慢节点（[AI-05](./05-distributed-training-fault-tolerance.md)、[AI-06](./06-stragglers-silent-corruption.md)）。RL 后训练将单步拆成「在线 Rollout 生成 → 规则/模型奖励校验 → 参考与旧策略评分 → Actor 反向更新 → 权重热同步」五段异构数据流。其中自回归生成占去 50%–80% 总卡时，且每条回复长度不可预测，把重尾木桶效应钉进了全集群同步路径。

### 1.1 PPO、GRPO 与 DAPO 的系统执行图差异

大模型 RL 演进主线围绕「裁撤冗余大模型、放大组内采样并发与引入长思维链探索」展开：

1. **四模型 PPO（InstructGPT 范式）**：PPO[[1]](https://arxiv.org/abs/1707.06347) 在 InstructGPT 中由 Actor、Critic、Reference 与 Reward 四模型组成[[2]](https://arxiv.org/abs/2203.02155)。Actor 与 Critic 均需保存完整参数、梯度与 FP32 优化器状态，70B 级作业仅两套训练态即成倍吃紧显存与编排带宽。
2. **无 Critic 的 GRPO（DeepSeekMath / DeepSeek-R1 范式）**：DeepSeekMath 提出 GRPO[[3]](https://arxiv.org/abs/2402.03300)，DeepSeek-R1 以纯规则校验（RLVR）驱动长思维链涌现[[4]](https://arxiv.org/abs/2501.12948)。GRPO 移除 Critic，对每条提示词 $`q`$ 采样 $`G`$ 条输出（常用 $`G = 8\text{–}16`$），按组内奖励构造归一化优势：
   $$\hat{A}_i = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\}) + \epsilon}$$
   省去近半训练显存与反向计算后，生成并发放大 $`G`$ 倍且输出上限扩至 16K–32K Token，压力集中压向 Rollout 与 Verifier。
3. **DAPO 动态采样与非对称裁剪**：DAPO[[5]](https://arxiv.org/abs/2503.14476) 以 Clip-Higher、Token 级损失、超长软惩罚及 Dynamic Sampling 解决熵坍缩与零方差梯度消失。Dynamic Sampling 丢弃全对/全错提示词并持续重采样，把单步 Rollout 量变成随机膨胀变量。

开源框架据此分化为两类拓扑：HybridFlow（verl）[[7]](https://arxiv.org/abs/2409.19256) 与 ReaLHF[[9]](https://arxiv.org/abs/2406.14088) 以 Ray 统一控制全池在推训间时分切换；OpenRLHF[[8]](https://arxiv.org/abs/2405.11143) 与 AReaL[[10]](https://arxiv.org/abs/2505.24298) 将 vLLM[[12]](https://arxiv.org/abs/2309.06180) 或 SGLang[[13]](https://arxiv.org/abs/2312.07104) 推理池与 FSDP[[14]](https://arxiv.org/abs/2304.11277)/Megatron 训练池物理分离，以异步队列和 NCCL 热同步衔接。

### 1.2 重尾思维链顺序统计与连续批处理多副本气泡

推理 RL 回复呈明显重尾：简单题 500–2,000 Token 收尾，多步验算与调试难题直冲 16K–32K 上限。`calc/29.py` 采用截断对数正态分布 $`L = \operatorname{clip}(\lfloor \exp(\mathcal{N}(\mu, \sigma^2)) \rfloor, 128, 32768)`$（$`\mu=7.60, \sigma=0.95`$，50,000 次抽样示意）：均值 3,107.2、P50 为 1,988、P90 为 6,768、P95 为 9,473、P99 达 17,689 Token（P99/均值 5.69×），32,768 截断率 0.19%。

锁步批处理生成 $`N`$ 条轨迹的理论顺序统计气泡为：

$$\text{Bubble}_{\text{lockstep}}(N) = \frac{\max_{1 \le i \le N} L_i - \bar{L}}{\max_{1 \le i \le N} L_i}, \qquad \bar{L} = \frac{1}{N}\sum_{i=1}^{N} L_i$$

启用 Continuous Batching（[AI-09](./09-inference-queueing-kv-memory.md)）虽可在单副本内即时补槽，但仍受两层损耗制约：一是等待队列抽空后的尾部排空期，活跃并发 $`b`$ 跌破饱和线，4×H100 70B BF16 聚合吞吐从 1,600 tok/s 跌向单流上限 65 tok/s；二是跨副本同步屏障下，15 个早完工副本（60 张卡）必须干等第 16 个副本跑完最后一条 32K 序列。记第 $`r`$ 副本实际墙钟 $`T_r`$、理想满载耗时 $`T_{r,\text{ideal}} = (\sum_{j \in \mathcal{B}_r} L_j) / \text{TPS}_{\text{sat}}`$，真实多副本气泡为：

$$\text{Bubble}_{\text{CB}}(R) = 1 - \frac{\sum_{r=1}^{R} T_{r,\text{ideal}}}{R \cdot \max_{1 \le r \le R} T_r}$$

`calc/29.py` 以每副本 64 条轨迹（4 提示词 × $`G=16`$）、32 并发槽位（`B_slot=32`）、饱和 1,600 tok/s 与单流 65 tok/s 为算例做 160 次蒙特卡洛仿真，扫描 2–64 副本（8–256 卡）：

| 单步轨迹数 $`N`$ | Rollout 副本数 $`R`$（卡数） | 期望最长序列 $`\mathbb{E}[L_{\max}]`$ | 锁步顺序统计气泡 | 副本均值耗时 (s) | 同步屏障墙钟 (s) | 连续批处理真实 GPU 气泡 | 有效 GPU 利用率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2 (8 卡) | 23,077 | 85.4% | 324.6 | 385.8 | 65.6% | 34.4% |
| 256 | 4 (16 卡) | 27,412 | 88.0% | 329.7 | 453.9 | 71.3% | 28.7% |
| 512 | 8 (32 卡) | 30,589 | 89.6% | 332.3 | 503.1 | 74.7% | 25.3% |
| 1,024 | 16 (64 卡) | 32,184 | 90.3% | 324.7 | 532.0 | 76.5% | 23.5% |
| 2,048 | 32 (128 卡) | 32,655 | 90.5% | 325.2 | 545.9 | 77.2% | 22.8% |
| 4,096 | 64 (256 卡) | 32,768 | 90.5% | 328.7 | 557.6 | 77.6% | 22.4% |

![同步屏障下集群越扩气泡越厚，16 副本即空转 76.5%](assets/29-rl-posttrain-rollout-sre/fig-02.svg)

上表揭示了大规模同步 RL 最反直觉的缩放规律：连续批处理虽比纯锁步挽回了 13–20 个百分点算力，但随着集群副本数从 2 扩到 64，副本均值耗时稳定在 325–332 s，全局屏障墙钟却因极值分布右移从 385.8 s 一路拉长至 557.6 s。到 16 副本（64 卡）时，每步已有超过四分之三（76.5%）的 Rollout GPU 时间在等待那几条 32K 长尾样本吐完最后一个词。这也是为什么小规模 8 卡实验看着还能接受的同步脚本，一扩到百卡以上立刻表现为整机 GPU 利用率断崖下跌。

### 1.3 四类削尾策略的物理边界与 DAPO 过采样税

工程界为削平长尾气泡提出了从保守到激进的四类策略。`calc/29.py` 在固定 1,024 条轨迹、16 个副本（64 卡）口径下对五种实现做同等对比：

| Rollout 调度策略 | 等效单步墙钟 (s) | 净 GPU 气泡 | 有效 GPU 利用率 | 相对纯同步加速 | 策略陈旧度与附加代价 |
|---|---:|---:|---:|---:|---|
| 纯同步 FIFO（32K 上限） | 534.8 | 76.5% | 23.5% | 1.00× | 0（严格 On-Policy） |
| 长度分桶 + LPT 全局工作窃取 | 518.7 | 75.8% | 24.2% | 1.03× | 0（严格 On-Policy） |
| Partial Rollout（8K 切片接力） | 224.3 | 44.1% | 55.9% | 2.38× | 微陈旧 · 跨步重预填占 2.3% |
| Partial Rollout（4K 切片接力） | 207.8 | 39.6% | 60.4% | 2.57× | 微陈旧 · 跨步重预填占 7.0% |
| 1 步异步 Off-Policy 流式 | 143.5 | 12.6% | 87.4% | 3.73× | $`s=1`$（已计 5% 陈旧丢弃税） |

![LPT 受制单条物理下界，异步流式将利用率拉至 87.4%](assets/29-rl-posttrain-rollout-sre/fig-03.svg)

表中最值得 SRE 关注的结论在第二行：长度分桶加 LPT（最长任务优先）全局工作窃取为何仅带来 1.03× 提速？在模拟中，LPT 调度器利用带噪长度预测器将疑似长序列在 $`t=0`$ 时刻轮询分发到各个副本的首批槽位，短序列则在旁路槽位并发填充，抹掉了约 16 s 的队列排队放大效应（墙钟由 534.8 s 压至 518.7 s）。但只要全局同步屏障还在且允许生成 32,768 Token，单条序列以 65 tok/s 解码就需要至少 $`32768 / 65 = 504.1\text{ s}`$。任何不改变单步生成长度上限、也不撤除步屏障的调度优化，都会直接受制于 504.1 s 这道物理下界。

真正能砸穿这层地板的只有两条路：

1. **Partial Rollout（分片接力生成）**：由 Kimi k1.5 落地[[6]](https://arxiv.org/abs/2501.12599)。每步设单条输出上限 $`L_{\text{chunk}}`$（8K 或 4K Token），超限未完轨迹暂停并入跨步重放池待下一步续写。8K 切片将单条物理下界压至 126 s，利用率升至 55.9%（2.38×）；4K 切片达 60.4%（2.57×）。但共置休眠或权重切换释放 KV 后，续写需重新 Prefill（按 12,000 tok/s/副本计），4K 切片重预填已占 7.0%，继续切小会被重预填与跨步微陈旧反噬。
2. **1 步异步 Off-Policy 流式管线**：AReaL 等系统直接撤除全局屏障[[10]](https://arxiv.org/abs/2505.24298)，Rollout 池作为常驻生产者空槽即补，训练池凑批更新并异步推权。扣除 8% 队列空隙与 5% 超龄（$`s > 1`$）丢弃税，净利用率达 87.4%（143.5 s、3.73×），代价是需引入独立分离卡池（第 2 章）与陈旧度上界控制（$`s \le 1\text{–}2`$）。

开启 DAPO 动态采样后，零方差提示词占比 $`p_{\text{trivial}}`$ 会按 $`1/(1-p_{\text{trivial}})`$ 放大 Rollout 生成量；若在各 DP 秩内本地过滤而不做全局补齐，$`D=8`$ 秩、每秩 $`m=4`$ 提示词下单步至少一秩为空（令其余秩永久卡死在梯度 `AllReduce`）的概率达 $`1-(1-p_{\text{trivial}}^m)^D`$：

| 零方差提示词占比 $`p_{\text{trivial}}`$ | Rollout 过采样放大倍数 | 无全局补齐时单步空 DP 秩死锁概率（DP=8, 4 提示词/秩） | 典型出现阶段 |
|---:|---:|---:|---|
| 0.0% | 1.00× | 0.00% | 理想均衡题库 |
| 20.0% | 1.25× | 1.27% | 训练初期适中难度 |
| 35.0% | 1.54× | 11.39% | 中期收敛爬坡 |
| 50.0% | 2.00× | 40.33% | 题库偏简单或过难 |
| 65.0% | 2.86× | 79.26% | 后期饱和（每两步必挂） |
| 75.0% | 4.00× | 95.23% | 严重课程失配 |

数据说明：只要 $`p_{\text{trivial}} \ge 35\%`$，无全局同步补齐的本地过滤在几十步内必然撞上空批次死锁；当 $`p_{\text{trivial}}`$ 升至 50% 以上，Rollout 算力需求直接翻倍，必须配合课程难度过滤与在线样本池超额预采样缓冲（如预先多生成 1.5×–2.0× 提示词，经控制面全局过滤补足后再均匀切分至各 DP 秩）。

## 第 2 章 · 共置时分与训推分离的架构博弈：Sleep/Wake 切换税、弹性 R:T 配比与池饥饿

确定削尾策略后，RL 平台面临卡池拓扑抉择：全池时分复用（共置时分，如 HybridFlow/verl、ReaLHF）还是拆成独立推训池流水并行（训推分离，如 OpenRLHF、AReaL）？结论取决于显存切换税与思维链长度演变曲线。

### 2.1 共置时分架构的显存双水位与 PCIe Gen5 Sleep/Wake 算术

单卡 80 GiB HBM（90% 水位可用 72.0 GiB，扣 4.0 GiB 运行时净余 68.0 GiB）无法同时常驻推理与训练双引擎（[AI-08](./08-training-data-pipeline-posttrain.md)、[AI-04](./04-train-infer-colocation.md)）。共置框架依赖显存休眠（Sleep / Wake）错峰复用 HBM，vLLM Sleep Mode 提供两级深度[[16]](https://docs.vllm.ai/en/stable/features/sleep_mode/)：

- **Sleep Mode Level 1**：释放 KV Cache 并将推理权重卸载至主机 pinned RAM，唤醒时拷回 HBM。但 RL 每步后权重已更新，搬运旧权重属纯粹浪费。
- **Sleep Mode Level 2**：直接丢弃推理权重与 KV 物理页（仅留约 1.4 GiB 虚拟地址映射与 CUDA Graph 元数据），免去推理权重 D2H 拷贝与 CPU 内存占用；唤醒时仅需卸载 FSDP 训练态，再由 NVLink/IB 直接灌入最新 Actor 权重。

按 PCIe Gen5 x16 有效单向 50.0 GB/s 与 FSDP ZeRO-3 每参数 16 字节（BF16 参数/梯度各 2 B + FP32 Adam 12 B）均匀分片，`calc/29.py` 算得四类规模的往返切换耗时与推理净 KV 空间：

| 共置集群与模型配置 | 推理权重分片 (GiB/卡) | FSDP 训练态分片 (GiB/卡) | 推理期净 KV 空间 (GiB/卡) | Sleep L1 往返耗时 (s) | Sleep L2 往返耗时 (s) | L2 较 L1 单步节省 (s) |
|---|---:|---:|---:|---:|---:|---:|
| 32B（64 卡，TP=2，BF16） | 30.51 | 7.63 | 36.09 | 2.84 | 1.22 | 1.62 |
| 70B（256 卡，TP=4，BF16） | 32.85 | 4.11 | 33.75 | 2.79 | 1.07 | 1.71 |
| 70B（256 卡，TP=4，FP8 推理） | 16.92 | 4.11 | 49.68 | 2.10 | 1.03 | 1.08 |
| 671B MoE（512 卡，EP=16，FP8） | 39.18 | 19.53 | 27.42 | 3.72 | 2.64 | 1.08 |

表格传达出两个工程结论。第一，在 PCIe Gen5 平台配合 Sleep Level 2，共置切换的物理传输税很低：32B 与 70B 仅 1.03–1.22 s，即便 512 卡 671B MoE 也仅 2.64 s，相比百秒级 RL 单步占比不到 1.5%–3%。第二，真正让共置切换线上变慢甚至崩溃的往往源于软件层的两个隐蔽坑：

1. **CUDA Graph 反复重捕获税**：若休眠实现粗暴销毁整个推理引擎进程再重启，单次 vLLM/SGLang 多 Batch 尺寸 CUDA Graph 捕获会额外吃掉 15–25 s，远超 PCIe 拷贝本身。Sleep Mode 利用 CUDA 虚拟内存管理 API（`cuMemUnmap` / `cuMemRelease`）在保留虚拟地址空间的前提下释放物理页，唤醒时原地重映射即可免去 CUDA Graph 重捕获。
2. **PyTorch 缓存分配器跨周期碎片与非参数缓冲遗漏**：若在唤醒前未显式执行 `torch.cuda.empty_cache()` 与自定义内存池 tag 回收，FSDP 训练期切碎的 CUDA Caching Allocator 块会阻止推理引擎申请连续 KV 块，引发运行数十步后突然 OOM；同时，部分模型含非参数常驻缓冲（如 RoPE `cos/sin` 缓存或量化缩放表），若 Sleep Level 2 误丢且唤醒时未按权重同步钩子重建，推理端会零报错吐出乱码（[AI-08](./08-training-data-pipeline-posttrain.md) 第 5 章已记录社区真实 Issue，上线前须逐模型验证唤醒后首个解码步的 Logit 一致性）。

### 2.2 训推分离池的 R:T 配比算术与思维链增长引发的池饥饿

把集群物理切分为 $`N_R`$ 张 Rollout 卡与 $`N_T`$ 张训练卡（$`N_R + N_T = N_{\text{total}}`$）后，推理引擎常驻 HBM 无需休眠，且支持 1 步异步流式生成彻底抹除长尾屏障。但分离架构引入了一道与 PD 分离（[AI-10](./10-prefill-decode-disaggregation.md)）同构的新约束：推训双池吞吐必须精确匹配，否则较快的一侧会持续饥饿空转。

记单步 Rollout 所需有效卡时为 $`W_R`$（单位：GPU·s）、单步训练（GRPO Actor 前反向 $`6 N_{\text{param}}`$ 加 Reference 前向 $`2 N_{\text{param}}`$，共 $`8 N_{\text{param}}`$ 浮点乘加乘以全批 Token 数）所需有效卡时为 $`W_T`$，则分离集群的单步墙钟与稳态 GPU 有效占比为：

$$T_{\text{step}}(N_R, N_T) = \max\!\left(\frac{W_R}{N_R},\; \frac{W_T}{N_T}\right), \qquad \eta_{\text{pool}} = \frac{W_R + W_T}{N_{\text{total}} \cdot T_{\text{step}}(N_R, N_T)}$$

令 $`W_R / N_R = W_T / N_T`$ 即得零饥饿的最优 Rollout 占比：

$$r^* = \frac{N_R^*}{N_{\text{total}}} = \frac{W_R}{W_R + W_T}$$

与在线推理 PD 分离不同的是，RL 后训练中 $`r^*`$ 绝非静态常量。在推理模型 RL 进程中，随着策略学会多步反思与自我纠错，平均输出长度 $`L_{\text{mean}}`$ 会在数百步内从 1K–2K Token 自发攀升至 8K–16K Token[[4]](https://arxiv.org/abs/2501.12948)。此时推训两侧呈现截然不同的长度缩放曲线：

- **训练侧（Compute-Bound）**：借助 FlashAttention-3 与序列打包（Sequence Packing），训练阶段几乎吃满 Tensor Core（H100 BF16 有效 445 TFLOPS/卡，约 45% MFU），总工作量 $`W_T`$ 随 $`L_{\text{mean}}`$ 近似线性增长（仅叠加温和的二次注意力项）。
- **生成侧（HBM-Bandwidth & KV-Capacity Bound）**：4×H100 70B BF16 单卡净 KV 池仅 33.75 GiB（4 卡合计 135.0 GiB，安全水位 75% 约 101.25 GiB），每 Token 占 320 KiB KV。当 $`L_{\text{mean}}`$ 从 1K 涨到 16K 时，单序列 KV 吞吐与容量双重受压：最大允许活跃并发受 KV 上限压低，且每步自回归解码需搬运的历史 KV 字节数暴涨，使单卡有效饱和解码速率从 555.1 tok/s 骤降至 188.8 tok/s（跌去 66%），导致 $`W_R`$ 呈超线性膨胀。

`calc/29.py` 在 256×H100 跑 70B BF16 GRPO（单步 1,024 轨迹、提示词 1,024 Token、1 步异步 87.4% 池效率）下逐档核算 $`L_{\text{mean}}`$ 从 1K 涨到 16K 的最优配比漂移与静态 128R:128T 饥饿损失：

| 平均输出长度 $`L_{\text{mean}}`$ | 单卡饱和解码 (tok/s) | Rollout 需求 $`W_R`$ (GPU·s) | 训练需求 $`W_T`$ (GPU·s) | 最优配比 (R 占比) | 最优步时 / 效能 | 静态 128R:128T 步时 / 效能 | 静态饥饿损失（瓶颈侧） |
|---:|---:|---:|---:|---|---:|---:|---|
| 1,024 | 555.1 | 2,161 | 2,793 | 112R:144T (43.6%) | 19.4 s / 99.8% | 21.8 s / 88.7% | 11.1 pp（Rollout 池饥饿） |
| 2,048 | 533.9 | 4,495 | 4,289 | 132R:124T (51.2%) | 34.6 s / 99.2% | 35.1 s / 97.7% | 1.5 pp（Train 池饥饿） |
| 4,096 | 496.0 | 9,676 | 7,481 | 144R:112T (56.4%) | 67.2 s / 99.7% | 75.6 s / 88.7% | 11.1 pp（Train 池饥饿） |
| 8,192 | 353.2 | 27,176 | 14,662 | 168R:88T (65.0%) | 166.6 s / 98.1% | 212.3 s / 77.0% | 21.1 pp（Train 池饥饿） |
| 16,384 | 188.8 | 101,681 | 32,217 | 196R:60T (75.9%) | 537.0 s / 97.4% | 794.4 s / 65.8% | 31.6 pp（Train 池饥饿） |

![思维链涨至 16K，静态对半配比损失 31.6 个百分点](assets/29-rl-posttrain-rollout-sre/fig-05.svg)

这条演变曲线解释了「开跑很顺、跑两天卡效腰斩」的线上现象：Step 1–50 均值约 2K，静态 128R:128T 贴近甜点（97.7%）；模型涌现 8K–16K 长思维链后，最优配比升至 65%–76% 归 Rollout，静态对半切分下训练卡过半干等，效能跌至 65.8%，步时由 537.0 s 拖成 794.4 s。若分离集群不能按每 20–50 步滚动均值 $`\bar{L}`$ 弹性翻转节点角色，中后期便会被配比漂移反超。

### 2.3 四种 RL 架构的 GPU-小时效能矩阵与选型边界

将第 1 章的 Rollout 气泡、第 2.1 节的 Sleep Level 2 切换税、第 2.2 节的分离池配比以及第 3 章的权重热同步税放进同一把尺子，`calc/29.py` 给出 256×H100 跑 70B BF16 GRPO（$`L_{\text{mean}}=4{,}096`$、单步 1,024 轨迹、按 3.50 美元/卡·小时示意单价计，整群 896 美元/小时）的端到端效能矩阵：

| RL 系统架构方案 | 单步墙钟 (s) | 切换/同步耗时 (s) | 端到端有效效能 | 每小时步数 | 单步示意成本 (美元) |
|---|---:|---:|---:|---:|---:|
| 共置时分 + 纯同步 FIFO | 171.6 | 1.85 | 36.3% | 21.0 | 42.72 |
| 共置时分 + Partial Rollout (4K) | 85.8 | 1.85 | 72.6% | 42.0 | 21.35 |
| 训推分离 静态 128R:128T + 1 步异步 | 76.5 | 0.93 | 81.4% | 47.0 | 19.05 |
| 训推分离 弹性最优配比 + 1 步异步 | 68.1 | 0.93 | 91.4% | 52.8 | 16.96 |

![共置时分省配比漂移，弹性分离异步拿下 91.4% 效能](assets/29-rl-posttrain-rollout-sre/fig-04.svg)

工程选型因此有清晰的定量分界，而不必盲目追捧单一框架：

- **64 卡及以下、研究探索或严格 On-Policy 验证**：首选「共置时分 + Sleep Level 2 + Partial Rollout（4K–8K 切片）」。全池随工作量自然对齐、永无 R:T 配比漂移，NVLink 原地重分片免去跨机权重同步配置，且已将单步成本从 42.72 美元拦腰砍至 21.35 美元（效能翻倍至 72.6%）。
- **256 卡及以上、长思维链（8K–32K）与高频迭代主力任务**：转向「训推分离 + 1 步异步流式 + 弹性 R:T 配比 + FP8 分桶热同步」。在 4K 下即可拿下 91.4% 端到端效能（每小时 52.8 步、单步 16.96 美元，比共置同步省 60.3% 算力预算），在 8K–16K 下更能躲开共置切片频繁重预填与静态分离池饥饿的双重夹击。

## 第 3 章 · 权重热同步机制：从对象存储反模式到 NVLink 3D 重分片与 FP8 分桶流式广播

在传统在线推理集群中，模型权重分发是几小时甚至几天才发生一次的冷启动事件（[AI-12](./12-model-weight-distribution-scaling.md)）；在 RL 后训练中，每完成一次 Actor 梯度更新（每隔 60–300 秒），就必须把数十 GB 乃至逾 1 TB 的全新参数无损、低抖动地注入全部 Rollout 推理副本。权重热同步的传输路径与协议设计，直接决定单步同步税是 0.8% 还是吞掉大半卡时，也决定多机握手是否会在深夜静默死锁。

### 3.1 训练与推理并行切分失配：为何不能直接内存拷贝

权重同步之所以比单纯网卡打流复杂得多，根源在于训练引擎与推理引擎采用完全不同的多维并行切分（Parallelism Layout）：

1. **训练侧（FSDP ZeRO-3 / Megatron 3D 并行）**：为塞下 16 字节/参数的优化器状态与长序列激活，70B 或 671B Actor 通常跨 64–512 卡做高阶数据并行分片（FSDP `FULL_SHARD`）、流水线并行（PP）与专家并行（EP），任何单张训练卡上只持有全量参数的 1/64 甚至 1/512 碎片，且矩阵排列可能是扁平一维分片（FlatParameter）或按 QKV 融合/未融合的训练格式。
2. **推理侧（vLLM / SGLang 高吞吐低时延切分）**：为最大化单请求解码速度与 KV 吞吐，Rollout 副本通常采用低阶张量并行（32B 用 TP=2、70B 用 TP=4、671B 用双节点 EP=16），并大量使用量化权重（FP8 E4M3 块级缩放）与融合 QKV/Gate-Up 布局。
3. **海量小张量元数据开销**：32B 与 70B 稠密模型分别包含约 580 与 725 个权重张量；到了 671B 稀疏 MoE（如 DeepSeek-V3 含 58 层 MoE × 256 个路由专家[[11]](https://arxiv.org/abs/2412.19437)），独立参数张量数激增至约 15,600 个。若按参数名逐个发起 Python RPC 与小包 NCCL Broadcast，仅 Python 调度、序列化与内核启动开销就会轻松吃掉 5–6 秒，远超实际网络传输时间。

因此，一次合规的热同步必须在三个步骤间实现流水重叠：训练侧 FSDP/PP 参数聚合（AllGather）→ 布局转换与可选 FP8 在线量化（Cast-on-Fly）→ 经 NVLink 或 400G IB/RoCE 广播至全部推理副本并原地覆盖权重指针。

### 3.2 五条权重同步路径的定量算术与同步税边界

`calc/29.py` 针对 32B（BF16 61.02 GiB / FP8 31.60 GiB，TP=2）、70B（BF16 131.42 GiB / FP8 67.68 GiB，TP=4）与 671B MoE（BF16 1,249.84 GiB / FP8 626.86 GiB，EP=16），在 $`M=16`$ 个 Rollout 副本、400G IB/RoCE 单卡有效载荷 42.0 GB/s、NVLink 4.0 单向有效 360.0 GB/s、对象存储集群聚合写 10 GB/s / 读 12 GB/s 口径下，量化五条路径的单步同步耗时与同步税（$`\text{Tax} = T_{\text{sync}} / (T_{\text{step}} + T_{\text{sync}})`$）：

| 模型规模与推理并行 | 对象存储中转 (120 s 税) | 400G IB 全量 BF16 (120 s 税) | IB FP8 16 桶流式 (120 s / 300 s 税) | 共置 NVLink 重分片 (120 s 税) | LoRA-r64 增量同步 |
|---|---:|---:|---:|---:|---:|
| 32B（61.02 GiB, TP=2） | 14.01 s (10.5%) | 2.54 s (2.1%) | 0.87 s (0.7% / 0.3%) | 0.75 s (0.6%) | 0.078 s |
| 70B（131.42 GiB, TP=4） | 27.87 s (18.8%) | 2.74 s (2.2%) | 0.93 s (0.8% / 0.3%) | 0.78 s (0.6%) | 0.096 s |
| 671B MoE（1,249.84 GiB, EP=16） | 248.03 s (67.4%) | 11.44 s (8.7%) | 2.93 s (2.4% / 1.0%) | 1.78 s (1.5%) | 0.130 s |

![FP8 分桶流式把 671B 权重热同步从 248 秒压到 2.9 秒](assets/29-rl-posttrain-rollout-sre/fig-06.svg)

对照五条路径的量级差异，生产架构可以立下四条清晰规范：

1. **严禁对象存储或共享文件系统作每步权重中转**：70B 每步烧 27.87 s（18.8% 税），671B 达 248.03 s（67.4% 税），还会打满持久化检查点带宽（[AI-07](./07-checkpoint-orchestration-ettr.md)）。
2. **共置首选 NVLink 3D-HybridEngine 原地重分片**：HybridFlow[[7]](https://arxiv.org/abs/2409.19256) 将训练微 DP 组对齐推理 TP 域，32B/70B 仅 0.75 s/0.78 s（0.6% 税），跨双节点 671B EP=16 亦仅 1.78 s（1.5%）。
3. **分离必开分桶打包与 FP8 流水重叠**：无分桶 BF16 广播在 671B 达 11.44 s（15,600 张量元数据占逾半）；改 16 大桶并行重叠 FSDP AllGather 与块级 FP8 量化，线缆载荷减半且元数据压至 1.5 s 内，70B 降至 0.93 s、671B 降至 2.93 s（300 s 步长税仅 1.0%）。
4. **轻度对齐评估 LoRA 增量热同步**：Rank-64 全线性 LoRA 仅 0.48–1.85 GiB，经 IB 仅 78–130 ms。

### 3.3 独立通讯组握手协议与在线版本切换

热同步线上翻车绝大多数源于通讯组生命周期与在途请求版本切缝。若把训练默认 `WORLD` 组与 Rollout TP 组混进同一全局 NCCL 组，单台推理副本重启即连带销毁整个训练态。生产须落实三段式隔离协议（图 7）：

![训推握手与权重热同步需四段隔离，防 NCCL 死锁挂起](assets/29-rl-posttrain-rollout-sre/fig-07.svg)

1. **无状态独立同步通讯组（`stateless_init_process_group`）**：由控制面在训练源秩与当前健康 Rollout 副本间建专用 NCCL 组[[18]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)，同步前探活剔除失联副本并按需重建，故障不传染训练组。
2. **版本标签与在途排空**：异步流式下可采用短暂排空（等待在途完成当前解码步后原地覆写并递增 `policy_version = v + 1`）或双缓冲切换；跨版本未完轨迹须逐片段记录 `policy_version` 与 `infer_logprob`，并按策略清空跨版本 Prefix Cache。
3. **短超时与自动摘除**：独立同步组设 60–120 s 短超时并配 Flight Recorder，超时即摘除异常副本以剩余池继续采样并异步补机。

## 第 4 章 · 校验沙箱隔离、数值稳定性预警与训推对数概率失配

当 Rollout 气泡、训推配比与权重热同步三道算力瓶颈相继疏通后，集群吞吐进入稳态高位，此时最致命的线上事故转入第四层：外部校验器把训练步拖入雪崩、奖励信号遭策略钻空子投机，以及推理与训练引擎之间的浮点与量化微差在长思维链上引爆梯度发散。这三类问题共同的特点是：GPU 监控曲线未必报错，作业甚至仍在持续推进步数，但要么单步墙钟莫名胀大十倍，要么跑完几千美元卡时后模型评测分不升反降。

### 4.1 代码执行与数学校验沙箱的超时风暴与纵深隔离

推理强化学习（RLVR）之所以能绕开奖励模型黑盒，核心靠确定性校验器：数学题走符号等价化简（SymPy/LaTeX 解析），编程与 Agent 任务则必须把模型生成的任意不可信代码丢进沙箱真实编译并跑完单元测试。但强化学习早期与中期探索阶段，策略模型会高频产出死循环（`while True`）、指数级递归、爆内存数组分配（`[0] * 10**10`）乃至意外 `fork` 炸弹。

如果直接把代码校验进程跑在 Ray Head 或训练宿主机上，且超时门槛拍脑袋设成 10 秒，极小比例的异常代码就能立刻制造沙箱队列头阻塞与超时风暴。`calc/29.py` 模拟单步 2,048 次单元测试（1,024 条代码轨迹 × 2 组用例）分发给 128 个隔离沙箱 Worker（正常执行服从均值 80 ms、变异系数 0.4 的对数正态分布），对比 10 s 宽松超时与 3 s 硬超时在 0%–10% 死循环占比下的 250 次蒙特卡洛步校验墙钟：

| 死循环超时占比 $`p_{\text{timeout}}`$ | 10 s 上限单任务均值 (ms) | 10 s 上限步校验墙钟 / P99 (s) | 10 s 相对基线放大 | 3 s 上限单任务均值 (ms) | 3 s 上限步校验墙钟 / P99 (s) | 3 s 较 10 s 降幅 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0%（洁净基线） | 80.0 | 1.41 / 1.53 | 1.10× | 80.0 | 1.42 / 1.54 | — |
| 1.0% | 178.6 | 11.28 / 11.39 | 8.81× | 110.1 | 4.28 / 4.40 | -62.1% |
| 2.0% | 278.5 | 11.44 / 11.62 | 8.94× | 137.9 | 4.44 / 4.62 | -61.2% |
| 5.0% | 580.4 | 12.60 / 14.97 | 9.85× | 225.7 | 5.48 / 6.36 | -56.5% |
| 10.0% | 1,072.7 | 21.47 / 22.20 | 16.77× | 369.8 | 7.44 / 8.04 | -65.3% |

![5% 超时让 10 秒沙箱胀至 12.6 秒，3 秒上限砍半](assets/29-rl-posttrain-rollout-sre/fig-08.svg)

表格呈现出一个陡峭的非线性台阶：在 10 s 超时下，只要有 1% 的样本触发死循环，整步校验墙钟就从 1.41 s 瞬间跃升至 11.28 s（放大 8.81 倍），因为只要任意一个 Worker 在队列尾端接住一条 10 s 超时任务，整步同步校验屏障就必须硬等满 10 秒；当超时率升至 10%，部分 Worker 会连续接住 2 条死循环，将步校验拖到 21.47 s（放大 16.77 倍）。而在真实故障里，一旦模型某一步意外学到某种冗长嵌套循环模式，超时占比在几步内从 1% 蹿到 10% 屡见不鲜。

生产代码校验沙箱必须落地四层隔离，严禁与 GPU 节点混部：

1. **虚拟化隔离**：用 gVisor（`runsc`）[[20]](https://gvisor.dev/docs/architecture_guide/security/) 或 Firecracker MicroVM 承载不可信代码，封死提权与文件系统逃逸。
2. **cgroups v2 四维限额**：每容器强制 `pids.max = 64`（防 `fork` 炸弹）、`memory.max = 1 GiB` 且 `memory.swap.max = 0`（容器内 OOM 判 0 分，不波及 Raylet）、`cpu.max = 100000 100000`、`--network=none`（断网防探测集群私网）与只读根文件系统加 128 MiB `tmpfs`。
3. **两级硬超时与进程组强杀**：单用例硬超时 2–3 s（总提交 ≤ 5 s），超时向 `-pgid` 发 `SIGKILL` 立即归还槽位；异步 RL 中将沙箱挂在 Rollout 出口逐条流式评分，把 4–5 s 墙钟隐藏进生成周期。
4. **独立 CPU 沙箱池与熔断**：经 HTTP/gRPC 解耦，单步超时率 > 15% 或 5xx > 2% 时自动挂起更新告警，避免将沙箱宕机误当成模型全错喂给策略梯度。

### 4.2 奖励投机、KL 散度爆炸与策略熵坍缩的早停指标体系

算力跑满不代表训练有效，三类数值失稳均有前置可观测信号：

- **奖励投机（Reward Hacking）**：策略利用校验漏洞骗分（硬编码绕过可见断言或堆砌模板废话）。核心判据是在线奖励持续走高，但私有盲测校验集（Held-out Verifier）通过率停滞或下滑。
- **KL 散度爆炸**：工程采用无偏非负 Schulman $`k_3`$ 估计器监控策略偏离：
  $$\hat{D}_{\text{KL}}^{(k_3)}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \mathbb{E}_{y \sim \pi_\theta}\!\left[\frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)} - 1 - \log\frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)}\right]$$
  稳态通常在 0.01–0.08 nats/token；连续 3 步突破 0.15–0.20 nats 或单步 3 倍尖峰即预示发散前兆。
- **策略熵坍缩（Entropy Collapse）**：词元香农熵 $`H(\pi_\theta) = -\sum_v \pi_\theta(v)\log\pi_\theta(v)`$ 从 0.50–0.85 nats 跌破 0.05–0.08 nats，GRPO 组内输出趋同令方差归零并同步推高 DAPO 零方差占比 $`p_{\text{trivial}}`$。
- **长度失控或坍缩**：输出均值骤降超 50% 或 `max_tokens` 截断率连续超 25% 即须自动暂停。

生产 RL 作业应在 Prometheus / Weights & Biases / MLflow 指标流上配置四条自动巡检与早停阈值（参考值需按具体基座微调）：

```promql
# 1. 连续 3 步 KL 散度超限预警（单位：nats/token）
min_over_time(rl_train_kl_k3_per_token[3m]) > 0.18

# 2. 策略熵坍缩预警（连续 5 步低于 0.08 nats）
max_over_time(rl_train_policy_entropy_nats[5m]) < 0.08

# 3. 截断率突跳预警（超长触顶样本占比 > 25%）
rl_rollout_length_clipped_ratio > 0.25

# 4. 训推对数概率漂移预警（单步平均绝对对数概率差 > 0.05）
rl_train_infer_logprob_abs_diff_mean > 0.05
```

### 4.3 训推对数概率失配与重要性采样有效样本量坍塌

2025–2026 年大规模推理 RL 生产实践中暴露出一条隐蔽的数值隐患：即便在严格同步、零陈旧度（$`s=0`$）的 On-Policy 训练中，Rollout 推理引擎算出的生成概率 $`\pi_{\text{infer}}(a_t \mid s_t)`$ 与训练引擎前向重算出的概率 $`\pi_{\text{train}}(a_t \mid s_t)`$ 依然不相等。造成这一「训推失配（Train-Infer Mismatch）」的根源有三：

1. **精度不对称**：为压低 Rollout 卡时并扩大 KV 并发，很多集群让 vLLM/SGLang 跑 FP8（W8A8 / FP8 KV）推理，而 Actor 训练侧在 FSDP/Megatron 中保留 BF16（[AI-15](./15-quantization-drift-eval-gates.md)）；量化舍入噪声在绝大多数确定性高置信度词上微乎其微，却在少量高熵分叉词（两个候选词 Logit 极其接近处）引发 0.15–0.50 的对数概率跳变。
2. **核函数与归约顺序差异**：推理侧使用 PagedAttention、FlashInfer 与小 Batch 解码 GEMM，训练侧使用 FlashAttention-3 变长打包与大矩阵乘，即便同为 BF16，浮点非结合律也会在深层残差叠加后产生微差。
3. **稀疏 MoE 路由翻转与长窗 RoPE 实现差异**：对 671B MoE 模型，微小的浮点差异就足以让某层 Top-K 门控把某个 Token 切到不同的专家子集，瞬间放大整步输出 Logit 偏差；若推训两端的 RoPE 缩放参数、注意力 Mask 边界或 Chat Template 特殊词分词有哪怕一处不一致，误差会成倍恶化。

记单步对数概率偏差 $`\delta_t = \log \pi_{\text{train}}(a_t \mid s_t) - \log \pi_{\text{infer}}(a_t \mid s_t)`$。若在 PPO/GRPO 更新中直接把推理期当作旧策略并计算整句级重要性采样权重 $`W_{\text{seq}} = \exp\!\left(\sum_{t=1}^{L} \delta_t\right)`$，根据中心极限定理，随着思维链长度 $`L`$ 增长到 4K–16K，对数和的标准差按 $`\sigma_{\text{seq}} = \sigma_{\text{eff}} \sqrt{L}`$ 放大，使 $`W_{\text{seq}}`$ 呈极端重尾对数正态分布，整批样本的梯度几乎全被一两条权重极大的异常轨迹垄断，归一化有效样本比（Effective Sample Size Ratio）

$$\frac{\text{ESS}}{N} = \frac{\left(\sum_{i=1}^{N} W_i\right)^2}{N \sum_{i=1}^{N} W_i^2}$$

会断崖坍塌至趋近于零。`calc/29.py` 采用双分量混合误差模型（常规词高斯微差 + 高熵分叉词重尾跳变，40,000 词元与 2,000 序列仿真示意）量化四类典型失配场景：

| 训推失配场景（序列长度 $`L`$） | 单词有效标准差 $`\sigma_{\text{eff}}`$ | 词级裁剪率 ($`|\rho_t - 1| > 0.2`$) | 整句对数和标准差 $`\sigma_{\text{seq}}`$ | 整句级 IS 有效样本比 (ESS) | Token 级截断 IS (TIS) ESS | 单词 $`k_3`$ 伪 KL 漂移 |
|---|---:|---:|---:|---:|---:|---:|
| BF16 训 / BF16 推（4K，核函数微差） | 0.0098 | 0.01% | 0.63 | 67.39% | 99.99% | 0.00005 |
| BF16 训 / FP8 推（4K 序列） | 0.0556 | 1.85% | 3.56 | 0.48% | 99.65% | 0.00159 |
| BF16 训 / FP8 推（16K 长思维链） | 0.0556 | 1.57% | 7.11 | 0.09% | 99.69% | 0.00145 |
| MoE 路由 / RoPE 失配（8K 序列） | 0.1316 | 5.33% | 11.91 | 0.05% | 98.36% | 0.00909 |

这组算术给出三条排障准则：第一，16K 长思维链下严禁对 FP8 推 / BF16 训使用未截断整句 IS——ESS 跌至 0.09% 意味着 2,000 条轨迹里仅不到 2 条主导更新，须改用 Token 级截断 IS（如单 Token 权重上限 2.0）将 ESS 守在 98.36%–99.69%。第二，Step 0 同步后须用 32 条长提示词跑对数概率对齐测试：BF16/BF16 均值绝对差应低于 0.01（裁剪率 < 0.1%），BF16/FP8 低于 0.04（裁剪率 < 2.5%），超 5% 多为 RoPE、Chat Template 或 FP8 缩放错位。第三，监控须单列 `rl_train_infer_logprob_abs_diff_mean`，将引擎数值失配与策略更新 KL 彻底分开。

## 第 5 章 · 分布式死锁、挂起故障模式与 256 卡 70B 复合故障推演

在大规模 RL 后训练值班中，最消耗人力的告警很少是进程直接退出（报错清晰、有栈可查、自动拉起），而常见于「GPU 利用率归零、全部进程存活、日志停止滚动」的静默挂起（Silent Hang）。由于 RL 作业同时跨越 Ray 分布式调度层、Python 异步协程层、vLLM/SGLang 推理引擎与 PyTorch/NCCL 集合通信层，挂起往往由两三层微小的边界条件叠加诱发。

### 5.1 Ray Actor 与对象存储（Plasma / `/dev/shm`）背压死锁

绝大多数开源与自研 RL 后训练框架（HybridFlow/verl、OpenRLHF、AReaL）以 Ray 作为分布式控制面与 Actor 进程容器[[15]](https://arxiv.org/abs/1712.05889)。上线百卡规模后，Ray 侧最高频的三类故障集中在内存与调度死锁：

1. **Plasma Object Store（`/dev/shm`）打满与 Spilling 死锁**：Ray 默认取 `/dev/shm` 的 30% 作对象存储并向磁盘溢出[[17]](https://docs.ray.io/en/latest/ray-core/objects/object-spilling.html)。若误把全词表 Logits（1,024 × 16K × 128K 达数 TB）经 `ray.put` 传回 Driver，数步即写爆内存与溢出盘并触发读写循环死锁。跨 Actor 仅允许传词元 ID（`int32`）与标量对数概率（`float32`，仅 64 MiB），取完即释放 `ObjectRef` 并挂载独立 NVMe 作溢出目录。
2. **Placement Group 碎片与僵尸占卡**：弹性扩缩或单机重启须配严格超时与 `max_restarts = 0`（由外层编排统一重建），防止挂起 Actor 占住 GPU 句柄令替换实例永久停在 `PENDING_CREATION`。
3. **Python GIL 阻塞事件循环**：禁止在异步 Rollout `asyncio` 主线程里执行长正则奖励解析、SymPy 化简或同步 `ray.get`，避免心跳超时诱发连锁重建。

### 5.2 训推握手期间的 NCCL 通讯组挂起与显存碎片泄漏

1. **非对称入组永久忙等**：NCCL 集合通信要求全部参与秩按一致顺序与张量字节数入组[[18]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)。若 16 个 Rollout 副本中任意 1 个因未排空或内部重启缺席 `update_weights`，其余副本与训练秩会满 SM 忙等挂死。
2. **PyTorch Flight Recorder 30 秒定界**：PyTorch 2.4+ 内置环形追踪缓冲可在超时前转储每条集合通信起止时间[[19]](https://pytorch.org/docs/stable/distributed.html)，生产须默认注入（对齐 [AI-05](./05-distributed-training-fault-tolerance.md)、[AI-06](./06-stragglers-silent-corruption.md)）：
   ```bash
   export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
   export TORCH_NCCL_DUMP_ON_TIMEOUT=1
   export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/var/log/nccl_flight_recorder/rank_
   export TORCH_NCCL_ENABLE_MONITORING=1
   export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=180
   export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
   ```
   超时后汇总各秩「最后一条 `STARTED` 但无 `COMPLETED`」序号，30 秒即可锁定缺席权重广播的推理副本或 DAPO 空批次 DP 秩。
3. **Sleep/Wake 周期显存基线漂移**：共置模式下若每步泄漏临时 CUDA IPC 句柄或计算图闭包（50–150 MiB/步），百步内即触发 HBM OOM。监控须绘制每步 `sleep(level=2)` 后残留显存基线（健康为约 1.4 GiB 水平线），每 10 步斜坡涨超 200 MiB 即在检查点处滚动重启。

### 5.3 256 卡 70B GRPO 复合故障推演（工程示意算例）

为串联全篇算术与排障链路，以下以一套 256×H100 SXM 80GB 集群运行 70B BF16 GRPO 推理强化学习（单步 64 提示词 × $`G=16`$ = 1,024 轨迹、初始静态 128R:128T 分离部署、128 个代码校验沙箱 Worker）为例，基于 `calc/29.py` 复盘一场四阶段复合退化与处置推演（注：以下时间线与阶段数据为结合公开框架故障机制构造的工程示意算例，全部数值均由 `python3 calc/29.py` 复算得出）：

| 演进阶段 | 平均输出长度 $`L_{\text{mean}}`$ | 卡池配比与同步策略 | 校验墙钟 (s) | 权重同步 (s) | 单步墙钟 (s) | 集群有效效能 | $`k_3`$ KL (nats) | 线上状态判据 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| P1 基线稳态 (Step 1–50) | 2,048 | 静态 128R:128T · IB BF16 | 1.41 | 2.74 | 39.2 | 81.8% | 0.04 | 健康基线 |
| P2 思维链增长 (Step 51–120) | 8,192 | 静态 128R:128T · IB BF16 | 11.28 | 2.74 | 226.3 | 66.3% | 0.08 | 训练池严重饥饿 + 1% 超时 |
| P3 沙箱风暴+失配 (Step 121–160) | 8,192 | 静态 128R:128T · 误切 FP8 推 | 12.60 | 2.74 | 270.1 | 55.6% | 0.34 | KL 激增 + 5% 死循环超时 |
| P4 治理回稳 (Step 161+) | 8,192 | 弹性 168R:88T · FP8 分桶 | 5.48 | 0.93 | 173.0 | 86.7% | 0.06 | 效能反超基线，KL 回稳 |

完整因果拆解如下：

1. **P1 基线稳态（Step 1–50）**：均值 2,048 Token，静态 128R:128T 贴近 51.2% 最优 R 占比，零超时校验 1.41 s，IB BF16 同步 2.74 s，单步 39.2 s，有效效能 81.8%，KL 为 0.04 nats。
2. **P2 思维链增长叠加 1% 超时（Step 51–120）**：输出涨至 8,192 Token，单卡饱和解码跌至 353.2 tok/s，Rollout 需求升至 27,176 GPU·s（65.0%）。静态 128R 令训练卡近半干等，叠加 1% 死循环把 10 s 沙箱拉至 11.28 s，单步胀至 226.3 s，效能落至 66.3%。
3. **P3 盲切 FP8 推理引爆失配与 5% 超时风暴（Step 121–160）**：未经对数概率对齐即切 FP8 推且沿用整句 IS，8K 失配令 ESS 崩塌并诱发 5% 死循环超时（12.60 s）与 20% 返工，KL 飙至 0.34 nats，单步恶化至 270.1 s，效能跌至 55.6% 触发早停。
4. **P4 回滚与四项治理（Step 161+）**：回滚至 Step 120 后联合执行四项修复：① 弹性重配为 168R:88T（步内主体压回 166.6 s）；② 沙箱硬超时收紧至 3 s 并加 cgroups v2 限额（5% 超时墙钟降至 5.48 s）；③ 切 16 桶 FP8 流式热同步（降至 0.93 s）；④ 改 Token 级 TIS 并过 Step 0 对齐测试。治理后单步压至 173.0 s，有效效能回升至 86.7%（较 P3 提升 31.1 个百分点），KL 稳在 0.06 nats。

## 第 6 章 · 值班 Runbook 检查清单

以下 12 条量化检查项适用于大规模 PPO / GRPO / DAPO 后训练作业的上线准入、日常巡检与应急排障。所有阈值均与 `python3 calc/29.py` 算术口径一致。

- [ ] **1. 用重尾分位（而非均值）做 Rollout 气泡准入测算**：开训前抽取 256–512 条代表性提示词摸底 P50/P95/P99 与 32K 触顶率；按 `python3 calc/29.py` 估算多副本屏障气泡，若 16 副本以上同步气泡超 50%，上线前必须启用 Partial Rollout（4K–8K 切片）或 1 步异步流式，严禁裸跑纯同步 FIFO。
- [ ] **2. 为异步与 Partial Rollout 钉死陈旧度上界与重预填监控**：1 步异步管线强制在轨迹元数据记录 `policy_version`，丢弃陈旧度 $`s > 1`$（或经消融验证的 $`s_{\max} = 2`$）的样本并监控丢弃占比（红线 ≤ 10%）；Partial Rollout 监控单步重预填耗时占比，若超 12% 则适当调大 `L_chunk`（如 4K → 8K）或保留推理侧前缀 KV 缓存。
- [ ] **3. 开启 DAPO 动态采样必做全局补齐与零方差占比监控**：绝不在各 DP 秩内独立过滤全 0 / 全 1 组；由控制面收集全局过采样结果、过滤并凑足完整全局批后再均匀切分至各 DP 秩（防 DP=8 下 $`p_{\text{trivial}}=50\%`$ 触发 40.33% 空秩死锁）。当 $`p_{\text{trivial}}`$ 连续 10 步超 55%，立即触发题库难度刷新或检查奖励函数是否退化。
- [ ] **4. 共置模式强制校验 Sleep Level 2 切换耗时、残留显存与唤醒正确性**：上线前验证 `sleep(level=2)` 后单卡残留显存稳定在 ≤ 2.0 GiB，且连续运行 20 步后残留基线斜率接近 0（每 10 步漂移 < 100 MiB，防分配器碎片或 IPC 句柄泄漏）；核实唤醒后首个解码步与未休眠实例的 Logit 一致，未漏恢复 RoPE 或量化缓冲，且未触发 15–25 s 的 CUDA Graph 重捕获。
- [ ] **5. 分离模式配置动态 R:T 弹性重配触发线**：实时监控两池等待占比 `rollout_idle_ratio` 与 `train_idle_ratio` 以及滚动 20 步平均输出长度 $`\bar{L}`$；当任意一侧池饥饿连续 15 分钟超 15%（如 $`\bar{L}`$ 由 2K 涨至 8K 令静态 128R:128T 损失 21.1 个百分点），在最近检查点窗口按 $`r^* = W_R / (W_R + W_T)`$ 自动触发节点角色翻转（单次调幅 ≥ 1 个 TP 副本单元，防频繁震荡）。
- [ ] **6. 封禁对象存储每步权重中转，强制启用分桶 NCCL 热同步**：审计训练配置，确认每步 `sync_weights` 走共置 NVLink 重分片（70B ≤ 1.0 s）或分离 400G IB 16 桶流式广播（70B ≤ 1.5 s、671B ≤ 4.0 s），120 s 步长下同步税严守 ≤ 3%；对象存储仅保留给周期性容灾检查点写入。
- [ ] **7. 独立无状态权重同步通讯组配短超时与 Flight Recorder 挂起取证**：确保权重广播使用独立于 `WORLD` 的无状态 NCCL 组，同步前执行健康副本清单校验；全量注入 `TORCH_NCCL_TRACE_BUFFER_SIZE=2000`、`TORCH_NCCL_DUMP_ON_TIMEOUT=1` 与 `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=180`。遇零 GPU 利用率或满 SM 忙等挂起时，30 秒内比对各秩最后一条未完成集合通信序号定位缺席节点。
- [ ] **8. 代码与数学校验沙箱实施四层硬隔离与 3 s 硬超时**：沙箱池与 GPU 节点物理隔离，运行在 gVisor 或 Firecracker 内，强制配置 cgroups v2（`pids.max=64`、`memory.max=1G`、`memory.swap.max=0`、`--network=none`、受限 `tmpfs`）及单用例 3 s 硬超时与 `-pgid` 强杀；单步校验超时率超 15% 或 5xx 率超 2% 时自动暂停训练更新，不把沙箱故障误判为模型零分。
- [ ] **9. 跑通 Step 0 训推对数概率对齐检验与 Token 级 TIS 保护**：每次更换推理引擎版本、开启 FP8 推理或修改 MoE 路由配置前，在同权重下用 32 条真实长提示词比对 `log pi_train` 与 `log pi_infer`；BF16/BF16 平均绝对差须 < 0.01、裁剪率 < 0.1%，BF16/FP8 须 < 0.04、裁剪率 < 2.5%。长度超过 4K 的 FP8 推理或 MoE RL 任务一律使用 Token 级截断重要性采样（TIS），禁止未截断整句级 IS。
- [ ] **10. 部署四维数值早停（KL、熵、截断率与盲测分叉）**：按第 4.2 节 PromQL 接通自动告警与暂停动作：$`k_3`$ KL 连续 3 步 > 0.18 nats、策略熵连续 5 步 < 0.08 nats、截断率 > 25%，或在线奖励涨超 15% 但私有盲测集通过率连跌 2 次评估时，自动冻结作业并保留最近 3 个健康检查点，绝不带发散继续烧卡。
- [ ] **11. 严控 Ray Object Store 传输载荷与溢出目录隔离**：代码审计确认跨 Actor 仅传递词元 ID 与标量对数概率（禁止回传 `[seq, vocab]` 完整 Logits），定期巡检 `ray memory --stats-only` 与各节点 `/dev/shm` 及独立 NVMe 溢出盘使用率（预警线 75%）；所有正则表达式解析与符号化简剥离出 `asyncio` 事件循环主线程。
- [ ] **12. 保留最近 3 份可验证检查点与 10 分钟内确定性回滚预案**：每 20–50 步异步落盘包含 Actor 权重、优化器状态、数据游标、RNG 状态与当前 `policy_version` 的完整检查点（对齐 [AI-07](./07-checkpoint-orchestration-ettr.md) 与 [AI-08](./08-training-data-pipeline-posttrain.md)）；触发数值崩溃或配置变更事故后，10 分钟内切回上一健康检查点、恢复安全超参（如降学习率 0.5×、回切 BF16 推理或收紧陈旧度至 $`s=0`$），复测 Step 0 对齐后再放量复训。

## 延伸阅读

- [AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md)：PCIe Gen5 带宽争抢、节点角色翻转与同卡混部硬边界。
- [AI-05｜大规模训练运维｜分布式训练的容错与自愈：NCCL 超时定位、硬件故障隔离与弹性恢复](./05-distributed-training-fault-tolerance.md)：NCCL 看门狗、健康探测与弹性训练容错机制。
- [AI-06｜大规模训练运维｜慢节点定位与静默数据损坏：木桶效应、硬件降频与 SDC 校验](./06-stragglers-silent-corruption.md)：千卡集群慢节点定界与数值异常排查框架。
- [AI-07｜大规模训练运维｜检查点编排与有效训练时间比（ETTR）：异步持久化、增量存盘与故障恢复算术](./07-checkpoint-orchestration-ettr.md)：持久化检查点带宽规划与回滚点设计。
- [AI-08｜大规模训练运维｜训练数据供给与后训练编排：DataLoader 饥饿、RLHF/RLVR 异步生成-训练耦合与长尾步](./08-training-data-pipeline-posttrain.md)：上游数据供给、断点续读确定性与后训练全局概览。
- [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：Continuous Batching 显存容量与长序列解码带宽算术。
- [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)：双池吞吐配比平衡公式与弹性扩缩方法。
- [AI-15｜模型网关与治理｜量化、推理引擎升级与线上质量漂移：FP8/INT4 数值退化、非确定性复现与发布评测校验](./15-quantization-drift-eval-gates.md)：FP8 权重量化误差、批不变性与浮点非结合律分析。
- [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md)：以有效卡时与单步成本取代纸面利用率的 FinOps 口径。
- [AI-23｜在线推理集群｜投机解码线上化：草稿模型与 MTP/EAGLE 路线、接受率量化与发布校验](./23-speculative-decoding-sre.md)：单序列长尾解码加速与三段 Roofline 并发拐点算术。

## 参考文献

[1] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. Proximal Policy Optimization Algorithms. arXiv:1707.06347 (2017) [https://arxiv.org/abs/1707.06347](https://arxiv.org/abs/1707.06347)

[2] Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright et al. Training language models to follow instructions with human feedback. NeurIPS 2022, arXiv:2203.02155 (2022) [https://arxiv.org/abs/2203.02155](https://arxiv.org/abs/2203.02155)

[3] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300 (2024) [https://arxiv.org/abs/2402.03300](https://arxiv.org/abs/2402.03300)

[4] DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948 (2025) [https://arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)

[5] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv:2503.14476 (2025) [https://arxiv.org/abs/2503.14476](https://arxiv.org/abs/2503.14476)

[6] Kimi Team. Kimi k1.5: Scaling Reinforcement Learning with LLMs. arXiv:2501.12599 (2025) [https://arxiv.org/abs/2501.12599](https://arxiv.org/abs/2501.12599)

[7] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. HybridFlow: A Flexible and Efficient RLHF Framework. EuroSys 2025, arXiv:2409.19256 (2024) [https://arxiv.org/abs/2409.19256](https://arxiv.org/abs/2409.19256)

[8] Jian Hu, Xibin Wu, Zilin Zhu, Xianyu, Weixun Wang et al. OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework. arXiv:2405.11143 (2024) [https://arxiv.org/abs/2405.11143](https://arxiv.org/abs/2405.11143)

[9] Zhiyu Mei, Wei Fu, Kaiwei Li, Guangju Wang, Huanchen Zhang, Yi Wu. ReaLHF: Optimized RLHF Training for Large Language Models through Parameter Reallocation. arXiv:2406.14088 (2024) [https://arxiv.org/abs/2406.14088](https://arxiv.org/abs/2406.14088)

[10] Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, Zhiyu Mei et al. AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning. arXiv:2505.24298 (2025) [https://arxiv.org/abs/2505.24298](https://arxiv.org/abs/2505.24298)

[11] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv:2412.19437 (2024) [https://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

[12] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. ACM SOSP 2023, arXiv:2309.06180 (2023) [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

[13] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang et al. SGLang: Efficient Execution of Structured Language Model Programs. NeurIPS 2024, arXiv:2312.07104 (2024) [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)

[14] Yanli Zhao, Andrew Gu, Rohan Varma, Liang Luo, Chien-Chin Huang et al. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. VLDB 2023, arXiv:2304.11277 (2023) [https://arxiv.org/abs/2304.11277](https://arxiv.org/abs/2304.11277)

[15] Philipp Moritz, Robert Nishihara, Stephanie Wang, Alexey Tumanov, Richard Liaw et al. Ray: A Distributed Framework for Emerging AI Applications. USENIX OSDI 2018, arXiv:1712.05889 (2018) [https://arxiv.org/abs/1712.05889](https://arxiv.org/abs/1712.05889)

[16] vLLM Authors. Sleep Mode — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/sleep_mode/](https://docs.vllm.ai/en/stable/features/sleep_mode/)

[17] Ray Authors. Object Spilling & Memory Management — Ray Core Documentation (2026) [https://docs.ray.io/en/latest/ray-core/objects/object-spilling.html](https://docs.ray.io/en/latest/ray-core/objects/object-spilling.html)

[18] NVIDIA. NCCL User Guide — Communicators, Fault Tolerance and Environment Variables (2026) [https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)

[19] PyTorch Authors. Distributed Communication Package (`torch.distributed`) & Flight Recorder Documentation (2026) [https://pytorch.org/docs/stable/distributed.html](https://pytorch.org/docs/stable/distributed.html)

[20] gVisor Authors. Security Model — gVisor Architecture Guide (2026) [https://gvisor.dev/docs/architecture_guide/security/](https://gvisor.dev/docs/architecture_guide/security/)

---

上一篇：[AI-08｜大规模训练运维｜训练数据供给与后训练编排：DataLoader 饥饿、RLHF/RLVR 异步生成-训练耦合与长尾步](./08-training-data-pipeline-posttrain.md) · [目录](./README.md) · 下一篇：[AI-21｜索引｜AI 基础设施 Runbook 总表与公开事故案例库](./21-ai-runbook-index.md)
