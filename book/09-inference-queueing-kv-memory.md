# AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟

> **一句话**：大语言模型在线推理同时打破传统 M/M/c 模型的三条假设：输出长度在入队时未知、显存占用随生成步数线性增长使单请求容量消耗呈二次方放大、Prefill 与 Decode 在同一批内争抢算力与显存带宽两种截然不同的硬件瓶颈。推理集群的真实天花板由 KV Cache 块池与 HBM 带宽共同划定，越过 KV 水位拐点后，默认 RECOMPUTE 抢占连同客户端超时重试会把引擎锁死在低 Goodput 的亚稳态里。
>
> 🎯 **这篇文档解决什么问题**：线上推理集群有四个反直觉现象。GPU 算力利用率（MFU）只有 15%–25%，流式吐字间隔（ITL）却卡在 20–35 ms 下不去，继续拉高并发只会打满 KV 显存；平均 QPS 纹丝不动，仅因少量长思维链或代码回复变长，KV 显存就在几十秒内贴近 100%；新进来一条 8K 长提示，正在流畅吐字的 64 条老请求同时卡顿超过 600 ms；一波 30 秒的突发退去后，流量回到原本平稳承载的水平，实例却在随后的 180 秒里持续吞吐低迷、ITL 超过 3 秒、无法自愈。
>
> 使用方式：第 1 章讲传统排队模型为何失效与连续批槽位算术；第 2 章用 Roofline 拆解 Prefill/Decode 分化与 Chunked Prefill 预算；第 3 章给出 Llama 3.1 70B 在 H100 上的 PagedAttention 容量算术与抢占代价；第 4 章用离散事件仿真复现重尾抢占亚稳态与水位护栏；第 5 章对照两起真实公开案例与一组机制推演。值班排障可直接翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **重尾输出把单请求 KV 显存成本推成二次方**：Azure LLM 数据集[[7]](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)与 213 天、1,031 万条记录的 BurstGPT[[8]](https://arxiv.org/abs/2401.17644)均表明线上响应呈强重尾。32 并发静态批里，1 条 2,000 字长尾会使 64,000 个槽位仅产出 6,300 个有效 Token（浪费 90.16%）；Orca 迭代级调度（Continuous Batching）将槽位效率提升 10.16 倍[[1]](https://www.usenix.org/conference/osdi22/presentation/yu)，Anyscale 基准测得最高 23 倍吞吐提升[[16]](https://www.anyscale.com/blog/continuous-batching-llm-inference)。即便改用连续批，Llama 3.1 70B BF16（320 KiB/tok、ITL 30 ms）下输出拉长 40 倍（100 → 4,000 Token），单请求 KV 显存时间面积仍从 0.98 放大 112.6 倍至 110.76 GiB·s。
- **Prefill 卡算力、Decode 卡带宽，不切分就会制造代际停顿**：DistServe 与 Splitwise 指出自回归推理分裂为算力密集的 Prefill（决定 TTFT）与带宽密集的 Decode（决定 TPOT/ITL）[[5]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)[[6]](https://arxiv.org/abs/2311.18677)。4×H100 SXM（聚合 3,956 TFLOPS、13.4 TB/s，拐点 295.2 FLOP/B）跑 Llama 3.1 70B（4K 上下文）时，Decode 满池（112 并发）算术强度仍仅 58.4 FLOP/B；此时插入 1 条 8K 整段 Prefill 会将单步耗时从 26.2 ms 推高到 635.8 ms（24.3 倍）。按 Sarathi-Serve 的 Chunked Prefill[[4]](https://www.usenix.org/conference/osdi24/presentation/agrawal)将单步预算压到 1,024，8K 提示拆成 8 步，单步降至 85.5 ms。
- **PagedAttention 消除碎片后，并发上限仍被物理 KV 池锁死**：vLLM 实测连续预留会浪费 60%–80% 显存，PagedAttention 将浪费压至 4% 以下[[2]](https://arxiv.org/abs/2309.06180)[[3]](https://blog.vllm.ai/2023/06/20/vllm.html)。对 70.55B 参数（BF16 权重 131.42 GiB）的 Llama 3.1 70B[[10]](https://arxiv.org/abs/2407.21783)[[11]](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)，4×H100（TP=4、利用率 0.90、每卡预留 4.00 GiB 运行时）净余总 KV 池 140.58 GiB，可存 460,663 个 BF16 Token（FP8 翻倍至 921,326），4K / 16K / 128K 硬并发上限仅为 112 / 28 / 3 条；退至 TP=2 总池仅余 4.58 GiB（15,019 Token）。
- **vLLM V1 固定 RECOMPUTE，越过 KV 拐点后重算与重试会锁死亚稳态**：vLLM V1 较 V0 吞吐提升最高 1.7 倍[[15]](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)，并固定采用 RECOMPUTE 抢占[[13]](https://docs.vllm.ai/en/stable/configuration/optimization/)[[21]](https://github.com/vllm-project/vllm/issues/18115)。重尾仿真越过 4.0 req/s 拐点到 5.0 req/s，无护栏实例触发 613 次抢占、重算 +145.0%、最大 ITL P99 升至 3,401.9 ms（约 3.4 s），Goodput 从 2.87 跌至 1.57 req/s；叠加 4 s 超时 1 次重试，30 秒 7.5 req/s 突发退回 3.6 req/s 后仍把实例锁在 0.57–0.87 req/s 谷底长达 180 秒，符合 OSDI 2022 亚稳态触发-维持闭环[[17]](https://www.usenix.org/conference/osdi22/presentation/huang-lexiang)。
- **KV 水位准入加有界排队提前弃载，是守住 Goodput 的最小代价**：加上 82% KV 水位封顶、`max_num_seqs=140` 与长度 3 的有界队列后，5.0 req/s 下零抢占、最大 ITL P99 稳守 75.7 ms、Goodput 保持 2.63 req/s（达标率 96.9%）；同一 30 秒突发中，189 次快速拒绝换回 0 抢占、2 次超时与 2.81 req/s 全周期 Goodput。

本篇首次系统展开全书「时延与显存」维度，同时衔接另外三个维度：时延与显存建立从单 Token KV 字节数、Roofline 算术强度到 TTFT/ITL 尾延迟的定量链条；算力与拓扑用 TP=2/4/8 净余算术说明卡数切分对并发上限的非线性影响（节点拓扑见 [SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)）；正确性与韧性拆解抢占活锁、亚稳态崩塌与 KV 池失配的多租户隔离边界；效能与经济性以 Goodput 取代原始吞吐。后续 [AI-10](./10-prefill-decode-disaggregation.md) 承接 PD 分离，[AI-11](./11-kv-cache-prefix-routing.md) 讲前缀复用与卸载，[AI-12](./12-model-weight-distribution-scaling.md) 讲队列扩缩，[AI-13](./13-llm-slo-token-rate-limiting.md) 讲 Token 限流；通用排队与亚稳态理论见 [CTL-02](https://zyaochen.github.io/sre-control/02-queueing-for-controllers/) 与 [CTL-03](https://zyaochen.github.io/sre-control/03-metastable-failures/)。

![显存线性增长把排队、批处理与抢占耦合成一个闭环](assets/09-inference-queueing-kv-memory/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 排队失效与连续批 | 为什么按 QPS 估容量总是失准，短请求为何被长尾拖垮 | 重尾输出、迭代级调度、KV 显存时间面积二次项 | `calc/09.py`、输出长度直方图 |
| 第 2 章 · Roofline 与分块预填充 | 为什么算力利用率低却吐字慢，长提示为何卡停全批 | 硬件拐点、Decode 带宽斜坡、Chunked Prefill | `vllm:iteration_tokens_total`、Roofline 算例 |
| 第 3 章 · 显存动力学与抢占代价 | 4×H100 真实并发上限是多少，KV 满了引擎会做什么 | PagedAttention 块池、TP 净余对比、RECOMPUTE 与 SWAP | `vllm:kv_cache_usage_perc`、`vllm:num_preemptions` |
| 第 4 章 · 重尾抢占与亚稳态崩塌 | 为什么突发退去后服务爬不出来，护栏阈值怎么定 | 重算放大、客户端重试维持环、KV 水位准入 + 弃载 | `calc/09.py` 离散事件仿真、PromQL |
| 第 5 章 · 典型故障与公开事故 | 真实集群里 KV 池与抢占调度是怎么出事的 | KV 池失配暴露、分块恢复活锁、近满池断崖 | 官方复盘与社区 Issue 日志 |
| 第 6 章 · Runbook | 值班遇到 TTFT/ITL 超标和抢占告警，第一步查什么 | 12 条量化检查项与止损处置 | PromQL、启动参数核对脚本 |

## 第 1 章 · 传统排队论为何失效：未知服务时间、重尾输出与连续批调度

在线推理集群与常规微服务最大的分水岭，在于请求入队时既不知道服务时长，也不知道峰值显存。套用按平均 QPS、固定服务时间与常驻内存推导的 M/M/c 公式，得到的容量上限在真实重尾流量面前往往成倍失准。

### 1.1 M/M/c 的三条假设在自回归推理中同时瓦解

经典多服务台排队模型（详见 [CTL-02](https://zyaochen.github.io/sre-control/02-queueing-for-controllers/)）默认每条请求占 1 个独立服务台、服务时长 $`S`$ 与在途并发无关、单请求内存占用恒定。自回归推理同时瓦解这三条假设：

1. **服务时长事前未知**：单条请求的总耗时取决于输入长度 $`S_{\text{in}}`$ 和输出长度 $`L_{\text{out}}`$，而 $`L_{\text{out}}`$ 只有在吐出 EOS 终止符或触及 `max_tokens` 时才揭晓。相同长度的两条提示，一条可能 60 字结束，另一条可能展开 3,500 字推理链。调度器在准入瞬间无法执行精确短作业优先（SJF），FastServe 才需要按已生成 Token 数构建跳级多级反馈队列（Skip-Join MLFQ）做逐 Token 抢占[[9]](https://arxiv.org/abs/2305.05920)。
2. **批内耦合使服务速率依赖并发**：GPU 将 $`B`$ 条在途请求拼成同一轮前向传播（Iteration），单步耗时 $`\Delta t(B, \sum S_{\text{ctx}})`$ 随批大小和总上下文长度递增。新准入请求会直接拉长批内其余 $`B-1`$ 条在途请求的每一个后续 Token 间隔（ITL）。
3. **显存占用在服务期内单调线性增长**：每多生成一个 Token，请求就刚性追加一份 Key/Value 张量。调度器在 $`t_0`$ 看到 KV 池尚余 25% 而放行新请求，几秒后新老请求同步生长，显存池会在零新增到达的情况下自行撞顶。

### 1.2 公开生产轨迹中的重尾特征

微软公开的 Azure LLM 推理数据集（2023 年 11 月 11 日采集，亦为 ISCA 2024 论文 Splitwise 的语料）显示，对话（Conversation）与代码（Coding）两类线上负载的输入/输出分布跨度极大且突发显著[[6]](https://arxiv.org/abs/2311.18677)[[7]](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)。BurstGPT 进一步汇总了区域性 Azure OpenAI GPT 服务 213 天内 1,031 万条真实请求，证实线上流量兼具到达突发性与响应长度重尾，显著偏离传统泊松与轻尾指数假设[[8]](https://arxiv.org/abs/2401.17644)。在推理模型与代码 Agent 场景下，输出长度方差进一步放大。按 Kingman 重交通近似，排队等待时间正比于 $`(c_a^2 + c_s^2)/2 \cdot \rho/(1-\rho)`$，当到达变异系数 $`c_a`$ 与服务时长变异系数 $`c_s`$ 同时走高时，60%–70% 的平均利用率就足以催生严重排队。

### 1.3 Static Batching 与 Continuous Batching 的槽位算术

早期静态批处理要求同批 $`B`$ 条请求同步进出，先吐出 EOS 的短请求只能填充 Padding 空转，直到批内最长的请求结束。以 `calc/09.py` 的 $`B=32`$ 算例为例：批内含 28 条 100 Token 短回复、3 条 500 Token 中等回复、1 条 2,000 Token 长尾回复。全批有效产出为：

$$T_{\text{useful}} = 28 \times 100 + 3 \times 500 + 1 \times 2{,}000 = 6{,}300\text{ tokens}$$

批平均输出仅 196.9 Token，静态批却要推进到最长的 2,000 步，耗费 $`32 \times 2{,}000 = 64{,}000`$ 个槽位-步数：28 条短槽各空转 1,900 步，3 条中槽各空转 1,500 步，有效槽位利用率低至 9.84%，空转浪费高达 90.16%（约 90.2%）。

Orca（OSDI 2022）提出的迭代级调度（Continuous Batching）把调度粒度从请求下沉到单次迭代[[1]](https://www.usenix.org/conference/osdi22/presentation/yu)：每步结束即回收吐出 EOS 的请求并补入等待队列的新请求，线性层按 Token 维度扁平拼接，注意力层按各自序列长度选择性批处理。在同组算例中，连续批即时补位可把全部 64,000 槽位转化为有效生成，槽位效率达到静态批的 10.16 倍；Anyscale 在生产级基准中也实测到最高 23 倍吞吐提升与更低的 P50 延迟[[16]](https://www.anyscale.com/blog/continuous-batching-llm-inference)。

![静态批为 1 条长尾浪费 90.2% 槽位，连续批填满空窗](assets/09-inference-queueing-kv-memory/fig-02.svg)

### 1.4 连续批之外的隐性重尾：KV 显存时间面积的二次项

Continuous Batching 消除了计算槽位空转，但显存占用随时间积分的物理规律并未改变。一条输入 $`S_{\text{in}}`$、输出 $`L_{\text{out}}`$、平均步间隔 $`\text{ITL}`$、单 Token KV 体积 $`m_{\text{kv}}`$ 的请求，在第 $`k`$ 步持有 $`(S_{\text{in}} + k) m_{\text{kv}}`$ 显存，全周期消耗的 KV 显存时间面积为：

$$A_{\text{KV}} = m_{\text{kv}} \cdot \text{ITL} \cdot \sum_{k=1}^{L_{\text{out}}} (S_{\text{in}} + k) = m_{\text{kv}} \cdot \text{ITL} \cdot \left( S_{\text{in}} L_{\text{out}} + \frac{L_{\text{out}}(L_{\text{out}} + 1)}{2} \right)$$

末项 $`L_{\text{out}}^2 / 2`$ 决定了显存成本呈二次方增长：输出翻倍，驻留时间与期间平均显存同时上升。以 Llama 3.1 70B BF16（$`m_{\text{kv}} = 320\text{ KiB/tok}`$，推导见第 3.1 节）为例，固定输入 1,024 Token、ITL 30 ms，不同输出长度的显存面积如下：

| 输出长度 $`L_{\text{out}}`$ (tok) | 生成时长 (s) | 峰值 KV 显存 (GiB) | KV 显存时间面积 (GiB·s) | 相对 100 tok 倍数 |
|---:|---:|---:|---:|---:|
| 100 | 3.0 | 0.343 | 0.98 | 1.0× |
| 200 | 6.0 | 0.374 | 2.06 | 2.1× |
| 500 | 15.0 | 0.465 | 5.83 | 5.9× |
| 1,000 | 30.0 | 0.618 | 13.96 | 14.2× |
| 2,000 | 60.0 | 0.923 | 37.07 | 37.7× |
| 4,000 | 120.0 | 1.533 | 110.76 | 112.6× |

输出拉长 40 倍（100 → 4,000 Token），峰值 KV 仅增至 4.5 倍（0.343 → 1.533 GiB），驻留 120.0 s 对应的显存时间面积却从 0.98 GiB·s 扩大到 110.76 GiB·s（112.6 倍）——1 条 4,000 字长推理占用的 KV 显存面积等价于 112 条 100 字短问答。在总 KV 池 $`M_{\text{KV}}`$ 固定时，稳态到达率上限满足 $`\lambda_{\max} \le M_{\text{KV}} / \mathbb{E}[A_{\text{KV}}]`$。业务开启长思维链开关后，即便 QPS 零增长，只要长尾拉高 $`\mathbb{E}[A_{\text{KV}}]`$，显存池就会迅速饱和。

![输出拉长 40 倍，单请求 KV 显存面积放大到 112.6 倍](assets/09-inference-queueing-kv-memory/fig-03.svg)

## 第 2 章 · Prefill 与 Decode 的 Roofline 分化及 Chunked Prefill 算术

解决槽位空转后，线上紧接着会遇到两个硬件层面的反常识现象：GPU Tensor Core 利用率常年徘徊在 10%–25% 却无法再降 ITL；新进来一条 8K 长提示就能把全部在途流式输出卡停半秒以上。用 Roofline 模型即可把这两件事算透。

### 2.1 4×H100 SXM 的硬件拐点与有效屋顶

根据 NVIDIA 官方 H100 SXM 80GB 规格[[12]](https://www.nvidia.com/en-us/data-center/h100/)，单卡 BF16 Tensor Core 稀疏标称 1,979 TFLOPS（对应 2:4 稀疏；稠密算力按 989 TFLOPS 计，FP8 稀疏 3,958 TFLOPS），HBM3 带宽 3.35 TB/s，第四代 NVLink 双向带宽 900 GB/s。4 张 H100 组成 TP=4 实例的聚合硬件上限为：

$$C_{\text{agg}} = 4 \times 989 = 3{,}956\text{ TFLOPS}, \qquad \text{BW}_{\text{agg}} = 4 \times 3.35 = 13.40\text{ TB/s}, \qquad I_{\text{ridge}} = \frac{C_{\text{agg}}}{\text{BW}_{\text{agg}}} \approx 295.2\text{ FLOP/B}$$

算术强度 $`\text{AI} = \text{FLOPs} / \text{Bytes}`$ 低于 295.2 FLOP/B 时受 HBM 带宽制约，高于拐点则受 Tensor Core 算力制约。计入实际算子效率与张量并行开销，`calc/09.py` 采用示意有效屋顶：50% MFU（1,978 TFLOPS）、70% 有效 HBM3 带宽（9.38 TB/s）及每步 2.0 ms 固定 TP AllReduce 与 kernel 启动开销。

### 2.2 Decode 在 KV 池塞满之前始终停在带宽斜坡

Llama 3.1 70B 精确参数量 $`N = 70{,}553{,}706{,}496`$（70.55B，BF16 权重 $`2N = 141.11\text{ GB}`$），$`L=80`$、$`H=8{,}192`$、$`m_{\text{kv}}=327{,}680\text{ B}`$。一次处理 $`B`$ 条 4,096 上下文请求的纯 Decode 步，每条仅生成 1 个 Token，浮点量与 HBM 访存量为：

$$\text{FLOPs}_{\text{dec}}(B) = 2 N B + 4 B L H S_{\text{ctx}}, \qquad \text{Bytes}_{\text{dec}}(B) = 2 N + B \cdot S_{\text{ctx}} \cdot m_{\text{kv}}$$

虽然增大 $`B`$ 能摊薄 141.11 GB 的权重读取，但每多 1 条请求也要多读 $`4{,}096 \times 320\text{ KiB} = 1.25\text{ GiB}`$ 历史 KV Cache，导致 AI 被渐近锁定在低位。`calc/09.py` 的各并发档位结果如下：

| Decode 并发 $`B`$ | 算术强度 (FLOP/B) | 瓶颈 | 实得算力 (TFLOPS) | 理想算力耗时 (ms) | 理想带宽耗时 (ms) | 有效步耗时 (ms) | 聚合吞吐 (tok/s) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 1.1 | Memory | 8.8 | 0.04 | 10.63 | 17.2 | 58 |
| 8 | 8.0 | Memory | 66.8 | 0.31 | 11.33 | 18.2 | 440 |
| 32 | 26.4 | Memory | 224.7 | 1.23 | 13.74 | 21.6 | 1,480 |
| 64 | 42.8 | Memory | 370.9 | 2.46 | 16.94 | 26.2 | 2,443 |
| 112 (KV 满) | 58.4 | Memory | 514.3 | 4.30 | 21.75 | 33.1 | 3,387 |
| 295 (理论参考) | 83.4 | Memory | 756.0 | 11.32 | 40.08 | 59.3 | 4,979 |

数据说明两件事：其一，即使把并发拉满到 TP=4 物理 KV 池的 4K 硬上限 $`B=112`$，算术强度仍仅 58.4 FLOP/B，实得算力 514.3 TFLOPS 只占有效屋顶 1,978 TFLOPS 的 26.0%；哪怕假设显存无限拉到 $`B=295`$，AI 也只有 83.4 FLOP/B。正如 Splitwise 与 DistServe 所揭示的，Decode 天生是带宽受限负载[[5]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)[[6]](https://arxiv.org/abs/2311.18677)，拿 Tensor Core 利用率低去触发缩容属于典型的信号错配。其二，从 $`B=1`$ 攒批到 $`B=64`$，聚合吞吐从 58 tok/s 增长 42 倍至 2,443 tok/s，单步耗时仅从 17.2 ms 温和抬升到 26.2 ms，因为权重搬运耗时被充分摊平；在安全 KV 水位内维持 32–80 并发是兼顾流畅 ITL 与单 Token 成本的甜区。

![4×H100 上 Decode 在 KV 池满前始终卡在带宽斜坡](assets/09-inference-queueing-kv-memory/fig-04.svg)

### 2.3 代际停顿与 Chunked Prefill 预算取舍

与 Decode 相反，一条 $`S_{\text{in}} = 8{,}192`$ 的新提示进入 Prefill 时，全部 Token 并行穿过线性层，因果注意力浮点量 $`2 L H S_{\text{in}}^2`$，只需读一遍权重并写一遍 KV：

$$\text{FLOPs}_{\text{pf}}(S_{\text{in}}) = 2 N S_{\text{in}} + 2 L H S_{\text{in}}^2, \qquad \text{Bytes}_{\text{pf}}(S_{\text{in}}) = 2 N + S_{\text{in}} \cdot m_{\text{kv}}$$

8K 纯 Prefill 的算术强度达 8,650.8 FLOP/B，直顶有效算力屋顶（1,971.7 TFLOPS），单次耗时 630.9 ms。若在混批引擎中将其整段塞入正在以 26.2 ms 步进的 64 条 4K Decode 批中，单步耗时立刻跃升至 635.8 ms（纯 Decode 基线的 24.3 倍），64 条老请求的流式输出全部冻结超过 0.6 秒——即 Sarathi-Serve（OSDI 2024）定义的代际停顿（Generation Stall）[[4]](https://www.usenix.org/conference/osdi24/presentation/agrawal)。

Sarathi-Serve 引入 Chunked Prefill 并在 vLLM V1 成为统一调度默认能力[[4]](https://www.usenix.org/conference/osdi24/presentation/agrawal)[[13]](https://docs.vllm.ai/en/stable/configuration/optimization/)[[15]](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)：每步设定全局 Token 预算（`--max-num-batched-tokens`），优先给活跃 Decode 每条划 1 个 Token，剩余预算切分给新提示，让 Prefill 搭着 Decode 的权重读取顺风车填满 Tensor Core。64 条 4K Decode 并存 1 条 8K 提示的各分块预算对比如下：

| 分块大小 chunk (tok) | 8K 拆步数 | 混批 AI (FLOP/B) | 混批实得算力 (TFLOPS) | 混批单步耗时 (ms) | 相对纯 Decode | 纯 Prefill 同块 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 16 | 385.0 | 1,892.4 | 46.2 | 1.8× | 38.7 |
| 1,024 | 8 | 726.7 | 1,931.7 | 85.5 | 3.3× | 75.7 |
| 2,048 | 4 | 1,408.6 | 1,953.9 | 164.1 | 6.3× | 150.9 |
| 4,096 | 2 | 2,766.3 | 1,965.7 | 321.4 | 12.3× | 305.3 |
| 8,192 (不切分) | 1 | 5,457.9 | 1,971.8 | 635.8 | 24.3× | 630.9 |

仅混入 1,024 个 Prefill Token，混批算术强度就跃升到 726.7 FLOP/B、实得算力达到 1,931.7 TFLOPS（接近有效屋顶），8K 提示拆成 8 步，单步耗时从 635.8 ms 压低到 85.5 ms；若放宽到 budget=2,048，则 4 步完成，单步 164.1 ms（AI 1,408.6 FLOP/B），更适合离线批或宽松 ITL 场景。vLLM 官方文档同样指出较小的 `max_num_batched_tokens`（如 2,048）带来更佳 ITL，较大值偏向吞吐与 TTFT[[13]](https://docs.vllm.ai/en/stable/configuration/optimization/)。但分块过小（如 512 拆 16 步）会迫使后续分块反复重读前序 KV Chunk 并拉长新请求 TTFT；当业务同时苛求超长提示低 TTFT 与 30 ms 级 ITL 时，混批已触及帕累托边界，需转向 [AI-10](./10-prefill-decode-disaggregation.md) 的 PD 分离部署。

![Chunked Prefill 把 8K 提示引发的 635.8 ms 停顿压到 85.5 ms](assets/09-inference-queueing-kv-memory/fig-05.svg)

## 第 3 章 · PagedAttention 之后的显存动力学：KV 池容量算术与抢占代价

明确算力与带宽分工后，决定在线并发上限的最硬约束落在 GPU HBM 的 KV Cache 块池上。下面直接从 Llama 3.1 70B 原始配置逐字节算出 TP=2/4/8 净余容量，再拆解池满后的抢占机制。

### 3.1 Llama 3.1 70B 单 Token KV 与 PagedAttention 分页

查核 Meta Llama 3.1 70B Instruct `config.json`[[11]](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json) 及 Llama 3 论文[[10]](https://arxiv.org/abs/2407.21783)：$`L=80`$ 层、$`H=8{,}192`$、$`n_q=64`$（单头维度 $`d_h=128`$）、GQA 键值头 $`n_{\text{kv}}=8`$、SwiGLU 中间维度 $`28{,}672`$、词表 $`128{,}256`$、最大上下文 $`131{,}072`$（128K）、默认 `bfloat16`。精确总参数量 70,553,706,496（70.55B），BF16 权重占 141.11 GB（十进制）即 131.42 GiB（二进制）。单 Token 在全 80 层的 KV 字节数为：

$$m_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/tok}$$

8 组 GQA 把单 Token KV 相对经典 64 头 MHA（2,560 KiB/tok）压缩了 8 倍；开启 FP8 KV Cache（`--kv-cache-dtype fp8`）可再减半至 160 KiB/tok（精度门禁见 [AI-15](./15-quantization-drift-eval-gates.md)）。

旧式连续内存预留因未知输出长度与碎片会浪费 60%–80% 显存，vLLM 提出的 PagedAttention 借用操作系统虚拟内存分页思想，以固定块（默认 16 Token/块，Llama 3.1 70B BF16 全卡聚合单块 5.0 MiB）按需分配并经块表映射，把显存浪费压到 4% 以下[[2]](https://arxiv.org/abs/2309.06180)[[3]](https://blog.vllm.ai/2023/06/20/vllm.html)。

### 3.2 TP=2 / 4 / 8 的净余 KV 池与并发天花板

口径说明：H100 SXM 厂商标称 80 GB HBM3[[12]](https://www.nvidia.com/en-us/data-center/h100/)，实机 `nvidia-smi` 约 81,559 MiB（≈ 79.65 GiB）；`calc/09.py` 以 80.0 GiB 作为预算基数，按 `--gpu-memory-utilization 0.90` 划出单卡 72.0 GiB 上限，再扣每卡 4.00 GiB 示意运行时与 CUDA Graph 预留（实机随分块与 Graph 档位浮动，上线前以引擎日志实测为准）。各 TP 档位净余如下：

| 指标（BF16 权重 131.42 GiB） | TP = 2 | TP = 4（推荐起点） | TP = 8 |
|---|---:|---:|---:|
| 单卡权重占用 | 65.71 GiB | 32.85 GiB | 16.43 GiB |
| 单卡净余 KV 池 | 2.29 GiB | 35.15 GiB | 51.57 GiB |
| 总 KV 池容量 | 4.58 GiB | 140.58 GiB | 412.58 GiB |
| 最大 KV 块数（16 tok/块，BF16） | 938 | 28,791 | 84,497 |
| 最大 KV Token（BF16） | 15,019 | 460,663 | 1,351,953 |
| 最大 KV Token（FP8） | 30,038 | 921,326 | 2,703,906 |
| 1K / 4K / 16K / 128K 并发上限（BF16） | 14 / 3 / 0 / 0 | 449 / 112 / 28 / 3 | 1,320 / 330 / 82 / 10 |

加卡做张量并行会让 KV 池容量呈超线性跃升：从 TP=2 扩到 TP=4，卡数翻 1 倍，单卡权重由 65.71 GiB 降至 32.85 GiB，总 KV 池却从 4.58 GiB 跃升 30.7 倍至 140.58 GiB。TP=2 虽能勉强装下权重启动进程，净余仅 15,019 Token，4K 并发只有 3 条，连 1 条 16K 请求都装不下；即便在 TP=4 下，若放开 128K 满上下文，总池也只能同时容纳 3 条满长请求。更重要的是，KV 池大小由引擎启动时扣除权重、激活工作区与 CUDA Graph 后按剩余空间动态派生，而非用户直接声明的配置项——第 5.1 节的 Cloudflare 公开事故正源于未对账这一差值。

![Llama 3.1 70B 在 TP=4 下每卡余 35.15 GiB，4K 上限 112 并发](assets/09-inference-queueing-kv-memory/fig-06.svg)

### 3.3 池满抢占：SWAP 与 RECOMPUTE 的正反馈环

当活跃批集体向前生成导致空闲物理块耗尽时，引擎只能按 LIFO 顺序抢占（驱逐）部分活跃请求释放块，否则整个活跃批会陷入显存死锁。主流抢占策略分两条路径：

- **SWAP（换出到主机内存）**：经 PCIe 将被驱逐请求的 KV 块异步拷入锁页主机内存（`--swap-space`），恢复时拷回。单条 4K 请求在 TP=4 下每卡搬运 320 MiB，PCIe Gen5 x16 按 40 GB/s 有效带宽算往返约 16 ms，但高并发同时换出会挤爆 PCIe 并显著增加异步状态管理复杂度。
- **RECOMPUTE（清空 KV，恢复时重新 Prefill）**：直接释放物理块零拷贝退回等待队首，恢复时把「原始提示 + 已生成 Token」拼在一起重新执行 Prefill。

vLLM V1 官方文档与维护者在 Issue #18115 中确认，V1 固定采用 RECOMPUTE 且不再支持运行期 `--preemption-mode` 切换，因为重算在 V1 架构下综合开销更低[[13]](https://docs.vllm.ai/en/stable/configuration/optimization/)[[21]](https://github.com/vllm-project/vllm/issues/18115)。但 RECOMPUTE 在持续过载时会把显存瓶颈迅速转化为算力自噬：重尾并发拉满 KV 池 → 触发 RECOMPUTE 驱逐活跃请求 → 提示与已生成字数全部重新 Prefill → 重算 Token 吞噬每步迭代预算并拖慢在途批、拉长所有请求驻留 → 外部客户端因 TTFT/ITL 超时发起重试，把二次流量灌回满池。在本文第 4 章的 5.0 req/s 仿真里，这套循环把 Prefill 重算放大到 +145.0%、ITL 推至 3.4 s（3,401.9 ms）；打破闭环的关键是在入口施加 82% KV 水位封顶加有界排队。

![KV 耗尽触发重算抢占，把算力耗尽并锁死在亚稳态循环](assets/09-inference-queueing-kv-memory/fig-07.svg)

## 第 4 章 · 重尾输出下的抢占抖动与亚稳态尾延迟崩塌

静态容量算术只能给出 460,663 Token 的天花板，无法预测越过拐点后的动态相变。本章使用 `calc/09.py` 的迭代级离散事件仿真器，在 4×H100 Llama 3.1 70B（BF16、KV 池 460,663 Token、`max_num_batched_tokens=1024`）上执行两组受控实验，量化 Goodput 悬崖与亚稳态锁定。

### 4.1 仿真口径与对照策略

仿真器按 vLLM V1 调度顺序推进每一步：先为 `running` 集合分配 Token 预算与 KV 槽位（池满则队尾 LIFO 驱逐，并将 `prompt_len + gen_done` 退回 `waiting` 队首重算），再用剩余预算分块准入 `waiting` 队列，最后用第 2 章校准的 4×H100 混批步耗时函数推进时钟。

示意重尾负载：输入提示 75% 为 $`U[512, 1536]`$、25% 为 $`U[2048, 4096]`$（均值约 1,536）；输出长度 75% 为 $`U[100, 300]`$、25% 为 $`U[1800, 4200]`$（均值约 900，单请求峰值 KV 最高约 8,296 Token）。Goodput 口径要求已完成请求同时满足 $`\text{TTFT} \le 2.0\text{ s}`$ 且单请求 $`\text{ITL P99} \le 120\text{ ms}`$。

对照组设两套策略：无护栏组采用常见高并发默认值 `max_num_seqs=256`、无水位拦截、无限等待队列；护栏组设为 `max_num_seqs=140`、82% KV 水位准入保护（入场前校验已用 KV 加该请求完整剩余 Prefill 不超 82%，预留 18% 给在途 Decode 生长）与长度 3 的有界等待队列（超队快速返回 429）。

### 4.2 到达率扫描：4.0 req/s 之后的 Goodput 悬崖

在 240 s 仿真窗口（前 60 s 预热，后 180 s 稳态统计）内扫描到达率 $`\lambda \in [1.5, 5.0]`$ req/s，`calc/09.py` 输出如下：

| 到达率 $`\lambda`$ (req/s) | 无护栏 Goodput | 无护栏达标率 | 无护栏 TTFT P99 (ms) | 无护栏最大 ITL P99 (ms) | 无护栏抢占 (重算放大) | 护栏组 Goodput | 护栏组达标率 | 护栏组最大 ITL P99 (ms) | 护栏组抢占 / 拒绝 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 1.29 | 100.0% | 485 | 75.7 | 0 (+0.0%) | 1.29 | 100.0% | 75.7 | 0 / 0 |
| 2.0 | 1.68 | 100.0% | 451 | 75.7 | 0 (+0.0%) | 1.68 | 100.0% | 75.7 | 0 / 0 |
| 2.5 | 2.03 | 100.0% | 482 | 75.7 | 0 (+0.0%) | 2.03 | 100.0% | 75.7 | 0 / 0 |
| 3.0 | 2.47 | 100.0% | 543 | 75.7 | 0 (+0.0%) | 2.48 | 100.0% | 75.7 | 0 / 1 |
| 3.5 | 2.74 | 100.0% | 622 | 75.7 | 0 (+0.0%) | 2.73 | 100.0% | 75.7 | 0 / 2 |
| 4.0 | 2.87 | 99.6% | 1,263 | 75.7 | 88 (+9.5%) | 2.73 | 98.8% | 75.7 | 0 / 82 |
| 4.5 | 1.77 | 72.0% | 45,283 | 2,636.8 | 477 (+91.5%) | 2.71 | 97.6% | 75.7 | 0 / 184 |
| 5.0 | 1.57 | 72.0% | 73,634 | 3,401.9 | 613 (+145.0%) | 2.63 | 96.9% | 75.7 | 0 / 291 |

注：稳态仅计到达时间在 `[60 s, 240 s)` 且窗口内完成的请求，跨 240 s 截断线的长输出使低负载完成率略低于 $`\lambda`$，同条件对照不影响两组剪刀差。

扫描揭示三个规律：第一，抢占抬头前几乎没有渐进坡度——1.5 到 3.5 req/s 间无护栏 TTFT P99 仅 451–622 ms、最大 ITL P99 稳定在 75.7 ms、零抢占；4.0 req/s 处首次出现 88 次抢占（Decode 抢占 51 次，重算 +9.5%）并触及 2.87 req/s 的局部 Goodput 峰值。第二，再加 12.5% 流量到 4.5 req/s 即发生断崖：抢占跃至 477 次（重算 +91.5%），TTFT P99 跳到 45.3 s，最大 ITL P99 升至 2,636.8 ms，Goodput 跌到 1.77 req/s；到 5.0 req/s 时累计 613 次抢占（Decode 抢占 403 次）、重算放大 +145.0%（逾半数 Prefill 计算为无效重算），Goodput 跌至 1.57 req/s，总吞吐也从 2.88 跌至 2.18 req/s。第三，护栏组在 4.0 req/s 仅让渡不到 5% 极限峰值（2.73 vs 2.87 req/s），便换来 4.5–5.0 req/s 全程 0 抢占、75.7 ms 恒定最大 ITL P99 与 2.63 req/s 高稳 Goodput（高出无护栏 67.5%）。

![越过 4.0 req/s 拐点，无护栏 Goodput 从 2.87 跌到 1.57](assets/09-inference-queueing-kv-memory/fig-08.svg)

### 4.3 突发脉冲实验：30 秒尖峰锁死实例 180 秒

Huang 等人（OSDI 2022）研究了 11 个组织的 22 起亚稳态事故，指出其核心在于短暂触发事件撤除后，维持效应仍把系统扣留在坏状态[[17]](https://www.usenix.org/conference/osdi22/presentation/huang-lexiang)（控制论分析见 [CTL-03](https://zyaochen.github.io/sre-control/03-metastable-failures/)）。用 `calc/09.py` 构造 300 s 脉冲：90 s @ 3.6 req/s → 30 s @ 7.5 req/s → 180 s @ 3.6 req/s，客户端设 4.0 s TTFT 超时并重试 1 次。每 30 s 窗口采样如下：

| 窗口终点 $`t`$ (s) | 阶段 | 无护栏 KV | 无护栏活跃/等待 | 无护栏抢占 | 无护栏 Goodput | 护栏组 KV | 护栏组抢占 | 护栏组 Goodput |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 30 | 预热 3.6 | 20.7% | 43 / 0 | 0 | 1.53 | 20.7% | 0 | 1.53 |
| 60 | 稳态 3.6 | 41.3% | 82 / 0 | 0 | 2.73 | 39.6% | 0 | 2.67 |
| 90 | 稳态 3.6 | 58.5% | 103 / 0 | 0 | 2.80 | 57.5% | 0 | 2.77 |
| 120 | 突发 7.5 结束 | 98.2% | 201 / 34 | 9 | 3.70 | 79.1% | 0 | 3.90 |
| 150 | 退回 3.6 | 99.8% | 182 / 9 | 118 | 0.80 | 80.0% | 0 | 3.43 |
| 180 | 退回 3.6 | 100.0% | 158 / 33 | 181 | 0.73 | 82.0% | 0 | 2.87 |
| 210 | 退回 3.6 | 99.9% | 164 / 33 | 168 | 0.73 | 80.8% | 0 | 3.03 |
| 240 | 退回 3.6 | 98.5% | 154 / 15 | 171 | 0.57 | 81.9% | 0 | 3.37 |
| 270 | 退回 3.6 | 99.1% | 157 / 13 | 116 | 0.67 | 72.4% | 0 | 2.57 |
| 300 | 退回 3.6 | 100.0% | 167 / 21 | 115 | 0.87 | 71.8% | 0 | 3.17 |

突发前（$`t=90\text{ s}`$）无护栏组十分平稳：KV 58.5%、0 抢占、Goodput 2.80 req/s。30 秒突发将活跃数拉到 201 条、KV 顶到 98.2% 并触发最初 9 次抢占。尽管第 120 秒起外部流量已完全退回 3.6 req/s，RECOMPUTE 与超时重试的联合维持效应仍使无护栏组在随后 180 秒内每 30 s 爆发 115–181 次抢占，KV 贴死 98.5%–100.0%，Goodput 跌至 0.57–0.87 req/s（第 240 秒谷底 0.57 req/s）。全周期无护栏累计 878 次抢占（Decode 抢占 499 次）、重算 +152.8%、528 次超时，Goodput 仅 1.02 req/s（达标率 40.7%）、TTFT P99 4,829 ms、最大 ITL P99 3,073.6 ms。

反观护栏组，突发期通过 189 次快速拒绝把 KV 稳控在 79.1%–82.0%，全程 0 抢占、仅 2 次超时；突发撤除后窗口 Goodput 保持 2.57–3.43 req/s，第 270–300 s KV 自然回落到 72.4% 与 71.8%，全周期 Goodput 达 2.81 req/s（达标率 98.3%），最大 ITL P99 恒定 75.7 ms。

![30 秒突发退去后，无护栏实例仍被重算锁死 180 秒](assets/09-inference-queueing-kv-memory/fig-09.svg)

### 4.4 三条工程护栏原则

1. **为在途 Decode 预留 15%–20% KV 生长缓冲**：收紧 `max_num_seqs`（不沿用 256/512 默认值），活跃池越过 80%–85% 即停止准入新长 Prefill，并校验完整剩余 Prefill 而非单块预算。
2. **有界等待队列配快速 429 弃载**：排队超过 TTFT SLO 的请求即使算完也不计入 Goodput，还会诱发重试放大；单实例等待队封顶 3–8 条，过载交前置网关跨副本调度或降级（[AI-13](./13-llm-slo-token-rate-limiting.md)、[AI-14](./14-model-gateway-routing-fallback.md)）。
3. **亚稳态解锁需要迟滞降载**：一旦进入「KV ≥ 95% + 持续抢占」，单纯把流量降回稳态基线无法解套，需将副本权重临时压至 0 或额定流量的 30% 以下，待 KV 跌破 60% 且连续 30 s 零抢占后再阶梯放回流量。

## 第 5 章 · 典型故障与公开事故：KV 池失配、分块恢复活锁与近满池断崖

2025 至 2026 年，长上下文模型、vLLM V1 分块调度与分离架构大规模投产后，KV 池容量边界与抢占路径在真实平台与主流开源引擎中接连暴露出典型故障。

### 5.1 【公开事故】Cloudflare Workers AI GLM-5.3（2026 年 8–9 月）：KV 池小于上下文上限引发跨请求页面暴露

2026 年 10 月 26 日，Cloudflare 与 SGLang 团队（LMSYS）联合披露：2026 年 8 月 27 日至 9 月 9 日间，Workers AI 的 `@cf/zai-org/glm-5.3` 共 155 条响应混入同一模型近期其他客户请求的数据片段，受影响请求全部来自超过 681,280 Token 的超长提示[[18]](https://blog.cloudflare.com/kv-cache-exposure-remediation/)[[19]](https://www.lmsys.org/blog/2026-10-26-cf-security)。其余 Workers AI 模型未受影响，日志也未发现恶意利用证据。

两层根因叠加触发了该事故。第一层是 KV 池与上下文窗口失配：Cloudflare 为 GLM-5.3 配置了 1,048,576 Token（1M）上下文，但其 SGLang Prefill GPU 启动后实际剩余 KV 池仅能容纳 681,280 Token[[18]](https://blog.cloudflare.com/kv-cache-exposure-remediation/)。KV 池由剩余 HBM 动态派生，引擎不强制与上下文上限对齐；上线前团队已知该池容差，预期引擎会对超池请求返回错误，且长上下文测试返回了正常响应，因而未在上线前拦下该缺陷。第二层是 SGLang PD 分离路径的拒绝缺陷：引擎释放 KV 页时不作清零，依赖新请求覆写与页生命周期隔离租户；超长提示在调度器经 `Req.set_finish_with_abort` 将拒绝信息记入 `to_finish`（而非 `finished_reason`）并替换为 1-Token 占位符，但 Prefill 准入队列检查 `req.finished()` 仍为 `False`，从而放行了已拒绝请求[[18]](https://blog.cloudflare.com/kv-cache-exposure-remediation/)[[19]](https://www.lmsys.org/blog/2026-10-26-cf-security)：
1. Bootstrap 阶段，Decode 按原始提示长度预留对应数量（如 8 页）物理 KV 页；
2. Prefill 仅对 1-Token 占位符执行前向计算，经 Mooncake RDMA 传完 1 页即发出传输完成信号；
3. Decode 放行交接并在注意力计算中读取全部预留页，除第 0 页被覆写外，其余页保留了前序其他用户的 KV 状态，模型遂以 HTTP 200 返回混杂他人会话的连贯回复。

时间线与修复：9 月 8 日 23:11 UTC 经 HackerOne 收到 Knostic 研究员报告；9 月 9 日 13:22 UTC 宣布安全事故并于 25 分钟内用双账号复现，14:00 UTC 将模型设为私有下线（40 分钟内止损），14:52 UTC 调整配置使 Prefill KV 池扩至约 204 万 Token（约 2× 上下文窗口），19:04 UTC 完成带引擎拒绝补丁的全量重建并复测通过，19:40 UTC 恢复公网服务[[18]](https://blog.cloudflare.com/kv-cache-exposure-remediation/)。SGLang 上游在 v0.5.20–v0.5.22 中经 PR #36988、#38935 修复分离路径的拒绝准入（Cloudflare 提出的 #38704 含传输 Token 数校验，上游未合入，改为在 #39500 提供可选的 Adler-32 传输校验和），并同步修补了 PD 异步 RDMA 未落盘即复用槽位的竞态（Deferred KV Release，详见 [AI-10](./10-prefill-decode-disaggregation.md)）[[18]](https://blog.cloudflare.com/kv-cache-exposure-remediation/)[[19]](https://www.lmsys.org/blog/2026-10-26-cf-security)。上线门禁需要直接从运行中引擎日志或指标核对「实际 KV 池 ≥ `max_model_len`（建议 ≥ 2×）」，并在长上下文验收中检查输出语义正确性。

### 5.2 【公开事件·审计报告】vLLM V1 Issue #25538 与 #18115（2025 年）：分块预填充恢复活锁与近满池吞吐断崖

2025 年 vLLM V1 全面推行 Chunked Prefill 与固定 RECOMPUTE 后，开源社区记录了两起高度互补的运行期实测与缺陷报告。

第一起是分块预填充下的步级恢复活锁（vLLM Issue #25538）。2025 年 9 月 24 日，社区提交 Issue #25538 指出 `vllm/v1/core/sched/scheduler.py` 第 473 行在恢复一条长 Prefill 被抢占请求（`max_num_batched_tokens < prefill_len`）时，仅按当前步的 `token_budget` 申请 KV 槽位而未确认剩余池容能否装下整条长提示[[20]](https://github.com/vllm-project/vllm/issues/25538)。请求本步刚算完首块，下一步申请次块 KV 即因显存不足再次被抢占清空，下一轮又因只看 `token_budget` 再次恢复，陷入「恢复 → 算一块 → 池满 → 再抢占」的死循环。10 月 27 日另一名用户（Angazenn）确认复现并报告该循环拖慢了整机推理[[20]](https://github.com/vllm-project/vllm/issues/25538)。这也直接解释了本文第 4.1 节护栏组为何要求按完整剩余 `remaining_prefill` 而非首块大小做准入检查。

第二起是近 100% KV 水位下的 RECOMPUTE 吞吐断崖（vLLM Issue #18115）。2025 年 7 月 28 日，社区用户（jmkuebler）在 Issue #18115 贴出按 10 秒采样的真实 V1 引擎日志[[21]](https://github.com/vllm-project/vllm/issues/18115)：
- `06:40:59` 至 `06:44:39`：`Running: 8 reqs, Waiting: 0 reqs`，`GPU KV cache usage` 从 91.2% 线性爬到 99.7%，期间 `Avg generation throughput` 稳稳停在 236.8–241.6 tokens/s；
- `06:44:49`：KV 触顶回落到 90.1%，生成吞吐降至 207.7 tokens/s；
- `06:44:59` 至 `06:45:59`：并发仍显示 8 条运行、0 条等待，KV 占用在 88.9%–98.1% 间锯齿震荡，`Avg generation throughput` 却从 237.6 tokens/s 垂直坠落至 9.1–11.2 tokens/s，有效生成速率损失超过 95%[[21]](https://github.com/vllm-project/vllm/issues/18115)。

这两份一手记录共同凸显了 KV 池过载的无预警悬崖特征：91% 到 99.7% 之间吞吐曲线几乎平坦，越过 100% 物理块边界的瞬间即由 RECOMPUTE 接管算力。此外维护者在 #18115 中确认 V1 固定使用 RECOMPUTE，旧脚本遗留非默认 `--preemption-mode` 会触发回退 V0 或在 `VLLM_USE_V1=1` 下报 `NotImplementedError`。

### 5.3 【示意】重尾推理突发脉冲诱发 RECOMPUTE 亚稳态锁死与两阶段恢复推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/09.py` 4b 实验）。某在线代码辅助推理服务以 4×H100 SXM（TP=4）运行 Llama 3.1 70B BF16（KV 池 460,663 Token、`max_num_batched_tokens=1024`、`max_num_seqs=256`），网关设 4.0 s TTFT 超时并重试 1 次。稳态 3.6 req/s 下（25% 为 1,800–4,200 Token 重尾输出），KV 水位 41.3%–58.5%，ITL P99 75.7 ms，Goodput 2.80 req/s。

1. **触发（T+90 s 到 T+120 s）**：上游批任务误入在线池，到达率 30 秒内跃至 7.5 req/s，无水位保护令实例吞下 201 条活跃请求，KV 冲至 98.2%、等待 34 条，触发最初 9 次抢占。
2. **锁定（T+120 s 到 T+300 s）**：切走批任务使流量退回 3.6 req/s 后，随后 180 秒内每 30 s 仍有 115–181 次 RECOMPUTE 抢占，KV 贴死 98.5%–100.0%，最大 ITL P99 达 3,073.6 ms、TTFT P99 达 4,829.0 ms，激发 528 次超时重试，窗口 Goodput 锁死在 0.57–0.87 req/s。监控上 GPU 算力接近满载，若误判为正常高负载而等待自愈，故障将持续锁死。
3. **止损与根治**：紧急期在负载均衡层将故障副本压至额定流量的 30% 以下或摘流、超时队列直返 429，待在途长尾排空、KV 跌破 60% 且连续 30 s 零抢占后阶梯恢复；长期将 `max_num_seqs` 收敛至 140 并接入 82% KV 水位准入与长度 3 有界队列，同脉冲下以 189 次快速拒绝换回 0 抢占、2 次超时与 2.81 req/s 全周期 Goodput。

## 第 6 章 · Runbook：推理集群排队与 KV 显存排障清单

以下 12 条检查项以 4×H100 跑 Llama 3.1 70B BF16（TP=4）为参考基线，其它模型与卡型先运行 `python3 calc/09.py`（全书收口后亦可通过 `python3 tools/arith.py` 调用）重算净余 KV 池。指标名对齐 vLLM 官方 Prometheus 口径[[14]](https://docs.vllm.ai/en/stable/usage/metrics/)（注：Prometheus 客户端在 `/metrics` 导出 Counter 时通常自动追加 `_total` 后缀，如 `vllm:num_preemptions_total`）。

- [ ] **1. 上线前核对 KV 池容量与 `max_model_len` 对账**：从启动日志提取 `GPU KV cache size: <N> tokens` 并比对 `--max-model-len`。实际 KV 池低于 `2 * max_model_len`（尤其低于 `1 * max_model_len`，见第 5.1 节事故）则拦截发布，通过提高 TP、启用 `--kv-cache-dtype fp8`、调低 `--max-model-len` 或缩减 CUDA Graph 档位扩池后再上线。
- [ ] **2. 校验单卡净余显存与 TP 档位**：运行 `python3 calc/09.py` 核对 `72.0 - weights/TP - runtime_overhead`（按 H100 80GB、`gpu_memory_utilization=0.90`）。单卡净余 KV 低于 15 GiB（如 70B 跑 TP=2 仅余 2.29 GiB）时不适合在线重尾服务，升档 TP 或改用量化权重。
- [ ] **3. 监控 KV 水位预警与准入红线**：PromQL `max by (instance) (vllm:kv_cache_usage_perc)`。持续 30 s 超过 `0.80` 预警并下调网关权重；超过 `0.85` 停止派发新长上下文请求并触发弃载；触及 `0.95` 立即联动第 4 项排查抢占。
- [ ] **4. 监控抢占速率（早于 GPU 利用率捕获崩塌）**：PromQL `sum by (instance) (rate(vllm:num_preemptions_total[1m]))`。正常交互集群长期为 `0`；持续 1 分钟大于 `0.05/s`（约 3 次/分）即判定越过 KV 拐点，立即下调入口并发或切走 30%–50% 流量，不要等待 GPU 利用率告警。
- [ ] **5. 拆分 TTFT 排队耗时与纯 Prefill 计算耗时**：PromQL 对比 `histogram_quantile(0.99, sum by (le) (rate(vllm:request_queue_time_seconds_bucket[2m])))` 与 `histogram_quantile(0.99, sum by (le) (rate(vllm:request_prefill_time_seconds_bucket[2m])))`。排队耗时占 TTFT P99 超 40% 说明入口积压或 KV 池阻塞，走扩容或弃载；纯 Prefill 主导则查超长提示突增、Prefix 命中率下滑（[AI-11](./11-kv-cache-prefix-routing.md)）或过小的分块预算。
- [ ] **6. 排查 ITL P99 突刺与代际停顿**：PromQL 对比 `vllm:inter_token_latency_seconds` 的 P99 与 P50。若 P50 稳定在 25–35 ms 而 P99 超 150 ms 且零抢占，查 `histogram_quantile(0.99, sum by (le) (rate(vllm:iteration_tokens_total_bucket[2m])))`；迭代 Token 频繁超 2,048 时将 `--max-num-batched-tokens` 下调至 `1024` 或 `2048` 压平代际停顿。
- [ ] **7. 监测输出长度重尾漂移**：PromQL `histogram_quantile(0.95, sum by (le) (rate(vllm:request_generation_tokens_bucket[5m]))) / (sum(rate(vllm:request_generation_tokens_sum[5m])) / sum(rate(vllm:request_generation_tokens_count[5m])))`。比值超过 4.0 或 P95 较基线翻倍时，按第 1.4 节二次面积公式重算容量，并在网关对长生成租户设独立配额与 `max_tokens` 封顶（[AI-13](./13-llm-slo-token-rate-limiting.md)）。
- [ ] **8. 解锁 RECOMPUTE 亚稳态死锁**：若单实例同时满足 `vllm:kv_cache_usage_perc > 0.95`、`rate(vllm:num_preemptions_total[1m]) > 0.5` 且流量回落 2 分钟仍未恢复，先在负载均衡层摘流或压至额定 QPS 的 30% 以下并临时关闭上游重试；待 `vllm:kv_cache_usage_perc < 0.60` 且连续 30 s 零抢占后，每 30 s 阶梯加 25% 恢复流量。
- [ ] **9. 收敛 `max_num_seqs` 与有界等待队列**：按 `floor(KV_pool_tokens * 0.80 / expected_peak_context_tokens)` 核定 `--max-num-seqs`（如 4×H100 70B 重尾负载取 110–140，不留默认 256+），并在前置网关将单副本 `vllm:num_requests_waiting` 封顶 3–8 条（或估算排队超 TTFT SLO 50% 即返 HTTP 429）。
- [ ] **10. 审计 vLLM V1 废弃参数**：执行 `ps -ef | grep vllm` 或核查 Deployment YAML，清除 V1 不支持的 `--preemption-mode swap`（防止隐式回退 V0 或 `NotImplementedError`，见第 5.2 节 Issue #18115），确认未显式关闭 `--enable-chunked-prefill`。
- [ ] **11. 避免按 GPU 算力利用率做 Decode 缩容**：核查 HPA/KEDA 规则，若仍挂在 `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE < 30%` 等算力利用率上则摘除该缩容条件；改以 `vllm:kv_cache_usage_perc`（目标 65%–70%）与 `vllm:num_requests_waiting` 驱动扩缩（[AI-12](./12-model-weight-distribution-scaling.md)）。
- [ ] **12. 判定何时升级 FP8 KV 或 PD 分离**：若在 `--max-num-batched-tokens=1024` 与 80% KV 准入下仍无法兼顾长提示 TTFT P99 ≤ 2 s 与 ITL P99 ≤ 100 ms，或 16K+ 请求占比超 30% 使单副本并发低于 30 条，优先评估 FP8 KV Cache 翻倍显存池（过 [AI-15](./15-quantization-drift-eval-gates.md) 评测门禁），并规划演进至 [AI-10](./10-prefill-decode-disaggregation.md) 的 PD 分离架构。

## 延伸阅读

- 📎 [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)：当 Chunked Prefill 触及 TTFT 与 ITL 的帕累托边界时，两阶段独立池化配比与 RDMA 传输隔离设计。
- 📎 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)：通过系统提示前缀复用与 DRAM/SSD 分级卸载压缩有效 KV 占用与 Prefill 计算量。
- 📎 [AI-12｜在线推理集群｜大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩](./12-model-weight-distribution-scaling.md)：为什么不能按 GPU 算力利用率扩缩，以及基于 KV 水位与等待队列的弹性闭环。
- 📎 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md)：将本篇的二次 KV 显存面积转化为多租户 Token 级限流与准入配额。
- 📎 [CTL-02｜控制论底座｜排队论给控制器的约束：利特尔定律、利用率拐点、尾延迟放大与滞后信号](https://zyaochen.github.io/sre-control/02-queueing-for-controllers/)：传统 M/M/c、Kingman 突发度近似、利特尔定律与滞后信号的系统推导。
- 📎 [CTL-03｜控制论底座｜亚稳态故障：触发与维持效应、迟滞环、重试放大与恢复所需的降载深度](https://zyaochen.github.io/sre-control/03-metastable-failures/)：触发-维持效应与恢复迟滞环的一般控制论模型。
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)：TTFT、TPOT、ITL 与单请求抢占事件的 OpenTelemetry 语义埋点实践。
- 📎 [SYS-18｜AI 系统｜AI 节点系统解剖：HGX/NVL72 机内拓扑、内核驱动、锁页内存风暴与统一内存](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)：H100 HBM3 带宽、NVLink 域与 PCIe 路径的底层硬件拓扑。

## 参考文献

[1] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun. Orca: A Distributed Serving System for Transformer-Based Generative Models. USENIX OSDI '22 (2022) [https://www.usenix.org/conference/osdi22/presentation/yu](https://www.usenix.org/conference/osdi22/presentation/yu)

[2] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. ACM SOSP '23, arXiv:2309.06180 (2023) [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

[3] vLLM Team. vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention. vLLM Blog (2023) [https://blog.vllm.ai/2023/06/20/vllm.html](https://blog.vllm.ai/2023/06/20/vllm.html)

[4] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav Gulavani, Alexey Tumanov, Ramachandran Ramjee. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. USENIX OSDI '24 (2024) [https://www.usenix.org/conference/osdi24/presentation/agrawal](https://www.usenix.org/conference/osdi24/presentation/agrawal)

[5] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. USENIX OSDI '24 (2024) [https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

[6] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, Ricardo Bianchini. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. IEEE/ACM ISCA '24, arXiv:2311.18677 (2024) [https://arxiv.org/abs/2311.18677](https://arxiv.org/abs/2311.18677)

[7] Microsoft Azure. Azure LLM Inference Dataset 2023. AzurePublicDataset GitHub Repository (2024) [https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)

[8] Yuxin Wang, Yuhan Chen, Zeyu Li, Xueze Kang, Yuchu Fang, Yeju Zhou, Yang Zheng, Zhenheng Tang, Xin He, Rui Guo, Xin Wang, Qiang Wang, Amelie Chi Zhou, Xiaowen Chu. BurstGPT: A Real-world Workload Dataset to Optimize LLM Serving Systems. arXiv:2401.17644 (2024, rev. 2025) [https://arxiv.org/abs/2401.17644](https://arxiv.org/abs/2401.17644)

[9] Bingyang Wu, Yinmin Zhong, Zili Zhang, Shengyu Liu, Fangyue Liu, Yuanhang Sun, Gang Huang, Xuanzhe Liu, Xin Jin. Fast Distributed Inference Serving for Large Language Models. arXiv:2305.05920 (2023, rev. 2024) [https://arxiv.org/abs/2305.05920](https://arxiv.org/abs/2305.05920)

[10] Meta Llama Team. The Llama 3 Herd of Models. arXiv:2407.21783 (2024) [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[11] Meta / NousResearch Mirror. Meta-Llama-3.1-70B-Instruct config.json. Hugging Face (2024) [https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)

[12] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[13] vLLM Authors. Optimization and Tuning — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/configuration/optimization/](https://docs.vllm.ai/en/stable/configuration/optimization/)

[14] vLLM Authors. Production Metrics — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/usage/metrics/](https://docs.vllm.ai/en/stable/usage/metrics/)

[15] vLLM Team. vLLM V1: A Major Upgrade to vLLM's Core Architecture. vLLM Blog (2025) [https://blog.vllm.ai/2025/01/27/v1-alpha-release.html](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)

[16] Cade Daniel, Chen Shen, Eric Liang, Richard Liaw. How continuous batching enables 23x throughput in LLM inference while reducing p50 latency. Anyscale Blog (2023) [https://www.anyscale.com/blog/continuous-batching-llm-inference](https://www.anyscale.com/blog/continuous-batching-llm-inference)

[17] Lexiang Huang, Matthew Magnusson, Abishek Bangalore Muralikrishna, Salman Estyak, Rebecca Isaacs, Abutalib Aghayev, Timothy Zhu, Aleksey Charapko. Metastable Failures in the Wild. USENIX OSDI '22 (2022) [https://www.usenix.org/conference/osdi22/presentation/huang-lexiang](https://www.usenix.org/conference/osdi22/presentation/huang-lexiang)

[18] Kevin Flansburg, Michelle Chen. Cross-request KV cache exposure in the GLM-5.3 Workers AI model, and our remediation with SGLang. Cloudflare Blog (2026) [https://blog.cloudflare.com/kv-cache-exposure-remediation/](https://blog.cloudflare.com/kv-cache-exposure-remediation/)

[19] SGLang Team. SGLang security update: improving request isolation. LMSYS Org Blog (2026) [https://www.lmsys.org/blog/2026-10-26-cf-security](https://www.lmsys.org/blog/2026-10-26-cf-security)

[20] vLLM Contributors. Issue #25538: [Bug]: performance regression caused by frequently preempting and resuming a request. GitHub (2025) [https://github.com/vllm-project/vllm/issues/25538](https://github.com/vllm-project/vllm/issues/25538)

[21] vLLM Contributors. Issue #18115: [Usage]: --preemption-mode is not supported by the V1 Engine. Falling back to V0. GitHub (2025) [https://github.com/vllm-project/vllm/issues/18115](https://github.com/vllm-project/vllm/issues/18115)

---

上一篇：[AI-08｜大规模训练运维｜训练数据供给与后训练编排：DataLoader 饥饿、RLHF/RLVR 异步生成-训练耦合与长尾步](./08-training-data-pipeline-posttrain.md) · [目录](./README.md) · 下一篇：[AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)
