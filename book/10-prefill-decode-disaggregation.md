# AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工

> **一句话**：把计算密集的 Prefill 与显存带宽密集的 Decode 拆到独立 GPU 池，本质是用高速互联上的 KV Cache 搬运与双池配比控制，换取极严双 SLO 下的干扰隔离、并行度解耦与异构卡型降本。PD 分离并非无条件优于 Chunked Prefill 合设：短提示或宽松 SLO 下合设单卡吞吐反而更高；一旦拆池，输入输出比漂移、多对一 RDMA Incast 拥塞、异步单边写竞态与等待态显存泄漏，就会成为决定 Goodput 与多租户隔离的新故障面。
>
> 🎯 **这篇文档解决什么问题**：线上落地 PD 分离集群常见四个反直觉现象。64 卡集群拆成独立 P/D 池后，中等与宽松 SLO 下单卡吞吐反降 13%–21%，小规模短提示集群吞吐甚至跌去 44.6%；按 4:1 RAG 静态划出 8P:8D，业务输入输出比仅偏移 2 倍就空转 25.1% 产能；单台 4×H100 Prefill 实例稳态出向带宽仅 25.5 Gbps，长上下文 TTFT 却多出超过 1 秒传输延迟；为省钱把 Decode 池从 H100 换成同 TP=4 的 A100 80GB，每百万输出 Token 成本反而涨了 18.8%。
>
> 使用方式：第 1 章界定 PD 分离与 Chunked Prefill 的双 SLO 拐点；第 2 章推导最优配比、漂移损耗与 Flex 弹性池；第 3 章拆解五种互联耗时、逐层流水重叠与 Incast 拥塞；第 4 章核算 H100/H200/A100 异构分工与不对称并行度；第 5 章复盘 SGLang、vLLM 与 Dynamo 的典型缺陷与级联推演。值班排障可直接翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **PD 分离只在极严双 SLO、大 EP 或异构卡型象限赢过合设**：DistServe（OSDI '24）与 Splitwise（ISCA '24）证实分离可服务多达 7.4 倍请求或收紧 12.6 倍 SLO[[1]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)，或在同等成本功耗下提升吞吐至 2.35 倍（或低 20% 成本换 1.4 倍吞吐）[[2]](https://arxiv.org/abs/2311.18677)。但按 `calc/10.py` 对 64×H100 跑 Llama 3.1 70B（16K/1K）同口径实算，仅极严双 SLO（TTFT ≤ 1.0 s、ITL ≤ 18 ms）下 PD（6P8:2D8）以 32.7 tok/s/GPU 相对 Chunked Prefill 合设（14.7 tok/s/GPU）取得 2.22 倍优势，严苛档（1.1 s / 20 ms）收敛至 1.04 倍拐点（39.8 vs 38.3）；进入中等（1.6 s / 28 ms）与宽松（4.0 s / 80 ms）档，合设反以 75.6 与 114.3 tok/s/GPU 超越 PD（65.9 与 90.0，比值 0.87× 与 0.79×）。
- **静态 P:D 配比对负载比漂移高度敏感，20% Flex 弹性池可将 2 倍漂移损耗压低近四分之三**：64×H100（16×TP4、TPOT ≤ 35 ms、82% KV 水位）上，最优 Prefill 占比从 16:1 摘要的 54.7%（9P:7D）经 4:1 RAG 的 50.1%（8P:8D）、1:1 对话的 27.2%（4P:12D），一路跌到 1:2 推理思考的 12.3%（2P:14D）。锁定 8P:8D 后负载比偏移 2 倍会损失 24.9%–25.1% 有效产能；保留 3 个 Flex 实例（7P 固 + 6D 固 + 3 Flex）可将 2× 偏移损耗压回 6.4%。
- **KV 传输瓶颈不在均值出向带宽，而在 400G RDMA 准入与多对一 Incast 突发**：Llama 3.1 70B BF16 单 Token KV 为 320 KiB（FP8 160 KiB）[[7]](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)，单条 16K 体积 5.00 GiB（十进制 5.37 GB）。4×H100 稳态出向仅 25.5 Gbps，但 100G 与 25G 以太网单次传输即耗 538.9 ms（TTFT 占 28.5%）与 2,149.5 ms（61.4%）；即便采用单卡 400G RDMA（有效 42.50 GB/s、无争抢 126.8 ms），8 路 Prefill 并发灌入同一 Decode 网卡叠加 RoCEv2/PFC 衰减，仍会把传输拉长到 1,162.7 ms、端到端 TTFT 推至 2,511.4 ms。轨道对齐 4×400G（32.1 ms）配逐层重叠可把暴露尾耗时压到 0.9 ms。
- **异构分工取决于「带宽 × 净余 KV」，低价卡配错 TP 反而更贵**：H200 SXM 与 H100 SXM 算力同为 989 TFLOPS 稠密，但 HBM3e 增至 141 GB（+76%）、带宽升至 4.80 TB/s（+43%）[[8]](https://www.nvidia.com/en-us/data-center/h100/)[[9]](https://www.nvidia.com/en-us/data-center/h200/)。1:2 思考（2K/4K、TPOT ≤ 40 ms）下，H100(TP4) + H200(TP4) 将 Decode 净余 KV 扩至 360.18 GiB、单卡输出提至 1,635.8 tok/s，单百万输出成本从 1.040 降到 0.671 USD（-35.4%）、能耗从 291.2 降至 154.7 Wh；反之 H100(TP4) 配 A100(TP4) 受 2,039 GB/s 带宽制约[[10]](https://www.nvidia.com/en-us/data-center/a100/)成本反涨 18.8% 至 1.236 USD，扩至 A100(TP8)（412.58 GiB、213 并发）才转省 31.7%（0.711 USD）。
- **异步 RDMA 搬运带来三类独有故障面：早释放覆写、无限等待泄漏与租约过期乱码**：已投递 NIC 的单边 RDMA WRITE/READ 无法撤回，LMSYS 于 2026 年 10 月披露 SGLang 中止竞态并在 v0.5.21 默认开启 Deferred KVCache Release[[18]](https://www.lmsys.org/blog/2026-10-26-cf-security)；vLLM 0.16.0 Issue #35943 暴露 Mooncake D 端缺少超时赋值致 `WAITING_FOR_REMOTE_KVS` 永久滞留[[19]](https://github.com/vllm-project/vllm/issues/35943)，1% 失败率 18.7 分钟即可打满 80% HBM；Dynamo Issue #19329 与 #17757 则记录了 Decode 预处理击穿 30 s 租约引发旧 KV 乱码与失败预填充悬空交接[[20]](https://github.com/ai-dynamo/dynamo/issues/19329)[[21]](https://github.com/ai-dynamo/dynamo/issues/17757)。

本篇承接 [AI-09](./09-inference-queueing-kv-memory.md)，把「时延与显存」推进到跨池数据面，并贯通其余三轴：算力与拓扑展开不对称 TP/EP 与轨道对齐 400G 互联（协议见 [NET-19](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)、[NET-20](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/)）；正确性与韧性剖析单边 RDMA 生命周期、租约续期与降级回合设；效能与经济性给出多代卡单位输出成本与能耗算术（全局成本见 [AI-19](./19-ai-finops-unit-economics.md)）。后续 [AI-11](./11-kv-cache-prefix-routing.md) 讲前缀复用，[AI-12](./12-model-weight-distribution-scaling.md) 讲双池扩缩，[AI-17](./17-multimodal-serving-pipelines.md) 扩展至多模态 EPD 流水线。

![PD 分离把算力、带宽与 KV 传输拆成三条控制环](assets/10-prefill-decode-disaggregation/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 双 SLO 拐点与合设反例 | 什么时候拆 PD、什么时候留合设更划算 | 混批权重搭便车 vs 极严 ITL 分块过碎 | `calc/10.py`、双 SLO 压测 |
| 第 2 章 · PD 配比与漂移算术 | P:D 怎么算、业务变长为何整群产能空转 | 最优配比公式、闭式漂移损耗、Flex 池 | `calc/10.py`、输入输出比监控 |
| 第 3 章 · KV 传输与 Incast 拥塞 | 均值带宽很低为何传输超 1 秒、网络怎么配 | 5 档互联、逐层重叠、Pull/Push 与 Incast | `vllm:nixl_xfer_time_seconds`、PFC |
| 第 4 章 · 异构卡型与并行解耦 | H200/A100 混部省多少钱、TP 不同怎么传 | 带宽 × 净余 KV、GPU Staging Buffer、大 EP | `calc/10.py`、NVIDIA 规格表 |
| 第 5 章 · 典型故障与公开事故 | 拆池后线上出了哪些新故障与静默污染 | Deferred Release、等待态泄漏、租约超时 | LMSYS 披露、vLLM/Dynamo Issue |
| 第 6 章 · Runbook | 收到传输超时、水位失衡或乱码怎么查 | 12 条量化检查项、PromQL 与回合设止损 | Prometheus、连接器日志 |

## 第 1 章 · 什么时候值得把 Prefill 和 Decode 拆开：双 SLO 拐点与合设反例

拆池立刻引入跨节点 KV 传输链路、双池容量碎片和分布式状态机。立项前先要算清 Chunked Prefill 合设究竟在哪里撞墙，以及 PD 分离在哪些象限反而跑输合设。

### 1.1 Chunked Prefill 为何在极严双 SLO 下触及帕累托边界

[AI-09](./09-inference-queueing-kv-memory.md) 第 2 章已算出：无分块合设把整条 8K 提示塞进 64 条 4K Decode 批中，单步耗时从 26.2 ms 跃至 635.8 ms；采用 Sarathi-Serve 的 Chunked Prefill[[5]](https://www.usenix.org/conference/osdi24/presentation/agrawal) 并设分块 `c=1024`，单步停顿可压到 82.7 ms，且 Prefill 矩阵乘能够搭上 Decode 读取模型权重的顺风车。

然而，当 16K 长提示同时要求 $`\text{TTFT P99} \le 1.0\text{ s}`$ 与 $`\text{ITL P99} \le 18\text{ ms}`$ 时，合设会在物理上触及帕累托边界。同一 GPU 流上的混批单步耗时可拆解为三段（对应 `calc/10.py` 的 `hybrid_step_ms`）：

$$t_{\text{hyb}}(c, B_{\text{dec}}) = \max\!\left(\frac{2N(c + B_{\text{dec}})}{C_{\text{eff}}},\ \frac{2N}{\text{BW}_{\text{eff}}}\right) + t_{\text{attn}}^{\text{dec}}(B_{\text{dec}}, S_{\text{ctx}}) + t_{\text{attn}}^{\text{pf}}(c, S_{\text{in}}) + t_{\text{fixed}}$$

其中 $`c`$ 为步内 Prefill 分块大小，$`B_{\text{dec}}`$ 为同批活跃 Decode 条数，$`N`$ 为模型参数量，$`C_{\text{eff}}`$ 与 $`\text{BW}_{\text{eff}}`$ 为有效算力与 HBM 带宽，$`t_{\text{fixed}}`$ 为 TP AllReduce 与内核启动固定开销。该式揭示了合设的两重约束：其一，Decode PagedAttention 与 Prefill FlashAttention 在流上串行累加延迟，要守住 18 ms ITL，8×H100（TP=8）被迫把分块压碎到 $`c=256`$（16K 拆成 64 块）且并发按在 $`B_{\text{dec}}=2`$，算力与 KV 池双双闲置；其二，分块过碎导致第 $`k`$ 块做注意力时反复重读前 $`k-1`$ 块历史 KV，既拉长 TTFT 又放大 HBM 访存。如 DistServe 指出，TTFT 与 ITL 共享同一单步预算与并行策略，是合设难以兼顾极严双 SLO 的根源[[1]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)。

### 1.2 PD 分离的三条控制环与业界架构坐标

PD 分离将单体引擎内的一条迭代环拆成图 1 所示的三条控制环：控制面由 PD 路由器负责请求 ID 配对、前缀路由（[AI-11](./11-kv-cache-prefix-routing.md)）与双端中止，配合 SLA 驱动规划器（如 NVIDIA Dynamo[[15]](https://github.com/ai-dynamo/dynamo)）动态调节 P:D 配比；计算面将算力导向的 Prefill 池、带宽与显存导向的 Decode 池隔离，并夹设 Splitwise 风格 Flex 弹性池吸收波动；数据面经 NVIDIA NIXL（支持 UCX/RDMA、LIBFABRIC、Mooncake、GDS 插件的点对点库）[[16]](https://github.com/ai-dynamo/nixl) 或 Mooncake Transfer Engine（零拷贝 RDMA KV 传输与分布式缓存）[[17]](https://github.com/kvcache-ai/Mooncake) 执行异步 Pull/Push 搬运、异构 TP 布局转置与延迟释放。

四组公开实践标定了分离收益边界：DistServe 严苛双 SLO 下可承载 7.4 倍请求或收紧 12.6 倍 SLO[[1]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)；Splitwise 以低 20% 成本获 1.4 倍吞吐，或同预算获 2.35 倍吞吐[[2]](https://arxiv.org/abs/2311.18677)；Mooncake 叠加预测式早拒[[4]](https://arxiv.org/abs/2407.00079)将长上下文有效容量提升 59%–498%，在 Kimi 生产 A800/H800 集群分别多承载 115% 与 107% 请求[[3]](https://www.usenix.org/conference/fast25/presentation/qin)；DeepSeek-V3/R1（2025 年 2 月开源周 Day 6）则将分离与跨节点大专家并行（EP）绑定——Prefill 用 EP32/DP32（4 节点、每节点 8×H800、32 冗余专家），Decode 用 EP144/DP144（18 节点、32 冗余专家），单 H800 节点平均实现约 73.7k tok/s 输入（含 56.3% 缓存命中）或约 14.8k tok/s 输出[[6]](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)。对 256 选 8 稀疏 MoE 而言，PD 分离已成为实现大 EP 的架构前提。

### 1.3 64×H100 四档双 SLO 实算：PD 分离赢在哪里、输在哪里

为避免把 PD 分离与过时的无分块合设做不公平对照，`calc/10.py` 在 64×H100 SXM、Llama 3.1 70B BF16（权重 131.42 GiB，单 Token KV 320 KiB[[7]](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)）、16:1 长上下文 RAG（16K 输入 / 1K 输出、平均上下文 16,896）下，令 Chunked Prefill 合设与 PD 分离（轨道对齐 400G RDMA，TP=8 下 8×400G 传输 16.3 ms、纯 Prefill 675.8 ms；TP=4 下 4×400G 传输 32.1 ms）在相同有效屋顶（50% MFU、70% HBM 带宽、82% KV 水位）与相同 M/D/1 近似排队倍数 $`1 + 1.5\rho/(1-\rho)`$ 下分别搜索最优 TP（4 或 8）、分块与并发度：

| 双 SLO 档位（TTFT P99 / ITL P99） | 合设分块最优配置 | 合设单卡输出 (tok/s/GPU) | PD 分离最优配比 | PD 并发 / ITL | PD 单卡输出 (tok/s/GPU) | PD / 合设 |
|---|---|---:|---|---:|---:|---:|
| 极严（≤ 1.0 s / ≤ 18 ms） | TP8, c=256, B=2 (13.7 ms) | 14.7 | 6P8:2D8 | B=24 (18.0 ms) | 32.7 | 2.22× |
| 严苛（≤ 1.1 s / ≤ 20 ms） | TP8, c=384, B=4 (19.6 ms) | 38.3 | 6P8:2D8 | B=30 (19.8 ms) | 39.8 | 1.04× |
| 中等（≤ 1.6 s / ≤ 28 ms） | TP8, c=512, B=11 (27.2 ms) | 75.6 | 6P8:2D8 | B=56 (27.9 ms) | 65.9 | 0.87× |
| 宽松（≤ 4.0 s / ≤ 80 ms） | TP8, c=1024, B=44 (59.1 ms) | 114.3 | 5P8:3D8 | B=65 (30.7 ms) | 90.0 | 0.79× |

无分块合设因单次 16K Prefill 已超 675 ms，四档下 Goodput 均为 0。而 Chunked Prefill 与 PD 分离之间存在清晰的拐点：极严档（1.0 s / 18 ms）下合设仅跑出 14.7 tok/s/GPU（0.0144 req/s/GPU），PD（6P8:2D8）把 Decode 无干扰攒到 $`B=24`$，跑出 32.7 tok/s/GPU（0.0319 req/s/GPU，2.22×）；严苛档（1.1 s / 20 ms）ITL 放宽 2 ms 即让合设追至 38.3 vs 39.8 tok/s/GPU（1.04× 拐点）；进入中等与宽松档，合设让 Prefill 与 Decode 共享 141.11 GB 权重读取，64 张卡算力与带宽同时复用，分别以 75.6 与 114.3 tok/s/GPU 反超 PD 分离的 65.9（0.87×）与 90.0（0.79×）——PD 分离不仅闲置了 P 卡带宽与 D 卡算力，还承担了 8 卡（单节点）粒度的整数凑整损耗。

![极严双 SLO 下 PD 分离把单卡吞吐拉高到 2.22 倍](assets/10-prefill-decode-disaggregation/fig-02.svg)

小规模短提示集群是更典型的合设反例。`calc/10.py` 对 1 台 8×H100（2×TP4）跑 256/256 短对话实算：单条纯 Prefill 仅 20.6 ms、混批步时仅 30.8 ms，合设双实例可达 25.18 req/s；硬拆 1P:1D 后受 Decode 上限 13.96 req/s 截断，Prefill 实例 64.6% 时间空转，整机吞吐反而跌去 44.6%。

![三代调度各守象限：短提示留合设，极严双 SLO 选分离](assets/10-prefill-decode-disaggregation/fig-03.svg)

工程立项可用四条门槛筛选：满足（1）长上下文（≥ 8K）配严苛 ITL（≤ 20–25 ms）；（2）长上下文混批频繁打满 KV 池；（3）拥有异构 GPU 存量需拆卡降本；（4）稀疏 MoE 需 P/D 不对称大 EP 中的至少一项再推进 PD 分离；其余场景优先调优 [AI-09](./09-inference-queueing-kv-memory.md) 的 Chunked Prefill 与 82% KV 水位护栏。

## 第 2 章 · PD 池配比算术与负载比漂移：静态切分损耗与 Flex 弹性池

拆池之后，集群真实利用率首先取决于 P:D 卡数配比。拍脑袋按 1:1 或固定比例切分，在业务输入输出比漂移时容易造成超过四分之一的算力空转。

### 2.1 最优 P:D 配比公式与四类业务实算

设单张 Prefill GPU 在满足 TTFT SLO（如 80% 算力占用）下的可持续输入吞吐为 $`R_P`$（tok/s/GPU），单张 Decode GPU 在 TPOT SLO 与安全 KV 水位（82%）下的可持续输出吞吐为 $`R_D`$（tok/s/GPU）。面对平均输入 $`S_{\text{in}}`$、平均输出 $`L_{\text{out}}`$（输入输出比 $`\alpha = S_{\text{in}} / L_{\text{out}}`$）的负载，双池同时饱和时的最优 GPU 配比满足吞吐守恒：

$$\frac{N_P^*}{N_D^*} = \frac{S_{\text{in}} / R_P}{L_{\text{out}} / R_D} = \alpha \cdot \frac{R_D}{R_P}, \qquad f_P^* = \frac{\alpha R_D}{\alpha R_D + R_P}$$

口径说明：与 [AI-09](./09-inference-queueing-kv-memory.md) 及 `calc/10.py` 一致，H100 SXM 标称 80 GB HBM3[[8]](https://www.nvidia.com/en-us/data-center/h100/)（实机 `nvidia-smi` 约 79.65 GiB），本算例以 80.0 GiB 预算基数、`gpu_memory_utilization=0.90`、扣除单卡权重 32.85 GiB（TP=4）与 4.00 GiB 运行时预留，得单实例净余 KV 池 140.58 GiB（460,663 BF16 Token）。64×H100（16×TP4、TPOT ≤ 35 ms、KV ≤ 82%）下四类业务最优配比如下：

| 业务类型（$`S_{\text{in}} / L_{\text{out}}`$，$`\alpha`$） | $`R_P`$ (tok/s/GPU) | Decode 并发 $`B`$ (步时) | $`R_D`$ (tok/s/GPU) | 最优 $`N_P/N_D`$ | Prefill 占比 $`f_P^*`$ | 16 实例配比 | 集群吞吐 (req/s) |
|---|---:|---:|---:|---:|---:|---|---:|
| 16:1 长文档摘要（16,384 / 1,024，16.0） | 2,429.6 | 22 (30.0 ms) | 183.2 | 1.206 | 54.7% | 9P:7D | 5.01 |
| 4:1 典型 RAG（4,096 / 1,024，4.0） | 2,683.1 | 81 (30.1 ms) | 673.2 | 1.004 | 50.1% | 8P:8D | 20.96 |
| 1:1 均衡对话（2,048 / 2,048，1.0） | 2,714.7 | 122 (30.1 ms) | 1,012.1 | 0.373 | 27.2% | 4P:12D | 21.21 |
| 1:2 推理思考 CoT（2,048 / 4,096，0.5） | 2,714.7 | 92 (30.2 ms) | 761.4 | 0.140 | 12.3% | 2P:14D | 10.41 |

表中藏着一个容易误判的耦合：$`R_D`$ 随输入长度拉长而急剧萎缩。16:1 摘要的 $`\alpha`$ 是 4:1 RAG 的 4 倍，但 16K 上下文把 Decode 并发从 81 条压到 22 条，$`R_D`$ 从 673.2 降至 183.2 tok/s/GPU（降 72.8%），两者抵消后 Prefill 占比仅从 50.1% 微升到 54.7%（9P:7D），近一半卡仍要留给 Decode 兜住 KV 池；而 1:2 推理思考（CoT）则把 Prefill 占比压低到 12.3%（2P:14D），近九成算力落在 Decode 侧。

![从 16:1 摘要到 1:2 思考，Prefill 占比从 54.7% 跌到 12.3%](assets/10-prefill-decode-disaggregation/fig-04.svg)

### 2.2 负载比漂移的闭式产能损耗：为何一侧满载另一侧就大面积空转

若配比静态锁死在 $`(f_P^*, f_D^*)`$（$`f_D^* = 1 - f_P^*`$），而线上实际输入输出比漂移至 $`\alpha' = k \cdot \alpha_0`$，整群吞吐受 `min(P_cap, D_cap)` 截断，相对理想重配集群的连续闭式产能损失率为：

$$\text{Loss}(k) = \begin{cases} f_D^* \left(1 - \dfrac{1}{k}\right), & k \ge 1\quad (\text{输入变长，Prefill 成瓶颈}) \\[8pt] f_P^* (1 - k), & 0 < k < 1\quad (\text{输出变长，Decode 成瓶颈}) \end{cases}$$

由此可见：对半拆分（4:1 RAG，$`f_P^*=50.1\%`$）在 $`k=2.0`$ 与 $`k=0.5`$ 下呈对称 25.0% 连续损耗；偏置极端的 1:2 CoT（$`f_P^*=12.3\%`$）呈高度不对称脆弱性——输出再翻倍（$`k=0.5`$）损耗仅 6.2%，一旦输入变长 2 倍（$`k=2.0`$），Prefill 窄口会使连续损耗跃至 43.9%。

以 64×H100 4:1 RAG 基线（8P:8D，总 Token/请求恒定 5,120 以保证 req/s 可比）为基准，`calc/10.py` 扫描 $`k \in [0.25, 4.00]`$ 并对照含 3 个 Flex 弹性实例（7P 固 + 6D 固 + 3 Flex）的动态分配：

| 偏移 $`k`$（实际 $`\alpha`$，输入/输出） | 静态 8P:8D (req/s) | 理想重配 (req/s) | 静态损失 | P / D 利用率（瓶颈） | Flex 分配与吞吐 | Flex 损失 |
|---|---:|---:|---:|---|---|---:|
| 0.25×（1.00，2,560 / 2,560） | 8.42 | 13.45 | 37.5% | P 25.1% / D 100.0%（D） | 7P:9D · 9.47 req/s | 29.6% |
| 0.50×（2.00，3,413 / 1,707） | 12.62 | 16.81 | 24.9% | P 50.2% / D 100.0%（D） | 7P:9D · 14.20 req/s | 15.5% |
| 0.75×（3.00，3,840 / 1,280） | 16.83 | 19.21 | 12.4% | P 75.3% / D 100.0%（D） | 7P:9D · 18.94 req/s | 1.4% |
| 1.00×（4.00，4,096 / 1,024） | 20.96 | 21.00 | 0.2% | P 100.0% / D 99.6%（P） | 8P:8D · 20.96 req/s | 0.2% |
| 1.50×（6.00，4,389 / 731） | 19.56 | 23.51 | 16.8% | P 100.0% / D 66.4%（P） | 10P:6D · 22.09 req/s | 6.0% |
| 2.00×（8.00，4,551 / 569） | 18.86 | 25.18 | 25.1% | P 100.0% / D 49.8%（P） | 10P:6D · 23.58 req/s | 6.4% |
| 4.00×（16.00，4,819 / 301） | 17.82 | 28.53 | 37.5% | P 100.0% / D 24.9%（P） | 10P:6D · 22.27 req/s | 21.9% |

在 $`k=2.0`$ 处静态 8P:8D 的 Prefill 打满 100.0%、Decode 跌至 49.8% 空转，损失 25.1%；$`k=0.5`$ 处镜像损失 24.9%；偏移 4 倍时静态损耗均扩大到 37.5%。

### 2.3 Splitwise 弹性池、昼夜切换与 Mooncake 预测早拒

对抗配比漂移通常按三个时间尺度分层治理：

![负载比偏移 2 倍让静态池损 25.1%，弹性池压回 6.4%](assets/10-prefill-decode-disaggregation/fig-05.svg)

1. **分钟级缓冲（类 Splitwise 弹性池，算例取约 20%）**：借鉴 Splitwise 在纯 P 与纯 D 之间动态伸缩 Mixed 节点池的思路，本算例在 16 实例中划出 3 个 Flex（7P 固 + 6D 固 + 3 Flex），即可在 $`k=0.75\text{–}2.00`$ 区间把损耗压进 1.4%–6.4%（2× 偏移从 25.1% 降到 6.4%）。P 转 D 仅需排空秒级 Prefill，D 转 P 需等数十秒长输出收尾，缩 D 扩 P 宜配更长滞回窗口（[AI-12](./12-model-weight-distribution-scaling.md)）。
2. **秒级背压（延迟槽位预留与预测早拒）**：默认 Push 下 Decode 提前预留槽位，Prefill 排队会反向占满 D 显存；SGLang 的 `--disaggregation-decode-allocation-policy prefill_complete`（支持 Mooncake 或 NIXL 后端）将 D 端预留推迟到 Prefill 完成之时[[14]](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)。池逼近饱和时，Mooncake 预测式早拒在入队前丢弃注定超时的请求，防止无效计算消耗算力。
3. **小时级潮汐（训推重排与自动规划器）**：DeepSeek 在 2025 年 2 月 27–28 日 24 小时统计中，白天峰值投入 278 台 H800 节点，夜间缩减推理节点转投研究与训练，日均占用 226.75 台节点；开源编排层中 NVIDIA Dynamo 通过 SLA 驱动规划器持续调节 P/D 副本配比。

## 第 3 章 · KV 传输数据面：带宽预算、逐层流水重叠与多对一 Incast 拥塞

拆池把原本同卡 HBM 内的原地交接变成跨节点百 Gbps 突发搬运。数据面传输耗时与拥塞控制，直接决定 PD 分离的 TTFT 是否劣化。

### 3.1 跨互联传输耗时与 TTFT 占比：从 NVLink 4.0 到 25G 以太网

对 Llama 3.1 70B（$`L=80`$、$`n_{\text{kv}}=8`$、$`d_h=128`$[[7]](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)），单 Token BF16 KV 占 320 KiB（FP8 160 KiB），单条 16K（16,384 Token）KV 体积为 5.00 GiB（十进制 5.37 GB，FP8 为 2.50 GiB）。4×H100（TP=4）纯 Prefill 耗时 1,348.7 ms。取单向有效带宽为标称 85%（NVLink/RDMA）或 80%（TCP），握手开销 0.1 / 0.5 / 2.0 ms，`calc/10.py` 给出五档互联的串行与逐层流水重叠对比：

| 互联规格 | 有效带宽 (GB/s) | 16K BF16 (ms) | 16K FP8 (ms) | 串行 TTFT (ms) | 传输占 TTFT | 逐层流水暴露尾耗时 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| NVLink 4.0（450 GB/s 单向） | 382.50 | 14.1 | 7.1 | 1,362.8 | 1.0% | 0.3 |
| 4×400 Gbps RDMA（TP=4 轨道） | 170.00 | 32.1 | 16.3 | 1,380.8 | 2.3% | 0.9 |
| 1×400 Gbps RDMA（单卡 NIC） | 42.50 | 126.8 | 63.7 | 1,475.5 | 8.6% | 2.1 |
| 1×100 Gbps 以太网 / TCP | 10.00 | 538.9 | 270.4 | 1,887.6 | 28.5% | 8.7 |
| 1×25 Gbps 以太网 / TCP | 2.50 | 2,149.5 | 1,075.7 | 3,498.2 | 61.4% | 817.7 |

逐层流水重叠利用「第 $`l`$ 层算完即可异步发送」的特性，使端到端 TTFT 近似服从：

$$\text{TTFT}_{\text{pipe}} = \max\!\left(T_{\text{pf}} + \frac{T_{\text{xfer}}^{\text{data}}}{L},\ T_{\text{xfer}}^{\text{data}} + \frac{T_{\text{pf}}}{L}\right) + t_{\text{meta}}$$

只要整网搬运快于纯计算，前 79 层通信可被掩盖，4×400G 与 1×400G 暴露开销仅 0.9 ms 与 2.1 ms；跌至 25G 以太网后传输（2,149.5 ms）反超计算（1,348.7 ms），流水线仍硬暴露 817.7 ms。跨节点 PD 分离的物理底线因此清晰：至少每实例 1×400G RDMA，推荐每 GPU 轨道对齐 4×400G 或 NVLink 域直连。

### 3.2 上下文长度缩放与 Pull/Push 协议权衡

上下文从 1K 扩到 128K 时，注意力二次项推高纯 Prefill 耗时，KV 体积仅线性增长，无拥塞单流传输的 TTFT 占比随长度递减（`calc/10.py`）：

| 上下文 $`S_{\text{in}}`$ | BF16 KV (GiB) | 4×H100 纯 Prefill (ms) | 4×400G (ms) | 1×400G (ms / TTFT 占比) | 100G 以太网 (ms / TTFT 占比) |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.31 | 75.7 | 2.5 | 8.4 (10.0%) | 35.6 (31.9%) |
| 4,096 | 1.25 | 305.3 | 8.4 | 32.1 (9.5%) | 136.2 (30.9%) |
| 8,192 | 2.50 | 630.9 | 16.3 | 63.7 (9.2%) | 270.4 (30.0%) |
| 16,384 | 5.00 | 1,348.7 | 32.1 | 126.8 (8.6%) | 538.9 (28.5%) |
| 32,768 | 10.00 | 3,051.1 | 63.7 | 253.1 (7.7%) | 1,075.7 (26.1%) |
| 131,072 | 40.00 | 20,736.7 | 253.1 | 1,011.1 (4.6%) | 4,297.0 (17.2%) |

工程实现分化为两条数据面路径：
- **Pull 模式（vLLM `NixlConnector`）**：Prefill 按租约托管块，Decode 就绪后经 NIXL（默认 UCX）单边 RDMA READ 拉取[[11]](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/)[[13]](https://docs.vllm.ai/en/stable/features/disagg_prefill/)。天然具备 D 端背压；默认 `kv_lease_duration=30` s（排队自动心跳续期），`kv_load_failure_policy="fail"`（避免 `recompute` 引发 ITL 抖动），导出 `vllm:nixl_xfer_time_seconds`、`vllm:nixl_num_failed_transfers`、`vllm:nixl_num_kv_expired_reqs`、`vllm:nixl_num_declined_expired_reads` 与 `vllm:nixl_num_notifications_after_expiry`。
- **Push 模式（SGLang Mooncake 与 vLLM `MooncakeConnector`）**：Prefill 边算边经 Mooncake Transfer Engine 单边 RDMA WRITE 写入 D 端预留槽位，易做逐层重叠[[12]](https://docs.vllm.ai/en/stable/features/mooncake_connector_usage/)[[14]](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)。vLLM `MooncakeConnector` 默认 `VLLM_MOONCAKE_BOOTSTRAP_PORT=8998`、`VLLM_MOONCAKE_CONNECTOR_TIMEOUT=30.0` s、`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=480` s，支持 P/D 不对称 TP（如 TP2 与 TP4）并导出 `vllm:mooncake_xfer_time_seconds`、`vllm:mooncake_num_failed_transfers`、`vllm:mooncake_num_failed_recvs`、`vllm:mooncake_num_kv_expired_reqs`；SGLang 通过 `--disaggregation-mode prefill/decode`、`--disaggregation-transfer-backend mooncake|nixl` 及 `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` / `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` 控超时，并支持 AWS EFA（`MOONCAKE_PROTOCOL=efa` / `SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC`）。

### 3.3 多对一 Incast 拥塞、PFC 暂停帧与传输扇入控制

运维最易陷入「均值带宽误判」：1 台 4×H100 Prefill 在 80% 稳态下处理 4K（10,732 tok/s）出向仅 28.1 Gbps，处理 16K（9,718 tok/s）更仅 25.5 Gbps。但实际传输属于毫秒级 400G 线速喷射；一旦 $`M`$ 个 Prefill 在同窗口把各自 5.00 GiB KV 灌向同一台 Decode 的单张 400G NIC，交换机浅缓冲瞬间溢出并发出 RoCEv2 PFC 暂停帧，触发多对一 Incast 拥塞（协议与交换机调优见 [NET-19](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/) 与 [NET-20](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/)）。`calc/10.py`（1×400G 有效 42.50 GB/s，含 PFC 衰减）实算如下：

| 并发扇入 $`M`$ | RoCEv2/PFC 衰减 | 单流带宽 (GB/s) | 16K 传输耗时 (ms) | 端到端 TTFT (ms) | 相对 $`M=1`$ |
|---:|---:|---:|---:|---:|---:|
| 1 | +0% | 42.50 | 126.8 | 1,475.5 | 1.0× |
| 2 | +0% | 21.25 | 253.1 | 1,601.8 | 2.0× |
| 4 | +8% | 9.84 | 546.2 | 1,894.9 | 4.3× |
| 8 | +15% | 4.62 | 1,162.7 | 2,511.4 | 9.2× |
| 12 | +22% | 2.90 | 1,849.9 | 3,198.5 | 14.6× |

![8 个 Prefill 并发灌入单张 400G 网卡，16K 传输拉长到 1,162.7 ms](assets/10-prefill-decode-disaggregation/fig-06.svg)

$`M=8`$ 时单流带宽跌至 4.62 GB/s，16K 传输拉长 9.2 倍至 1,162.7 ms、端到端 TTFT 推高到 2,511.4 ms；$`M=12`$ 时更达 1,849.9 ms（TTFT 3,198.5 ms），且 PFC 反压还会波及同交换机上正在执行 TP AllReduce 的 Decode 节点。工程压制手段有四：一是硬件轨道对齐 4×400G（rank $`i`$ 直连同轨道 NIC $`i`$，16K 降至 32.1 ms）；二是在路由器侧限制单 Decode 并发入向流 $`M \le 2`$，SGLang 侧收敛并行传输队列数 `SGLANG_DISAGGREGATION_QUEUE_SIZE`（默认 4）与工作线程数 `SGLANG_DISAGGREGATION_THREAD_POOL_SIZE`（超长上下文可另设正值 `SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES` 拆批，默认 0 关闭）[[14]](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)；三是 HGX / NVL72 机内优先走 NVLink 内存池（14.1 ms）[[14]](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)；四是通过 [AI-15](./15-quantization-drift-eval-gates.md) 门禁后开启 FP8 KV，所有链路传输字节量直接减半，除固定握手开销外的数据搬运耗时随之减半。

## 第 4 章 · 异构卡型分工与并行度解耦：H100 / H200 / A100 经济学与 TP 转置

同构集群拆 PD 主要赚严苛双 SLO 隔离；跨代异构机群拆 PD 则能按算力与带宽分别采买卡型、解耦并行度，释放超过三成的单位 Token 降本空间。

### 4.1 为什么 Prefill 买算力密度、Decode 买 HBM 容量与带宽

对照三代 SXM GPU 的 NVIDIA 官方规格与 `calc/10.py` 的示意云租赁费率：

| 卡型 | HBM 容量 | HBM 带宽 | BF16（稠密 / 稀疏） | NVLink 双向 | TDP | 示意费率 (USD/卡·时) |
|---|---:|---:|---:|---:|---:|---:|
| H100 SXM | 80 GB HBM3 | 3.35 TB/s | 989 / 1,979 TFLOPS | 900 GB/s | 700 W | 2.50 |
| H200 SXM | 141 GB HBM3e | 4.80 TB/s | 989 / 1,979 TFLOPS | 900 GB/s | 700 W | 3.20 |
| A100 SXM | 80 GB HBM2e | 2.039 TB/s | 312 / 624 TFLOPS | 600 GB/s | 400 W | 1.40 |

H200 相对 H100 算力分毫未增，放 Prefill 池等于多付 28% 卡价买闲置显存；放 Decode 池后，+76% 容量与 +43% 带宽在扣除固定权重后让净余 KV 成倍放大。A100 稠密算力不足 H100 三分之一，跑 Prefill 会把 TTFT 拉长 3 倍，但带宽达 H100 的 60.9%、示意卡价仅 56%、TDP 仅 400 W，选对 TP 后极适合盘活作 Decode 池。

### 4.2 五种同构与异构组合的单位输出成本与能耗算术

在 1:2 推理思考（2K/4K、TPOT ≤ 40.0 ms、Llama 3.1 70B BF16）下固定 Prefill 为 H100(TP4)，`calc/10.py` 核算五种组合每百万输出 Token（含配套 50 万输入 Token）成本与 TDP 能耗如下：

| P / D 组合 | D 净余 KV (GiB) | D 并发 (步时) | D 吞吐/卡 (tok/s) | 最优 P 占比 | USD / 1M 输出 | 相对基线 | Wh / 1M 输出 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 同构 H100(TP4) + H100(TP4) | 140.58 | 92 (30.2 ms) | 761.4 | 12.3% | 1.040 | +0.0% | 291.2 |
| 异构 H100(TP4) + H200(TP4) | 360.18 | 236 (36.1 ms) | 1,635.8 | 23.2% | 0.671 | -35.4% | 154.7 |
| 异构 H100(TP4) + H200(TP2) | 114.38 | 75 (37.5 ms) | 1,000.6 | 15.6% | 1.016 | -2.3% | 230.1 |
| 异构 H100(TP4) + A100(TP4) | 140.58 | 56 (39.9 ms) | 351.0 | 6.1% | 1.236 | +18.8% | 352.4 |
| 异构 H100(TP4) + A100(TP8) | 412.58 | 213 (39.9 ms) | 667.4 | 10.9% | 0.711 | -31.7% | 202.3 |

![H100 Prefill 配 H200 Decode 把单百万输出成本压低 35.4%](assets/10-prefill-decode-disaggregation/fig-08.svg)

两组对照反常识且直接决定采购成败：第一，H100(TP4) + H200(TP4) 把净余 KV 扩至 360.18 GiB、并发推至 236 条（36.1 ms），尽管单卡贵 28%，每百万输出成本却降 35.4% 至 0.671 USD、能耗从 291.2 压到 154.7 Wh；若贪图省卡把 H200 缩回 TP=2，单卡权重吃掉 65.71 GiB 后总池反缩至 114.38 GiB（75 并发、1,000.6 tok/s/GPU），成本 1.016 USD 几乎未省（-2.3%）。第二，老卡 A100 跑 TP=4 时受 8.16 TB/s 聚合带宽限制，并发被迫压到 56 条（39.9 ms、351.0 tok/s/GPU），单百万输出反贵 18.8%（1.236 USD、352.4 Wh）；扩到整机 TP=8 后聚合带宽升至 16.31 TB/s、净余 KV 跃至 412.58 GiB、并发大增至 213 条（667.4 tok/s/GPU），成本立刻反转省 31.7% 至 0.711 USD、能耗降至 202.3 Wh，是已折旧老机群的高性价比盘活路径（FinOps 详见 [AI-19](./19-ai-finops-unit-economics.md)）。

### 4.3 异构并行度解耦（不对称 TP 与 MoE 大 EP）的工程约束

不对称 TP（如 H100 TP4 配 A100 TP8）或 MoE 大 EP（如 DeepSeek-V3/R1 的 4 节点 EP32 Prefill 配 18 节点 EP144 Decode，24 小时统计 608B 输入中 342B 即 56.3% 命中磁盘缓存、168B 输出、平均每输出 Token 携带 4,989 上下文长度[[6]](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)）落地前需核验四条边界：
- **KV 头整除与 Staging Buffer 转置**：Llama 3.1 70B 共有 8 个 GQA KV 头，跨 TP 传输需重排张量切片。SGLang 的 Heterogeneous TP with GPU Staging Buffer（Mooncake 后端）先在 GPU 暂存区聚合成连续大块再发 RDMA，官方测得高并发下相对逐 Token 切片可提速 2–5 倍且与同构 TP 基线差距在约 5% 内，但该特性仅适用于 GQA/MHA 等非 MLA 模型（DeepSeek-V2/V3 等 MLA 模型不应开启；MLA 模型在 `prefill_complete` 延迟分配路径下另要求 D 端注意力 TP 不小于 P 端）；vLLM `MooncakeConnector` 同样支持 P/D 不同 TP 大小。
- **精度与算子对齐**：Hopper 支持原生 FP8 Tensor Core 而 Ampere 缺失，跨代传 FP8 KV 需在 A100 端软解量化或统一用 BF16，上线前过 [AI-15](./15-quantization-drift-eval-gates.md) 漂移门禁。
- **容灾互替性下降**：A100 无法顶替 H100 Prefill，异构集群的 Flex 弹性预算宜集中配置在 H100 侧。
- **跨代 NIC 带宽匹配**：H100(TP4) 4×400G 对接 A100(TP8) 8×200G 总带宽均为 1.6 Tbps；若老机柜仅 100G 上联则需收紧扇入上限。

## 第 5 章 · 典型故障与公开事故：异步写竞态、等待态显存泄漏与租约超时污染

2026 年主流推理框架大规模投产 PD 分离后，公开安全披露与社区缺陷集中指向同一脆弱环：当请求中止、传输失败或入口预处理阻塞时，P/D 两端对 KV 槽位所有权的认知发生撕裂。

### 5.1 【厂商公告】SGLang / LMSYS 异步 RDMA 中止竞态与 Deferred KVCache Release（2026 年 10 月）

2026 年 10 月 26 日，Cloudflare 与 SGLang 团队（LMSYS）联合发布安全公告[[18]](https://www.lmsys.org/blog/2026-10-26-cf-security)[[22]](https://blog.cloudflare.com/kv-cache-exposure-remediation/)。其中 Cloudflare Workers AI GLM-5.3 因 KV 池容量（681,280 Token）小于配置上下文（1,048,576 Token）触发分离拒绝缺陷、致 155 条响应暴露数据的事件已在 [AI-09 · 5.1](./09-inference-queueing-kv-memory.md) 完整复盘；本节聚焦 LMSYS 同日披露的另一独立机制——异步单边 RDMA 写无法撤回引发的中止竞态。

在 Push 模式下，Prefill 将单边 RDMA WRITE 投递给 C++ 引擎与 NIC 后，写入绕过接收端 CPU 且无法在不破坏连接的前提下撤回（Pull 模式已投递的 RDMA READ 亦不可撤回，Prefill 提前释放源页会引发反向污染）。SGLang 从 v0.4.x（2025 年初上线 RDMA PD 分离）直至 v0.5.21（MORI 为 v0.5.22）默认配置下，当客户端断连、准入拒绝或传输异常中止请求 A 时，Decode 立即释放 A 的 KV 槽位并被分配器迅速复用给请求 B，而 Prefill 队列或网卡中尚未落盘的 A 的写入随后抵达，静默覆写 B 的 KV 页，造成 A 的上下文单向泄漏进 B 的输出。LMSYS 在 2×H200（Mooncake over RDMA）上关闭延迟释放端到端复现了该现象。

修复方案 Deferred KVCache Release 要求 Decode 在中止后隔离持有槽位，直到超过全部在途写入可能持续的最长时间：

$$T_{\text{hold}} > t_{\text{abort\_propagation}} + t_{\text{remaining\_chunks}} + t_{\text{in\_flight\_call}}$$

SGLang 经 PR #27372（Decode 向全部 Prefill rank 发 `ABORT`）、#35049 / #35360（Prefill 排空可靠连接保序 WR 后回 `ABORT_ACK`，Decode 收齐 ACK 或到达兜底超时后归还槽位）及 #41023 落成闭环，于 v0.5.21 对 Mooncake 与 NIXL 默认开启，并补充可选 GPU Adler-32 校验（#39500）；随后在 v0.5.22 通过 #37077 补齐 MORI 支持与代际号（防 Room ID 复用冲突），并通过 #41128 落地 `sglang:decode_deferred_kv_release_total{outcome}` 指标。团队在 2×H200 中止 132 条在途请求验证无崩溃且槽位全量回收。

![异步 RDMA 写无法撤回，早释放槽位触发跨请求覆写](assets/10-prefill-decode-disaggregation/fig-07.svg)

按 `calc/10.py` 以利特尔定律核算隔离代价（4×H100 池 140.58 GiB、4.0 req/s、2% 中止率即 0.08/s、8K 体积 2.50 GiB）：健康路径（`ABORT_ACK` 50 ms）仅占 0.01 GiB（0.007%），几乎零成本；若 ACK 失效全部退化到 30 s 兜底超时，占用升至 6.00 GiB（4.3%）；若在 v0.5.20 上按官方建议设 `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT` 为 60–120 s 且叠加中止风暴，隔离槽位会显著挤压并发，因此运维需紧盯 `outcome=timeout` 占比。

### 5.2 【公开事件·审计报告】vLLM Issue #35943（2026 年 3 月）：Mooncake 传输失败致 Decode 永久滞留与 HBM 渐进泄漏

2026 年 3 月 4 日，社区在 vLLM 0.16.0 上报告 Issue #35943：使用 `MooncakeConnector` 时，一旦 P→D 传输因 Prefill 超时、进程崩溃或断网失败，Decode 请求会永久滞留在 `WAITING_FOR_REMOTE_KVS` 状态，已分配 KV 块无法释放也无法抢占，最终耗尽整卡 HBM 停服[[19]](https://github.com/vllm-project/vllm/issues/35943)。

源码暴露了两处成对缺陷：Prefill 侧 `SendBlockMeta.expire_time` 按 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`（默认 480 s）强制回收，但 Decode 侧 `PullReqMeta.expire_time: float = float("inf")` 从未在代码中赋值；同时 `receive_kv_from_single_worker` 收到 `MooncakeXferResponseStatus.ERROR`、`process_pulling_result()` 收到 `err_reqs` 时仅打印错误日志而未将其加入 `finished_recving_reqs`，调度器永远收不到终态通知。按 `calc/10.py`（140.58 GiB 总池、4.0 req/s、8K 体积 2.50 GiB）测算泄漏速度：

| KV 传输失败率 | 滞留速率 (条/分) | HBM 泄漏 (GiB/分) | 打满 80% 池耗时 | 打满 100% 池耗时 |
|---:|---:|---:|---:|---:|
| 0.5% | 1.2 | 3.00 | 37.5 min | 46.9 min |
| 1.0% | 2.4 | 6.00 | 18.7 min | 23.4 min |
| 2.0% | 4.8 | 12.00 | 9.4 min | 11.7 min |
| 5.0% | 12.0 | 30.00 | 3.7 min | 4.7 min |

仅 1.0% 失败率就在 18.7 分钟内打穿 80% 可用线、23.4 分钟耗尽整池；5.0% 失败率不到 4 分钟（3.7 min）即可致 Decode 全线停摆。

### 5.3 【公开事件·审计报告】NVIDIA Dynamo Issue #19329 与 #17757（2026 年 10–11 月）：KV 租约过期静默乱码与失败预填充悬空交接

两起 2026 年底的 NVIDIA Dynamo Issue 暴露了路由器、多模态预处理与连接器跨层脱节的隐蔽后果。

其一为 Dynamo Issue #19329（2026 年 11 月 21 日）[[20]](https://github.com/ai-dynamo/dynamo/issues/19329)：在分离部署的 vLLM Nemotron-3.5-Super-VL 上运行 Video-MME v2 在默认配置下无法完成、约 8 小时后以 `execution_timeout` 终止（合设基线正常得分 32.91，纯文本/图像基准 GPQA 与 OCRBench 亦无异常；将 `kv_lease_duration` 调至 2,400 s 后可完成并得分 33.07）。根因是 Decode 的 `prepare_input()` 为规避图像前缀缓存冲突（#15371 / #15343）在拉取 KV 前重跑 `decode_video_nvdec` 与 HF 处理器；15–30 并发下 `py-spy` 显示 35 线程中 26–27 个卡在视频解码，Decode 预处理 P50 达 96–371 s、峰值约 1,177 s（Prefill 仅约 9 s），且积压位于引擎入口之前令 KV 路由器完全失明。几分钟后 Decode 发起 NIXL 拉取时，Prefill 默认 30 s 的 `kv_lease_duration` 早已过期并释放块，但迟到读取未被拦截，Decode 用陈旧 KV 生成失控长输出（MTP 接收率约 1.0）直至超时。

其二为 Dynamo Issue #17757（2026 年 10 月 31 日）[[21]](https://github.com/ai-dynamo/dynamo/issues/17757)：启用 `kv_load_failure_policy=fail` 时，若外部 KV 读取失败致 Prefill 以 `finish_reason="error"` 结束，vLLM 底层仅对 `FINISHED_LENGTH_CAPPED` 保留 Mooncake 发送块；但 Dynamo 主干 `MooncakeConnectorProtocol.decode_request_kv_transfer_params` 未检查结束原因，仍拼出 `do_remote_prefill=true` 经 `PrefillWorkerHandler` 交给 Decode，使其干等不存在的 KV 直至超时。

### 5.4 【示意】大促配比漂移叠加多对一 Incast 触发 PD 集群级联抖动推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/10.py` 第 1c 与 2b 组实验）。某在线问答集群以 64×H100（16×TP4）按 4:1 RAG 基线（4K/1K、20.96 req/s）静态划为 8P:8D，无 Flex 池，跨机走单卡 400G RoCEv2 且未限制入向扇入。

1. **配比漂移截断产能**：大促文档解析放量使输入输出比偏移 2 倍（$`k=2.0`$、8:1、4,551 / 569），Prefill 顶满 100.0% 而 Decode 跌至 49.8%，静态吞吐由理想 25.18 req/s 截断为 18.86 req/s（损耗 25.1%）。
2. **Incast 推高尾延迟**：同期 16K 提示在 8 个 Prefill 间随机配对，触发 $`M=8`$ 路并发砸向同一 Decode 400G NIC；RoCEv2/PFC 衰减 +15% 将单流压至 4.62 GB/s，16K 传输从 126.8 ms 拉长到 1,162.7 ms、端到端 TTFT 升至 2,511.4 ms，击穿 2.0 s 上游超时并引发客户端断连重试风暴。
3. **分级止损**：应急期将单 Decode 并发入向扇入锁在 $`M \le 2`$（16K 压回 253.1 ms）并启用早拒；切出 3 个 Flex 实例重配 10P:6D，将 2× 漂移损耗从 25.1% 压回 6.4%（恢复至 23.58 req/s）；长期补齐轨道对齐 4×400G（32.1 ms）与 RDMA 异常降级回合设开关。

![按传输超时、池水位与配比漂移三条分支定位 PD 故障](assets/10-prefill-decode-disaggregation/fig-09.svg)

如上图所示，值班收到 PD 集群告警时可沿「传输层异常 / 配比漂移 / 跨池故障」三路快速定界，直接进入第 6 章逐项核验。

## 第 6 章 · Runbook：PD 分离集群排障与容量治理清单

以下 12 条检查项以 64×H100 跑 Llama 3.1 70B BF16 及 vLLM / SGLang PD 部署为基线；换模型或卡型前先运行 `python3 calc/10.py`（收口后亦可通过 `python3 tools/arith.py` 调用）重算配比与传输预算。

- [ ] **1. 立项前核验双 SLO 拐点**：运行 `python3 calc/10.py` 代入目标 TTFT/ITL 与长度分布。中等/宽松 SLO 下 PD 相对合设低于 1.0×（如 16K/1K 在 1.6 s / 28 ms 下仅 0.87×），或小于 16 卡短提示集群，拦截拆池并沿用 [AI-09](./09-inference-queueing-kv-memory.md) 合设方案。
- [ ] **2. 核对跨节点物理带宽与轨道绑定**：执行 `ibstat` / `rdma link show` 与 `nvidia-smi topo -m`，确认至少 1×400G（推荐轨道对齐 4×400G 或 NVLink 域直连）。若探测降速至 100G/25G（16K 串行分别达 538.9 ms 与 2,149.5 ms）或跨 NUMA 走 PCIe，先修拓扑再放量（[SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)）。
- [ ] **3. 监测 P/D 水位剪刀差以捕获配比漂移**：对比 Prefill 排队/算力占比与 Decode `vllm:kv_cache_usage_perc`。连续 5 分钟出现一侧 > 85% 且另一侧 < 55%（典型 2× 漂移，静态损约 25%），触发 Flex 弹性池切换角色（P 满转 P、D 满转 D）并保留 10 分钟滞回。
- [ ] **4. 监控 KV 传输 P99 与 Incast 扇入**：PromQL 查 `histogram_quantile(0.99, sum by (le) (rate(vllm:nixl_xfer_time_seconds_bucket[2m])))` 或 `vllm:mooncake_xfer_time_seconds`，联动交换机 PFC 暂停帧计数（[OBS-18](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)）。400G 上 16K 传输 P99 超 200 ms 时，将路由器单 Decode 最大入向扇入压至 $`M \le 2`$，SGLang 收敛 `SGLANG_DISAGGREGATION_QUEUE_SIZE`（默认 4）与 `SGLANG_DISAGGREGATION_THREAD_POOL_SIZE`（超长上下文另按需设置正值 `SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES`）。
- [ ] **5. 排查传输失败与 Decode 等待态泄漏**：PromQL 查 `rate(vllm:nixl_num_failed_transfers[1m])`、`vllm:mooncake_num_failed_transfers` 与 `vllm:mooncake_num_failed_recvs`。若失败率持续 > 0.5% 超 3 分钟，或出现「活跃生成减少、KV 占用单调攀升」背离（vLLM #35943），立即摘流重启受影响 Decode 实例止损并核对 D 端超时回收补丁。
- [ ] **6. 监控 NIXL/Mooncake KV 租约过期计数**：PromQL 查 `rate(vllm:nixl_num_kv_expired_reqs[5m])`、`vllm:nixl_num_declined_expired_reads`、`vllm:nixl_num_notifications_after_expiry` 与 `vllm:mooncake_num_kv_expired_reqs`。持续非零说明 Decode 排队或预处理超过 `kv_lease_duration`（默认 30 s）：优先排查入口阻塞（尤其多模态视频解码，见 Dynamo #19329），其次 P/D 同步调大 `kv_lease_duration`（如 60 s）。
- [ ] **7. 审计 `kv_load_failure_policy` 与失败交接校验**：检查 `--kv-transfer-config`，保持 `kv_load_failure_policy="fail"` 而非 `"recompute"`（防 D 端重算 Prefill 打爆 ITL）；Dynamo 编排层核查校验 Prefill 响应 `finish_reason == "length"`（对应 vLLM 内部保留发送块的 `RequestStatus.FINISHED_LENGTH_CAPPED`）后再广播 `do_remote_prefill=true`（规避 #17757）。
- [ ] **8. 核验 SGLang Deferred Release 版本与超时占比**：确认 SGLang 不低于 v0.5.21（若使用 MORI、代际号校验或需采集下文指标，须升级至 v0.5.22 及以上，含 #37077 与 #41128）且路由器执行双端成对中止。升级至 v0.5.22+ 后监控 `sglang:decode_deferred_kv_release_total{outcome}`：若 `timeout` 占比超 5%，说明 `ABORT_ACK` 退化、隔离池按兜底超时膨胀（30 s 下 2% 中止率即占 4.3% 池容），立即排查控制面心跳。
- [ ] **9. 检查延迟槽位预留与 Bootstrap 超时**：SGLang Mooncake 在满足约束时启用 `--disaggregation-decode-allocation-policy prefill_complete`；vLLM Mooncake 大宿主机段启动报注册超时时，调大 `VLLM_MOONCAKE_CONNECTOR_TIMEOUT`（默认 30.0 s）并查 `VLLM_MOONCAKE_BOOTSTRAP_PORT`（默认 8998）连通性。
- [ ] **10. 审计异构卡型 TP 与 GPU Staging Buffer**：异构上线前跑 `python3 calc/10.py` 核对单百万输出成本，规避「A100 TP4 反贵 18.8%」与「H200 TP2 净余缩水」；跨 TP 时校验 GQA KV 头整除性并在 SGLang Mooncake 启用 GPU Staging Buffer。
- [ ] **11. 演练 RDMA 断链降级回合设熔断**：跨机 RDMA 失败率 > 5% 持续 2 分钟时，由网关切流至备用 Chunked Prefill 合设池或将同构 Flex 池切回本地合设，以短时放宽 ITL 保住可用性，避免失败重试诱发显存泄漏。
- [ ] **12. 对账五段单请求 Trace 埋点**：对照 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/) 校验同一 `request_id` 贯通「Prefill 排队 / Prefill 计算 / KV 传输 / Decode 排队 / 首 Token 生成」五段时间戳，防止把网络 Incast 误判为 GPU 算力不足。

## 延伸阅读

- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：单实例 Roofline、Chunked Prefill 预算与 Cloudflare GLM-5.3 容量失配复盘。
- 📎 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)：前缀命中路由与多级卸载如何压低 Prefill 算力与 KV 传输体积。
- 📎 [AI-12｜在线推理集群｜大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩](./12-model-weight-distribution-scaling.md)：双池独立扩缩、Flex 角色切换滞回与权重加载加速。
- 📎 [AI-17｜Agent 与 AI 经济性｜多模态与扩散模型推理运维：视觉编码器、视频/图像长任务队列与异构流水线背压](./17-multimodal-serving-pipelines.md)：含视觉编码器的 EPD 三段分离与视频解码背压治理。
- 📎 [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md)：结合折旧、电力与多代卡拐点的单位经济学拆解。
- 📎 [NET-19｜AI 基础设施｜RDMA 与无损以太网：InfiniBand、RoCEv2、PFC 死锁、DCQCN 与轨道优化拓扑](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)：RoCEv2 Incast、PFC 暂停帧与轨道拓扑协议层详解。
- 📎 [NET-20｜AI 基础设施｜万卡集群网络演进与运维：包喷洒、UEC、PD 分离 KV 网络、光模块闪断与慢节点定位](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/)：PD 分离 KV 传输网络的 Fabric 规划与排障。
- 📎 [SYS-18｜AI 系统｜AI 节点系统解剖：HGX/NVL72 机内拓扑、内核驱动、锁页内存风暴与统一内存](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)：机内 NVLink、PCIe 与 NIC 亲和拓扑。
- 📎 [OBS-18｜AI 遥测与成本｜万卡硬件与通信遥测：DCGM SM 有效利用率、毫秒级功率/PFC 微突发高频采样与训练慢节点（Straggler）定位](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)：毫秒级 PFC 微突发与 RDMA 拥塞遥测。
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)：跨 P/D 节点的五段延迟 Trace 口径。

## 参考文献

[1] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. USENIX OSDI '24 (2024) [https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

[2] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, Ricardo Bianchini. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. IEEE/ACM ISCA '24, arXiv:2311.18677 (2024) [https://arxiv.org/abs/2311.18677](https://arxiv.org/abs/2311.18677)

[3] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu. Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot. USENIX FAST '25 (2025) [https://www.usenix.org/conference/fast25/presentation/qin](https://www.usenix.org/conference/fast25/presentation/qin)

[4] Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. arXiv:2407.00079 (2024) [https://arxiv.org/abs/2407.00079](https://arxiv.org/abs/2407.00079)

[5] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav Gulavani, Alexey Tumanov, Ramachandran Ramjee. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. USENIX OSDI '24 (2024) [https://www.usenix.org/conference/osdi24/presentation/agrawal](https://www.usenix.org/conference/osdi24/presentation/agrawal)

[6] DeepSeek-AI. Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview. Open Source Week, GitHub (2025) [https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)

[7] Meta / NousResearch Mirror. Meta-Llama-3.1-70B-Instruct config.json. Hugging Face (2024) [https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)

[8] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[9] NVIDIA. NVIDIA H200 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h200/](https://www.nvidia.com/en-us/data-center/h200/)

[10] NVIDIA. NVIDIA A100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/a100/](https://www.nvidia.com/en-us/data-center/a100/)

[11] vLLM Authors. NixlConnector Usage Guide — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/nixl_connector_usage/](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/)

[12] vLLM Authors. MooncakeConnector Usage Guide — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/mooncake_connector_usage/](https://docs.vllm.ai/en/stable/features/mooncake_connector_usage/)

[13] vLLM Authors. Disaggregated Prefilling — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/disagg_prefill/](https://docs.vllm.ai/en/stable/features/disagg_prefill/)

[14] SGLang Team. PD Disaggregation — SGLang Documentation (2026) [https://docs.sglang.io/docs/advanced_features/pd_disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)

[15] NVIDIA. NVIDIA Dynamo: A Datacenter Scale Distributed Inference Serving Framework. GitHub (2026) [https://github.com/ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo)

[16] NVIDIA. NIXL: NVIDIA Inference Xfer Library. GitHub (2026) [https://github.com/ai-dynamo/nixl](https://github.com/ai-dynamo/nixl)

[17] Moonshot AI / KVCache-AI. Mooncake: KVCache-centric Serving Platform and Transfer Engine. GitHub (2026) [https://github.com/kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake)

[18] SGLang Team. SGLang security update: improving request isolation. LMSYS Org Blog (2026) [https://www.lmsys.org/blog/2026-10-26-cf-security](https://www.lmsys.org/blog/2026-10-26-cf-security)

[19] vLLM Contributors. Issue #35943: [Bug]: [MooncakeConnector] Decode side requests stuck in WAITING_FOR_REMOTE_KVS indefinitely on transfer failure, causing HBM leak. GitHub (2026) [https://github.com/vllm-project/vllm/issues/35943](https://github.com/vllm-project/vllm/issues/35943)

[20] NVIDIA Dynamo Contributors. Issue #19329: [BUG]: vLLM disagg multimodal: decode re-decodes video before KV pull, outlives NIXL KV lease and generates from stale KV. GitHub (2026) [https://github.com/ai-dynamo/dynamo/issues/19329](https://github.com/ai-dynamo/dynamo/issues/19329)

[21] NVIDIA Dynamo Contributors. Issue #17757: [BUG]: Failed Mooncake prefill advertises an unavailable KV transfer. GitHub (2026) [https://github.com/ai-dynamo/dynamo/issues/17757](https://github.com/ai-dynamo/dynamo/issues/17757)

[22] Kevin Flansburg, Michelle Chen. Cross-request KV cache exposure in the GLM-5.3 Workers AI model, and our remediation with SGLang. Cloudflare Blog (2026) [https://blog.cloudflare.com/kv-cache-exposure-remediation/](https://blog.cloudflare.com/kv-cache-exposure-remediation/)

---

上一篇：[AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md) · [目录](./README.md) · 下一篇：[AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)
