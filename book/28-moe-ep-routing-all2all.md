# AI-28｜在线推理集群｜MoE 大规模专家并行（EP）：路由倾斜、All-to-All 尾延迟与动态冗余副本

> 混合专家模型（MoE）把总参数与单 Token 激活算力解耦，使百亿级激活算力承载数千亿参数成为可能，却把在线推理的瓶颈从纯张量并行（TP）的机内通信转移到跨机稀疏 All-to-All 同步栅栏与热点专家长尾上。本文以 DeepSeek-V3/R1（256 路由专家、top-8、58 层 MoE）并对照 Qwen3-235B-A22B 与 Mixtral-8x22B 为基准，建立 Zipf 路由倾斜、分层节点限流路由、DeepEP IBGDA 与双微批重叠、EPLB 动态冗余副本与迟滞冷却，以及大 EP 组爆炸半径的可复算模型，给出 12 项可直接落地的值班检查清单（公开资料核对于 2026 年 12 月）。

## 核心结论

- **大 EP 下大数定律失效，静态重排无法消除单专家热点**：DeepSeek-V3/R1 单专家跨 58 层 MoE 的 FP8 权重为 2.379 GiB，256 个路由专家合计 609.00 GiB（`calc/28.py`），无法装入单机 8×H100 80GB，必须跨多机采用 DP-Attention + EP-FFN 部署。EP 从 8 扩至 256 后，每卡托管专家数从 32 降至 1，卡内平滑效应消失：Zipf 指数 $`\alpha = 1.0`$ 时，静态随机映射的最热卡负载比 $`\rho_{\max}`$ 从 EP=8 的 1.89× 飙至 EP=64 的 8.68× 与 EP=256 的 32.00×；即便执行无副本最优静态装箱（LPT），EP=64 仍卡在 8.13×、EP=256 仍为 32.00×，单个热点专家不可拆给多卡，这是大规模 EP 必须引入冗余副本的数学前提。
- **M=4 节点限流路由与分层去重将跨机 IB 载荷恒定压低 55.0%**：单 Token 往返由 FP8 Dispatch（7,392 B）与 BF16 Combine（14,336 B）组成，共 21,728 B。面对机内 NVLink 4.0（双向 900 GB/s）与跨机 400G NDR IB（单向 50 GB/s）约 9 倍带宽落差，采用 DeepSeek-V3 的 $`M=4`$ 节点限流路由[[8]](https://arxiv.org/abs/2412.19437)叠加机内 NVLink 扇出后，EP=32 至 EP=256 的跨机 IB 载荷恒定较平坦 All-to-All 降 55.0%，在 EP=256 降至 74.0 KiB（较无上限分层去重 147.5 KiB 再省 49.9%，`calc/28.py`）。
- **DeepEP IBGDA 与双微批重叠（TBO）压低稳态延迟，强倾斜会击穿重叠窗口**：EP=64 在 $`B_{\text{rank}} = 64, \rho = 1.0`$ 下，通用 NCCL All-to-All 的 61 层解码 ITL 为 31.95 ms；切至 GPU 直发 RDMA 的 DeepEP Low-Latency[[10]](https://github.com/deepseek-ai/DeepEP) 降至 25.61 ms，叠加 TBO / DualPipe 双微批重叠[[12]](https://github.com/deepseek-ai/DualPipe)压至 19.75 ms（较串行再快 1.30×，单卡 3,239.9 tok/s）。但在 $`B_{\text{rank}} = 128`$ 下倾斜升至 $`\rho = 4.0\times`$ 时，单层通信从 254.5 μs 涨至 898.1 μs 并反超计算（791.7 μs），TBO 后 ITL 仍恶化至 56.44 ms。
- **EPLB 冗余复制以 2.38 GiB/卡显存换 284% 吞吐，过复制反噬 ITL**：EP=64、$`B_{\text{rank}} = 128, \alpha = 1.0`$ 下（H100 80GB 净可用 68.0 GiB），无副本重排（$`R=0`$）仅增吞吐 6.5%（1,088.6 → 1,159.6 tok/s）；EPLB[[11]](https://github.com/deepseek-ai/EPLB)增配 $`R=64`$ 冗余槽（每卡 5 槽，+2.38 GiB HBM、MLA KV 池仅缩 5.7%）后，$`\rho_{\max}`$ 从 8.68× 压至 1.02×，ITL 从 117.58 ms 降至 30.62 ms，单卡吞吐涨至 4,180.2 tok/s（+284.0%）。反观 EP=32，$`R=32`$ 已达 $`\rho_{\max}=1.00\times`$，继续增至 $`R=64`$ 反令 ITL 从 33.96 ms 退化至 35.16 ms。动态重排周期呈 U 型损耗谷，180–300 s 配迟滞阈值可将综合损耗压在 1.58%（30 s 高频震荡达 11.13%）。
- **同步 EP 组将单卡故障与慢网卡放大为整组停摆，规模必须受可用性约束**：每吐 1 词需穿过 58 层 × 2 次 = 116 道同步栅栏。单卡 MTBF 5,000 h、重建 MTTR 15 m 下（示意），组 MTBF 从 EP=32 的 156.2 h（可用性 99.840%）跌至 EP=64 的 78.1 h（99.681%）与 EP=256 的 19.5 h（98.736%）。EP=64 中仅 1 张网卡从 400G 降至 100G 即可令整组稳态 ITL 膨胀 1.71×（19.75 → 33.84 ms），波及 63 张好卡（98.4%）；64 卡复合推演叠加热点爆发后 P99 ITL 达 316.45 ms（利用率 8.2%），隔离坏节点并裂变为两组 EP=32（$`R=32`$）可拉回 30.37 ms。

本篇承接 [AI-09](./09-inference-queueing-kv-memory.md) 的显存带宽与 Roofline 分析、[AI-10](./10-prefill-decode-disaggregation.md) 的 PD 分离架构与 [AI-03](./03-topology-aware-placement.md) 的网络拓扑约束，并向下衔接 [AI-23](./23-speculative-decoding-sre.md) 的稀疏 MoE 投机解码亲和性、[AI-06](./06-stragglers-silent-corruption.md) 的慢节点定界以及 [AI-27](./27-llm-infra-defaults-pitfalls.md) 的 NCCL / RDMA 默认参数校验。

![MoE 专家并行靠路由均衡、低延迟通信与容错三层控制](assets/28-moe-ep-routing-all2all/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制与模型 | 首选工具 / 信号 |
|---|---|---|---|
| 第 1 章 · 范式与倾斜 | 为何 MoE 放弃纯 TP，大 EP 下路由倾斜为何击穿静态均衡 | DP-Attn + EP-FFN、Zipf 水位模型、LPT 下界、CF 丢词 vs Dropless | `calc/28.py`、逐层专家计数 |
| 第 2 章 · 通信与重叠 | 跨机 IB 与机内 NVLink 差 9 倍如何缓解，TBO 何时失效 | FP8/BF16 载荷、M=4 节点限流、DeepEP IBGDA、双微批重叠 | `calc/28.py`、IB 端口遥测 |
| 第 3 章 · EPLB 冗余 | 加多少冗余专家划算，动态重排多快会引发震荡 | D'Hondt 复制 + LPT 装箱、HBM/KV 权衡、迁移 U 型谷与迟滞冷却 | `EPLB`、`--enable-eplb` |
| 第 4 章 · 故障与弹性 | 64/256 卡 EP 组爆炸半径多大，单卡降速与超时怎么止血 | 116 栅栏可用性、单网卡降速放大、NCCL 超时陷阱、对半降级 | `ibdiagnet`、PromQL、DCGM |
| 第 5 章 · 实践与推演 | 业界真实大规模 EP 怎样落地，热点叠坏网卡如何雪崩与止血 | DeepSeek-V3 分池、vLLM/SGLang 集成、MoE 三代演进、64 卡推演 | 公开技术报告与 `calc/28.py` |
| 第 6 章 · Runbook | 上线核对、热点倾斜报警、慢网卡二分与降级止血按什么顺序做 | 12 项量化检查清单、PromQL 阈值与 120 s 降级路径 | Prometheus、CLI 预检脚本 |

## 第 1 章 · MoE 并行范式与路由倾斜动力学：从 DP-Attention + EP-FFN 到 Zipf 热点放大

在线推理服务从稠密大模型（如 Llama 3.1 70B）迈向超大规模稀疏混合专家模型（如 DeepSeek-V3/R1 671B-A37B、Qwen3-235B-A22B）时，并行切分的默认假设发生了根本逆转。对稠密模型而言，张量并行（TP）把权重矩阵与 KV Cache 沿头数和隐维度切到机内 8 张卡上，是单请求降延迟与装下权重的标准手段；但在细粒度高稀疏 MoE 上，继续盲目堆大 TP 不仅会因小矩阵切碎导致 Tensor Core 算力塌方，还会让跨机 TP AllReduce 成为每层两次的同步死结。

### 1.1 为何稀疏大模型告别纯 TP：三代 MoE 架构与 DP-Attn + EP-FFN 拆分

公开的 MoE 模型在过去三年经历了从「少而胖的粗粒度专家」向「多而瘦的细粒度专家 + 共享专家」的演进。`calc/28.py` 按公开架构参数复算了三类代表模型在 FP8 精度（1 B/参数）下的路由专家显存占用：

| 代表模型 | 总参 / 激活参 | MoE 层数 | 路由专家数 $`E`$ / top-$`k`$ | 共享专家 | 隐维 $`H`$ / 专家 $`d_{\text{ff}}`$ | 单专家全层 FP8 | 全专家 FP8 权重 | 典型在线 EP 规模 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Mixtral-8x22B[[6]](https://arxiv.org/abs/2401.04088) | 141B / 39B | 56 | 8 / top-2 | 0 | 6,144 / 16,384 | 15.750 GiB | 126.0 GiB | EP=8（单机 NVLink） |
| Qwen3-235B-A22B[[9]](https://arxiv.org/abs/2505.09388) | 235B / 22B | 94 | 128 / top-8 | 0 | 4,096 / 1,536 | 1.652 GiB | 211.5 GiB | EP=8–32（1–4 机） |
| DeepSeek-V3 / R1[[8]](https://arxiv.org/abs/2412.19437) | 671B / 37B | 58 | 256 / top-8 | 1 | 7,168 / 2,048 | 2.379 GiB | 609.0 GiB | EP=32–320（4–40 机） |

这一演进直接改写了显存与并行预算的物理边界：

1. **纯显存容量倒逼跨机分片**：DeepSeek-V3/R1 单个路由专家含 3 个 SwiGLU 投影矩阵（`gate_proj`、`up_proj`、`down_proj`），单层 $`3 \times 7{,}168 \times 2{,}048 = 44{,}040{,}192`$ 参数；跨 58 层共 2.554B 参数，FP8 占 2.379 GiB（BF16 为 4.758 GiB）。256 个路由专家在 FP8 下即达 609.00 GiB，叠加每卡复制的非路由权重（MLA、1 个共享专家、3 层稠密 FFN 及词嵌入/输出头，约 16.50 GiB），单机 8×H100 80GB（每卡净可用 68.0 GiB）根本装不下（EP=8 单卡权重 92.6 GiB，须单机 8×H200 141GB）。在 H100 80GB 集群上，EP=16 仅余 13.4 GiB KV，生产通常从 EP=32（4 机，每卡权重 35.5 GiB、余 32.5 GiB KV）或 EP=64（8 机，26.0 GiB、余 42.0 GiB KV）起步。
2. **细粒度专家的 GEMM 维度不容 TP 再切**：DeepSeek-V3 单专家中间维仅 $`d_{\text{ff}} = 2{,}048`$（Qwen3-235B 为 1,536）。用 TP=8 横切后每卡宽度缩至 256，Decode 阶段小矩阵算术强度与缓存命中率同步塌方。
3. **DP-Attention + EP-FFN 成为大规模 MoE 标准架构**：DeepSeek-V2/V3[[7]](https://arxiv.org/abs/2405.04434)[[8]](https://arxiv.org/abs/2412.19437)以多头潜在注意力（MLA）将单 Token 全 61 层 KV 压至 68.625 KiB（512 潜维 + 64 RoPE 维，BF16 为 1,152 B/层）。vLLM[[14]](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/) 与 SGLang[[16]](https://docs.sglang.io/docs/advanced_features/expert_parallelism) 据此采用混合并行：注意力层走 DP（各卡独立服务各自请求，免重复存 KV 且消去注意力跨卡 AllReduce）；进入 MoE FFN 前经 All-to-All Dispatch 按路由发往专家卡，Grouped GEMM 后经 Combine 回传原卡。全局有效批放大 EP 倍，单卡仅读 $`E/\text{EP}`$ 个专家权重（均衡态 EP=64 相对 H200 EP=8 将 ITL 从 50.07 ms 压至 19.75 ms），代价是每层引入两次跨机稀疏 All-to-All 强同步。

### 1.2 Zipf 路由倾斜与大 EP 下的大数定律失效

训练阶段可通过辅助负载均衡损失[[1]](https://arxiv.org/abs/2006.16668)[[2]](https://arxiv.org/abs/2101.03961)或 DeepSeek-V3 无辅助损失动态偏置[[8]](https://arxiv.org/abs/2412.19437)把大规模混合语料上的全局路由压得均匀。但在线推理面对高度非平稳的实时流量：早高峰集中涌入代码补全、午间转为长链数学推理、单租户批量跑同模板 JSON 抽取，甚至同批请求共享数千 Token 的相同系统提示词。同域 Token 天然偏好少数专职专家，使在线命中分布呈现典型幂律 Zipf 倾斜。

设第 $`i`$ 热门专家（$`i = 1, \dots, E`$）的路由权重服从 $`w_i \propto i^{-\alpha}`$（$`\alpha = 0`$ 均匀，多域稳态约 0.4–0.6，单域集中可达 0.8–1.2）。因单 Token 在 top-$`k`$ 中对同一专家至多选 1 次，专家 $`i`$ 的边际命中概率满足水位归一化约束：

$$q_i(\alpha) = \min\!\left(1,\; c \cdot i^{-\alpha}\right), \qquad \sum_{i=1}^{E} q_i(\alpha) = k$$

无冗余副本将 $`E`$ 个专家静态分片到 $`\text{EP}`$ 张卡（卡 $`r`$ 承载集合 $`\mathcal{E}_r`$）时，最热卡负载比 $`\rho_{\max}`$ 定义为：

$$\rho_{\max} = \frac{\max_{r \in \{1,\dots,\text{EP}\}} \sum_{i \in \mathcal{E}_r} q_i(\alpha)}{k / \text{EP}}$$

All-to-All Combine 前的同步栅栏使本层耗时由最慢卡封顶。`calc/28.py` 对 $`E=256, k=8`$ 跑 1,000 次静态随机映射蒙特卡洛并与理想静态装箱（LPT，无副本）对照（算例）：

| Zipf 指数 $`\alpha`$ | 头号专家命中率 $`q_1`$ | Top-1 / Top-8 占比 | EP=8 随机 (LPT) | EP=32 随机 (LPT) | EP=64 随机 (LPT) | EP=128 随机 (LPT) | EP=256 随机 (LPT) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.031 | 0.4% / 3.1% | 1.00× (1.00×) | 1.00× (1.00×) | 1.00× (1.00×) | 1.00× (1.00×) | 1.00× (1.00×) |
| 0.4 | 0.176 | 2.2% / 10.8% | 1.16× (1.02×) | 1.60× (1.27×) | 2.17× (1.87×) | 3.32× (3.13×) | 5.65× (5.65×) |
| 0.6 | 0.380 | 4.8% / 18.7% | 1.34× (1.04×) | 2.39× (1.91×) | 3.76× (3.37×) | 6.57× (6.30×) | 12.17× (12.17×) |
| 0.8 | 0.746 | 9.3% / 30.2% | 1.64× (1.10×) | 3.78× (3.23×) | 6.64× (6.18×) | 12.40× (12.08×) | 23.87× (23.87×) |
| 1.0 | 1.000 | 12.5% / 41.8% | 1.89× (1.18×) | 4.80× (4.15×) | 8.68× (8.13×) | 16.40× (16.09×) | 32.00× (32.00×) |
| 1.2 | 1.000 | 12.5% / 51.9% | 2.02× (1.11×) | 5.08× (4.09×) | 9.00× (8.07×) | 16.68× (16.05×) | 32.00× (32.00×) |

![EP 扩至 256 卡，Zipf 倾斜把热点负载推高到 32 倍](assets/28-moe-ep-routing-all2all/fig-02.svg)

这张表揭示了 MoE 运维中最反直觉的一条物理律：

1. **小 EP 掩盖了倾斜，大 EP 把倾斜直接裸露**：在 EP=8（每卡 32 个专家）下，即便 $`\alpha = 1.0`$，LPT 把最热专家与 31 个冷专家打包在同一张卡上，卡内大数定律仍能把 $`\rho_{\max}`$ 压到 1.18×。许多团队在单机 8 卡原型验证时测不出严重的路由倾斜，误以为上线扩到 64 卡只需线性质疑网络带宽，结果一上多机 EP 尾延迟立刻失控。
2. **不可约单专家下界**：任何不增加物理副本的静态重排算法，其最热卡负载都不可能低于「头号专家独自占用的负载」，即存在硬下界：
   $$\rho_{\max}^{\text{static}} \ge \frac{q_1(\alpha)}{k / \text{EP}} = \frac{\text{EP}}{k} \cdot q_1(\alpha)$$
   当 $`\alpha = 1.0`$ 时头号专家饱和（$`q_1 = 1.0`$，即几乎每个 Token 的 top-8 都点名它），在 EP=64 下该硬下界高达 $`64 / 8 = 8.0\times`$（LPT 实算 8.13×），在 EP=256 下高达 $`256 / 8 = 32.0\times`$。只要允许单专家只存在于单张 GPU 上，无论怎么交换专家位置，全组算力都会被这一张卡死死按住。

### 1.3 容量因子（CF）丢弃与无丢弃（Dropless）同步栅栏的硬权衡

早期大规模 MoE 训练框架（GShard[[1]](https://arxiv.org/abs/2006.16668) 与 Switch Transformer[[2]](https://arxiv.org/abs/2101.03961)）为避免静态编译图下的变长张量与最慢卡拖拽，为每个专家设定固定容量上限 $`C = \text{CF} \cdot \bar{L}_{\text{expert}}`$（通常容量因子 $`\text{CF} \in [1.0, 1.5]`$），超额路由的 Token 直接丢弃（Token Dropping），跳过该专家 FFN 仅走残差直连。

在预训练海量语料上，少量丢词可以靠梯度噪声消化；但在在线推理中，固定容量因子丢词会直接破坏单条请求的语义正确性（例如代码生成突然丢失语法括号、推理链跳步出错）。`calc/28.py` 计算了在 $`E=256, k=8`$ 下不同 Zipf 倾斜强度对应的路由对丢弃率与无丢弃（Dropless）单专家最大膨胀倍数（算例）：

| Zipf 指数 $`\alpha`$ | 无丢弃最热专家倍数 | CF=1.0 丢弃率 | CF=1.25 丢弃率 | CF=1.5 丢弃率 | CF=2.0 丢弃率 |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.00× | 0.00% | 0.00% | 0.00% | 0.00% |
| 0.6 | 12.17× | 28.63% | 23.47% | 19.80% | 14.87% |
| 0.8 | 23.87× | 41.25% | 36.83% | 33.41% | 28.33% |
| 1.0 | 32.00× | 52.91% | 49.14% | 46.08% | 41.26% |
| 1.2 | 32.00× | 62.42% | 59.17% | 56.43% | 51.95% |

数字一目了然：只要线上出现中等倾斜（$`\alpha = 0.6`$），即便把容量因子放宽到训练期罕见的 CF=2.0，仍有 14.87% 的专家激活被静默截断，在 58 层 MoE 上几乎没有任何一条长输出能全身而退。因此 MegaBlocks[[5]](https://arxiv.org/abs/2211.15841) 提出的块稀疏无丢弃计算（Dropless MoE）与 DeepSeek-V3/vLLM/SGLang 线上采用的动态变长 Grouped GEMM 成为在线推理唯一合理选择：零丢弃保住数学等价性，把原本隐藏在质量掉点里的倾斜成本，显性化为 All-to-All 与计算栅栏的尾延迟——再交由第 2 章的低延迟通信与第 3 章的动态冗余副本来消化。

## 第 2 章 · All-to-All Dispatch 与 Combine 通信算术：NVLink、IBGDA 与双微批重叠

确定无丢弃 DP-Attention + EP-FFN 后，每层 MoE 都要跨过两道网络关口：Dispatch（把各卡 Token 发往目标专家卡）与 Combine（把专家输出发回原 DP 卡并加权求和）。

### 2.1 单 Token 载荷与物理链路落差：900 GB/s NVLink 对阵 400G NDR IB

按 DeepSeek-V3 隐维 $`H = 7{,}168`$ 与工程精度约定（Dispatch 传 FP8 减半载荷，Combine 传 BF16 防多专家规约溢出）[[8]](https://arxiv.org/abs/2412.19437)[[10]](https://github.com/deepseek-ai/DeepEP)，单个 Token-专家路由对的净载荷为：

- **FP8 Dispatch**：$`7{,}168 \times 1\text{ B} + (7{,}168 / 128) \times 4\text{ B} = 7{,}392\text{ B}`$（约 7.22 KiB，含每 128 维 1 个 FP32 块缩放因子）。
- **BF16 Combine**：$`7{,}168 \times 2\text{ B} = 14{,}336\text{ B}`$（14.00 KiB），往返合计 21,728 B（21.22 KiB）。

与之对应，8 卡 H100 SXM 节点存在一道 9 倍带宽断崖（对齐 [AI-03](./03-topology-aware-placement.md)）：机内 NVLink 4.0 单卡双向 900 GB/s（单向 450 GB/s、有效约 360 GB/s、启动延迟约 8 μs）；跨机单卡配 1 张 400 Gbps NDR IB 网卡，单向峰值仅 50 GB/s（DeepEP IBGDA 有效约 44 GB/s，通用 NCCL 小批有效约 34 GB/s）。若把 64 卡或 256 卡当成平坦全互联集合直接发包，87.5%–96.9% 的流量都会挤进窄了 9 倍的跨机 IB 管道。

### 2.2 分层去重与 DeepSeek-V3 的 M=4 节点限流路由

缓解跨机 IB 瓶颈靠两级叠加优化：

1. **分层去重中继（Hierarchical Deduplicated Relay）**：同一 Token 选中的 8 个专家常有多个落在同一台远端节点的不同卡上。平坦 All-to-All 按专家各发一份，期望跨机拷贝为 $`k(1 - 1/N)`$（$`N = \text{EP}/8`$ 为节点数）。分层去重改为每台目标节点仅跨 IB 发 1 份，抵达后经机内 900 GB/s NVLink 扇出；Combine 先机内归约再跨 IB 回传 1 份。无上限时期望命中远端节点数为 $`(N - 1)\left[1 - (1 - 1/N)^k\right]`$。
2. **M=4 节点限流路由（Node-Limited Routing）**：当 EP 扩至 16 机（EP=128）或 32 机（EP=256），8 个专家大概率散落 6–7 个远端节点，单纯去重红利迅速消退。DeepSeek-V3 在门控中硬约束每个 Token 最多只选 $`M = 4`$ 个节点上的专家[[8]](https://arxiv.org/abs/2412.19437)。当 $`N \ge M`$ 时，单 Token 跨机远端拷贝期望收敛为：
   $$\mathbb{E}[C_{\text{IB}}^{(M)}] = M\left(1 - \frac{1}{N}\right)\left[1 - \left(1 - \frac{1}{M}\right)^k\right]$$
   除以平坦拷贝数 $`k(1 - 1/N)`$ 后 $`(1 - 1/N)`$ 精确消去，得出与规模无关的恒定削减率：对 $`M=4, k=8`$，跨机 IB 载荷较平坦模式恒定压低 $`1 - \frac{4}{8}(1 - 0.75^8) = 55.0\%`$。

`calc/28.py` 给出 EP=8 至 EP=256 下三种策略的单 Token 跨机往返字节对比（算例）：

| EP 规模（节点数） | 平坦 All-to-All 拷贝 / 载荷 | 无上限分层去重拷贝 / 载荷 | M=4 节点限流 + 去重拷贝 / 载荷 | 较平坦削减 | 较无上限去重再省 |
|---|---:|---:|---:|---:|---:|
| EP=8（1 机） | 0.00 / 0.0 KiB | 0.00 / 0.0 KiB | 0.00 / 0.0 KiB | 0.0% | 0.0% |
| EP=32（4 机） | 6.00 / 127.3 KiB | 2.70 / 57.3 KiB | 2.70 / 57.3 KiB | -55.0% | 0.0% |
| EP=64（8 机） | 7.00 / 148.5 KiB | 4.59 / 97.5 KiB | 3.15 / 66.8 KiB | -55.0% | -31.5% |
| EP=128（16 机） | 7.50 / 159.1 KiB | 6.05 / 128.4 KiB | 3.37 / 71.6 KiB | -55.0% | -44.2% |
| EP=256（32 机） | 7.75 / 164.4 KiB | 6.95 / 147.5 KiB | 3.49 / 74.0 KiB | -55.0% | -49.9% |

![M=4 节点限流路由把跨机 IB 载荷恒定压低 55%](assets/28-moe-ep-routing-all2all/fig-03.svg)

这一结果对拓扑编排提出了强前置条件：M=4 节点限流依赖逻辑专家分组与物理节点的严格对齐。若 Kubernetes 调度器把同一逻辑节点组的 8 张卡打散到不同物理宿主机，原本假设走机内 NVLink 的局部扇出就会退化成跨机 IB 流量，55% 的带宽红利瞬间归零。

### 2.3 DeepEP 内核分化与双微批计算通信重叠（TBO / DualPipe）

字节数压下来后，Decode 阶段的另一只拦路虎是「小包同步开销」。在单卡批大小 $`B_{\text{rank}} = 8\text{–}64`$ 时，单次 Dispatch 发往单个远端节点的净载荷仅数十至数百 KB，通用 NCCL 的 `ncclSend/ncclRecv` 依赖宿主机 CPU 代理线程下发 RDMA 工作队列元素（WQE）与轮询完成队列，单次 All-to-All 固定启动与同步延迟高达 50–60 μs；乘以 58 层 × 2 次，光空等通信启动就吃掉近 7 ms。

DeepSeek 开源的 DeepEP[[10]](https://github.com/deepseek-ai/DeepEP) 与 NVIDIA NVSHMEM 的 IBGDA（InfiniBand GPUDirect Async）[[18]](https://docs.nvidia.com/nvshmem/api/using.html) 针对 Prefill 与 Decode 截然不同的流量画像，拆出了两套专用内核：

- **Normal Mode（高吞吐模式，面向 Prefill 与训练）**：单批 Token 数达数千，属带宽受限区。内核显式划分一定数量 SM 负责 NVLink 与 RDMA 的分层搬运与异步转发，优先压榨 400G IB 有效带宽（可达约 46 GB/s），单次启动开销约 36 μs，容忍稍高延迟以换取极高大包吞吐。
- **Low-Latency Mode（低延迟模式，面向在线 Decode）**：绕过宿主机 CPU 代理，利用 IBGDA 让 GPU Warp 直接向 InfiniBand 网卡门铃（Doorbell）写 RDMA 请求，单次固定延迟压至约 18 μs，且支持「通信钩子（Hook）不占 SM」的异步后台收发——从而把全部或绝大多数计算 SM 留给并发执行的 Attention 与 GEMM。

有了不占 SM 的异步 RDMA 钩子，就可以把训练侧 DualPipe[[12]](https://github.com/deepseek-ai/DualPipe) 的双向掩盖思想落地到推理侧，即 vLLM 与 SGLang 实现的双微批重叠（Two-Batch Overlap, TBO）[[14]](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)[[16]](https://docs.sglang.io/docs/advanced_features/expert_parallelism)：将每张 DP 卡的活跃批次 $`B_{\text{rank}}`$ 均分为微批 A 与微批 B。当微批 A 执行跨机 Dispatch / Combine RDMA 传输时，微批 B 正好在本地 GPU 上跑 MLA Attention、共享专家与路由专家 Grouped GEMM；随后两微批交换角色，把原本串行的 $`T_{\text{comp}} + T_{\text{comm}}`$ 压缩为近似 $`\max(T_{\text{comp}}, T_{\text{comm}})`$（含微批拆分带来的少量重复读权重与同步开销）。

`calc/28.py` 在均衡态（$`\rho = 1.0`$、4K 上下文、DeepSeek-V3 FP8 61 层）下扫描了单卡批大小 $`B_{\text{rank}} \in \{8, 16, 32, 64, 128, 256\}`$ 的端到端解码 ITL（算例）：

| 单卡批 $`B_{\text{rank}}`$ | EP=8 NVLink (H200) | EP=64 通用 NCCL | EP=64 DeepEP-Norm | EP=64 DeepEP-LL (串行) | EP=64 DeepEP-LL + TBO | TBO 提速 | TBO 单卡吞吐 (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 42.16 ms | 18.49 ms | 15.69 ms | 13.63 ms | 12.56 ms | 1.09× | 636.7 |
| 16 | 43.29 ms | 20.41 ms | 17.37 ms | 15.35 ms | 13.59 ms | 1.13× | 1,177.2 |
| 32 | 45.55 ms | 24.26 ms | 20.73 ms | 18.77 ms | 15.65 ms | 1.20× | 2,045.3 |
| 64 | 50.07 ms | 31.95 ms | 27.45 ms | 25.61 ms | 19.75 ms | 1.30× | 3,239.9 |
| 128 | 59.11 ms | 49.59 ms | 43.14 ms | 41.56 ms | 30.45 ms | 1.36× | 4,204.1 |
| 256 | 77.18 ms | 86.98 ms | 76.63 ms | 75.55 ms | 54.15 ms | 1.40× | 4,727.8 |

![DeepEP 加双微批重叠，把 EP=64 延迟压至 19.8ms](assets/28-moe-ep-routing-all2all/fig-04.svg)

![四类 MoE 通信与重叠方案在时延和算力代价上分化明显](assets/28-moe-ep-routing-all2all/fig-05.svg)

对比表中有两个关键拐点值得值班工程师记牢：第一，小批下（$`B_{\text{rank}} = 8`$）TBO 收益仅 1.09×，若单微批小到每卡只有 1–2 条请求，拆批反而引入内核启动税与额外读权重开销，因此生产引擎通常为 TBO 设最低触发批大小门槛（例如 $`B_{\text{rank}} \ge 16`$ 或 32）；第二，也是最常被忽视的——TBO 只能掩盖均衡态的通信，一旦出现路由倾斜，最热卡同时承受入向流量汇聚（Incast）与超载专家 GEMM，通信耗时按 $`\rho_{\max}`$ 线性暴涨并迅速反超计算耗时。`calc/28.py` 在 EP=64、$`B_{\text{rank}} = 128`$ 下模拟了倾斜比 $`\rho_{\max}`$ 从 1.0× 恶化到 5.0× 时的 TBO 坍塌过程（算例）：

| 最热卡负载比 $`\rho_{\max}`$ | 单层计算 $`T_{\text{comp}}`$ | 单层通信 $`T_{\text{comm}}`$ | 串行 ITL | TBO ITL | TBO 相对串行 | 单卡吞吐 (tok/s) | 瓶颈主导 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1.0× | 449.9 μs | 254.5 μs | 41.56 ms | 30.45 ms | 1.36× | 4,204.1 | 计算主导（通信全掩盖） |
| 1.5× | 506.8 μs | 361.8 μs | 51.08 ms | 34.08 ms | 1.50× | 3,755.8 | 计算主导 |
| 2.0× | 563.8 μs | 469.1 μs | 60.61 ms | 37.72 ms | 1.61× | 3,393.8 | 逼近临界平衡 |
| 3.0× | 677.8 μs | 683.6 μs | 79.66 ms | 44.98 ms | 1.77× | 2,845.4 | 通信反超计算 |
| 4.0× | 791.7 μs | 898.1 μs | 98.71 ms | 56.44 ms | 1.75× | 2,267.9 | 通信溢出，破 50 ms SLO |
| 5.0× | 905.6 μs | 1,112.7 μs | 117.76 ms | 69.51 ms | 1.69× | 1,841.6 | 通信严重拥塞，吞吐腰斩 |

当 $`\rho_{\max}`$ 越过 3.0×，单层通信耗时（683.6 μs）正式超过计算耗时（677.8 μs）；到 4.0× 时即便开着 TBO，ITL 也冲破 50 ms SLO 来到 56.44 ms，单卡吞吐较均衡态暴跌 46.1%。结论非常清晰：DeepEP 与 TBO 解决的是「物理链路与流水线效率」，但要守住高倾斜下的 P99 ITL，必须把 $`\rho_{\max}`$ 本身打回 1.0–1.2×，这就是第 3 章动态冗余副本的职责。

## 第 3 章 · EPLB 动态冗余副本与在线重排：用 2.38 GiB 显存税换 284% 吞吐

第 1.2 节证明，在 EP=64 及以上规模中，只要热点专家仅存 1 份物理权重，静态装箱就无法突破 $`\rho_{\max} \ge (\text{EP}/k) q_1`$ 的下界。打破下界的唯一办法是让逻辑专家与物理专家解耦：为热点逻辑专家在多卡上创建冗余物理副本，将汇聚的 Token 分摊至多槽。

### 3.1 EPLB 算法原理：贪心冗余分配与等槽位 LPT 装箱

DeepSeek 开源的专家并行负载均衡器（EPLB）[[11]](https://github.com/deepseek-ai/EPLB) 以两阶段确定性算法完成无损均衡：

1. **热点冗余副本分配（D'Hondt 最大均载贪心）**：依据滑动窗口内各逻辑专家真实命中负载 $`w_i`$ 与冗余物理槽预算 $`R`$（总物理槽 $`S = E + R`$），初始化 $`c_i = 1`$，迭代 $`R`$ 轮每次将 1 个冗余槽分给单副本均载最高的专家：
   $$i^* = \arg\max_{i \in \{1, \dots, E\}} \frac{w_i}{c_i}, \qquad c_{i^*} \leftarrow c_{i^*} + 1$$
   经过 $`R`$ 轮分配，头号热专家获 6–16 份物理副本，单槽均载被摊薄至 $`w_i / c_i`$。
2. **等槽位约束 LPT 装箱**：为保持各卡 Grouped GEMM 静态内存布局规整，每卡槽数上限统一为 $`s_{\text{gpu}} = \lceil (E + R) / \text{EP} \rceil`$。将 $`E + R`$ 个物理槽按 $`w_i / c_i`$ 降序放入当前最轻且未满槽的 GPU（分层模式先按组打散至各节点再机内装箱）。推理时门控仍输出 256 逻辑专家 top-8，再经驻留显存的轻量映射表将多副本专家请求均匀（或本地节点优先）派发到物理槽。

### 3.2 HBM 权重税、MLA KV 池挤压与过复制反噬

每多 1 个物理槽，跨 58 层 FP8 权重增占 2.379 GiB，直接从 H100 80GB 净显存池（68.0 GiB 扣除 16.50 GiB 非路由权重与基础路由专家后的 MLA KV 池）中扣减。`calc/28.py` 在高倾斜态（$`\alpha = 1.0, B_{\text{rank}} = 128`$、DeepEP-LL + TBO）下评估了 EP=32 与 EP=64 在 $`R \in \{0, 16, 32, 64\}`$ 的收益与代价（算例）：

| EP 规模 | 均衡策略 | 每卡槽数 (+HBM) | 剩余 KV 池 (变动) | 单卡 4K 并发上限 | 热 1 副本数 | 最热卡 $`\rho_{\max}`$ | 解码 ITL | 单卡吞吐 (较基线) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EP=32 | 静态随机（无 EPLB） | 8 (+0.00 GiB) | 32.47 GiB (0.0%) | 121 条 | 1 | 4.80× | 58.58 ms | 2,185.1 (+0.0%) |
| EP=32 | EPLB 仅重排 (R=0) | 8 (+0.00 GiB) | 32.47 GiB (0.0%) | 121 条 | 1 | 4.15× | 53.35 ms | 2,399.2 (+9.8%) |
| EP=32 | EPLB R=16 | 9 (+2.38 GiB) | 30.09 GiB (-7.3%) | 112 条 | 6 | 1.00× | 33.96 ms | 3,769.1 (+72.5%) |
| EP=32 | EPLB R=32 | 9 (+2.38 GiB) | 30.09 GiB (-7.3%) | 112 条 | 10 | 1.00× | 33.96 ms | 3,769.1 (+72.5%) |
| EP=32 | EPLB R=64 | 10 (+4.76 GiB) | 27.71 GiB (-14.7%) | 103 条 | 16 | 1.00× | 35.16 ms | 3,640.6 (+66.6%) |
| EP=64 | 静态随机（无 EPLB） | 4 (+0.00 GiB) | 41.98 GiB (0.0%) | 156 条 | 1 | 8.68× | 117.58 ms | 1,088.6 (+0.0%) |
| EP=64 | EPLB 仅重排 (R=0) | 4 (+0.00 GiB) | 41.98 GiB (0.0%) | 156 条 | 1 | 8.13× | 110.39 ms | 1,159.6 (+6.5%) |
| EP=64 | EPLB R=16 | 5 (+2.38 GiB) | 39.61 GiB (-5.7%) | 147 条 | 6 | 1.37× | 33.11 ms | 3,866.3 (+255.2%) |
| EP=64 | EPLB R=32 | 5 (+2.38 GiB) | 39.61 GiB (-5.7%) | 147 条 | 10 | 1.03× | 30.66 ms | 4,174.2 (+283.4%) |
| EP=64 | EPLB R=64 | 5 (+2.38 GiB) | 39.61 GiB (-5.7%) | 147 条 | 16 | 1.02× | 30.62 ms | 4,180.2 (+284.0%) |

![EP=64 配 64 冗余槽，吞吐涨 284% 仅损 5.7% KV](assets/28-moe-ep-routing-all2all/fig-06.svg)

对照 EP=32 与 EP=64 两组结果，可以提炼出三条极有实操价值的容量规律：

1. **只重排不复制形同虚设**：在 EP=64 下，开启无副本 EPLB（$`R=0`$）仅把吞吐拉高 6.5%（ITL 仍高达 110.39 ms）；只要每卡多拨 1 个物理槽（仅 2.38 GiB HBM，MLA 4K 并发上限从 156 微降至 147，仅损 5.7% KV），$`R=32/64`$ 就把 ITL 拦腰斩断至 30.62 ms，单卡吞吐飙升 +284.0%。同时由于单请求驻留时间缩短近 3.8×，按 [AI-09](./09-inference-queueing-kv-memory.md) 的 KV 显存时间面积公式，集群实际稳态请求到达率上限反而暴涨逾 3.5 倍。
2. **冗余总数应取 EP 的整数倍**：EP=32 上 $`R=16`$ 与 $`R=32`$ 的等槽位上限同为 $`\lceil (256+R)/32 \rceil = 9`$ 槽/卡（显存开销完全相同），EP=64 上 $`R=16/32/64`$ 的上限同为 5 槽/卡。把 $`R`$ 设为 EP 的 1 倍整数（EP=32 配 $`R=32`$ 得 288 槽，EP=64 配 $`R=64`$ 得 320 槽）既不浪费对齐填充显存，又能给热点专家留足最多副本裕度，与 DeepSeek-V3 技术报告第 3.4 节在 Prefill EP=32 上配 32 个冗余专家（每卡 9 槽）的做法完全一致[[8]](https://arxiv.org/abs/2412.19437)。
3. **警惕过复制反噬**：EP=32 配到 $`R=64`$（每卡 10 槽）时，$`\rho_{\max}`$ 早已在 $`R=32`$ 时触底 1.00×，多出来的第 10 个槽既没有再削减通信不均，又白白切掉 4.76 GiB KV（-14.7%）并迫使每张卡在 Decode 阶段多读 1 份专家权重，导致 ITL 从 33.96 ms 倒退至 35.16 ms、吞吐反降 3.4%。线上原则很明确：优先给每卡配 1 个冗余槽（$`R = \text{EP}`$），仅在极高稀疏、单卡仅 1–2 槽且观测到持久 $`\rho_{\max} > 1.3`$ 时才考虑第 2 槽。

### 3.3 后台迁移窗口成本与迟滞冷却（Hysteresis）防震荡

在线流量热点随业务时段漂移，旧 EPLB 副本布局会逐步失效，需要在线重排。但重排本身存在网络与同步代价：

- **单专家搬运耗时**：搬运 1 个路由专家（58 层共 2.554 GB FP8）须后台限速防抢占业务 All-to-All。机内 NVLink 限速 50 GB/s 时需 51.1 ms，跨机 RDMA 限速 8 GB/s 时需 319.3 ms（`calc/28.py`）。
- **整轮迁移开销与短窗震荡**：一次替换 16 个专家槽的跨机限速传输约 5.11 s；双缓冲异步拷贝叠加链路争抢（按 20% 折算约 1.02 s）与原子切表/图索引刷新停顿（约 0.48 s），单次等效损耗约 1.50 s。若采样重排周期过短（如 30 s），批间随机噪声会引发相邻专家反复换位（计入 2.2× 噪声抖动乘子）。

`calc/28.py` 给出重排周期 $`T_{\text{rebal}} \in [30\text{ s}, 1{,}800\text{ s}]`$ 的 U 型综合损耗曲线（算例）：

| 重排周期 $`T_{\text{rebal}}`$ | 均摊迁移与震荡损耗 | 热点漂移滞后损耗 | 综合吞吐损耗 | 工程评估 |
|---:|---:|---:|---:|---|
| 30 s | 11.01% | 0.12% | 11.13% | 高频震荡（噪声误触发） |
| 60 s | 3.75% | 0.23% | 3.98% | 偏激进（轻度抖动） |
| 180 s | 0.92% | 0.67% | 1.58% | 快响应推荐下界 |
| 300 s | 0.50% | 1.07% | 1.58% | 生产稳态最优点 |
| 600 s | 0.25% | 1.98% | 2.23% | 慢漂移区间 |
| 1,800 s | 0.08% | 4.42% | 4.51% | 严重滞后（热点失配久） |

![EPLB 重排周期呈 U 型谷，180 至 300 秒综合损耗最低](assets/28-moe-ep-routing-all2all/fig-07.svg)

因此，生产级动态 EPLB（如 vLLM 的 `--eplb-config` 与 SGLang 的 `--ep-num-redundant-experts` / `--eplb-rebalance-num-iterations`[[14]](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)[[16]](https://docs.sglang.io/docs/advanced_features/expert_parallelism)）必须配备四项防震荡参数：

1. **周期锁在 180–300 s 谷底**：结合指数滑动平均（EMA）平滑逐层专家计数器，过滤单批长提示词脉冲。
2. **迟滞触发阈值（Hysteresis）**：仅当预计新方案能把当前 $`\rho_{\max}`$ 降低至少 15%（例如当前 $`\rho_{\max} > 1.35`$ 且新规划可压回 $`< 1.15`$）时才下发迁移；若收益不足 15%，直接跳过本轮保持原状。
3. **冷却期（Cooldown）与单次换槽上限**：每次完成重排后进入至少 180 s 冷却期，并限制单轮最多置换 16 个物理槽、采用按层错峰异步拷贝（逐层提交 RDMA 搬运与指针切换，而非 58 层同时抢占网卡），把单步 ITL 尖刺压在 20 ms 以内。
4. **后台限速与紧急覆盖通道**：常态迁移走独立 RDMA 流量类（TC）或限速 8 GB/s，保护前景业务流；当监测到突发倾斜 $`\rho_{\max} > 3.0`$ 持续 60 s 时，允许突破冷却期立即触发一次紧急重排。

## 第 4 章 · 同步 EP 组的故障模式、爆炸半径与降级弹性

在无状态水平副本池里，64 卡拆成 8 个独立 8 卡副本，单卡故障仅损失 12.5% 容量；但在同步 EP=64 组中，64 张卡共用一条因果前向流水线，任何单点宕机或灰故障都会按整组放大。

### 4.1 116 次同步栅栏与组可用性衰减：EP=32 对阵 EP=64 / 256

DeepSeek-V3/R1 每生成 1 词需穿过 58 层 MoE × 2 次 All-to-All = 116 道跨机同步栅栏。任意 1 卡发生不可恢复 ECC（Xid 95/64，见 [AI-27](./27-llm-infra-defaults-pitfalls.md)）、进程 OOM 或 IB 闪断，全组集合通信立刻中止并触发重建。按单卡综合 MTBF 5,000 小时（约 208 天，对齐 [AI-05](./05-distributed-training-fault-tolerance.md)）、全组重建预热 MTTR 15 分钟计，组 MTBF 为 $`\text{MTBF}_1 / \text{EP}`$。`calc/28.py` 同时核算了单张网卡从 400G 降速至 100G 时的整组 ITL 膨胀（$`B_{\text{rank}} = 64, \rho = 1.2`$，算例）：

| EP 规模（节点） | 单卡权重 / H100 适配 | 组 MTBF | 月均故障 / 停机 | 单组可用性 | 1 网卡 400G→100G ITL (膨胀) | 受波及健康卡占比 |
|---|---|---:|---:|---:|---:|---:|
| EP=8（1 机） | 92.6 GiB（需 H200） | 625.0 h (26.0 d) | 1.15 次 / 17.3 m | 99.960% | 53.30 → 53.30 ms (1.00×) | 7/8 (87.5%) |
| EP=32（4 机） | 35.5 GiB（H100 OK） | 156.2 h (6.5 d) | 4.61 次 / 69.1 m | 99.840% | 24.55 → 29.69 ms (1.21×) | 31/32 (96.9%) |
| EP=64（8 机） | 26.0 GiB（H100 OK） | 78.1 h (3.3 d) | 9.22 次 / 138.2 m | 99.681% | 19.75 → 33.84 ms (1.71×) | 63/64 (98.4%) |
| EP=128（16 机） | 21.3 GiB（H100 OK） | 39.1 h (1.6 d) | 18.43 次 / 276.5 m | 99.364% | 19.32 → 35.92 ms (1.86×) | 127/128 (99.2%) |
| EP=256（32 机） | 18.9 GiB（H100 OK） | 19.5 h (0.8 d) | 36.86 次 / 553.0 m | 98.736% | 19.32 → 36.96 ms (1.91×) | 255/256 (99.6%) |

![同步 EP 组越大可用性越陡，单网卡降速拖慢整组算力](assets/28-moe-ep-routing-all2all/fig-08.svg)

对照数据可以做出清晰的架构取舍：

1. **EP=64 之后可用性急剧滑坡而延迟红利趋平**：EP 从 32 扩到 64，稳态 ITL 从 24.55 ms 压至 19.75 ms（收益显著）；但从 64 继续扩到 128 甚至 256，ITL 几乎停滞（19.75 → 19.32 ms，因为跨机延迟与计算下限已触底），组 MTBF 却腰斩再腰斩至 19.5 小时（平均每天宕一次，月停机超 9 小时，可用性跌破 99%）。除非处于超大规模专用 Decode 池且前端有多个互备 EP 组承接流量，否则在线服务切勿盲目拉大单一 EP 组规模。
2. **灰故障比硬宕机更昂贵**：硬宕机触发健康探针后数秒即可被网关摘流；但单卡降频（散热限功耗）、PCIe 从 Gen5 x16 降级到 Gen3 x8 或单张 IB 网卡因光模块误码协商降速到 100G 时，进程仍返回 HTTP 200，却把 EP=64 里 63 张健康 H100（98.4% 算力）统统拖慢 1.71×。对照 [AI-06](./06-stragglers-silent-corruption.md) 的慢节点规律，大 EP 推理池必须具备亚分钟级慢 Rank 自动识别能力。

### 4.2 NVLink 与 IB 降速定位及 NCCL / DeepEP 超时陷阱

遇到 All-to-All P99 尖刺时，需先将根因二分到路由倾斜、机内 NVLink 退化或跨机 IB 降速三者之一：

1. **三类异常指纹**：
   - **纯路由倾斜**：`max(tokens_per_rank) / mean(tokens_per_rank)` 与 ITL 尖刺同步抬升，但单卡单位 Token 算力耗时与 IB 端口误码正常，热点卡随业务时段游走。
   - **机内 NVLink 降级**：仅单台宿主机内 8 卡局部扇出/归约变慢，跨机 IB 无重传与 PFC；`nvidia-smi nvlink -e` 或 DCGM `DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL` 增长，机内 `all_reduce_perf` 带宽跌离 360 GB/s。
   - **跨机 IB / RoCE 降速或 ECN 风暴**：锁定固定 1–2 张网卡（常致同 Rail 编号 Rank 同步阻塞）；`ibstat` / `ethtool` 显示速率跌离 400G（如 `100G`）或 `port_rcv_errors`、`port_xmit_discards`、`symbol_error`、PFC `pause` 突增；RoCEv2 集群中强倾斜 Incast 还会引发 PFC 反压扩散成交换机队头阻塞。
2. **NCCL 与 DeepEP 超时陷阱**：
   - **盲拉 `NCCL_TIMEOUT` 掩盖死锁**：把超时拉至 1,800 s 会让单卡 QP 异常或集合通信死锁把 64 卡拖成僵尸半小时。在线推理应把服务期看门狗收紧至 60–120 s，并强制开启 `TORCH_NCCL_ENABLE_MONITORING=1` 与 `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`[[17]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。
   - **过短超时撞上切表或图捕获**：将超时压到 10–15 s 易在冷启动加载 609 GiB 权重、CUDA Graph 捕获或 EPLB 迁移停顿时误杀进程。须分离初始化期与服务期超时，并保证 EPLB 逐层切表单步停顿 < 50 ms。
   - **IBGDA 驱动与 ACS 遗漏**：DeepEP Low-Latency 依赖 `nvidia-peermem`、支持 GPUDirect Async 的网卡固件与 `NVSHMEM_IB_ENABLE_IBGDA=1`[[10]](https://github.com/deepseek-ai/DeepEP)[[18]](https://docs.nvidia.com/nvshmem/api/using.html)；内核升级漏编驱动或未关 PCIe ACS（见 [AI-27](./27-llm-infra-defaults-pitfalls.md)）会导致报错或静默退回 CPU 代理，小批延迟瞬间翻倍。

在可观测侧，Prometheus 至少应以 15 s 粒度暴露四条核心 EP 信号（对齐 [AI-24](./24-llm-infra-observability.md)）：

```promql
# 1. 最热 Rank 路由倾斜比 rho_max（> 2.5 持续 2m 触发 EPLB 巡检，> 4.0 报警）
max by (ep_group) (rate(moe_rank_routed_tokens_total[1m]))
  / avg by (ep_group) (rate(moe_rank_routed_tokens_total[1m]))

# 2. All-to-All 栅栏等待占比（区分算力忙还是等慢卡）
histogram_quantile(0.99, sum by (le, ep_group) (rate(moe_all2all_wait_seconds_bucket[1m])))
  / histogram_quantile(0.99, sum by (le, ep_group) (rate(vllm:time_per_output_token_seconds_bucket[1m])))

# 3. 单 Rank 相对组中位数的慢卡偏移（定位 1/64 灰故障 Rank）
(avg by (ep_group, rank) (rate(moe_all2all_duration_seconds_sum[1m]) / rate(moe_all2all_duration_seconds_count[1m])))
  / on(ep_group) group_left
  quantile by (ep_group) (0.5, avg by (ep_group, rank) (rate(moe_all2all_duration_seconds_sum[1m]) / rate(moe_all2all_duration_seconds_count[1m])))
```

### 4.3 降级弹性路径：副本接管、热备换卡与对半裂变

当同步 EP 组确实出现不可逆单卡/单节点故障时，恢复速度决定了可用性公式里的 MTTR 项。业界主要有四条自下而上的恢复路径：

| 恢复机制 | 典型恢复耗时 | 需预留额外资源 | 适用故障场景 | 工程约束 |
|---|---:|---|---|---|
| 全组销毁重建 + 重载权重 | 180–300 s | 0（依赖调度池空闲） | 多节点同时宕机、通信域彻底损坏 | MTTR 拖垮大 EP 可用性，仅作最后手段 |
| 热备节点替换（Standby Swap） | 15–30 s | 每 8–16 机配 1 台预热备机 | 单卡 Xid 64/95 或单网卡硬件降速 | 备机须预加载权重至宿主内存/本地 NVMe，建新通信域 |
| 冗余副本接管转移（Replica Failover） | < 500 ms | 依赖高冗余度（每专家 ≥2 副本） | 瞬时只读热点卡剔除（学术/前沿方案） | 需逻辑专家全覆盖 ≥2 副本，HBM 翻倍，常规 R=EP 无法覆盖全部冷专家 |
| 对半裂变降级（EP=64 → EP=32） | 30–90 s | 0（复用健康子集） | 坏节点隔离后无同拓扑热备机 | 健康 4 节点可立即拉起 1 组 EP=32 保住 50% 容量（有热备则恢复 2×EP=32 满容量） |

实战中最务实的组合是「多 EP 组并发池 + 热备节点 + 对半降级预案」：核心线上池至少部署 2 个以上独立 EP 组（例如 2×EP=32 或 2×EP=64），单个 EP 组故障或慢节点摘除时，网关在 5 s 内把新请求切往健康 EP 组；同时运维编排器隔离故障节点，若池内有预热备机则在 30 s 内替换重建，若无备机则立即用剩余健康节点按 EP=32 规格拉起降级组，避免为了等一台坏机维修而让 56 张好卡整晚闲置。

## 第 5 章 · 公开实践与复合故障推演（3 项公开架构实践 + 1 组 64 卡复合故障推演）

前四章给出了可复算的物理与概率模型。本章先对照三项公开的业界架构与演进实践核验设计原则，再通过一组 64 卡复合故障示意推演串联路由倾斜、单网卡降速与弹性止血的全过程。

### 5.1 【公开实践】DeepSeek-V3/R1 推理系统：Prefill EP=32 与 Decode 大规模 EP 的分池冗余策略

DeepSeek-V3 技术报告第 3.4 节[[8]](https://arxiv.org/abs/2412.19437)与开源基础设施总览（`open-infra-index`）[[13]](https://github.com/deepseek-ai/open-infra-index)披露了 671B-A37B 在线推理的生产部署范式：

1. **PD 分离与异构 EP 规模**：Prefill 属计算受限区，最小单元为 4 机 32 卡（DP32-Attention + EP32-FFN）加 32 个冗余专家，每卡 9 槽（288 槽）[[8]](https://arxiv.org/abs/2412.19437)；Decode 属带宽与通信双敏感区，技术报告给出 40 机 320 卡（EP320 + 64 冗余专家，每卡 1 槽）方案，开源生产概览亦分享了 18 机 144 卡（EP144，每卡 2 槽，含 32 冗余专家）的实战配置[[13]](https://github.com/deepseek-ai/open-infra-index)。
2. **动态统计周期与双微批重叠**：在线每约 10 分钟汇总路由统计刷新冗余专家布局；Prefill 与 Decode 均执行两微批交替重叠，依托 DeepEP IBGDA 将跨机通信藏于计算背后[[10]](https://github.com/deepseek-ai/DeepEP)[[13]](https://github.com/deepseek-ai/open-infra-index)。这一架构成立的前提是 MLA 低 KV、M=4 节点限流、IBGDA 与 EPLB 四者齐备；缺任一环而盲目照搬超大 EP 拓扑，跨机通信与尾部倾斜会直接吞噬收益。

### 5.2 【公开实践】vLLM 与 SGLang 大规模 EP 部署架构：DP-Attention、DeepEP 与 EPLB 线上集成

- **vLLM 官方 EP 部署栈**[[14]](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)[[15]](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)：以 `--data-parallel-size` 与 `--enable-expert-parallel` 构建 DP-Attention + EP-FFN（总 EP = `TP × DP`）；`--all2all-backend` 可按池在 `deepep_low_latency`、`deepep_high_throughput` 与 `pplx` 间切换；`--enable-eplb` 与 `--eplb-config` 控制 `num_redundant_experts`、`window_size` 与 `step_interval`；`--enable-dbo` 开启双微批重叠。
- **SGLang 大规模 DeepSeek EP 栈**[[16]](https://docs.sglang.io/docs/advanced_features/expert_parallelism)：以 `--dp-size`、`--enable-dp-attention`、`--ep-size` 与 `--enable-deepep-moe` 组合部署，按角色设 `--deepep-mode normal` 或 `low_latency`，以 `--enable-two-batch-overlap` 启用 TBO，并内置 `--ep-num-redundant-experts`、`--enable-eplb` 与 `--eplb-rebalance-num-iterations`。
- **共有踩坑点**：① 各 DP Rank 活跃请求数不均会导致 All-to-All 前空卡等满卡，须启用跨 DP 均衡分发与 Dummy Token 填充对齐；② TBO 叠加 CUDA Graph 须为两微批预留双份并发激活缓冲防峰值 OOM。

### 5.3 【公开实践】从 GShard / Switch 到 Tutel / MegaBlocks：MoE 系统演进的三次范式迁移

1. **第一代静态容量时代（GShard 2020[[1]](https://arxiv.org/abs/2006.16668) / Switch 2021[[2]](https://arxiv.org/abs/2101.03961) / DeepSpeed-MoE 2022[[3]](https://arxiv.org/abs/2201.05596)）**：依赖固定容量因子 CF 丢词控延迟并提出分层 All-to-All；第 1.3 节算术证实在线推理绝不可借丢词换延迟。
2. **第二代自适应与无丢弃时代（Tutel 2022[[4]](https://arxiv.org/abs/2206.03382) / MegaBlocks 2022[[5]](https://arxiv.org/abs/2211.15841)）**：Tutel 支持动态切换并行度，MegaBlocks 以块稀疏 GEMM 取代填充与丢词，奠定无丢弃 MoE 基础。
3. **第三代硬件直发与动态冗余时代（DeepSeek-V3 / DeepEP / EPLB 2024–2026）**：面向 128/256 专家与 32–320 卡在线 EP，联合 M=4 节点限流、IBGDA 绕开 CPU 代理、EPLB 破除单专家热点下界及 TBO 掩盖剩余通信。

### 5.4 【示意推演】64 卡 DeepSeek-V3 FP8 复合故障：Zipf 热点爆发叠加单网卡 400G→100G 降速

下表为基于 `calc/28.py` 构建的 64×H100 80GB（8 机、EP=64、DeepSeek-V3 FP8 Decode 池、$`B_{\text{rank}} = 64`$、ITL P99 SLO ≤ 50 ms）四阶段复合故障示意推演：

| 演进阶段 | 拓扑与 EPLB 状态 | 路由倾斜 $`\rho_{\max}`$ | 单网卡有效速率 | ITL P50 / P99 | 50 ms SLO | 64 卡总吞吐 (tok/s) | 等效利用率 |
|---|---|---:|---:|---:|---|---:|---:|
| T1 稳态均衡 | EP=64 + EPLB R=64（5 槽/卡） | 1.00× | 400G (100%) | 20.95 / 24.09 ms | 达标 | 195,494.4 | 85.0% |
| T2 热点爆发 | EP=64，变更误暂停 EPLB，$`\alpha=1.05`$ | 8.66× | 400G (100%) | 60.75 / 80.19 ms | 违约 | 67,424.0 | 29.3% |
| T3 叠坏网卡 | 同上 + 节点 8 某卡 IB 退化 100G | 8.66× | 1/64 卡 100G | 218.24 / 316.45 ms | 严重违约 | 18,764.8 | 8.2% |
| T4 应急止血 | 隔离节点 8 + 备机拉起 2×EP=32 (R=32) | 1.01× | 400G (100%) | 25.74 / 30.37 ms | 恢复达标 | 159,104.0 | 69.2% |

推演复盘要点：

- **T1 → T2（沉默的倾斜失控）**：发布漏传 `--enable-eplb`（或后台协程静默停摆）在混合低峰期不易暴露；早高峰编程大客户涌入把 Zipf 倾斜推至 $`\alpha = 1.05`$，静止布局使最热卡负载升至 8.66×，TBO 窗口击穿，ITL P99 升至 80.19 ms，64 卡总吞吐跌 65.5%（195,494 → 67,424 tok/s）。仅看 GPU 温度或轮询 SM 占比难以区分倾斜与并发突增。
- **T2 → T3（灰故障的乘法放大）**：10 分钟后节点 8 单块光模块误码降速，1/64 IB 网卡从 400G 跌至 100G，倾斜与 1/4 带宽瓶颈叠加触发乘法恶化：P99 ITL 冲至 316.45 ms（违约 6.3×），整组吞吐跌至 18,764.8 tok/s，集群等效利用率仅 8.2%，相当于 58 张以上 H100 空等。
- **T3 → T4（先止血再查因）**：按第 4.2 节 PromQL 迅速锁定「$`\rho_{\max} = 8.66\times`$」与「节点 8 单卡 100G 降速」两处根因后，立即摘流隔离节点 8 并启用预热备机重建两组独立 EP=32 池（各配 EPLB $`R=32`$、9 槽/卡）。新池上线后 $`\rho_{\max}`$ 回落至 1.01×，ITL P99 压回 30.37 ms，总吞吐恢复至 159,104.0 tok/s（81.4% 峰值能力），再线下更换光模块并修复模板。

## 第 6 章 · 值班 Runbook 检查清单

- [ ] **1. 上线前核验 HBM 容量预算与 EP 下界**：按模型 `config.json` 核算单专家全层权重与总路由专家体量（DeepSeek-V3 FP8 为 2.379 GiB/专家、总计 609.00 GiB），确认单卡权重 + 复制非路由权重 + 冗余槽（+2.38 GiB/槽）后仍有至少 25% 净显存留给 MLA/GQA KV Cache；严禁把 EP=8 直接套到 H100 80GB 上跑 DeepSeek-V3 FP8。
- [ ] **2. 核查物理拓扑亲和与 M=4 节点限流对齐**：确认调度器按同机 8 卡、同 Leaf/Rail 优先编排 EP 组；启用节点限流路由（如 DeepSeek-V3 $`M=4`$）时，校验逻辑专家组边界与物理宿主机一一对齐，避免机内 NVLink 扇出退化为跨机 IB 流量。
- [ ] **3. 核验 IBGDA / `nvidia-peermem` 与 PCIe ACS 硬件基线**：上线前在全部节点执行 `lsmod | grep nvidia_peermem`、`ibstat`（全端口 `Active Speed: 400G`）与 `lspci -vvv` 确认 ACS 已关；Decode 池核查 `NVSHMEM_IB_ENABLE_IBGDA=1` 与引擎 `--all2all-backend=deepep_low_latency`（或 SGLang `--deepep-mode low_latency`）生效，未静默回落 CPU 代理。
- [ ] **4. 严禁在线推理开启固定容量因子（CF）丢词**：核对启动参数确保采用无丢弃（Dropless）动态 Grouped GEMM，禁止为压低尾延迟而在推理期打开 `capacity_factor < inf` 截断超额 Token，防静默语义掉点。
- [ ] **5. 按 EP 整数倍配置 EPLB 冗余槽并避免过复制**：EP=32 推荐配 $`R=32`$（288 物理槽、9 槽/卡），EP=64 推荐配 $`R=64`$（320 物理槽、5 槽/卡）；禁止在已实现 $`\rho_{\max} \le 1.05`$ 时盲目加到第 2 个冗余槽（防 EP=32 下 $`R=64`$ 额外扣 4.76 GiB KV 且拉高 ITL 3.5%）。
- [ ] **6. 配置 EPLB 重排周期、迟滞阈值与后台限速**：将重排周期设在 180–300 s 谷底区间（禁止低于 60 s 防高频震荡），配置迟滞触发门槛（预计 $`\rho_{\max}`$ 降幅 ≥ 15% 才迁移）、单轮换槽上限（≤ 16 槽）、逐层异步切表以及后台 RDMA 限速（≤ 8 GB/s），把切表单步 ITL 尖刺控在 20 ms 内。
- [ ] **7. 标定双微批重叠（TBO）触发下限与并发显存**：确认 TBO 仅在单卡活跃批 $`B_{\text{rank}} \ge 16\text{–}32`$ 时开启，并按 2× 微批激活缓冲预留显存；压测核验开启 TBO 后均衡态 ITL 降幅达到 20%–35%，且在热点倾斜压测中不出现激活 OOM。
- [ ] **8. 补齐 DP-Attention 批均衡与跨 DP 路由校准**：核查前端负载分发器把长短请求均匀打散到各 DP Rank，避免单 DP Rank 空批或超批导致 All-to-All 栅栏空等；检查推理引擎的跨 DP 同步填充开关处于开启状态。
- [ ] **9. 接入四维 EP 专属 PromQL 监控与双级告警**：部署第 4.2 节 PromQL 监控组级 $`\rho_{\max}`$（> 2.5 预警、> 4.0 严重告警）、All-to-All 栅栏等待占比、单 Rank 耗时相对中位数偏移（> 1.5× 持续 60 s 触发慢卡告警）以及 IB 端口降速 / PFC 暂停帧 / NVLink CRC 错误计数器。
- [ ] **10. 校准 NCCL / DeepEP 通信超时，禁设半小时盲等**：在线推理统一设置 `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`、`TORCH_NCCL_ENABLE_MONITORING=1` 与 60–120 s 服务期看门狗超时（与冷启动权重加载期分离），确保单卡死锁能在 2 分钟内快速失败并交由编排层重建，而非整组僵尸化。
- [ ] **11. 执行 5 分钟慢卡与倾斜二分定界流程**：P99 ITL 突增时按顺序核对：① 看 $`\rho_{\max}`$ 是否突跳及 EPLB 后台协程是否存活（若停摆立刻恢复并触发紧急重排）；② 看单 Rank 耗时偏移是否锁定在固定物理节点；③ 查目标节点 `ibstat` 链路速率、交换机 PFC/ECN 计数与 `nvidia-smi nvlink -e` 错误，区分跨机 IB 降速与机内 NVLink 退化。
- [ ] **12. 保持多 EP 组互备与 120 s 降级裂变预案**：核心业务至少维持 2 个独立 EP 组且预备热备节点；确认任意物理节点出现硬件降速或反复 Xid 时，120 s 内完成网关摘流、故障节点驱逐，并以热备替换重建或临时对半裂变（如 EP=64 降级为健康节点 EP=32）恢复 50 ms P99 SLO，严禁带病硬扛。

## 延伸阅读

- [AI-03｜算力池化与调度｜拓扑感知调度与网络亲和编排：NVLink/NVSwitch、Fat-Tree/Rail-Optimized 与碎片规避](./03-topology-aware-placement.md)：机内 NVLink 与跨机 Rail-Optimized IB 网络拓扑约束。
- [AI-05｜大规模训练运维｜万卡训练的容错架构与高频故障治理：从 MTBF 物理极限到弹性扩缩容](./05-distributed-training-fault-tolerance.md)：大规模同步 GPU 组的 MTBF 串联模型与硬件故障率口径。
- [AI-06｜大规模训练运维｜慢节点（Straggler）定界与静默数据损坏（SDC）防治：集合通信尾延迟与在线校验](./06-stragglers-silent-corruption.md)：集合通信同步栅栏下的慢卡二分定位方法。
- [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：Roofline 带宽算力拐点与 KV 显存时间面积算术。
- [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)：Prefill EP=32 与 Decode 大规模 EP 分池解耦的基础。
- [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)：前缀亲和路由与热点流量聚集效应。
- [AI-15｜模型网关与治理｜量化、推理引擎升级与线上质量漂移：FP8/INT4 数值退化、非确定性复现与发布评测校验](./15-quantization-drift-eval-gates.md)：FP8 块缩放精度与跨精度组合校验口径。
- [AI-23｜在线推理集群｜投机解码线上化：草稿模型与 MTP/EAGLE 路线、接受率量化与发布校验](./23-speculative-decoding-sre.md)：稀疏 MoE 与原生 MTP 投机解码的批大小协同亲和性。
- [AI-24｜运维与治理｜LLM 基础设施可观测性：推理指标、GPU 遥测与分布式链路追踪](./24-llm-infra-observability.md)：推理集群 Prometheus 采集与 15 s 粒度 GPU/网络指标对齐。
- [AI-27｜运维与治理｜AI 基础设施默认配置陷阱手册：GPU 切分、Kueue 队列、RDMA/NCCL 与可观测防错](./27-llm-infra-defaults-pitfalls.md)：PCIe ACS、`nvidia-peermem`、`NCCL_IB_HCA` 与 Xid 分级响应基线。

## 参考文献

[1] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat et al. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. ICLR 2021, arXiv:2006.16668 (2020) [https://arxiv.org/abs/2006.16668](https://arxiv.org/abs/2006.16668)

[2] William Fedus, Barret Zoph, Noam Shazeer. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. JMLR 2022, arXiv:2101.03961 (2021) [https://arxiv.org/abs/2101.03961](https://arxiv.org/abs/2101.03961)

[3] Samyam Rajbhandari, Conglong Li, Zhewei Yao, Minjia Zhang, Reza Yazdani Aminabadi et al. DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale. ICML 2022, arXiv:2201.05596 (2022) [https://arxiv.org/abs/2201.05596](https://arxiv.org/abs/2201.05596)

[4] Changho Hwang, Wei Cui, Yifan Xiong, Ziyue Yang, Ze Liu et al. Tutel: Adaptive Mixture-of-Experts at Scale. MLSys 2023, arXiv:2206.03382 (2022) [https://arxiv.org/abs/2206.03382](https://arxiv.org/abs/2206.03382)

[5] Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia. MegaBlocks: Efficient Sparse Training with Mixture-of-Experts. MLSys 2023, arXiv:2211.15841 (2022) [https://arxiv.org/abs/2211.15841](https://arxiv.org/abs/2211.15841)

[6] Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary et al. Mixtral of Experts. arXiv:2401.04088 (2024) [https://arxiv.org/abs/2401.04088](https://arxiv.org/abs/2401.04088)

[7] DeepSeek-AI. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. arXiv:2405.04434 (2024) [https://arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)

[8] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv:2412.19437 (2024) [https://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

[9] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388 (2025) [https://arxiv.org/abs/2505.09388](https://arxiv.org/abs/2505.09388)

[10] DeepSeek-AI. DeepEP: An Efficient Expert-Parallel Communication Library. GitHub (2025) [https://github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)

[11] DeepSeek-AI. EPLB: Expert Parallelism Load Balancer. GitHub (2025) [https://github.com/deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB)

[12] DeepSeek-AI. DualPipe: Bidirectional Pipeline Parallelism Algorithm. GitHub (2025) [https://github.com/deepseek-ai/DualPipe](https://github.com/deepseek-ai/DualPipe)

[13] DeepSeek-AI. DeepSeek-V3/R1 Inference System Overview. GitHub Open Infra Index (2025) [https://github.com/deepseek-ai/open-infra-index](https://github.com/deepseek-ai/open-infra-index)

[14] vLLM Authors. Expert Parallel Deployment — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)

[15] vLLM Authors. Parallelism and Scaling — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/serving/parallelism_scaling/](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)

[16] SGLang Authors. DeepSeek Usage & Large-Scale EP Deployment — SGLang Documentation (2026) [https://docs.sglang.io/docs/advanced_features/expert_parallelism](https://docs.sglang.io/docs/advanced_features/expert_parallelism)

[17] NVIDIA Corporation. NCCL Documentation: Collective Operations & Environment Variables (2026) [https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

[18] NVIDIA Corporation. NVSHMEM Documentation: GPU-Initiated Communication & IBGDA (2026) [https://docs.nvidia.com/nvshmem/api/using.html](https://docs.nvidia.com/nvshmem/api/using.html)

---

上一篇：[AI-27｜运维与治理｜AI 基础设施默认配置陷阱手册：GPU 切分、Kueue 队列、RDMA/NCCL 与可观测防错](./27-llm-infra-defaults-pitfalls.md) · [目录](./README.md) · 相关篇：[AI-23｜在线推理集群｜投机解码线上化](./23-speculative-decoding-sre.md)
