# AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜

> **一句话**：KV Cache 前缀复用把推理状态从单卡瞬时显存改造成横跨 GPU HBM、主机 DRAM、本地 NVMe 与分布式池的四层存储-路由系统；无状态负载均衡会把集群有效缓存打碎回单副本容量，低速链路或稀疏 MoE 下的远端拉取反而慢于直接重算 Prefill，而缺乏负载上界的纯前缀哈希会让单条热前缀击穿单个副本的排队上限。
>
> 🎯 **这篇文档解决什么问题**：线上推理集群开启前缀缓存后常出现四个反直觉现象。单机压测命中率超 90%，扩到 16 副本后滑落到 6%–52%，Prefill 算力几乎没省；系统提示词只多插了一个精确到秒的时间戳，原本 42.3 ms 的 8K 复用立刻退回 670.0 ms 重算；接上跨机 KV 缓存池后，长上下文 TTFT 反而慢于关闭卸载；切到一致性前缀哈希后全局命中率达 95.2%、集群平均利用率不到一半，TTFT P99 却爬升到 83.9 秒。
>
> 使用方式：第 1 章拆解单节点 RadixAttention 与链式哈希块及 1-Token 失效边界；第 2 章算清 16 副本下轮询与前缀感知路由的容量扩张与控制面路径；第 3 章推导多级卸载的带宽-算力盈亏线；第 4 章仿真 40% 热键倾斜下的纯哈希队爆、有界负载与 EPP 滞后羊群效应；第 5 章复核三起开源静默缺陷与一组热键推演。值班排障可直接翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **单节点前缀复用用极小显存换取高倍 Prefill 削减，但对头部 1-Token 变动零容忍**：SGLang RadixAttention[[1]](https://arxiv.org/abs/2312.07104)与 vLLM Automatic Prefix Caching（APC）[[2]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)借因果注意力跳过重复前缀计算。在 4×H100 SXM（TP=4、有效算力 1,978 TFLOPS、有效 HBM3 带宽 9,380 GB/s）跑 Llama 3.1 70B BF16（320 KiB/tok、净余 KV 池 140.58 GiB）时，8,192 Token 共享前缀仅占 2.50 GiB（池容 1.78%），即可将 8,704 Token 请求的 Prefill 从 671.1 ms 压至 42.3 ms（提速 15.88 倍），10 轮对话总 Prefill 从 2,733.6 ms 压至 377.0 ms（节省 86.21%）；但在位置 16 插入 1 个动态 Token，可复用前缀即跌至 16 Token（0.20%），耗时回弹至 670.0 ms。
- **无状态负载均衡把多副本缓存压回单机容量，前缀感知路由将其线性放大 N 倍**：每副本留 70% KV 预算（98.41 GiB）可存 39 个 8K 前缀。扩至 $`N=16`$ 副本时，轮询或最少连接让每台机器重复缓存同一批热点，集群唯一容量仍困在 39 个，均匀工作集（$`K=624`$）命中率跌至 $`1/N = 6.25\%`$，10 轮对话紧邻轮次命中亦仅 6.25%；切换前缀感知路由（Preble[[12]](https://arxiv.org/abs/2407.00023)或 Kubernetes GAIE / llm-d Router[[14]](https://gateway-api-inference-extension.sigs.k8s.io/)[[15]](https://github.com/llm-d/llm-d-router)）后唯一容量扩至 624 个，Zipf($`\alpha=1.0`$, $`K=2{,}000`$) 命中率从 52.01% 升至 85.76%（64 副本达 100.00%），每千请求 Prefill 耗卡由 1,376.2 GPU·s 降至 527.1 GPU·s（省 61.7%）。
- **多级 KV 卸载存在刚性带宽盈亏线，低于阈值时远端拉取慢于重算**：对 Llama 3.1 70B BF16（TP=4），4K / 32K / 128K 前缀的盈亏带宽为 4.42 / 3.52 / 2.07 GB/s（FP8 KV 减半至 2.21 / 1.76 / 1.04 GB/s），而 16B 激活参数的 FP8 MoE（3,958 TFLOPS）在 4K 处盈亏线高达 29.91 GB/s。L2 PCIe Gen5 DRAM（128 GB/s，4K 拉取 11.0 ms）与 L3 无拥塞 400GbE RDMA（40 GB/s，4K 拉取 35.1 ms）大幅跑赢 303.3 ms 重算，但 25GbE TCP（2.5 GB/s）在 88.1K 内慢于重算，100GbE 出现 8 路并发争抢（单流 1.25 GB/s）时在 128K 内全线落败。
- **纯前缀哈希抵御不了热键倾斜，有界负载与实时复合评分缺一不可**：Mirrokni 等人指出无上界一致性哈希会产生 $`\Theta(\log n / \log\log n)`$ 倾斜[[13]](https://arxiv.org/abs/1608.01350)。在 16 副本、32 req/s、单热前缀占 40% 流量仿真中，纯哈希命中率虽达 95.2%，却把 43.9% 流量灌入单副本（利用率 100.0%），将 TTFT P99 推到 83,866 ms（83.9 s）、Goodput 跌至 56.1%；有界负载（$`c=1.25\text{–}2.00`$）将热前缀自动溢出到多副本，P99 压回 1,824–2,065 ms、Goodput 恢复 98.7%–99.3%；实时 EPP 复合评分可压至 1,144 ms（Goodput 100.0%），但 1.5 s 遥测滞后会引发羊群效应，把 P99 拉回 5,835 ms。
- **前缀缓存与卸载层的线上缺陷高度隐蔽，多数返回 HTTP 200 却静默出错**：2026 年公开的 vLLM PR #51899/#59335[[18]](https://github.com/vllm-project/vllm/pull/51899)[[19]](https://github.com/vllm-project/vllm/pull/59335)暴露 `extra_keys` 未加源标签碰撞与同名 LoRA 重载污染，SGLang PR #24198[[20]](https://github.com/sgl-project/sglang/pull/24198)记录 RadixCache 切分路径漏传 FP8 缩放因子致次次请求静默乱码，LMCache Issue #7340[[21]](https://github.com/LMCache/LMCache/issues/7340)记录 L1 主机内存近满时 L2 加载静默退化重算并丢弃写入分块。

本篇沿全书四个核心维度衔接 [AI-09](./09-inference-queueing-kv-memory.md) 与 [AI-10](./10-prefill-decode-disaggregation.md)：在「时延与显存」维度建立从单卡 HBM 到分布式 KV 池的容量、带宽与 TTFT 边界；在「算力与拓扑」维度把单副本缓存池拼成集群协同池，并分析 PCIe/RDMA 争抢约束（机内互联见 [SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)，无损 RDMA 见 [NET-19](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)）；在「正确性与韧性」维度拆解哈希碰撞、FP8 缩放漏传、暂存失压与热键队爆四类失效；在「效能与经济性」维度量化 Prefill GPU·s 节省与卸载回本线。底层 Redis 与分布式 KV 引擎内部见 [DATA-14](https://zyaochen.github.io/sre-data/14-redis-cache-anomalies/) 与 [DATA-20](https://zyaochen.github.io/sre-data/20-vector-db-kv-store/)，语义缓存见 [AI-16](./16-semantic-cache-structured-output.md)，链路埋点见 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)。

![前缀复用把 KV 从单卡瞬时状态变成四层分级路由系统](assets/11-kv-cache-prefix-routing/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 单节点 Prefix Caching | 哪些负载能省 80%+ Prefill，为何 1 个变动字就全废 | RadixAttention 基数树、vLLM 链式哈希块、因果前缀约束 | `calc/11.py`、`vllm:prefix_cache_hits` |
| 第 2 章 · 集群前缀感知路由 | 为何扩容后命中率滑坡，网关怎样在不读显存时定位前缀 | 1/N 碎裂算术、近似滚动哈希、ZMQ KVEvents 精确索引 | GAIE `InferencePool`、llm-d Router EPP |
| 第 3 章 · 多级卸载与带宽拐点 | 什么时候从主机内存、NVMe 或远端池拉 KV 慢于重算 | 四层分级缓存、$`\text{BW}_{\min}(S)`$ 盈亏线、CacheGen 压缩 | `calc/11.py`、HiCache、LMCache、Mooncake |
| 第 4 章 · 热键倾斜与路由治理 | 为何 95% 命中仍 P99 超时，有界负载 $`c`$ 怎么定 | 有界负载一致性哈希、EPP 复合评分、滞后羊群效应 | `calc/11.py` 仿真器、副本 Gini 监控 |
| 第 5 章 · 典型故障与公开事故 | 线上前缀缓存怎样在不报错的情况下污染输出或丢命中 | 键命名碰撞、FP8 缩放漏传、L1 暂存失压、热键打爆 | GitHub 缺陷审计、双请求回归门禁 |
| 第 6 章 · Runbook | 值班遇到命中率下滑、卸载拖慢或单副本队爆如何排查 | 12 条量化核查项、PromQL 口径与止损阈值 | PromQL、参数审计、盈亏校准 |

## 第 1 章 · 单节点 Prefix Caching：基数树、链式哈希与 1-Token 失效边界

在线 LLM 推理里，Prefill 阶段的大多数算力都在重复计算相同文本。系统提示词、多轮对话历史、RAG 共享文档与多步 Agent 轨迹使相邻请求共享 70%–95% 的完全一致前缀。因自回归 Transformer 采用因果注意力掩码，第 $`i`$ 个 Token 的 Key/Value 张量只依赖位置 $`1 \dots i`$，不受后续 Token 影响。将已算前缀 KV 保留在显存供后续请求直接引用，引擎即可跳过共享段计算，只对新增后缀执行前向传播。

### 1.1 四类高前缀重复负载与单节点收益算术

生产集群的前缀重叠主要来自四类流量：平台统一系统指令与 JSON/工具定义（常为 2K–16K Token）；逐轮累加历史上下文的多轮对话；高并发检索同一文档快照的 RAG 问答；以及在同一任务根上下文上展开多步工具调用或树状采样的 Agent 轨迹[[1]](https://arxiv.org/abs/2312.07104)。

延续 [AI-09](./09-inference-queueing-kv-memory.md) 基准，核对 Meta Llama 3.1 70B Instruct `config.json`[[17]](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)与 NVIDIA H100 SXM 80GB 规格[[16]](https://www.nvidia.com/en-us/data-center/h100/)：模型精确参数量 $`N = 70{,}553{,}706{,}496`$（70.55B，BF16 权重 131.42 GiB），$`L=80`$、$`H=8{,}192`$、$`n_{\text{kv}}=8`$、$`d_h=128`$，单 Token BF16 KV 占 $`m_{\text{kv}} = 320\text{ KiB}`$（327,680 B）；4×H100 SXM（TP=4、按 80.0 GiB 预算基数与 0.90 利用率及每卡 4.00 GiB 预留）净余 KV 池 140.58 GiB（460,663 个 BF16 Token），有效 BF16 算力 $`C_{\text{eff}} = 1{,}978.0\text{ TFLOPS}`$（50% MFU），有效聚合 HBM3 带宽 9,380 GB/s（70% 有效率）。

总长 $`S`$ 的请求命中长度为 $`P`$ 的缓存前缀、仅余 $`U = S - P`$ 个未缓存后缀时，后缀仍需与全长前缀做因果注意力计算，精确浮点量与耗时为：

$$\text{FLOPs}_{\text{suffix}}(S, P) = 2 N (S - P) + 2 L H (S^2 - P^2), \qquad T_{\text{pf}}(S, P) = \frac{\text{FLOPs}_{\text{suffix}}(S, P)}{C_{\text{eff}}}$$

运行 `python3 calc/11.py` 核算两组典型负载：

- **10 轮多轮对话（2,048 Token 系统提示 + 每轮新增 300 Token）**：无缓存时 10 轮累计计算 36,980 Token，总 Prefill 耗时 2,733.6 ms（单轮均值 273.4 ms）；开启前缀复用后仅算 5,048 Token，跳过 31,932 Token（86.35%），总耗时压降至 377.0 ms（单轮均值 37.7 ms），计算耗时减少 86.21%，提速 7.25 倍。
- **共享 8K RAG / Agent 前缀（8,192 共享前缀 + 512 提问 = 8,704 Token，连续 100 请求）**：8,192 Token 的 BF16 KV 仅占 2.50 GiB，不到 140.58 GiB 净余池的 1.78%。100 请求无缓存需算 870,400 Token，命中后仅算 59,392 Token（跳过 93.18%）；单请求 Prefill 从冷未命中的 671.1 ms 缩减至命中时的 42.3 ms，提速 15.88 倍。

### 1.2 两条技术路线：SGLang RadixAttention 与 vLLM APC

单节点引擎索引与淘汰前缀块形成了两条主流路线：压缩前缀树与链式哈希块表。

路线一为 SGLang RadixAttention（压缩前缀树）。Zheng 等人在 NeurIPS 2024 提出 SGLang[[1]](https://arxiv.org/abs/2312.07104)，请求结束后不立即释放 KV 显存，而在主机侧维护一棵基数树（Radix Tree），每条边记录连续 Token 序列与非连续分页显存（单 Token 页粒度）的映射。新请求沿根节点做最长前缀匹配；若在某边中途分叉，该边原地分裂为公共父边与两条子边，实现任意变长前缀复用。显存吃紧时按 LRU 逐叶裁剪，优先保全被多路分支共享的高频根节点。配合结构化输出压缩有限状态机，SGLang 论文在 Agent 控制、多轮对话、RAG 与 few-shot 基准上测得最高 6.4 倍吞吐提升[[1]](https://arxiv.org/abs/2312.07104)。

路线二为 vLLM Automatic Prefix Caching（链式哈希块表）。vLLM 直接在 PagedAttention 固定物理块（历史默认 16 Token/块，2026 年 11 月起上游默认调为 64 Token/块，部分后端仍偏好 16；Llama 3.1 70B BF16 跨 TP=4 时 16/64 Token 块分别占 5.0/20.0 MiB）上挂载全局哈希表，仅缓存满块，尾块不入表[[2]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)[[3]](https://docs.vllm.ai/en/stable/design/prefix_caching/)。第 $`i`$ 块键由前驱块哈希、本块 Token 与额外元数据链式生成：

$$h_i = \text{Hash}\!\left(h_{i-1},\ \text{tokens}[B_i],\ \text{extra\_keys}(B_i)\right)$$

其中 `extra_keys` 包含 LoRA 标识、多模态对象哈希、Embedding 摘要及隔离盐 `cache_salt`[[3]](https://docs.vllm.ai/en/stable/design/prefix_caching/)。命中块通过引用计数加 1 并移出空闲队列保护，请求结束后引用归零的块排入空闲队列尾部，待缺块时从队头按 LRU 驱逐复写[[3]](https://docs.vllm.ai/en/stable/design/prefix_caching/)。为消除 Python 内置 `hash()` 碰撞风险，vLLM 自 v0.11 起将 `--prefix-caching-hash-algo` 默认设为 `sha256`（基于 `pickle`），并提供基于 `cbor2` 的 `sha256_cbor` 实现跨版本跨实例确定性哈希[[3]](https://docs.vllm.ai/en/stable/design/prefix_caching/)。

![基数树按变长前缀分裂，链式哈希按固定满块复用](assets/11-kv-cache-prefix-routing/fig-02.svg)

两者权衡清晰：RadixAttention 零块对齐浪费，并通过 HiRadixTree 延展至 L1/L2/L3 分级缓存[[5]](https://docs.sglang.io/docs/advanced_features/hicache_design)；vLLM APC 凭借 $`O(1)`$ 块哈希表天然对接 LMCache、Mooncake 等外部键值存储[[3]](https://docs.vllm.ai/en/stable/design/prefix_caching/)[[10]](https://docs.lmcache.ai/)。

### 1.3 前缀复用的物理边界与 1-Token 缓存杀手

因果注意力决定了前缀缓存的刚性约束：位置 $`p`$ 的任意 1 个 Token 改变，位置 $`p`$ 及之后的全部 KV 块都因上下文变化而作废。vLLM 文档明确说明 APC 仅复用起始最长连续满块，单 Token 差异即迫使该块及之后全部块重算[[2]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)。

线上最常见的回退来自应用层在系统提示头部拼入秒级时间戳、`request_id` 或乱序 JSON 工具列表。`python3 calc/11.py` 算例显示：对 8,192 共享前缀加 512 提问（共 8,704 Token），只要在位置 16 插入 1 个变动 Token（16 Token/块），可复用长度即由 8,192 Token 跌至 16 Token（0.20%），单次 Prefill 从 42.3 ms 倒退 15.85 倍至 670.0 ms。提示词拼装应遵循「静态在前、动态在尾」，将系统指令、稳定排序的工具定义与静态文档置顶，时间戳（截断到分钟或小时）与用户变量放末尾。

![8K 共享前缀让 Prefill 提速 15.9 倍，1 个变动 Token 即打回原形](assets/11-kv-cache-prefix-routing/fig-03.svg)

此外还有三类常被忽视的边界：

- **混合 Mamba 架构的状态网格约束**：含线性注意力或 Mamba 层的模型只在状态网格边界保存递归状态；若共享前缀结束于网格块内部，默认无法复用，需评估 `--enable-mamba-shared-prefix-checkpoint` 在分叉点补存状态[[2]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)。
- **仅加速 Prefill 不加速 Decode**：前缀缓存只削减首字计算耗时，无法降低逐字生成阶段的 HBM 带宽读取和 ITL[[2]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)；长思维链服务的并发天花板仍由 [AI-09](./09-inference-queueing-kv-memory.md) 的二次显存面积主导。
- **精确 Token 复用与语义缓存的分工**：KV Prefix Caching 要求 Token ID 逐位一致且数学等价；措辞不同但语义相近的问答复用属于应用层语义缓存，见 [AI-16](./16-semantic-cache-structured-output.md)。

## 第 2 章 · 从单机到集群：为什么轮询打碎命中率，以及 Prefix-Aware 路由架构

单卡压测达标后扩到多副本集群，普通四层/七层负载均衡会立刻吞噬大部分收益。传统微服务假设副本无状态，而开启前缀缓存的每个推理副本都是持有上百 GiB 热状态的内存缓存节点。

### 2.1 算例 1：16 副本下无状态轮询 vs 前缀感知路由的容量坍缩

设集群含 $`N = 16`$ 个 4×H100（TP=4）Llama 3.1 70B BF16 副本，单副本净余 KV 池 140.58 GiB。保留 30% 余量给在途 Decode 生长后，每副本 70% 预算（98.41 GiB）最多驻留：

$$C_{\text{rep}} = \left\lfloor \frac{98.41\text{ GiB}}{2.50\text{ GiB}} \right\rfloor = 39\text{ 个 8K 前缀}$$

使用无状态轮询或最少连接时，全部副本收到统计同分布的流量，于是 16 台机器各自缓存相同的 Top-39 热点——消耗 1,574.5 GiB 集群 HBM，换来的有效唯一容量依然只有 39 个前缀（16 倍重复浪费）；而只落在单台副本上的会话历史或中尾文档，下一轮撞回原副本的概率仅为 $`1/N = 1/16 = 6.25\%`$。改用前缀感知路由后，集群唯一容量线性扩张 16 倍至 $`16 \times 39 = 624`$ 个 8K 前缀。`python3 calc/11.py` 给出 $`N=16`$ 副本三类负载对照：

| 工作负载（$`N=16`$ 副本，4×H100 TP=4） | 路由策略 | 前缀命中率 | 单请求平均 Prefill (ms) | 每千请求耗卡 (GPU·s) | Prefill 算力节省 |
|---|---|---:|---:|---:|---:|
| 均匀工作集 $`K=624`$ 个 8K+512 | 无状态轮询 | 6.25% | 631.8 | 2,527.3 | 基准 |
| 均匀工作集 $`K=624`$ 个 8K+512 | 前缀感知路由 | 100.00% | 42.3 | 169.0 | 93.3% |
| Zipf($`\alpha=1.0`$) $`K=2{,}000`$ 个 8K+512 | 无状态轮询 | 52.01% | 344.1 | 1,376.2 | 基准 |
| Zipf($`\alpha=1.0`$) $`K=2{,}000`$ 个 8K+512 | 前缀感知路由 | 85.76% | 131.8 | 527.1 | 61.7% |
| 10 轮对话（512 系统 + 512/轮，33,280 tok） | 无状态轮询 | 29.43%（历史 20.29%） | — | — | 基准（紧邻轮命中 6.25%） |
| 10 轮对话（512 系统 + 512/轮，33,280 tok） | 前缀感知路由 | 84.62%（历史 100.00%） | — | — | 消除全部历史重算 |

进一步扫描副本数 $`N = 1 \dots 64`$：轮询模式下扩容完全不增加有效缓存容量，Zipf 命中率锁死在 52.01%，均匀工作集则按 $`1/N`$ 逐级跌到 1.56%；而前缀感知路由随扩容把 2,000 个工作集前缀完整装入集群 HBM，64 副本时命中率达到 100.00%：

| 副本数 $`N`$ | 均匀工作集轮询 ($`1/N`$) | Zipf($`\alpha=1.0`$) 轮询 | Zipf($`\alpha=1.0`$) 前缀路由 | 集群唯一容量（8K 前缀数） |
|---:|---:|---:|---:|---:|
| 1 | 100.00% | 52.01% | 52.01% | 39 |
| 2 | 50.00% | 52.01% | 60.41% | 78 |
| 4 | 25.00% | 52.01% | 68.84% | 156 |
| 8 | 12.50% | 52.01% | 77.30% | 312 |
| 16 | 6.25% | 52.01% | 85.76% | 624 |
| 32 | 3.12% | 52.01% | 94.24% | 1,248 |
| 64 | 1.56% | 52.01% | 100.00% | 2,000 |

![扩到 64 副本时，轮询命中跌至 1.56% 而前缀路由升至 100%](assets/11-kv-cache-prefix-routing/fig-04.svg)

### 2.2 集群前缀感知路由的两条控制面架构

社区已在 Kubernetes Gateway API Inference Extension（GAIE）与 `llm-d` Router 上收敛出标准架构[[14]](https://gateway-api-inference-extension.sigs.k8s.io/)[[15]](https://github.com/llm-d/llm-d-router)。Kubernetes SIG Network 维护的 GAIE 定义了 `InferencePool` API 与基于 Envoy `ext_proc` 的 Endpoint Picker Protocol，完整的生产级 Endpoint Picker（EPP）以及 `InferenceObjective`、`InferenceModelRewrite` 已并入 `llm-d/llm-d-router` 仓库[[14]](https://gateway-api-inference-extension.sigs.k8s.io/)[[15]](https://github.com/llm-d/llm-d-router)。学术界提出的 Preble 同样采用「全局请求级前缀树 + 单机迭代级调度」分层结构，通过 E2（Exploitation + Exploration）算法协同优化最长前缀复用与负载均摊[[12]](https://arxiv.org/abs/2407.00023)。

路由器获知各副本前缀分布有两条路径：

1. **近似滚动哈希（Approximate Prefix Routing）**：无需连接推理引擎事件流或挂载 Tokenizer，收到请求体后按固定字符-Token 估算比例切分块（如 `llm-d` 默认 64 Token 块），逐块计算滚动哈希并在路由器本地维护「块哈希 → 最近派发 Pod」的 LRU 索引。优点是零侵入、亚毫秒路由；缺点是存在驱逐漂移（不知道后端何时 LRU 淘汰了块）、字符块与真实 Token 块错位以及多路由实例状态分裂。
2. **精确事件索引（Precise KVEvents Indexer）**：推理引擎（vLLM/SGLang）在写入（`BlockStored`）与驱逐物理块时经 ZeroMQ 推送轻量 `KVEvents`[[15]](https://github.com/llm-d/llm-d-router)[[18]](https://github.com/vllm-project/vllm/pull/51899)，路由器侧索引器结合真实 Token ID 维护全局精确块位置（含 L1/L2/L3 分层标记），消除「幽灵命中」，代价是增加 ZMQ 订阅拓扑与事件传播延迟治理复杂度。

![近似哈希零依赖低延迟，精确事件索引消除驱逐漂移](assets/11-kv-cache-prefix-routing/fig-05.svg)

实战演进建议按规模分级：8 副本以内优先启用近似滚动哈希或确定性一致性前缀哈希快速收割红利；扩至 16 副本以上、网关多活且混跑 32K–128K 高驱逐负载时，升级为 ZMQ `KVEvents` 精确索引。

### 2.3 多活网关同步与滚动发布期的缓存抖动

高可用网关通常部署 3–6 个 EPP 实例。若近似模式各实例独立维护本地 LRU，相邻两轮请求经不同 EPP 进入会相互失忆；轻量解法是以确定性前缀一致性哈希定出相同首选序列，再叠加实时队列深度决定溢出；精确模式则让各 EPP 共同消费 `KVEvents` 或查询共享内存索引。扩缩容与发布时，普通取模哈希在 16→17 扩容瞬间会令约 94% 前缀失效，采用虚拟节点一致性哈希环可把迁移压低至 $`1/N`$（6.25%），配合 ≤ 15% 滚动发布批次与预热探针，可将冷启动抖动锁在可控区间（冷启动本身见 [AI-12](./12-model-weight-distribution-scaling.md)）。

## 第 3 章 · 多级 KV 卸载的带宽-算力盈亏算术：什么时候拉取不如重算

即便前缀路由把集群 HBM 拼成逻辑池，单机 640 GB HBM 面对百万级长上下文工作集仍捉襟见肘，而同机 1–2 TiB 主机 DRAM、数十 TiB 本地 NVMe 与百 TiB 分布式池提供了高两个数量级的存储密度。但多级卸载存在一条硬物理约束：当把 KV 从远端或下层介质搬回 GPU 的时间超过 GPU 直接重算这段 Prefill 的时间，卸载就会拖慢 TTFT 并浪费网络 I/O。

### 3.1 四层分级 KV 缓存架构与主流实现

主流系统将 KV 缓存组织为四层介质：L1 GPU HBM3（原地零拷贝，9,380 GB/s 有效带宽）；L2 主机 DRAM（PCIe Gen4/Gen5 DMA）；L2.5 本地 NVMe SSD（常需多盘 RAID-0 或 GPUDirect Storage）；L3 跨机分布式 KV 池（RDMA 或 TCP）。

USENIX ATC 2024 的 CachedAttention 提出逐层异步预取与回写流水线（算第 $`l`$ 层时经 PCIe 预载第 $`l+1`$ 层 KV）及位置编码解耦截断，在多轮对话上将 TTFT 降幅推至最高 87%、Prefill 吞吐提至最高 7.8 倍[[8]](https://arxiv.org/abs/2403.19708)。SGLang HiCache 将 GPU 显存、主机内存与分布式存储分别定为 L1、L2、L3，并明确 `--hicache-ratio` / `--hicache-size` 只扩大单机私有 L2，跨实例复用依赖 `--hicache-storage-backend` 接入的 L3[[5]](https://docs.sglang.io/docs/advanced_features/hicache_design)。Moonshot AI 与清华大学在 USENIX FAST 2025（最佳论文）发表的 Mooncake 将集群闲置 CPU、DRAM、SSD 与网卡池化为全局分布式 KVCache，在 Kimi 真实生产轨迹测试中把满足 SLO 的有效请求容量提升 59%–498%[[6]](https://www.usenix.org/conference/fast25/presentation/qin)[[7]](https://arxiv.org/abs/2407.00079)。LMCache 则作为引擎无关 KV 管理层，提供进程内（in-process）与独立守护进程（multiprocess）两种接入模式，后端支持 `/dev/dax`、文件系统、原生 Redis/Valkey（RESP）、S3 与 CacheGen[[10]](https://docs.lmcache.ai/)[[11]](https://docs.lmcache.ai/kv_cache/storage_backends/index.html)。底层 Redis/Valkey 与分布式 KV 存储引擎细节外链 [DATA-14](https://zyaochen.github.io/sre-data/14-redis-cache-anomalies/) 与 [DATA-20](https://zyaochen.github.io/sre-data/20-vector-db-kv-store/)，无损 RDMA 网络见 [NET-19](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)。

### 3.2 算例 2：带宽-算力盈亏平衡公式与四类模型拐点

对比拉取耗时 $`T_{\text{fetch}}(S)`$ 与 GPU 本地重算耗时 $`T_{\text{recompute}}(S)`$：

$$T_{\text{recompute}}(S) = \frac{2 N S + 2 L H S^2}{C_{\text{eff}}}, \qquad T_{\text{fetch}}(S) = L_0 + \frac{S \cdot m_{\text{kv}}}{\text{BW}_{\text{eff}}}$$

忽略固定往返开销 $`L_0`$，令两者相等即得长度为 $`S`$ 的最小盈亏平衡有效带宽：

$$\text{BW}_{\min}(S) = \frac{m_{\text{kv}} \cdot C_{\text{eff}}}{2 N + 2 L H S}$$

公式直接揭示三条选型规律：第一，前缀越长，$`2 L H S`$ 使单 Token 计算越重，盈亏带宽单调下降，超长上下文天然利于卸载；第二，启用 FP8 KV 使 $`m_{\text{kv}}`$ 减半，盈亏带宽同步砍半（精度门禁见 [AI-15](./15-quantization-drift-eval-gates.md)）；第三，稀疏 MoE 激活参数 $`N`$ 小且 FP8 算力 $`C_{\text{eff}}`$ 翻倍，重算极快，若 KV 体积未同比压缩，盈亏带宽会大幅抬高。

`python3 calc/11.py` 给出四类模型在 2K–128K 的精确重算耗时与最小盈亏带宽（4×H100 BF16 有效 1,978 TFLOPS、FP8 有效 3,958 TFLOPS，1×H100 BF16 有效 494.5 TFLOPS；MoE 为 16B 激活参数、64 层、$`H=5{,}120`$、8 KV 头、256 KiB/tok BF16 KV 示意模型）：

| 前缀长度 $`S`$ | 70B BF16 重算 / 盈亏带宽 | 70B FP8 KV 盈亏带宽 | 8B BF16 (1 卡) 重算 / 盈亏带宽 | MoE-16B 激活 FP8 重算 / 盈亏带宽 |
|---:|---:|---:|---:|---:|
| 2,048 | 148.9 ms / 4.51 GB/s | 2.25 GB/s | 68.7 ms / 3.91 GB/s | 17.3 ms / 31.12 GB/s |
| 4,096 | 303.3 ms / 4.42 GB/s | 2.21 GB/s | 141.9 ms / 3.78 GB/s | 35.9 ms / 29.91 GB/s |
| 8,192 | 628.9 ms / 4.27 GB/s | 2.13 GB/s | 301.6 ms / 3.56 GB/s | 77.3 ms / 27.77 GB/s |
| 16,384 | 1,346.7 ms / 3.99 GB/s | 1.99 GB/s | 674.4 ms / 3.18 GB/s | 176.9 ms / 24.28 GB/s |
| 32,768 | 3,049.1 ms / 3.52 GB/s | 1.76 GB/s | 1,633.5 ms / 2.63 GB/s | 442.7 ms / 19.40 GB/s |
| 65,536 | 7,521.3 ms / 2.86 GB/s | 1.43 GB/s | 4,405.3 ms / 1.95 GB/s | 1,241.0 ms / 13.84 GB/s |
| 131,072 | 20,734.7 ms / 2.07 GB/s | 1.04 GB/s | 13,364.4 ms / 1.29 GB/s | 3,904.3 ms / 8.80 GB/s |

对 70B BF16 跑 128K 长文，只需 2.07 GB/s 就能跑赢重算；而对 16B 激活 FP8 MoE（BF16 KV）跑 4K 短提示，重算只需 35.9 ms，远端拉取需要 29.91 GB/s 以上有效聚合带宽才能打平——普通 100GbE 网卡哪怕零争抢也在 64K 以下全面落后重算。这解释了为何现代稀疏 MoE 架构高度依赖 MLA 低秩压缩或 FP8 KV 来压低 $`m_{\text{kv}}`$。

![MoE FP8 需 29.9 GB/s 才跑赢重算，70B 长文仅需 2.07 GB/s](assets/11-kv-cache-prefix-routing/fig-06.svg)

### 3.3 九档存储介质对账、翻转长度与并发争抢陷阱

将 Llama 3.1 70B BF16（4×H100 TP=4）的 4K（1.34 GB，重算 303.3 ms）、16K（5.37 GB，重算 1,346.7 ms）、32K（10.74 GB，重算 3,049.1 ms）与 128K（42.95 GB，重算 20,734.7 ms）落到九档真实存储/网络介质（含 0.5–8.0 ms 固定 RTT/I/O 开销），`python3 calc/11.py` 得出完整耗时对账：

- **稳赢五档**：L1 GPU HBM3（9,380 GB/s）原地访问 4K / 32K / 128K 耗时 0.1 / 1.1 / 4.6 ms；L2 主机 DRAM 走 PCIe Gen5 x16（4 卡聚合 128 GB/s，RTT 0.5 ms）分别耗时 11.0 / 84.4 / 336.0 ms（快 27.6x–61.7x）；PCIe Gen4 x16（64 GB/s）耗时 21.5 / 168.3 / 671.6 ms（快 14.1x–30.9x）；L3 无拥塞 400GbE / NDR IB RDMA（40 GB/s，RTT 1.5 ms）耗时 35.1 / 269.9 / 1,075.2 ms（快 8.7x–19.3x）；L2.5 4×NVMe RAID-0（18 GB/s，RTT 2.0 ms）耗时 76.6 / 598.5 / 2,388.1 ms（快 4.0x–8.7x）。
- **生死贴边档**：Llama 3.1 70B BF16 零长度渐近盈亏带宽为 $`\text{BW}_{\min}(0) = 4.59\text{ GB/s}`$。单盘 NVMe Gen4（5.0 GB/s，RTT 2.0 ms）4K / 32K / 128K 耗时 270.4 / 2,149.5 / 8,591.9 ms，在 4K 仅快 1.12 倍；一旦随机读写把吞吐拖到 3.5 GB/s，翻转长度 $`S^*`$ 即升至 33,719 Token（32.9K），32K 内反输重算。
- **反超重算的负优化区**：25GbE TCP / Valkey（2.5 GB/s，RTT 5.0 ms）4K / 32K / 128K 分别耗时 541.9 / 4,300.0 / 17,184.9 ms，精确翻转长度 $`S^* = 90{,}227`$ Token（88.1K），88.1K 以下均慢于重算；100GbE 网卡发生 8 路并发争抢时单流有效带宽跌至 1.25 GB/s（RTT 4.0 ms），4K / 32K / 128K 耗时 1,077.7 / 8,593.9 / 34,363.7 ms（$`S^* = 287{,}965`$ Token 即 281.2K），128K 窗口内全输；10GbE TCP / S3（1.0 GB/s，RTT 8.0 ms）耗时 1,350.2 / 10,745.4 / 42,957.7 ms（$`S^* = 386{,}875`$ Token 即 377.8K），全线慢于本地重算。

![100GbE 8 路争抢和 25GbE TCP 在 32K 内均慢于直接重算](assets/11-kv-cache-prefix-routing/fig-07.svg)

破局手段有两条：其一引入传输压缩，ACM SIGCOMM 2024 的 CacheGen 利用 KV 邻近 Token 局部性与层间量化敏感度差异做定制算术编码，将带宽需求压低 3.5–4.3 倍，并按实时网络带宽动态调整压缩等级或回退本地重算，把 TTFT 降低 3.2–3.7 倍[[9]](https://arxiv.org/abs/2310.07240)；其二在卸载客户端配置最小卸载长度门控与拉取超时熔断，一旦实测单流吞吐跌破 $`\text{BW}_{\min}(S)`$，立刻跳过远端拉取直走 GPU 重算。同时，L3 回灌 GPU 往往需要经过 L2 主机内存暂存，若暂存层水位告急且驱逐步长过小，就会出现第 5.3 节的静默回退重算与丢块故障。

## 第 4 章 · 热键倾斜与路由失稳：有界负载一致性哈希与复合评分器仿真

解决第 2 章的「1/N 碎裂」后，系统会立刻面临反向风险：线上前缀热度极度偏斜，官网默认入口、统一编码助手提示词或爆款 Agent 工作流常让单条热前缀占据 30%–50% 总流量。只追最长前缀匹配的纯哈希路由会把这股流量全砸向唯一归属副本。

### 4.1 为什么纯一致性前缀哈希容易被热键击穿

Mirrokni、Thorup 与 Zadimoghaddam 证明，经典一致性哈希在负载均衡上不优于随机分配，即使键值均匀，将 $`n`$ 客户端映射到 $`n`$ 服务器也会出现 $`\Theta(\log n / \log\log n)`$ 热点过载[[13]](https://arxiv.org/abs/1608.01350)。叠加单热前缀倾斜后，过载直接越过排队稳态边界。

以 $`N=16`$ 副本集群承受 $`\Lambda = 32.0\text{ req/s}`$（均摊 2.0 req/s/副本）为例：8,192 前缀 + 512 提问在 4×H100 副本上计入调度、批处理切换与并发 Decode 干扰后的仿真等效 Prefill 槽位占用时间为冷未命中 695 ms（1.44 req/s）、热命中 115 ms（8.70 req/s）（对应第 1 章纯算力基线 671.1 ms / 42.3 ms）。当 1 条热前缀占 40% 流量（12.8 req/s）、余下 60%（19.2 req/s）分散在 400 个温前缀时，纯哈希把 $`12.8 + 19.2/16 = 14.0\text{ req/s}`$ 全部灌入唯一热副本，负载因子：

$$\rho_{\text{hot}} = \frac{14.0}{8.70} = 1.61 > 1$$

按排队论基本规律（见 [CTL-02](https://zyaochen.github.io/sre-control/02-queueing-for-controllers/)），$`\rho > 1`$ 令热副本队列无限发散，而其余 15 台副本仅承接 1.2 req/s、大半闲置。

### 4.2 算例 3：40% 热键倾斜下五种路由策略的离散事件仿真

`calc/11.py` 构造了 16 副本离散事件仿真器（120 s 全周期，前 20 s 预热，后 100 s 评估 3,057 条泊松请求；每副本 39 个 8K 前缀 LRU 容量，单请求活跃占用含 Prefill 耗时及 2.0 s Decode 驻留，Goodput 要求 $`\text{TTFT} \le 2.0\text{ s}`$），同口径对比五套策略：无状态轮询、纯前缀哈希、有界负载一致性哈希（按 Mirrokni 等人[[13]](https://arxiv.org/abs/1608.01350)设 $`C_{\text{cap}} = \max(4, \lceil c \cdot (L_{\text{total}} + 1) / N \rceil)`$ 顺时针线性溢出）、EPP 复合评分器（实时信号：$`\text{Score}(i) = w_{\text{cache}} \cdot \text{hit}(i) - w_{\text{load}} \cdot \text{load\_norm}(i)`$）以及带 1.5 s 遥测滞后的 EPP 评分器：

| 路由策略（$`N=16`$，32 req/s，40% 热键） | 命中率 | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | Goodput (≤2 s) | 最热副本占比 | 最热副本利用率 | 负载 Gini |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 无状态轮询（Round-Robin） | 45.2% | 695 | 1,804 | 2,494 | 97.0% | 6.3% | 92.2% | 0.000 |
| 纯前缀哈希（无负载上界） | 95.2% | 452 | 77,975 | 83,866 | 56.1% | 43.9% | 100.0% | 0.417 |
| 有界负载哈希（$`c=1.25`$） | 76.1% | 185 | 1,441 | 2,065 | 98.7% | 9.5% | 68.9% | 0.168 |
| 有界负载哈希（$`c=2.00`$） | 88.6% | 115 | — | 1,824 | 99.3% | 13.8% | 73.9% | — |
| EPP 复合评分（实时信号） | 95.2% | 115 | 695 | 1,144 | 100.0% | 14.1% | 49.5% | 0.246 |
| EPP 复合评分（1.5 s 遥测滞后） | 92.5% | 242 | 3,475 | 5,835 | 89.0% | 12.2% | 56.8% | 0.250 |

五组仿真清晰刻画了各策略的失效边界：轮询虽实现 6.3% 完美均摊（Gini 0.000），却因 60% 温前缀碎裂使命中率跌至 45.2%，把最热副本利用率推到 92.2%、TTFT P99 推至 2,494 ms；纯前缀哈希制造出极具迷惑性的监控幻觉——集群命中 95.2%、平均利用率不到 40%，但最热副本吃下 43.9% 流量并钉死 100.0% 利用率（Gini 0.417），P95 达 77,975 ms、P99 达 83,866 ms（83.9 s），Goodput 跌至 56.1%；有界负载在 $`c=1.25\text{–}2.00`$ 间自动把热前缀复制到少数邻近副本，将 P99 压回 1,824–2,065 ms、Goodput 恢复 98.7%–99.3%；实时 EPP 评分将 P99 进一步压至 1,144 ms（Goodput 100.0%），但 1.5 s 遥测滞后使同窗并发请求全部看中同一台过时「最闲命中副本」形成羊群效应，把 P95 放大 5.0 倍至 3,475 ms、P99 放大 5.1 倍至 5,835 ms（Goodput 降至 89.0%）。

![纯哈希把热副本 P99 推到 83.9 秒，有界负载将其压回 2 秒](assets/11-kv-cache-prefix-routing/fig-08.svg)

### 4.3 有界负载因子 c 整定与抗倾斜鲁棒性

`python3 calc/11.py` 对有界因子 $`c \in [1.05, 3.00]`$ 扫描显示明显的 U 形甜区：

| 有界因子 $`c`$（40% 热键） | 命中率 | TTFT P50 (ms) | TTFT P99 (ms) | Goodput (≤2 s) | 最热副本占比 | 最热副本利用率 |
|---:|---:|---:|---:|---:|---:|---:|
| 1.05 | 63.7% | 672 | 2,096 | 98.5% | 8.4% | 77.9% |
| 1.15 | 69.8% | 335 | 2,280 | 97.7% | 8.8% | 78.7% |
| 1.25 | 76.1% | 185 | 2,065 | 98.7% | 9.5% | 68.9% |
| 1.50 | 82.3% | 141 | 1,914 | 99.1% | 10.9% | 72.7% |
| 2.00 | 88.6% | 115 | 1,824 | 99.3% | 13.8% | 73.9% |
| 3.00 | 91.8% | 131 | 3,695 | 96.9% | 19.4% | 82.6% |

$`c`$ 过紧（1.05–1.15）触发过度溢出，温前缀反复在冷副本未命中，拉慢 P50 至 335–672 ms；$`c`$ 过松（3.00）重新退化为单副本过载（占比 19.4%、利用率 82.6%），P99 反弹至 3,695 ms；`1.25–2.00` 为稳健甜区。将热键占比从 5% 扫至 50%：纯哈希 P99 在 10% / 20% / 30% / 40% / 50% 分别冲至 7,202 / 16,242 / 47,462 / 83,866 / 120,067 ms（Goodput 由 96.7% 滑至 47.9%），而有界负载（$`c=1.25`$）全区间将 P99 稳在 2,065–2,961 ms，40%–50% 高倾斜下 Goodput 维持 98.4%–98.7%。消除 EPP 羊群效应的工程要点，是在网关内存维护「本地派发未返回请求数」，路由决策瞬间立即累加，待新鲜后端指标回流再校准，并在多活网关间以 Power-of-Two 随机化打破并发平局。

## 第 5 章 · 典型故障与公开事故：静默污染、数值错乱、卸载失压与热键雪崩

与 [AI-09](./09-inference-queueing-kv-memory.md) 第 5.1 节记录的 Cloudflare Workers AI GLM-5.3 跨请求 KV 暴露事件（Prefill 池容量小于上下文窗口触发分离拒绝缺陷）一脉相承，前缀缓存与多级卸载故障最危险的特征是静默失效：进程零崩溃、HTTP 照常返回 200，底层却已在串扰权重、输出乱码或静默丢弃外部缓存。

![前缀复用线上故障多为静默错误，崩溃告警往往全程静默](assets/11-kv-cache-prefix-routing/fig-09.svg)

### 5.1 【公开事件·审计报告】vLLM PR #51899 与 #59335（2026 年 8–10 月）：未加源标签的哈希键碰撞与同名 LoRA 热重载污染

2026 年 8 月至 10 月，vLLM 连续合并两项核心修复 PR，披露了多租户与动态 LoRA 场景下的两起静默跨权重 KV 污染缺陷。

第一起由 PR #51899（2026 年 8 月 11 日提交，9 月 30 日合并关闭，修复 Issue #44701）记录[[18]](https://github.com/vllm-project/vllm/pull/51899)。此前块哈希把 LoRA 适配器名、`cache_salt`、多模态标识符与 `prompt_embeds` 摘要混拼进无类型标签的 `extra_keys` 元组：当一条 LoRA 请求指定适配器名 `foo`，而另一条基础模型请求传入 `cache_salt="foo"` 且前缀 Token 相同，二者会算出完全一致的首块哈希，导致一方直接复用另一方权重算出的 KV 块，调用方仅凭指定 `cache_salt` 即可撞进特定 LoRA 命名空间。修复方案为四类键加上显式源标签——`("lora", name)`、`("cache_salt", salt)`、`("mm", identifier, offset)` 与 `("prompt_embeds", digest)`[[18]](https://github.com/vllm-project/vllm/pull/51899)。

第二起由 PR #59335（2026 年 9 月 30 日提交，10 月 1 日合并关闭，关联 Issue #42125 与 #30931）记录[[19]](https://github.com/vllm-project/vllm/pull/59335)。即便加上 `"lora"` 标签，块哈希仍只认适配器名 `name`：若卸载后以同名重载新路径权重或调用 `load_inplace` 重指向，后续请求会持续复用旧适配器 KV 直至块被驱逐。PR #59335 将键改为 `("lora", name, path)`，既保持跨实例确定性又不增加请求路径文件 I/O，同时提醒在相同路径原地覆写文件仍需更换带版本号的路径规避[[19]](https://github.com/vllm-project/vllm/pull/59335)。两项 PR 均注明，块哈希变更会使旧版持久化到外部存储（LMCache / Mooncake）的带额外键 KV 在升级瞬间全部失效未命中，灰度滚动升级时需预留 Prefill 余量[[18]](https://github.com/vllm-project/vllm/pull/51899)[[19]](https://github.com/vllm-project/vllm/pull/59335)。

### 5.2 【公开事件·审计报告】SGLang PR #24198（2026 年 5–8 月）：RadixCache 命中切分路径漏传 FP8 KV 缩放因子致静默乱码

2026 年 5 月 1 日提交、8 月 19 日因同项修复已于 8 月 10 日经 PR #34217 合入主干而关闭的 SGLang PR #24198（关联 Issue #19603）暴露了 FP8 KV 量化叠加 RadixCache 命中路径的静默数值损坏[[20]](https://github.com/sgl-project/sglang/pull/24198)。启用 `--kv-cache-dtype fp8_e4m3` 与 FlashInfer 后端时，RadixCache 命中会让 `forward_extend()` 将注意力切分为两段：新增后缀走 ragged 路径，已缓存前缀走 paged 路径（`prefill_wrapper_paged.forward_return_lse()`）。2025 年 4 月补传 KV 缩放因子的提交（`2695ab053`）覆盖了非 ragged paged 与 Decode 路径，却遗漏了更早提交（`99ec439da`）引入的 ragged+paged 切分路径[[20]](https://github.com/sgl-project/sglang/pull/24198)。

其线上表现极具迷惑性：首条冷请求未走缓存切分分支，返回完全正确结果；任何共享前缀的次条及后续命中请求因 paged 路径缺失 `k_scale=layer.k_scale_float` 与 `v_scale=layer.v_scale_float`，读回的 FP8 KV 未还原缩放除法，零报错、零崩溃地以 HTTP 200 输出重复或错乱文本[[20]](https://github.com/sgl-project/sglang/pull/24198)。补传两个参数后，在 Qwen3.6-27B-FP8 上验证超过 182K 缓存 Token 恢复连贯输出[[20]](https://github.com/sgl-project/sglang/pull/24198)。单次冷跑评测无法发现此类命中路径缺陷，涉及 KV 量化或注意内核变更时，发布门禁（联动 [AI-15](./15-quantization-drift-eval-gates.md)）应对相同共享长前缀连发两次请求，核验冷未命中与热命中输出一致。

### 5.3 【公开事件·审计报告】LMCache Issue #7340（2026 年 12 月）：L1 主机内存近满时加载静默退化重算与分块静默丢失

2026 年 12 月 9 日提交的 LMCache Issue #7340 揭示了多级卸载中间暂存层的容量失配隐患[[21]](https://github.com/LMCache/LMCache/issues/7340)。现场为 LMCache MP server（`0.5.7.dev0`）配 Valkey L2 后端与 8×B200 vLLM 集群，主机内存 L1 配额 255 GB，单条 512K–1M 超长提示词 KV 体积在混合管理器下为 34–65.5 GB（关闭时高达 250 GB），驱逐配置为 `--eviction-trigger-watermark 0.98` 与 `--eviction-ratio 0.2`，单次驱逐仅腾出约 51 GB，装不下 1 条 1M 上下文请求[[21]](https://github.com/LMCache/LMCache/issues/7340)。

当 L1 接近写满时，系统无报错地发生两类静默退化[[21]](https://github.com/LMCache/LMCache/issues/7340)：

1. **L2 命中加载静默回退全量重算**：从 Valkey L2 拉回 KV 需要先在 L1 申请暂存空间；分配失败后 LMCache 直接上报未命中，vLLM 随即把已完整存于 L2 的 512K 上下文整段重算，仅在分层日志留下 `l1_alloc_failed: 64`。
2. **连续写入静默丢弃尾部块**：连续写入大提示词记录 `Failed to batched allocate ... short by N blocks`，装不进 L1 的块未抵达 L2，导致随后 5 次 512K 加载中有 3 次只拿到残缺前缀；测试中每次读写前手动清空 L1 后，512K 与 1M 负载全部达成 10/10 完整命中[[21]](https://github.com/LMCache/LMCache/issues/7340)。

由此可见，中间暂存层（L2 DRAM / LMCache L1）的实时可用余量不能按平均请求体积估算，而需覆盖并发预取最大单请求体积加全部在途异步写回量，且单次驱逐释放量大于最大单条上下文体积，并将 `l1_alloc_failed` 接入指标告警。

### 5.4 【示意】40% 热前缀引发纯哈希单副本队爆与有界负载治理推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/11.py` 第 4 章仿真）。某在线代码助手集群运行 16 个 4×H100（TP=4）Llama 3.1 70B BF16 副本，稳态流量 32.0 req/s，TTFT SLO 2.0 s。为提升 8K 系统提示命中率，入口由轮询切换为无上界纯前缀哈希。

1. **触发与盲区现场**：新版统一插件令单条 8K 热前缀占比跃升至 40%（12.8 req/s），连同 1.2 req/s 温前缀全部导向归属副本 Pod-07（$`\rho = 14.0 / 8.70 = 1.61`$）。集群大盘显示命中率从 45.2% 升至 95.2%、全集群平均利用率不足 40%，但热键用户大面积超时——拉出单副本指标才看到 Pod-07 承接 43.9% 流量、利用率钉死 100.0%（Gini 0.417），TTFT P95 达 77,975 ms、P99 达 83,866 ms，Goodput 跌至 56.1%。
2. **止损与根治**：值班先在网关开启有界溢出（$`c=1.25`$），热前缀沿哈希环顺时针溢出分散至多个邻近副本（仿真中主体落在 8–10 个副本、最多触及 12 个副本），最热副本占比降至 9.5%、利用率回落至 68.9%，P99 压回 2,065 ms、Goodput 恢复 98.7%；长期切至带本地在途计数的 EPP 评分器（或调优 $`c=2.00`$，命中 88.6%、P99 1,824 ms、Goodput 99.3%），并上线「单副本流量 > 2.5× 均值」一等告警。

## 第 6 章 · Runbook：KV Cache 分级复用与 Prefix-Aware 路由排障清单

以下 12 条检查项对齐 4×H100 Llama 3.1 70B BF16（TP=4）基线与 vLLM Prometheus 口径[[4]](https://docs.vllm.ai/en/stable/usage/metrics/)（Counter 导出通常带 `_total` 后缀）；其它模型或卡型先运行 `python3 calc/11.py` 重算容量与盈亏带宽。

- [ ] **1. 核查集群与单副本前缀命中率**：PromQL `sum(increase(vllm:prefix_cache_hits[5m])) / clamp_min(sum(increase(vllm:prefix_cache_queries[5m])), 1)` 并按 `by (instance)` 拆方差[[2]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)[[4]](https://docs.vllm.ai/en/stable/usage/metrics/)。多轮/共享提示业务命中低于 50% 或随扩容趋近 $`1/N`$ 时，排查无状态轮询与头部动态字段。
- [ ] **2. 审计 1-Token 缓存杀手与逐请求命中明细**：灰度开启 `--enable-prompt-tokens-details`，抽查响应 `usage.prompt_tokens_details.cached_tokens`[[2]](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)。共享 4K–8K 提示的 `cached_tokens` 持续低于 64 时，逐 Token 比对同源请求，将时间戳（截断到分钟/小时）、随机 ID 与乱序工具列表移至提示词末尾。
- [ ] **3. 监控单副本热点倾斜与负载 Gini**：PromQL `max(rate(vllm:request_success[1m])) / avg(rate(vllm:request_success[1m]))` 及 `max(vllm:num_requests_waiting) - median(vllm:num_requests_waiting)`。最热副本超均值 2.5 倍或排队高出中位数 5 条以上时，立即启用有界负载溢出（起步 $`c=1.25\text{–}1.50`$）或提高队列惩罚权重。
- [ ] **4. 校准有界负载因子 c 防过度溢出**：若热副本利用率低于 65% 但集群命中率较预期低 15 个百分点以上、P50 抬头，说明 $`c`$ 过紧（≤ 1.15）导致温前缀过度溢出；按 0.25 步长放宽至 1.50–2.00，同时控制最热副本利用率 ≤ 75%。
- [ ] **5. 排查 EPP 遥测滞后羊群效应**：比对网关路由日志与 `vllm:num_requests_waiting` 波形。若多副本交替出现 1–2 秒周期排队尖刺且 P99 超 P50 五倍以上，将指标刷新压至 ≤ 200 ms，并在路由器本地启用「派发即递增在途计数」实时抵扣。
- [ ] **6. 核对单副本空闲前缀预算与活跃 KV 水位**：核算 `70% × 净余 KV 池 / 单前缀体积`（4×H100 70B 约 39 个 8K 前缀），监测 `max by (instance) (vllm:kv_cache_usage_perc)`。活跃占用长期超 80% 会急剧缩短前缀驻留窗口，联动 [AI-09](./09-inference-queueing-kv-memory.md) 收敛 `max_num_seqs` 或扩容副本。
- [ ] **7. 启用多级卸载前做带宽-算力盈亏对账**：运行 `python3 calc/11.py` 算出 P50/P90 提示长度下的 $`\text{BW}_{\min}(S)`$（70B BF16 4K 需 4.42 GB/s、MoE-16B FP8 4K 需 29.91 GB/s），再多并发压测目标介质的单流有效吞吐。实测低于 $`1.3 \times \text{BW}_{\min}(S)`$ 时，关闭该介质低长度卸载并设最小卸载长度门槛（如 ≥ 16K/32K）。
- [ ] **8. 监控外部缓存命中率与拉取退化**：PromQL 对比 `vllm:external_prefix_cache_hits / vllm:external_prefix_cache_queries`[[4]](https://docs.vllm.ai/en/stable/usage/metrics/) 与 `vllm:request_prefill_time_seconds` P99。外部命中高但 Prefill P99 超越本地重算基线时，排查网卡丢包、PFC 暂停帧（[NET-19](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)）或单 NIC 并发争抢，必要时降级关闭远端拉取。
- [ ] **9. 审计多级卸载暂存层容量与驱逐步长**：检查主机内存配额与 `eviction_trigger_watermark × eviction_ratio` 单次释放量，确保单次释放 ≥ 2 × 最大单请求 KV 体积、空闲区覆盖全部并发预取加在途写回；为日志 `l1_alloc_failed` 与 `Failed to batched allocate` 配硬告警（防第 5.3 节 Issue #7340 静默退化）。
- [ ] **10. 审计跨租户与 LoRA 哈希隔离及升级窗口**：核查 `--prefix-caching-hash-algo` 为 `sha256` 或 `sha256_cbor`（跨机共享优先 `sha256_cbor`）[[3]](https://docs.vllm.ai/en/stable/design/prefix_caching/)；多租户网关注入不可伪造 `cache_salt`；确认版本含源标签（PR #51899）与 LoRA 路径（PR #59335）修复，动态更新 LoRA 换新版本号路径不原地覆写，升级变更块哈希前预留冷缓存余量。
- [ ] **11. 执行双请求冷热一致质量回归门禁**：启用 `--kv-cache-dtype fp8`、升级 FlashInfer 或部署混合 Mamba 模型前，对同一共享长前缀连发两次请求（首冷未命中、次热命中且 `cached_tokens > 0`），校验输出一致（拦截第 5.2 节 SGLang PR #24198 一类静默乱码）。
- [ ] **12. 审校非自回归模型的前缀缓存开关**：双向编码器、重排模型（Reranker）与 CLIP 视觉编码器部署前确认关闭前缀缓存与分块预填充，防止预热或首 Token 缓存破坏双向全注意力语义。

## 延伸阅读

- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：Llama 3.1 70B 显存常数、PagedAttention 容量算术与 KV 水位保护底座。
- 📎 [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)：PD 分离后前缀感知路由如何与 P/D 池配比和 RDMA 传输协同。
- 📎 [AI-12｜在线推理集群｜大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩](./12-model-weight-distribution-scaling.md)：弹性扩缩触发哈希环重映射时的冷启动防护与队列扩缩信号。
- 📎 [AI-15｜模型网关与治理｜量化、推理引擎升级与线上质量漂移：FP8/INT4 数值退化、非确定性复现与发布评测门禁](./15-quantization-drift-eval-gates.md)：启用 FP8 KV Cache 降带宽扩池容前的数值精度回归门禁。
- 📎 [AI-16｜模型网关与治理｜语义缓存、结构化输出与长上下文护栏：命中率与误召回权衡、文法约束开销与 OOM 拦截](./16-semantic-cache-structured-output.md)：精确 Token 级 KV 前缀缓存与应用层语义缓存的边界分工。
- 📎 [DATA-14｜缓存与流存储｜内存缓存高可用：Redis 单线程阻塞、大 Key/热 Key、穿透击穿雪崩、fork 写时拷贝与槽迁移](https://zyaochen.github.io/sre-data/14-redis-cache-anomalies/)：LMCache 对接 Redis/Valkey 后端时的内存大 Key、热 Key 与淘汰机制。
- 📎 [DATA-20｜AI 数据底座｜向量检索索引与推理 KV 存储池：HNSW/DiskANN 内存算术、过滤召回退化与跨机分布式 KV 缓存池](https://zyaochen.github.io/sre-data/20-vector-db-kv-store/)：跨机分布式 KV 缓存存储池的底层持久层与索引架构。
- 📎 [NET-19｜AI 基础设施｜RDMA 与无损以太网：InfiniBand、RoCEv2、PFC 死锁、DCQCN 与轨道优化拓扑](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)：L3 分布式 KV 池高速 RDMA 传输的拥塞控制与无损网络运维。
- 📎 [SYS-18｜AI 系统｜AI 节点系统解剖：HGX/NVL72 机内拓扑、内核驱动、锁页内存风暴与统一内存](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)：决定 L2 主机 DRAM 卸载上限的 PCIe Gen5、NUMA 与锁页内存路径。
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)：KV Cache 命中率、外部缓存命中与分阶段 TTFT 的链路埋点口径。

## 参考文献

[1] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. SGLang: Efficient Execution of Structured Language Model Programs. NeurIPS 2024, arXiv:2312.07104 (2024) [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)

[2] vLLM Authors. Automatic Prefix Caching — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)

[3] vLLM Authors. Automatic Prefix Caching Design — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/design/prefix_caching/](https://docs.vllm.ai/en/stable/design/prefix_caching/)

[4] vLLM Authors. Production Metrics — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/usage/metrics/](https://docs.vllm.ai/en/stable/usage/metrics/)

[5] SGLang Team. HiCache System Design and Optimization — SGLang Documentation (2026) [https://docs.sglang.io/docs/advanced_features/hicache_design](https://docs.sglang.io/docs/advanced_features/hicache_design)

[6] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu. Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot. USENIX FAST '25 (2025) [https://www.usenix.org/conference/fast25/presentation/qin](https://www.usenix.org/conference/fast25/presentation/qin)

[7] Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. arXiv:2407.00079 (2024) [https://arxiv.org/abs/2407.00079](https://arxiv.org/abs/2407.00079)

[8] Bin Gao, Zhuomin He, Puru Sharma, Qingxuan Kang, Djordje Jevdjic, Junbo Deng, Xingkun Yang, Zhou Yu, Pengfei Zuo. Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention. USENIX ATC '24, arXiv:2403.19708 (2024) [https://arxiv.org/abs/2403.19708](https://arxiv.org/abs/2403.19708)

[9] Yuhan Liu, Hanchen Li, Yihua Cheng, Siddhant Ray, Yuyang Huang, Qizheng Zhang, Kuntai Du, Jiayi Yao, Shan Lu, Ganesh Ananthanarayanan, Michael Maire, Henry Hoffmann, Ari Holtzman, Junchen Jiang. CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving. ACM SIGCOMM '24, arXiv:2310.07240 (2024) [https://arxiv.org/abs/2310.07240](https://arxiv.org/abs/2310.07240)

[10] LMCache Team. Welcome to LMCache — Official Documentation (2026) [https://docs.lmcache.ai/](https://docs.lmcache.ai/)

[11] LMCache Team. Using Different Storage Backends — LMCache Documentation (2026) [https://docs.lmcache.ai/kv_cache/storage_backends/index.html](https://docs.lmcache.ai/kv_cache/storage_backends/index.html)

[12] Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, Yiying Zhang. Preble: Efficient Distributed Prompt Scheduling for LLM Serving. arXiv:2407.00023 (2024) [https://arxiv.org/abs/2407.00023](https://arxiv.org/abs/2407.00023)

[13] Vahab Mirrokni, Mikkel Thorup, Morteza Zadimoghaddam. Consistent Hashing with Bounded Loads. SODA '18, arXiv:1608.01350 (2018) [https://arxiv.org/abs/1608.01350](https://arxiv.org/abs/1608.01350)

[14] Kubernetes SIG Network. Kubernetes Gateway API Inference Extension Documentation (2026) [https://gateway-api-inference-extension.sigs.k8s.io/](https://gateway-api-inference-extension.sigs.k8s.io/)

[15] llm-d Contributors. llm-d Router: The intelligent entry point for inference requests. GitHub Repository (2026) [https://github.com/llm-d/llm-d-router](https://github.com/llm-d/llm-d-router)

[16] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[17] Meta / NousResearch Mirror. Meta-Llama-3.1-70B-Instruct config.json. Hugging Face (2024) [https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)

[18] vLLM Contributors. PR #51899: [Core][BugFix] Tag prefix-cache extra keys by source. GitHub (2026) [https://github.com/vllm-project/vllm/pull/51899](https://github.com/vllm-project/vllm/pull/51899)

[19] vLLM Contributors. PR #59335: [Core] Include the LoRA path in prefix-cache block hashes. GitHub (2026) [https://github.com/vllm-project/vllm/pull/59335](https://github.com/vllm-project/vllm/pull/59335)

[20] SGLang Contributors. PR #24198: fix: pass KV scales to paged attention in ragged+paged split path. GitHub (2026) [https://github.com/sgl-project/sglang/pull/24198](https://github.com/sgl-project/sglang/pull/24198)

[21] LMCache Contributors. Issue #7340: [MP] When host memory is nearly full, loads silently become recomputes and stores silently lose chunks. GitHub (2026) [https://github.com/LMCache/LMCache/issues/7340](https://github.com/LMCache/LMCache/issues/7340)

---

上一篇：[AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md) · [目录](./README.md) · 下一篇：[AI-12｜在线推理集群｜大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩](./12-model-weight-distribution-scaling.md)
