# AI-23｜在线推理集群｜投机解码线上化：草稿模型与 MTP/EAGLE 路线、接受率量化与发布门禁

> **一句话**：投机解码以「轻量草稿猜测 + 目标模型并行验证」将低并发闲置的 Tensor Core 算力换成更低的吐字间隔（ITL），但其线上收益受三条硬边界约束：接受率 $`\alpha`$ 决定每轮有效产出、三段 Roofline 划定高并发从提速转为倒挂的拐点、草稿显存税与隐状态生命周期直接耦合 KV 池、PD 分离与前缀缓存；生产落地靠逐位接受率序贯监控、动态步长降档与四维组合门禁。
>
> 🎯 **这篇文档解决什么问题**：线上落地投机解码常遇到四个反直觉现象。离线单请求测出 2.5×–3.5× 加速，一进生产高峰并发，有效吞吐反低于纯 Decode、每百万 Token 成本反涨超 30%；把草稿步长从 3 调到 4，面板上的平均接受长度上升，输出吞吐与 P95 ITL 却双双恶化；EAGLE-2/3 叠加前缀缓存连续运行 12 小时，接受长度单调滑落 22% 且流量回落后永不自愈，唯清空前缀缓存或重启才复原；原生 MTP 叠加前缀缓存、思维链或 JSON Schema 后全返 HTTP 200 且吞吐更高，分类与工具调用准确率却悄悄丢失约 20 个百分点，甚至在长上下文下误报 100% 接受率后触发全卡崩溃。
>
> 使用方式：第 1 章拆解独立草稿、Medusa、EAGLE-3/3.1 与原生 MTP 的机制与无损拒绝采样数学；第 2 章推导接受率 $`\alpha`$、三段 Roofline 并发拐点及套用 AI-09 的 KV 容量与二次面积算术；第 3 章量化自加速成本、衰减机制与 SPRT/CUSUM 漂移监控；第 4 章分析投机解码与 PD 分离、前缀缓存及 FP8/FP4 的耦合与组合门禁；第 5 章对照厂商公告、2026 年开源生产审计与推演。值班排障翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **草稿架构决定显存税与上限，EAGLE-3 与原生 MTP 成 70B+ 主力**：无损拒绝采样保证数学分布等价[[1]](https://arxiv.org/abs/2211.17192)[[2]](https://arxiv.org/abs/2302.01318)，但工程代价分化显著。4×H100 BF16 TP=4 跑 Llama 3.1 70B（净 KV 140.58 GiB，对齐 [AI-09](./09-inference-queueing-kv-memory.md)）时，独立 8B 草稿占 14.96 GiB 权重并增 40% KV（320 → 448 KiB/tok），将 4K 并发上限从 112 条砍至 71 条（-36.6%）；单层 EAGLE-3 与原生 MTP（$`c \approx 0.03\text{–}0.04`$）仅占 1.60–1.71 GiB 与 +1.25% KV，在 $`\alpha=0.78, K=4, B=16`$ 下将稳态到达率上限扩至基线 2.55× 与 2.52×（`calc/23.py`）。DeepSeek-V3 原生 MTP 第二词接受率 85%–90%、解码提速 1.8×[[9]](https://arxiv.org/abs/2412.19437)；EAGLE-3 单请求最高 6.5×，SGLang $`B=64`$ 仍获 1.38×[[10]](https://arxiv.org/abs/2503.01840)。
- **高并发下投机会倒挂，FP8 权重量化把拐点大幅提前**：UC Berkeley MLSys 2026 剖析证实目标验证主导端到端耗时[[11]](https://arxiv.org/abs/2601.11580)。`calc/23.py` 三段 Roofline（线性 + Paged Attention + BF16 `lm_head`/FP32 拒绝采样）在 4×H100 跑 70B（4K、$`K=4, \alpha=0.55`$）：BF16 TP=4 在 $`B=32`$ 获 1.73×、$`B=112`$ 尚余 1.04×；同 4 卡 W8A16 FP8 在 $`B=24`$ 即转算力受限、$`B=48`$ 率先倒挂至 0.96×、$`B=96`$ 跌至 0.69×；半数卡 W8A8 FP8 TP=2 亦在 $`B=112`$ 跌至 0.94×。长上下文 32K 下（MagicDec[[8]](https://arxiv.org/abs/2408.11049)），历史 KV 搬运令 W8A16 在 $`B=32, \alpha=0.65`$ 守住 1.86×（高于 4K 的 1.42×）。
- **平均接受长度是虚荣指标，低 $`\alpha`$ 会推高每百万 Token 账单**：Red Hat 2026 年 4 月 H200 实测 `gpt-oss-120B` + EAGLE-3 显示，草稿从 3 增至 4 使平均接受长度从 2.07 升至 2.13，峰值吞吐却从 2,574 跌至 2,240 tok/s（-13%）、整体吞吐降 8%、P95 ITL 恶化 7.6%[[17]](https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss)。`calc/23.py` 在 4×H100 W8A16（14 美元/小时示意、$`B=48, K=4`$）算得：$`\alpha=0.80`$ 将成本从 1.05 美元压至 0.69 美元（-34.7%），$`\alpha=0.50`$ 时反涨至 1.19 美元（+13.2%），$`\alpha=0.30`$ 达 1.62 美元（+53.9%）。
- **逐位接受率配 SPRT / CUSUM 可亚秒捕获漂移并驱动步降**：基于 vLLM `vllm:spec_decode_num_accepted_tokens_per_pos` 与 `verified_tokens_per_pos`[[13]](https://docs.vllm.ai/en/stable/usage/metrics/)，针对 $`\alpha_0=0.78 \to \alpha_1=0.62`$ 偏移，Wald 伯努利 SPRT 均值 67.3 词（$`B=16, K=3`$ 约 1.4 步）报警、误报 0.77%、功效 95.85%；Page 下侧 CUSUM（$`k=0.50, h=6.0`$）4.64 步（约 0.12 s）检出、稳态 `ARL0=2,266` 步，联动 SGLang 自适应步长[[15]](https://docs.sglang.ai/advanced_features/adaptive_speculative_decoding.html)或 vLLM 自适应验证[[12]](https://docs.vllm.ai/en/stable/features/speculative_decoding/)自动按 $`K: 4 \to 2 \to 1 \to 0`$ 步降。
- **跨层耦合与组合缺陷是线上主风险**：32 卡 PD 集群（8P:24D）在 Decode 池提速 1.8× 后不重调配比，整群吞吐被 Prefill 锁死在 1.00×，重配 12P:20D 才得 1.50×（`calc/23.py`）。2026 年 vLLM 生产审计相继暴露 EAGLE-2/3+前缀缓存 12 小时幽灵块退化（#41838，AL 4.47→3.49）[[19]](https://github.com/vllm-project/vllm/issues/41838)、混合模型 MTP+前缀缓存静默掉点 ~20%（#43559）[[20]](https://github.com/vllm-project/vllm/issues/43559)、MTP+思维链+JSON Schema 漏检 `</think>`（#34650）[[21]](https://github.com/vllm-project/vllm/issues/34650)与 FP8 长窗假 100% 接受率崩溃（#40756）[[23]](https://github.com/vllm-project/vllm/issues/40756)。

本篇位于「时延与显存」「正确性与韧性」与「效能与经济性」三轴交汇处：沿用 [AI-09](./09-inference-queueing-kv-memory.md) 的 Roofline 与 KV 面积口径，衔接 [AI-10](./10-prefill-decode-disaggregation.md) PD 分离、[AI-11](./11-kv-cache-prefix-routing.md) 前缀缓存、[AI-15](./15-quantization-drift-eval-gates.md) 量化门禁与 [AI-16](./16-semantic-cache-structured-output.md) 结构化输出；序贯理论见 [CTL-15](https://zyaochen.github.io/sre-control/15-canary-sequential-testing/)，埋点见 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)。

![投机解码线上化靠草稿选型、算术边界与漂移门禁闭环](assets/23-speculative-decoding-sre/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 路线与数学 | 四类草稿路线差异在哪，为何数学无损而工程有界 | 拒绝采样残差分布、树注意力、多层特征融合、共训 MTP | `calc/23.py`、`config.json` |
| 第 2 章 · 接受率与排队 | 论文加速为何高并发反转，草稿怎样改写 AI-09 KV 池 | 几何/衰减期望、三段 Roofline、净容量比、MagicDec | `calc/23.py`、扫频压测 |
| 第 3 章 · 监控与成本 | 成本何时倒挂，温度/长窗漂移怎么亚秒抓出并降档 | 浪费率、Wald SPRT、Page CUSUM、自适应步长 $`K^*`$ | `vllm:spec_decode_*`、SGLang Adaptive |
| 第 4 章 · 跨层耦合 | 投机怎样影响 PD 配比、前缀路由与 FP8，上线测什么 | P:D 重平衡、RDMA 载荷、幽灵块与递归状态、四维门禁 | `calc/23.py`、100% 影子回归 |
| 第 5 章 · 故障与公告 | EAGLE 与 MTP 线上踩过哪些静默退化、掉点与崩溃坑 | 注意力漂移、步长虚荣指标、前缀污染、状态机失步 | 官方公告与 GitHub Issue/PR |
| 第 6 章 · Runbook | 上线准入、接受率下滑、ITL 恶化与回滚的处置顺序 | 12 条量化检查项、PromQL 阈值与 120 s 降档 | Prometheus、CLI 核对 |

## 第 1 章 · 投机解码的四条技术路线与无损数学：从独立草稿模型到 EAGLE-3 与原生 MTP

自回归大模型每吐 1 个 Token 都要全量读取百 GB 级权重，使低至中并发解码停在 HBM 带宽斜坡（[AI-09](./09-inference-queueing-kv-memory.md) 第 2 章）。投机解码不改目标权重，而是利用「带宽受限区内，目标模型一次并行验证 $`K+1`$ 个词与验证 1 个词耗时相近」的物理窗口，将串行生成拆成「廉价草稿先猜 $`K`$ 步 + 目标模型并行核验」。

### 1.1 无损拒绝采样的数学契约与工程边界

Leviathan 等人（ICML 2023）[[1]](https://arxiv.org/abs/2211.17192) 与 Chen 等人（2023）[[2]](https://arxiv.org/abs/2302.01318) 独立证明了投机采样的严格分布等价性。设目标分布为 $`p(x \mid x_{<t})`$、草稿分布为 $`q(x \mid x_{<t})`$。每轮草稿自回归提出 $`K`$ 个候选词 $`\tilde{x}_1, \dots, \tilde{x}_K`$ 并保留分布 $`q_1, \dots, q_K`$，随后目标模型对 $`[x_{<t}, \tilde{x}_1, \dots, \tilde{x}_K]`$ 做 1 次因果并行前向，同步算出 $`p_1, \dots, p_{K+1}`$。从 $`i=1`$ 到 $`K`$ 顺序执行修正拒绝采样：

1. **概率比接受**：抽 $`r_i \sim U(0, 1)`$，若 $`r_i < \min(1, p_i(\tilde{x}_i)/q_i(\tilde{x}_i))`$ 则接受 $`\tilde{x}_i`$。
2. **首次拒绝即残差重采并终止**：在第 $`j`$ 位被拒时，丢弃 $`\tilde{x}_j, \dots, \tilde{x}_K`$ 及对应草稿 KV，从归一化残差分布重采 1 词 $`x_j \sim p'_j(x)`$：
   $$p'_j(x) = \frac{\max\left(0,\; p_j(x) - q_j(x)\right)}{\sum_{v \in \mathcal{V}} \max\left(0,\; p_j(v) - q_j(v)\right)}$$
3. **全数通过奖励 1 词**：若 $`K`$ 词全过，直接从 $`p_{K+1}`$ 采 1 个奖励词，本轮共推进 $`K+1`$ 词。

对任意词表项 $`x`$，单步输出总概率为「草稿接受 + 拒绝后残差重采」之和：

$$P(X = x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + \left(1 - \sum_{v} \min(p(v), q(v))\right) \cdot \frac{\max(0, p(x) - q(x))}{\sum_{v} \max(0, p(v) - q(v))} = p(x)$$

这确立两条性质：单位置期望接受率精确等于两分布重合面积 $`\alpha = \sum_x \min(p(x), q(x)) = 1 - D_{\text{TV}}(p, q)`$；精确算术下无论 $`\alpha`$ 多低，输出分布与纯目标模型严格相同。

工程上需区分数学无损与运行时无损。vLLM 官方文档在 Lossless Guarantees 一节指出三类现实边界[[12]](https://docs.vllm.ai/en/stable/features/speculative_decoding/)：其一，目标验证一次输入 $`B(K+1)`$ 词，GEMM/Attention 规约切分异于纯 Decode 的 $`B`$ 词，浮点非结合律会在极近 Logit 处引发零温度分叉（见 [AI-15](./15-quantization-drift-eval-gates.md) 第 2 章）；其二，`rejection_sample_method="fly"`（FLy Verification）基于熵阈值延迟拒绝，官方明示不保持目标分布[[12]](https://docs.vllm.ai/en/stable/features/speculative_decoding/)；其三，草稿槽位回滚、前缀块哈希或混合递归状态稍有缺陷，就会在零报错下破坏语义正确性（第 5.3 节）。

### 1.2 四条草稿路线解剖：独立草稿、Medusa、EAGLE 与原生 MTP

草稿演进围绕同一权衡：压低草稿耗时比 $`c = T_{\text{draft}}/T_{\text{target}}`$ 与显存税，同时拉高 $`\alpha`$。四条主力路线对比如图 2（另有零权重 N-gram / Suffix 匹配兜底）。

![独立草稿吃显存，EAGLE-3 与原生 MTP 成生产主力](assets/23-speculative-decoding-sre/fig-02.svg)

1. **独立草稿模型（Draft-Target）**：同家族小模型作草稿（如 70B + 8B）[[1]](https://arxiv.org/abs/2211.17192)[[2]](https://arxiv.org/abs/2302.01318)，无需额外训练且只需词表一致。但 8B BF16 草稿额外吞掉 14.96 GiB 权重与 32 层 128 KiB/tok 独立 KV（单 Token 有效 KV 涨 40%），草稿比 $`c \approx 0.12`$，还增加双模型同步与词表漂移负担。
2. **Medusa 并行多头（ICML 2024）**：在主模型顶层隐状态并联 $`K`$ 个 MLP 头，一次吐出未来 $`K`$ 步候选并经树注意力核验[[4]](https://arxiv.org/abs/2401.10774)。零草稿自回归与零草稿 KV，但第 $`k`$ 个头看不到第 $`k-1`$ 步真实采样词，步间条件独立导致深步接受率快速滑坡。
3. **EAGLE / EAGLE-2 / EAGLE-3 / EAGLE 3.1**：EAGLE-1（ICML 2024）改为在次顶层特征空间自回归并拼接前步采样词嵌入，复用主模型 `lm_head`[[5]](https://arxiv.org/abs/2401.15077)。EAGLE-2（EMNLP 2024）引入基于草稿置信度的上下文感知动态草稿树[[7]](https://arxiv.org/abs/2406.16858)。EAGLE-3（2025）去掉强绑顶层特征回归约束，融合目标模型多层隐状态并以训练期测试（Training-Time Test）模拟多步自回归，单请求测得最高 6.5× 加速（较 EAGLE-2 约 1.4×），SGLang $`B=64`$ 仍获 1.38× 吞吐[[10]](https://arxiv.org/abs/2503.01840)。2026 年 5 月推出的 **EAGLE 3.1** 针对长上下文「注意力漂移」补入目标隐状态后 FC 归一化与 post-norm 反馈，长窗接受长度较 EAGLE-3 提升最高 2×，在 vLLM 主干保持配置向后兼容[[18]](https://vllm.ai/blog/2026-05-26-eagle-3-1)。
4. **原生多词预测（Native MTP）**：Meta（ICML 2024）证实预训练多词预测兼具质量与加速收益[[6]](https://arxiv.org/abs/2404.19737)。DeepSeek-V3（671B 总参、37B 激活）内置串联因果 MTP 模块（RMSNorm + 拼接投影 + 1 层 Transformer，共享词嵌入与 `lm_head`），技术报告显示第二词接受率稳定 85%–90%、解码提速 1.8×[[9]](https://arxiv.org/abs/2412.19437)。原生 MTP 省去独立草稿维护，但将 1 步共训头递归连猜 $`K \ge 2`$ 步时，远端步因分布偏移衰减较快。
5. **N-gram / Suffix 检索**：直接对输入提示与历史输出做后缀匹配，零权重、零草稿 KV，vLLM 与 SGLang 均已支持 GPU 侧实现[[12]](https://docs.vllm.ai/en/stable/features/speculative_decoding/)[[14]](https://docs.sglang.ai/advanced_features/speculative_decoding.html)，适合代码改写与重复 JSON 字段保底加速。

### 1.3 树验证拓扑、草稿采样与 MoE 亲和性

SpecInfer（ASPLOS 2024）以词元树与定制树注意力掩码一次验证多分支[[3]](https://arxiv.org/abs/2305.09781)。SGLang 通过 `--speculative-num-steps`、`--speculative-eagle-topk` 与 `--speculative-num-draft-tokens` 独立控树深、展宽与剪枝后总验证节点数[[14]](https://docs.sglang.ai/advanced_features/speculative_decoding.html)：低并发下宽树拉高期望接受长度，高并发下树节点线性放大验证算力，故高并发与自适应模式通常收敛回 `topk=1` 链式草稿[[15]](https://docs.sglang.ai/advanced_features/adaptive_speculative_decoding.html)[[16]](https://lmsys.org/blog/2025-07-17-mtp/)。vLLM `--speculative-config` 中 `draft_sample_method` 默认 `greedy`，设为 `probabilistic` 才在随机采样下保留完整草稿分布做比率核验[[12]](https://docs.vllm.ai/en/stable/features/speculative_decoding/)。

稀疏 MoE 对投机解码具有天然亲和性：常规 Decode 低至中并发时每个活跃专家分到的 Token 极少，搬运专家权重极不划算；并行验证把每个专家的单步输入放大 $`K+1`$ 倍，顺带填满专家 GEMM 瓦片，因此 Red Hat 在 `gpt-oss-120B` MoE 上直至 200 并发仍测得 10%–21% 吞吐增益[[17]](https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss)。

## 第 2 章 · 接受率 α、吞吐公式与显存排队动力学：把 AI-09 框架套进投机解码

论文的 3×–6× 加速几乎都测自 $`B=1`$ 与零验证膨胀（$`v=1.0`$）的理想区。把投机解码纳入在线容量规划，需要把接受率公式、GPU 三段 Roofline 与 [AI-09](./09-inference-queueing-kv-memory.md) 的 KV 显存时间面积统一为可复算模型。以下全部数字出自 `python3 calc/23.py`。

### 2.1 接受率 $`\alpha`$、逐位衰减与理想 TPS 上界

独立同分布近似下，每轮核验产出的期望 Token 数（含保底 1 个修正/奖励词）及有效加速比为[[1]](https://arxiv.org/abs/2211.17192)：

$$\mathbb{E}[\tau(\alpha, K)] = 1 + \sum_{i=1}^{K} \alpha^i = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \qquad \text{Speedup}(\alpha, K, c, v) = \frac{\mathbb{E}[\tau(\alpha, K)]}{K \cdot c + v(B, K)}$$

其中 $`c = T_{\text{draft}}/T_{\text{base}}`$、$`v(B, K) = T_{\text{verify}}(B, K+1)/T_{\text{base}}(B)`$，有效吐字间隔 $`\text{ITL}_{\text{eff}} = \text{ITL}_{\text{base}} / \text{Speedup}`$。盈亏临界接受率 $`\alpha_{\min}`$ 满足 $`\mathbb{E}[\tau(\alpha_{\min}, K)] = K c + v`$。在理想区 $`v=1.0`$ 下，`calc/23.py` 给出三类草稿的最优步长 $`K^*`$（上界 12）与理论加速上限：

| 单步接受率 $`\alpha`$ | EAGLE-3 ($`c=0.03`$) $`K^*`$ / 上限 | 原生 MTP ($`c=0.04`$) $`K^*`$ / 上限 | 独立 8B ($`c=0.12`$) $`K^*`$ / 上限 | EAGLE-3 固定 $`K=4`$ | 8B 固定 $`K=4`$ |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 2 / 1.31× | 2 / 1.29× | 1 / 1.16× | 1.27× | 0.96×（倒挂） |
| 0.40 | 3 / 1.49× | 3 / 1.45× | 2 / 1.26× | 1.47× | 1.12× |
| 0.50 | 4 / 1.73× | 3 / 1.67× | 2 / 1.41× | 1.73× | 1.31× |
| 0.60 | 5 / 2.07× | 4 / 1.99× | 3 / 1.60× | 2.06× | 1.56× |
| 0.70 | 7 / 2.60× | 6 / 2.47× | 4 / 1.87× | 2.48× | 1.87× |
| 0.80 | 10 / 3.52× | 9 / 3.28× | 5 / 2.31× | 3.00× | 2.27× |
| 0.85 | 12 / 4.31× | 11 / 3.97× | 7 / 2.64× | 3.31× | 2.51× |
| 0.90 | 12 / 5.48× | 12 / 5.04× | 9 / 3.13× | 3.66× | 2.77× |

![α 从 0.3 升到 0.9，EAGLE-3 理想上限扩至 5.48×](assets/23-speculative-decoding-sre/fig-03.svg)

草稿比 $`c`$ 直接压低上限与抬高盈亏门槛：$`\alpha=0.80`$ 时 EAGLE-3 上限 3.52×，独立 8B 仅 2.31×；$`K=4`$ 盈亏临界 $`\alpha_{\min}`$ 从 0.107 升至 0.327（当高并发将验证膨胀推至 $`v=1.5`$，EAGLE-3 的 $`\alpha_{\min}`$ 亦升至 0.388）。更关键的是，生产递归草稿呈逐位条件衰减 $`\alpha_j = \alpha_1 \gamma^{j-1}`$：

$$\mathbb{E}[\tau_{\text{decay}}] = 1 + \sum_{i=1}^{K} \prod_{j=1}^{i} \alpha_j$$

`calc/23.py` 取 $`\alpha_1=0.85, \gamma=0.88`$（示意）：$`K=3`$ 实际期望 2.90（低于几何 3.19），$`K=5`$ 仅 3.27（低于 4.15），$`K=8`$ 仅 3.36（比 $`K=5`$ 多花 3 步只多捞 0.09 词）。这就是线上链式 $`K`$ 很少超过 3–5 的数学依据。

### 2.2 三段 Roofline 并发拐点：为何高并发与 FP8 会让投机反转

对齐 [AI-09](./09-inference-queueing-kv-memory.md) 与 [AI-15](./15-quantization-drift-eval-gates.md) 参数：Llama 3.1 70B（70.55B 总参：68.45B 线性层、1.05B `lm_head`、80 层、$`H=8{,}192`$、GQA 8 组、词表 128,256；BF16 131.42 GiB / KV 320 KiB/tok；FP8 67.68 GiB / KV 160 KiB/tok）运行在 H100 SXM（BF16 稠密 989 TFLOPS、FP8 稠密 1,979 TFLOPS、HBM3 3.35 TB/s、有效带宽 70%）。`calc/23.py` 将目标验证 $`m = K+1`$ 词拆为三段顺序执行，加 2.0 ms 固定 TP 通信/启动开销与 $`0.25(m-1)`$ ms 投机同步回滚（示意）：

1. **Transformer 线性投影**：浮点 $`2 N_{\text{lin}} B m`$、访存 $`W_{\text{lin}}`$，有效 MFU 45%（W8A8 FP8 计动态缩放取 40%）。
2. **Paged Attention**：浮点 $`4 B m L H S_{\text{ctx}}`$、KV 访存 $`B(S_{\text{ctx}}+m) m_{\text{kv}}`$，有效 MFU 35%。
3. **BF16 `lm_head` 与 FP32 拒绝采样**：按 [AI-15](./15-quantization-drift-eval-gates.md) 规范 `lm_head` 保持 BF16（读 2.10 GB），并读写 $`2 B m V \times 4\text{ B}`$ FP32 Logits（$`B=64, m=5`$ 即达 328 MB）。

在 4K 上下文、EAGLE-3（$`K=4, m=5`$）、漂移接受率 $`\alpha=0.55`$（`AL=2.11`）下扫描并发 $`B`$，对比 BF16 TP=4、同 4 卡 W8A16 FP8（权重带宽减半、Tensor Core 仍为 BF16）与半数卡 W8A8 FP8 TP=2：

| 并发 $`B`$ | BF16 TP=4 基线/投机 (tok/s) | BF16 加速比 (瓶颈) | W8A16 TP=4 基线/投机 (tok/s) | W8A16 加速比 (瓶颈) | W8A8 TP=2 加速比 (瓶颈) |
|---:|---:|---:|---:|---:|---:|
| 1 | 59.0 / 98.6 | 1.67× (Memory) | 104.3 / 154.5 | 1.48× (Memory) | 1.61× (Memory) |
| 8 | 445.4 / 751.7 | 1.69× (Memory) | 792.9 / 1,189.8 | 1.50× (Memory) | 1.63× (Memory) |
| 16 | 837.3 / 1,426.5 | 1.70× (Memory) | 1,499.5 / 2,281.5 | 1.52× (Memory) | 1.65× (Memory) |
| 24 | 1,184.6 / 2,035.7 | 1.72× (Memory) | 2,135.2 / 2,922.6 | 1.37× (Compute) | 1.66× (Memory) |
| 32 | 1,495.3 / 2,588.4 | 1.73× (Memory) | 2,707.3 / 3,212.8 | 1.19× (Compute) | 1.68× (Memory) |
| 48 | 2,026.2 / 3,126.5 | 1.54× (Compute) | 3,703.7 / 3,563.1 | 0.96× (倒挂) | 1.41× (Compute) |
| 64 | 2,462.5 / 3,289.4 | 1.34× (Compute) | 4,535.8 / 3,764.3 | 0.83× (倒挂) | 1.22× (Compute) |
| 80 | 2,828.9 / 3,396.3 | 1.20× (Compute) | 5,242.5 / 3,896.4 | 0.74× (倒挂) | 1.10× (Compute) |
| 96 | 3,140.3 / 3,470.9 | 1.11× (Compute) | 5,821.7 / 3,988.9 | 0.69× (倒挂) | 1.01× (Compute) |
| 112 | 3,408.4 / 3,526.2 | 1.04× (Compute) | 5,938.5 / 4,058.4 | 0.68× (倒挂) | 0.94× (倒挂) |

![并发越过拐点，W8A16 FP8 在 B=48 率先出现投机倒挂](assets/23-speculative-decoding-sre/fig-04.svg)

三点规律直接指导容量配置：第一，$`B=1\text{–}32`$ 处于带宽平台期，多验 4 个草稿几乎不加步时，加速稳定；第二，越过算力拐点后验证耗时与 $`K+1`$ 线性挂钩，而有效产出停在 `AL=2.11`（算力膨胀 2.42×），W8A16 因权重减半而算力屋顶不变，在 $`B=48`$ 率先倒挂（0.96×），$`B=96`$ 净亏 31.5%（即便 $`\alpha=0.75`$，W8A16 在 $`B=96`$ 仍跌至 0.99×），与 UC Berkeley MLSys 2026 的 vLLM + H100 跨并发实测结论一致[[11]](https://arxiv.org/abs/2601.11580)；第三，MagicDec（ICLR 2025）指出长上下文下 KV 读取取代权重成为第一瓶颈，使大并发仍停在带宽斜坡[[8]](https://arxiv.org/abs/2408.11049)——`calc/23.py` 在 W8A16（$`K=4, \alpha=0.65, B=32`$）算得 32K 上下文加速比仍达 1.86×（AI 148.4），高出 4K 同条件（1.42×，AI 259.8）30.8%，前提是草稿自身 KV 保持轻量或稀疏[[8]](https://arxiv.org/abs/2408.11049)。

### 2.3 套用 AI-09 KV 显存池与二次时间面积：显存税与驻留缩短的净容量博弈

按 [AI-09](./09-inference-queueing-kv-memory.md) 第 1.4 节，单请求 KV 显存时间面积 $`A_{\text{KV}} = m_{\text{kv,eff}} \cdot \text{ITL}_{\text{eff}} \cdot (S_{\text{in}} L_{\text{out}} + L_{\text{out}}(L_{\text{out}}+1)/2)`$，稳态到达率上限 $`\lambda_{\max} = M_{\text{KV,net}} / \mathbb{E}[A_{\text{KV}}]`$。投机解码双向拉扯该上限——草稿权重、草稿 KV 与活跃批 Lookahead 预留槽（$`B_{\text{cap}} K m_{\text{kv}}`$）收缩净 KV 池，而有效 ITL 缩短将每条请求的驻留面积压至 $`1/\text{Speedup}`$，净稳态容量倍率为：

$$\text{NetCap} = \frac{M_{\text{KV,net}}}{M_{\text{KV,base}}} \cdot \frac{m_{\text{kv,base}}}{m_{\text{kv,eff}}} \cdot \text{Speedup}(B, \alpha, K)$$

`calc/23.py` 在 4×H100 BF16 TP=4（净 KV 140.58 GiB、输入 1,024 / 输出 1,000、$`B=16, K=4, \alpha=0.78`$，N-gram 取示意 $`\alpha=0.45`$）对账五种路线：

| 投机路线 | 草稿权重税 (GiB) | 净余 KV 池 (GiB) | 单词有效 KV (KiB) | 4K 硬并发上限 | $`B=16`$ 加速比 | 有效 ITL (ms) | KV 面积 (GiB·s) | 稳态上限 $`\lambda_{\max}`$ (req/s) | 净容量倍率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 无投机基线 ($`K=0`$) | 0.00 | 140.58 | 320.0 | 112 | 1.00× | 19.11 | 8.89 | 15.81 | 1.00× |
| N-gram / Suffix ($`K=4`$) | 0.00 | 140.50 | 320.0 | 112 | 1.67× | 11.44 | 5.32 | 26.39 | 1.67× |
| EAGLE-3 头 ($`K=4`$) | 1.60 | 138.90 | 324.0 | 109 | 2.61× | 7.32 | 3.45 | 40.28 | 2.55× |
| 原生 MTP 头 ($`K=4`$) | 1.71 | 138.79 | 324.0 | 109 | 2.58× | 7.40 | 3.49 | 39.82 | 2.52× |
| 独立 8B 草稿 ($`K=4`$) | 14.96 | 125.54 | 448.0 | 71 | 1.79× | 10.66 | 6.95 | 18.07 | 1.14× |

![轻量头让稳态容量涨 2.55×，独立 8B 草稿把并发砍到 71 条](assets/23-speculative-decoding-sre/fig-05.svg)

独立 8B 草稿把 4K 硬并发上限从 112 砍到 71（-36.6%），净稳态容量仅多 14%，遇重尾突发会更早撞上 [AI-09](./09-inference-queueing-kv-memory.md) 的 RECOMPUTE 悬崖；EAGLE-3 与原生 MTP 仅让出 3 条并发，却将 KV 时间面积从 8.89 压至 3.45–3.49 GiB·s，净容量扩大 2.52×–2.55×。此外，混批引擎开 Chunked Prefill 时，每步 `--max-num-batched-tokens` 需先扣掉 Decode 的 $`B(K+1)`$ 验证槽位（$`B=64, K=4`$ 占 320 槽）；若总预算停在 `512`，剩余给新提示的预算从 448 缩至 192，会被动拉长 TTFT，混批开启投机时建议将分块预算同步调至 ≥ 2,048。

## 第 3 章 · 生产化治理：自加速成本、温度与长窗衰减及在线漂移监控

生产流量在一天内横跨代码补全、高温度闲聊、长上下文 Agent 与系统提示改版。缺乏自加速成本核算、逐位漂移监测与自动降档的投机池，会在流量切换后静默吞噬算力。

### 3.1 温度、领域与长上下文下的接受率衰减

由 $`\alpha = 1 - D_{\text{TV}}(p, q)`$，生产衰减源于三类机制：第一，采样温度升高（`temperature=0.7–1.0`）把目标分布摊平为多峰长尾，草稿与目标在次优词的概率差直接推高 $`D_{\text{TV}}`$，通常令 $`\alpha`$ 较贪心下滑 10–25 个百分点，非默认 `top_p` / `repetition_penalty` 进一步放大支撑集错位；第二，领域与模板偏移——代码、SQL、JSON 具强局部确定性（$`\alpha \approx 0.75\text{–}0.88`$），一旦混入未适配的垂域术语或新版 Tool Call 模板，$`\alpha`$ 常跌至 0.40–0.55；第三，长上下文 Attention Drift 与递归失配——高层融合特征失衡叠加未归一化残差导致草稿在深步偏离 Sink Token[[18]](https://vllm.ai/blog/2026-05-26-eagle-3-1)，1 步共训 MTP 在多步递归调用中同样出现逐位滑坡。

### 3.2 自加速成本与每百万 Token 经济学

每轮验证为 $`K+1`$ 个候选付出目标算力却只留用 $`\mathbb{E}[\tau]`$ 词，验证浪费比例与单有效 Token 算力膨胀（衔接 [AI-19](./19-ai-finops-unit-economics.md)）为：

$$\text{WasteFrac} = \frac{K + 1 - \mathbb{E}[\tau]}{K + 1}, \qquad \text{FLOP}_{\text{inflation}} = \frac{\text{FLOPs}_{\text{verify}}(K+1) + \text{FLOPs}_{\text{draft}}(K)}{\text{FLOPs}_{\text{base}}(1) \cdot \mathbb{E}[\tau]}$$

`calc/23.py` 在 4×H100 W8A16（14.00 美元/小时示意、$`B=48, K=4, S_{\text{ctx}}=4{,}096`$，无投机基线 3,703.7 tok/s 即 1.05 美元/百万输出 Token）扫描 $`\alpha`$：

| 接受率 $`\alpha`$ | 期望 AL | 验证浪费 | 算力膨胀 | 投机吞吐 (tok/s) | 相对加速 | 每百万 Token 成本（美元） | 成本变化 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.90 | 4.10 | 18.1% | 1.25× | 6,914.0 | 1.87× | 0.56 | -46.4% |
| 0.80 | 3.36 | 32.8% | 1.52× | 5,675.6 | 1.53× | 0.69 | -34.7% |
| 0.70 | 2.77 | 44.5% | 1.84× | 4,682.0 | 1.26× | 0.83 | -20.9% |
| 0.60 | 2.31 | 53.9% | 2.21× | 3,892.7 | 1.05× | 1.00 | -4.9% |
| 0.50 | 1.94 | 61.3% | 2.64× | 3,271.2 | 0.88× | 1.19 | +13.2% |
| 0.40 | 1.65 | 67.0% | 3.10× | 2,785.1 | 0.75× | 1.40 | +33.0% |
| 0.30 | 1.43 | 71.5% | 3.58× | 2,406.1 | 0.65× | 1.62 | +53.9% |

![B=48 下 α 跌破 0.55，百万 Token 成本反涨至 1.62 美元](assets/23-speculative-decoding-sre/fig-06.svg)

$`B=48`$ 下 $`\alpha=0.60`$ 已贴近盈亏带；跌至 0.50 时算力膨胀 2.64×、成本反贵 13.2%，跌至 0.30 贵 53.9%。对比稳健区：Red Hat 在 H200（41.62 美元/小时）SWE-bench 100 并发下借 EAGLE-3 将吞吐从 2,620.89 提至 3,250.07 tok/s，单百万输出 Token 从 4.41 美元降至 3.56 美元（省 19.4%）[[17]](https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss)。同时，首步拒绝时本轮仅吐 1 词却付整轮壁钟耗时（W8A16 $`B=64, K=4`$ 单步达 35.88 ms，为基线 14.11 ms 的 2.54×），连续拒绝会顶破 [AI-13](./13-llm-slo-token-rate-limiting.md) 的 P99 ITL SLO，故验收需同步盯紧 P95/P99 ITL。

### 3.3 逐位接受率遥测与序贯漂移检出：Wald SPRT 与 Page CUSUM

按位置拆分接受率可迅速区分「首步失配（模板/前缀故障）」与「深步衰减（$`K`$ 偏大/长窗漂移）」。vLLM 官方导出 Counter 指标 `vllm:spec_decode_num_accepted_tokens_per_pos` 与 `vllm:spec_decode_num_verified_tokens_per_pos`（Prometheus 抓取时自动加 `_total` 后缀）[[13]](https://docs.vllm.ai/en/stable/usage/metrics/)，SGLang 导出实时 Gauge 指标 `sglang:spec_num_steps` 与 `sglang:spec_num_draft_tokens`[[24]](https://docs.sglang.io/docs/references/production_metrics)：

```promql
# 1. 各位置 1m 滑动累计接受率 S_i（即 P(accepted > i)，非相邻步条件接受率；首步跌查模板/缓存，深步跌减 K）
sum by (instance, position) (rate(vllm:spec_decode_num_accepted_tokens_per_pos_total[1m]))
/ clamp_min(sum by (instance, position) (rate(vllm:spec_decode_num_verified_tokens_per_pos_total[1m])), 1e-6)

# 2. 平均接受长度 AL = 1 + 总接受草稿词 / position="0" 核验轮次
1 + sum by (instance) (rate(vllm:spec_decode_num_accepted_tokens_per_pos_total[1m]))
  / clamp_min(sum by (instance) (rate(vllm:spec_decode_num_verified_tokens_per_pos_total{position="0"}[1m])), 1e-6)

# 3. 伪满率崩溃前兆：接受率异常锁死 > 0.995（防 #40756 异常满率崩溃）
(sum by (instance) (rate(vllm:spec_decode_num_accepted_tokens_per_pos_total[30s]))
 / clamp_min(sum by (instance) (rate(vllm:spec_decode_num_verified_tokens_per_pos_total[30s])), 1e-6)) > 0.995
```

为避免反复偷看固定窗口拉爆误报（[AI-15](./15-quantization-drift-eval-gates.md) 第 3 章、[CTL-15](https://zyaochen.github.io/sre-control/15-canary-sequential-testing/)），`calc/23.py` 针对 $`\alpha_0=0.78 \to \alpha_1=0.62`$（$`K=3`$ 下 `AL 2.863 → 2.243`）给出两套序贯检出器：

- **Wald 伯努利 SPRT**：接受增量 $`\ln(\alpha_1/\alpha_0) = -0.2296`$、拒绝增量 $`\ln((1-\alpha_1)/(1-\alpha_0)) = +0.5465`$；1% 误报、5% 漏报对应 $`\ln A = 4.554, \ln B = -2.986`$。理论期望 63.9 词，4,000 次蒙特卡洛复算实测均值 67.3 词（$`B=16, K=3`$ 约 1.4 步）、功效 95.85%、误报 0.77%。
- **Page 下侧 CUSUM**：每步聚合 $`B=16`$ 条序列批均值 $`\overline{\text{AL}}_t`$（标准误 0.307，偏移 $`2.02\sigma`$），递推 $`S_t = \max(0, S_{t-1} + (\mu_0 - \overline{\text{AL}}_t)/\sigma_{\bar{x},0} - k)`$。取 $`k=0.50, h=6.0`$，2,000 次仿真得 `ARL1 = 4.64` 步（约 0.12 s）、健康 `ARL0 = 2,266.3` 步。对耗时数小时的慢漂移（如 #41838），按分钟聚合帧喂入同套 CUSUM 可在首小时即捕获（推断，依据是 CUSUM 对持续小偏移的累积特性）。

![SPRT 67 个草稿词抓漂移，CUSUM 4.6 步触发降档](assets/23-speculative-decoding-sre/fig-07.svg)

### 3.4 动态步长控制与自适应验证

2026 年主流引擎已提供原生动态步长调节：SGLang 的 Adaptive Speculative Decoding（面向 `EAGLE`/`EAGLE3` 且 `topk=1`）通过 `AdaptiveSpeculativeParams`（EMA 策略）、分并发档位的 `SpecRuntimeState` 与 `AdaptiveController` 按实时批大小与接受长度动态改写 `speculative_num_steps` 与 `speculative_num_draft_tokens`[[15]](https://docs.sglang.ai/advanced_features/adaptive_speculative_decoding.html)；vLLM 通过 `--speculative-config` 中 `"enable_adaptive_verification": true`（始于 PR #47808 的 DSpark 置信度裁剪，后续扩展至 EAGLE/MTP 在线接受率估计器与 Suffix 统计）按估计生存概率逐请求裁剪验证预算[[12]](https://docs.vllm.ai/en/stable/features/speculative_decoding/)。控制器侧配套迟滞防抖：当 `CUSUM >= 6.0` 或本地并发越过 $`0.85 \cdot B_{\text{cross}}`$ 时立即步降一档（$`K: 4 \to 2 \to 1 \to 0`$），待并发回落至 $`0.70 \cdot B_{\text{cross}}`$ 且连续 60 s 实测 $`\hat{\alpha} \ge \alpha_{\min} + 0.10`$ 再逐级回升，退回 $`K=0`$ 无需重启进程。

## 第 4 章 · 跨层耦合：PD 分离、Prefix-Aware 前缀路由与 FP8/FP4 量化交互

在线集群同时叠加 PD 分离（[AI-10](./10-prefill-decode-disaggregation.md)）、前缀路由（[AI-11](./11-kv-cache-prefix-routing.md)）与 FP8/FP4 量化（[AI-15](./15-quantization-drift-eval-gates.md)），投机解码与三层深度耦合。

### 4.1 与 PD 分离的耦合：池配比偏移、RDMA 传输与混合批填充

1. **P:D 重配比算术**：PD 集群稳态要求 Prefill 与 Decode 请求吞吐平衡（[AI-10](./10-prefill-decode-disaggregation.md)）。原集群按 1:3（32 卡即 8P:24D）配平时，若 Decode 池借投机提速 $`S_D`$ 而配比不动，Prefill 成为木桶使整群增益锁死 1.00×。重配平后的最优 P 池占比与整群增益为 $`r_P' = (r_{P,0} S_D)/(r_{P,0} S_D + r_{D,0})`$、$`G_{\text{cluster}} = 1/(r_{P,0} + r_{D,0}/S_D)`$，`calc/23.py` 算得：

| Decode 加速 $`S_D`$ | 最优 P 占比 | 最优 D 占比 | 32 卡配比 | 重配后整群增益 | 不重配 (8P:24D) |
|---:|---:|---:|---|---:|---:|
| 1.0×（基线） | 25.0% | 75.0% | 8P : 24D | 1.00× | 1.00× |
| 1.3× | 30.2% | 69.8% | 10P : 22D | 1.21× | 1.00× |
| 1.6× | 34.8% | 65.2% | 11P : 21D | 1.39× | 1.00× |
| 1.8×（MTP） | 37.5% | 62.5% | 12P : 20D | 1.50× | 1.00× |
| 2.0×（EAGLE-3） | 40.0% | 60.0% | 13P : 19D | 1.60× | 1.00× |
| 2.5× | 45.5% | 54.5% | 15P : 17D | 1.82× | 1.00× |

![Decode 提速 1.8× 后不调 P:D 配比，整群吞吐卡死 1.00×](assets/23-speculative-decoding-sre/fig-08.svg)

2. **RDMA 传输载荷**：8,192 Token 提示在 70B BF16 下目标 KV 占 2,560.0 MiB；EAGLE-3 仅传末尾 Token 3 层融合隐状态仅 48.0 KiB，即使连传 1 层草稿 KV 也只增 32.0 MiB（+1.25%）；若把独立 8B 草稿的 32 层 KV 经 RDMA 搬运，则额外追加 1,024.0 MiB（+40.0%），易触发传输拥塞与租约过期（[AI-10](./10-prefill-decode-disaggregation.md)）。
3. **D 节点混合批填充与工业界实测**：PD 交接的新请求首步无草稿词（步长 1），与在途 $`1+K`$ 词请求混批会破坏全 CUDA Graph。vLLM PR #45237（2026-06-25 合入）通过在 D 节点对新请求填充虚拟投机槽位消除混合批退化[[22]](https://github.com/vllm-project/vllm/pull/45237)。SGLang（2025-07）在 DeepSeek-V3 上联跑 MTP + EP + PD 分离：16×H200 小规模（每 rank 2 并发、65K/4K）下，基线 51.0 tok/s/rank，单开 Overlap 60.4（+20.4%），3 词 MTP 达 81.5（+59.8%、AL 2.18），4 词 MTP 达 82.0（+60.8%、AL 2.44）；128×H200 大规模（4P:12D、128 并发/rank、2K/100）用 `topk=1, step=1, draft_token_num=2` 仍获 +14.2% 输出吞吐[[16]](https://lmsys.org/blog/2025-07-17-mtp/)。

### 4.2 与 KV 缓存及 Prefix-Aware 路由的交互

前缀复用（APC / RadixAttention，[AI-11](./11-kv-cache-prefix-routing.md)）降 TTFT、投机解码降 ITL，两者在状态机上存在三处敏感点：第一，混合架构（全注意力 + Mamba/GDN 递归层）的递归块存的是不可重算的压缩终态，前缀命中边界若忽略投机回退边距 `drop_eagle_block`，会损坏递归状态并借共享哈希扩散至后续请求（见第 5.3 节 #43559[[20]](https://github.com/vllm-project/vllm/issues/43559)）；第二，高热前缀并发预填充若在 GPU 写完 KV 前提前提交块哈希，同批后序请求命中幽灵块会缓慢污染草稿 KV（见第 5.2 节 #41838[[19]](https://github.com/vllm-project/vllm/issues/41838)）；第三，前缀亲和路由的热键倾斜会把热点副本并发推至整群均值的 3–4 倍，若步长控制未下沉到单实例本地，热点副本会在高峰率先发生投机倒挂并拖垮全站 P99 ITL。

### 4.3 与 FP8 / FP4 量化的相互作用：低并发乘数红利与拐点前移

实测表明 W8A8-FP8 对接受率折损极小（通常 0–3pp），核心禁忌是误量化 `lm_head` 或草稿与目标分布失配（[AI-15](./15-quantization-drift-eval-gates.md)）。性能上两者呈「低并发乘数叠加、高并发拐点前移」。`calc/23.py` 在 70B（4K、EAGLE-3 $`K=4`$，BF16 $`\alpha=0.78`$、FP8 取微降 3pp $`\alpha=0.75`$）对比单卡吞吐（tok/s/GPU）：

| 并发 $`B`$ | BF16 TP=4 基线 (spec 增益) | W8A16 TP=4 基线 (spec 增益) | W8A8 FP8 TP=2 基线 → 投机 | FP8 TP=2+投机 相对 BF16 基线 | FP8 TP=2+投机 ITL (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 14.7 (2.56×) | 26.1 (2.14×) | 29.1 → 67.7 (2.33×) | 4.60× | 7.4 |
| 8 | 111.4 (2.59×) | 198.2 (2.17×) | 219.9 → 517.3 (2.35×) | 4.65× | 7.7 |
| 16 | 209.3 (2.61×) | 374.9 (2.20×) | 413.7 → 984.1 (2.38×) | 4.70× | 8.1 |
| 32 | 373.8 (2.65×) | 676.8 (1.72×) | 739.7 → 1,792.6 (2.42×) | 4.80× | 8.9 |
| 48 | 506.5 (2.36×) | 925.9 (1.39×) | 1,003.3 → 2,040.1 (2.03×) | 4.03× | 11.8 |
| 64 | 615.6 (2.05×) | 1,133.9 (1.20×) | 1,220.4 → 2,149.9 (1.76×) | 3.49× | 14.9 |
| 96 | 785.1 (1.69×) | 1,455.4 (0.99× 倒挂) | 1,558.4 → 2,272.5 (1.46×) | 2.89× | 21.1 |

低至中并发（$`B=1\text{–}32`$）下，半数卡的 W8A8 FP8 + EAGLE-3 单卡产出达 BF16 基线的 4.60×–4.80×、ITL 压在 7.4–8.9 ms；而在 W8A16 FP8 或 Blackwell NVFP4 下，纯 Decode 基线步时极短，未量化 BF16 草稿/头的固定开销占比迅速放大，拐点显著前移，高并发更需要动态关闭。

### 4.4 四维组合发布门禁

投机缺陷多藏在特性组合边界，发布前在 `VLLM_BATCH_INVARIANT=1` 沙箱执行四项门禁（对接 [AI-15](./15-quantization-drift-eval-gates.md) Golden Eval 与 100% 异步影子）：

```bash
# 1. 四组合（plain / APC / Spec / Spec+APC）叠加推理链与 JSON Schema 回归（偏差 <= 0.5pp）
vllm serve /models/Target-70B-FP8 \
  --tensor-parallel-size 2 --kv-cache-dtype fp8_e4m3 \
  --enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 2048 \
  --speculative-config '{"method":"eagle3","model":"/models/Target-70B-EAGLE3","num_speculative_tokens":3,"enable_adaptive_verification":true}'

# 2. 6 小时高热前缀并发浸泡（BS=4/16）：拦截 AL 每小时衰减 > 1.5% 或累计 > 5%
# 3. B=1..96 扫频标定 B_cross：确认动态步降下全并发段吞吐与 P99 ITL 不劣于无投机基线
```

## 第 5 章 · 典型故障与厂商公告：长窗注意力漂移、前缀缓存污染、状态机失步与高并发倒挂

说明：截至 2026 年 12 月，尚无大型托管模型供应商发布将全站级中断直接归因于投机解码的公开事故复盘（`【公开事故】`）；已披露的生产问题集中在厂商工程通告与主流开源引擎缺陷审计，共同特征是进程常返 HTTP 200 却悄悄出现接受长度滑落、吞吐倒挂、文法失效或准确率下跌。本章收录 1 组厂商工程公告、2 组 2026 年开源生产审计与 1 组 `calc/23.py` 机制推演。

### 5.1 【厂商公告】vLLM / EAGLE 3.1 注意力漂移修复（2026 年 5 月）与 Red Hat `gpt-oss-120B` 步长倒挂实证（2026 年 4 月）

1. **vLLM / EAGLE 3.1 解决长上下文注意力漂移（2026-05-26）**：EAGLE、vLLM 与 TorchSpec 团队联合披露，EAGLE-3 遇长上下文、换对话模板或分布外系统提示时接受长度明显退化[[18]](https://vllm.ai/blog/2026-05-26-eagle-3-1)。根因是「注意力漂移」：高层目标隐状态压过低层特征令融合输入失衡，未归一化残差路径使隐状态幅值随步数膨胀，草稿在深步把注意力从 Sink Token 移向自身生成词[[18]](https://vllm.ai/blog/2026-05-26-eagle-3-1)。EAGLE 3.1 加入目标隐状态后 FC 归一化与 post-norm 反馈，在长上下文下取得最高 2× 于 EAGLE-3 的接受长度，已合入 vLLM 主干并兼容现有 EAGLE-3 权重[[18]](https://vllm.ai/blog/2026-05-26-eagle-3-1)。
2. **Red Hat AI 实证 `gpt-oss-120B` 步长虚荣指标（2026-04-16）**：Red Hat Developer 在 H200-141GB（vLLM v0.13.0、前缀缓存开启、至 200 并发）系统评测 `openai/gpt-oss-120b`（MXFP4 MoE）+ EAGLE-3[[17]](https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss)。ShareGPT 调参结果如下：2 草稿词平均接受率 45.4%、AL 1.91、峰值吞吐 2,480 tok/s；3 草稿词接受率 35.6%、AL 2.07、峰值吞吐 2,574 tok/s（较基线 2,024 升 27.2%）；4 草稿词接受率 28.3%、AL 升至 2.13，峰值吞吐却反跌 13% 至 2,240 tok/s，几何均值降 8%、P95 ITL 恶化 7.6%[[17]](https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss)。选定 3 草稿词甜区后，SWE-bench 100 并发峰值输出从 2,620.89 提至 3,250.07 tok/s，单百万输出成本由 4.41 美元降至 3.56 美元（-19.4%）[[17]](https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss)。

### 5.2 【公开事件·审计报告】vLLM Issue #41838（2026 年 5 月）：EAGLE-2/3 叠加前缀缓存致 12 小时接受长度单调滑落 22%

2026 年 5 月 6 日，生产团队在 vLLM 提交 Issue #41838：4×H200（TP=4、vLLM 0.17.1 V1、开启 `--enable-prefix-caching`、10–20 RPS、约 60 类平均 30K 提示词，5 类热点占 50% 流量）跑 EAGLE-2/3 时，TTFT 与缓存命中率平稳，AL 却数小时单调下滑且永不自愈，唯重启复原[[19]](https://github.com/vllm-project/vllm/issues/41838)。

10K 提示集 6–12 小时受控复现（FP8 权重/激活/KV + EAGLE-3、`num_speculative_tokens=5`）定位了证据链[[19]](https://github.com/vllm-project/vllm/issues/41838)：`BS=1` 连续 6 小时零退化（AL 4.49 → 4.51）；`BS=4` 下 AL 由第 1 小时 4.47 跌至第 2 小时 4.34、第 4 小时 4.10、第 6 小时 3.91（-13%），第 12 小时跌至 3.49（-22%）；关 `--async-scheduling` 依旧退化，换 TensorRT-LLM 或关 `--enable-prefix-caching` 立刻稳定，且运行期调 `reset_prefix_cache` 清 KV 块即不重启复原[[19]](https://github.com/vllm-project/vllm/issues/41838)。社区在 PR #42359（未合入主干，2026-10-12 因无活动自动关闭）中定位出「幽灵块」竞态：`FullAttentionManager.cache_blocks()` 在 GPU 写入 KV 前即把前缀哈希提交进共享 `BlockPool`，同调度步并发命中热前缀的请求可能读到未落盘块[[19]](https://github.com/vllm-project/vllm/issues/41838)。报告方实测原生 vLLM 0.19.1 仍退化，本地合入 #42359 补丁后 24 小时无退化；随后升级至 vLLM 0.21 在未打 #42359 补丁的情况下亦不再复现（该 Issue 于 2026-12-09 因长期无活动自动关闭）[[19]](https://github.com/vllm-project/vllm/issues/41838)。

### 5.3 【公开事件·审计报告】vLLM MTP 生产组合缺陷三联审计（Issue #43559、#34650 与 #40756，2026 年 2–8 月）

1. **MTP + 前缀缓存致混合模型静默掉点 ~20%（#43559 / PR #48361）**：vLLM 0.21.0 单卡 H20 跑微调 `Qwen3.6 35B-A3B` 在 13 类 2,600 条标注分类集上呈现清晰 2×2 矩阵——plain、单开 APC、单开 MTP（`k=2`）三组准确率均持平（约 94%），唯独 MTP + APC 同开跌约 20% 且零报错；社区随后在 `tool-eval-bench`（约 90% → 50%）、`Qwen3.6-27B` 与 GB200 `Nemotron-3-Super-120B` 复现[[20]](https://github.com/vllm-project/vllm/issues/43559)。经社区拆解，问题涉及两条路径：PR #49502（2026-07-27 合入）与回归测试 PR #48361（同日合入）在 Mooncake KV Connector 的前缀查表路径补入 `MambaSpec` 守卫，而针对单机 `MambaManager.find_longest_cache_hit` 忽略投机回退边距 `drop_eagle_block` 的修复 PR #48375 截至 2026 年 12 月仍未合入（#43559 已于 2026-08-06 关闭），核心机理均为不可重算的递归状态被破坏后借前缀哈希传染后续请求[[20]](https://github.com/vllm-project/vllm/issues/43559)。
2. **MTP + 推理链 + JSON Schema 漏检 `</think>`（#34650 / PR #44993）**：MTP 联用 `--reasoning-parser` 与 `json_schema` 时，`_update_after_schedule()` 在前向之前预加了「主词 + 投机词」到 `num_computed_tokens`，导致执行后 `StructuredOutputManager.should_advance()` 按 `all_token_ids[num_computed_tokens:]` 切片永远为空 `[]`，漏检 `</think>` 且思维链后输出完全失去 JSON 文法约束[[21]](https://github.com/vllm-project/vllm/issues/34650)。PR #44993 于 2026 年 7 月 23 日合入、改传实际新产出 `new_token_ids` 后修复[[21]](https://github.com/vllm-project/vllm/issues/34650)。
3. **FP8 + MTP 长上下文伪 100% 接受率崩溃（#40756，截至 2026 年 12 月仍开放）**：vLLM 0.19.1（TP=4）跑 `Qwen3.6-27B-FP8` + MTP（`num_spec_tokens=5`）在累计 ~26K Token 且输出超 1,200 词后全组 worker 报 `CUDA error: an illegal memory access` 崩溃；崩溃前指标反常锁死在 `Mean acceptance length: 6.00`、`Avg Draft acceptance rate: 100.0%`（注：崩溃转储中 `scheduled_spec_decode_tokens` 全为 `-1`，后续社区复核指出这是异步调度下真实草稿驻留 GPU 时的正常 CPU 占位符，并非故障本身；报告方确认升级 vLLM 0.20.0 后原复现消失，而后续 v0.26–0.27 在 FlashInfer 后端上的同类崩溃由 PR #64165 于 2026-11-11 合入修复）[[23]](https://github.com/vllm-project/vllm/issues/40756)。

### 5.4 【示意】4×H100 W8A16 70B 集群遭遇并发波峰与高温闲聊漂移：自加速倒挂与步降推演

以下为按机制构造的示意场景，数字为算例（`calc/23.py` 第 8 节）。4×H100（TP=4、W8A16 FP8 权重与 FP8 KV）运行 Llama 3.1 70B + EAGLE-3（4K 上下文），对照组静态锁定 `K=4`，护栏组接入 Page CUSUM 与并发感知步降控制器，全天经历四阶段：

| 阶段 | 并发 $`B`$ | $`\alpha`$ | 无投机基线 (tok/s · ITL) | 固定 $`K=4`$ (tok/s · 倍数 · ITL · 浪费) | 自适配步降 $`K^*`$ (tok/s · 倍数 · ITL) |
|---|---:|---:|---:|---:|---:|
| T1 晨间代码稳态 | 8 | 0.80 | 792.9 · 10.09 ms | 1,895.2 · 2.39× · 4.22 ms · 32.8% | $`K=4`$: 1,895.2 · 2.39× · 4.22 ms |
| T2 午间并发爬升 | 32 | 0.65 | 2,707.3 · 11.82 ms | 3,844.9 · 1.42× · 8.32 ms · 49.5% | $`K=2`$: 4,737.1 · 1.75× · 6.76 ms |
| T3 峰值+高温漂移 | 64 | 0.45 | 4,535.8 · 14.11 ms | 3,183.3 · 0.70× · 20.10 ms · 64.3% | $`K=1`$: 5,231.1 · 1.15× · 12.23 ms |
| T4 过载+模板失配 | 96 | 0.30 | 5,821.7 · 16.49 ms | 2,693.6 · 0.46× · 35.64 ms · 71.5% | $`K=0`$: 5,821.7 · 1.00× · 16.49 ms |

![突发叠加漂移时固定 K=4 跌至 0.46×，自适配步降保住基线](assets/23-speculative-decoding-sre/fig-09.svg)

晨间 T1 固定 $`K=4`$ 获 2.39× 与 4.22 ms ITL；午间 T2 并发爬至 32 时静态配置已比最优 $`K=2`$ 少产出 892 tok/s；下午 T3 峰值与高温闲聊叠加令 $`\alpha`$ 滑至 0.45，固定 $`K=4`$ 浪费 64.3% 验证算力、吞吐反跌至基线 0.70×（ITL 20.10 ms）并推高排队；T4 模板失配把 $`\alpha`$ 压到 0.30，静态池吞吐塌陷至 0.46×（2,693.6 tok/s、ITL 35.64 ms、浪费 71.5%）。自适配对照组经 CUSUM 4.6 步捕获偏移，按 $`K: 4 \to 2 \to 1 \to 0`$ 平滑步降，在 T3 仍守住 1.15×、T4 切回纯 Decode 保住 5,821.7 tok/s 与 16.49 ms ITL。

## 第 6 章 · Runbook：投机解码上线准入、接受率排障与组合回滚清单

以下 12 条检查项用于上线准入、漂移监控与排障止损；显存、拐点与统计阈值先运行 `python3 calc/23.py` 复算校准。

- [ ] **1. 核算草稿显存税与 4K 硬并发折损**：跑 `python3 calc/23.py` 比对启动日志 `GPU KV cache size`。独立草稿导致净 KV 池缩水超 15% 或 4K 并发折损超 20%（如 70B+8B 由 112 降至 71）时，改用 EAGLE-3/3.1 或原生 MTP，守住 [AI-09](./09-inference-queueing-kv-memory.md) 抢占安全缓冲。
- [ ] **2. 扫频标定真实并发拐点 $`B_{\text{cross}}`$ 与最优步长 $`K^*`$**：在目标卡型、精度与上下文下压测 $`B \in \{1, 8, 16, 32, 48, 64, 96\}`$ 及 $`K \in \{2, 3, 4, 5\}`$，以输出吞吐和 P95/P99 ITL 联合定 $`K^*`$（不追 AL 虚荣指标，防第 5.1 节 $`K=3\to 4`$ 吞吐降 8%–13%），记录 `Speedup < 1.05x` 的临界并发作降档红线。
- [ ] **3. 跑完四维组合正确性回归（plain / APC / Spec / Spec+APC）**：在 `VLLM_BATCH_INVARIANT=1` 沙箱叠加 `--reasoning-parser`、`json_schema` 与满 `max_model_len` 捞针；任一组合准确率或格式通过率较 plain 跌超 0.5pp 即拦截发布（专防 #43559 与 #34650）。
- [ ] **4. 执行 6 小时高热前缀并发浸泡测试**：以线上真实热点前缀复用率（建议 ≥50%、$`B \ge 4`$）连续压测 6 小时，记录每小时 AL 均值；每小时跌超 1.5% 或 6 小时累计跌超 5%（第 5.2 节 #41838）即升级至社区验证不再复现的版本（如 vLLM ≥ 0.21）或隔离前缀缓存。
- [ ] **5. 核验无损验证器、草稿采样与词表哈希**：审计 `--speculative-config` / SGLang 启动参数，确认严守分布业务使用 `rejection_sample_method="standard"`（未误启有损 `fly`），高温度多样化业务评估 `draft_sample_method="probabilistic"`，核对草稿与目标词表 SHA-256 一致。
- [ ] **6. 部署逐位接受率与双向异常告警**：接入第 3.3 节 PromQL 监控 `vllm:spec_decode_num_accepted_tokens_per_pos_total / verified_tokens_per_pos_total`（各位置累计接受率；SGLang 同步监控 Gauge 指标 `sglang:spec_num_steps` 与 `sglang:spec_num_draft_tokens`）。双向告警：首位置接受率连续 2 分钟低于 `alpha_min + 0.08` 报漂移；整体接受率突跳 `> 0.995` 持续 30 s 立即查崩溃前兆（防 #40756 异常满率后全卡崩溃）。
- [ ] **7. 用 SPRT / Page CUSUM 联动本地自适应步长**：停用周期性重复 $`z`$ 检验，按 `python3 calc/23.py` 标定 Wald SPRT（`ln_A=4.554, ln_B=-2.986`）或下侧 CUSUM（`k=0.50, h=6.0`）；SGLang 开 Adaptive 模式（`EAGLE`/`EAGLE3` + `topk=1`），vLLM 评估 `enable_adaptive_verification=true`，确保单副本热点超 $`0.85 B_{\text{cross}}`$ 本地步降至 $`K=0`$。
- [ ] **8. 复核混批 Chunked Prefill 预算**：混批实例同时开分块预填充与投机解码时，确认 `--max-num-batched-tokens >= max(2048, 2 * B_target * (K + 1))`；若开启投机后 TTFT P99 涨超 30%，调大预算或迁往 PD 分离池。
- [ ] **9. PD 分离同步重算 P:D 配比并校验 D 节点填充**：按 $`r_P' = (r_{P,0} S_D)/(r_{P,0} S_D + r_{D,0})`$ 重调卡数（如 1.8× 下 32 卡 8P:24D → 12P:20D），核实 D 节点含混合批投机填充（如 vLLM PR #45237）且 RDMA 不跨机传输独立 8B 级草稿 KV。
- [ ] **10. FP8 / NVFP4 叠加投机重测拐点并保 `lm_head`**：切换权重量化后核查 `lm_head` 保 BF16、重跑第 2 项扫频并下调高并发降档线（W8A16 拐点约缩半），同时过 [AI-15](./15-quantization-drift-eval-gates.md) 满窗 FP8 KV 两级累加门禁。
- [ ] **11. 线上接受率缓跌 5 分钟二分定界**：① 按租户与采样温度分桶，确认是否上游模板或流量切换；② 在单台金丝雀调用 `reset_prefix_cache`（或临时关前缀缓存），若 AL 立刻回弹即命中 #41838/#43559 缓存污染；③ 查逐位接受率，仅远端步跌则降 `num_speculative_tokens` 1–2 档，首步即跌查草稿版本或长窗 Attention Drift（评估升级 EAGLE 3.1）。
- [ ] **12. 保留无投机温备与 120 s 一键退回 $`K=0`$**：发布新草稿、MTP 引擎或量化组合期间保留纯 Decode 温备池 24 小时；触发吞吐倒挂、P99 ITL 违约、JSON 哨兵报警或 CUDA 非法访存时 120 s 内切回 $`K=0`$，不要在异常态下靠加大 $`K`$ 补救。

## 延伸阅读

- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：三段 Roofline 与 KV 显存时间面积算术底座。
- 📎 [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)：PD 配比平衡与 RDMA KV 传输拥塞治理。
- 📎 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)：前缀块哈希与热键倾斜对热点副本并发的放大。
- 📎 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md)：将单步拒绝导致的 P99 ITL 尖刺纳入流式 SLO。
- 📎 [AI-15｜模型网关与治理｜量化、推理引擎升级与线上质量漂移：FP8/INT4 数值退化、非确定性复现与发布评测门禁](./15-quantization-drift-eval-gates.md)：FP8/INT4 显存累加边界、批不变性与 Golden Eval / 影子门禁。
- 📎 [AI-16｜模型网关与治理｜语义缓存、结构化输出与长上下文护栏：命中率与误召回权衡、文法约束开销与 OOM 拦截](./16-semantic-cache-structured-output.md)：结构化输出状态机与推理链边界治理。
- 📎 [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md)：Goodput 导向的单位 Token 成本拆解。
- 📎 [CTL-15｜变更控制｜金丝雀的统计判定：样本量与功效、SPRT 与 mSPRT 序贯检验、多重比较与偷看问题](https://zyaochen.github.io/sre-control/15-canary-sequential-testing/)：Wald SPRT 与序贯检验统计证明。
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)：推理遥测指标与请求级追踪约定。

## 参考文献

[1] Yaniv Leviathan, Matan Kalman, Yossi Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023, arXiv:2211.17192 (2023) [https://arxiv.org/abs/2211.17192](https://arxiv.org/abs/2211.17192)

[2] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv:2302.01318 (2023) [https://arxiv.org/abs/2302.01318](https://arxiv.org/abs/2302.01318)

[3] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang et al. SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification. ACM ASPLOS '24, arXiv:2305.09781 (2024) [https://arxiv.org/abs/2305.09781](https://arxiv.org/abs/2305.09781)

[4] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee et al. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. ICML 2024, arXiv:2401.10774 (2024) [https://arxiv.org/abs/2401.10774](https://arxiv.org/abs/2401.10774)

[5] Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. ICML 2024, arXiv:2401.15077 (2024) [https://arxiv.org/abs/2401.15077](https://arxiv.org/abs/2401.15077)

[6] Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve. Better & Faster Large Language Models via Multi-token Prediction. ICML 2024, arXiv:2404.19737 (2024) [https://arxiv.org/abs/2404.19737](https://arxiv.org/abs/2404.19737)

[7] Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. EMNLP 2024, arXiv:2406.16858 (2024) [https://arxiv.org/abs/2406.16858](https://arxiv.org/abs/2406.16858)

[8] Ranajoy Sadhukhan, Jian Chen, Zhuoming Chen, Vashisth Tiwari, Ruihang Lai et al. MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding. ICLR 2025, arXiv:2408.11049 (2025) [https://arxiv.org/abs/2408.11049](https://arxiv.org/abs/2408.11049)

[9] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv:2412.19437 (2024) [https://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

[10] Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. arXiv:2503.01840 (2025) [https://arxiv.org/abs/2503.01840](https://arxiv.org/abs/2503.01840)

[11] Xiaoxuan Liu, Jiaxiang Yu, Jongseok Park, Ion Stoica, Alvin Cheung. Speculative Decoding: Performance or Illusion? MLSys 2026, arXiv:2601.11580 (2026) [https://arxiv.org/abs/2601.11580](https://arxiv.org/abs/2601.11580)

[12] vLLM Authors. Speculative Decoding — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/speculative_decoding/](https://docs.vllm.ai/en/stable/features/speculative_decoding/)

[13] vLLM Authors. Production Metrics — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/usage/metrics/](https://docs.vllm.ai/en/stable/usage/metrics/)

[14] SGLang Authors. Speculative Decoding — SGLang Documentation (2026) [https://docs.sglang.ai/advanced_features/speculative_decoding.html](https://docs.sglang.ai/advanced_features/speculative_decoding.html)

[15] SGLang Authors. Adaptive Speculative Decoding — SGLang Documentation (2026) [https://docs.sglang.ai/advanced_features/adaptive_speculative_decoding.html](https://docs.sglang.ai/advanced_features/adaptive_speculative_decoding.html)

[16] Eigen AI Team, LMSYS. Accelerating SGLang with Multiple Token Prediction. LMSYS Org Blog (2025) [https://lmsys.org/blog/2025-07-17-mtp/](https://lmsys.org/blog/2025-07-17-mtp/)

[17] Harshith Umesh. Performance improvements with speculative decoding in vLLM for gpt-oss. Red Hat Developer (2026) [https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss](https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss)

[18] EAGLE Team, vLLM Team, TorchSpec Team. EAGLE 3.1: Advancing Speculative Decoding Through Collaboration Between the EAGLE Team, vLLM, and TorchSpec. vLLM Blog (2026) [https://vllm.ai/blog/2026-05-26-eagle-3-1](https://vllm.ai/blog/2026-05-26-eagle-3-1)

[19] vLLM Contributors. Issue #41838: Eagle 2/3 acceptance length regression over time. GitHub (2026) [https://github.com/vllm-project/vllm/issues/41838](https://github.com/vllm-project/vllm/issues/41838)

[20] vLLM Contributors. Issue #43559: Accuracy drops ~20% when `--enable-prefix-caching` is used together with MTP speculative decoding. GitHub (2026) [https://github.com/vllm-project/vllm/issues/43559](https://github.com/vllm-project/vllm/issues/43559)

[21] vLLM Contributors. Issue #34650: Speculative Decoding (MTP) Causes `</think>` Detection Failure in Structured Output + Reasoning Mode. GitHub (2026) [https://github.com/vllm-project/vllm/issues/34650](https://github.com/vllm-project/vllm/issues/34650)

[22] vLLM Contributors. PR #45237: Avoid mixed batch on spec-dec D-node via padding. GitHub (2026) [https://github.com/vllm-project/vllm/pull/45237](https://github.com/vllm-project/vllm/pull/45237)

[23] vLLM Contributors. Issue #40756: MTP speculative decoding crash with illegal memory access on long sequences (Qwen3.6-27B-FP8, v0.19.1). GitHub (2026) [https://github.com/vllm-project/vllm/issues/40756](https://github.com/vllm-project/vllm/issues/40756)

[24] SGLang Authors. Production Metrics — SGLang Documentation (2026) [https://docs.sglang.io/docs/references/production_metrics](https://docs.sglang.io/docs/references/production_metrics)

---

上一篇：[AI-12｜在线推理集群｜大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩](./12-model-weight-distribution-scaling.md) · [目录](./README.md) · 下一篇：[AI-21｜索引｜AI 基础设施 Runbook 总表与公开事故案例库](./21-ai-runbook-index.md)
