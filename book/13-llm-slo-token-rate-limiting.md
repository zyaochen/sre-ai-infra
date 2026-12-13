# AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶

> **一句话**：流式 LLM 服务同时击穿传统微服务的两根治理支柱：输出长度与总时长线性耦合，使「HTTP 200 + 整请求 P99」无法区分 2,000 字流畅长文与 10 秒首字白屏；单条 100K 请求的 Prefill 算力等价于 375 条短问答，令纯 RPM 限流在零 429 下放行算力与显存击穿。守住 Goodput 需要将体验拆成 TTFT、TPOT/ITL、断流率与联合有效产出四项 SLI，并在网关部署「成本加权两阶段 Token 桶 + 并发/KV 槽位」双门禁。
>
> 🎯 **这篇文档解决什么问题**：模型网关常遇四个反直觉现象。大盘 HTTP 200 达 99.9%、整请求 P99 稳在 12 秒内，用户仍投诉白屏十秒或反复卡顿；入口 300 RPM 零次触发 429，下游 4×H100 节点却在几十秒内算力过载 8 倍、KV 逼近 100%；切入按 `max_tokens` 预扣的 Token 限流后，租户只用不到八成配额就吃满 429、吞吐损四分之一；四项子指标各超 99.6%，月底综合 Goodput 却在 19 天内烧光 30 天错误预算。
>
> 使用方式：第 1 章拆解四维流式 SLI/Goodput；第 2 章量化 RPM 过载倍数并横评主流平台语义；第 3 章推导两阶段 Token 桶虚占算术与双门禁；第 4 章给出联合不良率上界与 MWMBR 告警；第 5 章核验三起公开案例与一组推演。值班排障翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **整请求延迟与 Chunk 级口径会制造双重盲区**：$`\text{E2EL} \approx \text{TTFT} + (L_{\text{out}}-1)\cdot\text{TPOT}`$。`calc/13.py` 算例显示 500 tok 正常回复（11.43 s）、10.20 s 白屏故障（11.38 s）与 1,500 ms 间歇卡顿（11.46 s）总时长几乎重合，2,000 tok 流畅长文（40.58 s）反被 15 s 阈值误杀。对照 Brysbaert 对 190 项研究（18,573 人）测得的成人英文默读均值 238–260 wpm（5.36–5.85 tok/s、TPOT 170.9–186.7 ms）[[10]](https://www.psyarxiv.org/preprint/xynwg/v1)，DistServe 以 TTFT 与 TPOT 联合定义 Goodput[[7]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)，Sarathi-Serve 则在 TBT（逐 Token 间隔）与 TTFT 尾延迟约束下衡量系统服务容量[[8]](https://www.usenix.org/conference/osdi24/presentation/agrawal)。1,000 条 500 tok 流中若有 50 条在第 400 tok 断连，请求断流率 5.0%，误按 Chunk 统计仅 0.0101%（低估 495.1 倍）。
- **纯 RPM 限流在长短混合流量下失明**：4×H100 SXM 跑 Llama 3.1 70B BF16（TP=4）下，单条 100K/1,024 请求 Prefill 达 27,217.94 TFLOP（13.760 s，等价 375.0 条 512/256 短问答），KV 面积 942.30 GiB·s（627.7×）。恒定 300 RPM 掺入 2%（每分 6 条）100K 文档，Prefill 即放大 8.48×（单节点 155.6%）、KV 放大 13.53×；掺入 10% 4K 思维链时未加权 TPM 仅 1.57×，KV 却放大 8.58×，1:4 输出加权 WTPM 升至 2.03× 方能捕获压力。
- **事后计费在并发突发下会透支，`max_tokens` 粗预扣在紧桶高载下会损吞吐**：Agent Router（原 Envoy AI Gateway）与 Kong 默认响应后置扣减，不中断已放行流，超限只在下一请求生效[[13]](https://theagentrouter.ai/docs/capabilities/traffic/usage-based-ratelimiting/)[[14]](https://developer.konghq.com/plugins/ai-rate-limiting-advanced/)；OTPM 120,000 / 桶容 60,000 的 2× 突发（9.0 req/s）下在途冲至 90 条、透支 23,297 tok（38.8%）、60 s 峰达 154,898 tok（129.1%）。反之，OpenAI 按 `max(估算输入, max_tokens)` 计算[[1]](https://developers.openai.com/api/docs/guides/rate-limits)；若客户端统一填 `max_tokens=4,096`（均值 445.5 tok），4.0 req/s 即在途锁死 152,535 tok（78.4% 虚占），30k / 60k / 120k 桶下误拒 23.7% / 8.6% / 1.3%，吞吐损失 25.0% / 9.7% / 2.1%。
- **预测预扣 + 流尾结算 + 双门禁兼得高利用与零透支**：改按 P80–P90 预测值 700 tok 预扣并流尾退补（同 LiteLLM PR #54311[[21]](https://github.com/BerriAI/litellm/pull/54311)），4.2 req/s 下零误拒、实得 OTPM 113,116（94.3%）；2× 突发透支压至 1,750 tok（2.9%）。串联并发上限 40 槽位与 Gateway API Inference Extension 饱和弃载[[15]](https://gateway-api-inference-extension.sigs.k8s.io/)[[16]](https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/805)后实现 0 tok 透支。
- **流式联合错误预算按 Boole 上界切分并配 MWMBR 告警**：四项子不良率各 0.40%（单项 > 99.6%）时，独立联合不良率 1.590%、Boole 上界 1.60%（1.600%），相对 99.0% Goodput SLO 烧毁率 1.60×，18.8 天烧光 30 天预算。子预算和压至 ≤ 1.00%（0.10%/0.40%/0.40%/0.10%）并配 SRE Workbook 14.4×（1h/5m）与 6×（6h/30m）双窗告警[[4]](https://sre.google/workbook/alerting-on-slos/)，可兼顾快检与高精度。

本篇承接在线推理动力学（[AI-09](./09-inference-queueing-kv-memory.md)–[AI-12](./12-model-weight-distribution-scaling.md)），进入「模型网关与治理」阶段：时延与显存维度把 Prefill/Decode/KV 转译为四维流式 SLI 与并发门禁；算力与拓扑维度以缓存豁免、VTC 公平调度与 EPP 饱和路由护住共享池；正确性与韧性维度剖析 Anthropic、LiteLLM 与 Envoy 真实缺陷；效能与经济性维度以 1:4 成本加权对齐单位 Token 成本（路由降级见 [AI-14](./14-model-gateway-routing-fallback.md)，FinOps 见 [AI-19](./19-ai-finops-unit-economics.md)）。通用 SLO、并发与弃载见 [SRE-02](https://zyaochen.github.io/sre-runbook/02-slo-math/)、[CTL-05](https://zyaochen.github.io/sre-control/05-adaptive-concurrency/)、[CTL-06](https://zyaochen.github.io/sre-control/06-load-shedding/)，遥测埋点见 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)。

![流式体验、加权配额与并发双桶构成四层网关治理栈](assets/13-llm-slo-token-rate-limiting/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 流式 SLI 与 Goodput | 为何 HTTP 200 和 E2EL P99 全绿，用户仍投诉白屏与卡顿 | TTFT / TPOT / ITL / Stream Abort 四维分解、人类阅读基线 | `vllm bench serve --goodput`、`calc/13.py` |
| 第 2 章 · RPM 失效与加权配额 | 为何 300 RPM 零 429，下游 GPU 却算力过载 8 倍 | Prefill 二次项、KV 时间面积、ITPM/OTPM 加权与缓存豁免 | OpenAI/Anthropic 响应头、VTC |
| 第 3 章 · 两阶段 Token 桶与双门禁 | 未知输出长度下如何同时压低透支与 `max_tokens` 虚占 | 预测预扣 + 流尾退补（Redis Lua）、并发/KV 门禁、Criticality 弃载 | `calc/13.py` 仿真、Inference Extension |
| 第 4 章 · 联合错误预算与 MWMBR | 为何四项指标各超 99.6%，月底综合 SLO 却烧光预算 | Boole/Fréchet 上界、Chunk 偏差、14.4×/6×/3×/1× 双窗告警 | PromQL、SRE Workbook MWMBR |
| 第 5 章 · 典型故障与公开事故 | 真实网关与平台限流是在哪些环节失灵的 | 前缀缓存失效、流式回调空值漏计、并发绕过、事后超发 | 官方复盘与 GitHub Issue/PR |
| 第 6 章 · Runbook | 值班遇到 429 误杀、透支或 Goodput 下滑第一步查什么 | 12 条量化检查项、PromQL、Redis 核验与止损动作 | PromQL、`curl -i`、`calc/13.py` |

## 第 1 章 · 为什么传统整请求指标失效：流式 LLM 的四维 SLI 与 Goodput

传统微服务把一次 RPC 当作原子事件，客户端拿到末字节前看不到任何业务内容，因此「非 5xx 比例 + 整请求 P99 延迟（E2EL）」足以刻画服务质量[[3]](https://sre.google/workbook/implementing-slos/)。开启 Server-Sent Events（SSE）流式输出的 LLM 服务直接打破了这一前提：生成 2,000 Token 的流畅长文耗时 40 秒，但用户第 0.6 秒就已开始阅读；仅 60 Token 的短回复若白屏等待 10.2 秒才吐首字，用户早已刷新或流失。

### 1.1 整请求延迟的混叠效应：四条请求如何骗过传统 P99

单条流式 LLM 请求的端到端总耗时由首字延迟（TTFT）和后续 $`L_{\text{out}} - 1`$ 个 Token 的平均生成间隔（TPOT）叠加而成（vLLM 基准测试明确将首个输出 Token 计入 TTFT、在计算 TPOT 时剔除首字[[6]](https://docs.vllm.ai/en/stable/benchmarking/cli/)）：

$$\text{E2EL} = \text{TTFT} + (L_{\text{out}} - 1) \cdot \text{TPOT}$$

右侧同时混杂了排队与 Prefill 计算（TTFT）、Decode 带宽与批干扰（TPOT/ITL），以及由业务意图决定的输出长度 $`L_{\text{out}}`$。BurstGPT 对 213 天生产轨迹的统计表明线上输出长度呈强重尾分布[[11]](https://arxiv.org/abs/2401.17644)，任何单一 E2EL 阈值都会同时制造漏报与误报。按 `calc/13.py` 算例 1，设交互式流式 SLO 为 $`\text{TTFT} \le 1.5\text{ s}`$、$`\text{TPOT} \le 50\text{ ms}`$（≥ 20 tok/s）、$`\text{ITL P99} \le 150\text{ ms}`$，对照传统 $`\text{E2EL} \le 15.0\text{ s}`$：

| 请求样本 | TTFT (s) | 输出 $`L_{\text{out}}`$ | TPOT (ms) / 速率 | ITL P99 (ms) | E2EL (s) | 旧口径 E2EL ≤ 15 s | 流式 Goodput |
|---|---:|---:|---:|---:|---:|---|---|
| A · 正常长回复 | 0.45 | 500 | 22.0 (45.5 tok/s) | 35 | 11.43 | 通过 | 达标（真阳性） |
| B · 正常超长输出 | 0.60 | 2,000 | 20.0 (50.0 tok/s) | 32 | 40.58 | 违规（误报） | 达标（体验极佳） |
| C · 首字卡死故障 | 10.20 | 60 | 20.0 (50.0 tok/s) | 30 | 11.38 | 通过（漏报） | 违规（10 s 白屏） |
| D · 吐字间歇卡顿 | 0.50 | 250 | 44.0 (22.7 tok/s) | 1,500 | 11.46 | 通过（漏报） | 违规（反复停顿） |

A、C、D 三条请求的总耗时几乎完全重合（11.43 s、11.38 s、11.46 s，差值 ≤ 0.08 s），在旧 E2EL 直方图里全部绿灯；实际上 C 让用户干等 10.20 s 白屏，D 在 11 秒内发生数次 1.5 s 冻结（典型成因是混批插入未切分长 Prefill 或遭遇 RECOMPUTE 抢占，见 [AI-09](./09-inference-queueing-kv-memory.md)）。相反，请求 B 仅 0.60 s 出首字且全程 50.0 tok/s 顺滑输出 2,000 字，却因 40.58 s 总时长被旧门槛误判违规；若网关按 15 s 整请求读超时掐断连接，更会把最优质的长回复人为变成中断事故。

![总耗时都是 11.4 秒，A 流畅而 C 卡死、D 反复停顿](assets/13-llm-slo-token-rate-limiting/fig-02.svg)

### 1.2 拆解 AI 服务四项核心 SLI 与人类阅读速度基线

模型网关与推理引擎（埋点见 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)）将流式体验拆为四项互补 SLI：

1. **TTFT（首字延迟）**：收到完整请求到发出首个非空内容 Token（剔除仅含 `role` 元数据或心跳注释的空帧）的间隔，对应 `vllm:time_to_first_token_seconds`[[5]](https://docs.vllm.ai/en/stable/usage/metrics/)，等于网关开销、排队、Prefill 与首采样之和。生产通常按输入长度分桶设阶梯目标（如 ≤ 2K P95 ≤ 0.8 s，8K–32K ≤ 2.5 s，100K ≤ 15 s），不混评短问答与长文档。
2. **TPOT 与 ITL（阅读流畅度与停顿尾延迟）**：TPOT 是除首字外每输出 Token 平均间隔（`vllm:request_time_per_output_token_seconds`），ITL 记录相邻输出 Token 的全部个体间隔（`vllm:inter_token_latency_seconds`）[[5]](https://docs.vllm.ai/en/stable/usage/metrics/)[[6]](https://docs.vllm.ai/en/stable/benchmarking/cli/)。样本 D 说明均值 TPOT 44.0 ms 会掩盖 1,500 ms 停顿，Sarathi-Serve（OSDI 2024）专门以逐 Token 间隔（TBT）消除代际停顿[[8]](https://www.usenix.org/conference/osdi24/presentation/agrawal)。对照人类阅读底线：Brysbaert（2019）对 190 项研究、18,573 人的元分析测得成人英文默读非虚构 238 wpm、虚构 260 wpm[[10]](https://www.psyarxiv.org/preprint/xynwg/v1)，按 1.35 tokens/word 换算仅 5.36–5.85 tok/s（TPOT 170.9–186.7 ms）。考虑扫读、代码生成、Agent 工具等待与隐藏思考链，线上通常设消费对话 TPOT P95 ≤ 40–50 ms（20–25 tok/s）且 ITL P99 ≤ 120–150 ms；代码与推理模型压至 15–30 ms（33–67 tok/s）；离线批放宽 TPOT 换成本。
3. **端到端流中断率（Stream Abort Rate）**：发出 HTTP 200 响应头后、送达正常终止标记（`finish_reason` 为 `stop`/`length`/`tool_calls` 及 SSE 终结帧）前发生服务端或上游异常中断的请求占比。因 SSE 首字节即锁定 200，中途 OOM 或空闲断链在传统日志里仍显示 200。统计剔除客户端主动取消（TCP FIN / HTTP/2 `RST_STREAM`），另设「高 TTFT 后客户端取消率」捕捉隐性放弃。
4. **有效产出率（Goodput）**：DistServe（OSDI 2024）将其定义为同时满足 TTFT 与 TPOT 双 SLO 的最大完成速率[[7]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)；`vllm bench serve --goodput` 只计穿过全部指定请求级延迟阈值（`ttft`/`tpot`/`e2el`）的请求[[23]](https://docs.vllm.ai/en/stable/cli/bench/serve/)。网关层仅在无 5xx 且未异常断流、TTFT 达标、TPOT 与单请求 ITL P99 达标、产出非空未误截断四项全过时记 1 个好事件。

### 1.3 口径陷阱：Chunk 级统计偏差与代理缓冲失真

搭建流式 SLI 面板时有两处高发失真。第一是把聚合单元误设为 SSE Chunk 而非请求：按 `calc/13.py` 算例 4，1,000 条 500 tok 流中有 50 条在第 400 tok 中途断连，端到端请求断流率为 5.0%；若把每帧记为 1 次事件，495,050 个总帧中仅有 50 个错误帧，Chunk 错误率仅 0.0101%，将故障严重度低估了 495.1 倍。依据 Google SRE Workbook 的事件边界原则[[3]](https://sre.google/workbook/implementing-slos/)，SLI 聚合单元与用户独立任务保持一致，全部按请求计数。

第二是反向代理响应缓冲与多 Token 帧打包：若前置代理未设置 `X-Accel-Buffering: no`，缓冲合并会制造人为的数百毫秒 ITL 尖刺；而投机解码或多 Token 批发送使单条 SSE 帧含多个 Token，算 TPOT 需除以帧内 Token 数，算 ITL 则跳过零字节心跳帧与 `usage` 尾帧。

## 第 2 章 · 为什么纯 RPM 限流守不住算力与显存：长上下文算力放大与成本加权配额

传统 API 网关按 RPM/QPS 分配配额，默认单次请求的算力与内存方差有界。在 LLM 服务里，输入上下文的二次自注意力与输出长度的二次 KV 显存时间面积，使请求间真实消耗相差超过两个数量级。

### 2.1 一条 100K 请求等价几百条短问答：恒定 300 RPM 过载算术

沿用 [AI-09](./09-inference-queueing-kv-memory.md) 的硬件模型口径：4×H100 SXM（TP=4，50% MFU 有效算力 1,978 TFLOPS，BF16 净余 KV 池 140.58 GiB / 460,663 tok）运行 Llama 3.1 70B BF16（$`N=70.55\text{B}`$，$`L=80`$，$`H=8{,}192`$，$`m_{\text{kv}}=320\text{ KiB/tok}`$，典型 ITL 30 ms）。单条输入 $`S_{\text{in}}`$、输出 $`L_{\text{out}}`$ 请求的 Prefill 浮点量与全周期 KV 时间面积为：

$$\text{FLOPs}_{\text{pf}}(S_{\text{in}}) = 2 N S_{\text{in}} + 2 L H S_{\text{in}}^2, \qquad A_{\text{KV}} = m_{\text{kv}} \cdot \text{ITL} \cdot \left(S_{\text{in}} L_{\text{out}} + \frac{L_{\text{out}}(L_{\text{out}}+1)}{2}\right)$$

当 $`S_{\text{in}}=512`$ 时，二次注意力项仅占 Prefill 的 0.47%（总 72.59 TFLOP）；到 $`S_{\text{in}}=100{,}000`$ 时，注意力项增至 13,107.20 TFLOP（占 48.2%），合计 27,217.94 TFLOP。`calc/13.py` 算例 2 给出五类请求的单次消耗及 1:4 成本加权 Token（$`W = S_{\text{in}} + 4 L_{\text{out}}`$）：

| 请求画像 | 输入 / 输出 | Prefill (TFLOP) | 单节点耗时 (s) | Prefill 倍数 | KV 面积 (GiB·s) | KV 倍数 | 加权 Token (1:4) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 短问答（基线） | 512 / 256 | 72.59 | 0.037 | 1.0× | 1.50 | 1.0× | 1,536 (1.0×) |
| 8K RAG 问答 | 8,192 / 512 | 1,243.91 | 0.629 | 17.1× | 39.60 | 26.4× | 10,240 (6.7×) |
| 32K 文档总结 | 32,768 / 1,024 | 6,031.18 | 3.049 | 83.1× | 312.00 | 207.8× | 36,864 (24.0×) |
| 100K 全文分析 | 100,000 / 1,024 | 27,217.94 | 13.760 | 375.0× | 942.30 | 627.7× | 104,096 (67.8×) |
| 4K 长思维链 | 1,024 / 4,096 | 145.87 | 0.074 | 2.0× | 115.22 | 76.8× | 17,408 (11.3×) |

单条 100K 请求的 Prefill 算力等价于 375.0 条短问答（独占满载计算 13.760 s），KV 面积等价于 627.7 条；单条 4K 长思维链 Prefill 仅 2.0×，KV 面积却达 76.8×。若运维按短问答压测设定纯 RPM 限流 300 RPM（5.0 req/s），纯短问答（S0）下算力仅占 18.3%、KV 占 5.3%。一旦业务混入少量长请求，即便恒定 300 RPM 纹丝不动（纯 RPM 限流 0 次 429），集群负载随即剧烈放大：

| 混合场景（恒定 300 RPM / 5.0 req/s） | 总 TPM (倍数) | 加权 WTPM 1:4 | Prefill 倍数 | 所需单节点算力 | 稳态 KV (倍数) | 占 TP=4 KV 池 |
|---|---:|---:|---:|---:|---:|---:|
| S0 · 100% 短问答 | 230,400 (1.00×) | 460,800 (1.00×) | 1.00× | 18.3% | 7.5 GiB (1.00×) | 5.3% |
| S1 · 90% 短 + 10% 8K RAG | 468,480 (2.03×) | 721,920 (1.57×) | 2.61× | 48.0% | 26.6 GiB (3.54×) | 18.9% |
| S2 · 95% 短 + 5% 32K 总结 | 725,760 (3.15×) | 990,720 (2.15×) | 5.10× | 93.7% | 85.1 GiB (11.34×) | 60.6% |
| S3 · 98% 短 + 2% 100K 文档 | 831,936 (3.61×) | 1,076,160 (2.34×) | 8.48× | 155.6% | 101.6 GiB (13.53×) | 72.3% |
| S4 · 90% 短 + 10% 100K 文档 | 3,238,080 (14.05×) | 3,537,600 (7.68×) | 38.40× | 704.5% | 477.9 GiB (63.67×) | 339.9% |
| S5 · 90% 短 + 10% 4K 思维链 | 360,960 (1.57×) | 936,960 (2.03×) | 1.10× | 20.2% | 64.4 GiB (8.58×) | 45.8% |

数据指向三个网关设计原则：第一，S3 中仅 2%（每分钟 6 条）100K 文档就把 Prefill 算力推至 8.48 倍（单节点 155.6%）、KV 推至 72.3%；S4 中 10% 占比即冲到 38.40 倍算力与 339.9% KV 池容。第二，比较 S5 与 S1，S5 未加权总 TPM（360,960）低于 S1（468,480），KV 占用（64.4 GiB）却是 S1（26.6 GiB）的 2.42 倍；按 1:4 加权后 S5 的 WTPM（936,960，2.03×）显著高于 S1（721,920，1.57×），使配额与 Decode 显存带宽压力重新对齐。第三，100K 处 TPM 放大 14.05× 而 Prefill 放大 38.40×，因此超 32K 输入段宜施加长度二次折算因子 $`S_{\text{in}}(1 + S_{\text{in}}/S_0)`$（70B 拐点 $`S_0 = N/(LH) \approx 107{,}656`$）或独立长上下文限流档位（如 OpenAI 针对长上下文单设限额[[1]](https://developers.openai.com/api/docs/guides/rate-limits)）。

![300 RPM 纹丝不动，掺入 2% 百 K 文档即令算力过载 8.48 倍](assets/13-llm-slo-token-rate-limiting/fig-03.svg)

### 2.2 成本加权配额、缓存豁免与 VTC 公平性

在 RPM 之外，工业界用三套互补规则把异构 Token 消耗映射为配额：

1. **ITPM/OTPM 独立配额或成本加权单桶**：Anthropic 将 RPM、ITPM、OTPM 拆为三条独立令牌桶[[2]](https://platform.claude.com/docs/en/api/rate-limits)；LiteLLM PR #54311 同样在 Key/Team 级 v3 限流器落地独立 `model_itpm_limit` / `model_otpm_limit`[[21]](https://github.com/BerriAI/litellm/pull/54311)。若允许租户在读写比之间调剂，则采用成本加权单一桶：

$$C_{\text{req}} = w_{\text{in}} \cdot S_{\text{in,uncached}} + w_{\text{cache\_read}} \cdot S_{\text{in,cached}} + w_{\text{out}} \cdot L_{\text{out}}$$

权重比对应 PD 池成本或商业定价（常见 $`w_{\text{in}}:w_{\text{out}} = 1:3`$ 至 $`1:5`$）。Agent Router 支持在 `llmRequestCosts` 中用 `CEL` 表达式直接组合 `InputToken`、`CachedInputToken` 与 `OutputToken`[[13]](https://theagentrouter.ai/docs/capabilities/traffic/usage-based-ratelimiting/)。

2. **Prompt Caching 豁免与缓存击穿放大**：系统提示与代码前缀复用（[AI-11](./11-kv-cache-prefix-routing.md)）免除了重复 Prefill。Anthropic 规定对绝大多数 Claude 模型仅将 `input_tokens` 与 `cache_creation_input_tokens` 计入 ITPM，`cache_read_input_tokens` 豁免 ITPM（80% 命中率下 2M 名义 ITPM 可承载约 10M 有效输入）[[2]](https://platform.claude.com/docs/en/api/rate-limits)。但豁免也埋下反向风险：一旦客户端变更破坏前缀稳定性，缓存命中率大幅下滑会让未缓存输入瞬间放大数倍，直接烧穿 ITPM 与用量配额（见第 5.1 节 Anthropic 复盘[[17]](https://www.anthropic.com/engineering/april-23-postmortem)）。因此自建网关在给予缓存豁免时，宜附加「物理总输入二级上限」或串联 KV 并发门禁。
3. **多租户连续批公平性（VTC）**：总量限流拦不住共享队列里的队头饥饿。Sheng 等人（OSDI 2024）提出的虚拟 Token 计数器（VTC）为每个租户累计加权服务量 $`v_i \leftarrow v_i + w_p S_{\text{in}} + w_q L_{\text{out}}`$，每次优先放行 $`v_i`$ 最小的活跃租户，并证明任意两积压租户的服务差存在紧致 2× 上界[[9]](https://www.usenix.org/conference/osdi24/presentation/sheng)。Kubernetes Gateway API Inference Extension 的流控演进亦引入 VTC 思想做租户级公平出队。

### 2.3 四类主流平台与开源网关的限流语义横评

按 2026 年 12 月公开文档核对，四类代表性系统的 Token 限流行为差异显著：

- **Anthropic Claude API**：连续补充的令牌桶配子分钟平滑（如 60 RPM 可按约 1 req/s 强制执行），并叠加动态爬坡限流（Ramp Limits）；ITPM 入口预估修正且豁免 `cache_read_input_tokens`；OTPM 按实际生成实时计量，明确声明 `max_tokens` 不计入 OTPM 计算[[2]](https://platform.claude.com/docs/en/api/rate-limits)。响应头暴露 `anthropic-ratelimit-{requests,tokens,input-tokens,output-tokens}-{limit,remaining,reset}`，月度消费封顶 429 不返回 `retry-after` 以提示客户端停止重试[[2]](https://platform.claude.com/docs/en/api/rate-limits)。
- **OpenAI API**：按 RPM、RPD、TPM、TPD 等维度执行限流，超过 1M 输入 TPM 后建议每 15 分钟爬坡不超过 50% 以防触发 `429 slow_down`[[1]](https://developers.openai.com/api/docs/guides/rate-limits)。官方明确说明限流按「`max_tokens` 与基于请求字符数的估算 Token 数二者的较大值」计算，提示调用方贴近实际回复规模设置 `max_tokens`[[1]](https://developers.openai.com/api/docs/guides/rate-limits)；推理模型的不可见 reasoning tokens 同样按输出 Token 计费并受 `max_output_tokens` 约束[[24]](https://developers.openai.com/api/docs/guides/reasoning)。
- **Agent Router（原 Envoy AI Gateway）与 Kong `ai-rate-limiting-advanced`**：默认采用响应后置扣减。Agent Router 在 `BackendTrafficPolicy` 中将 `cost.request.number` 设为 `0` 做入场校验、流尾由网关提取 `usage` 扣减，不中断已放行的流[[13]](https://theagentrouter.ai/docs/capabilities/traffic/usage-based-ratelimiting/)；Kong 文档同样注明经 `ai-proxy` 算出的 Token 成本只在下一请求生效，并支持 `local`/`cluster`/`redis` 三种计数存储（`redis` 断连退回本地时会短暂放大全局放行）[[14]](https://developer.konghq.com/plugins/ai-rate-limiting-advanced/)。
- **LiteLLM Proxy**：采用入场预扣 + 流尾结算（有 `max_tokens` 按之、缺省用配置估计值），支持独立 ITPM/OTPM 与 `max_parallel_requests` 经 Redis 协调[[21]](https://github.com/BerriAI/litellm/pull/54311)；其工程难点在于流式回调完整性与并发原子性（见第 5.2 节[[18]](https://github.com/BerriAI/litellm/issues/41610)[[20]](https://github.com/BerriAI/litellm/issues/34732)）。

![四类主流平台在预扣、缓存与流式计费上各有盲区](assets/13-llm-slo-token-rate-limiting/fig-04.svg)

## 第 3 章 · 未知输出长度下的两阶段 Token 桶与并发/KV 双门禁

输入 Token 在请求进入网关时即可经本地分词器或字符比算出，真正棘手的是输出 Token（OTPM）：准入瞬间无人知道模型会输出 80 字还是 3,500 字。不预扣则并发流集体透支，按 `max_tokens` 预扣则虚占额度锁死令牌桶。

### 3.1 利特尔定律与检查悖论：为什么 `max_tokens` 预扣会锁死整只桶

设某租户 OTPM 配额为 120,000 tok/min（补充速率 $`r = 2{,}000\text{ tok/s}`$），突发桶容 $`B = 60{,}000\text{ tok}`$（30 s 突发容积）。取 `calc/13.py` 算例 3 的重尾负载：65% 短回复 $`U[120,320]`$、25% 中回复 $`U[350,750]`$、10% 长尾 $`U[900,2400]`$，到达均值 $`\mathbb{E}[L]=445.5\text{ tok}`$，TTFT 0.40 s、Decode 50 tok/s，平均流时长 $`\mathbb{E}[T]=9.31\text{ s}`$，客户端统一传 `max_tokens=4,096`。

在稳态到达率 $`\lambda = 4.0\text{ req/s}`$（实际总输出 106,920 tok/min，低于配额 10.9%）下，利特尔定律给出平均在途流数 $`\bar{N} = \lambda\mathbb{E}[T] = 37.24`$ 条。若每条入场按固定量 $`R`$ 预扣、流尾退还差额，在途锁死总额为：

$$Q_{\text{locked}} = \lambda \cdot \mathbb{E}[T] \cdot R$$

代入 $`R = 4{,}096`$，仅 37.24 条在途流就在桶里锁死了 152,535 tok——达到 60,000 桶容的 2.54 倍，甚至超过整分钟配额 120,000 tok。同时，因长流驻留更久（长度偏置 / 检查悖论），任意时刻在途请求的平均总输出并非到达均值 445.5 tok，而是：

$$\mathbb{E}[L_{\text{in-flight}}] = \frac{\mathbb{E}[T \cdot L]}{\mathbb{E}[T]} = 886.1\text{ tok}$$

即便扣除这 37.24 条在途流的全周期真实输出总和（33,000 tok），152,535 tok 预扣中仍有 119,535 tok（占锁死额度 78.4%）是最终必将退还的纯虚占（单条预扣为到达均值 9.19 倍）。只要桶容小于 $`Q_{\text{locked}}`$，大量合法流量就会被虚占锁出的假性空桶挡成 429。改按历史分布 P80–P90 附近的预测值 $`R_{\text{pred}} = 700\text{ tok}`$ 预扣并流尾按 $`\Delta = R_{\text{pred}} - L_{\text{actual}}`$ 原子退补，同一 4.0 req/s 稳态下的在途锁死额度即压至 26,068 tok，不到 60,000 桶容的一半。

![双阶段 Token 桶靠预测预扣与流尾退补同时压低透支和虚占](assets/13-llm-slo-token-rate-limiting/fig-05.svg)

### 3.2 四种机制的离散事件仿真对比：额定高载与 2× 突发

用 `calc/13.py` 的事件驱动仿真器（360 s 总时长，前 60 s 预热、后 300 s 稳态统计，`seed=42`，样本 $`n=1{,}521`$，实测均值 444.6、P50 277、P80 570、P90 748、P95 1,669 tok），在 OTPM 120,000 / 桶容 60,000 下对比四套策略。先看额定高载（$`\lambda = 4.2\text{ req/s}`$，实际需求 113,116 tok/min，占配额 94.3%）：

| 限流策略（4.2 req/s / 桶容 60,000） | 实得 OTPM (利用率) | 拒绝率 (Token / 并发) | 均锁桶率 (虚占率) | 均在途 (峰) | 最大透支 | 60 s 滑动峰 |
|---|---:|---:|---:|---:|---:|---:|
| 事后计费（Post-Response） | 113,116 (94.3%) | 0.0% (0 / 0) | 0.0% (0.0%) | 39.9 (57) | 0 (0.0%) | 127,330 (106.1%) |
| 按 `max_tokens=4096` 预扣+退还 | 102,189 (85.2%) | 8.6% (110 / 0) | 248.7% (194.2%) | 36.4 (47) | 0 (0.0%) | 117,982 (98.3%) |
| 按预测 700 tok 预扣+结算 | 113,116 (94.3%) | 0.0% (0 / 0) | 46.6% (13.3%) | 39.9 (57) | 0 (0.0%) | 127,330 (106.1%) |
| 双门禁（预测 700 + 并发上限 40） | 99,690 (83.1%) | 12.4% (0 / 159) | 41.2% (11.6%) | 35.3 (40) | 0 (0.0%) | 110,267 (91.9%) |

扫描桶容 30,000（15 s）/ 60,000（30 s）/ 120,000（60 s）时，`max_tokens=4096` 粗预扣的实得 OTPM 跌至 84,842 / 102,189 / 110,732（利用率 70.7% / 85.2% / 92.3%），误拒率达 23.7% / 8.6% / 1.3%；预测 700 预扣在三档桶容下均保持 0.0% 误拒与 113,116（94.3%）满额交付。仅因盲信 `max_tokens`，在 30k 桶下就损失了 25.0% 的有效吞吐（60k 桶损失 9.7%，120k 桶损失 2.1%）。

![按 max_tokens 预扣在 30k 桶下损失 25.0% 吞吐，预测预扣零误拒](assets/13-llm-slo-token-rate-limiting/fig-06.svg)

再看 2× 突发过载（$`\lambda = 9.0\text{ req/s}`$，桶容 60,000）下的透支与并发冲顶表现：

| 限流策略（2× 突发 9.0 req/s / 桶容 60,000） | 实得 OTPM (利用率) | 拒绝率 (Token / 并发) | 均在途 (峰) | 最大透支 (占桶容) | 60 s 滑动峰 |
|---|---:|---:|---:|---:|---:|
| 事后计费（Post-Response） | 122,478 (102.1%) | 54.9% (1,502 / 0) | 40.4 (90) | 23,297 (38.8%) | 154,898 (129.1%) |
| 按 `max_tokens=4096` 预扣+退还 | 111,058 (92.5%) | 53.4% (1,461 / 0) | 38.8 (44) | 0 (0.0%) | 131,144 (109.3%) |
| 按预测 700 tok 预扣+结算 | 121,395 (101.2%) | 52.0% (1,422 / 0) | 40.8 (55) | 1,750 (2.9%) | 134,686 (112.2%) |
| 双门禁（预测 700 + 并发上限 40） | 113,253 (94.4%) | 53.3% (0 / 1,459) | 39.2 (40) | 0 (0.0%) | 126,208 (105.2%) |

2× 突发把四套策略的边界彻底拉开：事后计费只要余额 > 0 就放行，瞬间吞进 90 条在途流，集中结算时把余额砸穿 -23,297 tok（透支 38.8% 桶容；30k 与 120k 桶下最大透支分别为 27,011 与 27,912 tok），60 s 峰冲至 154,898 tok（129.1%）。预测 700 预扣将透支压降 13 倍至 1,750 tok（2.9%）、峰值在途压至 55 条；叠加并发上限 40 的双门禁把透支清零（0 tok）、峰值在途锁在 40 条。实际部署时并发上限宜留 30%–50% 波动余量（如取 52–55 而非 40），既避免额定高载下的 12.4% 并发误拒，又在突发时守住后端 82% KV 水位。

### 3.3 Redis Lua 原子双桶与断流兜底设计

多实例网关用两条原子 Redis Lua 脚本实现跨节点共享的预扣（`acquire`）与结算（`reconcile`，例如预扣 700 tok、尾帧 `usage` 实耗 320 tok 时退还 380 tok 并释放并发槽），避免 Kong `local` 模式多节点漂移[[14]](https://developer.konghq.com/plugins/ai-rate-limiting-advanced/)，并以租约 `ZSET` 兜底进程崩溃导致的泄漏：

```lua
-- KEYS[1]: bucket_hash, KEYS[2]: inflight_zset (score=expire_ms), KEYS[3]: reserve_hash
-- ARGV: now_ms, refill_per_ms, bucket_cap, reserve_tok, conc_cap, req_id, lease_ttl_ms
local now, rate, cap = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
local need, conc_cap, req_id, ttl = tonumber(ARGV[4]), tonumber(ARGV[5]), ARGV[6], tonumber(ARGV[7])

-- 1. 回收过期僵尸租约（网关崩溃或丢回调兜底）
local expired = redis.call('ZRANGEBYSCORE', KEYS[2], '-inf', now)
local recovered = 0
for _, eid in ipairs(expired) do
  recovered = recovered + tonumber(redis.call('HGET', KEYS[3], eid) or '0')
  redis.call('HDEL', KEYS[3], eid)
end
if #expired > 0 then redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now) end

-- 2. 按时间连续补充并回补僵尸预扣
local cur = tonumber(redis.call('HGET', KEYS[1], 'tokens') or cap)
local last = tonumber(redis.call('HGET', KEYS[1], 'last_ms') or now)
cur = math.min(cap, cur + math.max(0, now - last) * rate + recovered)

-- 3. 并发槽位 + Token 桶双门禁校验
local inflight = redis.call('ZCARD', KEYS[2])
if inflight >= conc_cap then
  redis.call('HMSET', KEYS[1], 'tokens', cur, 'last_ms', now)
  return {0, 'concurrency_limit', inflight, math.floor(cur)}
end
if cur < need then
  redis.call('HMSET', KEYS[1], 'tokens', cur, 'last_ms', now)
  return {0, 'token_limit', math.ceil((need - cur) / rate), math.floor(cur)}
end

-- 4. 原子扣减并登记租约
cur = cur - need
redis.call('HMSET', KEYS[1], 'tokens', cur, 'last_ms', now)
redis.call('ZADD', KEYS[2], now + ttl, req_id)
redis.call('HSET', KEYS[3], req_id, need)
return {1, 'ok', inflight + 1, math.floor(cur)}
```

落地该闭环需落实四项工程细节：第一，转发 OpenAI 兼容流式请求时强制注入 `stream_options: {"include_usage": true}`，若上游未返回 `usage` 或中途断流，结算路径按已透传文本块本地分词兜底扣费，绝不因空字段静默跳过[[18]](https://github.com/BerriAI/litellm/issues/41610)。第二，`reconcile` 退还差额时封顶至 `bucket_cap`，长尾补扣允许将余额扣入受控负下界（如 `-0.25 * bucket_cap`）以平滑超长输出。第三，按 `(tenant, model)` 维护 15 分钟滑动 P80–P85 输出长度动态更新 $`R_{\text{pred}}`$，并用 `min(R_pred, client_max_tokens)` 钳位。第四，依据 RFC 6585 返回 `429 Too Many Requests` 与 `Retry-After`[[12]](https://www.rfc-editor.org/rfc/rfc6585.html)，同时区分可重试瞬时限流与不带 `Retry-After` 的硬预算耗尽（重试护栏见 [AI-14](./14-model-gateway-routing-fallback.md)）。

### 3.4 并发/KV 槽位与 Kubernetes Gateway API Inference Extension 优先级弃载

租户 Token 桶管住的是时间平均速率，却挡不住多租户同秒齐发 32K 长提示瞬间打满共享 GPU 池的 KV Cache。因此入口配额之后要串联面向物理容量的并发/KV 门禁与优先级弃载（通用原理见 [CTL-06](https://zyaochen.github.io/sre-control/06-load-shedding/)）。

Kubernetes 官方项目 Gateway API Inference Extension 基于 Envoy `ext-proc` 引入 `InferencePool` 与端点选择器（EPP），实时采集下游推理副本的 KV Cache 利用率与等待队列深度[[15]](https://gateway-api-inference-extension.sigs.k8s.io/)。PR #805 将饱和度检测（`SaturationDetector`）与请求关键性（Criticality）分级解耦到 `RequestControl.Director` 的 `PreDispatch` 阶段[[16]](https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/805)：池未饱和时按前缀亲和与负载路由；一旦 `SaturationDetector` 判定集群饱和（默认单副本 KV > 80% 且等待队列超阈值），准入层仅对 `Critical` 在线交互流量放行，对非 `Critical`（含 `Standard` 与 `Sheddable`）流量直接返回 `InferencePoolResourceExhausted`（映射为 HTTP 429）快速弃载。将两阶段 Token 桶与这套物理饱和门禁串联，即可同时守住租户预算与 GPU 显存边界。

![并发/KV 槽位与成本加权 Token 桶串联，把显存和预算一起守住](assets/13-llm-slo-token-rate-limiting/fig-07.svg)

## 第 4 章 · 流式多维 SLO 错误预算算术与 MWMBR 告警设计

四项流式 SLI 与双门禁就位后，还需把多维体验合成为单一可执行的错误预算与告警规则，绕开「单科全绿、总分烧穿」的联合概率误区。

### 4.1 联合不良率的 Boole / Fréchet 上界：为何四项 99.6% 守不住 99.0%

记单条流式请求的四类不良事件为：$`B_1`$（5xx 或端到端异常断流，率 $`p_1`$）、$`B_2`$（TTFT 越界，率 $`p_2`$）、$`B_3`$（TPOT 或 ITL P99 越界，率 $`p_3`$）、$`B_4`$（无效截断或空响应，率 $`p_4`$）。任一维度越界即计不良请求 $`B = B_1 \cup B_2 \cup B_3 \cup B_4`$。无需预设未知的相关系数，Fréchet 界与 Boole 不等式直接给出严格上下界：

$$\max_{1 \le i \le 4} p_i \;\le\; P\left(\bigcup_{i=1}^4 B_i\right) \;\le\; \min\left(1,\; \sum_{i=1}^4 p_i\right)$$

独立近似下 $`P_{\text{ind}} = 1 - \prod_{i=1}^4 (1-p_i)`$，小概率时紧贴 Boole 上界。按 `calc/13.py` 算例 4 对照 99.0% 联合 Goodput SLO（30 天错误预算 1.00%）：

- **四项均设 99.6% 的误区（$`p_i = 0.40\%`$）**：单科面板全绿，独立联合不良率却达 1.590%、Boole 最坏上界达 1.60%（1.600%），以 1.60× 烧毁率透支，18.8 天耗尽 30 天预算。
- **按 Boole 守恒切分子预算**：高痛感故障压紧（断流 $`p_1 = 0.10\%`$、空截断 $`p_4 = 0.10\%`$），延迟留弹性（TTFT $`p_2 = 0.40\%`$、ITL/TPOT $`p_3 = 0.40\%`$）。此时 Boole 上界锁定 1.000%、独立联合 0.997%；过载时 TTFT 与 ITL 若呈 70% 共现（$`P(B_2 \cup B_3)=0.52\%`$），实际联合不良率仅 0.720%，留出 0.28% 安全垫。

租户超配触发的合规 429 不计入服务端错误预算（另以容量拒绝率追踪）；未超配的 `Critical` 请求遭欠配弃载则计入不良事件，驱动扩容（[AI-20](./20-gpu-fleet-capacity-planning.md)）。

### 4.2 面向流式 Goodput 的 MWMBR 告警算术

在请求关闭时按四维联合判定记 1 次 `gateway_llm_bad_requests_total{reason=...}`，即可套用 Google SRE Workbook 第 5 章的多窗口多烧毁率（MWMBR）模型[[4]](https://sre.google/workbook/alerting-on-slos/)（推导见 [SRE-02](https://zyaochen.github.io/sre-runbook/02-slo-math/)）。烧毁率 $`\text{BR} = p_{\text{obs}} / (1 - \text{SLO})`$，每档由长窗（验证预算损失、保 Precision）与 1/12 时长短窗（确认故障持续、快 Reset）经 `AND` 组成[[4]](https://sre.google/workbook/alerting-on-slos/)。`calc/13.py` 算出的 30 天（720 h）四级阈值如下：

| 告警档位 | 动作 | 烧毁率 | 长窗 / 短窗 | 单次耗预算 | 耗尽全预算 | 99.0% 阈值 | 99.5% 阈值 | 99.9% 阈值 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 严重快烧 | Page | 14.4× | 1 h / 5 m | 2.0% | 50.0 h | 14.40% | 7.20% | 1.440% |
| 中速快烧 | Page | 6.0× | 6 h / 30 m | 5.0% | 120.0 h | 6.00% | 3.00% | 0.600% |
| 次缓消耗 | Ticket | 3.0× | 24 h / 2 h | 10.0% | 240.0 h | 3.00% | 1.50% | 0.300% |
| 慢速侵蚀 | Ticket | 1.0× | 3 d / 6 h | 10.0% | 720.0 h | 1.00% | 0.50% | 0.100% |

![99.0% 联合流式 Goodput SLO 下的四档 MWMBR 告警阈值](assets/13-llm-slo-token-rate-limiting/fig-08.svg)

99.0% 交互级 Goodput 的 Prometheus 严重快烧规则示例（分母剔除租户超配 429）：

```yaml
- alert: LLMStreamingGoodputFastBurn
  expr: |
    (
      sum(rate(gateway_llm_bad_requests_total{tier="interactive"}[1h]))
      / sum(rate(gateway_llm_eligible_requests_total{tier="interactive"}[1h]))
      > (14.4 * 0.01)
    )
    and
    (
      sum(rate(gateway_llm_bad_requests_total{tier="interactive"}[5m]))
      / sum(rate(gateway_llm_eligible_requests_total{tier="interactive"}[5m]))
      > (14.4 * 0.01)
    )
  labels:
    severity: page
  annotations:
    summary: "交互式 LLM 流式 Goodput 14.4x 快烧（1h/5m 双窗越界 14.4%）"
```

流式长回复常持续 30–90 s 才结算，对低流量模型（< 2 req/s）可将 5 m 短窗放宽至 10 m 或追加 `sum(increase(gateway_llm_eligible_requests_total[5m])) >= 30` 样本门控，同时在告警页下方紧贴按 `reason=abort|ttft|itl|trunc` 拆分的堆叠图，值班人员可在 10 秒内定位根因层级。

## 第 5 章 · 典型故障与公开事故：缓存失效烧配额、流式漏计与事后超发

缓存豁免、SSE 流式回调与通用代理限流原语在真实生产中反复暴露出隐蔽失效路径。本章核验三起一手公开资料记载的事故与缺陷及一组机制推演，统一映射至图 9 的四象限失效矩阵。

### 5.1 【公开事故】Anthropic Claude Code 思维链缓存失效（2026 年 3–4 月）：前缀扰动击穿缓存豁免并烧光用量配额

2026 年 4 月 23 日，Anthropic 工程团队发表公开复盘《An update on recent Claude Code quality reports》，披露 3 月初至 4 月 20 日导致 Claude Code（含 Claude Agent SDK、Claude Cowork）回复质量下滑与用量配额消耗过快的三项产品层变更（底层 Claude 模型与 API 未受影响）[[17]](https://www.anthropic.com/engineering/april-23-postmortem)。

其中第二项回归直接暴露了「缓存豁免配额」的放大效应。Anthropic 限流规则对命中的 `cache_read_input_tokens` 豁免 ITPM，使高缓存会话实际吞吐达名义配额数倍[[2]](https://platform.claude.com/docs/en/api/rate-limits)。3 月 26 日，团队针对空闲超 1 小时的会话上线优化，通过 `clear_thinking_20251015` 请求头搭配 `keep:1` 一次性裁剪旧思考块再恢复完整推理历史[[17]](https://www.anthropic.com/engineering/april-23-postmortem)。但实现未复位状态：会话跨过 1 小时空闲后，后续每轮请求都持续清除旧思考块并改写前缀，使 Prompt Cache 连续退化为 Cache Miss。Anthropic 明确指出这正是驱动用户报告用量配额消耗过快的根因；两项无关内部实验又掩盖了测试复现，该缓存缺陷于 4 月 10 日（v2.1.101）修复，全部三项问题至 4 月 20 日（v2.1.116）解决完毕，团队并于 4 月 23 日重置所有订阅用户用量配额[[17]](https://www.anthropic.com/engineering/april-23-postmortem)。只要配额给予缓存豁免，缓存命中率就是消耗速率的倍增器，网关需将 `cache_read_ratio` 与未缓存输入均值纳入配额异常告警。

### 5.2 【公开事件·审计报告】LiteLLM 流式部署 TPM 漏计与并发会话预算绕过（2026 年）：两类网关计量失灵

开源代理 LiteLLM 在 2026 年的公开 Issue 与 PR 记录了两类典型的预扣/结算缺陷。第一起是流式响应绕过部署级 TPM（Issue #41610，2026 年 9 月 17 日提交、11 月 25 日关闭；修复 PR #54283 及 12 月 10 日回迁 `lts/1.108.x` 的 PR #57854）[[18]](https://github.com/BerriAI/litellm/issues/41610)[[19]](https://github.com/BerriAI/litellm/pull/57854)：启用 `enforce_model_rate_limits` 后非流式正常，但全部 `stream=true` 请求从未递增部署 TPM（仅 RPM 生效），根因是 `ModelRateLimitingCheck.async_log_success_event` 遇到 `hidden_params.litellm_model_name` 为 `None` 时直接静默 `return`，直到补齐流式已路由部署名才恢复[[18]](https://github.com/BerriAI/litellm/issues/41610)[[19]](https://github.com/BerriAI/litellm/pull/57854)。第二起是并发请求绕过会话硬预算（Issue #34732，7 月 26 日提交、10 月 8 日在 `d8c0e2c7` 本地 Redis 7 复现证实）[[20]](https://github.com/BerriAI/litellm/issues/34732)：`max_budget_per_session` 准入仅读已结算历史花费、不为在途预留容量，并发调用可同时放行并越界；对照之下，11 月 28 日合入的 PR #54311 为 Key/Team 级 `model_itpm_limit` / `model_otpm_limit` 引入「入场预留输出、流尾退还余量」两阶段路径[[21]](https://github.com/BerriAI/litellm/pull/54311)，直接印证了不锁在途额度的限流器无法充当硬上限。

### 5.3 【公开事件·审计报告】Envoy Per-Route 限流覆写冲突（2026 年）与 Agent Router / Kong 事后超发边界

通用代理原语承接 LLM 动态配额也存在结构摩擦。Envoy Issue #45611（2026 年 6 月 12 日提交，次日由 PR #45613 修复并合入 v1.39.0）曾暴露该割裂：`Router::RateLimitPolicyEntryImpl` 支持 `DynamicMetadata` 动态限额覆写（`RateLimit.Override`）却不支持 `hits_addend` 按成本扣减，而 `RateLimitPerRoute`（`RateLimitConfig` 路径）支持 `hits_addend` 却拒绝 `RateLimit.Override`（报错 `'limit' field is not supported`），修复前两者无法合并于同一规则[[22]](https://github.com/envoyproxy/envoy/issues/45611)。同时，Agent Router（入场 `cost.request.number: 0`、不中断已放行流）[[13]](https://theagentrouter.ai/docs/capabilities/traffic/usage-based-ratelimiting/)与 Kong `ai-rate-limiting-advanced`（Token 成本仅在下一请求生效，`redis` 断连退回本地非同步计数）[[14]](https://developer.konghq.com/plugins/ai-rate-limiting-advanced/)均以事后扣减为主，适合长期平滑账单限流，保护固定显存池仍需串联并发/KV 门禁与 EPP 饱和弃载。

### 5.4 【示意】混合长短流量在纯 RPM 与 `max_tokens` 粗预扣下的双重失控推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/13.py` 算例 2 与 3）。某网关将 4×H100 SXM（Llama 3.1 70B BF16，TP=4，KV 池 460,663 tok）共享给在线客服与文档助手，初期仅配 300 RPM 限流与 E2EL ≤ 15 s 告警。

1. **纯 RPM 失明**：文档助手上线 100K 解析（仅占 2%、每分钟 6 条），总流量仍守在 300 RPM、0 次 429；下游 Prefill 算力需求放大 8.48 倍（155.6%）、KV 升至 101.6 GiB（72.3%），短问答出现 10.20 s 白屏，E2EL 11.38 s 逃过 15 s 告警。
2. **盲切 `max_tokens` 预扣**：紧急启用 OTPM 120,000（30k 子分钟突发桶）并按默认 `max_tokens=4,096` 预扣，4.2 req/s 高载下虚占顶爆桶容，误拒 23.7%、吞吐损失 25.0%（实得 84,842），爆发假性 429。
3. **双门禁与四维 SLO 收口**：改用 700 tok 预测预扣 + 流尾退补，误拒归零且利用率回升至 94.3%；按 1:4 加权并将超 32K 文档隔离至 `Sheddable` 队列配并发门禁（40–52 槽位 + 82% KV EPP 弃载），2× 突发透支压至 0 tok；上线 99.0% 四维 Goodput SLO 与 14.4×/6× MWMBR 告警堵住白屏漏报。

![按计量时机与信号维度定位 AI 网关四类限流失效模式](assets/13-llm-slo-token-rate-limiting/fig-09.svg)

## 第 6 章 · Runbook：AI 网关 SLO 劣化与 Token 限流排障清单

以下 12 条检查项适用于自建或云原生模型网关（Agent Router/Envoy、Kong、LiteLLM 等）；重算容量、虚占或烧毁率阈值时运行 `python3 calc/13.py`（收口后亦可通过 `python3 tools/arith.py` 调用）。

- [ ] **1. 核对流式 SLI 聚合粒度是否为请求级**：检查埋点与 PromQL 分母是否为「完整结束请求数」而非 SSE 帧数。若端到端投诉率与大盘断流率相差超 10 倍，排查是否误按 Chunk 统计（第 1.3 节 495.1× 偏差），并确认代理已配置 `X-Accel-Buffering: no`。
- [ ] **2. 按四维 `reason` 定位 Goodput 烧毁主因**：MWMBR 告警（99.0% SLO 下 1h/5m > 14.40% 或 6h/30m > 6.00%）触发后，执行 `topk(4, sum by (reason) (rate(gateway_llm_bad_requests_total[5m])))`。`abort` 主导查超时/OOM，`ttft` 主导查排队与长提示，`itl` 主导联动 [AI-09](./09-inference-queueing-kv-memory.md) 查 KV 与抢占。
- [ ] **3. 拆分整请求超时，避免误杀流畅长流**：审计网关与 LB 对 `/v1/chat/completions`、`/v1/messages` 的超时，将固定总超时拆为「首字节超时（TTFT Timeout 10–30 s）」与「帧间空闲超时（Idle Timeout 15–30 s）」，放行 2,000+ tok 健康长流。
- [ ] **4. 监控上下文长度漂移与 Prefill 过载**：PromQL 追踪 `histogram_quantile(0.98, sum by (le) (rate(gateway_llm_input_tokens_bucket[5m])))` 及超 32K 占比。RPM 持平但 32K+ 占比超 5% 或 100K+ 超 1%–2% 时，废除纯 RPM，对超长上下文切入独立低并发池或加权折算。
- [ ] **5. 检查输出重尾与 ITPM/OTPM 失衡**：对比 `sum(rate(gateway_llm_output_tokens_total[5m])) / sum(rate(gateway_llm_input_tokens_total[5m]))` 与输出 P95。单一总 TPM 未触发但下游 KV 持续 > 80% 时，拆分独立 ITPM/OTPM 或启用 1:3–1:5 输出加权 WTPM。
- [ ] **6. 监测 Prompt Caching 命中率防配额雪崩**：对缓存豁免路由监控 `sum(rate(gateway_llm_cache_read_tokens_total[5m])) / sum(rate(gateway_llm_total_input_tokens_total[5m]))`。10 分钟内命中率下滑超 20 个百分点且未缓存 ITPM 成倍上升时（第 5.1 节），排查客户端变更是否破坏前缀稳定性。
- [ ] **7. 诊断 `max_tokens` 预扣引发的假性 429 饥饿**：租户实际 OTPM 利用率 < 85% 却触发 > 5% Token 桶 429、且 `avg(client_max_tokens) / avg(actual_output_tokens) > 4.0` 时，将预扣从 `max_tokens` 切为滑动 P80–P85 预测值加流尾退补，并推动调用方收紧 `max_tokens`。
- [ ] **8. 验证流式路径 `usage` 结算零漏计**：用独立 `tpm_limit=2000` 测试 Key 连发 3 条 `stream=true` 请求，确认 Redis 计数器真实递增并触发 429。检查是否注入 `stream_options.include_usage=true`；若计数停滞（第 5.2 节 #41610），排查流式回调空值并启用本地分词兜底。
- [ ] **9. 排查事后透支与 Redis 僵尸租约泄漏**：抽检 Redis `HGET bucket:<key> tokens` 与 `ZCARD inflight:<key>`。60 s 实耗持续超配额 120% 或余额负深超桶容 25% 时，核查是否缺失预扣或 Redis 断连退回本地计数；`ZCARD` 远超活跃连接且只增不减时，核查 120–180 s 租约 TTL 清理脚本。
- [ ] **10. 校验 HTTP 429 响应头与退避语义**：用 `curl -i` 触发限流，确认返回 `429 Too Many Requests`（RFC 6585）、精确 `Retry-After` 及 `x-ratelimit-remaining-*` 头，且月度硬预算耗尽不返回 `Retry-After`，避免 SDK 对永久封顶死循环重试。
- [ ] **11. 校验并发/KV 双门禁与 Criticality 弃载切线**：核对并发上限落在「稳态均值 × 1.3–1.5」与「后端 82% KV 安全并发」之间；在 Gateway API Inference Extension 检查 EPP `SaturationDetector` 指标，确认 KV > 82% 时优先弃载 `Sheddable` 离线流量。
- [ ] **12. 季度复核四维子预算之和与 MWMBR 阈值**：拉取 30 天四维不良率与实际联合不良率，确认四项子预算之和严格 ≤ `1 - SLO`（Boole 守恒）；若新增独立失败维度（如文法校验失败，见 [AI-16](./16-semantic-cache-structured-output.md)），用 `python3 calc/13.py` 重算子预算与 MWMBR 阈值。

## 延伸阅读

- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：本篇 Prefill 二次算力公式、KV 时间面积二次项与 82% KV 水位护栏的物理底座。
- 📎 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)：前缀复用为何能成倍降低未缓存 ITPM，以及前缀扰动对缓存命中率的冲击。
- 📎 [AI-14｜模型网关与治理｜多模型网关、动态路由与降级护栏：多供应商容灾、上下文溢写与重试风暴防线](./14-model-gateway-routing-fallback.md)：单供应商或单模型触发 429 / 饱和弃载后的跨模型降级路由与重试预算防线。
- 📎 [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md)：把 1:4 输入/输出成本加权配额连接到真实 GPU 折旧与每百万 Token 现金成本。
- 📎 [SRE-02｜地基｜可靠性从写下目标开始：SLI、SLO 与错误预算的算术](https://zyaochen.github.io/sre-runbook/02-slo-math/)：SLI/SLO、错误预算与 MWMBR 烧毁率的通用数学推导。
- 📎 [CTL-05｜过载与准入｜自适应并发限制：AIMD、Vegas、Gradient 算法、最小 RTT 估计与并发上限漂移](https://zyaochen.github.io/sre-control/05-adaptive-concurrency/)：并发门禁从静态阈值演进到自适应并发上限及其漂移陷阱。
- 📎 [CTL-06｜过载与准入｜弃载：自适应 LIFO 与 CoDel、优先级与按成本弃载、弃载点选在哪一层](https://zyaochen.github.io/sre-control/06-load-shedding/)：按优先级与按成本弃载的控制论原则及分层弃载分工。
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)：在 OpenTelemetry 与网关层精确埋点 TTFT、TPOT、ITL 与缓存命中率。

## 参考文献

[1] OpenAI. Rate limits — OpenAI API Documentation (2026) [https://developers.openai.com/api/docs/guides/rate-limits](https://developers.openai.com/api/docs/guides/rate-limits)

[2] Anthropic. Rate limits — Claude Platform Documentation (2026) [https://platform.claude.com/docs/en/api/rate-limits](https://platform.claude.com/docs/en/api/rate-limits)

[3] Google SRE. The Site Reliability Workbook, Chapter 2: Implementing SLOs (2018) [https://sre.google/workbook/implementing-slos/](https://sre.google/workbook/implementing-slos/)

[4] Google SRE. The Site Reliability Workbook, Chapter 5: Alerting on SLOs (2018) [https://sre.google/workbook/alerting-on-slos/](https://sre.google/workbook/alerting-on-slos/)

[5] vLLM Project. Production Metrics — vLLM Documentation (2026) [https://docs.vllm.ai/en/stable/usage/metrics/](https://docs.vllm.ai/en/stable/usage/metrics/)

[6] vLLM Project. Benchmark CLI — vLLM Documentation (2026) [https://docs.vllm.ai/en/stable/benchmarking/cli/](https://docs.vllm.ai/en/stable/benchmarking/cli/)

[7] Yinmin Zhong, Shengyu Liu, Junda Chen, et al. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (OSDI '24) [https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

[8] Amey Agrawal, Nitin Kedia, Ashish Panwar, et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI '24) [https://www.usenix.org/conference/osdi24/presentation/agrawal](https://www.usenix.org/conference/osdi24/presentation/agrawal)

[9] Ying Sheng, Shiyi Cao, Dacheng Li, et al. Fairness in Serving Large Language Models (OSDI '24) [https://www.usenix.org/conference/osdi24/presentation/sheng](https://www.usenix.org/conference/osdi24/presentation/sheng)

[10] Marc Brysbaert. How many words do we read per minute? A review and meta-analysis of reading rate (Journal of Memory and Language / PsyArXiv, 2019) [https://www.psyarxiv.org/preprint/xynwg/v1](https://www.psyarxiv.org/preprint/xynwg/v1)

[11] Yuxin Wang, Yuhan Chen, Zeyu Li, et al. BurstGPT: A Real-world Workload Dataset to Optimize LLM Serving Systems (arXiv:2401.17644, 2024) [https://arxiv.org/abs/2401.17644](https://arxiv.org/abs/2401.17644)

[12] Mark Nottingham, Roy Fielding. RFC 6585: Additional HTTP Status Codes — Section 4: 429 Too Many Requests (IETF, 2012) [https://www.rfc-editor.org/rfc/rfc6585.html](https://www.rfc-editor.org/rfc/rfc6585.html)

[13] Agent Router (formerly Envoy AI Gateway). Usage-based Rate Limiting Documentation (2026) [https://theagentrouter.ai/docs/capabilities/traffic/usage-based-ratelimiting/](https://theagentrouter.ai/docs/capabilities/traffic/usage-based-ratelimiting/)

[14] Kong Inc. AI Rate Limiting Advanced — Kong Gateway Plugin Documentation (2026) [https://developer.konghq.com/plugins/ai-rate-limiting-advanced/](https://developer.konghq.com/plugins/ai-rate-limiting-advanced/)

[15] Kubernetes SIG Network. Kubernetes Gateway API Inference Extension Documentation (2026) [https://gateway-api-inference-extension.sigs.k8s.io/](https://gateway-api-inference-extension.sigs.k8s.io/)

[16] Kubernetes Gateway API Inference Extension. PR #805: Refactor — Externalize Scheduler's saturation logic and criticality-based service differentiation (2025) [https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/805](https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/805)

[17] Anthropic Engineering. An update on recent Claude Code quality reports (2026-04-23) [https://www.anthropic.com/engineering/april-23-postmortem](https://www.anthropic.com/engineering/april-23-postmortem)

[18] BerriAI / LiteLLM. Issue #41610: enforce_model_rate_limits — deployment TPM is never enforced for streaming requests (2026) [https://github.com/BerriAI/litellm/issues/41610](https://github.com/BerriAI/litellm/issues/41610)

[19] BerriAI / LiteLLM. PR #57854: fix(router): backport streamed deployment TPM counting to lts/1.108.x (#54283) (2026) [https://github.com/BerriAI/litellm/pull/57854](https://github.com/BerriAI/litellm/pull/57854)

[20] BerriAI / LiteLLM. Issue #34732: Concurrent requests can bypass max_budget_per_session before spend is recorded (2026) [https://github.com/BerriAI/litellm/issues/34732](https://github.com/BerriAI/litellm/issues/34732)

[21] BerriAI / LiteLLM. PR #54311: feat(proxy): per-key and per-team model ITPM/OTPM limits in the v3 rate limiter (2026) [https://github.com/BerriAI/litellm/pull/54311](https://github.com/BerriAI/litellm/pull/54311)

[22] Envoy Proxy. Issue #45611: Rate limit — limit override (RateLimit.Override) is ignored on the per-route filter-config path, so it can't be combined with hits_addend (2026) [https://github.com/envoyproxy/envoy/issues/45611](https://github.com/envoyproxy/envoy/issues/45611)

[23] vLLM Project. vllm bench serve — vLLM CLI Reference (2026) [https://docs.vllm.ai/en/stable/cli/bench/serve/](https://docs.vllm.ai/en/stable/cli/bench/serve/)

[24] OpenAI. Reasoning models — OpenAI API Documentation (2026) [https://developers.openai.com/api/docs/guides/reasoning](https://developers.openai.com/api/docs/guides/reasoning)

---

上一篇：[AI-12｜在线推理集群｜大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩](./12-model-weight-distribution-scaling.md) · [目录](./README.md) · 下一篇：[AI-14｜模型网关与治理｜多模型网关、动态路由与降级护栏：多供应商容灾、上下文溢写与重试风暴防线](./14-model-gateway-routing-fallback.md)
