# AI-14｜模型网关与治理｜多模型网关、动态路由与降级护栏：多供应商容灾、上下文溢写与重试风暴防线

> **一句话**：多模型网关不是普通 L7 反向代理的换皮，而是横跨异构模型能力、流式 SSE 相位、非幂等高算力 Prefill 与分级成本边界的流量控制面。接两家 99.9% 的供应商不会自动换来六个九：跨商兼容与备池配额折损、HTTP 200 流内报错穿透，以及长上下文超时重试触发的 3×–6× 算力放大，都会在纸面高可用外壳下制造隐蔽断崖。
>
> 🎯 **这篇文档解决什么问题**：线上多模型网关有四个反直觉现象。双供应商冗余真切流时，因备商冷备配额仅 50%、工具调用格式差异与单点网关拖累，年停机仍达数百分钟，输入账单因缓存全冷与分词膨胀升至 3.08×–4.62×；SSE 返回 HTTP 200 后中途报错或主商读体即断连，网关要么丢弃备链，要么对主商发送 3 次（含 2 次重试）再切备商造成 3.40×–4.00× 重复计费；推理池负载刚到 94%（7.0 req/s），默认 2 次超时重试叠孤儿 16k Prefill 即把 Goodput 打至 0.00 req/s；全量打旗舰月耗 180,000 USD，而高误判率级联又把延迟与成本双双回吐。
>
> 使用方式：第 1 章讲双商容灾与跨商折损算术；第 2 章讲 SSE 三阶段边界与防乱码/防重复扣费；第 3 章讲超窗溢写、配额熔断与四级降级；第 4 章推演 16k Prefill 重试风暴仿真与动态路由经济性；第 5 章复盘四起公开故障与一组推演。值班排障直接翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **双商容灾上限被兼容折损、备池配额与网关可用率锁死**：两家 99.5% 供应商理想容灾达 99.9975%（年停 13.1 分钟），计入 99.99% 网关、88% 兼容与 80% 温备配额（$`c_{\text{eff}} = 0.704`$）后回落至 99.8403%（年停 839.6 分钟）；若网关仅 99.95%（年停 262.8 分钟），两家 99.9% 供应商也会被拖至 99.9354%（339.4 分钟），且冷备切流叠加 1.15–1.25 分词膨胀与单价溢价会把输入账单推至 3.08×–4.62×。
- **SSE 打破状态码重试契约，网关只在建连与首字可见正文前自动切流**：Anthropic 文档指出，SSE 发出 HTTP 200 后的过载（原 529）只能以流内 `event: error`（`overloaded_error`）送达且 SDK 不自动重试[[12]](https://platform.claude.com/docs/en/api/errors)[[13]](https://platform.claude.com/docs/en/build-with-claude/streaming)。按 RFC 9110 §9.2.2，请求体被读取后断连属非幂等故障[[15]](https://www.rfc-editor.org/rfc/rfc9110.html)；LiteLLM #55036 实测默认重试令主商收 3 次、备商收 1 次[[23]](https://github.com/BerriAI/litellm/issues/55036)，16k 旗舰账单从 0.10240 USD 放大至 0.34816–0.40960 USD（3.40×–4.00×）。
- **超窗与配额耗尽须按四级有损阶梯旁路**：LiteLLM 独立设置 `context_window_fallbacks`，超窗在重试处理后优先于通用备链切往长窗备池[[7]](https://docs.litellm.ai/docs/proxy/reliability)；Portkey 按 `on_status_codes`（如 `[429]`）组合嵌套备链[[9]](https://portkey.ai/docs/product/ai-gateway/fallbacks)。对 160k 请求，从 200k 旗舰直通（0.9840 USD / TTFT 4.2 s）经 RAG 压缩至 16k 回旗舰（0.1000 USD / 1.15 s）降本 89.8%、缩 TTFT 72.6%，全熔断再退轻量长窗（0.0656 USD / 1.6 s）与检索模板兜底（0.0005 USD / 80 ms）。
- **16k Prefill 叠 2 次超时重试在 94% 负载处击穿 Goodput**：Llama 3.1 70B 单条 16,384 Token Prefill 耗 2,663.7 TFLOPs，4×H100（1,978.0 TFLOPS 有效算力）需 1.347 s（2k 的 9.05 倍）。10 副本额定 7.43 req/s，7.0 req/s 时无重试守 6.67 req/s，而网关重试 2 次（3.00×）或叠客户端重试（6.00×）均把 Goodput 打至 0.00 req/s。接入 Google SRE 10% 重试预算[[19]](https://sre.google/sre-book/handling-overload/)、有界队列与分层弃载后，128% 过载（9.5 req/s）仍保 6.71 req/s Goodput、99.8% 核心达标与 2,761 ms TTFT P99。
- **预判式多级路由降本 77.5%–89.5%，高误判级联反噬延迟与费用**：RouteLLM（arXiv:2406.18665）在 MT Bench 仅送 13.40% 请求往强模型即达 95% GPT-4 质量、降本超 2×[[16]](https://arxiv.org/abs/2406.18665)；FrugalGPT 级联最高降本 98%[[17]](https://arxiv.org/abs/2305.05176)。月千万次请求下，80/20 两级路由把月账单从 180,000 降至 40,420 USD（省 77.5%、4.45×，E2E 7,186 ms），三级路由 B（80/15/5）降至 18,820 USD（省 89.5%、9.56×）；而 50% 误判级联使月账单反弹至 112,420 USD、E2E 爬回 13,566 ms。

本篇落在全书「模型网关与治理」阶段，把四条维度收束到入口控制面：算力与拓扑将自建池（经 Kubernetes Gateway API Inference Extension `ext-proc` 接入[[11]](https://gateway-api-inference-extension.sigs.k8s.io/)）与多云 API 抽象为统一池；时延与显存阻断长 Prefill 孤儿重试；正确性与韧性划定 SSE 切流边界并防 HTTP 200 误路由；效能与经济性以动态路由换取更高 Goodput/USD。通用重试与熔断见 [CTL-07](https://zyaochen.github.io/sre-control/07-retry-budget-deadline/)、[CTL-08](https://zyaochen.github.io/sre-control/08-circuit-breaker-outlier/)，普通 HTTP 网关见 [NET-16](https://zyaochen.github.io/sre-network/16-gateway-service-mesh/)。

![模型网关用四层控制面承接多商路由与降级护栏](assets/14-model-gateway-routing-fallback/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 多模型网关架构与容灾算术 | 为什么双供应商仍会大面积不可用，切流后账单为何跳高 | 接入虚拟化、有效可用率折损、缓存冷启动与分词膨胀 | `calc/14.py`、Agent Router / Portkey |
| 第 2 章 · 流式 SSE 的重试与容灾陷阱 | 为什么 HTTP 200 后还会中断，怎样防半截乱码与 4× 扣费 | SSE 三阶段状态机、`event: error` 解析、非幂等边界 | RFC 9110、Anthropic SSE 规范 |
| 第 3 章 · 上下文溢写、配额熔断与四级降级 | 超窗和 429/529 来了为什么原池重试越救越慢 | 异常分类旁路、冷却熔断、L1–L4 有损降级阶梯 | LiteLLM `context_window_fallbacks` |
| 第 4 章 · 重试风暴防线与动态路由算术 | 16k Prefill 重试如何打穿集群，三级路由省多少费用与延迟 | 孤儿 Prefill 放大、10% 重试预算 + 弃载、RouteLLM / FrugalGPT | `calc/14.py` 仿真、PromQL |
| 第 5 章 · 典型故障与公开事故 | 真实生产 AI 网关与模型池是怎么出事的 | 单商控制面失灵、1M 粘性误路由、流中键错配与读体后重发 | 官方复盘与 GitHub Issue |
| 第 6 章 · Runbook | 值班遇到 429/529、切流失效、重算放大怎么排查 | 12 条量化检查项、PromQL 与止损处置 | `calc/14.py`、`cf-aig-step` |

## 第 1 章 · 多模型网关架构与双供应商容灾算术

把应用代码直接硬编码到单一云托管 API 或单一自建推理集群，等于把全部可用性押在单条控制面、单份配额和单一模型档位上。上线后的 AI 平台普遍演化出独立的多模型网关层——不过，接上两家供应商并不会自动把两个 9 叠加成四个 9。

### 1.1 为什么生产 AI 平台绕不开独立模型网关

常规微服务网关（[NET-16](https://zyaochen.github.io/sre-network/16-gateway-service-mesh/)）面对同质无状态后端：单请求毫秒级完成、响应一次落包、失败重试代价可忽略。在线大模型推理同时打破这三条前提：

1. **上游高度异构且混合部署**：核心流量常由自建 GPU 集群（vLLM / SGLang）承接基线，同时对接两家以上云托管 API（OpenAI、Anthropic、AWS Bedrock、Google Vertex AI）承接峰值溢出、容灾备池与旗舰模型。各家鉴权、请求字段、SSE 事件名、工具调用（Tool Use）协议与错误码互不兼容。
2. **模型档位与价格跨两个数量级**：FrugalGPT 调研指出，主流商用 LLM API 之间的单次价格相差可达两个数量级[[17]](https://arxiv.org/abs/2305.05176)。把简单分类与复杂规划全送旗舰模型会制造巨额开销，网关需要在业务无感前提下按难度分流。
3. **配额与故障多维耦合**：供应商按模型、区域甚至单把密钥分别触发 RPM、TPM、上下文上限或全局 HTTP 529 过载[[12]](https://platform.claude.com/docs/en/api/errors)；而单商控制面故障（如第 5.1 节的 OpenAI 2024 年 12 月 11 日全网故障[[20]](https://status.openai.com/incidents/ctrsv3lwd797)）会让同商所有区域与端点同步瘫痪。

当前生产生态形成两类互补形态并在图 1 的四层控制栈中合流：

- **南北向多供应商统一代理**：包括 Agent Router（原 Envoy AI Gateway，2026 年迁入 Agentic AI Foundation，仍沿用 `aigateway.envoyproxy.io` API 组）[[1]](https://theagentrouter.ai/docs/capabilities/traffic/provider-fallback/)、Cloudflare AI Gateway[[4]](https://developers.cloudflare.com/ai-gateway/configuration/request-handling/)[[5]](https://developers.cloudflare.com/ai-gateway/features/routing/dynamic-routing/)、LiteLLM Proxy[[7]](https://docs.litellm.ai/docs/proxy/reliability)[[8]](https://docs.litellm.ai/docs/routing) 与 Portkey[[9]](https://portkey.ai/docs/product/ai-gateway/fallbacks)[[10]](https://portkey.ai/docs/product/ai-gateway/automatic-retries)。它们把多供应商抽象为逻辑模型名或别名（如 Cloudflare Model Aliases 的 `custom/support-fast`[[6]](https://developers.cloudflare.com/ai-gateway/features/routing/model-aliases/)、Envoy `AIGatewayRoute` 的优先级 `backendRefs`[[1]](https://theagentrouter.ai/docs/capabilities/traffic/provider-fallback/)），在不改应用代码的前提下完成重试、冷却熔断与动态路由。
- **面向自建集群的 Pod 级智能调度网关**：Kubernetes SIG Network 的 Gateway API Inference Extension（GAIE）通过 Envoy `ext-proc` 协议将 Envoy Gateway、kgateway、GKE Gateway 等扩展为 Inference Gateway，借助 `InferencePool` 与 Endpoint Picker（EPP）读取模型服务器性能指标与前缀缓存（Prefix Cache）状态选址（前缀路由见 [AI-11](./11-kv-cache-prefix-routing.md)）[[11]](https://gateway-api-inference-extension.sigs.k8s.io/)。

实战中常外层挂多模型网关管跨商容灾与多档路由，内层自建集群挂 GAIE 做副本级 KV 感知负载均衡。

### 1.2 串联 vs 故障转移可用性：99.5% 与 99.9% 的双商算术

设单供应商或单区域可用率为 $`A`$（全年 525,600 分钟）：两跳串联（如硬依赖两步模型调用）的可用率为 $`A_{\text{serial}} = A_1 \cdot A_2`$；理想独立双商故障转移为 $`A_{\text{dual,ideal}} = 1 - (1 - A_1)(1 - A_2)`$；计入网关自身可用率 $`A_{\text{gw}}`$ 以及有效故障转移覆盖率 $`c_{\text{eff}} = \eta_{\text{compat}} \cdot \eta_{\text{quota}}`$（提示/工具兼容率乘以备商瞬时配额承接率）后的真实有效可用率为：

$$A_{\text{eff}} = A_{\text{gw}} \cdot \left[ A_1 + (1 - A_1) \cdot A_2 \cdot c_{\text{eff}} \right]$$

运行 `python3 calc/14.py` 对账如下（年停机按 1 位小数对齐图 2，0.53 分钟保留两位小数）：

| 拓扑与折损场景 | 网关 $`A_{\text{gw}}`$ | 有效覆盖 $`c_{\text{eff}}`$ | 单边 99.5% 有效可用率 | 99.5% 年停机 (min) | 单边 99.9% 有效可用率 | 99.9% 年停机 (min) |
|---|---:|---:|---:|---:|---:|---:|
| 两跳串联 $`A^2`$ | — | — | 99.0025% | 5,242.9 | 99.8001% | 1,050.7 |
| 单供应商基线 $`A`$ | 100.00% | — | 99.5000% | 2,628.0 | 99.9000% | 525.6 |
| 理想独立双商（无网关损耗） | 100.00% | 1.000 | 99.9975% | 13.1 | 99.9999% | 0.53 |
| 同商跨区（兼容 0.98 × 配额 0.95） | 99.99% | 0.931 | 99.9532% | 246.1 | 99.9830% | 89.3 |
| 异商温备（兼容 0.88 × 配额 0.80） | 99.99% | 0.704 | 99.8403% | 839.6 | 99.9603% | 208.5 |
| 异商冷备（兼容 0.85 × 配额 0.50） | 99.99% | 0.425 | 99.7015% | 1,569.1 | 99.9325% | 355.0 |
| 单点网关拖累（兼容 0.95 × 配额 0.90） | 99.95% | 0.855 | 99.8754% | 654.9 | 99.9354% | 339.4 |

三项反直觉结论一目了然：

1. **单点网关瞬间抹平双商冗余**：单边 99.9% 双商理论年停仅 0.53 分钟，若网关自身仅 99.95%（年停 262.8 分钟），整体有效可用率立刻跌至 99.9354%（年停 339.4 分钟），劣于 99.99% 网关下的同商跨区（89.3 分钟）。网关数据面需要多可用区无状态部署，并将日志与计费落盘从转发热路径异步解耦。
2. **冷备配额不足让容灾沦为半残**：备商若仅开默认低档配额（峰值仅承接 50% TPM，叠 85% 兼容率得 $`c_{\text{eff}} = 0.425`$），双 99.5% 组合年停仍达 1,569.1 分钟（26.15 小时），双 99.9% 仍有 355.0 分钟不可用。可靠备池需常态放行 5%–15% 活流量保活，或预购预留吞吐（PTU）。
3. **同商跨区与异商容灾对冲不同故障域**：同商跨区兼容最高（$`c_{\text{eff}} = 0.931`$），但躲不过全商级认证、路由或控制面事故[[20]](https://status.openai.com/incidents/ctrsv3lwd797)。稳健拓扑采用「同商跨区 L1 热切 + 异商同档 L2 温备」。

![跨商折损与单点网关吞掉双供应商多数容灾收益](assets/14-model-gateway-routing-fallback/fig-02.svg)

### 1.3 跨商切换的隐性代价：前缀缓存全冷、分词膨胀与提示漂移

切流成功后的第一小时还会遇到账单与兼容性冲击。设主池常态下 75% 输入 Token 命中前缀缓存并享 90% 折扣（实付 10%），有效输入付费系数为 $`(1 - 0.75) + 0.75 \times 0.10 = 0.325`$。切往异商备池时，缓存命中瞬间归零，不同模型 BPE/SentencePiece 词表对中文与代码常有分词膨胀 $`\kappa \in [1.00, 1.25]`$，叠加备池单价差异，`calc/14.py` 给出输入成本倍增如下：

| 备池分词膨胀 $`\kappa`$ | 备池单价相对系数 | 常态有效输入系数 | 切换冷备有效系数 | 输入账单倍增 |
|---:|---:|---:|---:|---:|
| 1.00 | 1.00 | 0.325 | 1.000 | 3.08× |
| 1.15 | 1.00 | 0.325 | 1.150 | 3.54× |
| 1.25 | 1.00 | 0.325 | 1.250 | 3.85× |
| 1.20 | 1.25 | 0.325 | 1.500 | 4.62× |

即便备商同价同分词，仅缓存冷启动就使输入费用升至 3.08×；叠加 20% 分词膨胀与 25% 溢价更达 4.62×。若网关按常态费用设死分钟级硬熔断，切流后几分钟就会触发自断。此外，各家对 `tool_choice` 严格模式、JSON Schema 子集与 `reasoning_content` 返回格式各异，Portkey 支持在备选目标上配合 `override_params`[[9]](https://portkey.ai/docs/product/ai-gateway/fallbacks) 与按模型优化的 Prompt Templates（`prompt_id`）[[26]](https://portkey.ai/docs/guides/use-cases/smart-fallback-with-model-optimized-prompts)，并接入定期跨商评测门禁（[AI-15](./15-quantization-drift-eval-gates.md)）。

## 第 2 章 · 流式 SSE 协议下的重试与容灾陷阱

在线大模型交互普遍采用 HTTP 长连接的 Server-Sent Events（SSE，`Content-Type: text/event-stream`）来压低首字延迟（TTFT）。SSE 把单次推理拉长成跨越数十秒的增量流，彻底改写了重试和容灾边界。

### 2.1 SSE 协议与 HTTP 200 之后的盲区

按 WHATWG HTML 标准第 9.2 节，标准 `EventSource` 断线后可携 `Last-Event-ID` 自动重连，直至收到 HTTP 204 停止[[14]](https://html.spec.whatwg.org/multipage/server-sent-events.html)。但大模型流式 API 多以 `POST` 携带完整上下文发起且不持久化可回放事件缓冲，无法无损断点续传。

更致命的是 HTTP 状态码不可逆：上游一旦开始流式传输即发出 `HTTP 200 OK`，中途遭遇 GPU 过载时无法改写状态码，只能在 SSE 正文里写入错误帧后断开。Anthropic 官方错误与流式文档明确写明：非流式过载返回 HTTP `529`（`overloaded_error`），而流式通道发出 `200` 后的过载会改为推送流内错误事件[[12]](https://platform.claude.com/docs/en/api/errors)[[13]](https://platform.claude.com/docs/en/build-with-claude/streaming)：

```text
event: error
data: {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
```

Anthropic 同时强调官方 SDK 不会自动重试流内错误，调用方须显式解析错误帧并核验 `message_stop` 正常结束事件[[12]](https://platform.claude.com/docs/en/api/errors)[[13]](https://platform.claude.com/docs/en/build-with-claude/streaming)。若网关只凭 HTTP `5xx / 429` 计数，流内 `overloaded_error` 会全部被记成 200 成功，监控面板全绿而用户端满是半截回答。

### 2.2 三阶段失败状态机与安全重试边界

模型网关需按字节写入与语义输出进度把 SSE 请求拆成三个相位（图 3）：

![SSE 流式响应只有建连与首字前适合网关自动切流](assets/14-model-gateway-routing-fallback/fig-03.svg)

1. **阶段一：建连拒收或上游明确拒单（安全幂等区）**。TCP 建连失败（`connect-failure`）、TLS 失败，或上游直接返回 HTTP `429`、`529`、`503`。请求尚未消耗 Prefill 算力，按 RFC 9110 第 9.2.2 节原则可零副作用切往备池[[15]](https://www.rfc-editor.org/rfc/rfc9110.html)。Envoy HTTP Router Filter 提供 `x-envoy-retry-on`、`x-envoy-retriable-status-codes`、`x-envoy-max-retries` 与 `x-envoy-upstream-rq-per-try-timeout-ms` 等精细控制头[[3]](https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/router_filter)，Envoy Gateway `BackendTrafficPolicy` 则将其封装为声明式 `triggers` 与 `perRetry` 退避策略[[2]](https://gateway.envoyproxy.io/docs/tasks/traffic/retry/)；Cloudflare AI Gateway 的 `cf-aig-request-timeout` 以首段响应返回时刻为计时终点，只要首段按时返回即保持流不断开[[4]](https://developers.cloudflare.com/ai-gateway/configuration/request-handling/)。
2. **阶段二：请求体已写完后的断连、或首字前超时（灰色非幂等区）**。数万 Token 请求体已写完，上游可能已开始 Prefill，此时连接重置或触发首字空闲超时。因客户端尚未收到可见回答，网关仍可在不破坏输出的前提下切往备商，但暗藏两颗地雷：
   - **非幂等重复扣费与副作用**：RFC 9110 第 9.2.2 节规定，客户端在不确定服务器是否已应用非幂等请求前不应自动重复发送[[15]](https://www.rfc-editor.org/rfc/rfc9110.html)。LiteLLM Issue #55036 实测主商读完请求体即关连接时，默认配置对主商重发 2 次（主商共收 3 次）后再转发备商（备商收 1 次），客户端见 200 而后台实际发出 4 份全量请求[[23]](https://github.com/BerriAI/litellm/issues/55036)。阶段二切流宜将每优先级最大尝试锁死为 1（直接跨优先级切备商而非原商重发），含外部写副作用的 Tool Call 则交由上层编排器对账（[AI-18](./18-agent-runtime-reliability.md)）。
   - **推理模型思考前缀误封切流**：LiteLLM Issue #49795 显示，若网关在收到任意首个 delta（含 `reasoning_content` / `thinking_blocks`）即置位 `sent_first_chunk = True`，推理模型在纯思考阶段断流就会被误判为已交付正文而放弃切流[[24]](https://github.com/BerriAI/litellm/issues/49795)。网关应区分是否已向客户端刷出首个可见正文块；采用首 1–2 个有效正文帧缓冲再发 `HTTP 200` 头，仅增约 20–60 ms TTFT 即可把首帧错误拉回安全切流区。
3. **阶段三：首个可见内容字节抵达客户端后的中断（禁透明重发区）**。前端已渲染前 512 字，此时上游发来 `event: error` 或异常 EOF。若网关悄悄向备商重发并把新流直接拼在旧流后面，就会制造「半截主商回答 + 备商从头重讲」的乱码拼接并彻底损坏 JSON 结构。

### 2.3 中途断流后的工程路径与重复计费算术

以 `calc/14.py` 中 16,384 输入 + 1,024 输出旗舰请求（示意价 5.00 USD / 1M 输入、20.00 USD / 1M 输出，基线单次 0.10240 USD，其中输入 0.08192 USD、输出 0.02048 USD）为例，五种中断策略的费用与风险如下：

| 中断与处置策略 | 上游调用次数 | 单请求费用 (USD) | 相对基线 | 拼接与副作用风险 |
|---|---:|---:|---:|---|
| 正常单次完成（基线） | 1 次 | 0.10240 | 1.00× | 无 |
| 首字前单次切流（推荐：主 1 + 备 1） | 2 次 | 0.18432 | 1.80× | 无可见字输出，安全无拼接 |
| 50% 中断（512 tok）后断点续写 | 2 次 | 0.18688 | 1.83× | 低（需防句尾重复与跨商接缝） |
| 50% 中断（512 tok）后显式重置全量重跑 | 2 次 | 0.19456 | 1.90× | 需发重置帧清空已渲染缓冲 |
| 读体后断连重发（Issue #55036，仅主商计 Prefill） | 4 次（主 3 + 备 1） | 0.34816 | 3.40× | 无乱码，静默产生 3.40× 账单 |
| 读体后断连重发（主商孤儿跑完完整生成） | 4 次（主 3 + 备 1） | 0.40960 | 4.00× | 无乱码，隐性算力与账单 4.00× |

![读体后盲目重试把单次 16k 请求账单推高到 3.40–4.00 倍](assets/14-model-gateway-routing-fallback/fig-04.svg)

工程准绳清晰明确：阶段三网关默认发送统一结构化终结错帧（携带 `retryable: true`、`phase: "mid_stream"` 与 `trace_id`）并向原上游熔断器记一次失败，由客户端决定交互提示或重跑；若业务要求前端无感重绘，须协商 `event: stream_reset` 清屏再承接备商新流（1.90×），或把已收 512 字拼作 `assistant` 前缀续写（1.83×，对 16k 长输入仅省 512 输出 Token，强结构化输出仍宜全量重跑，见 [AI-16](./16-semantic-cache-structured-output.md)）；阶段二采用 Agent Router 优先级 `backendRefs` 单次每优先级切流[[1]](https://theagentrouter.ai/docs/capabilities/traffic/provider-fallback/)，把读体后断连最坏费用压在 1.80× 内。

## 第 3 章 · 上下文溢写、配额熔断与四级降级阶梯

流式相位决定了何时能切，异常分类、冷却熔断与降级阶梯决定切去哪里。把所有非 2xx 错误送进同一条重试链，会让 160k 超窗请求在 128k 备商上白撞 5 次，或让每条新请求都在已耗尽配额的主商上空等 5 秒超时。

### 3.1 按错误语义分流：可重试、立即旁路与不可恢复

模型网关在路由前将异构供应商报错映射为四类语义：

1. **瞬时过载与配额枯竭（HTTP `429` / `529` / `503` / 流内 `overloaded_error`）**：宜立即旁路或遵循 `Retry-After` 退避。Portkey 支持用 `on_status_codes: [429]` 定向切备链并在自动重试中遵循上游 `Retry-After` 头[[9]](https://portkey.ai/docs/product/ai-gateway/fallbacks)[[10]](https://portkey.ai/docs/product/ai-gateway/automatic-retries)；LiteLLM 的 `usage-based-routing` 通过 Redis 追踪各部署当分钟 TPM/RPM，发包前即过滤超额部署并导向当分钟占用最低者[[8]](https://docs.litellm.ai/docs/routing)。
2. **上下文窗口溢写（`ContextWindowExceededError`）**：原窗重发 100% 失败。LiteLLM 将 `context_window_fallbacks` 独立于通用 `fallbacks`，命中超窗时在组内重试处理后优先于后续 `order` 与通用备链切往大窗备组（设 `num_retries: 0` 可禁用组内重试）[[7]](https://docs.litellm.ai/docs/proxy/reliability)；开启 `enable_pre_call_checks = True` 还可在发包前按 Token 估算剔除窗口不足的部署[[8]](https://docs.litellm.ai/docs/routing)。
3. **内容安全策略拦截（`ContentPolicyViolationError`）**：LiteLLM 提供 `content_policy_fallbacks`[[7]](https://docs.litellm.ai/docs/proxy/reliability)，Portkey 支持 `on_status_codes: [246, 446]`（其中 `446` 为护栏拒绝码）在护栏阻断后转备选模型[[27]](https://portkey.ai/docs/product/guardrails)；对明确违规越狱请求则禁止跨商绕过审核（详见 [SRE-Security](https://zyaochen.github.io/sre-security/)）。
4. **客户端永久错误（`400`、`401`/`403`）**：`400` 属请求体缺陷直接返回；单供应商密钥过期引发的 `401`/`403` 属单部署故障，立切备商凭证池并摘除故障密钥。

### 3.2 冷却熔断与异常摘除：防止每条请求都撞南墙

无跨请求健康状态的顺序试错会让故障期每条请求都先白等一次超时。成熟网关把重试（单请求内）、故障转移（跨模型组）与冷却熔断（跨请求全局摘除）解耦（熔断状态机与半开振荡见 [CTL-08](https://zyaochen.github.io/sre-control/08-circuit-breaker-outlier/)）：

- **主动冷却与防环**：LiteLLM Router 通过 `allowed_fails`（如 `3`）与 `cooldown_time`（如 `30` 秒）在部署连续失败后全局摘除，并支持按错误类型配 `allowed_fails_policy`，同时以 `max_fallbacks`（默认 `5`）和跳过已试目标防止路由环路[[7]](https://docs.litellm.ai/docs/proxy/reliability)[[8]](https://docs.litellm.ai/docs/routing)。
- **多副本状态共享与全池冷却逃生口**：多 Pod 网关需经 Redis 或控制面聚合冷却计数，避免 N 个副本放大 N 倍探测冲击。当同组部署全部进入冷却时，LiteLLM 支持绕过冷却检查强切至兜底模型 ID[[7]](https://docs.litellm.ai/docs/proxy/reliability)；底层 Envoy Proxy 则借助默认 `1.4` 过载系数（overprovisioning factor），在主优先级健康后端跌破约 71.4%（整数健康率低于 72%）时即按比例平滑溢流至次优先级备池，避免主池归零瞬间引发备池惊群[[25]](https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/load_balancing/priority)。

```yaml
# 参考配置：错误分类旁路 + 冷却熔断 + 有界跳数（示意）
router_settings:
  routing_strategy: usage-based-routing-v2   # 选当分钟 TPM 占用最低的健康部署
  enable_pre_call_checks: true               # 发包前按上下文窗口与区域预过滤
  num_retries: 1                             # 仅限建连/明确 429，不含读体后断连
  allowed_fails: 3                           # 30s 内连续失败 3 次即摘除部署
  cooldown_time: 30
  max_fallbacks: 3                           # 限制最大降级跳数防尾延迟叠加
  fallbacks:
    - flagship-primary: ["flagship-region-b", "flagship-vendor-b", "light-fallback"]
  context_window_fallbacks:
    - flagship-128k: ["flagship-200k-overflow", "light-200k-fallback"]
```

切往高价大窗备池前还需执行权限与预算复检（LiteLLM Proxy 默认执行备选模型访问校验 `general_settings.enforce_fallback_model_access` 与备选预算复检[[7]](https://docs.litellm.ai/docs/proxy/reliability)，Python SDK `Router` 对应 `fallback_access_check` / `fallback_budget_check` 回调），防止低权限租户借主池限流绕道消耗高价旗舰额度。

### 3.3 配额耗尽与 160k 上下文溢写的四级有损降级阶梯

当 160,000 Token 请求撞上 128k 主窗或旗舰配额耗尽，网关按图 5 的四级阶梯逐层止损。`calc/14.py` 对 160k 输入 + 1k 输出请求的量化对账如下：

| 降级层级 | 路由动作 | 实际输入 / 输出 (tok) | 单请求成本 (USD) | 预估 TTFT | 权衡与适用场景 |
|---|---|---:|---:|---:|---|
| L0 主池拦截 | 预检命中 128k 超窗或 429 冷却 | 0 / 0 | 0.0000 | < 5 ms | 零原商无效重发，立即分流 |
| L1 长窗同档直通 | 跨区/异商 200k 同档旗舰 | 160,000 / 1,000 | 0.9840 | 4,200 ms | 完整保留上下文，单次近 1 USD，仅限高优租户 |
| L2 裁剪回落同档 | RAG/摘要压缩至 16k + 同档旗舰 | 16,000 / 1,000 | 0.1000 | 1,150 ms | 较 L1 降本 89.8%、TTFT 降 72.6%，需防漏召回 |
| L3 轻量长窗降级 | 切至 200k 轻量模型池 | 160,000 / 1,000 | 0.0656 | 1,600 ms | 成本仅为 L1 的 6.7%，保长窗可达，推理力下降 |
| L4 检索/模板兜底 | 返回召回片段或静态模板 | 0 / 0 | 0.0005 | 80 ms | 脱离 GPU 与 LLM API 依赖，守住核心业务可用 |

![配额耗尽与 160k 超窗按四级有损阶梯逐层止损](assets/14-model-gateway-routing-fallback/fig-05.svg)

落地四级阶梯需守两条纪律：其一，降级响应携带显式观测头（如 Cloudflare AI Gateway 的 `cf-aig-step` 标示 `0` 为主池、`1/2` 为第几跳备池，LiteLLM 的 `x-litellm-attempted-fallbacks`[[7]](https://docs.litellm.ai/docs/proxy/reliability)），避免 HTTP 200 掩盖大规模静默降级；其二，按租户关键度跳过昂贵层级——核心付费代码 Agent 允许 `L0 → L1 → L2`，免费批量摘要直接 `L0 → L2 → L3 → L4`，避免非核心流量抽干 L1 200k 配额。

## 第 4 章 · 重试风暴防线与多级动态路由经济性算术

群体并发下，网关上看似无害的 `num_retries: 2` 会把长 Prefill 放大成算力雪崩；而在稳态成本侧，多级动态路由则可在守住质量的前提下将月账单压低数倍。

### 4.1 为什么 AI 网关的重试放大比普通微服务更凶险

通用重试放大推导（见 [CTL-07](https://zyaochen.github.io/sre-control/07-retry-budget-deadline/) 与 AWS Builders' Library[[18]](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)）在 AI 网关上叠加了两项推理物理特性：

1. **Prefill 算力随输入长度超线性增长**：沿用 [AI-09](./09-inference-queueing-kv-memory.md) 的 Llama 3.1 70B（$`N = 70.55\text{B}`$、$`L = 80`$、$`H = 8{,}192`$）在 4×H100 SXM（50% MFU 有效算力 1,978.0 TFLOPS）上的公式 $`\text{FLOPs}_{\text{pf}}(S_{\text{in}}) = 2 N S_{\text{in}} + 2 L H S_{\text{in}}^2`$，`calc/14.py` 算出各输入长度代价：

| 输入长度 $`S_{\text{in}}`$ (tok) | 总计算量 (TFLOPs) | 4×H100 纯计算耗时 (s) | 相对 2k Prefill 算力倍数 |
|---:|---:|---:|---:|
| 1,024 | 145.9 | 0.074 | 0.50× |
| 2,048 | 294.5 | 0.149 | 1.00× |
| 4,096 | 600.0 | 0.303 | 2.04× |
| 8,192 | 1,243.9 | 0.629 | 4.22× |
| 16,384 | 2,663.7 | 1.347 | 9.05× |
| 32,768 | 6,031.2 | 3.049 | 20.48× |

1 条 16,384 Token 提示的 Prefill 算力已是 2k 提示的 9.05 倍（1.347 s），32k 达 20.48 倍（3.049 s）。单条 16k 请求重试 2 次即多砸 5,327.4 TFLOPs 无效算力。

2. **孤儿 Prefill 与多层重试乘法叠加**：网关在 TTFT 超时处掐断连接后，若上游推理引擎或托管 API 未将断连实时穿透至在途前向计算（如 LiteLLM #55036 提及的 #37140 同类取消滞后[[23]](https://github.com/BerriAI/litellm/issues/55036)），旧请求会继续吃满 1.347 s GPU 算力形成孤儿算力（Orphan Compute）。单次尝试超时概率为 $`p_{\text{to}}`$、网关重试 $`R_g`$ 次时，单层放大倍数为：

$$M(R_g, p_{\text{to}}) = \sum_{k=0}^{R_g} p_{\text{to}}^k = \frac{1 - p_{\text{to}}^{R_g + 1}}{1 - p_{\text{to}}}$$

当 $`R_g = 2`$ 且 $`p_{\text{to}} \to 1`$ 时放大逼近 3.00×；若客户端 SDK 再叠加 1 次重试（$`R_c = 1`$），两层相乘即达 $`(1 + R_c)(1 + R_g) = 6.00\times`$。

### 4.2 16k Prefill 重试风暴仿真：94% 负载处的 Goodput 归零悬崖

`calc/14.py` 对 10 副本 4×H100 的 16k Prefill 池（每副本 1.347 s ± 8%，标称额定容量 $`C_0 = 7.43\text{ req/s}`$，TTFT 超时 3.5 s，流量为 60% `CRITICAL` + 40% `SHEDDABLE`）在 4.0–9.5 req/s 做了 180 s（含 30 s 预热）离散事件仿真，对比四套策略：`no_retry`（$`R=0`$）、`retry_2_orphan`（$`R_g=2`$ 带抖动退避、孤儿继续执行）、`stacked_retry_6x`（客户端 $`R_c=1`$ 叠加网关 $`R_g=2`$）与 `budget_10_shed`（Google SRE 10% 重试预算[[19]](https://sre.google/sre-book/handling-overload/)、单副本排队封顶 1 条使最长等待加计算 ≈ 2.69 s < 3.5 s、总在途达 10 条即提前弃载 `SHEDDABLE` 并摘除排队孤儿）：

| 到达率 (req/s) | 策略 | Goodput (req/s) | 总成功率 | 放大 / 放行比 | 算力浪费 | TTFT P99 (ms) | CRITICAL 成功率 | SHEDDABLE 成功率 | 弃载数 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.0 | `no_retry` / `retry_2` / `6x` | 3.89 | 100.0% | 1.00× | 0.0% | 2,426 | 100.0% | 100.0% | 0 |
| 4.0 | `budget_10_shed` | 3.85 | 98.8% | 0.99× | 0.0% | 2,469 | 100.0% | 97.2% | 7 |
| 5.5 | `no_retry` / `retry_2` / `6x` | 5.47 | 100.0% | 1.00× | 0.0% | 2,680 | 100.0% | 100.0% | 0 |
| 5.5 | `budget_10_shed` | 5.13 | 93.7% | 0.94× | 0.0% | 2,467 | 100.0% | 84.6% | 52 |
| 6.5 | `no_retry` | 6.37 | 99.9% | 1.00× | 0.1% | 2,761 | 99.8% | 100.0% | 0 |
| 6.5 | `retry_2_orphan` / `6x` | 6.37 | 100.0% | 1.00× | 0.2% | 2,747 | 100.0% | 100.0% | 0 |
| 6.5 | `budget_10_shed` | 5.59 | 87.7% | 0.88× | 0.0% | 2,665 | 100.0% | 69.6% | 118 |
| 7.0 (94%) | `no_retry` | 6.67 | 95.5% | 1.00× | 4.5% | 3,103 | 96.3% | 94.3% | 0 |
| 7.0 (94%) | `retry_2_orphan` | 0.00 | 0.0% | 3.00× | 100.0% | — | 0.0% | 0.0% | 0 |
| 7.0 (94%) | `stacked_retry_6x` | 0.00 | 0.0% | 6.00× | 100.0% | — | 0.0% | 0.0% | 0 |
| 7.0 (94%) | `budget_10_shed` | 5.95 | 85.1% | 0.85× | 0.0% | 2,697 | 100.0% | 62.9% | 156 |
| 7.5 (101%) | `no_retry` | 2.48 | 33.0% | 1.00× | 67.1% | 3,465 | 32.5% | 33.9% | 0 |
| 7.5 (101%) | `retry_2_orphan` / `6x` | 0.00 | 0.0% | 3.00× / 6.00× | 100.0% | — | 0.0% | 0.0% | 0 |
| 7.5 (101%) | `budget_10_shed` | 6.17 | 82.1% | 0.82× | 0.0% | 2,702 | 100.0% | 54.3% | 201 |
| 8.5 (114%) | `no_retry` / `retry_2` / `6x` | 0.00 | 0.0% | 1.00× / 3.00× / 6.00× | 100.0% | — | 0.0% | 0.0% | 0 |
| 8.5 (114%) | `budget_10_shed` | 6.42 | 76.1% | 0.76× | 0.0% | 2,732 | 100.0% | 37.7% | 302 |
| 9.5 (128%) | `no_retry` / `retry_2` / `6x` | 0.00 | 0.0% | 1.00× / 3.00× / 6.00× | 100.0% | — | 0.0% | 0.0% | 0 |
| 9.5 (128%) | `budget_10_shed` | 6.71 | 71.7% | 0.72× | 0.0% | 2,761 | 99.8% | 25.4% | 398 |

![16k Prefill 超时重试 2 次让集群在 94% 负载处归零](assets/14-model-gateway-routing-fallback/fig-06.svg)

图 6 与图 7 揭示三条关键防线：

1. **重试把崩溃拐点提前并变成垂直悬崖**：6.5 req/s 前各无弃载策略几乎重合；刚跨到 7.0 req/s（94% 额定），偶发 4.5% 排队超时在 `retry_2_orphan` 下迅速推升到达率越过 7.43 req/s 天花板，算力放大冲至 3.00×（叠加重试达 6.00×），10 副本全部沦为孤儿 Prefill 空转，Goodput 归零（典型亚稳态机制见 [CTL-03](https://zyaochen.github.io/sre-control/03-metastable-failures/)）。
2. **仅关闭重试仍挡不住 101%+ 过载时的队列过期**：`no_retry` 在 7.5 req/s 时 Goodput 跌至 2.48 req/s（浪费 67.1%），8.5 req/s 归零，因为无界 FIFO 队头出队时早已越过 3.5 s 死线。
3. **10% 重试预算 + SLO 有界队列 + 分级弃载守住满载 Goodput**：遵循 Google SRE 四档关键度与 10% 重试比例上限[[19]](https://sre.google/sre-book/handling-overload/)（弃载设计见 [CTL-06](https://zyaochen.github.io/sre-control/06-load-shedding/)），护栏组在 9.5 req/s（128% 过载）提前拒掉 398 条低优请求（放行比 0.72×），保住 6.71 req/s Goodput、99.8% 核心达标率、2,761 ms TTFT P99 与 0.0% 算力浪费。网关同时向内部 SDK 返回 `x-should-retry: false`（并配合 Envoy `x-envoy-upstream-rq-per-try-timeout-ms` 单次尝试超时[[3]](https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/router_filter)），阻止客户端二次放大。

![128% 过载下预算加分层弃载保住 99.8% 核心请求](assets/14-model-gateway-routing-fallback/fig-07.svg)

### 4.3 多级动态路由：预判分流（RouteLLM）与响应级联（FrugalGPT）的算术

稳态降本的核心是把请求按难度分流到不同模型档位，工业与学术界有两条主线：

- **生成前预判路由（Pre-generation Routing）**：Ong 等人（arXiv:2406.18665 / ICLR 2025）提出的 RouteLLM 利用人类偏好数据加数据增强训练 Matrix Factorization、SW Ranking 等轻量路由器，仅凭提示词做一次呼叫[[16]](https://arxiv.org/abs/2406.18665)。在 MT Bench 上用 GPT-4 与 Mixtral-8x7B 组合，Matrix Factorization 仅送 13.40% 请求往 GPT-4（随机基线 49.03%）即达成 CPT(50%) 目标（8.8 分，相当于 GPT-4 9.3 分的 95% 质量），相对随机路由基线实现 3.66× 成本节省（论文摘要指出部分基准场景降本超 2×，而 MMLU 与 GSM8K 在 CPT(50%) 下分别为 1.41× 与 1.49×）并支持跨模型对迁移[[16]](https://arxiv.org/abs/2406.18665)。
- **生成后级联升级（LLM Cascade）**：Chen、Zaharia 与 Zou 的 FrugalGPT（arXiv:2305.05176）先调廉价模型再由打分器判定是否升级，在多数据集最高降本 98% 或同成本提准 4%[[17]](https://arxiv.org/abs/2305.05176)。级联能看到真实生成质量，但在流式交互场景会破坏 TTFT，因而更适合离线批处理或带毫秒级确定性校验（单测、SQL、JSON Schema）的 Agent 步骤。

以 `calc/14.py` 示意三档定价（小模型 0.15/0.60 USD 每百万输入/输出、TTFT 180 ms、TPOT 12 ms；中档 1.00/4.00 USD、TTFT 380 ms、TPOT 22 ms；旗舰 5.00/20.00 USD、TTFT 750 ms、TPOT 38 ms；预判分类器 12 ms、0.00001 USD/次；典型请求 2,000 输入 + 400 输出，月量 1,000 万次）对账：

| 路由方案 | 配比（小 / 中 / 旗舰） | 单请求成本 (USD) | 月账单 (USD) | 成本节省 (倍数) | 平均 TTFT (ms) | 平均 E2E (ms) | 延迟缩短 |
|---|---|---:|---:|---:|---:|---:|---:|
| 全量旗舰（基线） | 0% / 0% / 100% | 0.018000 | 180,000 | 0.0% (1.00×) | 750.0 | 15,950 | 0.0% |
| 两级路由（80/20） | 80% / 0% / 20% | 0.004042 | 40,420 | 77.5% (4.45×) | 306.0 | 7,186 | 54.9% |
| 三级路由 A | 65% / 20% / 15% | 0.003781 | 37,810 | 79.0% (4.76×) | 317.5 | 7,478 | 53.1% |
| 三级路由 B | 80% / 15% / 5% | 0.001882 | 18,820 | 89.5% (9.56×) | 250.5 | 6,170 | 61.3% |

两级 80/20 路由直接把月账单从 180,000 USD 压到 40,420 USD（省 77.5%、4.45×），平均 E2E 从 15,950 ms 降至 7,186 ms（降 54.9%）；三级路由 B 进一步压至 18,820 USD（省 89.5%、9.56×）与 6,170 ms（降 61.3%）。反观 80/20 基础上若采用串行级联且小模型有 $`e_{\text{esc}}`$ 比例误判升级（付双份费用与双份等待）：

| 级联升级率 $`e_{\text{esc}}`$ | 实际旗舰占比 | 单请求成本 (USD) | 月账单 (USD) | 相对基线节省 | 平均 E2E (ms) | 相对基线延迟差 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 0%（纯预判） | 20% | 0.004042 | 40,420 | 77.5% | 7,186 | -8,764 |
| 5% | 24% | 0.004762 | 47,620 | 73.5% | 7,824 | -8,126 |
| 10% | 28% | 0.005482 | 54,820 | 69.5% | 8,462 | -7,488 |
| 20% | 36% | 0.006922 | 69,220 | 61.5% | 9,738 | -6,212 |
| 35% | 48% | 0.009082 | 90,820 | 49.5% | 11,652 | -4,298 |
| 50% | 60% | 0.011242 | 112,420 | 37.5% | 13,566 | -2,384 |

升级率达 50% 时，单请求成本回升至 0.011242 USD（月账单 112,420 USD），平均 E2E 仅比全量旗舰快 2.4 秒（-2,384 ms），而被升级的个体请求耗时高达 20,942 ms（4,980 + 15,950 + 12 ms）。因此在线流式交互首选轻量预判路由，级联宜限定在异步或确定性校验任务，并把升级率告警红线设在 15%–20%。

![预判分流省 77.5%–89.5% 费用，级联误判达 50% 仅快 2.4 秒](assets/14-model-gateway-routing-fallback/fig-08.svg)

## 第 5 章 · 典型故障与公开事故：单商控制面失灵、粘性误路由与流式切流缺陷

2024 至 2026 年的真实公开事故与开源代理缺陷调查，从四个切面验证了多模型网关的脆弱点（图 9）：单商控制面全线瘫痪、HTTP 200 下的 1M 池粘性误路由、流式切流三联实现缺陷，以及长 Prefill 重试风暴推演。

![四起真实公开故障暴露路由粘性、流中键错配与非幂等重发](assets/14-model-gateway-routing-fallback/fig-09.svg)

### 5.1 【公开事故】OpenAI 2024 年 12 月 11 日全线故障：单供应商控制面与 DNS 失效击穿全部 API 端点

2024 年 12 月 11 日 15:16 至 19:38 PST（4 小时 22 分钟），OpenAI 的 ChatGPT、API 与 Sora 全线遭遇严重降级或完全不可用；官方状态页复盘确认受影响范围涵盖全部 9 个 API 组件（Chat Completions、Fine-tuning、Embeddings、Images、Batch、Audio、Moderations、Realtime、Files）及 5 个 ChatGPT 组件[[20]](https://status.openai.com/incidents/ctrsv3lwd797)。

复盘记录的根因链条清晰：15:12 PST，团队在全球数百个 Kubernetes 集群部署新的遥测配置以采集控制面指标，该配置令每台节点并发执行随集群规模放大的高开销 Kubernetes API 操作，数千节点齐发很快压垮大型集群的 API Server 与控制面[[20]](https://status.openai.com/incidents/ctrsv3lwd797)。虽说数据面可独立运行，但服务间 DNS 强依赖控制面；节点本地 DNS 缓存制造了约 20 分钟延迟掩护，待缓存过期服务发现大面积断裂，控制面瘫痪亦拖慢了排查修复。API 于 17:36 PST 实质恢复、19:38 PST 全模型恢复，ChatGPT 与 Sora 于 19:01 PST 完全恢复[[20]](https://status.openai.com/incidents/ctrsv3lwd797)。

该事件证明同商多区域无法抵御全网控制面变更；核心业务唯有在网关层接通具备活流量与充足配额的异商温备池，才能把小时级全商中断收敛在网关切流窗口内。

### 5.2 【公开事故】Anthropic 2025 年 8–9 月三起重叠质量劣化：1M 上下文误路由与粘性会话放大

2025 年 9 月 17 日，Anthropic 工程团队发表公开复盘《A postmortem of three recent issues》，披露 2025 年 8 月至 9 月初三起叠加基础设施缺陷导致的回复质量下降[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)：

1. **1M 上下文误路由与粘性放大**：8 月 5 日起，部分短上下文 Sonnet 4 请求被误导向为 1M Token 上下文配置的服务器池（初期约 0.8%）。8 月 29 日一次常规负载均衡变更放大了误路由，8 月 31 日峰值小时达 16% 的 Sonnet 4 请求，约 30% 活跃 Claude Code 用户至少有一条消息落入错误池[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。因路由具「粘性（sticky）」特征，一旦首轮落错，后续多轮追问持续黏在错池上，使受害用户反复劣化而其他用户正常，拉长了定位周期。修复于 9 月 4 日上线，9 月 16 日覆及第一方平台与 Vertex AI，9 月 18 日覆及 AWS Bedrock[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。
2. **同期叠加的输出损坏与编译缺陷**：8 月 25–26 日发布同时叠入两起缺陷——TPU 错配令英文回复偶现泰文（「สวัสดี」）或中文乱码与代码语法错；8 月 25–26 日采样改动移除 2024 年 12 月混合精度绕过后，暴露了 XLA:TPU 近似 top-k 潜伏误编译缺陷，在特定批大小与模型配置下返回完全错误的采样结果（确认影响 Haiku 3.5，并可能波及部分 Sonnet 4 与 Opus 3）[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。

教训有二：其一，HTTP 200 不等于健康，纯 5xx/429 熔断器对质量劣化完全失明，需叠在线语义探针与格式校验率（[AI-15](./15-quantization-drift-eval-gates.md)）；其二，粘性会话与前缀亲和（[AI-11](./11-kv-cache-prefix-routing.md)）会放大单池故障集中度，用户连续重生成或工具解析失败时网关宜主动破粘切换。

### 5.3 【公开事件·审计报告】LiteLLM 流式故障转移三联缺陷（#35578、#49795、#55036）：查错键、思维链误判与读体后 4× 重发

2026 年下半年 `BerriAI/litellm` 的三起公开 Issue 精准复现了第 2 章拆解的流式切流暗雷：

1. **流中失败按部署名查表，11 跳备链归零（Issue #35578）**：2026 年 8 月 2 日提交（11 月 8 日因无活动自动关闭，状态 `not_planned`）的 Issue #35578 显示，客户端请求 `pool-free` 并在首块后失败时，Router 错用已选部署名（`minimax-m3-nvidia`）查 `fallbacks` 表而非请求组名，导致 `Available Model Group Fallbacks=None`，尽管配置含 11 条备链且 `Cooldown Deployments=[]` 显示其余 10 个部署全空闲，仍零切流报错（非流式路径却正常）[[22]](https://github.com/BerriAI/litellm/issues/35578)。网关发布门禁须把「流中途切断」纳入自动化回归。
2. **纯思考前缀触发 `sent_first_chunk` 封死切流（Issue #49795）**：2026 年 11 月 3 日提交的 Issue #49795 指出，`CustomStreamWrapper._handle_stream_fallback_error` 以 `is_pre_first_chunk = not self.sent_first_chunk` 门控切流，但 `sent_first_chunk` 在收到 `reasoning_content` 或 `thinking_blocks` 增量时即置真，导致推理模型思考中途报错时客户端未见一字回答却被拒绝切流[[24]](https://github.com/BerriAI/litellm/issues/49795)。
3. **读体后断连触发「主 3 + 备 1」四倍重发（Issue #55036）**：2026 年 11 月 29 日提交的 Issue #55036 用脚本上游复现：主商（9100）读完完整请求即关连接，备商（9101）正常应答，客户端得 `client status: 200`，日志却打印 `primary (9100) received 3 request(s), fallback (9101) received 1`[[23]](https://github.com/BerriAI/litellm/issues/55036)。该行为违背 RFC 9110 第 9.2.2 节非幂等重试准则[[15]](https://www.rfc-editor.org/rfc/rfc9110.html)，直接引出 3.40×–4.00× 重复扣费与工具副作用风险。

### 5.4 【示意】16k 长提示 Prefill 池在 94% 负载处被 2 次超时重试锁死的推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/14.py` 第 3 节仿真）。某文档分析平台用 10 副本 4×H100 SXM（Llama 3.1 70B BF16，16k Prefill 额定 7.43 req/s）承接 60% 交互问答（`CRITICAL`）与 40% 异步抽取（`SHEDDABLE`），网关设 3.5 s TTFT 超时与 `num_retries: 2`，且超时断连未穿透中止在途 Prefill。

1. **隐蔽逼近（4.0 → 6.5 req/s）**：白天稳态 5.5–6.5 req/s 下，TTFT P99 仅 2,680–2,747 ms，成功率 100.0%，浪费仅 0.2%，值班团队误判尚有充裕余量。
2. **拐点崩塌（7.0 req/s，94% 额定）**：长合同集中上传把到达率微推 7.7% 至 7.0 req/s，偶发 4.5% 超时激发 2 次重试；孤儿 16k Prefill 霸占 GPU 1.347 s，把总负载迅速推至 3.00×（叠客户端 1 次重试达 6.00×），10 副本满载空转，Goodput 跌至 0.00 req/s、100.0% 算力浪费，交互问答与批任务同归于尽。
3. **止损与改造**：紧急将 `num_retries` 归零并拒掉 `SHEDDABLE` 流量，30 秒内清空积压恢复交互；长期落地「10% 重试预算 + 单副本排队上限 1 + 总在途达 10 即弃载 `SHEDDABLE` + 下发 `x-should-retry: false`」。复测 9.5 req/s（128% 过载）提前弃载 398 条低优请求，核心达标率 99.8%、Goodput 6.71 req/s、TTFT P99 2,761 ms、零算力浪费。

## 第 6 章 · Runbook：多模型网关路由与降级排障清单

以下 12 条检查项适用于 Agent Router / Envoy Gateway、Cloudflare AI Gateway、LiteLLM Proxy、Portkey 及自研网关。算例复算执行 `python3 calc/14.py`（收口后亦可调 `python3 tools/arith.py`）；遥测字段对齐 OpenTelemetry GenAI 约定（[OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)）。

- [ ] **1. 审计双商覆盖率与备池保活**：运行 `python3 calc/14.py` 核对 $`\eta_{\text{quota}}`$ 与 $`\eta_{\text{compat}}`$；$`c_{\text{eff}} < 0.75`$ 时为备池开 5%–10% 活流量并提额或购 PTU。
- [ ] **2. 核查网关多区高可用与热路径解耦**：确认日志与计费写库不阻塞转发热路径；$`A_{\text{gw}} < 99.99\%`$ 时改异步落盘并加只读鉴权缓存，消除 99.95% 单点天花板。
- [ ] **3. 预留切流期预算倍率缓冲**：备池分钟级费用熔断线至少预留常态的 3.5×–5.0× 缓冲（覆盖缓存冷启动与分词膨胀带来的 3.08×–4.62× 倍增），防切流即自断。
- [ ] **4. 监控 SSE 流内报错与归因**：用 `curl -N` 模拟 HTTP 200 后推送 `overloaded_error` 或缺 `message_stop` 提前 EOF，核查 `sum by (provider, model) (rate(ai_gateway_stream_error_events_total[5m]))`；流内报错率超 0.5% 时扣减原故障商健康分并防误记备商。
- [ ] **5. 锁死读体后断连重试，防 3+1 重发**：审计 `RetryPolicy` / `BackendTrafficPolicy`，对读体后断连与含副作用 Tool Call 锁死每优先级最多 1 次；用脚本上游回归验证总收包 ≤ 2 次（防 #55036）。
- [ ] **6. 回归测试流式查找键与思考前缀边界**：向推理模型池注入思考中断与流中断连，验证纯 `reasoning_content` 断流可正常切流（防 #49795），且按客户端 `model_group` 而非部署名查备链（防 #35578）。
- [ ] **7. 严守 10% 重试预算并阻断多层叠加**：PromQL `sum(rate(ai_gateway_upstream_attempts_total[2m])) / sum(rate(ai_gateway_client_requests_total[2m])) - 1` 持续 2 分钟超 `0.10` 告警并收紧令牌；超 `0.30` 排查客户端叠加重试并下发 `x-should-retry: false`。
- [ ] **8. 验证长 Prefill 取消穿透与有界排队**：对比网关超时断连数与引擎 `abort` 数；16k+ 请求超时后 500 ms 内未撤队则启用联动关闭，单副本排队封顶 `floor(TTFT_SLO / T_prefill) - 1`。
- [ ] **9. 按关键度落实分层弃载**：确认入口标齐 `CRITICAL` / `SHEDDABLE`；主池在途达副本数 100% 或 TTFT P95 越 SLO 70% 时将 `SHEDDABLE` 转轻量池或返 429，保核心达标 ≥ 99%。
- [ ] **10. 审计超窗旁路与 L2 压缩门禁**：确认 `ContextWindowExceededError` 走 `context_window_fallbacks` 并开 `enable_pre_call_checks`；160k+ 占比超 2% 冲击 L1 预算时切入 L2 压缩至 16k（降本 89.8%）。
- [ ] **11. 监控非零跳数与在线语义探针**：`cf-aig-step > 0` 或 `ai_gateway_fallback_hop > 0` 持续 5 分钟超 `5%` 告警；各池挂每分钟合成探针校验 JSON 与异常语种，单池退化即破粘摘除（防 1M 误路由类事故）。
- [ ] **12. 巡检路由分布漂移与级联升级率**：每周核对小/中/旗舰占比与抽样胜率；级联 `escalate_rate` 持续超 `20%` 即冻结阈值、重训预判分类器或加白名单直通中/旗舰池。

## 延伸阅读

- 📎 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md)：在路由与降级前置阶段用 Token 双桶与成本加权配额约束多租户入口流量。
- 📎 [AI-15｜模型网关与治理｜量化、推理引擎升级与线上质量漂移：FP8/INT4 数值退化、非确定性复现与发布评测门禁](./15-quantization-drift-eval-gates.md)：建立跨商与备选模型质量门禁，拦截 HTTP 200 下的静默退化。
- 📎 [AI-16｜模型网关与治理｜语义缓存、结构化输出与长上下文护栏：命中率与误召回权衡、文法约束开销与 OOM 拦截](./16-semantic-cache-structured-output.md)：用语义缓存削峰、用文法约束与超长上下文拦截配合网关护栏。
- 📎 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)：自建集群内前缀感知路由与粘性亲和的收益和热键副作用。
- 📎 [AI-20｜Agent 与 AI 经济性｜GPU 机群容量规划与多区域容灾：交付周期、配额枯竭、跨区流量切换与架构演进](./20-gpu-fleet-capacity-planning.md)：从请求级网关切流上升到机群级跨区容量与灾备演练。
- 📎 [CTL-06｜过载与准入｜弃载：自适应 LIFO 与 CoDel、优先级与按成本弃载、弃载点选在哪一层](https://zyaochen.github.io/sre-control/06-load-shedding/)：按关键度与成本弃载的一般控制模型与弃载点选型。
- 📎 [CTL-07｜过载与准入｜重试预算与截止时间传播：重试放大算术、客户端自适应限流与 deadline 透传](https://zyaochen.github.io/sre-control/07-retry-budget-deadline/)：多层重试乘法放大、自适应限流与截止时间透传通用推导。
- 📎 [CTL-08｜过载与准入｜熔断与异常摘除的动态行为：半开探测、恢复振荡、摘除上限与负载均衡联动](https://zyaochen.github.io/sre-control/08-circuit-breaker-outlier/)：熔断半开探测振荡与最大摘除比例护栏。
- 📎 [NET-16｜云原生｜南北网关与东西网格：Gateway API、Envoy、Sidecar 与 Ambient Mesh](https://zyaochen.github.io/sre-network/16-gateway-service-mesh/)：Kubernetes Gateway API 与 Envoy 数据面的网络协议底座。
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)：流式尝试链追踪、多跳故障转移打标与重复计费归因。

## 参考文献

[1] Agent Router (formerly Envoy AI Gateway). Provider Fallback (v1.3) (2026) [https://theagentrouter.ai/docs/capabilities/traffic/provider-fallback/](https://theagentrouter.ai/docs/capabilities/traffic/provider-fallback/)

[2] Envoy Gateway. Retry — BackendTrafficPolicy & HTTPRoute Retries (2026) [https://gateway.envoyproxy.io/docs/tasks/traffic/retry/](https://gateway.envoyproxy.io/docs/tasks/traffic/retry/)

[3] Envoy Proxy. HTTP Router Filter Configuration (2026) [https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/router_filter](https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/router_filter)

[4] Cloudflare. Cloudflare AI Gateway: Request Handling (Timeouts & Retries) (2026) [https://developers.cloudflare.com/ai-gateway/configuration/request-handling/](https://developers.cloudflare.com/ai-gateway/configuration/request-handling/)

[5] Cloudflare. Cloudflare AI Gateway: Dynamic Routes (2026) [https://developers.cloudflare.com/ai-gateway/features/routing/dynamic-routing/](https://developers.cloudflare.com/ai-gateway/features/routing/dynamic-routing/)

[6] Cloudflare. Cloudflare AI Gateway: Model Aliases (2026) [https://developers.cloudflare.com/ai-gateway/features/routing/model-aliases/](https://developers.cloudflare.com/ai-gateway/features/routing/model-aliases/)

[7] LiteLLM. Fallbacks (Provider Failover) — Proxy Reliability Documentation (2026) [https://docs.litellm.ai/docs/proxy/reliability](https://docs.litellm.ai/docs/proxy/reliability)

[8] LiteLLM. Router — Load Balancing and Routing Strategies (2026) [https://docs.litellm.ai/docs/routing](https://docs.litellm.ai/docs/routing)

[9] Portkey. AI Gateway: Fallbacks Documentation (2026) [https://portkey.ai/docs/product/ai-gateway/fallbacks](https://portkey.ai/docs/product/ai-gateway/fallbacks)

[10] Portkey. AI Gateway: Automatic Retries Documentation (2026) [https://portkey.ai/docs/product/ai-gateway/automatic-retries](https://portkey.ai/docs/product/ai-gateway/automatic-retries)

[11] Kubernetes SIG Network. Gateway API Inference Extension — Overview (2026) [https://gateway-api-inference-extension.sigs.k8s.io/](https://gateway-api-inference-extension.sigs.k8s.io/)

[12] Anthropic. Claude API Errors Reference (2026) [https://platform.claude.com/docs/en/api/errors](https://platform.claude.com/docs/en/api/errors)

[13] Anthropic. Streaming Messages — Server-Sent Events & Error Events (2026) [https://platform.claude.com/docs/en/build-with-claude/streaming](https://platform.claude.com/docs/en/build-with-claude/streaming)

[14] WHATWG. HTML Living Standard — Section 9.2 Server-Sent Events (2026) [https://html.spec.whatwg.org/multipage/server-sent-events.html](https://html.spec.whatwg.org/multipage/server-sent-events.html)

[15] R. Fielding, M. Nottingham, J. Reschke (IETF). RFC 9110: HTTP Semantics — Section 9.2.2 Idempotent Methods (2022) [https://www.rfc-editor.org/rfc/rfc9110.html](https://www.rfc-editor.org/rfc/rfc9110.html)

[16] Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E. Gonzalez, M. Waleed Kadous, Ion Stoica. RouteLLM: Learning to Route LLMs with Preference Data (ICLR 2025 / arXiv:2406.18665) (2025) [https://arxiv.org/abs/2406.18665](https://arxiv.org/abs/2406.18665)

[17] Lingjiao Chen, Matei Zaharia, James Zou. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance (arXiv:2305.05176) (2023) [https://arxiv.org/abs/2305.05176](https://arxiv.org/abs/2305.05176)

[18] Marc Brooker (AWS Builders' Library). Timeouts, retries, and backoff with jitter (2019) [https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)

[19] Betsy Beyer, Chris Jones, Jennifer Petoff, Niall Richard Murphy (Google SRE Book). Chapter 21: Handling Overload (2016) [https://sre.google/sre-book/handling-overload/](https://sre.google/sre-book/handling-overload/)

[20] OpenAI Status. API, ChatGPT & Sora Facing Issues — December 11, 2024 Outage Post-mortem (2024) [https://status.openai.com/incidents/ctrsv3lwd797](https://status.openai.com/incidents/ctrsv3lwd797)

[21] Anthropic Engineering. A postmortem of three recent issues (2025) [https://www.anthropic.com/research/a-postmortem-of-three-recent-issues](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)

[22] BerriAI / LiteLLM. GitHub Issue #35578: Mid-stream fallback resolves fallbacks by the selected deployment instead of the requested model_group (2026) [https://github.com/BerriAI/litellm/issues/35578](https://github.com/BerriAI/litellm/issues/35578)

[23] BerriAI / LiteLLM. GitHub Issue #55036: A connection lost after the provider read the request is retried twice, then sent to the fallback (2026) [https://github.com/BerriAI/litellm/issues/55036](https://github.com/BerriAI/litellm/issues/55036)

[24] BerriAI / LiteLLM. GitHub Issue #49795: A reasoning-only prefix sets sent_first_chunk, so a mid-stream failure loses its fallback (2026) [https://github.com/BerriAI/litellm/issues/49795](https://github.com/BerriAI/litellm/issues/49795)

[25] Envoy Proxy. Priority levels — Upstream Load Balancing Architecture (2026) [https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/load_balancing/priority](https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/load_balancing/priority)

[26] Portkey. Smart Fallback with Model-Optimized Prompts (2026) [https://portkey.ai/docs/guides/use-cases/smart-fallback-with-model-optimized-prompts](https://portkey.ai/docs/guides/use-cases/smart-fallback-with-model-optimized-prompts)

[27] Portkey. Guardrails — 246 & 446 Status Codes and Fallback Integration (2026) [https://portkey.ai/docs/product/guardrails](https://portkey.ai/docs/product/guardrails)

---

上一篇：[AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md) · [目录](./README.md) · 下一篇：[AI-15｜模型网关与治理｜量化、推理引擎升级与线上质量漂移：FP8/INT4 数值退化、非确定性复现与发布评测门禁](./15-quantization-drift-eval-gates.md)
