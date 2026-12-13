# AI-18｜Agent 与 AI 经济性｜Agent 运行时可靠性与防失控：工具调用循环、步数/成本熔断、状态持久化与沙箱池化

> **一句话**：单次 LLM 调用升级为自主多步 Agent 循环后，可靠性以 $`p^k`$ 指数衰减，每轮追加工具观测的全量前缀重喂又把累计输入推向 $`O(k^2)`$ 二次膨胀。生产级运行时依赖模型外四道硬护栏：三元预算熔断加调用指纹、幂等键与副作用分级门禁、超步检查点持久化，以及带心跳收割的微虚机预热池。
>
> 🎯 **这篇文档解决什么问题**：线上 Agent 常出现四个反直觉现象：单步成功率 95% 串联 20 步只剩 35.85%，盲目重试在确定性错误下只放大流量；50 步轨迹累计输入 2,037,500 Token，仅因系统提示词夹带秒级时间戳就让 5 分钟缓存失效、费用从 1.10 放大 7.1 倍至 7.87 USD；第 19 步节点重启令无检查点编排器回退第 1 步白烧 76.0 s 与 332,500 Token 并重复写库；3 倍突发下沙箱冷启队列把获取 P99 推至 9,520 ms，异常断连还会绕过超时留下大量僵尸微虚机。
>
> 使用方式：第 1 章讲 $`p^k`$ 衰减、重试剪刀差与循环指纹；第 2 章算 $`O(k^2)`$ 膨胀、Prompt Caching 与三元熔断；第 3 章讲副作用分级、幂等键与检查点恢复；第 4 章量化沙箱预热池排队与僵尸收割；第 5 章复盘三起 2026 年开源缺陷调查与一组端到端推演。值班排障直接看第 6 章。公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **多步串联令高单步准确率下滑，重试是否划算取决于故障独立性**：ReAct 将推理与工具动作交错成动态闭环[[1]](https://arxiv.org/abs/2210.03629)，τ-bench 的 `pass^k` 评测证实前沿函数调用模型单次成功率不足 50%、零售域 `pass^8` 低于 25%[[2]](https://arxiv.org/abs/2406.12045)。按 `calc/18.py`，95% / 98% / 99% 单步成功率串联 20 步分别跌至 35.85% / 66.76% / 81.79%；每步 1 次独立重试可将 95% × 20 步拉回 95.12%，单次成功任务期望调用反从 35.79 降至 21.56，但面对 10% 条件成功率的相关确定性错误仅微升至 39.82% 且多耗 9.4% 无效流量。
- **前缀线性追加制造 $`O(k^2)`$ 二次账单，动态前缀击穿缓存可令费用放大 4.7 至 7.1 倍**：初始前缀 4,000 Token、每步净增 1,500 Token（300 输出 + 1,200 观测）时，累计输入从 5 步 35,000 跃至 20 步 365,000 与 50 步 2,037,500 Token。按 Claude Sonnet 4.6 公开单价（输入 3.00 / 输出 15.00 USD/1M、5 分钟写 1.25×、读 0.10×）[[5]](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)，20 步由无缓存 `$1.1850` 降至 5 分钟缓存 0.3116 USD（省 73.7%），50 步由 6.3375 降至 1.1036 USD（省 82.6%）；动态时间戳击穿前缀则推高至 1.46 USD（4.7 倍）与 7.87 USD（7.1 倍）。
- **单靠步数上限兜不住费用，配置合并缺陷还会令步数护栏静默失效**：OpenAI Agents SDK 默认 `DEFAULT_MAX_TURNS = 10`[[28]](https://github.com/openai/openai-agents-python/blob/main/src/agents/run_config.py)（越限抛 `MaxTurnsExceeded`）[[7]](https://openai.github.io/openai-agents-python/running_agents/)并默认 `reset_tool_choice=True`[[8]](https://openai.github.io/openai-agents-python/agents/)；但 LangGraph Issue #9416 / PR #9417 揭示，`merge_configs` 按魔数值判等导致等于环境变量默认值的显式 `recursion_limit=1000` 被丢弃、遗留 9,999 超步上限[[22]](https://github.com/langchain-ai/langgraph/issues/9416)[[23]](https://github.com/langchain-ai/langgraph/pull/9417)。按 128K 滑窗算例，9,999 次 LLM 调用累计输入 1,274,684,500 Token、账单高达 3,869.05 USD（滑窗失效后缓存版仍达 3,854.81 USD；即便在「模型+工具」双节点每轮耗 2 超步的典型图里折合 5,000 次模型调用，无缓存敞口仍达 1,926.94 USD）。
- **超步检查点把崩溃重算压低 91.0%，写工具依赖确定性幂等键防重放**：LangGraph 在超步边界落盘快照并记挂起写[[13]](https://docs.langchain.com/oss/python/langgraph/checkpointers)[[14]](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)，Temporal 借 Event History 重放跳过已完成 Activity[[15]](https://docs.temporal.io/evaluate/understanding-temporal)。20 步轨迹第 19 步崩溃时，无检查点浪费 332,500 Token、`$1.0830` 与 76.0 s；同步检查点仅重跑第 19 步（31,000 Token、`$0.0975`、4.5 s），省 91.0% 费用与 94.1% 耗时。写操作需透传 `Idempotency-Key`[[11]](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/)[[12]](https://docs.stripe.com/api/idempotent_requests)，且不信任远端 MCP `ToolAnnotations`[[9]](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)[[10]](https://modelcontextprotocol.io/specification/2025-06-18/schema)。
- **沙箱池尾延迟在冷启排队，容量隐患在泄漏僵尸**：Firecracker VMM 内存底噪 `<= 5 MiB`、启动 `<= 125 ms`[[16]](https://www.usenix.org/conference/nsdi20/presentation/agache)[[17]](https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md)，端到端冷启常达 800 ms。稳态 8/s 遇 15 s、24/s（3 倍）突发且补给上限 15 VMs/s 时，零预热池获取 P99 升至 9,520 ms；140 台 CoW 预热池仅占 17.50 GiB RSS，将命中率推至 95.6%、P99 压至 386.7 ms（约 387 ms）。2% 泄漏率（如 E2B #2154 绕过 `timeoutMs`[[24]](https://github.com/e2b-dev/E2B/issues/2154)）在 24h 上限下会囤积 13,824 台僵尸（6,912.00 GiB），60 s 心跳收割压回 9.6 台（4.80 GiB）。

本篇串联全书四个维度：正确性与韧性覆盖串联衰减、循环熔断、检查点与幂等；时延与显存量化前缀二次膨胀与沙箱排队；效能与经济性对接 [AI-19](./19-ai-finops-unit-economics.md)；算力与拓扑落到 KVM 预热装箱。安全隔离见 [SEC-20](https://zyaochen.github.io/sre-security/20-agent-sandbox-llm-guardrails/)，通用持久执行引擎见 [RT-15](https://zyaochen.github.io/sre-runtime/15-durable-execution-workflows/)，遥测归因见 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)，重试与熔断见 [CTL-07](https://zyaochen.github.io/sre-control/07-retry-budget-deadline/) 与 [CTL-08](https://zyaochen.github.io/sre-control/08-circuit-breaker-outlier/)。

![四道硬护栏把自主 Agent 循环锁进可控边界](assets/18-agent-runtime-reliability/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 串联衰减与无收敛循环 | 为何单步 95% 串联 20 步只剩 35.85%，重试为何有时帮倒忙 | $`p^k`$ 衰减、独立 vs 相关重试、调用指纹熔断 | `calc/18.py`、MAST 分类 |
| 第 2 章 · 二次膨胀与三元熔断 | 为何长轨迹费用按平方涨，动态前缀为何让缓存反亏钱 | $`O(k^2)`$ 累计输入、Prompt Caching、步数/时间/美元三元帽 | `calc/18.py`、缓存命中仪表盘 |
| 第 3 章 · 幂等门禁与检查点持久 | 崩溃如何不重跑前 18 步，如何防重放重复扣款删库 | 副作用分级审批、`Idempotency-Key`、超步检查点与 Event History | LangGraph、Temporal |
| 第 4 章 · 沙箱池化与僵尸收割 | 突发为何把沙箱 P99 推到 9.5 s，僵尸为何吃满宿主机内存 | Firecracker/gVisor 选型、预热池排队、CoW 快照与心跳收割 | `calc/18.py`、Firecracker/E2B 指标 |
| 第 5 章 · 典型故障与公开事故 | 开源 Agent 运行时与沙箱在真实环境如何失控 | 配置魔数吞上限、回调泄流绕超时、强制工具首步误写 | GitHub Issue/PR 复现与算例 |
| 第 6 章 · Runbook | 值班遇费用越限、死循环或沙箱排队如何处置 | 12 条量化检查项、PromQL 与止损阈值 | PromQL、策略网关审计脚本 |

## 第 1 章 · 多步串联可靠性衰减与无收敛工具循环

单次 LLM 调用只需在一次前向传播里产出合规文本，自主 Agent 则把推理、工具调用与环境观测织成开放步数的动态反馈环[[1]](https://arxiv.org/abs/2210.03629)[[4]](https://www.anthropic.com/research/building-effective-agents)。Anthropic《Building Effective Agents》划清了两类系统的边界：工作流（Workflows）由预定义代码路径编排模型与工具，步数与分支确定；Agent 则由模型在循环中动态决定下一步调用什么工具及何时终止[[4]](https://www.anthropic.com/research/building-effective-agents)。控制权交给概率生成模型后，可靠性曲线与失效形态同步发生质变。

### 1.1 串联 $`p^k`$ 衰减与公开实证基线

设一个多步任务需连续完成 $`k`$ 个串联步骤，每步综合成功率（选对工具、填对参数、外部调用返回有效响应且模型正确解析）为 $`p`$。在各步独立且无重试下，端到端一次成功率为 $`P_{\text{e2e}}(p, k) = p^k`$；若遇错即中止，整条轨迹期望发出的 LLM 调用数为等比和：

$$\mathbb{E}[C_{\text{no-retry}}] = \sum_{j=0}^{k-1} p^j = \frac{1 - p^k}{1 - p}, \qquad C_{\text{per-success}} = \frac{\mathbb{E}[C]}{P_{\text{e2e}}}$$

公开实证反复印证了这种多步崩塌：τ-bench 提出 `pass^k` 指标度量工具调用 Agent 跨多次试验的一致性，测试表明前沿函数调用模型（如 `gpt-4o`）在真实规则约束任务中单次成功率不足 50%，零售场景 `pass^8` 更低于 25%[[2]](https://arxiv.org/abs/2406.12045)。Cemri 等人（MAST，2025）先由专家人工分析 150 条轨迹（含 3 名标注员迭代校准的一致性 $`\kappa = 0.88`$）提炼出 14 种失败模式并归为三类：系统设计缺陷、Agent 间失调与任务验证缺失，再通过 LLM 评判流水线扩展标注了 7 个多 Agent 框架的 1,600 余条基准轨迹，其中步骤重复（15.7%）、缺少停止条件意识（12.4%）与缺失/错误验证（合计 17.3%）均位居高频失败模式[[3]](https://arxiv.org/abs/2503.13657)。一旦再叠加多层子 Agent 扇出（主 Agent 调 $`m`$ 个子 Agent 各跑 $`k`$ 步），全量汇总成功率会进一步退化至 $`p^{m \cdot k}`$，因此能用确定性工作流解决的子流程不宜交给开放循环[[4]](https://www.anthropic.com/research/building-effective-agents)。

### 1.2 单步重试的剪刀差：独立瞬态失败与相关确定性失败

给每步加上最多 1 次重试（单步至多 2 次尝试）后，收益与代价完全取决于错误是否独立：
- **独立瞬态故障**（网络超时、上游 503、偶发采样格式错）：重试以同样概率 $`p`$ 成功，有效单步成功率升至 $`p_1 = 1 - (1 - p)^2 = p(2 - p)`$，单步期望调用为 $`2 - p`$，整条轨迹期望调用 $`\mathbb{E}[C_{\text{r1}}] = (2 - p)(1 - p_1^k) / (1 - p_1)`$。
- **相关确定性故障**（权限 403、主键不存在、参数语义误解）：未注入新线索时重试条件成功率极低（示意取 $`p_{\text{cond}} = 0.10`$），有效单步成功率仅 $`p_{\text{corr}} = p + (1 - p) p_{\text{cond}}`$，单步期望调用仍为 $`2 - p`$。

运行 `python3 calc/18.py` 对 $`p \in \{95\%, 98\%, 99\%\}`$、$`k \in \{5, 10, 20, 30\}`$ 精确核算如下：

| 单步 $`p`$ | 步数 $`k`$ | 无重试成功率 | 无重试期望调用 | 无重试每成功调用 | 1 次独立重试成功率 | 独立重试期望调用 | 独立重试每成功调用 | 1 次相关故障成功率 | 相关故障期望调用 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 95% | 5 | 77.38% | 4.52 | 5.85 | 98.76% | 5.22 | 5.29 | 79.44% | 4.80 |
| 95% | 10 | 59.87% | 8.03 | 13.40 | 97.53% | 10.38 | 10.65 | 63.10% | 8.61 |
| 95% | 20 | 35.85% | 12.83 | 35.79 | 95.12% | 20.51 | 21.56 | 39.82% | 14.04 |
| 95% | 30 | 21.46% | 15.71 | 73.18 | 92.77% | 30.38 | 32.75 | 25.12% | 17.47 |
| 98% | 5 | 90.39% | 4.80 | 5.31 | 99.80% | 5.10 | 5.11 | 91.32% | 4.92 |
| 98% | 10 | 81.71% | 9.15 | 11.19 | 99.60% | 10.18 | 10.22 | 83.39% | 9.41 |
| 98% | 20 | 66.76% | 16.62 | 24.89 | 99.20% | 20.32 | 20.49 | 69.54% | 17.26 |
| 98% | 30 | 54.55% | 22.73 | 41.66 | 98.81% | 30.42 | 30.79 | 57.99% | 23.81 |
| 99% | 5 | 95.10% | 4.90 | 5.15 | 99.95% | 5.05 | 5.05 | 95.58% | 4.96 |
| 99% | 10 | 90.44% | 9.56 | 10.57 | 99.90% | 10.10 | 10.11 | 91.36% | 9.70 |
| 99% | 20 | 81.79% | 18.21 | 22.26 | 99.80% | 20.18 | 20.22 | 83.46% | 18.56 |
| 99% | 30 | 73.97% | 26.03 | 35.19 | 99.70% | 30.26 | 30.35 | 76.24% | 26.66 |

数字呈现两道剪刀差：第一，单步从 99% 退化到 95% 在单轮测试只差 4 个百分点，串联 20 步后端到端成功率从 81.79% 跌至 35.85%，30 步跌至 21.46%，模型量化或提示词变更上线前需测完整多步轨迹（评测门禁见 [AI-15](./15-quantization-drift-eval-gates.md)）。第二，在 95% × 20 步下，对独立瞬态错加 1 次重试虽把单次运行期望调用从 12.83 抬到 20.51（更多任务活过前几步），但因成功率跃至 95.12%，平摊到每条成功任务的调用数反而从 35.79 降到 21.56（降 39.8%）；相反，对相关确定性错做重试只把成功率微调至 39.82%，却多灌 9.4% 无效调用（每成功任务仍需 35.27 次），极易诱发下游重试风暴（见 [CTL-07](https://zyaochen.github.io/sre-control/07-retry-budget-deadline/) 与 [AI-14](./14-model-gateway-routing-fallback.md)）。

![单步 95% 串联 20 步跌至 35.85%，独立重试拉回 95.12%](assets/18-agent-runtime-reliability/fig-02.svg)

### 1.3 无收敛工具循环与确定性指纹熔断

比早退更危险的是无收敛循环——Agent 既不完成也不报错退出，常见于三种形态：同参报错死循环（工具返回 MCP `isError: true`[[9]](https://modelcontextprotocol.io/specification/2025-06-18/server/tools) 而模型原样重发）、双动作乒乓振荡（在工具 A 与 B 间反复切换、HTTP 全 200 致常规错误告警失明）、以及采样配置锁死（持续透传 `tool_choice="required"` 迫使模型每轮继续调工具；OpenAI Agents SDK 默认设 `reset_tool_choice=True` 在首轮调用后自动复位为 `"auto"`[[8]](https://openai.github.io/openai-agents-python/agents/)）。

![无收敛工具循环把单次报错放大为二次 Token 账单](assets/18-agent-runtime-reliability/fig-03.svg)

长上下文里自然语言禁止条款依从性不稳定，工具网关需内置确定性的调用指纹与周期振荡拦截器：对每次调用计算规范化指纹 `fp = sha256(tool_name + ":" + canonical_json(args))[:16]`；若最近 6 步滑窗内同参指纹命中 2 次，或最近 6 步呈现 `A -> B -> A -> B -> A -> B` 周期振荡且观测哈希无新增变化，直接短路拦截并返回结构化中止信号。同时在 MCP 响应包装层把 400/401/403/404 与 Schema 校验失败显式标为 `non_retryable`，剥离数千字符原始堆栈、仅保留简短修正提示，既斩断无效重试，也避免垃圾报错文本污染后续前缀。

## 第 2 章 · 多步上下文二次 Token 膨胀与三元预算熔断

串联衰减决定任务成败，上下文线性追加制造的二次 Token 膨胀则决定一次失控循环会把现金账单与推理集群 KV 池打穿到何种量级。

### 2.1 累计输入 Token 的 $`O(k^2)`$ 算术与 Prompt Caching 盈亏线

无状态推理 API 要求每一步重发完整历史。设初始前缀（系统提示词 + 工具 Schema + 用户任务）为 $`S_0`$，每步输出 $`O`$ Token、工具观测 $`R`$ Token，净增 $`\Delta = O + R`$。第 $`i`$ 步输入 $`S_i = S_0 + (i - 1)\Delta`$，累计输入与输出为：

$$T_{\text{in}}(k) = \sum_{i=1}^{k} \bigl(S_0 + (i - 1)\Delta\bigr) = k S_0 + \frac{k(k - 1)}{2}\Delta, \qquad T_{\text{out}}(k) = k O$$

二次项 $`\frac{1}{2}\Delta k^2`$ 使步数翻倍时输入逼近 4 倍。由于相邻两步严格共享前缀，前缀缓存（API Prompt Caching 与自建集群 RadixAttention，见 [AI-11](./11-kv-cache-prefix-routing.md)）成为压平二次项的核心杠杆。核对两家主流平台官方文档：
- **Anthropic Claude Platform**[[5]](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：按固定顺序 `tools -> system -> messages` 哈希匹配至 `cache_control: {"type": "ephemeral"}` 断点；默认 5 分钟 TTL 写入倍率 `1.25x`、1 小时 TTL 写入 `2x`、命中读取标准倍率 `0.1x`（90% 折扣），TTL 自请求开始而非响应结束起算（若单次流式生成占去 4 分钟，下轮需在约 1 分钟内发起）。
- **OpenAI API**[[6]](https://developers.openai.com/api/docs/guides/prompt-caching)：支持模型默认自动开启，GPT-5.6 及之后最小可缓存前缀 1,024 Token，复用输入最高省 95%；变更模型、工具定义或推理挡位均会令缓存失配。

盈亏平衡立即可算：5 分钟缓存写 1 次加读 1 次总倍率 `1.25 + 0.10 = 1.35 < 2.00`，命中 1 次即回本；1 小时缓存写 1 次加读 2 次为 `2.20 < 3.00`，需 2 次以上命中且单步间隔常超 5 分钟才划算。全命中时，缓存写入退回线性 $`W_{\text{cache}}(k) = S_0 + (k - 1)\Delta`$，二次项全部落入 `0.10x` 读单价 $`R_{\text{cache}}(k) = T_{\text{in}}(k) - W_{\text{cache}}(k)`$。

采用示意轨迹参数（$`S_0 = 4{,}000`$、$`O = 300`$、$`R = 1{,}200`$、$`\Delta = 1{,}500`$ tok/步）与 Claude Sonnet 4.6 公开单价（基础输入 3.00 USD/1M、输出 15.00 USD/1M、5 分钟写 3.75 USD/1M、1 小时写 6.00 USD/1M、命中读 0.30 USD/1M）[[5]](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)，`python3 calc/18.py` 给出五种策略精确对照：

| 步数 $`k`$ | 末步上下文 (tok) | 累计输入 $`T_{\text{in}}`$ | 累计输出 $`T_{\text{out}}`$ | 无缓存 (USD) | 5 分钟缓存 (USD) | 1 小时缓存 (USD) | 动态前缀击穿 (USD) | 16K 滑窗无缓存 (USD) | 5 分钟总省幅 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 10,000 | 35,000 | 1,500 | 0.1275 | 0.0675 | 0.0900 | 0.1537 | 0.1275 | 47.1% |
| 10 | 17,500 | 107,500 | 3,000 | 0.3675 | 0.1376 | 0.1770 | 0.4481 | 0.3630 | 62.6% |
| 20 | 32,500 | 365,000 | 6,000 | 1.1850 | 0.3116 | 0.3848 | 1.4588 | 0.8880 | 73.7% |
| 30 | 47,500 | 772,500 | 9,000 | 2.4525 | 0.5306 | 0.6375 | 3.0319 | 1.4130 | 78.4% |
| 50 | 77,500 | 2,037,500 | 15,000 | 6.3375 | 1.1036 | 1.2780 | 7.8656 | 2.4630 | 82.6% |
| 100 | 152,500 | 7,825,000 | 30,000 | 23.9250 | 3.3236 | 3.6667 | 29.7937 | 5.0880 | 86.1% |

表内数字凸显三条运维规律：其一，20 步下 5 分钟缓存把费用从 `$1.1850`（约 1.19 USD）压至 0.3116 USD（0.31 USD，省 73.7%，纯输入省 79.8%），50 步从 6.34 USD 压至 1.10 USD（省 82.6%，纯输入省 85.6%），100 步省 86.1%（纯输入省 87.8%）；其二，若系统提示词头部夹入秒级时间戳、动态重排的工具数组或中途原地改写旧消息，每步失配却照付 1.25× 写入溢价，20 步跳至 1.46 USD（命中态的 4.7 倍），50 步跳至 7.87 USD（命中态的 7.1 倍）；其三，逐轮丢弃最老消息的 16K 滑窗虽把 20 步无缓存压到 0.89 USD，但头部左移令前缀缓存全失效，反而比单调追加加 5 分钟缓存贵 2.85 倍，正确做法是保持历史单调追加，仅在越过 64K–80K 阈值时触发低频批摘要压缩。

![50 步多轮轨迹开启 5 分钟缓存可把费用压低 82.6%](assets/18-agent-runtime-reliability/fig-04.svg)

![20 步 Agent 轨迹五种上下文策略费用跨度达 4.7 倍](assets/18-agent-runtime-reliability/fig-05.svg)

### 2.2 三元硬熔断：步数、墙钟与美元预算联合兜底

仅配步数上限无法锁死账单。`calc/18.py` 测算了 128K 上下文上限（第 84 步起触发滑窗左移使前缀缓存失效）下，不同步数上限的单会话最坏费用敞口：

| 步数上限 $`k_{\lim}`$ | 典型来源 | 128K 窗内累计输入 | 累计输出 | 无缓存 (USD) | 5 分钟缓存+滑窗失效 (USD) | 滑窗失效步数 |
|---:|---|---:|---:|---:|---:|---:|
| 10 | OpenAI Agents SDK 默认 `DEFAULT_MAX_TURNS`[[28]](https://github.com/openai/openai-agents-python/blob/main/src/agents/run_config.py) | 107,500 | 3,000 | 0.37 | 0.14 | 0 |
| 25 | LangGraph 历史默认上限 | 550,000 | 7,500 | 1.76 | 0.42 | 0 |
| 50 | 复杂代码修复显式上限 | 2,037,500 | 15,000 | 6.34 | 1.10 | 0 |
| 200 | 宽松研究型 Agent | 20,412,500 | 60,000 | 62.14 | 47.90 | 117 |
| 1,000 | 环境变量显式收紧值（见第 5.1 节） | 122,812,500 | 300,000 | 372.94 | 358.70 | 917 |
| 9,999 | 配置合并缺陷遗留绑定值[[22]](https://github.com/langchain-ai/langgraph/issues/9416)[[23]](https://github.com/langchain-ai/langgraph/pull/9417) | 1,274,684,500 | 2,999,700 | 3,869.05 | 3,854.81 | 9,916 |

上表按每步 1 次 LLM 调用计（注：LangGraph 的 `recursion_limit` 计超步，双节点「模型+工具」循环每 2 超步发起 1 次模型调用，对应费用约折半），10 步到 9,999 步的费用敞口相差超一万倍（0.37 USD 对 3,869.05 USD），滑窗启动后缓存几乎失效（3,854.81 USD 贴平无缓存）。再叠加单 turn 并行工具扇出（OpenAI Agents SDK 中同轮多个工具调用仅计 1 个 turn[[7]](https://openai.github.io/openai-agents-python/running_agents/)）、单次巨型日志塞满窗口与主/子 Agent 递归放大，线上需要跨主/子 Agent 共享的四维 `ExecutionBudget` 硬控制器（`max_turns`、`max_tool_calls`、`max_wall_seconds`、`max_cost_usd` 如单会话预算线 `$0.50`），调用前预扣、返回后按 `usage` 核销，并在模型网关层叠设按 `run_id` 与租户的 Token/美元硬锁（[AI-13](./13-llm-slo-token-rate-limiting.md)）。越限时预留 1 次无工具（`tools=[]`、`max_tokens=512`）软着陆总结调用交回已完成进展，并向 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/) 上报 `budget_exhausted`；单次工具观测进入历史前按 2,000 Token 硬截断，大文本外置存储仅回传摘要与路径。

## 第 3 章 · 工具幂等键、副作用分级门禁与检查点式状态持久化

锁死循环与费用边界后，长周期 Agent 的下一道硬门槛是进程易失性与外部状态一致性：Pod 滚动更新、OOM 或 Spot 回收发生在第 19 步时，裸内存循环既白烧前 18 步的二次前缀费用，又可能在重跑时把已生效的写操作重复提交。把副作用分级门禁、确定性幂等键与超步检查点成对落地，才能安全断点续跑。

### 3.1 副作用三级分类与 MCP 注解不可信边界

策略网关在工具注册入库时，将所有工具划入平台侧独立维护的三级副作用目录：

| 副作用分级 | 典型动作 | 自动重试策略 | 幂等键要求 | 审批与门禁策略 |
|---|---|---|---|---|
| L0 · 只读查询 | 查文档、`SELECT`、列目录、查监控 | 允许 429/5xx/超时有界退避重试 | 可选（读缓存去重） | 校验读权限后自动放行 |
| L1 · 可逆/幂等写 | 建草稿工单、更新配置、推分支 PR | 仅在携带确定性 `Idempotency-Key` 后允许重试 | 强制要求服务端 24h 去重 | 按配额自动放行并记审计日志 |
| L2 · 不可逆/高危写 | 生产删表、资金划转、对外群发、提权发版 | 禁止静默重试，超时期满转人工核对状态 | 强制幂等键 + 参数摘要签名 | 强制挂起，人类确认参数摘要后单次放行 |

接入 MCP 生态时需严防信任错位。MCP 2025-06-18 Schema 在 `ToolAnnotations` 中提供了 `readOnlyHint`、`destructiveHint`、`idempotentHint` 与 `openWorldHint`[[10]](https://modelcontextprotocol.io/specification/2025-06-18/schema)，但两份官方规范明确警示：所有注解属性都只是提示（hints），除非来自明确受信任的服务端，客户端一律按不可信对待，宿主应用宜保留人类在环（human in the loop）的拒绝能力[[9]](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)[[10]](https://modelcontextprotocol.io/specification/2025-06-18/schema)。生产策略网关只认平台审核并哈希锁定的本地分级表，不拿远端自报注解作免审放行依据（工具投毒防御见 [SEC-20](https://zyaochen.github.io/sre-security/20-agent-sandbox-llm-guardrails/)）。

### 3.2 确定性 `Idempotency-Key` 构造与网关去重表

跨网执行 `POST`/`PATCH` 遇读超时或进程崩溃时，调用方无法区分「请求未到达」还是「已落库但回包丢失」。IETF 草案 `draft-ietf-httpapi-idempotency-key-header` 规定用 `Idempotency-Key` 头令非幂等写具备容错重试能力，并允许服务端可选校验载荷指纹[[11]](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/)；Stripe API 实践则采用高熵键（建议 UUIDv4，上限 255 字符）、服务端保留结果至少 24 小时并在重放时校验参数一致[[12]](https://docs.stripe.com/api/idempotent_requests)。

在 Agent 运行时中，若每次重试在内存里随机生成 `uuid4()`，崩溃恢复后换键即令去重失效。正确做法是将去重键确定性地锚定到持久化轨迹坐标：

```text
idempotency_key = sha256(f"{thread_id}:{superstep_id}:{tool_call_id}:{canonical_args_hash}")[:40]
```

同一会话线程、超步与逻辑 `tool_call_id` 无论跨节点重放多少次都派生同一键；模型在后续超步改参重调则自然得到新键。对尚未原生支持 `Idempotency-Key` 的遗留内部 API，策略网关可用 PostgreSQL 唯一主键表 `(idempotency_key PRIMARY KEY, args_sha256, status, response_payload, expires_at)` 锁住单次执行：首次以 `INSERT ... ON CONFLICT DO NOTHING` 抢占 `IN_PROGRESS`，重放命中 `SUCCEEDED` 且参数哈希一致直接回放结果，参数不匹配返回 `422`，并发在途命中 `IN_PROGRESS` 返回 `409` 防双飞穿透。

![不可逆工具调用须经幂等键、策略门禁与人工审批](assets/18-agent-runtime-reliability/fig-06.svg)

### 3.3 超步检查点与事件溯源重放的恢复算术

写工具具备幂等性后即可引入持久执行（通用事件溯源重放与版本演进见 [RT-15](https://zyaochen.github.io/sre-runtime/15-durable-execution-workflows/)）。生产主要有两条路线：LangGraph Checkpointers 按 `thread_id` 在超步边界写 `PostgresSaver` 快照，并用挂起写（pending writes）保留同超步并行成功节点的产出，提供 `exit`/`async`/`sync` 三档持久模式（副作用前持久键场景官方推荐 `sync`）[[13]](https://docs.langchain.com/oss/python/langgraph/checkpointers)[[14]](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)，工程上建议含写或超 5 步的图统一启用 `sync` 同步落盘；Temporal 则将确定性控制环放进 Workflow、将 LLM 与工具调用放进 Activity，Worker 宕机或人类审批挂起数天（零常驻进程）后靠重放只追加 Event History 跳过已完成 Activity 续跑[[15]](https://docs.temporal.io/evaluate/understanding-temporal)。两者均提供至少一次语义，故与确定性幂等键互为前提，且大体积截图/日志应存对象存储仅在快照留 URI。

沿用 20 步基线（墙钟 80.0 s、单步 4.0 s、无缓存 `$1.1850`、5 分钟缓存 0.3116 USD），设 `sync` 落盘 25 ms/步（全周期 0.50 s），`python3 calc/18.py` 测算第 $`c \in \{5, 10, 15, 19\}`$ 步崩溃的浪费对照：

| 崩溃步 $`c`$ | 无检查点浪费输入 (tok) | 无检查点无缓存 (USD) | 无检查点 5m 缓存 (USD) | 无检查点耗时 | 检查点重跑输入 (tok) | 检查点无缓存 (USD) | 检查点热 / 冷缓存 (USD) | 检查点耗时 | 费用节省 (无缓存) | 耗时节省 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 35,000 | 0.1275 | 0.0675 | 20.0 s | 10,000 | 0.0345 | 0.0127 / 0.0420 | 4.5 s | 72.9% | 77.5% |
| 10 | 107,500 | 0.3675 | 0.1376 | 40.0 s | 17,500 | 0.0570 | 0.0149 / 0.0701 | 4.5 s | 84.5% | 88.8% |
| 15 | 217,500 | 0.7200 | 0.2190 | 60.0 s | 25,000 | 0.0795 | 0.0172 / 0.0983 | 4.5 s | 89.0% | 92.5% |
| 19 | 332,500 | 1.0830 | 0.2922 | 76.0 s | 31,000 | 0.0975 | 0.0190 / 0.1208 | 4.5 s | 91.0% | 94.1% |

第 19 步崩溃时，无检查点白烧 332,500 Token、`$1.0830` 与 76.0 s，同步检查点仅重跑第 19 步 31,000 Token、`$0.0975`（5 分钟内热故障转移命中缓存仅 `$0.0190`，超 5 分钟审批冷重建前缀 `$0.1208`）与 4.5 s，节省 91.0% 费用与 94.1% 耗时。在机群统计层面，设每步节点中断率 $`q`$（滚动发布或 Spot 回收，见 [AI-04](./04-train-infer-colocation.md)），跑完 $`K=20`$ 步的期望步数为 $`\mathbb{E}[N_{\text{no-ckpt}}] = \frac{1-(1-q)^K}{q(1-q)^K}`$ 对 $`\mathbb{E}[N_{\text{ckpt}}] = \frac{K}{1-q}`$：

| 单步中断率 $`q`$ | 20 步零中断概率 | 无检查点期望步数 (倍数) | 有检查点期望步数 (倍数) | 无检查点 / 有检查点比值 |
|---:|---:|---:|---:|---:|
| 0.5% | 90.5% | 21.09 (1.05×) | 20.10 (1.01×) | 1.05× |
| 1.0% | 81.8% | 22.26 (1.11×) | 20.20 (1.01×) | 1.10× |
| 2.0% | 66.8% | 24.89 (1.24×) | 20.41 (1.02×) | 1.22× |
| 5.0% | 35.8% | 35.79 (1.79×) | 21.05 (1.05×) | 1.70× |

5.0% 单步中断率下，无检查点平均需跑 35.79 步（1.79×），检查点牢牢钉在 21.05 步（1.05×），以不到 1% 的落盘开销换取 1.70× 吞吐稳定性。

![第 19 步崩溃时超步检查点把浪费费用压低 91.0%](assets/18-agent-runtime-reliability/fig-07.svg)

## 第 4 章 · 代码与浏览器执行沙箱池化：冷启动、预热排队与僵尸收割

Coding Agent 与浏览器 Agent 需在隔离环境运行生成代码与 shell 命令。攻击面收口与出口白名单见 [SEC-20](https://zyaochen.github.io/sre-security/20-agent-sandbox-llm-guardrails/)；在运行时运维视角下，沙箱平台的两大硬约束是突发并发击穿冷启流水线制造秒级排队，以及异常断连积压僵尸微虚机耗尽内存。

### 4.1 Firecracker、gVisor 与快照恢复的选型边界

不可信生成代码不宜落入共享宿主机内核的 `runc` 容器，主流隔离底座在 Firecracker 微虚机与 gVisor 应用内核间权衡：Firecracker 是 AWS 基于 Rust 与 Linux KVM 打造的精简 VMM，官方 `SPECIFICATION.md` 持续在 CI 校验 VMM 线程内存开销 `<= 5 MiB`、`InstanceStart` 至启动完成 `<= 125 ms`[[16]](https://www.usenix.org/conference/nsdi20/presentation/agache)[[17]](https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md)，其快照支持将客机内存以写时复制（CoW）匿名映射按需加载，从同快照克隆多实例时需重置网络标识、UUID 与随机数熵源[[18]](https://github.com/firecracker-microvm/firecracker/blob/main/docs/snapshotting/snapshot-support.md)；gVisor（`runsc`）不依赖 `/dev/kvm`，由 Go 编写的用户态内核 Sentry（受 `seccomp-bpf` 约束）拦截 syscall、Gofer 代理文件 I/O，推荐启用 Systrap 平台[[19]](https://gvisor.dev/docs/architecture_guide/intro/)[[20]](https://gvisor.dev/docs/architecture_guide/performance/)，适合普通云 VM 的 K8s 节点但密集小文件 I/O 代理开销偏高；托管沙箱 E2B 基于 Firecracker 提供全状态 `pause`/`resume`（绕开 Hobby 1 小时 / Pro 24 小时连续上限），官方基线为暂停约 4 秒 / GiB 内存、恢复约 1 秒，且暂停态默认无限期保留，需显式配置保留期防存储堆积[[21]](https://docs.e2b.dev/sandbox/persistence)。

| 维度 | Firecracker（裸金属 KVM） | Firecracker CoW 快照恢复 | gVisor (`runsc` + Systrap) | 原生 `runc`（仅限可信工具） |
|---|---|---|---|---|
| 隔离机制 | 独立内核 + KVM 虚拟化[[16]](https://www.usenix.org/conference/nsdi20/presentation/agache) | 同左，内存 CoW 匿名映射[[18]](https://github.com/firecracker-microvm/firecracker/blob/main/docs/snapshotting/snapshot-support.md) | 用户态 Sentry + Gofer 代理[[19]](https://gvisor.dev/docs/architecture_guide/intro/) | 共享宿主机内核 |
| 启动与恢复 | VMM `<= 125 ms`[[17]](https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md)；端到端冷启 500–800 ms | 本地数十至百 ms；远端对象存储恢复约 1 s[[21]](https://docs.e2b.dev/sandbox/persistence) | 百 ms 级，受镜像层影响 | 数十至百 ms 级 |
| 内存开销 | VMM `<= 5 MiB`[[17]](https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md)，客机定额 | 共享基础页，闲置 CoW RSS 约 128 MiB | 进程动态分配，无客机碎片 | 最低 |
| 系统调用/I/O | 接近原生（`virtio`） | 首次缺页略慢，热后近原生 | 密集 syscall/小文件开销偏高[[20]](https://gvisor.dev/docs/architecture_guide/performance/) | 原生 |

### 4.2 预热池容量与突发并发冷启动排队模型

虽然 VMM 启动不到 125 ms，但生产一次完整冷启还需调度选机、配 TAP 网卡与 IP、挂只读根盘与 overlayfs、启动客户机守护进程（如 `envd`）并健康握手，端到端 $`T_{\text{cold}}`$ 常达 600–900 ms。突发流量越过集群冷启补给上限 $`R_{\text{boot}}`$ 时，等待队列线性堆积。

用 `python3 calc/18.py` 仿真示意中型沙箱集群：稳态到达率 $`\lambda_{\text{base}} = 8.0`$ 台/s、平均持有 $`H = 12.0`$ s（稳态活跃 96 台）；并行冷启槽位 $`C_{\text{boot}} = 12`$、$`T_{\text{cold}} = 800`$ ms（最大补给 $`R_{\text{boot}} = 15.0`$ VMs/s）；预热领用 $`T_{\text{warm}} = 20`$ ms，闲置 CoW RSS 128 MiB（名义配额 512 MiB）；遭遇 15.0 s、24.0 台/s（3 倍）突发（360 次请求，净缺口 $`(24 - 15) \times 15 = 135`$ 台）：

| 预热池目标 $`W`$ (台) | 预热命中 | 冷启降级 | 命中率 | 获取 P50 (ms) | 获取 P95 (ms) | 获取 P99 (ms) | 最大延迟 (ms) | 闲置 CoW RSS (GiB) | 名义配额 RAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 360 | 0.0% | 5,020.0 | 9,220.0 | 9,520.0 | 9,520.0 | 0.00 | 0.00 |
| 30 | 54 | 306 | 15.0% | 3,170.0 | 7,070.0 | 7,670.0 | 7,670.0 | 3.75 | 15.00 |
| 60 | 132 | 228 | 36.7% | 1,020.0 | 5,220.0 | 5,520.0 | 5,520.0 | 7.50 | 30.00 |
| 100 | 244 | 116 | 67.8% | 20.0 | 2,653.3 | 2,953.3 | 2,953.3 | 12.50 | 50.00 |
| 140 | 344 | 16 | 95.6% | 20.0 | 20.0 | 386.7 | 386.7 | 17.50 | 70.00 |
| 180 | 360 | 0 | 100.0% | 20.0 | 20.0 | 20.0 | 20.0 | 22.50 | 90.00 |

注：`W=30` 命中 54 次源于前 1.25 s 池未抽干前，自 `t = 0.80 s` 完工的首批补给微虚机即时回填池内。工程预热池定容公式由此确立：

$$W_{\text{target}} \ge \max\!\left(0,\; (\lambda_{\text{burst}} - R_{\text{boot}}) \cdot D\right) + \lambda_{\text{burst}} \cdot T_{\text{cold}}$$

本例净缺口 135 台叠加首轮 800 ms 管道缓冲约 19 台，理论零排队拐点在 154 台左右。零预热池下 P99 高达 9,520 ms（P50 5,020 ms）；扩至 `W=100` 时 P99 仍有 2,953.3 ms（约 2,953 ms）；跨过 135 台缺口线扩至 `W=140`，全集群仅增 17.50 GiB CoW 常驻内存，就把命中率拉至 95.6%、P95 压回 20.0 ms，P99 压缩 24.6 倍至 386.7 ms（约 387 ms）。

![预热池扩至 140 后，3 倍突发沙箱获取 P99 降至 387 ms](assets/18-agent-runtime-reliability/fig-08.svg)

### 4.3 单向状态机、进程组强杀与僵尸收割算术

沙箱池严格执行单向状态机 `BOOTING -> WARM -> LEASED -> EXECUTING -> DRAINING -> DESTROYED`，凡执行过用户代码的脏沙箱一律销毁、不回池复用，避免前序租户文件或后台进程残留污染。

针对异常路径未正常释放引发的僵尸积压，设稳态 8.0 台/s 中有 2% 泄漏（0.16 台/s，配额 512 MiB），`calc/18.py` 给出四种回收策略的利特尔定律稳态库存：

| 回收策略 | 等效最大 TTL | 稳态僵尸数 | 泄漏内存配额 (GiB) | 相对 24h 压缩比 |
|---|---:|---:|---:|---:|
| 无心跳回收（24h 连续运行上限[[21]](https://docs.e2b.dev/sandbox/persistence)） | 86,400 s | 13,824.0 | 6,912.00 | 1.0× |
| 默认 1h 连续运行上限[[21]](https://docs.e2b.dev/sandbox/persistence) | 3,600 s | 576.0 | 288.00 | 24.0× |
| 单沙箱硬 TTL 300 s（5 min） | 300 s | 48.0 | 24.00 | 288.0× |
| 硬 TTL + 60 s 心跳租约收割 | 60 s | 9.6 | 4.80 | 1,440.0× |

仅 2% 泄漏率在 24 小时上限下就能囤出 13,824 台僵尸（6,912.00 GiB 内存），是正常 96 台活跃业务量的 144 倍。根治依赖三层协同：客户机内以独立进程组（`setsid`）启动命令、超时向整个进程组发 `SIGTERM` 后 2 s 补 `SIGKILL` 防孤儿进程逃逸；宿主机控制面施加外部硬 TTL（如 300 s）与 `cgroup v2` 限额（`pids.max=64`、`memory.max=512M`），不依赖客户机 `envd` 存活；编排器每 15–20 s 续租，超 60 s 无心跳即由收割器按显式策略 `pause`（配保留期 TTL）或 `kill`，把僵尸压回 9.6 台（4.80 GiB）。

## 第 5 章 · 典型故障与公开事故：护栏静默失效与沙箱失控

线上 Agent 失控往往不是因为完全没配护栏，而是护栏在配置合并、流式异常或工具过滤的边角路径上静默失效。本章复盘三起 2026 年开源运行时与沙箱的公开缺陷调查，并给出四层护栏协同止损的机制推演。

### 5.1 【公开事件·审计报告】LangGraph Issue #9416 / PR #9417 与 Issue #7314（2026 年）：配置魔数判等静默吞掉 `recursion_limit`，失控循环直冲 9,999 步

2026 年 3 月 27 日的 Issue #7314 与 10 月 23 日的 Issue #9416 暴露了 LangGraph 配置合并缺陷（10 月 24 日 PR #9417 修复）[[22]](https://github.com/langchain-ai/langgraph/issues/9416)[[23]](https://github.com/langchain-ai/langgraph/pull/9417)：进程级默认上限由 `LANGGRAPH_DEFAULT_RECURSION_LIMIT` 控制（#7314 时为 `10000`），而 `create_agent` / `create_deep_agent` 构图时显式绑定 `recursion_limit=9999`；底层 `merge_configs` 仅在 `config["recursion_limit"] != DEFAULT_RECURSION_LIMIT` 时覆盖写入。当运维把环境变量收紧为 `1000` 且代码显式调用 `agent.with_config({"recursion_limit": 1000})` 时，等值判别将其静默丢弃，原图绑定的 `9999` 存活，失控 Agent 直冲 9,999 超步（如 Issue #9416 实测约 10,000 超步即触发约 5,000 次模型调用）[[22]](https://github.com/langchain-ai/langgraph/issues/9416)[[23]](https://github.com/langchain-ai/langgraph/pull/9417)；按本文第 2.2 节 128K 滑窗单价估算，双节点循环（500→5,000 次模型调用）无缓存敞口从 178.69 推高至 1,926.94 USD，若每步触发一次模型调用（1,000→9,999 次）则从 372.94 推高至 3,869.05 USD。PR #9417 改以私有 `int` 子类哨兵对象区分自动补齐的默认值，消除等值吞键[[23]](https://github.com/langchain-ai/langgraph/pull/9417)。防失控参数须在 CI 用死循环模拟工具做运行态生效断言，并在独立模型网关叠设硬预算帽。

### 5.2 【公开事件·审计报告】E2B Issue #2154 与 #2056（2026 年）：回调抛错泄流绕过 `timeoutMs` 锁死内核，及超时默认动作引发静默销毁

2026 年 10 月至 11 月，E2B 开源仓库两起 Issue 从正反两面揭示了沙箱超时契约的坑[[24]](https://github.com/e2b-dev/E2B/issues/2154)[[25]](https://github.com/e2b-dev/E2B/issues/2056)。

第一起（Issue #2154，2026 年 11 月 18 日提交，复现于 `@e2b/code-interpreter` 2.9.1、`main` `08c4eeba6`、Node 26，截至 2026 年 12 月仍处于 open，修复 PR #2155 待合入）指出，代码解释器服务端依赖客户端断开 `/execute` 流式连接来触发内核中断；Python SDK 通过 `with self._client.stream(...)` 在回调抛错时自动关流，但 JS SDK 的 `runCode` 在 `onStdout`/`onStderr`/`onResult`/`onError` 抛错后虽拒绝 Promise 并清除了 `timeoutMs` 定时器，却未取消底层 HTTP 响应体，导致连接悬空、服务端不中断内核，`while True` 或 `time.sleep(300)` 越过 `timeoutMs` 继续占用并锁死同上下文后续全部 `runCode` 调用[[24]](https://github.com/e2b-dev/E2B/issues/2154)。第二起（Issue #2056，2026 年 10 月 29 日提交，截至 2026 年 12 月仍处于 open）指出，创建沙箱只设 `timeout` 而省略 `lifecycle.on_timeout`（JS 为 `onTimeout`）时，SDK 将字段留空落入 API 默认破坏性 `kill` 动作而非可恢复 `pause`，导致运行进程、内存与文件系统静默销毁[[25]](https://github.com/e2b-dev/E2B/issues/2056)。

教训明确：超时强杀由服务端独立计时与宿主机硬租约兜底，不把客户端断流当唯一开关，客户端流消费一律在 `finally` 中显式取消；同时把 `on_timeout` 与暂停保留期 TTL 设为 SDK 封装层必填项。

### 5.3 【公开事件·审计报告】OpenAI Agents SDK Issue #5461 / PR #5640（2026 年）：`tool_choice="required"` 在工具过滤下首步误触状态变更工具，`reset_tool_choice` 无法事前拦截

2026 年 10 月 31 日提交的 Issue #5461 与 11 月 9 日合入的 PR #5640 揭示了强制工具调用与循环复位之间的盲区[[26]](https://github.com/openai/openai-agents-python/issues/5461)[[27]](https://github.com/openai/openai-agents-python/pull/5640)。OpenAI Agents SDK 默认开启 `Agent.reset_tool_choice=True` 防止 `tool_choice="required"` 制造死循环[[8]](https://openai.github.io/openai-agents-python/agents/)；但当工具路由器或权限过滤器针对只读请求（如查工单状态）裁掉了读工具、可见列表里仅剩状态变更工具（如「追加评论」或「关闭工单」）时，`tool_choice="required"` 会强迫模型在首轮就执行写或关闭操作，而 `reset_tool_choice` 在首轮执行完毕后才复位为 `"auto"`，事前完全无法拦截[[26]](https://github.com/openai/openai-agents-python/issues/5461)[[27]](https://github.com/openai/openai-agents-python/pull/5640)。PR #5640 明确建议：只读请求仅暴露只读工具；凡需允许模型在不调工具时直接答复的场景，一律用 `tool_choice="auto"`[[27]](https://github.com/openai/openai-agents-python/pull/5640)。采样参数旋钮无法替代模型外策略网关对 L1/L2 写工具的意图校验与人工门禁。

### 5.4 【示意】无收敛循环、缓存击穿与沙箱池击穿的耦合失控推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/18.py`）。某代码修复 Agent 平台稳态沙箱到达 8.0 台/s（96 活跃），按 Claude Sonnet 4.6 单价计费（前缀 4,000 Token、每步净增 1,500 Token）。一次发布同时引入系统提示词秒级动态时间、持续 403 报错的单测工具，以及 15 s、24.0 台/s（3 倍）批量突发：1）未过滤确定性错误与调用指纹令 95% 单步在相关重试下 20 步成功率仅 39.82%，失控会话冲满 50 步（2,037,500 输入 Token）；2）秒级时间戳击穿 5 分钟缓存并倒贴 1.25× 写入溢价，50 步费用由 1.10 升至 7.87 USD（7.1 倍），叠加步数合并缺陷更可冲向 3,869.05 USD；3）3 倍突发撞上零预热冷启漏斗（15.0 VMs/s、800 ms/台）把获取 P99 推至 9,520 ms，回调异常引发 2% 释放泄漏在 1 小时存活下积压 576 台僵尸（288.00 GiB）。收口后——清除动态时间戳恢复缓存（20 步 0.31 USD / 50 步 1.10 USD）、启用指纹熔断与 `$0.50` / 20 步 / 300 s 三元硬帽、开 `sync` 超步检查点（第 19 步崩溃省 91.0% 费用）、部署 140 台 CoW 预热池（17.50 GiB RSS）与 60 s 心跳收割——同突发下命中率达 95.6%、获取 P99 稳守 386.7 ms（约 387 ms）、僵尸压回 9.6 台（4.80 GiB）。

![Agent 运行时失控告警按症状走四条止损分支](assets/18-agent-runtime-reliability/fig-09.svg)

## 第 6 章 · Runbook：Agent 运行时可靠性与防失控排障清单

以下 12 条检查项面向多步自主 Agent 编排器、工具策略网关与沙箱平台；参数变更先跑 `python3 calc/18.py` 重算阈值。

- [ ] **1. 验收三元硬熔断生效值**：CI 与探针读取运行态图生效的 `recursion_limit` / `max_turns`、`max_wall_seconds`、`max_cost_usd`，用恒报错工具断言在目标步数（交互 `<= 20`、离线 `<= 50`）熔断；检出等值丢弃（第 5.1 节 #9416）则升级含 PR #9417 版本并在模型网关层加按 `run_id` 硬预算锁。
- [ ] **2. 监控单会话费用与输入 Token P99**：`histogram_quantile(0.99, sum by (le, agent_name) (rate(agent_run_cost_usd_bucket[5m])))`。交互型 P99 超 `0.50 USD` 或累计输入超 `400,000` Token 触发告警，抽样 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/) Trace 区分长任务与死循环。
- [ ] **3. 监控 Prompt Cache 命中率与写读比**：`sum by (agent_name) (rate(llm_cache_read_input_tokens_total[5m])) / clamp_min(sum by (agent_name) (rate(llm_input_tokens_total[5m]) + rate(llm_cache_read_input_tokens_total[5m]) + rate(llm_cache_creation_input_tokens_total[5m])), 1)`。稳态低于 `65%` 或写大于读时，diff 相邻两步载荷，清除动态时间戳、随机 ID、重排工具列表或超 5 分钟 TTL 阻塞步。
- [ ] **4. 监控步数触顶率与调用指纹重复率**：`rate(agent_max_turns_exceeded_total[5m]) / clamp_min(rate(agent_runs_total[5m]), 1)` 与 `agent_tool_fingerprint_repeat_total`。触顶率超 `2%` 或同参重复抬头时，收紧策略网关连续同参报错熔断至 2 次、周期 2 振荡至 3 周期。
- [ ] **5. 过滤确定性错误重试**：按 `tool_name, http_status` 查 `rate(agent_tool_retries_total[5m])`。凡 400/401/403/404/422 或 Schema 错出现非零重试即移出可重试集，仅保留 429、502/503/504 与超时（[CTL-07](https://zyaochen.github.io/sre-control/07-retry-budget-deadline/)、[CTL-08](https://zyaochen.github.io/sre-control/08-circuit-breaker-outlier/)）。
- [ ] **6. 核查单次观测截断与并行扇出帽**：`agent_tool_output_tokens_bucket` P99 超 `2,000` Token 启用外置落盘加头尾摘要；确认 `max_tool_calls` 跨主/子 Agent 共享并拦截单 turn 超 8–10 次扇出。
- [ ] **7. 审计 `tool_choice="required"` 与只读隔离**：检索 `tool_choice`，确认 `reset_tool_choice=True` 未关闭、只读路由零 L1/L2 写工具；前置过滤器可能裁掉目标工具时一律用 `tool_choice="auto"`（防第 5.3 节 #5461）。
- [ ] **8. 对账写工具幂等键与审批门禁**：抽检 24h 写日志，确认 100% L1/L2 调用带确定性 `Idempotency-Key`（保留 `>= 24 h`），零策略规则信任远端 MCP `readOnlyHint`/`idempotentHint`。
- [ ] **9. 核查检查点模式与落盘延迟**：含写或超 5 步图锁定 `sync` 同步落盘；`agent_checkpoint_write_seconds` P99 超 `100 ms` 或单快照超 `512 KiB` 时将大载荷外置对象存储仅留 URI。
- [ ] **10. 监控断点续跑率与全量重跑占比**：`rate(agent_full_restarts_total[15m]) / clamp_min(rate(agent_checkpoint_resumes_total[15m]) + rate(agent_full_restarts_total[15m]), 1)`。发布或 Spot 回收期全量重跑超 `5%` 时查 `thread_id` 是否被重置或版本不兼容（[RT-15](https://zyaochen.github.io/sre-runtime/15-durable-execution-workflows/)）。
- [ ] **11. 监控沙箱预热命中率与获取 P99**：命中率低于 `95%` 或 `sandbox_acquire_seconds` P99 超 `500 ms` 时，按 `max(0, (lambda_burst - R_boot) * D) + lambda_burst * T_cold` 上调预热水位并核查 `C_boot` 与 CoW 余量。
- [ ] **12. 监控僵尸沙箱、流取消与超时契约**：`sandbox_active_count - sandbox_heartbeat_fresh_count` 超活跃数 `5%` 时查 SDK 回调异常是否漏关流（第 5.2 节 #2154）及宿主机 VMM 强杀通路；审计创建沙箱均显式声明 `on_timeout` 与暂停保留期 TTL（防 #2056）。

## 延伸阅读

- 📎 [AI-17｜Agent 与 AI 经济性｜多模态与扩散模型推理运维：视觉编码器、视频/图像长任务队列与异构流水线背压](./17-multimodal-serving-pipelines.md)
- 📎 [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md)
- 📎 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)
- 📎 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md)
- 📎 [AI-14｜模型网关与治理｜多模型网关、动态路由与降级护栏：多供应商容灾、上下文溢写与重试风暴防线](./14-model-gateway-routing-fallback.md)
- 📎 [SEC-20｜AI 安全与韧性｜AI 推理网关与 Agent 执行护栏：间接提示词注入、工具最小权限、微虚机出口白名单与多租户防刷爆](https://zyaochen.github.io/sre-security/20-agent-sandbox-llm-guardrails/)
- 📎 [RT-15｜异步与工作流｜长周期工作流与 Durable Execution 运维：事件溯源重放、确定性破坏与版本演进](https://zyaochen.github.io/sre-runtime/15-durable-execution-workflows/)
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)
- 📎 [CTL-07｜过载与准入｜重试预算与截止时间传播：重试放大算术、客户端自适应限流与 deadline 透传](https://zyaochen.github.io/sre-control/07-retry-budget-deadline/)
- 📎 [CTL-08｜过载与准入｜熔断与异常摘除的动态行为：半开探测、恢复振荡、摘除上限与负载均衡联动](https://zyaochen.github.io/sre-control/08-circuit-breaker-outlier/)
- 📎 [SRE-24｜AI 时代｜从 AIOps 到 Agent：异常检测、根因定位、自动修复的真实水平](https://zyaochen.github.io/sre-runbook/24-aiops-to-agents/)

## 参考文献

[1] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR '23, arXiv:2210.03629 (2023) [https://arxiv.org/abs/2210.03629](https://arxiv.org/abs/2210.03629)

[2] Shunyu Yao, Noah Shinn, Pedram Razavi, Karthik Narasimhan. τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. arXiv:2406.12045 (2024) [https://arxiv.org/abs/2406.12045](https://arxiv.org/abs/2406.12045)

[3] Mert Cemri, Melissa Z. Pan, Shuyi Yang, Lakshya A. Agrawal, Bhavya Chopra, Rishabh Tiwari, Kurt Keutzer, Aditya Parameswaran, Dan Klein, Kannan Ramchandran, Matei Zaharia, Joseph E. Gonzalez, Ion Stoica. Why Do Multi-Agent LLM Systems Fail? (MAST). arXiv:2503.13657 (2025) [https://arxiv.org/abs/2503.13657](https://arxiv.org/abs/2503.13657)

[4] Anthropic. Building Effective Agents. Anthropic Research (2024) [https://www.anthropic.com/research/building-effective-agents](https://www.anthropic.com/research/building-effective-agents)

[5] Anthropic. Prompt Caching — Claude Platform Documentation (2026) [https://platform.claude.com/docs/en/build-with-claude/prompt-caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)

[6] OpenAI. Prompt Caching — OpenAI API Documentation (2026) [https://developers.openai.com/api/docs/guides/prompt-caching](https://developers.openai.com/api/docs/guides/prompt-caching)

[7] OpenAI. Running Agents — OpenAI Agents SDK Python Documentation (2026) [https://openai.github.io/openai-agents-python/running_agents/](https://openai.github.io/openai-agents-python/running_agents/)

[8] OpenAI. Agents (`reset_tool_choice` & Forcing Tool Use) — OpenAI Agents SDK Python Documentation (2026) [https://openai.github.io/openai-agents-python/agents/](https://openai.github.io/openai-agents-python/agents/)

[9] Model Context Protocol. Tools Specification (Revision 2025-06-18) (2025) [https://modelcontextprotocol.io/specification/2025-06-18/server/tools](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)

[10] Model Context Protocol. Schema Specification (`ToolAnnotations`, Revision 2025-06-18) (2025) [https://modelcontextprotocol.io/specification/2025-06-18/schema](https://modelcontextprotocol.io/specification/2025-06-18/schema)

[11] Jayadeba Jena, Sanjay Dalal, Dmitrii Tishkin. The Idempotency-Key HTTP Header Field (draft-ietf-httpapi-idempotency-key-header). IETF HTTPAPI Working Group (2026) [https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/)

[12] Stripe. Idempotent Requests — Stripe API Reference (2026) [https://docs.stripe.com/api/idempotent_requests](https://docs.stripe.com/api/idempotent_requests)

[13] LangChain / LangGraph Authors. Checkpointers — LangGraph Python Documentation (2026) [https://docs.langchain.com/oss/python/langgraph/checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)

[14] LangChain / LangGraph Authors. Fault Tolerance — LangGraph Python Documentation (2026) [https://docs.langchain.com/oss/python/langgraph/fault-tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)

[15] Temporal Technologies. Understanding Temporal — Temporal Documentation (2026) [https://docs.temporal.io/evaluate/understanding-temporal](https://docs.temporal.io/evaluate/understanding-temporal)

[16] Alexandru Agache, Marc Brooker, Andreea Florescu, Alexandra Iordache, Anthony Liguori, Rolf Neugebauer, Phil Piwonka, Diana-Maria Popa. Firecracker: Lightweight Virtualization for Serverless Applications. USENIX NSDI '20 (2020) [https://www.usenix.org/conference/nsdi20/presentation/agache](https://www.usenix.org/conference/nsdi20/presentation/agache)

[17] AWS / Firecracker Authors. Firecracker Specification (`SPECIFICATION.md`). GitHub (2026) [https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md](https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md)

[18] AWS / Firecracker Authors. Firecracker Snapshotting Support (`snapshot-support.md`). GitHub (2026) [https://github.com/firecracker-microvm/firecracker/blob/main/docs/snapshotting/snapshot-support.md](https://github.com/firecracker-microvm/firecracker/blob/main/docs/snapshotting/snapshot-support.md)

[19] gVisor Authors. Introduction to gVisor Security — gVisor Architecture Guide (2026) [https://gvisor.dev/docs/architecture_guide/intro/](https://gvisor.dev/docs/architecture_guide/intro/)

[20] gVisor Authors. Performance Guide — gVisor Architecture Guide (2026) [https://gvisor.dev/docs/architecture_guide/performance/](https://gvisor.dev/docs/architecture_guide/performance/)

[21] E2B Authors. Sandbox Persistence — E2B Documentation (2026) [https://docs.e2b.dev/sandbox/persistence](https://docs.e2b.dev/sandbox/persistence)

[22] LangGraph Contributors. Issue #9416: `Pregel.with_config` silently ignores `recursion_limit` when it equals `LANGGRAPH_DEFAULT_RECURSION_LIMIT`, so an earlier bound limit survives. GitHub (2026) [https://github.com/langchain-ai/langgraph/issues/9416](https://github.com/langchain-ai/langgraph/issues/9416)

[23] LangGraph Contributors. PR #9417: `fix(langgraph): apply an explicit recursion_limit equal to the default`. GitHub (2026) [https://github.com/langchain-ai/langgraph/pull/9417](https://github.com/langchain-ai/langgraph/pull/9417)

[24] E2B Contributors. Issue #2154: [Bug]: JS `runCode` keeps the `/execute` connection open when a callback throws, so the code keeps running past `timeoutMs`. GitHub (2026) [https://github.com/e2b-dev/E2B/issues/2154](https://github.com/e2b-dev/E2B/issues/2154)

[25] E2B Contributors. Issue #2056: Sandbox killed (not paused) by default on timeout — silent, irreversible state loss when `on_timeout` is omitted. GitHub (2026) [https://github.com/e2b-dev/E2B/issues/2056](https://github.com/e2b-dev/E2B/issues/2056)

[26] OpenAI Agents SDK Contributors. Issue #5461: Docs: `tool_choice="required"` can select a state-changing tool when the needed one is not shown. GitHub (2026) [https://github.com/openai/openai-agents-python/issues/5461](https://github.com/openai/openai-agents-python/issues/5461)

[27] OpenAI Agents SDK Contributors. PR #5640: `docs: clarify forced tool choice for read-only requests`. GitHub (2026) [https://github.com/openai/openai-agents-python/pull/5640](https://github.com/openai/openai-agents-python/pull/5640)

[28] OpenAI Agents SDK Contributors. `run_config.py` (`DEFAULT_MAX_TURNS = 10`). GitHub (2026) [https://github.com/openai/openai-agents-python/blob/main/src/agents/run_config.py](https://github.com/openai/openai-agents-python/blob/main/src/agents/run_config.py)

---

上一篇：[AI-17｜Agent 与 AI 经济性｜多模态与扩散模型推理运维：视觉编码器、视频/图像长任务队列与异构流水线背压](./17-multimodal-serving-pipelines.md) · [目录](./README.md) · 下一篇：[AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md)
