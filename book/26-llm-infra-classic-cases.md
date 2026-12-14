# AI-26｜运维与治理｜八起经典推理运维事故回放：从现场定界、弯路复盘到架构修复

> **一句话**：在线推理集群的重大事故很少源于全新未知的底层原理，而多源于已知物理约束在生产参数、客户端行为与发布流程里的跨层咬合——把 KV 拐点、多次模式回归、前缀塌缩、4× 粗预扣重试、后处理正则回溯、集群碎片、PD 非对称传输与全量路由误推放进「初始环境 → 多角色演进 → 虚假归因 → 真因复算 → CLI 阻断 → 架构修复 → 事后验收」七步回放后，八案平均止血耗时可从自由排障的 85.0 分钟压至 Runbook 快路径的 12.9 分钟（下降 84.3%），单轮少烧弯路费 USD 48,225、总止损 USD 88,215；配套季度轻量沙箱（单轮 USD 679）加年度全栈演练（年投入 USD 10,800），对冲单次事故的投资回报率达 8.17×。
>
> 🎯 **这篇文档解决什么问题**：一线值班在凌晨真正卡壳的，往往是教科书里的机制怎么在一套具体集群上同时亮起矛盾信号：H200 未报 OOM 却把中位 TTFT 拖到 174.2 s；底层 API 全程 HTTP 200，用户却在 47 天里反复投诉质量下滑；只换了 `/v1/responses` 路径，前缀命中率就从 97% 掉到 6%、Prefill 算力放大 71.77×；32 卡池真实输出负载仅 63.3%，网关却拒绝 60.9% 请求并把入口放大 2.22×；一条 102 字符畸形工具输出在 319.07 s 内冻死整个 8 卡副本事件循环并锁死 KV；512 卡分配率 89.1% 却卡死新 TP=8 扩容；Prefill TP=2 配 Decode TP=1 高并发下瞬间双向拉黑；一次未灰度的路由全量推送在 37 分钟断流后又拖出 95 分钟回流惊群。本篇不重复前文推导，逐案还原从初始配置到战情室多角色交接的完整现场。
>
> 使用方式：第 1 章定义七步回放契约、四角色分工与复算口径；第 2 章回放状态、语义与配额退化四案（案例 1–4）；第 3 章回放同步阻塞、碎片、跨池传输与全量发布四案（案例 5–8）；第 4 章用 `calc/26.py` 横向对账延误代价、五因子演练难度与轻/终极演练选型；第 5 章提供 12 项可执行 Runbook。文中公开资料核对于 2026 年 12 月，算例由 `python3 calc/26.py` 复算。

## 导读 · 先给结论

- **跨层误判比故障本身更贵，八案虚假归因弯路吃掉 54.7% 的总可节省损失**：`calc/26.py` 核算显示，八起案例自由排障平均耗时 85.0 分钟，仅追错方向（把 L1 驱逐当硬件降频、把 Harness 变更当量化漂移、把 4× 粗预扣当算力不足、把正则回溯当 CUDA 死锁）就烧掉 USD 48,225；走 Runbook 首条定界与预授权阻断后平均缩至 12.9 分钟（-84.3%），八案单轮共省 USD 88,215。
- **八案覆盖请求自上而下的四层耦合，信息源严格 2+2+2+2 配平**：两起公开事故（Anthropic Claude Code 47 天三次变更叠加、OpenAI 2026-09-03 路由全量中断）、两起公开事件·审计报告（SGLang `#49550` 前缀塌缩、SGLang `#15674` PD 非对称 TP 2:1 级联拉黑）、两起厂商公告（`llm-d` + SGLang HiCache H200 KV 拐点、vLLM `CVE-2025-48887` 正则回溯）与两起按真实参数构造的示意推演（4× 粗预扣重试风暴、512 卡 $`F_8=85.71\%`$ 碎片）。
- **每个案例绑定 60 秒可运行阻断命令与前文坐标**：机制推导交回 [AI-01](./01-gpu-pooling-fragmentation.md)、[AI-09](./09-inference-queueing-kv-memory.md)、[AI-10](./10-prefill-decode-disaggregation.md)、[AI-11](./11-kv-cache-prefix-routing.md)、[AI-13](./13-llm-slo-token-rate-limiting.md)、[AI-14](./14-model-gateway-routing-fallback.md)、[AI-15](./15-quantization-drift-eval-gates.md)、[AI-16](./16-semantic-cache-structured-output.md)、[AI-24](./24-llm-infra-observability.md) 与 [AI-25](./25-llm-infra-runbook.md)，本篇聚焦战情室交接与止血命令。
- **五因子分层演练把常态化排练压进低成本沙箱**：C3/C4/C5 属 L1 入门沙箱（0–1 卡、USD 28–67、保真 88%–95%），C1/C2 属 L2 单池灰度（0–2 卡、USD 84–107），仅 C6/C7（L3）与 C8（L4）需跨层或全栈对抗；季度轻量 + 年度终极全年 USD 10,800，单案 ROI 3.1×–20.0×，组合 ROI 8.17×。
- **先断放大器再查根因**：面对 2.22× 无抖动重试、threshold=1 双向拉黑、102 字符正则毒样本或回滚后 95 分钟回流惊群，首动作都是先切断正反馈环、再做深度取证。

![八起推理事故跨四层爆发，七步回放把排障压缩到快路径](assets/26-llm-infra-classic-cases/fig-01.svg)

| 编号 | 案例主题 | 信息源 | 爆发层 | 核心复算值（`calc/26.py`） | 关联前文 |
|---|---|---|---|---|---|
| C1 | KV 拐点（L1 驱逐） | 厂商公告 | 推理引擎与显存 | 319→1,257 tok/s（3.94×）；TTFT 174.2→20.1 s | AI-09、AI-11 |
| C2 | 多轮模式回归 | 公开事故 | 路由与发布控制面 | 3 次变更叠 47 天；20 轮配额损耗 4.55× | AI-15、AI-25 |
| C3 | 前缀命中塌缩（`/v1/responses`） | 公开事件·审计报告 | 网关与引擎入口 | 命中 97%→6%；未命中 Prefill 放大 71.77× | AI-11、AI-16 |
| C4 | 4× 粗预扣与重试 | 示意 | 模型网关与限流 | 75.26% 死区；假 429 60.94%；入口 2.22× | AI-13、AI-14 |
| C5 | 后处理正则回溯 | 厂商公告 | 推理引擎后处理 | 102 字符锁 319.07 s；每 16 字符翻 23.77× | AI-16、AI-24 |
| C6 | 集群碎片（$`F_8`$） | 示意 | GPU 池化与调度 | 89.06% 分配下 $`F_8=85.71\%`$；月省 USD 100,800 | AI-01、AI-02 |
| C7 | 非对称 TP 传输死锁（PD 2:1） | 公开事件·审计报告 | PD 跨池传输 | 128→256 冲突连接；单波拉黑率 92.37% | AI-10、AI-25 |
| C8 | Bigbang 全局中断 | 公开事故 | 路由与发布控制面 | 37 m 断流 + 95 m 尾震荡；灰度降爆 3,037.5× | AI-14、AI-20 |

## 第 1 章 · 回放方法与战情室分工：为什么同一套引擎会走出两条恢复曲线

线上排障最昂贵的损耗，是四个人盯同一张监控面板各自猜根因，20 分钟后才发现变更落在另一条管线里。

### 1.1 七步回放契约与四角色分钟级协作

每起案例跳过教科书式推导，按统一七步展开：① 初始环境（拓扑、版本与上膛阈值）；② 多角色演进（IC、网关、引擎、算力按分钟交接）；③ 虚假归因（最像真相的弯路与损耗）；④ 真因复算（代码行/方程与 `calc/26.py` 数值）；⑤ CLI 阻断（60 秒可敲指令与 Runbook 编号）；⑥ 架构修复；⑦ 事后验收与演练映射。

遵循 Google SRE IMAG/ICS 事故指挥模型（IC 管定级与止血决策，Operations 分域实操，Communications 维护时间线）[[19]](https://sre.google/sre-book/managing-incidents/)[[20]](https://sre.google/workbook/incident-response/)，推理战情室固定由指挥官 IC、网关值班、引擎值班与算力值班四角色并行推进。

![多角色按分钟分工定界，可把平均止血从 85 分钟压至 12.9 分钟](assets/26-llm-infra-classic-cases/fig-02.svg)

- **T+0–T+3 min（切域与冻结）**：IC 冻结非应急发布，向三方并行下发核查单，避免二次变更掩盖现场。
- **T+3–T+8 min（并行首查否决假因）**：网关查 4xx/5xx、重试占比与 30 分钟变更；引擎查 KV 水位、前缀命中、事件循环心跳与 PD 传输；算力查 Pending Pod、$`F_8`$ 与 Xid/功耗（[AI-24](./24-llm-infra-observability.md)）。任一方回报硬证据即口头否决无据猜测。
- **T+8–T+15 min（断放大器并验基线）**：按 Runbook 先切重试、拉黑、毒样本或坏路由，待 TTFT/ITL/命中率回基线再转根治。

### 1.2 信息源分级与 `calc/26.py` 口径

八案严格按 2+2+2+2 配平：`【公开事故】` 取运营方一手复盘与状态页；`【公开事件·审计报告】` 取开源社区一手 Issue 与生产实测；`【厂商公告】` 取官方安全公告与基准发布；`【示意】` 按公开机理构造，不影射具名组织。`calc/26.py` 统一采用 H100 `USD 3.50/GPU-h`、H200 `USD 4.20/GPU-h`、人力 `USD 80/eng-h` 与月度 99.9% 错误预算 `43.2 min`；公开案例的物理指标 100% 忠于一手出处，每分钟延误燃烧率与排障耗时对照属于统一标尺的示意运营模型。

## 第 2 章 · 状态、语义与配额退化回放（案例 1–4）

前四案共享同一类欺骗性表象：无 Pod 崩溃、无掉卡、无 OOM，服务却在显存驱逐、产品默认模式、提示词重排或网关粗预扣的咬合下丧失可用性。

### 2.1 案例 1【厂商公告】：KV 拐点——16×H200 L1 驱逐悬崖与分级卸载（`llm-d` + SGLang HiCache）

#### 初始环境与基线参数

2026 年 11 月 23 日，`llm-d` 与 SGLang 社区公布在 GKE A3 Ultra（8×H200、ConnectX-7 RoCE、9,000 GiB Managed Lustre RWX 卷）上部署长上下文 Agent 模型 `GLM-5.2-FP8`（Wide-EP DEP8、MLA + EAGLE MTP）的实测基准[[1]](https://llm-d.ai/blog/serving-glm-5-2-sglang-tiered-kv-cache-on-llm-d)。最小拓扑为 `1P1D`（16×H200：1 个 8 卡 Prefill Pod + 1 个 8 卡 Decode Pod），扩展拓扑为 `p2w1d1w2`（32×H200：2 个 8 卡 Prefill + 2 节点 16 卡 Decode）。

每张 H200 可用 HBM 为 `140.4 GiB`，DEP8 权重占去 `111.1 GiB`，单卡留给 L1 KV/DSA 索引器仅 `261,000` tokens，整台 8 卡 Prefill Pod 的 L1 预算为 `2,088,000` tokens（约 2.09M）[[1]](https://llm-d.ai/blog/serving-glm-5-2-sglang-tiered-kv-cache-on-llm-d)。按仓库级编程 Agent 单会话 `80,000` tokens（70K–100K，96% 轮次复用 ≥ 90% 历史）核算，单 Pod L1 最多常驻 `26.1` 个活跃会话。裸跑 L1 且未开 HiCache L2 卸载时，并发一过 32 即触及容量悬崖。

#### 多角色演进时间线

- **T+0 min · IC**：峰期并发从 24 冲至 128，TTFT P50 飙向 170 s，输出吞吐跌至 `319 tok/s`；IC 冻结发布并派三方并查。
- **T+2 min · 网关**：入口无 429，`llm-d` Prefix-Aware Router 仍将同会话粘滞发往同一 Prefill Pod，排队积压全落在 Prefill 侧。
- **T+4 min · 引擎**：查 SGLang `/metrics`[[18]](https://docs.sglang.ai/references/production_metrics.html)，并发越过 32 后 RadixCache 命中率断崖跌至 `6.0%`，GPU 满算力重算历史前缀。
- **T+6 min · 算力**：DCGM 无 Xid、无降频、RoCE 无丢包，HBM 贴上限但无 OOMKilled。
- **T+8 min · IC 与引擎**：确认工作集击穿 2.09M L1 墙，网关先按会话限流止血，引擎切流至启用 HiCache L2（每 Rank 98.4 GiB 锁页宿主 RAM）的灰度池。

#### 虚假归因与弯路代价

无手册排障常走两条假路：一是见 Prefill 算力打满、TTFT 破百秒，误判为 Decode 拖慢或 RoCE 拥塞去查网络与扩容 Decode；二是见命中率掉至 6%，怀疑前缀路由哈希失效去抓网关日志。`calc/26.py` 计入 24 分钟弯路（USD 85/min，白烧 USD 2,040），总自由排障 48 分钟（USD 4,080），快路径仅 8 分钟（省 USD 3,400）。

#### 真正根因与可复算机理

根因是 LRU 缓存颠簸拐点（[AI-09](./09-inference-queueing-kv-memory.md)、[AI-11](./11-kv-cache-prefix-routing.md)）：尽管 PagedAttention/RadixAttention 消除了页内显存碎片[[5]](https://arxiv.org/abs/2312.07104)[[6]](https://arxiv.org/abs/2309.06180)，但 128 并发 × 80K tokens 产生 10.24M tokens 活跃工作集（L1 的 4.9×），会话 KV 在下一轮到来前就被逐出，退化为每轮全量重算。

![L2 主机 RAM 卸载把 128 并发吞吐拉升 3.94×，打破 L1 拐点](assets/26-llm-infra-classic-cases/fig-03.svg)

| 拓扑与缓存层 | 并发 128 输出 | 中位 TTFT | 命中率 | 折合输出算力成本（H200 USD 4.20/h） |
|---|---:|---:|---:|---:|
| 16×H200 仅 L1 HBM | `319 tok/s` (1.00×) | `174.2 s` | `6.0%` | `USD 58.52 / 1M tok` |
| 16×H200 L1 + L2 RAM | `1,257 tok/s` (3.94×) | `20.1 s` (-88.5%) | `85%–95%` | `USD 14.85 / 1M tok` |
| 32×H200 2P（L1+L2；故障接管挂 L3） | `1,903 tok/s` (5.97×，L1+L2) | `3.43 s` (5.86× vs L2) | L3 接管 `99.94%` | L3 冷启 TTFT `-56.7%` (38.8→16.8 s) |

两项硬边界须铭记：16 卡裸跑 L1 的单位输出成本是 L2 的 `3.94×`；而同步文件型 Shared L3 在无故障稳态下会让并发 64/128 的中位 TTFT 增加 26%–66%、输出降 <5%–11%，其价值在于 Pod 驱逐或升级接管时以 `99.94%` 命中率加载 `1.08M` tokens，将故障接管 TTFT 压低 25%（38.4→28.8 s）、冷副本恢复 TTFT 压低 `56.7%`[[1]](https://llm-d.ai/blog/serving-glm-5-2-sglang-tiered-kv-cache-on-llm-d)[[2]](https://docs.sglang.ai/advanced_features/hicache_design.html)。

#### 快路径阻断与架构修复

命中本文 Runbook #1（联动 [AI-25](./25-llm-infra-runbook.md) 症状 ②/⑧）：

```bash
kubectl -n ai-infer exec deploy/sglang-prefill -- curl -sS http://127.0.0.1:30000/metrics \
  | grep -E 'sglang:(cache_hit_rate|num_queue_reqs|token_usage|time_to_first_token_seconds)'
kubectl -n ai-gateway patch cm llm-d-router-policy --type merge \
  -p '{"data":{"max_active_long_sessions_per_prefill":"24","prefer_pool":"sglang-prefill-hicache-l2"}}'
```

- **架构修复**：长上下文池默认启用 HiCache L2（`--enable-hierarchical-cache --hicache-size 98 --page-size 64 --hicache-mem-layout page_first --hicache-io-backend kernel`）将单 Pod 扩至 17.5M tokens，配合 `--enable-kv-cache-events` 向 Router 同步 L1+L2 索引[[1]](https://llm-d.ai/blog/serving-glm-5-2-sglang-tiered-kv-cache-on-llm-d)[[2]](https://docs.sglang.ai/advanced_features/hicache_design.html)；仅在需抗驱逐/多副本接管的高优池挂载 Shared L3（利用 MLA 跨 DP Rank 同布局去重）。
- **事后验收**：128 并发压测命中率 `>= 85%`、中位 TTFT `<= 25 s`（双 P 池 `<= 5 s`）；强杀单 Prefill Pod 时冷副本恢复 TTFT 降幅 `>= 50%`。

---

### 2.2 案例 2【公开事故】：多轮模式回归——47 天三次独立变更错峰叠加（Anthropic Claude Code 2026-03 至 04）

#### 初始环境与基线参数

2026 年 4 月 23 日，Anthropic 发布工程复盘《An update on recent Claude Code quality reports》，回应 3–4 月间 Claude Code、Agent SDK 与 Cowork 的持续质量投诉[[3]](https://www.anthropic.com/engineering/april-23-postmortem)。最反直觉的环境事实是：底层模型权重、推理集群与 API 服务层全程健康、零变更。真正改写线上行为的是推送到产品封装层（Harness）的三项独立开关——默认推理投入度（`effort`）、闲置恢复清缓存标记与系统提示词长度限制——三者分属不同发布流水线，未共用长会话回归评测门禁。

#### 多角色演进时间线

![三次变更错峰叠加 47 天，底层 API 全绿却令质量持续下滑](assets/26-llm-infra-classic-cases/fig-04.svg)

- **03-04（第 0 天）· 产品发布**：变更 1 上线，将默认 `effort` 从 `high` 降至 `medium` 以缓和长延迟尖刺，多数 Sonnet 4.6 / Opus 4.6 用户未手动切回。
- **03-26（第 22 天）· 缓存逻辑**：变更 2 上线，意图在会话闲置 > 1 小时后一次性清除旧思考块，但标志位缺陷导致此后每轮都丢弃除最近一块外的全部思考历史，且工具中途追问连带丢弃当轮推理。
- **03-26–04-07（重叠 12 天）· 引擎与用户**：投诉集中爆发「健忘、变笨、配额暴烧」；底层 SRE 核验 API 200 与权重一致，形成排查盲区。
- **04-07（第 34 天）· IC**：回退变更 1（恢复多数模型 `high`、Opus 4.7 `xhigh`），但变更 2 仍在跑，体感未完全恢复。
- **04-10（第 37 天）· 引擎/Harness**：定位并修复变更 2 的每轮清缓存缺陷（暴露 15 天）。
- **04-16（第 43 天）· 提示词发布**：变更 3 上线，系统提示新增精简限制（工具间 ≤ 25 词、终答 ≤ 100 词），波及 Sonnet 4.6 / Opus 4.6 / Opus 4.7，事后消融评测在 Opus 4.6 与 Opus 4.7 上录得 3% 下跌。
- **04-20（第 47 天）· 全员**：回退变更 3，三项修复随 `v2.1.116` 落地；04-23（第 50 天）公布复盘并重置全体订阅用户用量配额[[3]](https://www.anthropic.com/engineering/april-23-postmortem)。

#### 虚假归因与弯路代价

双端错位放大了排查周期：用户怀疑「后台暗切低精度量化或小模型」；推理团队查 API 全绿、权重哈希未变、单轮评测无掉点便结案，漏查「闲置 > 1 小时恢复会话」与 Harness 默认参数。按 `calc/26.py`（USD 140/min），自由排障弯路达 120 分钟（白烧 USD 16,800）、总耗时 240 分钟；Runbook 三联审计压至 30 分钟，单次节省 USD 29,400（八案最高）。

#### 真正根因与可复算机理

根因是 Harness 层状态变更与推理可观测性脱节，叠加上缓存每轮失效的计费放大。`calc/26.py` 核对三段暴露窗（`34 d`、`15 d`、`4 d`，跨度 `47 d`，C1/C2 重叠 `12 d`），并以 20 轮恢复长会话（起始 24,000 tok + 每轮 2,500 tok = `955,000` 输入 tok；缓存读 0.10× 计价）复算配额放大倍数：

$$M_{\text{quota}} = \frac{0.15 \times 0.10 + 0.85 \times 1.00}{0.90 \times 0.10 + 0.10 \times 1.00} = \frac{0.865}{0.190} \approx 4.55\times$$

每轮清空历史思考块把前缀打断，仅剩 15% 静态提示命中、85% 转为全价未缓存输入，配额消耗骤增 `4.55×`。

#### 快路径阻断与架构修复

命中本文 Runbook #2（联动 [AI-15](./15-quantization-drift-eval-gates.md) 与 [AI-25](./25-llm-infra-runbook.md) 症状 ③/⑦）：

```bash
kubectl -n ai-harness get cm,deploy -o custom-columns=NAME:.metadata.name,PROMPT:.metadata.annotations.'ai\.sre/prompt-sha',EFFORT:.metadata.annotations.'ai\.sre/default-effort'
curl -sG "http://prometheus.monitoring:9090/api/v1/query" --data-urlencode \
  'query=sum by (session_idle_bucket)(rate(gateway_prompt_cache_read_tokens_total[15m])) / clamp_min(sum by (session_idle_bucket)(rate(gateway_prompt_input_tokens_total[15m])), 1)'
kubectl -n ai-harness set env deploy/agent-harness DEFAULT_REASONING_EFFORT=high PROMPT_PROFILE=golden-prev CLEAR_THINKING_ON_RESUME=once_strict
```

- **架构修复**：落实官方复盘四项制度[[3]](https://www.anthropic.com/engineering/april-23-postmortem)——Harness 的 `effort`、缓存策略与 `prompt_sha` 并入推理统一变更日历与遥测标签；系统提示词变更强制过消融评测（核心编码掉点 > 0.5 pp 即阻断）；影子回放加入「闲置 > 1 小时多轮追问」幂等性用例；影响智能表现的变更强制浸泡期与灰度放量。
- **事后验收**：72 小时灰度内 `idle > 1h` 桶缓存命中率与常规桶差值 `<= 5 pp`，全模型黄金编码集无显著掉点，单轮均耗偏移 `<= ±8%`。

---

### 2.3 案例 3【公开事件·审计报告】：前缀命中塌缩——`/v1/responses` 晚到系统消息引发 97%→6% 前缀塌缩（SGLang `#49550`）

#### 初始环境与基线参数

2026 年 11 月 10 日，SGLang Issue `#49550` 披露生产审计结果[[4]](https://github.com/sgl-project/sglang/issues/49550)：`SGLang v0.5.22` 部署 `DeepSeek-V4-Flash` 承接 Claude Code 真实流量（单次上下文约 `75,000` tokens），接口从 `/v1/chat/completions` 迁至 `/v1/responses` 并启用 RadixAttention 前缀缓存[[5]](https://arxiv.org/abs/2312.07104)。

缺陷埋在 `serving_responses.py` 的 `_construct_input_messages`：任何对话中途出现的 `system`/`developer` 消息都会被提顶并入开头系统块。旧补丁 `#40077` 的 `spec_supports_inline_system` 白名单仅含 `kimi_k3`；且自 `#45315` 起 `DeepSeek-V4` 走的 `deepseek-recipe` 渲染器本身也会把内联系统消息提顶[[4]](https://github.com/sgl-project/sglang/issues/49550)。

#### 多角色演进时间线

- **T+0 min · IC**：切流 `/v1/responses` 后无 5xx，但 Prefill 队列与 TTFT 持续爬坡、集群有效吞吐渐进下滑。
- **T+3 min · 引擎**：查 SGLang `/metrics`[[18]](https://docs.sglang.ai/references/production_metrics.html)，Token 加权前缀命中率从 `97%` 跌至 `6%`，中位未缓存 Prefill 从 `960` 暴涨至 `68,903` tokens[[4]](https://github.com/sgl-project/sglang/issues/49550)。
- **T+6 min · 网关**：比对同会话连续两轮 JSON，客户端未改动前 70K 历史，仅在每次工具结果后追加了一条 `system`/`developer` 角色的 `<total_tokens>` 提醒。
- **T+9 min · 双端**：调用 `/tokenize` 比对渲染后 Token IDs，首个分叉点竟落在开头系统块末尾——本应在 74K 位置的动态计数被搬到第 2K 位置，击穿整棵 RadixTree。
- **T+12 min · 网关**：代理层热启规则，将第 0 条之后的晚到 `system`/`developer` 原地改写为 `user`；3 分钟内命中率回升至 `97%`。

#### 虚假归因与弯路代价

因 GPU 利用率看似更「饱和」且无 5xx，自由排障常在两个方向耗掉 35 分钟（USD 4,025）：先怀疑一致性哈希路由把同会话打散到不同副本，再怀疑 RadixTree 显存驱逐过激而调大 `--mem-fraction-static`。哪怕流量 100% 落在单卡，头部提顶的动态字段依然让每轮缓存归零。

#### 真正根因与可复算机理

RadixAttention 依赖连续前缀一致（[AI-11](./11-kv-cache-prefix-routing.md)）[[5]](https://arxiv.org/abs/2312.07104)。`calc/26.py` 复算单轮未缓存 Prefill 放大倍率为：

$$A_{\text{prefill}} = \frac{68,903}{960} = 71.77\times$$

按 8×H100 Prefill 池 `40,000 tok/s` 核算：健康态（960 tok）单轮 Prefill 仅 `0.024 s`、10 路突发排队 TTFT `0.24 s`、极限 `41.67 turns/s`；塌缩态（68,903 tok）单轮涨至 `1.723 s`、10 路突发排队 TTFT 达 `17.23 s`、极限跌至 `0.58 turns/s`——等量算力的有效服务能力蒸发 `98.6%`。

#### 快路径阻断与架构修复

命中本文 Runbook #3（联动 [AI-11](./11-kv-cache-prefix-routing.md) 与 [AI-25](./25-llm-infra-runbook.md) 症状 ⑦）：

```bash
# 1. 核查模型/实例维度前缀命中率（分接口 /v1/responses 与 /v1/chat/completions 须在网关指标或接入日志按 path 拆分）
curl -sG "http://prometheus.monitoring:9090/api/v1/query" --data-urlencode \
  'query=sum by (model_name, instance)(rate(sglang:cached_tokens_total[5m])) / clamp_min(sum by (model_name, instance)(rate(sglang:prompt_tokens_total[5m])), 1)'
# 2. 两轮 /tokenize 首分叉点若落在头部，立刻在网关将晚到 system/developer 原地改写为 user
kubectl -n ai-gateway patch cm responses-adapter --type merge -p '{"data":{"rewrite_late_system_to_user":"true"}}'
```

- **架构修复**：跟踪 PR `#46569`（截至 2026 年 12 月仍处于 open 未合入状态）合入后升级 SGLang，并同步核查 `/v1/messages` 关联 PR `#47138`/`#43549`[[4]](https://github.com/sgl-project/sglang/issues/49550)；针对模板层自行提顶内联系统消息的渲染器（如 `deepseek-recipe`），网关适配器长期保留防提顶策略，禁止把动态时间戳/计数器注入第 0 条系统消息之前。
- **事后验收**：CI 固化「两轮含晚到 system 消息对话 `first_diff_idx >= 0.90 * len(turn1)`」门禁；线上 `/v1/responses` 与 `/v1/chat/completions` 命中率差值 `<= 3 pp`，中位未缓存 Prefill `< 2,000` tokens。

---

### 2.4 案例 4【示意】：4× 粗预扣与无抖动重试风暴——63.3% 真实负载下的 60.9% 假 429 锁死

#### 初始环境与基线参数

本案为按真实机制构造的示意推演，聚焦 [AI-13](./13-llm-slo-token-rate-limiting.md) 与 [AI-14](./14-model-gateway-routing-fallback.md) 交界处的假容量枯竭。集群为 `32×H100`（4 副本 × TP=8），稳态输出 `12,000 tok/s`，网关全局输出 TPM 桶容量 `720,000 tok/min`。两项默认值互锁引爆事故：第一，网关按客户端 `max_tokens` 做全额静态预扣且流结束才退还，而业务 SDK 升级后把默认 `max_tokens` 设为 `1,536`（真实均值 `380` tok 的 `4.04×`）；第二，客户端收到 429 后默认无抖动重试 2 次[[7]](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)，网关未设重试预算上限。

#### 多角色演进时间线

- **T+0 min · IC**：午峰业务到达 `1,200 req/min`（20 req/s），网关 429 拒单率跃升至 `60.9%`，IC 下令同步对账网关桶与后端水位。
- **T+2 min · 网关**：全局 TPM 桶归零，入口总请求在 90 秒内被无抖动重试推至 `2,663 req/min`（2.22×）。
- **T+4 min · 引擎**：查 vLLM `/metrics`[[17]](https://docs.vllm.ai/en/stable/usage/metrics/)，32 卡实际输出仅 `2,969 tok/s`（占能力 `24.74%`），KV 水位 `< 45%`，`num_requests_waiting == 0`。
- **T+5 min · IC**：命中 [AI-25](./25-llm-infra-runbook.md) 症状 ④ 判据（「KV < 65% 而 429 飙升」），否决扩容 GPU 提议。
- **T+7 min · 网关**：热切 P75 动态预扣（520 tok）+ 每 64 tok 流式退还，并锁死重试预算 `<= 10%`；60 秒内 429 归零。

#### 虚假归因与弯路代价

见 429 飙升与入口 QPS 翻倍，值班极易误判为突发流量打穿 32 卡算力而盲扩副本（冷启需 3 分钟以上，详见 [AI-12](./12-model-weight-distribution-scaling.md)），或盲目放宽 TPM 桶却保留 4× 粗预扣埋下后续 OOM 隐患。`calc/26.py` 计入 28 分钟弯路（白烧 USD 2,660），总自由排障 48 分钟，快路径仅 7 分钟（省 USD 3,895）。

#### 真正根因与可复算机理

![4× 粗预扣锁死 75.3% 桶容，无抖动重试再将入口流量放大 2.22×](assets/26-llm-infra-classic-cases/fig-05.svg)

`calc/26.py` 量化了死区与重试正反馈：

- **真实需求**：$`1,200 \times 380 = 456,000\text{ tok/min}`$，仅占桶容 `63.33%`。
- **4.04× 静态预扣死区**：名义预扣需求 `1,843,200 tok/min`（桶容 `2.56×`），每条请求锁死 `1,156` tok 空气（`75.26%` 死区）；每分钟仅放行 `468.75 req/min`，制造 `60.94%` 假 429，令真实 Goodput 利用率跌至 `24.74%`。
- **2.22× 重试放大**：被拒请求触发 2 次无抖动重试，入口放大为 $`1,200 \times (1 + 0.6094 \times 2) = 2,662.5\text{ req/min}`$（`2.22×`）。
- **修复后**：P75 动态预扣 `520` tok（`624,000 <= 720,000`）加每 64 tok 流式退还，死区降至 `26.92%`，429 降至 `0.00%`。

#### 快路径阻断与架构修复

命中本文 Runbook #4（联动 [AI-13](./13-llm-slo-token-rate-limiting.md) 与 [AI-14](./14-model-gateway-routing-fallback.md)）：

```bash
curl -sG "http://prometheus.monitoring:9090/api/v1/query" --data-urlencode \
  'query=sum(rate(gateway_tpm_reserved_tokens_total[5m])) / clamp_min(sum(rate(gateway_output_tokens_total[5m])), 1)'
kubectl -n ai-gateway patch cm token-limiter-cfg --type merge \
  -p '{"data":{"reserve_mode":"dynamic_p75","default_reserve_tokens":"520","streaming_reconcile_step":"64","retry_budget_ratio":"0.10"}}'
```

- **架构修复**：永久废除客户端 `max_tokens` 静态锁死，按 `(tenant, model, route)` 滑动 P75 预扣并流式分段结算；所有 429 强制附带随机抖动 `Retry-After`，SDK 强制 Full Jitter 退避且全链路共享 10% 重试预算[[7]](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)。
- **事后验收**：0 卡 Mock 流式压测（1,200 req/min、均长 380、声明 1,536、2× 重试）下 `reserved / actual <= 1.45`、死区 `<= 30%`、429 为 `0%`、真过载时重试占比 `<= 10%`。

## 第 3 章 · 同步阻塞、碎片、跨池传输与全量发布回放（案例 5–8）

后四案演进为硬中断：一条 102 字符文本冻死事件循环 5 分钟、离散装箱搁浅 48 张空闲 H100、非对称 TP 2:1 在传输层双向拉黑、路由全量推送把全站打成 404。

### 3.1 案例 5【厂商公告】：后处理过重——嵌套正则回溯 319 秒冻死事件循环并锁死 KV（vLLM `CVE-2025-48887`）

#### 初始环境与基线参数

2025 年 5 月 28 日，vLLM 发布安全公告 `GHSA-w6q7-j642-7c25`（NVD 于 5 月 30 日收录为 `CVE-2025-48887`，CVSS 6.5，CWE-1333），影响 `vllm >= 0.6.4, < 0.9.0`[[8]](https://github.com/vllm-project/vllm/security/advisories/GHSA-w6q7-j642-7c25)。8×H100 副本开启 `--enable-auto-tool-choice --tool-call-parser pythonic`，API Server 单进程 `asyncio` 主事件循环同时负责 HTTP/SSE、`/metrics` 导出与 Liveness 探针。

`vllm/entrypoints/openai/tool_parsers/pythonic_tool_parser.py` 在主线程中直接用标准库回溯正则 `re` 匹配带多层嵌套量词（`*`、`+` 与可选分组）的模式。畸形工具调用文本会触发指数级灾难性回溯，打死单核 CPU 并连带锁死在途 GPU KV 槽位（[AI-16](./16-semantic-cache-structured-output.md)）。

#### 多角色演进时间线

- **T+0 min · IC**：单 Pod `/metrics` 超时、SSE 卡死，随后 Liveness 失败重启；客户端重试把同一畸形会话转给下一个 Pod，出现逐台击杀。
- **T+2 min · 算力**：DCGM 无 Xid/ECC 错，GPU 功耗骤降至 85 W 空载，但宿主机显示 vLLM API Server 主进程单核 CPU 100%。
- **T+4 min · 引擎**：执行 `py-spy dump --pid 1 --nonblocking` 无重启抓栈，主线程死锁在 `pythonic_tool_parser.py` 的 `re.match/search`；核对请求日志命中近百字符异常嵌套片段。
- **T+6 min · 网关**：确认被连续踢出的 3 个 Pod 均承接了同一租户重试会话。
- **T+8 min · IC 与双端**：网关隔离该毒会话并熔断 502/504 重试；引擎临时摘除 `pythonic` 解析器并滚升 `vllm >= 0.9.0`[[9]](https://github.com/vllm-project/vllm/pull/18454)。

#### 虚假归因与弯路代价

见 GPU 功耗归零与探针重启，无手册排查极易走 30 分钟弯路（白烧 USD 2,100）：先怀疑 CUDA/NCCL 死锁或 PagedAttention 显存泄漏去放宽探针或换卡，再因重试跨机传染误判为宿主机驱动缺陷。其实 GPU 完全空闲，阻塞点是 Python 主线程 CPU 回溯。

#### 真正根因与可复算机理

![嵌套正则在 102 字符处耗时跃至 319.07 s，每增 16 字符翻 23.8×](assets/26-llm-infra-classic-cases/fig-06.svg)

`calc/26.py` 复算 `GHSA-w6q7-j642-7c25` 官方 PoC 实测数据[[8]](https://github.com/vllm-project/vllm/security/advisories/GHSA-w6q7-j642-7c25)：

| 畸形输入长度 | 阻塞时长 | 相对前档（+16 字符） | 线上后果 |
|---:|---:|---:|---|
| `22 / 38 / 54` 字符 | `0.0000 / 0.0010 / 0.0250 s` | `25.00×` (38→54) | 无感或轻微抖动 |
| `70` 字符 | `0.5185 s` | `20.74×` | 单副本 ITL 500 ms 尖刺 |
| `86` 字符 | `13.2703 s` | `25.59×` | 击穿 `/metrics` 与探针心跳 |
| `102` 字符 | `319.0717 s` | `24.04×` | 冻死事件循环 5.3 分钟并锁死在途 KV |

四段几何平均增长倍率为每 +16 字符 `23.77×`，即每增加 3.50 个字符耗时翻倍。单次 102 字符命中打在 8×H100 副本（USD 28/h、3,000 tok/s）上直接空转 `319.07 s`（直接闲置算力 USD 2.48、损失 `957,215` 输出 Token），叠加无熔断重试可在数分钟内放倒整池。

#### 快路径阻断与架构修复

命中本文 Runbook #5（联动 [AI-16](./16-semantic-cache-structured-output.md) 与 [AI-24](./24-llm-infra-observability.md)）：

```bash
kubectl -n ai-infer exec <suspect-pod> -- py-spy dump --pid 1 --nonblocking | head -n 45
kubectl -n ai-infer get deploy -l app.kubernetes.io/part-of=llm-serving \
  -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.spec.template.spec.containers[0].image}{" "}{.spec.template.spec.containers[0].args}{"\n"}{end}'
kubectl -n ai-infer set image deploy/vllm-tool-pool vllm=vllm/vllm-openai:v0.9.0
```

- **架构修复**：升级 `vllm >= 0.9.0`（PR `#18454` 将标准库 `re` 迁至 `regex` 库，官方公告注明其仅将复杂度从 $`O(2^N)`$ 降至 $`O(N^2)`$，仍须防超长畸形输入）[[9]](https://github.com/vllm-project/vllm/pull/18454)；自研后处理、工具提取与内容审核禁用回溯正则，全面切换线性时间有限自动机引擎 Google `RE2`（`google-re2`）[[10]](https://github.com/google/re2) 或独立子进程配 50 ms 硬超时；监控 `asyncio_event_loop_lag_seconds` 提前捕获主循环卡顿。
- **事后验收**：CI 内置 102–4,096 字符畸形工具文本 Fuzzing，单次解析 P99 `< 5 ms`、事件循环最大滞后 `< 20 ms`；单卡轻量演练（USD 28、20 min、保真 95%）确认毒样本隔离不传染。

---

### 3.2 案例 6【示意】：集群碎片——89.1% 分配率下 $`F_8=85.71\%`$ 卡死 TP=8 扩容

#### 初始环境与基线参数

本案为按 Kubernetes 调度机制构造的示意推演，直指 [AI-01](./01-gpu-pooling-fragmentation.md) 中「名义有卡、实际排不上」的几何陷阱。集群为 `64 节点 × 8×H100 = 512 卡`混合推理池，共跑 70B/405B 大模型（整机 `TP=8`）与 Embedding/Reranker/小模型/评估 Pod（`1/2/4` 卡）。`kube-scheduler` 默认使用 `LeastAllocated` 打散策略，且未隔离大小卡节点池，也没有定时紧凑重排。

#### 多角色演进时间线

- **T+0 min · IC**：晚高峰主力 TP=8 服务 HPA 扩容 4 副本持续 `Pending` 15 分钟，事件报错 `0/64 nodes are available: 64 Insufficient nvidia.com/gpu`，大盘却显示空闲 `56` 卡。
- **T+3 min · 算力**：跑空卡直方图——25 台满载（8/0）、32 台剩 1 卡（7/1）、4 台剩 2 卡（6/2）、2 台剩 4 卡（4/4）、仅 1 台整机空闲（0/8）。
- **T+6 min · 引擎**：核对 56 张空闲卡理论可拼 7 槽 TP=8，实际仅 `1` 槽可用，其余 `48` 张空卡被小卡钉子户切碎，$`F_8 = 48 / 56 = 85.71\%`$。
- **T+10 min · IC 与算力**：按 [AI-25](./25-llm-infra-runbook.md) 被害者评分 $`J_{\text{victim}}`$ 挑出 5 台运行无状态 1–4 卡小模型 Pod 的碎片节点，先打污点阻断新小卡，再将其小卡 Pod 优雅迁出并填满其余剩 1–2 卡节点的空槽。
- **T+21 min · 双端**：腾出 5 台整机空节点（合计 6 槽 TP=8），Pending 主力大副本全部调度就绪。

#### 虚假归因与弯路代价

见「空余 56 卡却报 GPU 不足」，无手册排查常走 45 分钟弯路（白烧 USD 7,200）：先重启 NVIDIA Device Plugin 与核对 `kubelet` 上报，再去翻 Kueue 配额池（[AI-02](./02-gang-scheduling-quotas.md)）。其实插件与配额全正常，真正卡死的是整机装箱几何。

#### 真正根因与可复算机理

整机碎片率定义为 $`F_8 = \sum_{i=1}^{N}(f_i \bmod 8) / \sum_{i=1}^{N} f_i`$（[AI-01](./01-gpu-pooling-fragmentation.md)）。`calc/26.py` 核算治理前后对比（H100 `USD 3.50/GPU-h` × 720 h/月）：

| 指标 | 故障前（`LeastAllocated` 混跑） | 治理后（`MostAllocated` + 分池紧凑） | 变化 |
|---|---:|---:|---|
| 分配率与空卡 | `456/512` (`89.06%`) · 空 56 卡 | `456/512` (`89.06%`) · 空 56 卡 | 零新增采购 |
| 节点空卡分布 | `25×8/0, 32×7/1, 4×6/2, 2×4/4, 1×0/8` | `54×8/0, 4×6/2, 6×0/8` | 钉子户收拢 |
| 可用 TP=8 槽位（理论 7） | `1` 槽 | `6` 槽 | `+5` 槽大副本 |
| 搁浅 GPU / $`F_8`$ | `48` 卡（`85.71%`） | `8` 卡（`14.29%`） | `-71.43 pp` |
| 月度搁浅沉没成本 | `USD 120,960 / 月` | `USD 20,160 / 月` | 月省 `USD 100,800` |

#### 快路径阻断与架构修复

命中本文 Runbook #6（联动 [AI-01](./01-gpu-pooling-fragmentation.md) 与 [AI-25](./25-llm-infra-runbook.md)）：

```bash
python3 -c '
import json, subprocess, collections
nodes = json.loads(subprocess.check_output(["kubectl", "get", "nodes", "-o", "json"]))["items"]
cap = {n["metadata"]["name"]: int(n["status"].get("allocatable", {}).get("nvidia.com/gpu", 0)) for n in nodes}
cap = {k: v for k, v in cap.items() if v > 0}
pods = json.loads(subprocess.check_output(["kubectl", "get", "pods", "-A", "-o", "json"]))["items"]
used = collections.Counter()
for p in pods:
    if p["status"].get("phase") in ("Running","Pending") and p["spec"].get("nodeName") in cap:
        g = sum(int(c.get("resources",{}).get("requests",{}).get("nvidia.com/gpu",0)) for c in p["spec"]["containers"])
        if g: used[p["spec"]["nodeName"]] += g
fl = [max(0, cap[n] - used[n]) for n in cap]
print(f"free={sum(fl)} usable_tp8={sum(f//8 for f in fl)} stranded={sum(f%8 for f in fl)} F8={sum(f%8 for f in fl)/max(sum(fl),1):.2%}")'
kubectl taint nodes <frag-node-1> ai.sre/defrag=true:NoSchedule
kubectl drain <frag-node-1> --pod-selector='workload-tier in (batch,p2-small)' --ignore-daemonsets --delete-emptydir-data --grace-period=120
```

- **架构修复**：`kube-scheduler` 切 `NodeResourcesFit` 的 `MostAllocated` 策略且 `nvidia.com/gpu` 权重 ≥ 3× CPU/内存[[11]](https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/)；按卡数硬拆 `tp8-exclusive`（节点带 `gpu-granularity=tp8:NoSchedule` 污点）与 `subnode-shared` 双池；上线带 PDB 护栏的夜间低损重排控制器。
- **事后验收**：用零 GPU 仿真器 KWOK（`kubernetes-sigs/kwok`）[[21]](https://github.com/kubernetes-sigs/kwok) 建 64 节点虚拟集群（USD 80、30 min、保真 86%），89% 分配率混合回放须满足 $`F_8 <= 20\%`$、TP=8 `Pending < 15 s`。

---

### 3.3 案例 7【公开事件·审计报告】：非对称 TP 传输死锁——PD 非对称 TP 2:1 引发 Mooncake 冲突与双向拉黑（SGLang `#15674`）

#### 初始环境与基线参数

2025 年 12 月 23 日，SGLang Issue `#15674`（扩展 `#15665`）披露了 PD 分离非对称 TP 高并发崩溃机理[[12]](https://github.com/sgl-project/sglang/issues/15674)：非 MLA 的 GQA 模型 `Qwen3-32B`（64 Q Heads、8 KV Heads；原 Issue 报告按 32 Heads 示意分片）采用 Mooncake[[14]](https://www.usenix.org/conference/fast25/presentation/qin) 传输后端[[13]](https://docs.sglang.ai/advanced_features/pd_disaggregation.html)，Prefill 显式传 `--tp-size 2`（Rank 0 持 KV Heads 0–3，Rank 1 持 KV Heads 4–7），Decode 启动脚本漏传 `--tp-size` 落回默认 `TP=1`。引擎启动无配置校验，低并发冒烟仅表现为 TTFT 慢 2 倍且全部 200，因而漏过上线检查。

#### 多角色演进时间线

- **T+0 min · IC**：并发冲至 128 后，Prefill 与 Decode 同时刷屏 `KVTransferError` 与 `remote mooncake session is not alive`，成功率 2 分钟内跌破 10%。
- **T+2 min · 算力**：显存远未 OOM、无 Xid；在关联 Issue `#15665` 中，容器虽传 `--disaggregation-ib-device` 但未透传 IB 设备而静默回落 Mooncake TCP 传输（`tcp_transport.cpp`），并伴生临时端口耗尽报错 `Cannot assign requested address`[[12]](https://github.com/sgl-project/sglang/issues/15674)。
- **T+5 min · 引擎**：查双 Rank 日志，Prefill Rank 0/1 在同毫秒报同一 Decode Session 失败，双端随即互相标 `dead`，后续所有请求被提前拒掉。
- **T+7 min · 引擎与网关**：核对参数发现非 MLA 跑成 `TP 2:1`；对照 `common/conn.py:308-336` 与 `mooncake/conn.py:776-784` 定位并发扇入冲突与 `threshold=1` 激进拉黑[[12]](https://github.com/sgl-project/sglang/issues/15674)。
- **T+9 min · IC 与引擎**：流量切对称池，Decode 补齐 `--tp-size 2`（2:2 对称）滚启，错误归零、TTFT 减半。

#### 虚假归因与弯路代价

因日志满屏 `"session is not alive"` 且低并发正常，自由排障常走 32 分钟弯路（USD 4,160）：先拉网络团队查 RDMA 交换机 PFC/ECN（[AI-10](./10-prefill-decode-disaggregation.md)），再怀疑 Decode 进程被 OOM Killer 静默杀掉。实际上进程都活着，是 2:1 并发撞车与 `threshold=1` 互判死亡制造的假死机。

#### 真正根因与可复算机理

![Prefill TP=2 向 Decode TP=1 双路扇入，单次失败即引爆双向拉黑](assets/26-llm-infra-classic-cases/fig-07.svg)

社区分析指出三段连锁咬合[[12]](https://github.com/sgl-project/sglang/issues/15674)：① Decode 需收齐 2 份响应（`required_prefill_response_num = 2`），而 `common/conn.py:308-336` 中每个 Prefill Rank 独立判断 `required_dst_info_num == 1` 后同时冲向同一 Decode Session，128 并发变 `256` 条冲突连接（MLA 模型跨 Rank KV 相同故仅选单一 Rank 传输）；② `mooncake/conn.py:776-784` 将熔断阈值硬设为 `1`，单次传输失败即永久拉黑 Session 引发级联崩塌；③ `calc/26.py` 概率复算显示，单连接冲突率 $`p = 0.5\%`$ 时 256 连接单波拉黑率已达 `72.29%`，$`p = 1.0\%`$ 时高达 `92.37%`（期望 2.56 次冲突），而将熔断阈值升至 `5` 可将同样 $`p = 1.0\%`$ 下的单波误拉黑率压低至 `11.60%`。需客观补注：SGLang 核心维护者在 `#15674`/`#15665` 讨论中明确表示非混合线性层的标准 GQA 模型在正常 RDMA 下支持非对称 TP，`#15665` 崩溃实因容器回落 TCP 传输触发，`#15674` 后于 2026-03-28 被 stale bot 关闭——但生产中「非对称 2:1 扇入 + TCP 回落 + `threshold=1` 永久拉黑」的叠加风险依然成立。

#### 快路径阻断与架构修复

命中本文 Runbook #7（联动 [AI-10](./10-prefill-decode-disaggregation.md) 与 [AI-25](./25-llm-infra-runbook.md) 症状 ⑤）：

```bash
kubectl -n ai-infer get deploy -l disaggregation-role \
  -o jsonpath='{range .items[*]}{.metadata.name}{" role="}{.metadata.labels.disaggregation-role}{" args="}{.spec.template.spec.containers[0].args}{"\n"}{end}'
kubectl -n ai-infer patch deploy sglang-decode --type json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--tp-size"},{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"2"}]'
```

- **架构修复**：对非 MLA 混合线性层模型及未过 RDMA 并发压测的 GQA 模型，Admission Webhook 默认强制校验 `prefill.tp_size == decode.tp_size`；传输熔断禁用 `threshold=1` 永久拉黑，改用滑动窗口（`>= 5`）+ 半开探测；启动检查 `--disaggregation-ib-device` 容器内真实可见，严禁静默回落 Docker Bridge TCP[[12]](https://github.com/sgl-project/sglang/issues/15674)[[13]](https://docs.sglang.ai/advanced_features/pd_disaggregation.html)。
- **事后验收**：单机 3 卡轻量演练（USD 99、35 min、保真 92%）须被准入 Webhook 100% 拦发；2:2 对称池 128 并发压测 30 分钟零拉黑、TTFT 较 2:1 降约 50%。

---

### 3.4 案例 8【公开事故】：Bigbang 全局中断——路由全量误推 37 分钟断流与 95 分钟回流惊群（OpenAI 2026-09-03）

#### 初始环境与基线参数

2026 年 9 月 3 日，OpenAI 遭遇波及 ChatGPT（Web/移动/桌面、登录、搜索、上传、语音、GPTs、Deep Research、Agent 等）与 Codex（Web/API/CLI/VS Code）两大产品组核心组件的路由中断（状态页 `01M1KWEDH417T2CF44YYHZDFCR` 与事后复盘；APIs 组未受影响）[[15]](https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR)[[16]](https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR/write-up)。官方复盘指出四处上膛短板：路由依赖存在连坐（非活跃目标可把健康目的地整批摘除且无非法配置兜底）、缺少分环灰度与自动回滚、非工作时段告警升级延迟，以及恢复期无回流流量整形。

#### 多角色演进时间线

- **07:43 PDT（T+0 min）· 告警与 IC**：ChatGPT 与 Codex 全端爆发 404/错误，状态页进入 `Investigating`[[15]](https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR)。
- **07:43–08:17（34 min）· 路由与 IC**：升级定位到路由系统误解了一条配置更新并停止向健康后端导流，下发回滚。
- **08:17（T+34 min）· 路由**：回滚生效，状态页切至 `Monitoring`。
- **08:20（T+37 min）· IC**：广域断流在约 37 分钟处缓解。
- **08:20–09:55（+95 min 尾部）· 全栈**：断流期间积压的客户端集中涌回，将恢复中后端二次打过载，拖出 95 分钟尾震荡；至 `09:55`（共 `132 min`）方完全解决（部分 Codex 远程控制用户需重新配对）[[15]](https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR)[[16]](https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR/write-up)。

#### 虚假归因与弯路代价

见大规模 404，一线易误以为业务发版删路由或 TLS 证书失效而延迟回滚；回滚后又常立刻撤掉限流，把回流惊群当成新后端故障二次排查。在 `calc/26.py` 口径下（USD 420/min，八案最贵），22 分钟弯路即烧掉 USD 9,240；快路径把止血从 62 分钟压到 8 分钟，单次止损 USD 22,680。

#### 真正根因与可复算机理

根因是「配置解析无 LKG 兜底 + Big-Bang 全量推送 + 恢复无斜坡整形」。`calc/26.py` 以机群等效中断分钟对比两种发布体制：

- **全量推送**：37 min 100% 广域断流叠加 95 min 平均 25% 残余回流受损，得 $`D_{\text{bigbang}} = 1.00 \times 37 + 0.25 \times 95 = 60.75\text{ fleet-min}`$。
- **四环渐进发布（Canary Ring 0 = 1%）**：Ring 0 先放 1% 流量，入口 404/5xx > 1% 在 2 分钟内自动回滚（且不积累回流惊群），得 $`D_{\text{canary}} = 0.01 \times 2.0 = 0.02\text{ fleet-min}`$。
- **爆炸半径降幅**：$`60.75 / 0.02 = 3,037.5\times`$。

#### 快路径阻断与架构修复

命中本文 Runbook #8（联动 [AI-14](./14-model-gateway-routing-fallback.md) 与 [AI-20](./20-gpu-fleet-capacity-planning.md)）：

```bash
kubectl -n ai-gateway get cm -l app=edge-route-bundle --sort-by=.metadata.creationTimestamp
kubectl -n ai-gateway patch cm edge-route-active --type merge \
  -p '{"data":{"active_bundle":"lkg-pinned","recovery_ramp_pct":"25","recovery_ramp_step_sec":"120","shed_retry_ratio":"0.15"}}'
```

- **架构修复**：落实复盘四项改进[[16]](https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR/write-up)——数据面保留 Last-Known-Good（健康后端骤降 > 10% 拒载新配置，单非活跃目标不连坐）；强制四环推送（1%→5%→25%→100%）加 404/5xx 自动回滚；恢复期内置 25%→50%→80%→100% 阶梯斜坡防惊群；补齐非工作时段独立告警与 3 分钟自动升级。
- **事后验收**：预发 0 卡演练（USD 180、45 min）注入坏配置验证 LKG 拒载与 Ring 0 自动回滚 `<= 120 s`；半年一次 L4 全栈演练（32 卡、240 min）验证断流后回流斜坡无二级过载。

## 第 4 章 · 横向对账与红蓝演练矩阵：延误代价、五因子难度分级与轻/终极演练选型

单案回放解决「出事怎么救」，横向对账解决「有限预算与人力先练哪几起、用多大规格」。本章全部数字由 `python3 calc/26.py` 复算。

### 4.1 八案延误代价与 Runbook 快路径收益对账

![Runbook 快路径把八起案例止血耗时平均压低 84.3%](assets/26-llm-infra-classic-cases/fig-08.svg)

| 案例 | 每 10 m 延误代价 | 每 10 m 受损请求 | 占月 99.9% 预算 | 自由排障 | 弯路（白烧） | Runbook | 降幅 | 单次节省 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 KV 拐点 | `USD 850` | `4,200` | `17.4%` | `48 m` | `24 m` (USD 2,040) | `8 m` | `-83.3%` | `USD 3,400` |
| C2 Mode 回归 | `USD 1,400` | `9,500` | `8.1%` | `240 m` | `120 m` (USD 16,800) | `30 m` | `-87.5%` | `USD 29,400` |
| C3 前缀塌缩 | `USD 1,150` | `6,000` | `11.6%` | `80 m` | `35 m` (USD 4,025) | `12 m` | `-85.0%` | `USD 7,820` |
| C4 4× 粗预扣 | `USD 950` | `7,310` | `14.1%` | `48 m` | `28 m` (USD 2,660) | `7 m` | `-85.4%` | `USD 3,895` |
| C5 正则回溯 | `USD 700` | `3,600` | `18.5%` | `50 m` | `30 m` (USD 2,100) | `8 m` | `-84.0%` | `USD 2,940` |
| C6 集群碎片 | `USD 1,600` | `5,400` | `10.4%` | `95 m` | `45 m` (USD 7,200) | `21 m` | `-77.9%` | `USD 11,840` |
| C7 PD 2:1 | `USD 1,300` | `8,800` | `20.8%` | `57 m` | `32 m` (USD 4,160) | `9 m` | `-84.2%` | `USD 6,240` |
| C8 Bigbang | `USD 4,200` | `32,000` | `23.1%` | `62 m` | `22 m` (USD 9,240) | `8 m` | `-87.1%` | `USD 22,680` |
| 八案汇总/均值 | — | — | — | 均 `85.0 m` | 合 `USD 48,225` | 均 `12.9 m` | 均 `-84.3%` | 合 `USD 88,215` |

三条关键发现：① 隐蔽长尾事故的单次止损不输全局断流——C8 单分钟最贵（`USD 4,200/10m`、占 `23.1%` 月预算），但 C2 因底层全绿耗时拖长，快路径以 `USD 29,400` 居单次节省榜首；② 虚假归因弯路（USD 48,225）占总节省（USD 88,215）的 `54.7%`，说明「并行首查否决假因」比单兵手速更值钱；③ C8（23.1%）、C7（20.8%）、C5（18.5%）与 C1（17.4%）拖延 20 分钟即可吃掉近半月 99.9% 预算。

### 4.2 五因子演练难度分级与轻/终极版演练选型

`calc/26.py` 按硬件规模 $`f_{\text{hw}}`$（0.20）、爆炸半径 $`f_{\text{blast}}`$（0.25）、注入复杂度 $`f_{\text{inj}}`$（0.20）、信号隐蔽度 $`f_{\text{stealth}}`$（0.20）与回滚时延 $`f_{\text{rb}}`$（0.15）计算难度分：

$$S_{\text{diff}} = 0.20\,f_{\text{hw}} + 0.25\,f_{\text{blast}} + 0.20\,f_{\text{inj}} + 0.20\,f_{\text{stealth}} + 0.15\,f_{\text{rb}}$$

对应四级：L1 入门沙箱（`< 2.40`）、L2 单池灰度（`2.40–3.09`）、L3 跨层联动（`3.10–3.84`）、L4 全栈红蓝（`>= 3.85`）。通过 Mock 后端、影子评测、KWOK 虚拟集群与单机缩比拓扑，轻量版能以 80%–95% 保真度把单轮全套成本压至 `USD 679`（终极全规模单轮 `USD 8,084`）。年度按「4 次季度轻量 + 1 次年度终极」计算：

![按演练难度与延误代价分区，优先落地轻量高回报沙箱](assets/26-llm-infra-classic-cases/fig-09.svg)

| 案例 | 难度分 / 等级 | 轻量版（GPU / 时长 / 成本 / 保真） | 终极版（GPU / 时长 / 成本 / 保真） | 年度总费 | 单次事故 ROI |
|---|---|---:|---:|---:|---:|
| C1 KV 拐点 | `2.65` · L2 | `2 卡 / 30 m / USD 84 / 82%` | `16 卡 / 120 m / USD 752 / 98%` | `USD 1,086` | `3.1×` |
| C2 Mode 回归 | `2.80` · L2 | `0 卡 / 40 m / USD 107 / 85%` | `8 卡 / 180 m / USD 1,044 / 96%` | `USD 1,471` | `20.0×` |
| C3 前缀塌缩 | `2.25` · L1 | `1 卡 / 25 m / USD 35 / 90%` | `8 卡 / 90 m / USD 402 / 98%` | `USD 541` | `14.5×` |
| C4 4× 粗预扣 | `2.10` · L1 | `0 卡 / 25 m / USD 67 / 88%` | `32 卡 / 120 m / USD 864 / 98%` | `USD 1,131` | `3.4×` |
| C5 正则回溯 | `2.20` · L1 | `1 卡 / 20 m / USD 28 / 95%` | `8 卡 / 90 m / USD 402 / 99%` | `USD 513` | `5.7×` |
| C6 集群碎片 | `3.35` · L3 | `0 卡 / 30 m / USD 80 / 86%` | `64 卡 / 180 m / USD 1,632 / 97%` | `USD 1,952` | `6.1×` |
| C7 PD 2:1 | `3.65` · L3 | `3 卡 / 35 m / USD 99 / 92%` | `16 卡 / 150 m / USD 940 / 99%` | `USD 1,338` | `4.7×` |
| C8 Bigbang | `4.20` · L4 | `0 卡 / 45 m / USD 180 / 80%` | `32 卡 / 240 m / USD 2,048 / 95%` | `USD 2,768` | `8.2×` |
| 八案组合合计 | L1×3/L2×2/L3×2/L4×1 | 单轮 `USD 679` | 单轮 `USD 8,084` | `USD 10,800/年` | `8.17×` |

排优策略直接按图 9 四象限落地：第一批上线高回报快赢区 C2（0 卡、ROI `20.0×`）与 C3（1 卡、ROI `14.5×`）；第二批把 C5（1 卡 Fuzz）、C4（0 卡 Mock 网关）与 C1（2 卡缩比 HiCache）嵌进 CI 发布门禁；第三批对 C8/C6/C7 先过轻量验收、再半年组织一次跨团队重装甲红蓝对抗。

## 第 5 章 · Runbook：八起经典推理事故快路径拦截与分级演练 12 项检查清单

以下 12 项清单覆盖八案一线拦截（#1–#8）与战情室/演练闭环（#9–#12），写操作先经测试池核验并遵守 [AI-25](./25-llm-infra-runbook.md) 变更冻结纪律。

- [ ] **1. C1 KV 拐点定界与 HiCache 开关审计**：执行 `kubectl -n ai-infer exec deploy/sglang-prefill -- curl -sS http://127.0.0.1:30000/metrics | grep -E 'sglang:(cache_hit_rate|token_usage|num_queue_reqs)'` 并核查启动参数是否含 `--enable-hierarchical-cache` 与 `--hicache-size`。判据：长上下文并发跨拐点且命中率 `< 30%`、GPU 满载无 Xid 时，网关封顶单副本长会话并发并切流 HiCache L2 池；稳态单副本仅用 L1+L2，抗驱逐/多副本接管再挂 Shared L3。
- [ ] **2. C2 静默模式回归三联审计（Harness + 缓存 + 提示词）**：底层 HTTP 200 却出现质量或配额投诉时，核查 `kubectl -n ai-harness get cm,deploy -o yaml | grep -E 'EFFORT|PROMPT_SHA|CLEAR_THINKING'` 与 `sum by (session_idle_bucket)(rate(gateway_prompt_cache_read_tokens_total[15m])) / clamp_min(sum by (session_idle_bucket)(rate(gateway_prompt_input_tokens_total[15m])), 1)`。判据：`idle > 1h` 桶命中率低于常规桶 `> 15 pp` 或存在未消融变更时，立即回滚黄金配置并补齐长会话评测。
- [ ] **3. C3 前缀命中塌缩首分叉定位与代理层止血**：查 `sum by (model_name, instance)(rate(sglang:cached_tokens_total[5m])) / clamp_min(sum by (model_name, instance)(rate(sglang:prompt_tokens_total[5m])), 1)`（分路径对比结合网关指标）并对连续两轮同会话调 `/tokenize` 算 `first_diff_idx`。判据：命中率 `< 50%` 且首分叉在开头系统块（`< 5%` 长度）时，网关热启 `rewrite_late_system_to_user=true` 止血，待 PR `#46569` 合入后再升级 SGLang。
- [ ] **4. C4 网关 4× 粗预扣死区核查与重试预算熔断**：对比 `sum(rate(gateway_tpm_reserved_tokens_total[5m])) / clamp_min(sum(rate(gateway_output_tokens_total[5m])), 1)` 与后端 `max by (model_name)(vllm:kv_cache_usage_perc)`。判据：后端 KV `< 65%` 且无排队但 429 飙升、预扣比 `> 2.0` 时，禁盲扩 GPU，热切 P75 动态预扣 + 每 64 tok 流式退还，锁死重试预算 `<= 10%` 并下发带抖动 `Retry-After`。
- [ ] **5. C5 后处理正则回溯（CVE-2025-48887）无重启抓栈**：单 Pod GPU 功耗 `< 100 W`、`/metrics` 超时、Liveness 重启且主进程单核 CPU 100% 时，执行 `kubectl -n ai-infer exec <pod> -- py-spy dump --pid 1 --nonblocking | head -n 45` 并核验 vLLM 版本是否 `< 0.9.0` 且开 `pythonic` 解析器。判据：卡在 `re.match/search` 立即隔离毒会话重试、摘除 `pythonic` 并滚升 `vllm >= 0.9.0`，自研正则一律切 `RE2`。
- [ ] **6. C6 集群整机碎片率 $`F_8`$ 核算与低损重排**：TP=8 持续 `Pending` 而总空卡 `>= 8` 时，核算 $`F_8 = \sum(f_i \bmod 8)/\sum f_i`$ 并查 `kubectl -n kube-system get cm kube-scheduler-config -o yaml | grep -A8 NodeResourcesFit`。判据：$`F_8 > 35\%`$ 时先对 1–2 卡钉子户节点打 `ai.sre/defrag=true:NoSchedule` 污点优雅迁出低优小 Pod，事后切 `MostAllocated`（GPU 权重 ≥ 3×）并硬拆 `tp8-exclusive` 与 `subnode-shared` 双池。
- [ ] **7. C7 PD 分离非对称 TP 门禁与 Mooncake 审计**：执行 `kubectl -n ai-infer get deploy -l disaggregation-role -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.spec.template.spec.containers[0].args}{"\n"}{end}'` 并查 `KVTransferError|not alive|Cannot assign requested address`。判据：非 MLA 模型 `prefill.tp_size != decode.tp_size` 立即拦截或补齐对称 TP；核验 `--disaggregation-ib-device` 容器内可见，传输熔断阈值须 `>= 5` 配半开探测。
- [ ] **8. C8 路由四环灰度、LKG 兜底与回流斜坡**：变更或回滚全局路由前核验 `kubectl -n ai-gateway get cm edge-route-policy -o yaml | grep -E 'canary_rings|lkg_fallback|auto_rollback_404_pct|recovery_ramp'`。判据：无四环（1%→5%→25%→100%）或无「健康后端骤降 > 10% 拒载保留 LKG」门禁一律禁发；回滚止血必开 `25%→50%→80%→100%` 恢复斜坡防惊群。
- [ ] **9. 战情室 T+0–T+15 分钟四角色交接与误区否决单**：P0/P1 响起后 IC 立即冻结发布，T+3 min 并行派发网关、引擎、算力首查三联，T+8 min 汇总并口头否决无证据假设，先断放大器再查深因，全过程在独立战情文档留痕。
- [ ] **10. L1–L2 轻量化沙箱季度自动化演练（0–2 卡，单轮 USD 319；含 L3–L4 轻量预检八案合 USD 679）**：每季自动跑通 C2 影子长会话评测（0 卡）、C3 `/tokenize` 首分叉校验（1 卡）、C4 Mock 网关双桶压测（0 卡）、C5 畸形正则 Fuzz（1 卡）与 C1 2 卡缩比 HiCache 压测，任一红灯阻断月度发版。
- [ ] **11. L3–L4 跨层与全栈红蓝演练（轻量先行 + 半年实战）**：执行 C6/C7/C8 实机演练前须先过 KWOK 64 节点仿真（C6）、单机 3 卡非对称拦发（C7）与预发 LKG 拒载（C8），验证回滚时钟 `<= 120 s` 后再在非高峰窗口开展 16–64 卡联合对抗。
- [ ] **12. 复盘闭环与 `calc/26.py` 延误代价归档**：每次 P0/P1 事故或演练 48 小时内运行 `python3 calc/26.py --selftest`，按真实观测更新 MTTD、弯路分钟数、MTTC 与月度 99.9% 错误预算占比，并确认本次弯路已沉淀为新的 CI 校验或 Runbook 首查条目。

## 延伸阅读

- 📎 [AI-24｜运维与治理｜推理训练统一观测与口径校准](./24-llm-infra-observability.md) 与 [AI-25｜运维与治理｜GPU 线上值班运行手册](./25-llm-infra-runbook.md)：统一遥测校准、三段预授权止血与八类症状首查三联。
- 📎 [AI-01｜算力池化与调度｜GPU 算力池化、虚拟化与碎片算术](./01-gpu-pooling-fragmentation.md) 与 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学](./09-inference-queueing-kv-memory.md)：碎片率 $`F_k`$ 与 KV 抢占活锁机理。
- 📎 [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署](./10-prefill-decode-disaggregation.md) 与 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由](./11-kv-cache-prefix-routing.md)：PD 传输与分级卸载盈亏边界。
- 📎 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流](./13-llm-slo-token-rate-limiting.md)、[AI-14｜模型网关与治理｜多模型网关、动态路由与降级护栏](./14-model-gateway-routing-fallback.md) 与 [AI-15｜模型网关与治理｜量化、推理引擎升级与线上质量漂移](./15-quantization-drift-eval-gates.md)：双桶预扣、重试预算、灰度回滚与评测门禁。

## 参考文献

[1] llm-d & SGLang Community. Bringing First-Class SGLang Serving to llm-d (2026-11-23) [https://llm-d.ai/blog/serving-glm-5-2-sglang-tiered-kv-cache-on-llm-d](https://llm-d.ai/blog/serving-glm-5-2-sglang-tiered-kv-cache-on-llm-d)

[2] SGLang Project. HiCache System Design — Hierarchical KV Caching [https://docs.sglang.ai/advanced_features/hicache_design.html](https://docs.sglang.ai/advanced_features/hicache_design.html)

[3] Anthropic Engineering. An update on recent Claude Code quality reports (2026-04-23) [https://www.anthropic.com/engineering/april-23-postmortem](https://www.anthropic.com/engineering/april-23-postmortem)

[4] SGLang GitHub Issue #49550. `/v1/responses`: late system/developer messages are moved to the top of the prompt (2026-11-10) [https://github.com/sgl-project/sglang/issues/49550](https://github.com/sgl-project/sglang/issues/49550)

[5] Lianmin Zheng et al. SGLang: Efficient Execution of Structured Language Model Programs. arXiv:2312.07104 (2023/2024) [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)

[6] Woosuk Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP 2023 / arXiv:2309.06180 [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

[7] Marc Brooker (AWS Builders' Library). Timeouts, retries, and backoff with jitter [https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)

[8] vLLM Security Advisory GHSA-w6q7-j642-7c25 (CVE-2025-48887). Regular Expression Denial of Service (ReDoS, Exponential Complexity) Vulnerability in `pythonic_tool_parser.py` (2025-05-28) [https://github.com/vllm-project/vllm/security/advisories/GHSA-w6q7-j642-7c25](https://github.com/vllm-project/vllm/security/advisories/GHSA-w6q7-j642-7c25)

[9] vLLM Pull Request #18454. [Bugfix] Migrate to REGEX Library to prevent catastrophic backtracking (2025-05-23) [https://github.com/vllm-project/vllm/pull/18454](https://github.com/vllm-project/vllm/pull/18454)

[10] Google. RE2 — Fast, Safe, Thread-Friendly Regular Expression Engine [https://github.com/google/re2](https://github.com/google/re2)

[11] Kubernetes Authors. Resource Bin Packing — `NodeResourcesFit` `MostAllocated` [https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/](https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/)

[12] SGLang GitHub Issue #15674. PD Disaggregation crashes under load when Prefill and Decode use different TP sizes (2025-12-23) [https://github.com/sgl-project/sglang/issues/15674](https://github.com/sgl-project/sglang/issues/15674)

[13] SGLang Project. Prefill-Decode (PD) Disaggregation Documentation [https://docs.sglang.ai/advanced_features/pd_disaggregation.html](https://docs.sglang.ai/advanced_features/pd_disaggregation.html)

[14] Ruoyu Qin et al. Mooncake: Trading More Storage for Less Computation. USENIX FAST '25 (Best Paper) / arXiv:2407.00079 [https://www.usenix.org/conference/fast25/presentation/qin](https://www.usenix.org/conference/fast25/presentation/qin)

[15] OpenAI Status. Elevated errors across ChatGPT and Codex — Sep 3, 2026 Incident [https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR](https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR)

[16] OpenAI Status. Post-Incident Write-Up — Sep 3, 2026 Routing Configuration Incident [https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR/write-up](https://status.openai.com/incidents/01M1KWEDH417T2CF44YYHZDFCR/write-up)

[17] vLLM Project. Production Metrics Reference [https://docs.vllm.ai/en/stable/usage/metrics/](https://docs.vllm.ai/en/stable/usage/metrics/)

[18] SGLang Project. Production Metrics Reference [https://docs.sglang.ai/references/production_metrics.html](https://docs.sglang.ai/references/production_metrics.html)

[19] Google SRE Book (Ch. 14). Managing Incidents — IMAG & ICS [https://sre.google/sre-book/managing-incidents/](https://sre.google/sre-book/managing-incidents/)

[20] Google SRE Workbook (Ch. 9). Incident Response [https://sre.google/workbook/incident-response/](https://sre.google/workbook/incident-response/)

[21] Kubernetes SIG Scheduling. KWOK — Kubernetes WithOut Kubelet [https://github.com/kubernetes-sigs/kwok](https://github.com/kubernetes-sigs/kwok)

---

上一篇：[AI-25｜运维与治理｜GPU 线上值班运行手册：故障定界、节点切换与上线准入红线](./25-llm-infra-runbook.md) · [目录](./README.md)
