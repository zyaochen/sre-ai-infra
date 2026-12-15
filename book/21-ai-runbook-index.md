# AI-21｜索引｜AI 基础设施 Runbook 总表与公开事故案例库

> **一句话**：这一卷把全书 25 篇正文（AI-01..20 与扩展专题 AI-23..27）收成两样东西：一张 300 项检查的正文清单总表（加本篇与 AI-22 各 12 项，全书 324 项），按阶段、四维与五个使用时机重排，并摘出每份清单第一条能直接敲的命令与判据；一个收录 76 起公开一手案例（18 起公开事故、16 起厂商公告、42 起公开事件·审计报告）与 26 组示意推演的案例库，按架构层级归类并指明失效机制。最后归纳六类跨层共同放大器与把复盘改成演练题的五步闭环。
>
> 🎯 **这篇文档解决什么问题**：AI 平台值班现场有四个反直觉现象。第一，监控高分配率或高 `GPU-Util` 不代表有效产出——Alibaba PAI 在 92% 分配率下仍有 500 张空卡无法调度，NCCL 空等或 Profiling 静默归零也会让空转节点挂着满载读数。第二，大量推理、量化与缓存故障不报 5xx，而是以 HTTP 200 输出错乱或跨租户内容——Cloudflare GLM-5.3 暴露 155 条响应，vLLM Hopper FP8 KV 128K 捞针从 91% 落至 13%，Anthropic 误路由与 XLA 误编译均零报错。第三，控制面护栏自身藏着边界缺陷——配置魔数判等会吞掉 `recursion_limit` 让失控 Agent 直冲 9,999 步，PDB 会把 2 分钟 Spot 回收拖成僵尸态。第四，单区按需扩容与同商多区在云控瘫痪时同步失效——AWS `us-east-1` 曾 8 小时无法拉起新机，Google Cloud 全局策略几秒扩散致全球中断 3 小时。
>
> 使用方式：第 1 章用脚本数清全书 27 篇清单并按四维与时机索引；第 2 章是每份清单第一条可执行命令与判据；第 3–5 章是 76 起公开案例库（主干 57 起 + 扩展专题 19 起）与 26 组示意速查表；第 6 章是六类放大器与演练改题。值班排障与架构评审可直接翻到第 7 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **25 份正文清单共 300 项，全书 324 项**：正文 25 篇（AI-01..20 与 AI-23..27）合计 998,482 字符、225 张配图，每篇末章均配 12 项 Runbook；加上本篇第 7 章与 [AI-22](./22-ai-arithmetic.md) 各 12 项，全书 324 项。
- **案例库共 102 例，76 起为公开一手来源**：含 18 起【公开事故】、16 起【厂商公告】、42 起【公开事件·审计报告】与 26 组【示意】推演；开源调度器、推理引擎、网关与 Agent 框架的社区复现占公开案例 55.3%（42/76）。
- **静默劣化是 AI 栈最隐蔽的失效形态**：Meta 18 个月检出数百颗 SDC 芯片[[7]](https://arxiv.org/abs/2102.11245)；Cloudflare GLM-5.3 暴露 155 条跨请求响应[[10]](https://blog.cloudflare.com/kv-cache-exposure-remediation/)；vLLM H100 FP8 KV 128K 捞针由 91% 落至 13%[[16]](https://vllm.ai/blog/2026-04-22-fp8-kvcache)；Anthropic 2025-08/09 三起重叠缺陷峰值影响 16% Sonnet 4 请求与约 30% 活跃 Claude Code 用户[[15]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。
- **高频中断、前缀失效与控制面瘫痪把小扰动拖成长损耗**：Meta Llama 3 405B 16,384 卡 54 天录得 419 次意外中断（MTBI 3.09 h）[[4]](https://arxiv.org/abs/2407.21783)；Anthropic Claude Code 思维链状态未复位持续 15 天（03-26 至 04-10）致每轮缓存未命中并加速耗尽订阅用量配额[[13]](https://www.anthropic.com/engineering/april-23-postmortem)；OpenAI 2024-12-11 控制面与 DNS 失效历时 4 小时 22 分钟[[14]](https://status.openai.com/incidents/ctrsv3lwd797)；AWS `us-east-1` 2025-10-20 新机拉起中断 8 小时 11 分钟[[19]](https://aws.amazon.com/message/101925/)。
- **缺消费硬顶与季度演练会让护栏停在纸面**：METR 通用密钥暴露三周耗尽约 60 万美元（USD 600,000）赠予额度[[18]](https://metr.org/blog/2026-08-31-security-update/)；LangGraph 等值判别吞掉步数上限直冲 9,999 步[[25]](https://github.com/langchain-ai/langgraph/issues/9416)。把案例改成带 `tools/arith.py` 预期的演练题才能验证护栏真生效。

本篇在全书四维上的位置：第 1 章把 25 份正文清单映射到「算力与拓扑」「时延与显存」「正确性与韧性」「效能与经济性」与五个使用时机；第 2 章提取每份清单的首条命令；第 3–5 章把 102 个案例按架构层锚定到各篇；第 6 章的六类共同放大器横跨四个维度，串联硬件、引擎、网关、Agent 与云控。

![25 份正文清单共 300 项，加索引卷全书 324 项](assets/21-ai-runbook-index/fig-01.svg)

| 章节 | 回答的线上问题 | 核心内容 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 清单索引 | 全书有多少项检查，按四维和时机翻哪份 | 脚本实数、四维表、五时机表 | Python 计数脚本 |
| 第 2 章 · 首条命令 | 告警响后每份清单先敲哪条、判据是什么 | AI-01..20、22、23..27 首条命令 | 各篇末章 Runbook |
| 第 3 章 · 算力与训练案例 | 池化、调度、拓扑、容错与后训练怎样坏 | 22 起公开案例（AI-01..08） | 论文、CVE 与社区 Issue |
| 第 4 章 · 推理与网关案例 | KV 池、PD 分离、冷启动、限流与量化怎样坏 | 23 起公开案例（AI-09..16） | 官方复盘与引擎 Issue |
| 第 5 章 · 经济性/扩展专题 | 多模态、Agent、容灾、投机解码与运维治理 | 31 起公开案例 + 26 组示意 | 官方复盘与 `calc/NN.py` |
| 第 6 章 · 放大器与演练 | 跨层共同结构是什么，怎样改成演练题 | 六类放大器、五步改题与实算 | `tools/arith.py` |
| 第 7 章 · Runbook | 值班定界与架构评审怎样落地全书清单 | 12 条检查项与命令 | `grep` / `arith.py` |

## 第 1 章 · 25 份正文清单、300 项检查：按阶段、四维与使用时机索引

清单项数与案例标签计数直接由脚本扫描仓库得出。25 篇正文（AI-01..20 与 AI-23..27）每篇末章均为 12 项 Runbook，加上索引卷两篇各 12 项，全书共 324 项。

### 1.1 用脚本数清每份清单与案例库

在仓库根目录运行下述脚本，提取每篇最后一个含 `Runbook` 的二级标题下的 `- [ ]` 列表项，同时统计正文字符数、图数与各篇案例标签。

```bash
python3 - <<'EOF'
import collections, pathlib, re
DIM = {"算力与拓扑": "01 02 03 07 08 27", "时延与显存": "09 10 11 12 13 17 23",
       "正确性与韧性": "05 06 14 15 16 18 24 25 26", "效能与经济性": "04 19 20"}
stage, dim, tags = collections.Counter(), collections.Counter(), collections.Counter()
row, chars, figs = collections.defaultdict(list), 0, 0
for p in sorted(pathlib.Path("book").glob("[0-9][0-9]-*.md")):
    nn, t = p.name[:2], p.read_text(encoding="utf-8")
    name, heads = t.split("｜")[1], list(re.finditer(r"^## .*Runbook.*$", t, re.M))
    sec = re.split(r"^## ", t[heads[-1].end():], maxsplit=1, flags=re.M)[0] if heads else ""
    n = len(re.findall(r"^\s*- \[ \] ", sec, re.M))
    row[name].append(f"{nn}:{n}"); stage[name] += n
    dim.update({d: n for d, ids in DIM.items() if nn in ids.split()})
    if nn not in ("21", "22"):
        chars += len(t); figs += len(re.findall(r"!\[[^\]]*\]\(assets/[^)]+\)", t))
        tags.update(re.findall(r"^### .*?(【(?:公开事故(?:·媒体报道)?|厂商公告|公开事件·审计报告|示意)】)", t, re.M))
for name, parts in row.items(): print(name, " ".join(parts), "小计", stage[name])
print("正文", sum(stage.values()) - stage["索引"], "索引卷", stage["索引"], "全书", sum(stage.values()))
print("按维度:", "，".join(f"{k} {dim[k]}" for k in DIM))
print(f"正文规模: {chars:,} 字符, {figs} 张图, {sum(tags.values())} 个案例", dict(tags))
EOF
```

全书收口后的输出如下（AI-21 与 AI-22 落地后索引卷共 24 项）：

```text
算力池化与调度 01:12 02:12 03:12 04:12 小计 48
大规模训练运维 05:12 06:12 07:12 08:12 小计 48
在线推理集群 09:12 10:12 11:12 12:12 23:12 小计 60
模型网关与治理 13:12 14:12 15:12 16:12 小计 48
Agent 与 AI 经济性 17:12 18:12 19:12 20:12 小计 48
索引 21:12 22:12 小计 24
运维与治理 24:12 25:12 26:12 27:12 小计 48
正文 300 索引卷 24 全书 324
按维度: 算力与拓扑 72，时延与显存 84，正确性与韧性 108，效能与经济性 36
正文规模: 998,482 字符, 225 张图, 102 个案例 {'【厂商公告】': 16, '【公开事件·审计报告】': 42, '【示意】': 26, '【公开事故】': 18}
```

每篇正文均配 9 张图与 12 条检查，字符数落在 36,503 至 46,531 之间。25 篇正文合计收录 26 组带 `calc/NN.py` 算例的【示意】场景（AI-26 含 2 组，其余 24 篇各 1 组）和 76 起公开一手案例。

### 1.2 按四个核心维度归类

每份清单常跨越两个维度，这里按主维度归类：算力与拓扑收池化、调度、拓扑、ETTR、数据供给与默认陷阱/存证（6 份 72 项）；时延与显存收 KV、PD、前缀、冷启动、Token 限流、多模态与投机解码（7 份 84 项）；正确性与韧性收训练容错、慢卡/SDC、降级、量化、缓存隔离、Agent、统一观测、值班定界与八案回放（9 份 108 项）；效能与经济性收混部/Spot、FinOps 与容量规划（3 份 36 项）。

![四维里正确性与韧性最多（9 份 108 项），时延与显存次之](assets/21-ai-runbook-index/fig-02.svg)

| 核心维度 | 清单（份数，项数） | 回答的核心问题 | 值班先看 |
|---|---|---|---|
| 算力与拓扑 | [AI-01](./01-gpu-pooling-fragmentation.md)、[AI-02](./02-gang-scheduling-quotas.md)、[AI-03](./03-topology-aware-placement.md)、[AI-07](./07-checkpoint-orchestration-ettr.md)、[AI-08](./08-training-data-pipeline-posttrain.md)（5 份，60 项） | GPU 怎样切分装箱、避免 Gang 死锁、对齐拓扑并守住 MFU 与 ETTR | AI-01 #1 算 $`F_8`$；AI-02 #1 查残缺 Gang；AI-03 #1 查 NVLink；AI-07 #1–2 查 $`\delta/M`$ |
| 时延与显存 | [AI-09](./09-inference-queueing-kv-memory.md)、[AI-10](./10-prefill-decode-disaggregation.md)、[AI-11](./11-kv-cache-prefix-routing.md)、[AI-12](./12-model-weight-distribution-scaling.md)、[AI-13](./13-llm-slo-token-rate-limiting.md)、[AI-17](./17-multimodal-serving-pipelines.md)（6 份，72 项） | 请求怎样在计算与 HBM 边界下排队、拆池、复用前缀、冷启扩缩并达标 TTFT/ITL | AI-09 #1, #3–4 查 KV 池与抢占；AI-11 #1, #3 查命中与热键；AI-12 #1 拆壁钟；AI-17 #1 封像素 |
| 正确性与韧性 | [AI-05](./05-distributed-training-fault-tolerance.md)、[AI-06](./06-stragglers-silent-corruption.md)、[AI-14](./14-model-gateway-routing-fallback.md)、[AI-15](./15-quantization-drift-eval-gates.md)、[AI-16](./16-semantic-cache-structured-output.md)、[AI-18](./18-agent-runtime-reliability.md)（6 份，72 项） | 怎样拦截 Xid/NCCL 挂起、慢卡与 SDC、HTTP 200 漂移、缓存泄露与 Agent 循环 | AI-05 #2, #4 查看门狗与转储；AI-06 #2, #10 查降频与语义；AI-15 #2 Eager 对账；AI-18 #1 验熔断 |
| 效能与经济性 | [AI-04](./04-train-infer-colocation.md)、[AI-19](./19-ai-finops-unit-economics.md)、[AI-20](./20-gpu-fleet-capacity-planning.md)（3 份，36 项） | 每百万 Token 与每 GPU 小时花在何处，潮汐/Spot 与跨区 N-1 怎样取舍 | AI-04 #1–3 查翻转与抢回；AI-19 #1–2, #9 辨假满载与硬顶；AI-20 #1–2, #8 核物理预留 |

### 1.3 按五个使用时机调取

下表把 240 项正文检查按团队工作节拍分为五个时机，并给出对应硬判据示例。

![五个使用时机各有首选条目，止血优先断放大器](assets/21-ai-runbook-index/fig-03.svg)

| 使用时机 | 首选清单条目 | 硬判据示例 |
|---|---|---|
| 上线前评审 | AI-22 算术核对；AI-09 #1–2；AI-10 #1；AI-15 #1–3；AI-17 #1；AI-18 #1；AI-20 #1–2 | `GPU KV cache size < 2 * max_model_len` 拦截发布；128K 捞针跌超 3.0pp 阻断上线 |
| 配置与参数变更 | AI-01 #2, #6–7；AI-02 #2, #6–7；AI-04 #6, #11；AI-11 #10–11；AI-12 #4, #6；AI-16 #2, #5 | 缓存键缺租户或 API 表面阻断变更；驱动升级前先跑 MPS `%smid` 边界预检 |
| 告警一线定界 | AI-01 #1；AI-03 #1, #3；AI-05 #2, #4；AI-06 #2–3；AI-09 #3–4；AI-13 #2；AI-16 #4；AI-19 #1–2 | `vllm:num_preemptions` 持续 1 分钟 > `0.05/s` 判越 KV 拐点；`Util > 85%` 且 `Tensor < 5%` 判为空转 |
| 事故紧急止血 | AI-02 #1；AI-04 #7, #10；AI-05 #6；AI-09 #8；AI-14 #5, #7, #9；AI-15 #9；AI-16 #2；AI-20 #11 | 重排前先 `kubectl cordon`；重试占比超 10% 立即锁死重试并弃载 `SHEDDABLE` 流量 |
| 复盘与演练整改 | AI-05 #11；AI-06 #12；AI-07 #10–11；AI-13 #12；AI-15 #12；AI-18 #10；AI-19 #10；AI-20 #6, #12 | 柠檬节点按 24 h / 28 天榜单硬隔离；每季度抽 1 案例实测检测、止血、恢复三段时延 |

止血的前提是先断放大器：KV 活锁时不降载只扩容只会空等冷启动；训练不先隔离坏机就重排会反复抽回毒节点；健康检查抖动时不先停自动切换会把健康节点推过上限。

## 第 2 章 · 每份清单第一条能直接敲的命令与量化判据

告警响起的前 3 分钟先靠一条命令定界。每项标明清单条数、首个可执行命令条目号、原篇命令原文与量化判据；原篇第 1 条为纯核查或算式的（AI-06、AI-08、AI-13、AI-17、AI-18、AI-20），同时交代第 1 条判断并给出第一条可直接敲的命令。

![值班按症状分流到五阶段清单，再敲首条定界命令](assets/21-ai-runbook-index/fig-04.svg)

### 2.1 算力池化与调度（AI-01–04：4 份，48 项）

- **AI-01（12 项，第 1 条）**：`kubectl get nodes -l nvidia.com/gpu.count=8 -o json` 对比 `kubectl get pods -A -o json` 算每节点空卡 $`f_i`$ 与 $`F_8 = \sum (f_i \bmod 8) / \sum f_i`$。判据：分配率 `< 75%` 但 $`F_8 > 40\%`$，或 8 卡作业 Pending 且总空卡 ≥ 16 张，判为碎片拥堵，转第 2 条切 `MostAllocated`。
- **AI-02（12 项，第 1 条）**：`kubectl get podgroups -A` 比对 `kubectl get workloads.kueue.x-k8s.io -A` 与 Running Pod 数。判据：分布式作业持续 5 分钟满足 `0 < running_pods < minMember` 且 DCGM 算力近 0%，判为互锁或残缺 Gang，suspend 较晚或较小一方。
- **AI-03（12 项，第 1 条）**：`nvidia-smi topo -m` 与 `nvidia-smi nvlink -s`。判据：8 卡间非全 `NV18`（H100/H200）或 `NV12`（A100），或见 `Inactive` 链路与 `SYS`/`PHB` 退化，立即打 taint 摘除。
- **AI-04（12 项，第 1 条）**：PromQL `sum(increase(tidal_node_role_flips_total[24h]))` 对照中位借出时长。判据：单节点 24 小时翻转超 3 次或中位驻留短于 2 小时，拉长最小借出窗口至 2 小时以上并加 15 分钟迟滞带。

### 2.2 大规模训练运维（AI-05–08：4 份，48 项）

- **AI-05（12 项，第 1–2 条）**：第 1 条 `python3 calc/05.py` 对照理论 MTBI（1,024 卡 49.49 h，16,384 卡 3.09 h），24 h 实际中断超均值 2 倍转专项；第 2 条 `env | grep -E '^(TORCH_NCCL_|NCCL_IB_)' | sort`。判据：`TORCH_NCCL_ASYNC_ERROR_HANDLING=3`、`ENABLE_MONITORING=1`、`BLOCKING_WAIT` 关闭且心跳超时 ≤ 进程组超时（120–240 s）。
- **AI-06（12 项，第 2 条）**：第 1 条接 NVRx `report.identify_stragglers()`，连续 2 窗口分 `< 0.75`（慢化 > 33%）标嫌疑机。第 2 条：`dcgmi dmon -e 112,240,241,100,150,155 -c 10` 及 `nvidia-smi --query-gpu=power.limit,enforced.power.limit,clocks.current.sm --format=csv`。判据：`enforced.power.limit < power.limit` 或 `Field 112` 命中硬件保护位（`0x08`/`0x20`/`0x40`/`0x80`）即封锁换机。
- **AI-07（12 项，第 1–2 条）**：第 1 条 `python3 calc/07.py` 查同步阻塞比 $`\delta / M`$（超 `0.05` 切两阶段异步）；第 2 条 PromQL `histogram_quantile(0.95, sum by (le) (rate(train_ckpt_persist_duration_seconds_bucket[6h])))`。判据：墙钟间隔 $`\tau < 1.25 \times T_{\text{persist,p95}}`$ 时拉大间隔并加串行门控。
- **AI-08（12 项，第 2 条）**：第 1 条算 `wait_frac = data_loading_time_s / step_total_time_s`，连续 5 分钟超 `5%` 预警、超 `10%` 判饥饿。第 2 条 `python3 calc/08.py` 核单前缀 QPS。判据：单前缀超 `8,000 GET/s` 或 `503` 超 `0.5%` 时切 `32–128 MiB` 顺序分片。

### 2.3 在线推理集群（AI-09–12：4 份，48 项）

- **AI-09（12 项，第 2–3 条）**：第 1 条核对启动日志 `GPU KV cache size`（低于 `2 * max_model_len` 拦截发布）；第 2 条 `python3 calc/09.py` 核单卡净余 KV（低于 15 GiB 升 TP 或量化）；线上实时第 3 条 PromQL `max by (instance) (vllm:kv_cache_usage_perc)` 配第 4 条 `sum by (instance) (rate(vllm:num_preemptions[1m]))`。判据：KV 持续 30 s 超 `0.85` 停派新长请求，超 `0.95` 或抢占超 `0.05/s` 立即切流降载。
- **AI-10（12 项，第 1–2 条）**：第 1 条 `python3 calc/10.py` 验双 SLO 拐点（PD 相对合设低于 1.0× 拦截拆池）；第 2 条 `ibstat` / `rdma link show` 与 `nvidia-smi topo -m`。判据：跨节点带宽低于 1×400G 或跨 NUMA 走 PCIe 时先修拓扑再放量。
- **AI-11（12 项，第 1 条）**：PromQL `sum(increase(vllm:prefix_cache_hits[5m])) / clamp_min(sum(increase(vllm:prefix_cache_queries[5m])), 1)` 并按 `by (instance)` 拆方差。判据：共享提示命中低于 50% 或趋近 $`1/N`$ 时，排查轮询路由与提示头部动态字段。
- **AI-12（12 项，第 1 条）**：`kubectl describe pod <pod>` 提取 `Scheduled → Pulled → Created → Started → Ready` 五段壁钟时间。判据：端到端超 90 s 时先治占比超 30% 的主导段。

### 2.4 模型网关与治理（AI-13–16：4 份，48 项）

- **AI-13（12 项，第 2 条）**：第 1 条查流式 SLI 分母是否为完整请求而非 SSE 帧及 `X-Accel-Buffering: no`。第 2 条 PromQL `topk(4, sum by (reason) (rate(gateway_llm_bad_requests_total[5m])))`。判据：MWMBR 告警触发后按主导 `reason` 分流（`abort` 查超时/OOM，`ttft` 查排队，`itl` 查 KV 与抢占）。
- **AI-14（12 项，第 1 条）**：`python3 calc/14.py` 核对备商配额覆盖 $`\eta_{\text{quota}}`$ 与兼容覆盖 $`\eta_{\text{compat}}`$。判据：有效切流覆盖 $`c_{\text{eff}} < 0.75`$ 时为备池开 5%–10% 活流量并提额或购 PTU。
- **AI-15（12 项，第 1–2 条）**：第 1 条查 `config.json` 确认 `ignore` 含 `lm_head` 并跑 `python3 calc/15.py` 对账净 KV（低于 `2 * max_model_len` 阻断）；第 2 条在 `VLLM_BATCH_INVARIANT=1` 下跑 64 条探针对比 `--enforce-eager` 与 CUDA Graph。判据：Top-1 一致率低于 99% 即拦截镜像。
- **AI-16（12 项，第 1 条）**：`python3 calc/16.py` 算语义缓存误召回盈亏点 $`p_{\text{fp}}^*`$。判据：阴影双发实测误召回超 $`0.5\, p_{\text{fp}}^*`$ 即停止放宽阈值并收紧 $`\tau \ge 0.92`$；500× 赔付链路仅留精确哈希。

### 2.5 Agent 与 AI 经济性、扩展专题及索引卷（AI-17–20、22–27：10 份，120 项）

- **AI-17（12 项，第 3 条）**：第 1 条查 `preprocessor_config.json` 将默认 `max_pixels=12845056` 压降至 `1003520`–`2007040` 并限媒体数。线上首条排查见第 3 条：比对 `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`、`vllm:num_requests_waiting` 与 `asyncio` 心跳。判据：GPU `< 15%`、等待为 `0`、单核 CPU 100% 且心跳 `> 50 ms`，判为同步预处理锁死事件循环。
- **AI-18（12 项，第 2 条）**：第 1 条 CI 用恒报错工具断言运行态 `recursion_limit`（交互 `<= 20`、离线 `<= 50`）、`max_wall_seconds` 与 `max_cost_usd`。第 2 条 PromQL `histogram_quantile(0.99, sum by (le, agent_name) (rate(agent_run_cost_usd_bucket[5m])))`。判据：交互型 P99 超 `0.50 USD` 或累计输入超 `400,000` Token 触发告警并抽样 Trace。
- **AI-19（12 项，第 1 条）**：PromQL `(DCGM_FI_DEV_GPU_UTIL > 85) and (DCGM_FI_PROF_PIPE_TENSOR_ACTIVE < 0.05) and (DCGM_FI_DEV_POWER_USAGE < 250)`（持续 10 分钟）。判据：命中即判为空转或通信挂起，抓 NCCL Flight Recorder 并隔离作业。
- **AI-20（12 项，第 2 条）**：第 1 条核对各区带 SLA 物理预留与审批配额差额，审批配额不计入 N-1 备灾。第 2 条 `python3 calc/20.py` 代入近 30 天月增速 $`g`$ 与交期 $`L, \sigma_L`$。判据：有效利用率触及 95% 保障触发线 $`u_{\text{eff,95}}^*`$ 即启动扩采。
- **AI-23（12 项，第 1–2 条）**：`python3 calc/23.py` 核对草稿显存税与 4K 硬并发折损，并扫频标定真实并发拐点 $`B_{\text{cross}}`$ 与最优步长 $`K^*`$。判据：净 KV 池缩水超阈值或并发越过拐点致吞吐倒挂时自动退回 $`K=0`$。
- **AI-24（12 项，第 1–2 条）**：PromQL `(gpu:dev_util_ratio > 0.85) and (gpu:prof_tensor_active < 0.05)` 与 `(gpu:board_power_watts > 350) and (gpu:prof_gr_active == 0)`。判据：命中假满载立即转查 NCCL 挂死，命中 Profiling 静默归零立即封锁空卡误回收。
- **AI-25（12 项，第 3 条）**：首分钟并行跑 `kubectl -n ai-infer get pods`、网关 429/5xx 与 GPU 驱动健康三联。判据：75 s 内硬切入硬件/引擎/网关三大域并按爆炸半径落锤留现场或驱逐。
- **AI-26（12 项，第 1、9 条）**：查引擎 KV/前缀与网关预扣比率（C1–C8 专项命令）并启动战情室 T+0–T+15 分钟四角色交接。判据：T+3 min 并行派发首查三联、T+8 min 否决误区直奔止血动作。
- **AI-27（12 项，第 1、7 条）**：查节点 MIG 切片/MPS 线程顶、Kueue `lendingLimit` 与 `lspci` RDMA/ACS，并核验 90 s 幂等存证夹具。判据：出现「合法默认」叠层或存证超时即阻断准入与自愈重启。
- **AI-22（12 项，第 1 条）**：`python3 tools/arith.py frag <n> 8 <busy> spread` 对照 `binpack`（全套自检见 `python3 tools/arith.py --selftest`）。判据：`F8` 超过 25% 时迁出单卡任务或切至 `MostAllocated` / FGD；实测偏离速算超 15% 时切入 `calc/NN.py` 核验。

## 第 3 章 · 算力池化、调度与训练容错公开案例库

第 3–5 章收录全书 25 篇正文的全部 76 起公开一手案例（18 起【公开事故】、16 起【厂商公告】、42 起【公开事件·审计报告】），标签与数字照搬原篇。最具代表性的 25 条一手来源保留内联引用，其余社区 Issue/PR 原链接可经对应正文小节直达。本章为 AI-01..08 的 22 起案例（5 起公开事故、4 起厂商公告、13 起审计报告）。

![76 起公开案例里审计报告占 42 起，覆盖全部六大正文阶段](assets/21-ai-runbook-index/fig-05.svg)

### 3.1 【厂商公告】Alibaba PAI 生产集群碎片搁浅（NSDI '22 & ATC '23）

Cluster H（1,200+ 节点、6,200+ GPU）在 92% GPU 分配率（CPU 75%）下已无法接新任务，但全集群仍有 500 张空卡；约 92% 节点剩余不足 1 卡而 49% 排队任务请求整卡，叠加 CPU/内存耗尽搁浅，FGD 算法最高降未分配 GPU 49%（盘活 290 卡）[[1]](https://www.usenix.org/conference/atc23/presentation/weng)。失效机制：总分配率掩盖整卡碎片与多维搁浅（[AI-01](./01-gpu-pooling-fragmentation.md) 第 5.1 节）。

### 3.2 【厂商公告】NVIDIA Linux 驱动 MIG 分区漏洞 CVE-2026-24197（2026-05）

Bulletin 5821（CVSS 6.5，CWE-1188，影响 R595 `< 595.71.05`、R580 `< 580.159.03`、R535 `< 535.309.01`）指出 MIG 分区重配置存在内存路由初始化缺陷，可致数据损坏或整卡挂起 DoS[[2]](https://cveawg.mitre.org/api/cve/CVE-2026-24197)。失效机制：硬件数据面隔离不覆盖内核重配路径（AI-01 第 5.2 节）。

### 3.3 【公开事件·审计报告】NVIDIA `k8s-device-plugin` MPS 切换崩溃与副本溢出（2025–2026）

Issue #1726（GPU Operator `v26.3.0`，PR #1822 修复）动态热切 MPS 时 `config-manager` 索引空切片 `cmdline[0]` 引发 panic 循环；Issue #1118 记录 A16 设 6 副本、T4 超 21、A30 超 30 即报设备不可用。失效机制：热切换缺空态校验，安全副本远低于理论 60 上限（AI-01 第 5.3 节）。

### 3.4 【公开事件·审计报告】Kueue Fair Sharing 无限抢占-再准入循环（2026-08 至 2026-10）

Issue #16666（Kueue `v0.19.0`，PR #16738 修复）在双子 Cohort 共享 24 张双卡型 GPU 时，抢占按全局多 Flavor DRS 判定而再准入按同卡型非借用锦标赛判定，形成死循环[[22]](https://github.com/kubernetes-sigs/kueue/issues/16666)；Issue #14543 记录 `fillBackWorkloads` 抬高 DRS 引发跨队列循环。失效机制：抢占与准入口径分裂（[AI-02](./02-gang-scheduling-quotas.md) 第 5.1 节）。

### 3.5 【公开事件·审计报告】Volcano v1.15.1 Gang 永久搁浅与 `Spec.Deserved` 失效（2026-07 至 2026-08）

Issue #5805 复现节点 `drain`/`uncordon` 后，`drf` 排序把已占 `1/2` 卡的残缺 Gang 恒压在 0 份额新任务之后，卡位被 filler 抢走永久死锁，且默认 `proportion` 插件忽略 `Queue.Spec.Deserved`。失效机制：默认无抢占与 DRF 排序压制残缺作业（AI-02 第 5.2 节）。

### 3.6 【公开事件·审计报告】Kueue TAS 碎片抢占误准入与跨队列冲突（2025–2026）

Issue #5243 驱逐 4 节点上 8 个低优作业凑齐全局配额后准入整机偏好 8-GPU 作业，因无单机 8 空卡而永久 Pending 并队头阻塞；Issue #10815 记录超借下 GB200 16 节点 `nvlink` 切片抢占停摆。失效机制：抢占选 victim 未与拓扑求解打通（[AI-03](./03-topology-aware-placement.md) 第 5.1 节）。

### 3.7 【公开事件·审计报告】Kueue TAS 节点替换触发同节点双 Pod 误排（2026-02）

Issue #9210（PR #9211 修复）记录 `node1` 变 `NotReady` 后若旧 `Terminating` Pod 快速消失，`topology_ungater.go` 按标签读 rank 反而把新 `pod1` 误配回已跑 `pod2` 的 `node2`，令补入的 `node3` 空置。失效机制：清理速度竞态改变 rank 分配分支（AI-03 第 5.2 节）。

### 3.8 【厂商公告】Meta RoCE 跨 AI Zone 过订阅与最小割调度（2024-08）

Meta 配合 SIGCOMM '24 披露训练跨单 AI Zone 经由过订阅 ATSW 汇聚层时，调度器按服务器逻辑拓扑求解最小割并推荐 rank 映射，将高频通信留在区内[[3]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。失效机制与对策：未对齐逻辑 rank 与物理域会把集合通信砸向过订阅链路（AI-03 第 5.3 节）。

### 3.9 【公开事件·审计报告】Karpenter GPU Spot 中断因 PDB 滞留僵尸态（2023-02 至 2023-05）

Issue #3562 与 #3383 显示配 10 分钟优雅终止期与 PDB 的 `gpu-spot` 节点在 2 分钟中断窗口内无法排空，EC2 销毁后仍被 PDB 阻塞 16 分钟、`DeletingNode` 触发 145 次滞留僵尸态。失效机制：K8s 软保护规则撞上云商 2 分钟硬回收窗口（[AI-04](./04-train-infer-colocation.md) 第 5.1 节）。

### 3.10 【公开事件·审计报告】FlashInfer 在 MPS 限额下按 `%smid` 越界写触发 Xid 31（2026-11 至 2026-12）

Issue #9484（PR #9499 修复）在驱动 `615.71.09`、50% MPS 限额下复现：包装层按缩减 SM 数分配缓冲，内核却按物理 `%smid` 写入引发 `Xid 31` 并连坐同卡全部进程。失效机制：软件限额视角与物理 SM 编号失配（AI-04 第 5.2 节）。

### 3.11 【公开事故】Meta Llama 3 405B 与 RSC 万卡容错及柠檬节点治理（2024–2025）

16,384 张 H100 在 54 天录得 466 次中断（419 次意外、MTBI 3.09 h），约 78% 源于硬件问题；靠常驻 NCCL Flight Recorder 应对 NVLink 静默停顿，54 天仅 3 次需大量人工介入，ETTR 保持 > 90%[[4]](https://arxiv.org/abs/2407.21783)。Meta RSC 治理 40 台柠檬节点把 512+ GPU 作业失败率从 14% 压至 4%[[5]](https://arxiv.org/abs/2410.21680)。失效机制：万卡规模下缺自动诊断与柠檬剔除将直接吞噬 ETTR（[AI-05](./05-distributed-training-fault-tolerance.md) 第 5.1 节）。

### 3.12 【公开事故】MegaScale 万卡训练自愈与多层轻量自检（NSDI '24）

12,288 卡 175B 预训练（55.2% MFU）靠心跳守护加多层轻量自检（RNIC-GPU Loopback、机内 `all-to-all`、同 ToR `all-reduce`），自动恢复 > 90% 异常，平均检测加诊断 < 10 分钟、15 分钟内追平进度[[6]](https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng)。失效机制与对策：空载探活漏检、全量压测太慢，需分层快速定界（AI-05 第 5.2 节）。

### 3.13 【公开事件·审计报告】PyTorch #126544 与 Kubeflow Trainer #1947 / #2320 容错栈缺陷（2023–2024）

PyTorch #126544 中损坏 CUDA 上下文令 `ncclCommWatchdog` 绕过 `ASYNC_ERROR_HANDLING=0/2` 直接 `abort` 强杀进程；Kubeflow #1947 / PR #2320 将弹性 `WORLD_SIZE` 错设为 `replicas` 并引发空指针崩溃。失效机制：受损 CUDA 上下文只能靠进程/Pod 级隔离兜底（AI-05 第 5.3 节）。

### 3.14 【公开事故】Meta 机群 SDC、Google 瞬态错误与 Llama 3 慢卡实证（2021–2024）

Meta 18 个月在数十万台服务器检出数百颗跨代 SDC 芯片[[7]](https://arxiv.org/abs/2102.11245)；Google 披露逃逸出厂测试的微架构瞬态计算错误；Llama 3 405B 54 天录得 6 次 GPU SDC 与 1%–2% 昼夜 DVFS 波动[[4]](https://arxiv.org/abs/2407.21783)。失效机制：硬件非严格 Fail-Stop，慢卡与 SDC 无硬件告警（[AI-06](./06-stragglers-silent-corruption.md) 第 5.1 节）。

### 3.15 【公开事件·审计报告】云坏节点实测与门级 GPU 注入 SDC 审计（2025–2026）

ACL '25 借助淘汰坏节点跑 XLA 确定性对照，证实各子模块失配高度异质且传统 ABFT 无法高召回捕获；DSN-S '26 投入超 300 万仿真小时分析 6 亿次损坏输出，证实显性 `NaN`/`±INF` 仅占 1.01%。失效机制：绝大多数 GPU SDC 以合法浮点数混入梯度（AI-06 第 5.2 节）。

### 3.16 【公开事故】OPT-175B Loss 发散与灰色慢节点治理（2022–2025）

OPT-175B（992 张 A100）发散前动态 Loss Scale 跌零且末层激活 $`L_2`$ 范数骤升，需回滚更早健康快照并收紧梯度裁剪（1.0 → 0.3）[[8]](https://arxiv.org/abs/2205.01068)；结合 FAST '18 101 起 Fail-Slow 故障转换规律与 MegaScale 步内追踪，证实底层纠错把显性坏件转化为慢卡。失效机制：异常跨检查点潜伏放大回滚损耗（AI-06 第 5.3 节）。

### 3.17 【公开事故】Meta OPT-175B 预训练重启与多版本检查点回滚（2021-11 至 2022-01）

992 张 A100 约 2 个月预训练发生 ≥ 35 次人工重启、超 100 台宿主机轮换与推算 70+ 次自动硬件重启；人工排障拉长 $`R`$，发散迫使跨多版本回滚[[8]](https://arxiv.org/abs/2205.01068)。失效机制：人工诊断拉长恢复窗，单份快照难抵跨步潜伏损坏（[AI-07](./07-checkpoint-orchestration-ettr.md) 第 5.1 节）。

### 3.18 【厂商公告】Meta 与 Crusoe 1,856 张 H200 异步 DCP 实测（2025-04）

1,856 卡 H200 启用线程异步 DCP 后 GPU 阻塞压至 0.78 s，但后台线程争抢 GIL 令吞吐二次下跌、后台耗约 436 s；切 Cached Save Plans 加进程隔离压至约 67 s（约 6.5× 提速）[[9]](https://pytorch.org/blog/6x-faster-async-checkpointing/)。失效机制：共享 GIL 让后台线程在 CPU 侧拖慢 GPU 发射（AI-07 第 5.2 节）。

### 3.19 【公开事件·审计报告】PyTorch DCP `async_save` 三类并发与滞留缺陷（2024–2026）

#123447 共用默认进程组致 `dist.barrier()` 挂死；#187996 / PR #191558 在 GB200 AArch64 跨线程释放缓冲致每次保存滞留一份缓冲直至 OOM；#207723 重叠 `async_save` 交错集合通信致挂死或损坏。失效机制：缺独立进程组、同线程释放与单飞门控（AI-07 第 5.3 节）。

### 3.20 【公开事件·审计报告】Accelerate #4195 与 TorchData #1555 / #1561 续读静默漂移（2026-08 至 2026-10）

`accelerate#4195` 漏存 epoch 计数令重启后游标对齐但顺序全错；`data#1555` 未迭代即二次落盘丢位；`data#1561` 共享 `Generator` 改写后续序列，均零报错。失效机制：恢复只对账权重而未对账样本哈希（[AI-08](./08-training-data-pipeline-posttrain.md) 第 5.1 节）。

### 3.21 【公开事件·审计报告】vLLM #16564 与 veRL #12 休眠乱码与多机挂起（2024-11 至 2025-04）

`vllm#16564` 暴露 Sleep Level 2 清空非参数 `named_buffers()`（如 RoPE 缓存）而 `load_weights()` 未恢复致唤醒乱码；`verl#12` 在 8 节点 PPO 因微批整除归零与不均等 `all_gather` 静默挂死。失效机制：休眠漏存非权重缓冲，并行整除缺预检（AI-08 第 5.2 节）。

### 3.22 【公开事件·审计报告】OpenRLHF #1422 Agent 异步 RL 全词表 FP32 Logits OOM（2026-11）

8×B200（178.34 GiB/卡）跑 9B 模型（词表 248,320）32K–65K 轨迹在 micro-batch 1 下仍首次反向 OOM：全词表 FP32 Logits 单张量即占 30.3–60.6 GiB。失效机制：大词表长序列使输出头激活反超权重成为显存主瓶颈（AI-08 第 5.3 节）。

## 第 4 章 · 在线推理与模型网关公开案例库

本章收 AI-09 至 AI-16 的 23 起公开案例（5 起公开事故、3 起厂商公告、15 起审计报告）。这层最突出的特征是大量故障表现为 HTTP 200 下的跨租户暴露、精度跌落、乱码或配额悄然烧光，传统 5xx 熔断完全失明。

![推理与网关公开事故多表现为 HTTP 200 静默劣化](assets/21-ai-runbook-index/fig-06.svg)

### 4.1 【公开事故】Cloudflare Workers AI GLM-5.3 跨请求 KV 暴露（2026-08 至 2026-09）

08-27 至 09-09（10-26 披露），`@cf/zai-org/glm-5.3` 共 155 条响应混入他客片段，全部来自超 681,280 Token 提示[[10]](https://blog.cloudflare.com/kv-cache-exposure-remediation/)[[11]](https://www.lmsys.org/blog/2026-10-26-cf-security)。配置上下文 1,048,576 Token 但实际 Prefill KV 池仅 681,280 Token，超池提示在 SGLang 分离拒绝路径状态字段分歧漏过准入检查并读取未清零复用页。失效机制：KV 池小于上下文上限叠加拒绝状态机缺陷（[AI-09](./09-inference-queueing-kv-memory.md) 第 5.1 节）。

### 4.2 【公开事件·审计报告】vLLM V1 #25538 与 #18115 分块恢复活锁与满池断崖（2025-07 至 2025-10）

#25538 恢复被抢占长 Prefill 时仅按单步 `token_budget` 申请槽位致「恢复 → 算一块 → 池满 → 再抢占」活锁[[23]](https://github.com/vllm-project/vllm/issues/25538)；#18115 实测近 100% KV 水位下生成吞吐由 237.6 跌至 9.1–11.2 tok/s。失效机制：局部准入未对账整条剩余需求（AI-09 第 5.2 节）。

### 4.3 【厂商公告】SGLang / LMSYS 异步 RDMA 中止竞态与 Deferred Release（2026-10）

已投递网卡的单边 RDMA 写不可撤回；中止请求 A 后 Decode 立即释放槽位给 B，迟到抵达的 A 写入静默覆写 B 的 KV 页；v0.5.21 引入 `ABORT_ACK` 排空隔离修复[[11]](https://www.lmsys.org/blog/2026-10-26-cf-security)。失效机制：异步 DMA 生命周期长于控制面释放周期（[AI-10](./10-prefill-decode-disaggregation.md) 第 5.1 节）。

### 4.4 【公开事件·审计报告】vLLM `MooncakeConnector` Decode 滞留与 HBM 泄漏（2026-03）

Issue #35943（vLLM 0.16.0）中 P→D 传输失败后 Decode 侧 `PullReqMeta.expire_time` 未赋值且错误仅打日志，请求永久滞留 `WAITING_FOR_REMOTE_KVS` 耗尽整卡 HBM。失效机制：双端租约不对称且错误分支漏终态通知（AI-10 第 5.2 节）。

### 4.5 【公开事件·审计报告】NVIDIA Dynamo 视频重解码击穿 KV 租约与失败交接（2026-10 至 2026-11）

#19329 中 Decode 重跑视频解码高并发排队 96–371 s（峰值约 1,177 s），击穿 Prefill 默认 30 s 租约致迟到读取陈旧 KV 吐乱码；#17757 显示 Prefill `error` 后仍广播交接令 Decode 悬空。失效机制：隐藏预处理排队击穿跨池租约（AI-10 第 5.3 节）。

### 4.6 【公开事件·审计报告】vLLM PR #51899 与 #59335 哈希碰撞与同名 LoRA 污染（2026-08 至 2026-10）

PR #51899 暴露 `extra_keys` 无类型标签致 `cache_salt="foo"` 与 LoRA `foo` 哈希碰撞复用跨权重 KV；PR #59335 指出仅按适配器名哈希令热重载后继续复用旧权重 KV。失效机制：缓存键缺源类型标签与路径版本（[AI-11](./11-kv-cache-prefix-routing.md) 第 5.1 节）。

### 4.7 【公开事件·审计报告】SGLang PR #24198 RadixCache 切分路径漏传 FP8 缩放因子（2026-05 至 2026-08）

FP8 KV 下 RadixCache 命中切分为 ragged+paged 路径时漏传 `k_scale`/`v_scale`，首条冷请求正常，共享前缀次请求以 HTTP 200 静默吐出乱码。失效机制：冷热执行路径分叉遗漏补丁覆盖（AI-11 第 5.2 节）。

### 4.8 【公开事件·审计报告】LMCache Issue #7340 L1 驱逐步长失配退化重算（2026-12）

L1 配额 255 GB 按 0.98 水位与 0.2 比例单次仅腾 51 GB，装不下 1 条 1M 上下文 KV；L2 命中加载静默回退重算，连续写入静默丢块（5 次 512K 加载 3 次残缺）。失效机制：暂存层驱逐步长小于最大对象体积（AI-11 第 5.3 节）。

### 4.9 【公开事件·审计报告】vLLM 启动剖析与持久化缓存残余冷启动（2025-06）

#19824 实测 Llama-70B-FP8 权重全热仍超 215 s（P2P 60 s + 编译 70 s + CUDA Graph 60 s + 其他 25 s）；#20264 命中 `torch_compile_cache` 后 `init engine` 仍需 34.11 s、Pod Ready 达 59 s。失效机制：仅压权重下载未治编译与图捕获段（[AI-12](./12-model-weight-distribution-scaling.md) 第 5.1 节）。

### 4.10 【公开事件·审计报告】NVIDIA Dynamo v1.2.0 动态 Worker ID 污染编译缓存（2026-06）

#10695 暴露每轮动态 `fpm_worker_id` 写入 `additional_config` 令每个新 Pod 哈希漂移、PVC 缓存命中归零、每次扩缩重跑 22.56 s 编译。失效机制：易变运行 ID 渗入确定性缓存键（AI-12 第 5.2 节）。

### 4.11 【厂商公告】KServe `LLMInferenceService` 移除冗余 `storageInitializer` 阻塞（2026-01）

PR #4970 将默认注入的 `storageInitializer` 改为可选，消除与 Model Streamer 流式直灌叠加造成的双倍百 GB 落盘与临时盘耗尽[[12]](https://github.com/kserve/kserve/pull/4970)。失效机制与对策：平台默认 InitContainer 与引擎加载路径重复 I/O（AI-12 第 5.3 节）。

### 4.12 【公开事故】Anthropic Claude Code 思维链缓存失效烧光配额（2026-03 至 2026-04）

03-26 上线的 `clear_thinking_20251015` 空闲优化因状态未复位，令会话跨过 1 小时后每轮清除旧思考块、持续引发 Prompt Cache 未命中并加速耗尽订阅用量配额，于 04-10（v2.1.101，持续 15 天）修复（其余两起变更至 04-20 全部收口），04-23 重置全部订阅用户用量配额[[13]](https://www.anthropic.com/engineering/april-23-postmortem)。失效机制：状态未复位持续破坏缓存前缀（[AI-13](./13-llm-slo-token-rate-limiting.md) 第 5.1 节）。

### 4.13 【公开事件·审计报告】LiteLLM 流式 TPM 漏计与并发会话预算绕过（2026-07 至 2026-12）

#41610（PR #57854 修复）中 `stream=true` 回调因 `litellm_model_name` 为 `None` 静默跳过部署 TPM；#34732 证实 `max_budget_per_session` 不为在途并发预留容量致同时放行越界。失效机制：流式日志缺元数据，准入缺在途预扣锁（AI-13 第 5.2 节）。

### 4.14 【公开事件·审计报告】Envoy Per-Route 限流覆写冲突与事后超发边界（2026-06）

Envoy #45611 中动态覆写 `RateLimit.Override` 与按成本扣减 `hits_addend` 分属两条互斥代码路径；Agent Router 与 Kong 均事后扣减不中断在途流。失效机制：通用 HTTP 限流原语难兼顾动态配额与事前显存保护（AI-13 第 5.3 节）。

### 4.15 【公开事故】OpenAI 2024-12-11 全网遥测配置击穿控制面与 DNS

15:16 至 19:38 PST（4 小时 22 分钟），新遥测配置在全球数百 K8s 集群引发节点高开销 API 操作压垮控制面，20 分钟本地 DNS 缓存掩护放大发布，过期后全部 9 个 API 与 5 个 ChatGPT 组件瘫痪[[14]](https://status.openai.com/incidents/ctrsv3lwd797)。失效机制：全局推送且修复路径依赖故障控制面（[AI-14](./14-model-gateway-routing-fallback.md) 第 5.1 节）。

### 4.16 【公开事故】Anthropic 2025-08/09 1M 池误路由与粘性会话放大

08-05 起短上下文 Sonnet 4 请求误入 1M 上下文池（初 0.8%），08-29 负载均衡变更将其推至 08-31 峰值 16%、波及约 30% 活跃 Claude Code 用户；粘性会话把受害者锁定在错池上，5xx 熔断完全失明[[15]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。失效机制：粘性锁定局部劣化，缺少在线语义探针（AI-14 第 5.2 节）。

### 4.17 【公开事件·审计报告】LiteLLM 流式故障转移三联缺陷（2026-08 至 2026-11）

#35578 流中失败按部署名查错表致 11 跳备链归零；#49795 纯思考前缀置真 `sent_first_chunk` 封死正文前切流；#55036 读体后断连引发 4× 非幂等重发。失效机制：流式切流状态机在首块、思考段与断连处失配（AI-14 第 5.3 节）。

### 4.18 【公开事故】Anthropic 2025-08/09 TPU 字符损坏与 XLA 近似 Top-K 误编译

08-25 TPU 配置变更致英文回复偶混泰文/中文；08-26 采样重写为根治此前 `xla_allow_excess_precision=true` 下的 BF16/FP32 精度分歧（偶发丢最高概率词）移除了旧补丁，反而暴露被其掩盖的特定批大小下 XLA 近似 Top-K 误编译[[15]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。失效机制：编译器隐式精度升格与近似算子边界致静默损坏（[AI-15](./15-quantization-drift-eval-gates.md) 第 5.1 节）。

### 4.19 【厂商公告】vLLM Hopper FlashAttention-3 128K FP8 KV 精度跌落（2026-04）

H100 开 `--kv-cache-dtype fp8` 后 128K 大海捞针准确率从 BF16 的 91% 落至 13% 且零报错，源于 > 100K 规约维中间累加器漂移；FA3 两级累加定期冲刷至 FP32 后恢复至 89%[[16]](https://vllm.ai/blog/2026-04-22-fp8-kvcache)。失效机制：短窗测试掩盖长规约维硬件累加误差（AI-15 第 5.2 节）。

### 4.20 【公开事件·审计报告】开源引擎量化核函数三联静默损坏（2023–2026）

vLLM PR #34577 Marlin BF16 小尺度反量化下溢约 $`2^{-112}`$ 归零乱码；vLLM #50881 A800 FP8 E5M2 在 Eager 正常而 CUDA Graph 损坏索引；TensorRT-LLM #652 AWQ 默认误量化 `lm_head`。失效机制：精度、图捕获与输出头保护缺上线对账门禁（AI-15 第 5.3 节）。

### 4.21 【公开事件·审计报告】LiteLLM 精确缓存跨租户泄露与 API 表面串味（2026-10 至 2026-12）

#49313（v1.106.6）证实精确缓存未绑定虚拟密钥/团队且允许请求体覆写 `cache.namespace` 致跨租户泄露[[24]](https://github.com/BerriAI/litellm/issues/49313)；#56205 因 `get_cache_key` 漏 API 表面致 `/v1/messages` 返回 OpenAI 体。失效机制：缓存键缺租户与协议维度且信任客户端入参（[AI-16](./16-semantic-cache-structured-output.md) 第 5.1 节）。

### 4.22 【公开事件·审计报告】vLLM 文法编译池 CFS 饥饿与 XGrammar 吐 25 万空格（2026-07 至 2026-09）

#49460（修复 PR #49461 截至 2026-12 仍未合入）中 172 核宿主机 6 核容器建 86 编译 worker 致 CFS 节流贴近 1.00，GPU SM 7%–12%、零排队但 ITL P99 由 9.9 涨至 196 ms；#55313 状态机失步吐出 249,698 个空格。失效机制：线程池忽略 cgroup 配额，受限解码缺空白符熔断（AI-16 第 5.2 节）。

### 4.23 【公开事件·审计报告】vLLM 分块预填充超额准入与长上下文 OOM 杀引擎（2026-04 至 2026-12）

#71763 `scheduler_reserve_full_isl` 漏扣在途分块剩余块致 8 条 30K 提示压垮 163K 池；#40420 在 262K 上限、548K KV 池下，单条 196K 提示即于临时拼接路径 OOM 杀整机。失效机制：准入漏计在途余量，上线前缺满窗 OOM 探针（AI-16 第 5.3 节）。

## 第 5 章 · 多模态、Agent、FinOps 与多区容灾公开案例库及 20 组示意推演

本章先收 AI-17 至 AI-20 的 12 起公开案例（3 起公开事故、1 起厂商公告、8 起审计报告），最后以速查表归档全书 20 组【示意】场景。

![从单卡内核到跨区云控，五层均存在跨层静默失效](assets/21-ai-runbook-index/fig-07.svg)

### 5.1 【厂商公告】vLLM 镜像多模态缓存失步 GHSA-ph3r-5jfg-f84f（2026-09）

CVE-2026-105753（CVSS 6.5，CWE-617，影响 `< 0.28.0`）：超长带图请求写入前端 P0 哈希后因超 `max_model_len` 被拒未达引擎 P1，后续同图命中 P0 发 `None` 占位符触发 P1 断言崩溃[[17]](https://github.com/vllm-project/vllm/security/advisories/GHSA-ph3r-5jfg-f84f)。失效机制：镜像缓存拒绝路径未回滚前端写入（[AI-17](./17-multimodal-serving-pipelines.md) 第 5.1 节）。

### 5.2 【公开事件·审计报告】vLLM #49317 与 PR #49608 同步图像预处理锁死事件循环（2026-07 至 2026-08）

每单 200 张互异图压测时 GPU `sm ≈ 0`、无排队；`AsyncLLM.add_request()` 在事件循环线程同步跑 HF 预处理锁死并发，PR #49608 卸至线程池后平均延迟 6.17 → 3.50 s、心跳 323 → 2 ms。失效机制：CPU 密集预处理阻塞异步事件循环饿死 GPU（AI-17 第 5.2 节）。

### 5.3 【公开事件·审计报告】vLLM-Omni #11852 扩散准入窗口僵尸去噪（2026-12）

扩散批等待窗口内 `abort()` 未在派发前排空，已取消请求仍送入执行器，在 15–90 s 去噪周期里空烧 GPU 并拖慢同批正常单。失效机制：取消队列与批派发缺原子排空（AI-17 第 5.3 节）。

### 5.4 【公开事件·审计报告】LangGraph #9416 / PR #9417 魔数判等吞掉 `recursion_limit`（2026-03 至 2026-10）

构图绑定 `9999` 步而 `merge_configs` 在传入值等于 `LANGGRAPH_DEFAULT_RECURSION_LIMIT`（如 1,000）时静默丢弃，遗留 9,999 步上限[[25]](https://github.com/langchain-ai/langgraph/issues/9416)；按 AI-18 `calc/18.py` 算例，128K 滑窗敞口由 USD 372.94 推高至 USD 3,869.05。失效机制：魔数判等取代哨兵对象区分显式入参（[AI-18](./18-agent-runtime-reliability.md) 第 5.1 节）。

### 5.5 【公开事件·审计报告】E2B JS SDK 回调泄流绕过超时与默认销毁契约（2026-10 至 2026-11）

#2154 中回调抛错清掉 `timeoutMs` 定时器却未关 `/execute` 响应体致内核越时锁死；#2056 中省略 `lifecycle.on_timeout` 静默落入破坏性 `kill` 而非 `pause`。失效机制：错误分支漏关流，默认超时动作具破坏性（AI-18 第 5.2 节）。

### 5.6 【公开事件·审计报告】OpenAI Agents SDK `tool_choice="required"` 首步误触写工具（2026-10 至 2026-11）

#5461 / PR #5640 中只读请求裁掉读工具后列表仅剩写工具，`tool_choice="required"` 强迫首步执行写操作，`reset_tool_choice` 首步后才复位无法事前拦截。失效机制：采样强制约束凌驾权限门禁（AI-18 第 5.3 节）。

### 5.7 【公开事故】METR API 密钥暴露与无消费硬顶（2026-03，披露 2026-08）

个人 EC2 上的 Agent 编排面板因 fail-open 认证缺陷公网暴露通用 API 密钥；高频评测限流噪声掩盖异常、看板缺限流数据且赠予额度无硬消费顶，三周耗尽商业价值约 60 万美元（USD 600,000）额度[[18]](https://metr.org/blog/2026-08-31-security-update/)。失效机制：鉴权、可观测与消费封顶三层同时失守（[AI-19](./19-ai-finops-unit-economics.md) 第 5.1 节）。

### 5.8 【公开事件·审计报告】LiteLLM 缓存计费双向失真击穿预算（2026-04 至 2026-05）

#26807 自定义定价绕过缓存单价虚高 +66.6% 误杀额度；#29145 Bedrock Converse 忽略缓存单价漏计 -62.3% 击穿预算硬顶。失效机制：网关本地算费与云商缓存定价口径脱钩（AI-19 第 5.2 节）。

### 5.9 【公开事件·审计报告】`dcgm-exporter` Profiling 静默归零与 `GPU-Util` 溢出（2024–2026）

#662 节点满载时 `DCGM_FI_PROF_GR_ENGINE_ACTIVE` 静默归零且无报错；#418 与 `DCGM#199` 中 `GPU_UTIL` 偶发溢出至 `113,522` 乃至 `4,294,967,295`。失效机制：原始遥测未经活性校验与范围清洗即喂给回收器和归因（AI-19 第 5.3 节）。

### 5.10 【公开事故】AWS `us-east-1` DNS 竞态与 EC2 新机中断 8 小时（2025-10-19 至 2025-10-20）

全事件约 14.5 小时：DynamoDB DNS 竞态留下空记录致 EC2 DWFM 拥塞崩塌，02:25–10:36 PDT 长达 8 小时 11 分钟无法拉起新机；NLB 健康检查抖动触发自动故障切换放大负载，09:36 人工关闭才稳住[[19]](https://aws.amazon.com/message/101925/)。失效机制：云控瘫痪击穿按需扩容，无迟滞切换放大过载（[AI-20](./20-gpu-fleet-capacity-planning.md) 第 5.1 节）。

### 5.11 【公开事故】Google Cloud 全局策略故障与 Cloudflare Workers AI 级联中断（2025-06-12）

空字段配额策略数秒经 Spanner 全球复制触发 Service Control 崩溃循环与全球 503（核心 3 小时，`us-central1` 因重启惊群耗 2 小时 40 分钟）[[20]](https://status.cloud.google.com/incidents/ow5i3PPK96RduMcb1SsW)；底层依赖该云商存储的 Cloudflare Workers KV / Workers AI 全球中断 2 小时 28 分钟[[21]](https://blog.cloudflare.com/cloudflare-service-outage-june-12-2025/)。失效机制：策略数据秒级全局复制，底层云同源引发跨商级联（AI-20 第 5.2 节）。

### 5.12 【公开事件·审计报告】Kubernetes MultiKueue 跨集群回退与推理迁移空窗（2025-07 至 2026-07）

#6118 单 `ClusterQueue` 缺本地耗尽自动回退远端机制；#8526 长驻推理跨集群迁移立即删除旧实例造成可用性空窗（标 `Not Planned` 关闭）。失效机制：批作业派发器误用于在线推理无损切流（AI-20 第 5.3 节）。

### 5.13 【示意】全书 20 组按机制构造的示意推演速查

以下为按机制构造的示意场景，数字为算例，不对应任何具名组织或真实公司；全部数值可由对应 `calc/NN.py` 复算。

| 篇·节 | 示意场景 | 核心量化机制 | 复算脚本 |
|---|---|---|---|
| AI-01 5.4 | 64 节点默认 `LeastAllocated` 致 8 卡饥饿与 MPS 连坐 | 320 空卡但 $`F_8=100.0\%`$，同卡 8 副本单错全崩 | `calc/01.py` |
| AI-02 5.3 | 三租户潮汐池高频强杀致有效算力跌穿硬隔离 | 分配率 100.00% 但高频强杀令 Goodput 倒挂 | `calc/02.py` |
| AI-03 5.4 | 跨 Rail 碎片排布叠加两代混跑 MFU 坍缩 | TP=8 跨 2 Leaf 步时 4.05×、MFU 41.4% 跌至 10.2% | `calc/03.py` |
| AI-04 5.3 | 早高峰冷路径抢回超时叠加未隔离混部 | 178.2 s 抢回多吃 5.34% 容量，60 ms GEMM 击穿 ITL | `calc/04.py` |
| AI-05 5.4 | 单颗间歇 Xid 79 毒节点引发 8 轮连环重启 | 132 抽 128 未隔离重抽命中率 96.97% | `calc/05.py` |
| AI-06 5.4 | 万卡训练单卡 PCIe 退化与潜伏 SDC 回滚 | Gen5×16 跌至 Gen3×8 令整步 +150.00%、60.00% 空转 | `calc/06.py` |
| AI-07 5.4 | 千节点异步间隔越过落盘窗叠加 DP 读风暴 | 70 s 撞 120 s 窗暂存翻倍，16 DP 造 64 TiB 读风暴 | `calc/07.py` |
| AI-08 5.4 | 640 卡小文件限流与 64 卡长 CoT 后训练治理 | 128 KiB 打 34,133.3 req/s 损 6.8pp MFU，64 MiB 降 512× | `calc/08.py` |
| AI-09 5.3 | 重尾突发脉冲诱发 RECOMPUTE 亚稳态锁死 | 30 s 脉冲把 KV 推至 98.2%，撤脉冲后仍锁低吞吐 | `calc/09.py` |
| AI-10 5.4 | 大促配比漂移叠加多对一 Incast 级联抖动 | 输入输出比偏 2× 损产能 25.1%，8 路扇入砸单 400G | `calc/10.py` |
| AI-11 5.4 | 40% 热前缀引发纯哈希单副本队爆与有界负载 | 全群均用 < 40% 时 Pod-07 承接 43.9% 流量钉死 100% | `calc/11.py` |
| AI-12 5.4 | 突发爬坡纯等待扩容叠加源站惊群破线 | 前 2 分钟 `waiting=0` 盲区，18 副本齐拉 40 Gbps 源站 | `calc/12.py` |
| AI-13 5.4 | 混合流量纯 RPM 与 `max_tokens` 粗预扣失控 | 2% 100K 请求令 Prefill 放大 8.48×、短单 10.20 s 白屏却 0 次 429 | `calc/13.py` |
| AI-14 5.4 | 16k Prefill 池 94% 负载被 2 次重试锁死 | 到达率微推 7.7% 越拐点，未穿透取消加 2 次重试锁池 | `calc/14.py` |
| AI-15 5.4 | 70B 升 FP8 KV 长尾 JSON 退化四套门禁对比 | 无哨兵 6 h 放出 46,800 坏响应，5% 金丝雀+SPRT 压低两量级 | `calc/15.py` |
| AI-16 5.4 | 语义缓存放宽与 1% 128K 长文混跑拖垮网关 | 误召回 4.50% 越 1.87% 盈亏线，净省 +12.4% 倒挂 -52.0% | `calc/16.py` |
| AI-17 5.4 | 三级扩散流水线 VAE 欠配与同步超时 OOM | 18×H100 推 1.20 req/s 压垮单 L4（0.667 req/s）16 分钟 OOM | `calc/17.py` |
| AI-18 5.4 | 无收敛循环、缓存击穿与沙箱池击穿耦合 | 50 步吐 2,037,500 输入 Token，动态时间戳令费用 7.1× | `calc/18.py` |
| AI-19 5.4 | 峰谷比 5:1 推理池按峰值包年与混合溢出对比 | 按峰买 208 卡均用 15.7%、折合 USD 17.33/1M 输出 | `calc/19.py` |
| AI-20 5.4 | 热备蚕食与静态 50/50 切流引发 N-1 过载 | 借走 2 台热备加冷态降档池，20 s 内将备区 KV 推至 96% | `calc/20.py` |

### 5.14 扩展专题案例速查（AI-23–27：19 起公开案例 + 6 组示意）

AI-23（投机解码）与 AI-24–27（统一观测、值班手册、八案回放与默认陷阱）新增 19 起公开一手案例（5 起公开事故、8 起厂商公告、6 起审计报告）与 6 组机制示意推演，原链接与完整复盘见对应篇目：

| 篇 | 标签 | 案例摘要与核心失效机制 | 复算脚本 |
|---|---|---|---|
| [AI-23](./23-speculative-decoding-sre.md) | 【厂商公告】 | vLLM/EAGLE 3.1 注意力漂移修复与 Red Hat `gpt-oss-120B` 步长倒挂实证 | `calc/23.py` |
| AI-23 | 【公开事件·审计报告】 | vLLM `#41838` EAGLE-2/3 叠加前缀缓存致 12 h 接受长度单调滑落 22% | `calc/23.py` |
| AI-23 | 【公开事件·审计报告】 | vLLM MTP 生产组合缺陷三联审计（`#43559`、`#34650`、`#40756`） | `calc/23.py` |
| AI-23 | 【示意】 | 4×H100 W8A16 70B 并发波峰与高温闲聊漂移致自加速倒挂 | `calc/23.py` |
| [AI-24](./24-llm-infra-observability.md) | 【公开事故】 | Nebius `us-central1` 2026-08-19 冷却中断：同区监控共命运与误判探活 | `calc/24.py` |
| AI-24 | 【厂商公告】 | NVIDIA DCGM Exporter `CVE-2026-47483`（CVSS 8.2）与 4.9/4.10 指标重构 | `calc/24.py` |
| AI-24 | 【公开事件·审计报告】 | vLLM OTLP 零 Span 与多进程 500、SGLang 抓取阻塞与容量错报 | `calc/24.py` |
| AI-24 | 【示意】 | 512 卡 H100 训推混合集群观测失真、高基数爆内存与多信号自愈 | `calc/24.py` |
| [AI-25](./25-llm-infra-runbook.md) | 【公开事故】 | Anthropic 2025-08/09 三起重叠故障：HTTP 200 质量漂移与跨平台噪声 | `calc/25.py` |
| AI-25 | 【公开事故】 | OpenAI 2024-12-11 全球中断（4h22m）：遥测变更打垮控制面与运维锁死 | `calc/25.py` |
| AI-25 | 【厂商公告】 | NVIDIA Xid 154 恢复覆盖规则与 vLLM Sleep Mode / NIXL 安全边界 | `calc/25.py` |
| AI-25 | 【示意】 | 128 卡 H100 在线推理池探针自杀雪崩与三段预授权止血 | `calc/25.py` |
| [AI-26](./26-llm-infra-classic-cases.md) | 【厂商公告】 | C1 KV 拐点：16×H200 L1 驱逐悬崖与分级卸载（`llm-d` + HiCache） | `calc/26.py` |
| AI-26 | 【公开事故】 | C2 多轮模式回归：47 天三次变更错峰叠加（Anthropic Claude Code） | `calc/26.py` |
| AI-26 | 【公开事件·审计报告】 | C3 前缀命中塌缩：`/v1/responses` 晚到系统消息致 97%→6%（SGLang `#49550`） | `calc/26.py` |
| AI-26 | 【示意】 | C4 网关 4× 粗预扣与无抖动重试风暴：63.3% 负载下 60.9% 假 429 锁死 | `calc/26.py` |
| AI-26 | 【厂商公告】 | C5 后处理过重：嵌套正则回溯 319 s 冻死事件循环（vLLM `CVE-2025-48887`） | `calc/26.py` |
| AI-26 | 【示意】 | C6 集群碎片：89.1% 分配率下 $`F_8=85.71\%`$ 卡死 TP=8 扩容 | `calc/26.py` |
| AI-26 | 【公开事件·审计报告】 | C7 非对称 TP 2:1 引发 Mooncake 冲突与双向拉黑（SGLang `#15674`） | `calc/26.py` |
| AI-26 | 【公开事故】 | C8 Bigbang 全局中断：路由误推 37 min 断流与 95 min 回流惊群（OpenAI 2026-09-03） | `calc/26.py` |
| [AI-27](./27-llm-infra-defaults-pitfalls.md) | 【厂商公告】 | NVIDIA Xid 94/95/63/64/154 分级与 MIG/MPS 隔离边界 | `calc/27.py` |
| AI-27 | 【厂商公告】 | Kueue `waitForPodsReady` 默认演进（`#15701`）与 FairSharing 死循环（`#16738`） | `calc/27.py` |
| AI-27 | 【厂商公告】 | NVIDIA DCGM Exporter PodMapper（`#626`）、TFU 30 s 窗与活性缺陷（`#777`/`#702`） | `calc/27.py` |
| AI-27 | 【公开事件·审计报告】 | 多机训练 RDMA 静默退化与 `NCCL_IB_HCA` 误配（`NVIDIA/nccl#1392`） | `calc/27.py` |
| AI-27 | 【示意】 | 256×H100 集群 24 h 复合「合法默认」雪崩与九项准入护栏 | `calc/27.py` |

## 第 6 章 · 六类跨层共同放大器与五步演练改题法

76 起公开案例横跨单卡、训练、推理、网关与云控，把局部扰动推成事故的反复是六类同构放大器。

### 6.1 六类跨层共同放大器

- **口径错位与假信号**：只看总量或失真计数器，把碎片、空转与热点藏在绿盘下。见第 3.1、4.22、5.2、5.9 节；对冲：AI-01 #1、AI-11 #3、AI-16 #4、AI-19 #1–3。
- **硬边界失配与跨层契约缺失**：上层配置或软件限额未与物理池容、寄存器或云商硬窗口对齐。见第 3.2、3.9、3.10、4.1、4.3、4.5、4.8 节；对冲：AI-04 #6, #11、AI-09 #1、AI-10 #6, #8、AI-11 #9。
- **静默退化与 HTTP 200 损坏**：数值漂移、缩放漏传、缓存泄露或游标错位不报 5xx 却持续污染产出。见第 3.14、3.15、3.20、3.21、4.7、4.18–4.21 节；对冲：AI-06 #9–10、AI-08 #4, #10、AI-11 #10–11、AI-15 #2–4, #8、AI-16 #2。
- **状态泄漏与同步阻塞**：异常分支漏释放显存/连接，或同步重操作卡死事件循环。见第 3.18、3.19、4.4、5.1–5.3、5.5 节；对冲：AI-07 #4–6、AI-10 #5、AI-17 #3–4, #9、AI-18 #12。
- **控制面正反馈循环与平方级放大**：调度抢占、无预算重试、缓存失效与 Agent 循环闭合出正反馈。见第 3.4、4.2、4.12、4.13、4.17、5.4、5.7 节；对冲：AI-02 #5, #11、AI-09 #8、AI-13 #6, #8、AI-14 #5, #7、AI-18 #1–4、AI-19 #9–10。
- **共享命运与全局一次性变更**：数据面多区部署却共用全局策略、遥测或底层云。见第 4.15、5.10–5.12 节；对冲：AI-14 #1–3、AI-20 #1, #7–9, #11–12。

![六类跨层共同放大器反复出现，每类都有对应防线](assets/21-ai-runbook-index/fig-08.svg)

双放大器共振最难处理：GLM-5.3 同时命中硬边界失配与 HTTP 200 静默暴露，METR 同时命中假信号与无硬顶放大，每条核心链路需在相邻两层各留一道独立护栏。

### 6.2 五步演练改题法与 `tools/arith.py` 预期复算

把公开案例改成季度演练题分五步：

1. **定失效层**：标出失守的传感器、控制面、执行器或护栏（如第 3.17/3.18 节同步落盘阻塞或第 5.4 节被吞掉的 `recursion_limit`）。
2. **转可注入扰动**：在灰度或隔离环境注入最小故障（如 120 s 写盘阻塞或恒返回 403 工具）。
3. **先算可证伪预期**：用 `tools/arith.py` 算出理论阈值与硬中止红线。
4. **最小范围实操记录**：按清单处置并记录检测、止血、恢复三段真实时延。
5. **差距回填清单**：将偏慢时延或漏拦路径改写成 CI 探针、告警命令或阈值修订。

![五步演练改题闭环：把公开复盘压成可证伪判据](assets/21-ai-runbook-index/fig-09.svg)

下面示范两道可在仓库根目录复跑的预期算例。第一道取自第 3.11、3.17、3.18 节（万卡意外 $`M = 3.09\text{ h} = 11,124\text{ s}`$、重启 $`R = 600\text{ s}`$，对比同步 $`\delta = 120\text{ s}`$ 与异步 $`\delta = 2\text{ s}`$）：

```bash
python3 tools/arith.py daly 120 11124 600
python3 tools/arith.py daly 2 11124 600
```

```text
tau*=1633.9 s (27.23 min), ETTR=79.92%
tau*=210.9 s (3.52 min), ETTR=92.71%
```

同步 120 s 阻塞最优间隔 27.23 分钟下 ETTR 上限锁在 79.92%；切异步压至 2 s 后跃至 92.71%（同时受 AI-07 #2 $`\tau \ge 1.25 \times T_{\text{persist,p95}}`$ 约束）。第二道取自第 5.4 节（前缀 4,000 Token、每步增 1,500 Token，对比 20 步与 50 步）：

```bash
python3 tools/arith.py agent_quad 4000 1500 20
python3 tools/arith.py agent_quad 4000 1500 50
```

```text
total_input_tokens=365,000, final_ctx=32,500, amplification=11.23x
total_input_tokens=2,037,500, final_ctx=77,500, amplification=26.29x
```

步数放宽 2.5 倍令累计输入跳升 5.58 倍并越过 AI-18 #2 的 `400,000` Token 告警线；恒报错工具未在第 20 步前终止即判门禁失败。

## 第 7 章 · Runbook：值班定界与架构评审清单

阈值为起步建议；路径与规则名为示例。

- [ ] **1. 告警规则全量绑定清单编号与首条命令**：运行 `grep -L 'AI-[0-2][0-9]' alerts/*.yaml`。判据：有输出即补上第 2 章对应命令与阈值。
- [ ] **2. 告警前 3 分钟按症状五分流**：对照图 4 判别属于调度（01–04）、训练（05–08）、推理（09–12）、网关（13–16）还是多模态/Agent/容灾（17–20）。判据：3 分钟内敲出该阶段首条定界命令，不跨层盲重启。
- [ ] **3. 先辨假满载再动手扩缩或回收**：交叉查 `GPU_UTIL`、`PIPE_TENSOR_ACTIVE`、`DRAM_ACTIVE` 与 `kv_cache_usage_perc`（AI-19 #1–4）。判据：`Util > 85%` 且 `Tensor < 5%`，或 `Power > 350 W` 且 `GR_ENGINE_ACTIVE == 0` 时，先封锁自动回收与缩容。
- [ ] **4. 止血优先断正反馈放大器**：训练先 `kubectl cordon <node>` 再重排（AI-05 #6），推理与网关重试比超 `1.10` 即锁重试并弃载（AI-09 #8、AI-14 #7），跨区抖动先停自动切换（AI-20 #11）。判据：放大器计数在一个观测窗内停止上涨后再查深因。
- [ ] **5. 上线评审过硬边界对账**：核 `GPU KV cache size >= 2 * max_model_len`（AI-09 #1）、`max_pixels`（AI-17 #1）、Agent 三元熔断（AI-18 #1）与 API 消费硬顶（AI-19 #9）。判据：任一项缺失或越界即阻塞发版。
- [ ] **6. 量化、引擎与驱动升级跑三联门禁**：`VLLM_BATCH_INVARIANT=1` 下跑 Eager 对 CUDA Graph（Top-1 < `99%` 拦）与满窗捞针（AI-15 #2–3）、冷热前缀比对（AI-11 #11）、驱动前 MPS 冒烟（AI-04 #11）。判据：任一项退化即拒进灰度。
- [ ] **7. 缓存与多租户网关审计键隔离**：按 AI-11 #10 与 AI-16 #2 确认缓存键从服务端鉴权注入租户、API 表面、模型/LoRA 路径与系统提示哈希。判据：可覆写 `cache.namespace` 或缺类型标签一律禁开共享缓存。
- [ ] **8. 训练集群每周核 MTBI、柠檬榜与落盘窗**：跑 `python3 tools/arith.py mtbi <gpus> 8 <afr>` 与 `daly <delta> <mtbi_s> <restart_s>`，核 AI-05 #11 柠檬榜与 AI-07 #2 落盘窗。判据：中断超基线 2 倍或 $`\tau < 1.25 \times T_{\text{persist,p95}}`$ 即治理。
- [ ] **9. 每月做网关计费与物理预留对账**：核网关扣费与云商账单缓存单价（AI-19 #10），核 SLA 物理预留与审批配额差额并重算订货线（AI-20 #1–2）。判据：计费差超 `3%` 查定价；审批配额不计入 N-1 备灾。
- [ ] **10. 本地化清零占位符**：迁入后跑 `grep -nE '<(node|pod|name|ns|job|ckpt_root|dump_dir)>' runbooks/*.md`。判据：`0` 命中，值班可直接粘贴。
- [ ] **11. 每季度抽一题跑五步演练**：从第 3–5 章选题，用 `tools/arith.py` 算预期，记检测、止血、恢复三段时延。判据：实测劣于预期即立项并在下季前闭环。
- [ ] **12. 新事故按卡片归档回填**：记标签、日期、影响数字、失效机制、放大器与对冲条目。判据：每起至少沉淀一条自动门禁或阈值修订。

## 延伸阅读

- 📎 [AI-22｜索引｜AI 基础设施可靠性算术速查：池化、ETTR、KV 显存与成本公式](./22-ai-arithmetic.md)：`tools/arith.py` 全部 28 条公式的推导、边界与参数评审清单。
- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：全书试点样板篇，展开 KV 池算术与 RECOMPUTE 亚稳态。
- 📎 [CTL-21｜索引｜控制面排障 Runbook 总表与控制器失效案例库](https://zyaochen.github.io/sre-control/21-control-runbook-index/)：通用控制论视角的重试放大、全局推送与互锁案例库。
- 📎 [FAC-18｜AI 设施｜GPU 机群硬件故障统计：公开训练报告中的中断来源、故障率与备机比例](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)：GPU 硬件失效率与备机比例底层统计。
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)：流式分位埋点与 Agent 长链路 Trace 规范。
- 📎 [SRE-23｜AI 时代｜AI 基础设施的可靠性：GPU 集群、训练作业、推理服务](https://zyaochen.github.io/sre-runbook/23-ai-infra-reliability/) 与 [SRE-27｜索引｜Runbook 清单总表与公开事故案例库](https://zyaochen.github.io/sre-runbook/27-runbook-index/)：系列总论导引与通用 Runbook 索引。

## 参考文献

[1] Qizhen Weng, Lingyun Yang, Yinghao Yu, et al. Beware of Fragmentation: Scheduling GPU-Sharing Workloads with Fragmentation Gradient Descent. USENIX ATC '23 (2023) [https://www.usenix.org/conference/atc23/presentation/weng](https://www.usenix.org/conference/atc23/presentation/weng)

[2] MITRE / NVIDIA CNA. CVE-2026-24197: NVIDIA Display Driver for Linux MIG Partition Management Vulnerability (2026) [https://cveawg.mitre.org/api/cve/CVE-2026-24197](https://cveawg.mitre.org/api/cve/CVE-2026-24197)

[3] Adi Gangidi, James Hongyi Zeng (Meta). RoCE networks for distributed AI training at scale. Engineering at Meta (2024) [https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)

[4] Meta Llama Team. The Llama 3 Herd of Models. arXiv:2407.21783 (2024) [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[5] Apostolos Kokolis, Michael Kuchnik, John Hoffman, et al. Revisiting Reliability in Large-Scale Machine Learning Research Clusters. arXiv:2410.21680 (2025) [https://arxiv.org/abs/2410.21680](https://arxiv.org/abs/2410.21680)

[6] Ziheng Jiang, Haibin Lin, Yinmin Zhong, et al. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. USENIX NSDI '24 (2024) [https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng](https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng)

[7] Harish Dattatraya Dixit, Sneha Pendharkar, Matt Beadon, et al. Silent Data Corruptions at Scale. arXiv:2102.11245 (2021) [https://arxiv.org/abs/2102.11245](https://arxiv.org/abs/2102.11245)

[8] Susan Zhang, Stephen Roller, Naman Goyal, et al. OPT: Open Pre-trained Transformer Language Models. arXiv:2205.01068 (2022) [https://arxiv.org/abs/2205.01068](https://arxiv.org/abs/2205.01068)

[9] Less Wright, Meet Vadakkanchery, Saurabh Mishra, et al. 6x faster Async Checkpointing in PyTorch, using Cached Plans, no GIL contention. PyTorch Blog (2025) [https://pytorch.org/blog/6x-faster-async-checkpointing/](https://pytorch.org/blog/6x-faster-async-checkpointing/)

[10] Kevin Flansburg, Michelle Chen. Cross-request KV cache exposure in the GLM-5.3 Workers AI model, and our remediation with SGLang. Cloudflare Blog (2026) [https://blog.cloudflare.com/kv-cache-exposure-remediation/](https://blog.cloudflare.com/kv-cache-exposure-remediation/)

[11] SGLang Team. SGLang security update: improving request isolation. LMSYS Org Blog (2026) [https://www.lmsys.org/blog/2026-10-26-cf-security](https://www.lmsys.org/blog/2026-10-26-cf-security)

[12] KServe Contributors. Pull Request #4970: feat: make LLMInferenceService storageInitializer optional. GitHub (2026) [https://github.com/kserve/kserve/pull/4970](https://github.com/kserve/kserve/pull/4970)

[13] Anthropic Engineering. An update on recent Claude Code quality reports (2026-04-23) [https://www.anthropic.com/engineering/april-23-postmortem](https://www.anthropic.com/engineering/april-23-postmortem)

[14] OpenAI Status. API, ChatGPT & Sora Facing Issues — December 11, 2024 Outage Post-mortem (2024) [https://status.openai.com/incidents/ctrsv3lwd797](https://status.openai.com/incidents/ctrsv3lwd797)

[15] Anthropic Engineering. A postmortem of three recent issues (2025) [https://www.anthropic.com/research/a-postmortem-of-three-recent-issues](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)

[16] Jonas Kübler, Eldar Kurtić, Lucas Wilkinson, et al. The State of FP8 KV-Cache and Attention Quantization in vLLM. vLLM Blog (2026) [https://vllm.ai/blog/2026-04-22-fp8-kvcache](https://vllm.ai/blog/2026-04-22-fp8-kvcache)

[17] vLLM Security Team. GHSA-ph3r-5jfg-f84f (CVE-2026-105753): Mirrored multimodal IPC caches desync after a rejected request. GitHub Security Advisories (2026) [https://github.com/vllm-project/vllm/security/advisories/GHSA-ph3r-5jfg-f84f](https://github.com/vllm-project/vllm/security/advisories/GHSA-ph3r-5jfg-f84f)

[18] METR. Update on Security at METR (2026) [https://metr.org/blog/2026-08-31-security-update/](https://metr.org/blog/2026-08-31-security-update/)

[19] Amazon Web Services. Summary of the Amazon DynamoDB Service Disruption in the Northern Virginia (US-EAST-1) Region. AWS Post-Event Summaries (2025) [https://aws.amazon.com/message/101925/](https://aws.amazon.com/message/101925/)

[20] Google Cloud. Incident Report: Multiple GCP products are experiencing Service issues (2025-06-12 Service Control Outage). Google Cloud Service Health (2025) [https://status.cloud.google.com/incidents/ow5i3PPK96RduMcb1SsW](https://status.cloud.google.com/incidents/ow5i3PPK96RduMcb1SsW)

[21] Jeremy Hartman, CJ Desai. Cloudflare service outage June 12, 2025. Cloudflare Blog (2025) [https://blog.cloudflare.com/cloudflare-service-outage-june-12-2025/](https://blog.cloudflare.com/cloudflare-service-outage-june-12-2025/)

[22] Kueue Contributors. Issue #16666: Infinite preemption/admission loop with fair-share and hierarchical cohorts. GitHub (2026) [https://github.com/kubernetes-sigs/kueue/issues/16666](https://github.com/kubernetes-sigs/kueue/issues/16666)

[23] vLLM Contributors. Issue #25538: [Bug]: performance regression caused by frequently preempting and resuming a request. GitHub (2025) [https://github.com/vllm-project/vllm/issues/25538](https://github.com/vllm-project/vllm/issues/25538)

[24] LiteLLM Contributors. Issue #49313: Exact-match cache is shared across virtual keys and teams. GitHub (2026) [https://github.com/BerriAI/litellm/issues/49313](https://github.com/BerriAI/litellm/issues/49313)

[25] LangGraph Contributors. Issue #9416: `Pregel.with_config` silently ignores `recursion_limit` when it equals `LANGGRAPH_DEFAULT_RECURSION_LIMIT`. GitHub (2026) [https://github.com/langchain-ai/langgraph/issues/9416](https://github.com/langchain-ai/langgraph/issues/9416)

---

上一篇：[AI-20｜Agent 与 AI 经济性｜GPU 机群容量规划与多区域容灾：交付周期、配额枯竭、跨区流量切换与架构演进](./20-gpu-fleet-capacity-planning.md) · [目录](./README.md) · 下一篇：[AI-22｜索引｜AI 基础设施可靠性算术速查：池化、ETTR、KV 显存与成本公式](./22-ai-arithmetic.md)
