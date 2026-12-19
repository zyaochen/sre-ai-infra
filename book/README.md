# AI-00｜索引｜SRE-AI Infra：地图、篇目与阅读路径

> 🎯 **这本书解决什么问题**：AI 生产系统的故障很少出在模型权重本身，而多出在把稀缺异构算力、强同步集合通信、线性增长的 KV Cache 显存状态与不确定长度的生成输出拼成在线平台时的跨层耦合。集群 GPU 分配率超过 90% 却拼不出一台整机 8 卡作业；万卡同步训练里一颗静默降频或发生 SDC 的慢卡拖垮全群 Goodput；在线推理的 GPU 算力利用率不到 25%，ITL 却停在几十毫秒下不去，一波 30 秒突发退去后引擎被 RECOMPUTE 抢占和重试锁死在谷底；接口返回 HTTP 200 且延迟更低，模型却因 FP8 累加漂移或状态机失步开始吐乱码；多步 Agent 循环叠加二次 Token 膨胀与失灵的步数保护机制把预算瞬间压垮。这本书把 GPU 池化调度、大规模训练、在线推理、模型网关与 Agent/FinOps 放进同一套可复算的 SRE 工程语言，每篇讲清机制、算术、公开案例与值班 Runbook。
>
> 使用方式：想系统建立 AI 基础设施运维框架，按 AI-01 至 AI-20 顺序读，再读 AI-23（投机解码）、AI-28（MoE EP）、AI-29（RL 后训练与在线 Rollout）与 AI-24 至 AI-27（运维与治理）；带着线上异常来的，按下方阅读路径表跳读，或直接翻 AI-21 的清单总表与案例库、AI-22 的 28 条公式速查与 27 份章节仿真脚本。文中公开资料核对于 2026 年 12 月。

## 一句话主张

GPU 算力池化、万卡同步训练、自回归在线推理、多模型网关与多步 Agent，表面分属不同组件，背后受制于同四类物理与统计约束：离散整机与通信域拓扑制造的算力碎片、输出长度未知与 KV 显存线性增长引发的二次方容量放大、高同步度与浮点/状态机脆弱性带来的静默正确性风险，以及高单价与长交付期叠加峰谷比决定的单位 Token 经济性。全书用四个维度审视每一层平台设计：算力与拓扑、时延与显存、正确性与韧性、效能与经济性。

![从算力池化到 Agent 运行时，AI 平台故障多坏在跨层耦合而非权重](assets/00-overview/fig-01.svg)

图里从下往上是全书七个阶段，按篇号排列：算力池化与调度 01–04、大规模训练运维 05–08、在线推理集群 09–12 加 23、模型网关与治理 13–16、Agent 与 AI 经济性 17–20、运维与治理 24–27 各 4 篇；索引 21–22 共 2 篇，收录对应清单、案例库与公式。

| 维度 | 回答的问题 | 典型量与工具 | 首次重点展开 |
|---|---|---|---|
| 算力与拓扑 | GPU 算力怎样切分、装箱、对齐拓扑并维持有效作业占比 | 分配率、碎片率 $`F_8`$、MFU、ETTR、MIG / MPS / Kueue / Volcano | AI-01、AI-02、AI-03、AI-04 |
| 时延与显存 | 请求怎样在计算与显存带宽边界下排队、批处理、分离与复用状态 | TTFT、TPOT / ITL、KV Cache 占用、HBM 带宽、Prefix Hit Rate、vLLM / SGLang | AI-09、AI-10、AI-11、AI-12 |
| 正确性与韧性 | 硬件静默错误、通信挂起、量化漂移、状态机失步与 Agent 循环怎样拦截与隔离 | SDC、Xid、NCCL Flight Recorder、Goodput、评测校验、预算熔断 | AI-05、AI-06、AI-07、AI-15、AI-18 |
| 效能与经济性 | 每单位训练步或每百万有效 Token 消耗多少 GPU 秒、电力、配额与现金 | `$/1M tokens`、`tokens/s/GPU`、Goodput/$、Spot 盈亏点、四层容灾冗余 | AI-13、AI-19、AI-20 |

## 篇目

全书 29 篇（27 篇正文：AI-01–AI-20、AI-23 投机解码、AI-24–AI-27 运维治理、AI-28 MoE 专家并行与 AI-29 RL 后训练在线 Rollout，分六个正文阶段，外加 AI-21、AI-22 两篇索引卷与本篇总览 AI-00），合计约 116 万字符、261 张配图（正文与索引 259 张加本篇 2 张）。Runbook 方面，27 篇正文共 324 项检查，索引卷 24 项，全书 348 项。AI-21 按阶段、维度和使用时机重排清单与案例库；AI-22 汇总五组 28 条可复算公式，配套 `tools/arith.py` 与全书 27 篇 `calc/NN.py` 只依赖 Python 标准库，均可逐条复算。

| # | 阶段 | 篇目 | 图 | 字符 |
|---|---|---|---|---|
| 01 | 算力池化与调度 | [GPU 算力池化、虚拟化与碎片算术：MIG、MPS、时间片与整卡装箱](./01-gpu-pooling-fragmentation.md) | 9 | 3.8 万 |
| 02 | 算力池化与调度 | [Gang Scheduling 与多租户配额：Kueue、Volcano、抢占公平性与死锁规避](./02-gang-scheduling-quotas.md) | 9 | 3.8 万 |
| 03 | 算力池化与调度 | [拓扑感知调度与异构集群：NVLink 域、Rail 对齐与多代 GPU 混跑](./03-topology-aware-placement.md) | 9 | 3.9 万 |
| 04 | 算力池化与调度 | [潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md) | 9 | 3.8 万 |
| 05 | 大规模训练运维 | [大规模分布式训练容错：NCCL 挂起、弹性重配置、健康预检与坏卡自动隔离](./05-distributed-training-fault-tolerance.md) | 9 | 3.9 万 |
| 06 | 大规模训练运维 | [掉队节点、降频与静默数据损坏：木桶效应放大、SDC 检出与在线巡检](./06-stragglers-silent-corruption.md) | 9 | 4.7 万 |
| 07 | 大规模训练运维 | [检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化](./07-checkpoint-orchestration-ettr.md) | 9 | 4.2 万 |
| 08 | 大规模训练运维 | [训练数据供给与后训练编排：DataLoader 饥饿、RLHF/RLVR 异步生成-训练耦合与长尾步](./08-training-data-pipeline-posttrain.md) | 9 | 3.9 万 |
| 09 | 在线推理集群 | [推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md) | 9 | 3.7 万 |
| 10 | 在线推理集群 | [Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md) | 9 | 3.8 万 |
| 11 | 在线推理集群 | [KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md) | 9 | 3.7 万 |
| 12 | 在线推理集群 | [大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩](./12-model-weight-distribution-scaling.md) | 9 | 3.7 万 |
| 13 | 模型网关与治理 | [AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md) | 9 | 3.9 万 |
| 14 | 模型网关与治理 | [多模型网关、动态路由与降级保护机制：多供应商容灾、上下文溢写与重试风暴防线](./14-model-gateway-routing-fallback.md) | 9 | 3.9 万 |
| 15 | 模型网关与治理 | [量化、推理引擎升级与线上质量漂移：FP8/INT4 数值退化、非确定性复现与发布评测校验](./15-quantization-drift-eval-gates.md) | 9 | 3.8 万 |
| 16 | 模型网关与治理 | [语义缓存、结构化输出与长上下文保护机制：命中率与误召回权衡、文法约束开销与 OOM 拦截](./16-semantic-cache-structured-output.md) | 9 | 4.0 万 |
| 17 | Agent 与 AI 经济性 | [多模态与扩散模型推理运维：视觉编码器、视频/图像长任务队列与异构流水线背压](./17-multimodal-serving-pipelines.md) | 9 | 4.0 万 |
| 18 | Agent 与 AI 经济性 | [Agent 运行时可靠性与防失控：工具调用循环、步数/成本熔断、状态持久化与沙箱池化](./18-agent-runtime-reliability.md) | 9 | 3.9 万 |
| 19 | Agent 与 AI 经济性 | [AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md) | 9 | 4.5 万 |
| 20 | Agent 与 AI 经济性 | [GPU 机群容量规划与多区域容灾：交付周期、配额枯竭、跨区流量切换与架构演进](./20-gpu-fleet-capacity-planning.md) | 9 | 3.8 万 |
| 23 | 在线推理集群 | [投机解码线上化：草稿模型与 MTP/EAGLE 路线、接受率量化与发布校验](./23-speculative-decoding-sre.md) | 9 | 4.1 万 |
| 24 | 运维与治理 | [推理训练统一观测与口径校准：DCGM/Prometheus/Grafana 与 vLLM/SGLang 指标对齐](./24-llm-infra-observability.md) | 9 | 4.4 万 |
| 25 | 运维与治理 | [GPU 线上值班运行手册：故障定界、节点切换与上线准入红线](./25-llm-infra-runbook.md) | 9 | 4.2 万 |
| 26 | 运维与治理 | [八起经典推理运维事故回放：从现场定界、弯路复盘到架构修复](./26-llm-infra-classic-cases.md) | 9 | 4.1 万 |
| 27 | 运维与治理 | [默认配置陷阱与故障现场保护：MIG/MPS、Kueue 队列、RDMA 退化与遥测错配](./27-llm-infra-defaults-pitfalls.md) | 9 | 4.3 万 |
| 28 | 在线推理集群 | [MoE 大规模专家并行（EP）：路由倾斜、All-to-All 尾延迟与动态冗余副本](./28-moe-ep-routing-all2all.md) | 8 | 3.8 万 |
| 29 | 大规模训练运维 | [RL 后训练与在线 Rollout 稳定性：长尾气泡、训推切换与权重热同步](./29-rl-posttrain-rollout-sre.md) | 8 | 3.8 万 |
| 21 | 索引 | [AI 基础设施 Runbook 总表与公开事故案例库](./21-ai-runbook-index.md) | 9 | 4.3 万 |
| 22 | 索引 | [AI 基础设施可靠性算术速查：池化、ETTR、KV 显存与成本公式](./22-ai-arithmetic.md) | 9 | 4.4 万 |

## 阅读路径

![按 AI 平台的线上怪现象定位维度，再翻对应篇目](assets/00-overview/fig-02.svg)

先判断故障是空卡排不上、显存与吐字卡死、训练挂起或输出悄悄变坏，还是单 Token 成本与多区容灾撑不住，再按下表直接翻到对应篇目。

| 你手上的问题 | 先读 | 再读 |
|---|---|---|
| 集群分配率 90% 却拼不出一台整机 8 卡作业，或者 MIG/MPS 切分后显存带宽白白浪费、单进程崩溃连带受波及整卡 | AI-01 | AI-02、AI-22 第 1 章 |
| 多节点训练作业互锁死锁占卡不干活，或者多租户借还额度高频抢占把有效算力压垮硬隔离 | AI-02 | AI-01、AI-04 |
| 同样拿到 16 张卡，换了一组节点步时就慢两三倍，或者两代 GPU 混跑把新卡拖成旧卡速度 | AI-03 | AI-06 |
| 夜间推理 GPU 大片空转想借给离线训练，或者 Spot 回收把训练进度反复归零 | AI-04 | AI-07、AI-19 |
| 万卡同步训练频繁 NCCL 挂起、同一台间歇性坏节点反复重入队列拖垮全群 | AI-05 | AI-07、AI-06 |
| 集群没有显式报错却步时拉长 25%，或者 Loss 突然发散怀疑 GPU 静默损坏（SDC） | AI-06 | AI-05、AI-07 |
| 检查点落盘慢、重启时千节点并发拉权重把存储打死，ETTR 卡在 75% 上不去 | AI-07 | AI-05、AI-22 第 2 章 |
| 昂贵 GPU 空等 DataLoader，或者 RLHF/RLVR 后训练因为少数超长 Rollout 轨迹整群空转 | AI-08 | AI-09、AI-18 |
| 推理 GPU 算力利用率不到 25% 却吐字卡顿，或者一波短突发退去后 RECOMPUTE 抢占把 Goodput 锁死 | AI-09 | AI-10、AI-12 |
| 长提示 TTFT 和流畅 ITL 互相打架，想评估 Prefill/Decode 分离配比与 RDMA 传输开销 | AI-10 | AI-09、AI-11 |
| 系统提示与多轮对话重复度极高，轮询路由却把 Prefix Cache 命中率打碎，或者热前缀把单副本打爆 | AI-11 | AI-09、AI-16 |
| 70B 模型一次扩容耗时 5–15 分钟，按 CPU 或算力利用率挂的 HPA 总是扩晚或误缩容 | AI-12 | AI-09、AI-20 |
| 按 RPM 限流放进来几个 100K 长提示瞬间打垮集群，或者不知如何为流式响应定义 Error Budget | AI-13 | AI-14、AI-16 |
| 主模型供应商全线中断、SSE 流吐出一半断连，或者长 Prefill 超时重试把自建池打进死锁 | AI-14 | AI-13、AI-20 |
| 切 FP8/INT4 量化或升级推理引擎后 HTTP 200 且更快，线上长尾 JSON/代码/大海捞针质量却悄悄塌缩 | AI-15 | AI-16、AI-22 第 4 章 |
| 语义缓存误召回答非所问、JSON Schema 编译把容器 CPU 饿死，或者 1% 128K 长文堵死 99% 短请求 | AI-16 | AI-09、AI-11 |
| 高清图片/视频展开成数千视觉 Token 压垮预填充，或者文生图/文生视频长任务把同步 HTTP 拖成僵尸算力 | AI-17 | AI-09、AI-12 |
| 多步 Agent 陷入死循环把上下文推成二次方 Token 爆炸，或者沙箱池冷启动与僵尸内核耗尽主机 | AI-18 | AI-13、AI-19 |
| `nvidia-smi` 显示 95% 利用率账单却居高不下，要算清 `$/1M Goodput tokens` 与自建/API 混合溢出拐点 | AI-19 | AI-04、AI-20 |
| 单区域 GPU 配额告急或整区失联时根本扩不出新卡，要设计薄热备 + 降档 + API 溢出的四层容灾 | AI-20 | AI-14、AI-19 |
| 开启 EAGLE / MTP 投机解码在高并发下吞吐反而倒挂，或前缀缓存导致接受长度持续滑落 | AI-23 | AI-09、AI-11 |
| DCGM Profiling 静默归零、`GPU-Util` 满载实为空转，或 vLLM / SGLang 延迟口径与链路对不上 | AI-24 | AI-06、AI-19 |
| 深夜 GPU 集群告警齐发，要在首分钟定界并决策留现场还是驱逐、重启还是换机 | AI-25 | AI-05、AI-27 |
| 想用八起典型推理事故（KV 悬崖、前缀塌缩、ReDoS、Bigbang 路由等）对照排障并做季度红蓝演练 | AI-26 | AI-09、AI-21 |
| MIG/MPS、Kueue 借还、RDMA 退化与 DCGM 抓取等「合法默认」叠加引爆雪崩，需 90 秒存证与准入拦截 | AI-27 | AI-01、AI-02、AI-25 |
| MoE 大规模 EP 集群出现热专家过载、All-to-All 尾延迟陡增、EPLB 重排震荡或单卡拖垮全组 | AI-28 | AI-10、AI-06 |
| RL / GRPO 后训练因为少数 32K 长思维链造成整群 Rollout 空转、权重同步卡顿或代码沙箱超时雪崩 | AI-29 | AI-08、AI-04 |
| 值班定界要找第一条命令，或者做容量与参数评审要一键复算 | AI-21、AI-22 | 对应正文末章与 `calc/NN.py` |

## 与系列其他书的分工

本书专注 GPU 算力层以上的 AI 生产平台 SRE：池化调度、训练控制面、在线推理引擎与集群、模型网关、多模态/Agent 运行时与 AI 单位经济学。下表是正文中外链交给兄弟书展开的部分。

| 主题 | 在这里 | 在别处 |
|---|---|---|
| AI 基础设施可靠性与 AIOps/Agent 运维总论、通用 SLO 与容灾概念 | 引用 RB-02、RB-11–13、RB-23、RB-24 的结论，展开为 AI 平台专著 | [SRE-RunBook](https://zyaochen.github.io/sre-runbook/) |
| 高密 GPU 机柜供电与电网振荡、GPU/HBM/光模块物理失效率与 RMA、机房电力供应链与 PUE | AI-05、AI-06、AI-19、AI-20 只引用失效率、供电周期与能效口径，推导作业容错、单位成本与多区规划 | [SRE-Facility](https://zyaochen.github.io/sre-facility/) FAC-17、FAC-18、FAC-19、FAC-20 |
| 集合通信流量特征、RoCEv2/InfiniBand PFC/ECN 拥塞控制与 GPU Fabric 网络运维 | AI-03、AI-05、AI-10 只讲调度器拓扑感知、NCCL 故障编排与 PD 分离传输超时 | [SRE-Network](https://zyaochen.github.io/sre-network/) NET-18、NET-19、NET-20 |
| 单节点 HGX/NVL72 PCIe/NVLink/NUMA 拓扑、并行文件系统检查点 I/O 栈与单机驱动/容器基础设施 | AI-01、AI-07、AI-09 聚焦多节点编排、Young-Daly 周期与集群级显存动力学 | [SRE-System](https://zyaochen.github.io/sre-system/) SYS-18、SYS-19、SYS-20 |
| 对象存储 EC、Lakehouse 训练数据湖存储格式与向量数据库 HNSW/IVF 引擎 | AI-08、AI-11、AI-16 聚焦运行时 DataLoader 供给、前缀卸载盈亏与语义缓存误召回保护机制 | [SRE-Data](https://zyaochen.github.io/sre-data/) DATA-18、DATA-19、DATA-20 |
| GPU 机密计算、模型权重供应链安全与 Agent 提示注入/沙箱安全边界 | AI-18 聚焦 Agent 步数/Token 预算熔断、状态持久化与沙箱池可用性 | [SRE-Security](https://zyaochen.github.io/sre-security/) SEC-18、SEC-19、SEC-20 |
| DCGM/RDMA 遥测采集管线与 OpenTelemetry GenAI 链路规范 | AI-06、AI-13、AI-15、AI-19 聚焦基于信号建立慢卡归因、流式 SLO 与 FinOps 决策 | [SRE-Observability](https://zyaochen.github.io/sre-observability/) OBS-18、OBS-19 |
| 通用排队论、亚稳态控制论模型、通用 HPA、金丝雀序贯统计、GPU 功率热限频完整链路与步级作业控制 | AI-05–09、AI-12、AI-15 引用通用控制结论并展开 AI 平台工程 | [SRE-Control](https://zyaochen.github.io/sre-control/) CTL-02、CTL-03、CTL-09、CTL-15、CTL-18、CTL-19 |
| 通用语言运行时（JVM/Go/Python/Node.js）与通用 IaC/CI/CD/GitOps/多集群平台 | 本书专注 GPU 异构算力与 AI 训练/推理/Agent 运行时 | [SRE-Runtime](https://zyaochen.github.io/sre-runtime/)、[SRE-Platform](https://zyaochen.github.io/sre-platform/) |
| 全球边缘接入与多 CDN 编排、多级缓存护源、边缘计算与移动端弱网/离线韧性 | 本书聚焦中心 GPU 集群与大模型训练推理平台，机房墙外全球边缘与客户端韧性外链 | [SRE-Edge](https://zyaochen.github.io/sre-edge/) |
| Transformer 算法原理与 GPU 微架构教学 | 本书不重复注意力推导或 CUDA 编程，只写生产运维与容量成本决策 | [Zero to LLM](https://zyaochen.github.io/zero-to-llm/)、[Zero to GPU](https://zyaochen.github.io/zero-to-gpu/) |
| 分布式算法演进史、22 起跨层大停机逐分钟解剖、50 道开放架构推演题与 TLA+/DES 形式化仿真 | 本书聚焦一线值班排障、定量算术与 Runbook，协议理论、跨层全栈事故、评审推演与形式化仿真外链五卷编外体系 | [分布式算法演进录](https://zyaochen.github.io/distributed-algorithms/)、[世界级生产事故解剖录](https://zyaochen.github.io/outage-anatomy/)、[SRE 架构评审与故障推演](https://zyaochen.github.io/sre-review-drills/)、[可靠性形式化验证与故障仿真](https://zyaochen.github.io/reliability-verification/)、[生产故障现场取证与排障实录](https://zyaochen.github.io/sre-debugging-labs/) |

## 限制

- 事实与数字只取公开资料：顶会论文（OSDI、SOSP、NSDI、ATC、ISCA、EuroSys、FAST、MLSys、NeurIPS、SC 等）、开源推理与调度项目文档及 GitHub 一手 Issue/PR（vLLM、SGLang、Kueue、Volcano、PyTorch、NVIDIA Dynamo、LMCache、LiteLLM、LangGraph 等）、硬件官方规格书，以及公开事故复盘。正文每个事实附内联引用，可逐条点开核对。
- 案例小节标题严格按五类标签区分信息源：`【公开事故】`（运营方一手复盘或运营方故障实证论文）、`【公开事故·媒体报道】`（媒体或监管公开文件）、`【厂商公告】`（厂商安全公告或官方工程实践）、`【公开事件·审计报告】`（独立测试或开源社区缺陷调查）、`【示意】`（按机制构造的推演，不出现具名组织）。
- 算例是理论模型加示意参数，正文写明了口径、前提与失效边界，均可通过 `calc/NN.py` 与 `tools/arith.py` 复算；它们不替代真实硬件与真实流量压测。
- 云 GPU 小时定价、托管 API 定价、开源推理引擎默认参数及指标名随版本迭代变化，文中公开资料与定价均核对于 2026 年 12 月。驱逐、降载、切流、改 TP 与量化升级等写操作，上线前先经测试环境与评测校验演练。

---

[目录](./README.md) · 下一篇：[AI-01｜算力池化与调度｜GPU 算力池化、虚拟化与碎片算术：MIG、MPS、时间片与整卡装箱](./01-gpu-pooling-fragmentation.md)
