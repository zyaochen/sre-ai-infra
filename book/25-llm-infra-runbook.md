# AI-25｜运维与治理｜GPU 线上值班运行手册：故障定界、节点切换与上线准入红线

> **一句话**：GPU 集群值班止血靠上线前把决策拆成「准入闸门、症状分流、二分止血保护」三段预授权机制——用 `kubectl`、DCGM Exporter 与 vLLM `/metrics` 的首查三联在 75 秒内把八类症状硬切至唯一故障域，把单步观测噪声 $`\varepsilon`$ 从 `0.25` 压到 `0.05`（校正最大排障深度从 57 步缩至 15 步），再用可复算的二分门限、被害者评分 $`J_{\text{victim}}`$ 与热备/Sleep L1 切换把止血 P50 从 19.74 分钟压到 3.35 分钟，同时在上线闸门覆写十条默认配置静默放大器。
>
> 🎯 **这篇文档解决什么问题**：AI 平台值班常被四类失误拖入长尾中断。第一，节点顶着 Xid 154 恢复挂起态、实配不足的 KV 池或降速 NVLink 直接承载线上流量；第二，告警触发后盲查 `nvidia-smi` 与散乱日志，单步噪声 $`\varepsilon = 0.25`$ 把 16 类常见根因的校正定界深度推至 57 步，无手册盲查的止血 P95 达 34.77 分钟（消耗月度 99.9% 预算的 80.5%），叠加默认 1 秒 `livenessProbe` 误杀更把 P95 放大到 70.62 分钟（163.5% 月预算）；第三，面对「留现场还是立刻驱逐」「KV 抢占重算还是换出」「原地重启还是换机」「先牺牲谁保 P0」等高频二选一缺少量化门限，或热改 MIG/TP 造成连坐，或用默认 30 秒排空截断 31.16% 流式长响应；第四，Kueue 30 分钟超时、DCGM 30 秒采集（8 秒脉冲漏检 73.3%）、HTTP 200 误当质量 SLI、vLLM 旧版 4 GiB 换出空间与 PyTorch 480 秒 NCCL 心跳超时（及 600 秒集合通信超时）在稳态潜伏，遇突发立刻放大为整池雪崩。
>
> 使用方式：第 1 章建三段预授权机制、四类二分门限、故障节点切换与响应分布；第 2 章给八类症状首查三联决策树与噪声最大深度校正；第 3 章给六项手动变更的风险评分与操作红线；第 4 章拆十条误解默认配置；第 5 章复盘两起公开事故、一组厂商公告与 128 卡推演；第 6 章为 12 项可执行 Runbook。公开资料核对于 2026 年 12 月，算例由 `python3 calc/25.py` 复算。

## 导读 · 先给结论

- **三段预授权机制把止血 P50 从 19.74 分钟压到 3.35 分钟，月预算消耗从 80.5% 降到 10.6%**：`calc/25.py` 20,000 次蒙特卡洛模拟显示，无手册盲查 P50 为 1,184.6 s（19.74 min），P95 达 2,086.5 s（34.77 min，占月度 99.9% 预算 43.2 分钟的 80.5%）；落入探针自杀或控制面放大后 P50 飙至 34.13 min、P95 达 70.62 min（163.5% 月预算）。执行三段预授权手册（DCGM 10 s、`for: 30s`、首查三联与预授权止血）后，P50 降至 200.9 s（3.35 min），P95 锁在 275.7 s（4.59 min，占月预算 10.6%）。
- **四类核心二选一均由盈亏门限定界**：32 卡 H100 池上，留机取证上限 $`T_{\text{hold}}^*`$ 随爆炸半径骤降——已摘流单副本（1/16 池）可留 39.88 min，1/4 池缩至 9.97 min，同步训练整群停滞仅剩 2.49 min（149.5 s）；Llama 3.1 70B（4×H100 TP=4）KV 抢占选 `RECOMPUTE` 还是 `SWAP` 的拐点为 BF16 $`S^* = 10,220`$ tokens、FP8 $`S^* = 9,552`$ tokens；原地重启 vs 立即换机门限 $`p_{\text{hw}}^* = 1 - T_{\text{restart}} / T_{\text{evict}}`$，面对 240 s 冷启为 81.2%，而具备 33.9 s Sleep L1 或 15.0 s 热备时 $`p_{\text{hw}}^* = 0.0\%`$，永远先切流再诊断旧卡。
- **被害者按 $`J_{\text{victim}}`$ 排序，Sleep L1 与热备比冷启快 4.8 至 14.6 倍**：离线批处理（24.40）与 P2 短文本（28.71）优先牺牲，P1 32K Agent（76.45）与 P0 主力（89.55）受硬保护。70B FP8 冷启需 162.6 s（BF16 219.6 s），Sleep L2 48.2 s（3.37×），Sleep L1 33.9 s（4.79× / BF16 6.41×），薄热备切流 15.0 s（10.84× / 14.64×）。`terminationGracePeriodSeconds` 从 30 s 提至 120 s，混合 SSE 截断率从 31.16% 降至 3.55%，300 s 时降至 0.13%。
- **首查三联把单步噪声压至 `0.05`，校正排障深度缩减逾七成**：16 类根因熵 $`H(P) = 3.739\text{ bits}`$、无噪深度 $`D_0 = 4`$。单步误差 $`\varepsilon = 0.25`$ 时容量跌至 `0.189 bits`，误诊率 $`\delta \le 0.01`$ 的校正最大深度 $`D_{\max}^{\text{corr}}`$ 飙至 57 步（P95 为 49 步）；首查三联将 $`\varepsilon`$ 压至 `0.05` 后，$`D_{\max}^{\text{corr}}`$ 降至 15 步（-73.7%），贝叶斯均值 6.06 步、准确率 99.63%。
- **六项手动变更划清禁热改红线，十条默认配置上线强制覆写**：PP/TP（9/10）与 MIG（8/10）禁热改；MPS（7/10）须重启守护且无单进程错误隔离；PD 重配（7/10）核对 NIXL/UCX 与 30 s 租约；KV Sleep（5/10）须鉴权隔离；仅 MTP 降档（3/10）可热操作。十大默认配置在第一权闸门硬阻断覆写。

本篇承接统一观测（[AI-24](./24-llm-infra-observability.md)），把调度（[AI-01](./01-gpu-pooling-fragmentation.md)、[AI-02](./02-gang-scheduling-quotas.md)、[AI-03](./03-topology-aware-placement.md)）、训练（[AI-05](./05-distributed-training-fault-tolerance.md)、[AI-06](./06-stragglers-silent-corruption.md)）、推理（[AI-09](./09-inference-queueing-kv-memory.md)、[AI-10](./10-prefill-decode-disaggregation.md)、[AI-12](./12-model-weight-distribution-scaling.md)、[AI-23](./23-speculative-decoding-sre.md)）及网关治理（[AI-13](./13-llm-slo-token-rate-limiting.md)、[AI-14](./14-model-gateway-routing-fallback.md)、[AI-15](./15-quantization-drift-eval-gates.md)）收束为值班执行手册。

![GPU 线上值班靠三段预授权、八类首查与二分止血闭环](assets/25-llm-infra-runbook/fig-01.svg)

| 章节 | 解决的值班问题 | 核心模型与工具 | 算例与图示 |
|---|---|---|---|
| 第 1 章 · 三段预授权机制 | 拦带病节点、定响应顺序、判二选一与故障节点切换 | 三段预授权、四类门限、$`J_{\text{victim}}`$、五档切换、响应分布 | `calc/25.py` §1–§4；图 2、6、9 |
| 第 2 章 · 八类症状决策树 | 8 类症状首条敲什么，高噪指标为何拉长排障 | 首查三联（`kubectl`/DCGM/`/metrics`）、Burnashev 深度校正 | `calc/25.py` §5；图 3、4 |
| 第 3 章 · 六项手动变更 | MIG/MPS/TP/MTP/KV/PD 热改红线与排空边界 | 五维风险评分（1–10 分）、Swap/Recompute 拐点 | `calc/25.py` §3b；图 5、7 |
| 第 4 章 · 十大误解默认配置 | 平时全绿、出事放大成整池事故的默认值 | Kueue/DCGM/K8s/vLLM/PyTorch 十大覆写表 | `calc/25.py` §1/3b/4；图 8 |
| 第 5 章 · 公开案例与推演 | 质量漂移、控制面雪崩与厂商恢复规范教训 | Anthropic、OpenAI 12-11、Xid 154/vLLM、128 卡推演 | 公开复盘与 `calc/25.py` |
| 第 6 章 · 12 项 Runbook | 上线、定界、变更与切换排空的可复制检查单 | 12 条带 PromQL、`kubectl`、`nvidia-smi` 与红线 | 全篇收口 |

## 第 1 章 · 三段预授权机制：准入闸门、症状分流与二分止血保护

GPU 事故常在 5 分钟内演变成半小时中断，根因是顺序反了：上线前没把坏卡、虚配 KV 与危险默认值挡在门外，事发后又把本该 35 秒落锤的止血动作拖进跨团队会商。三段预授权机制将运维控制面拆成三个不可颠倒的执行阶段：第一权「准入闸门」管准入与冻结，第二权「症状分流」管 75 秒首查三联定界，第三权「二分止血保护」管止血门限与故障节点切换。

![上线与应急按准入闸门、分层分流、二分保护依次执行](assets/25-llm-infra-runbook/fig-02.svg)

### 1.1 第一权：准入闸门——零带病上线与应急变更冻结

宿主机只要驱动可初始化、`/health` 返回 200，就可能顶着挂起恢复动作、降级 NVLink 或缩水 KV 池承接请求。任何新上架/返场节点与镜像变更必须通过三道硬校验，未过即打 `nvidia.com/gpu-quarantine=true:NoSchedule` 污点：

1. **硬件健康与 Xid 154 清零**：NVIDIA Xid 目录定义 Xid 154（`GPU_RECOVERY_ACTION_CHANGED`）为伴随其他 Xid 爆发的派生恢复动作汇总（如 `Xid 154 GPU recovery action changed from 0x0 (none) to 0x2 (node Reboot Required)`，覆盖 `none`/`GPU Reset Required`/`node Reboot Required`/`Drain P2P`/`Drain and Reset`）[[1]](https://docs.nvidia.com/deploy/xid-errors/)。同次爆发若现 Xid 154，其动作覆盖单条旧 Xid 规则，且须以 `nvidia-smi -q` 与被动检查 `gpu_xid_154` 持续核验[[22]](https://docs.nvidia.com/health-validation/)；叠加物理红线：未纠正 DBE 为 0、`DCGM_FI_DEV_ROW_REMAP_FAILED == 0`、NVLink 全 `Active`、PCIe 未降级（[AI-24](./24-llm-infra-observability.md)）。
2. **实配 KV 容量对账**：核验引擎启动日志 `Available KV cache memory` 与物理 Token 槽位，确保在目标 `max_model_len` 与峰值并发下留出 ≥ 20% 余量，阻断因残余进程或 CUDA Graph 膨胀导致的虚配上线（[AI-09](./09-inference-queueing-kv-memory.md)）。
3. **拓扑对齐与变更冻结**：多卡 TP=4/8 与分布式训练须位于同一 NVLink 域与 IB Rail（[AI-03](./03-topology-aware-placement.md)）。P0/P1 告警拉响后同步触发变更冻结——暂停权重滚发、Kueue 配额调整、DaemonSet 升级与无预热盲目扩容（对象存储冷启需 162.6–219.6 s，急性期盲扩只会抢占存储带宽拖慢存量恢复）。

### 1.2 第二权：症状分流——75 秒首查三联硬切故障域

执行任何重启或改参前，必须在 75 秒内跑完首查三联（`kubectl` + DCGM PromQL + 引擎 `/metrics`），先把异常硬切到三个互斥大域之一：

- **可用性与基础设施域**：Xid 48/79/95/154 掉卡、Pod OOMKilled/`CrashLoopBackOff`、探针自杀循环、RDMA/NIXL 断连与控制面拥塞。
- **队列、显存与配额域**：算力低而排队高、HBM 带宽饱和、KV 破 85% 拐点触发抢占活锁、热/功限频、网关 429 双桶限流或配额打满。
- **正确性与分布漂移域**：HTTP 200 且硬件、队列全绿，但吐异语/乱码、JSON 失步、量化掉点、Prefix 命中塌缩或投机接受率 $`\alpha`$ 跌穿盈亏线。

完成大域切分再进第 2 章八条分支；若信号矛盾（功耗 > 350 W 而 DCGM Profiling 恒 0），直接触发遥测守卫并锁死自动回收（[AI-24](./24-llm-infra-observability.md)）。

### 1.3 第三权：二分止血保护与故障节点切换——四类盈亏门限与切换算术

锁死故障域后，值班面对四个高频「二选一」对等保护节点。第三权将其固化为可复算的预授权门限，越线即落锤。

#### 门限一：保留故障现场取证 vs 立即 Cordon/Drain

设集群算力单价 $`c_{\text{gpu}}`$（USD/min）、全池中断 SLA 罚损 $`c_{\text{sla}}`$（USD/min）、当前爆炸半径占比 $`\beta \in (0, 1]`$、取证带来的复发概率降幅 $`\Delta p_{\text{recur}}`$ 与单次复发成本 $`C_{\text{recur}}`$，理性保留坏机的最大时长（秒）为：

$$T_{\text{hold}}^* = 60 \cdot \frac{\Delta p_{\text{recur}} \cdot C_{\text{recur}}}{\beta \cdot (c_{\text{gpu}} + c_{\text{sla}})}$$

按 `calc/25.py` 第 3a 节 32 卡 H100 池（算力 USD 112/h 即 1.867 USD/min、全池 SLA 损失 USD 600/min、$`\Delta p_{\text{recur}} = 0.30`$、$`C_{\text{recur}} = 5,000`$ USD）：

| 故障爆炸半径场景 | 占比 $`\beta`$ | 损失速率 (USD/min) | 最大理性取证上限 $`T_{\text{hold}}^*`$ | 预授权动作 |
|---|---:|---:|---:|---|
| 已摘流单推理副本（仅占空卡） | `1/16` (6.25%) | 37.62 | `2,392.6 s` (39.88 min) | 隔离留盘，30 min 内抓全量日志 |
| 单高权重副本或 1/4 池受损 | `1/4` (25.0%) | 150.47 | `598.1 s` (9.97 min) | 限时 5 min 自动脚本抓 dump 后驱逐 |
| 同步训练整群停滞 | `1.00` (100%) | 601.87 | `149.5 s` (2.49 min) | 禁人工登机，靠常驻 Flight Recorder 2 min 内摘除 |

能否留现场不取决于好奇心，而取决于坏机是否已从在线流量与同步通信域摘干净；未摘除就原地登机抓包，等于用整群 SLA 给单次取证买单。

#### 门限二：KV 抢占选 RECOMPUTE vs CPU SWAP

对 4×H100（TP=4）运行 Llama 3.1 70B（BF16 每 Token 320 KiB、FP8 160 KiB；80 层 16-Token 散页换出/换入按 2.0 GB/s/卡 + 120 ms 宿主锁页与同步开销；Prefill 线性吞吐 BF16 14,018 tok/s、FP8 25,245 tok/s 叠加 $`O(S^2)`$ 注意力项），`calc/25.py` 第 3b 节解出精确拐点：**BF16 为 $`S^* = 10,220`$ tokens，FP8 为 $`S^* = 9,552`$ tokens**。8K 以下一律 `RECOMPUTE` 更快；16K 以上才应切 `SWAP`，且须先校验宿主机交换内存容量（默认 4 GiB/GPU 在 32K BF16 TP=4 下仅容 1 条、64K 容 0 条，详见 3.5 节与图 7）。

#### 门限三：投机解码 / MTP 热降档 vs 彻底关闭

当平均接受率 $`\alpha`$ 跌破 [AI-23](./23-speculative-decoding-sre.md) 盈亏线时：若仅局部垂直流量使 $`\alpha \in [0.45, 0.55]`$ 且 KV `< 75%`，对目标池热降步长（如 $`K=5 \to 2`$）；若全池 ITL P99 越线且 `accepted / draft < 0.40`，或并发已越计算瓶颈，直接热切 $`K=0`$ 回退标准自回归。

#### 门限四：原地应用重启 vs 节点驱逐换机

设底层硬件/驱动不可自愈故障的后验概率为 $`p_{\text{hw}}`$。先试原地重启（$`T_{\text{restart}}`$）的期望耗时为 $`T_{\text{restart}} + p_{\text{hw}} T_{\text{evict}}`$，立即切换换机（$`T_{\text{evict}}`$）恒为 $`T_{\text{evict}}`$。立即换机更优的盈亏门限为：

$$p_{\text{hw}}^* = \max\!\left(0,\; 1 - \frac{T_{\text{restart}}}{T_{\text{evict}}}\right)$$

`calc/25.py` 第 3c 节三组对照：45 s 重启 vs 240 s 对象存储冷启得 $`p_{\text{hw}}^* = 81.2\%`$（需强 Xid 证据才直接冷启换机）；35 s 重启 vs 108 s 本地 NVMe 重建得 `67.6%`；而 45 s 重启 vs 33.9 s 的 vLLM Sleep L1（取整 34 s）或 15 s 薄热备切流，$`p_{\text{hw}}^* = 0.0\%`$——切流比原地重启还快，永远先切健康卡再诊断旧卡。

#### 故障节点损害评分与五种切换路径

容量告急必须牺牲在运副本保 P0 时，定义损害分 $`J_{\text{victim}}`$（越低越先驱逐）：

$$J_{\text{victim}} = 12 \cdot W_{\text{tier}} + 0.15 \cdot \frac{N_{\text{kv\_k}}}{G} + 2.5 \cdot T_{\text{loss\_min}} + 0.12 \cdot T_{\text{rewarm\_s}}$$

其中 $`W_{\text{tier}}`$ 为等级权重（1=批处理、2=P2、3.5=P1 Agent、5=P0），$`N_{\text{kv\_k}}/G`$ 为单卡在途 KV（千 Token/GPU），$`T_{\text{loss\_min}}`$ 为进度损失（分），$`T_{\text{rewarm\_s}}`$ 为重热耗时（秒）。`calc/25.py` 第 4 节输出排序：

| 候选被害者 | 等级 | 单卡 KV | 进度损失 | 重热 | 损害分 $`J_{\text{victim}}`$ | 驱逐顺位 |
|---|---:|---:|---:|---:|---:|---|
| 离线批处理 / 潮汐微调（刚落检查点） | 1.0 | 0.0K | 4.0 min | 20.0 s | `24.40` | 第 1 顺位 |
| 低优 P2 短文本推理副本（低并发） | 2.0 | 12.0K | 0.3 min | 18.0 s | `28.71` | 第 2 顺位 |
| P1 长上下文 Agent 副本（32K 满载） | 3.5 | 128.0K | 2.5 min | 75.0 s | `76.45` | 第 3 顺位（极端熔断） |
| P0 核心在线对话主力（热前缀） | 5.0 | 96.0K | 1.5 min | 95.0 s | `89.55` | 禁止驱逐 |

对 4×H100 Llama 3.1 70B（FP8 67.68 GiB / BF16 131.42 GiB，对象存储 1.2 GB/s、本地 NVMe 6.5 GB/s、四卡 PCIe Gen5 H2D 4×45 GB/s），五种切换路径端到端耗时如下：

![故障节点切换选 Sleep L1 或热备，比冷启重建快 5 至 11 倍](assets/25-llm-infra-runbook/fig-06.svg)

| 切换模式 | 摘流 | 排空 | 权重加载 (FP8/BF16) | CUDA Graph | 重热 | FP8 总耗时 (加速) | BF16 总耗时 (加速) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. 对象存储冷启重建 | 5.0 s | 30.0 s | 60.6 / 117.6 s | 42.0 s | 25.0 s | `162.6 s` (1.00×) | `219.6 s` (1.00×) |
| 2. 本地 NVMe 预热重建 | 5.0 s | 30.0 s | 11.2 / 21.7 s | 38.0 s | 20.0 s | `104.2 s` (1.56×) | `114.7 s` (1.91×) |
| 3. vLLM Sleep L2 唤醒 | 3.0 s | 15.0 s | 11.2 / 21.7 s | 4.0 s | 15.0 s | `48.2 s` (3.37×) | `58.7 s` (3.74×) |
| 4. vLLM Sleep L1 唤醒 | 3.0 s | 15.0 s | 2.4 / 2.8 s | 1.5 s | 12.0 s | `33.9 s` (4.79×) | `34.3 s` (6.41×) |
| 5. 薄热备池网关切流 | 3.0 s | 0.0 s | 0.0 / 0.0 s | 0.0 s | 12.0 s | `15.0 s` (10.84×) | `15.0 s` (14.64×) |

仅 Sleep L2、Sleep L1 与薄热备落在 60 s SLA 止血线内（[AI-12](./12-model-weight-distribution-scaling.md)）。同时，旧副本优雅排空宽度直接决定 SSE 流是否被半程腰斩。`calc/25.py` 对 50,000 条混合请求（70% 对话中位 12 s / $`\sigma=0.70`$，30% 长推理中位 55 s / $`\sigma=0.65`$；混合剩余 P50 = 17.2 s、P95 = 102.6 s、P99 = 184.5 s）仿真得：`terminationGracePeriodSeconds` 为 `30 s`（K8s 默认）时半程截断率高达 `31.16%`，`60 s` 为 `13.91%`，`120 s` 压至 `3.55%`，`300 s` 降至 `0.13%`。

### 1.4 端到端响应时间分布：采集混叠与月度 Error Budget 边界

独立均匀到达相位下，期望检出时延为 $`0.5\,T_{\text{dcgm}} + 0.5\,T_{\text{scrape}} + T_{\text{for}}`$，持续 $`T_{\text{burst}}`$ 的脉冲漏检率为 $`\max(0, 1 - T_{\text{burst}}/T_{\text{dcgm}})`$（`calc/25.py` 第 1 节）：

| DCGM `-c` | 抓取周期 | 告警 `for` | 期望检出 | 最坏检出 | 8 s 脉冲漏检率 |
|---:|---:|---:|---:|---:|---:|
| `30 s`（默认） | `30 s` | `120 s` | `150.0 s` | `180.0 s` | `73.3%` |
| `15 s` | `15 s` | `60 s` | `75.0 s` | `90.0 s` | `46.7%` |
| `10 s` | `10 s` | `30 s` | `40.0 s` | `50.0 s` | `20.0%` |
| `5 s` | `5 s` | `15 s` | `20.0 s` | `25.0 s` | `0.0%` |

叠加定界、决策与止血执行四段，20,000 次蒙特卡洛模拟对比三类运维体制对月度 99.9% 预算（43.2 min = 2,592 s）的消耗：

![三段预授权手册与止血把 P50 响应从 19.7 分钟压到 3.4 分钟](assets/25-llm-infra-runbook/fig-09.svg)

| 运维场景 | 阶段 P50（检出 / 定界 / 决策 / 切换） | 总耗时 P50 | 总耗时 P90 | 总耗时 P95 (占月预算) | 总耗时 P99 |
|---|---|---:|---:|---:|---:|
| A. 无手册盲查（DCGM 30 s + 会商） | 150.1 / 419.8 / 240.6 / 278.7 s | `1,184.6 s` (19.74 m) | 1,827.9 s | `2,086.5 s` (34.77 m · 80.5%) | 2,693.8 s |
| B. 三段预授权手册（DCGM 10 s + 三联 + 预授权） | 40.0 / 75.0 / 35.0 / 45.4 s | `200.9 s` (3.35 m) | 255.0 s | `275.7 s` (4.59 m · 10.6%) | 339.2 s |
| C. 探针自杀 / 控制面放大 | 150.0 / 539.4 / 357.5 / 765.9 s | `2,047.8 s` (34.13 m) | 3,576.9 s | `4,237.3 s` (70.62 m · 163.5%) | 5,759.6 s |

图 9 红色竖线是单次 15% 预算警戒线（389 s）：三段预授权手册即便在 P99（339.2 s）也守在线内，而探针自杀放大一次就击穿全年多月预算。

## 第 2 章 · 「开始症状 → 首条命令 → 排查迁移」决策树：八类症状首查三联与噪声最大深度校正

本章把线上异常归并为八类可外部直觉感知的起始症状，逐类给出首条 `kubectl`、DCGM PromQL、vLLM `/metrics`[[11]](https://docs.vllm.ai/en/stable/usage/metrics/) 查询及二分定位点，再用信息论定量校正有噪排查的最大深度。

### 2.1 八类症状总览与跨版本指标约定

![八类线上症状经首查三联命令在三步内定界到故障域](assets/25-llm-infra-runbook/fig-03.svg)

图 3 按三大故障域收束八类症状。需注意 DCGM Exporter 4.9.0/4.10.0 将 23 项字段重命名并切换 11 项量纲（如 `SM_ACTIVE` → `SM_UTIL_RATIO`、`GPU_UTIL` → `GPU_UTIL_RATIO`、`POWER_USAGE` → `BOARD_POWER_WATTS`）[[5]](https://github.com/NVIDIA/dcgm-exporter/releases)；下述 PromQL 写法在混跑集群中可直接用 [AI-24](./24-llm-infra-observability.md) 的 `gpu:*` Recording Rules 替换。

### 2.2 八类起始症状首查三联与二分迁移

#### 症状 ① 吞吐骤降（归零、5xx、掉卡或 OOM）

- **首条 `kubectl`**：`kubectl -n ai-infer get pods -l app.kubernetes.io/part-of=llm-serving -o custom-columns=POD:.metadata.name,NODE:.spec.nodeName,PHASE:.status.phase,RESTARTS:.status.containerStatuses[0].restartCount,REASON:.status.containerStatuses[0].lastState.terminated.reason`
- **DCGM PromQL**：`(sum by (node, gpu)(increase(DCGM_EXP_XID_ERRORS_TOTAL[10m])) > 0) or (DCGM_FI_DEV_ROW_REMAP_FAILED == 1) or ((DCGM_FI_DEV_POWER_USAGE < 90) and on(node, gpu)(DCGM_FI_DEV_FB_USED > 1000))`
- **vLLM `/metrics`**：`up{job="vllm"} == 0 or sum by (pod, model_name)(rate(vllm:generation_tokens_total[2m])) == 0`
- **二分定位与迁移**：① 见 Xid 48/79/95 或 Xid 154 要求 `GPU Reset`/`node Reboot` → 硬件硬故障，直接 `cordon` 并切热备/Sleep L1；② 无 Xid 但 `OOMKilled`/CUDA OOM → 查同机残余进程与显存/Swap 上限（迁第 4 章 #5/#8）；③ Pod 均 `Running`、GPU 无错但 `kubectl` 超时且 DNS 失灵 → K8s 控制面瘫痪，启破窗通道（见 5.2 节）。

#### 症状 ② 慢（TTFT / ITL 尾延迟飙升但无 5xx）

- **首条 `kubectl`**：`kubectl -n ai-infer get events --sort-by='.lastTimestamp' --field-selector type!=Normal | tail -n 20`
- **DCGM PromQL**：并排 `avg by (node, gpu)(DCGM_FI_PROF_SM_ACTIVE)`、`DCGM_FI_PROF_DRAM_ACTIVE` 与 `max by (node, gpu)(max_over_time(DCGM_FI_DEV_CLOCK_THROTTLE_REASONS[5m])) > 0`（位掩码 Gauge 不可套 `rate()`；4.9/4.10 对应 `*_UTIL_RATIO` 与计数器 `rate(DCGM_FI_DEV_GPU_{POWER,THERMAL}_THROTTLE_SECONDS_TOTAL[5m]) > 0`）。
- **vLLM `/metrics`**：拆分 `histogram_quantile(0.95, sum by (le, pod)(rate(vllm:request_queue_time_seconds_bucket[5m])))`、`time_to_first_token_seconds_bucket` 与 `inter_token_latency_seconds_bucket`[[11]](https://docs.vllm.ai/en/stable/usage/metrics/)。
- **二分定位与迁移**：① 排队近 0、TTFT/ITL 齐涨且见热/功限频或 `NVLINK_REPLAY_TOTAL` 增长 → 物理限频/互联降级，切离坏机；② `queue_time` 占 TTFT > 70% 且 `kv_cache_usage_perc > 0.85` → KV 拥塞，迁症状 ⑧ 或唤醒 Sleep L1；③ 仅 ITL 周期尖刺同步 `vllm:prompt_tokens_total` 波峰 → 长 Prefill 干扰 Decode，收紧 Chunked Prefill 或上 PD 分离（[AI-10](./10-prefill-decode-disaggregation.md)）。

#### 症状 ③ 幻觉与乱码（HTTP 200 下吐异语、死循环或错乱）

- **首条 `kubectl`**：`kubectl -n ai-infer get deploy -l app.kubernetes.io/part-of=llm-serving -o custom-columns=DEPLOY:.metadata.name,IMAGE:.spec.template.spec.containers[0].image,ARGS:.spec.template.spec.containers[0].args`
- **DCGM PromQL**：`sum by (node, gpu)(increase(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL[1h])) > 100 or sum by (node, gpu)(increase(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL[1h])) > 0`
- **vLLM `/metrics`**：`sum by (pod, finished_reason)(rate(vllm:request_success_total[5m]))`（`length` 异常激增即复读）与 `rate(vllm:prefix_cache_hits_total[5m]) / clamp_min(rate(vllm:prefix_cache_queries_total[5m]), 1)`。
- **二分定位与迁移**：用 `temperature=0` 黄金探针逐 Pod IP 探测。① 仅 1–2 个 Pod 复现 → 先调 `/reset_prefix_cache` 排 KV 脏页，仍复现即疑似 SDC，摘流离线矩阵校验（[AI-06](./06-stragglers-silent-corruption.md)）；② 全池或同代加速器复现 → 路由池错配、Template/Tokenizer 或编译器采样缺陷（见 5.1 节），按池切离并回滚。

#### 症状 ④ 突发大量 429（高频限流但全局均值不高）

- **首条 `kubectl`**：`kubectl -n ai-gateway logs deploy/llm-gateway --since=5m | grep -E 'status=429|rate_limit|token_bucket|quota' | tail -n 25`
- **DCGM PromQL**：`max by (model_pool)(DCGM_FI_PROF_DRAM_ACTIVE) / clamp_min(avg by (model_pool)(DCGM_FI_PROF_DRAM_ACTIVE), 0.01)`（判热点倾斜）。
- **vLLM `/metrics`**：对照 `sum by (model_name)(vllm:num_requests_running)`、`num_requests_waiting` 与 `max by (model_name)(vllm:kv_cache_usage_perc)`。
- **二分定位与迁移**：① 后端 KV < 65% 且无排队 → 网关静态预扣 TPM 未退还或配额失配（[AI-13](./13-llm-slo-token-rate-limiting.md)），修双桶退还或开 P0 弹性借用；② 后端 KV > 85% 或排队攀升 → 保护性反压，禁放大阈值，驱逐低分被害者或唤醒 Sleep L1。

#### 症状 ⑤ 超时与流断（网关 504、SSE 半程 EOF 或 NIXL 超时）

- **首条 `kubectl`**：`kubectl -n ai-infer logs -l role=decode --since=5m | grep -iE 'timeout|nixl|kv_load|lease|broken pipe|sigterm' | tail -n 25`
- **DCGM PromQL**：`sum by (node)(avg_over_time(DCGM_FI_PROF_PCIE_TX_BYTES[5m]) + avg_over_time(DCGM_FI_PROF_PCIE_RX_BYTES[5m]))`（该字段为 bytes/s 的 Gauge，4.10.0 改名为 `*_BYTES_PER_SECOND`；若采累计计数器则用 `rate(DCGM_FI_PROF_PCIE_*_BYTES_TOTAL[5m])`）与 `sum by (node)(rate(DCGM_FI_DEV_PCIE_REPLAY_COUNTER[5m])) > 0`。
- **vLLM `/metrics`**：`sum by (pod)(rate(vllm:request_success_total{finished_reason="abort"}[5m]))` 与 `e2e_request_latency_seconds_bucket` P99。
- **二分定位与迁移**：① 首字前 504 伴重试放大 → 关网关长 Prompt 自动重试并放宽首字超时（[AI-14](./14-model-gateway-routing-fallback.md)）；② 半程 EOF 重合滚发/缩容 → 命中 `grace=30s`（截断 31.16%），停缩容并升至 `>= 120s`；③ Decode 报 `NixlConnector` 或租约过期 → 查 UCX/RDMA、`kv_load_failure_policy`（默认 `fail`[[13]](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/)）与 30 s 租约（迁 3.6 节）。

#### 症状 ⑥ 量化漂移（切 FP8/INT4 或升级后长尾掉点）

- **首条 `kubectl`**：`kubectl -n ai-infer get pods -l app.kubernetes.io/part-of=llm-serving -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[0].image}{"\t"}{.spec.containers[0].env[?(@.name=="VLLM_ATTENTION_BACKEND")].value}{"\n"}{end}'`
- **DCGM PromQL**：`count by (modelName, DCGM_FI_DRIVER_VERSION, pod)(DCGM_FI_DEV_GPU_UTIL)`（4.9.0+ 驱动版本标签改名为 `DCGM_FI_SYSTEM_DRIVER_VERSION`，核异构卡型或驱动版本分叉）。
- **vLLM `/metrics`**：`sum by (model_name, finished_reason)(rate(vllm:request_success_total[15m])) / ignoring(finished_reason) group_left sum by (model_name)(rate(vllm:request_success_total[15m]))`。
- **二分定位与迁移**：① 同池混跑多代 GPU 或驱动不一致低精度路径分叉 → 按 `modelName` 切离异构副本；② 同构池在 200 条黄金探针集上相对 BF16 基准池工具调用/JSON 通过率掉点 > 1.5 pp → 热备切回 BF16 或上版量化权重（[AI-15](./15-quantization-drift-eval-gates.md)）。

#### 症状 ⑦ 模式漂移（无变更下吞吐慢跌、命中或接受率腰斩）

- **首条 `kubectl`**：`kubectl -n ai-infer top pods -l app.kubernetes.io/part-of=llm-serving --sort-by=memory`
- **DCGM PromQL**：并排 `avg by (node)(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE)` 与 `DCGM_FI_PROF_DRAM_ACTIVE` 排除硬件退化。
- **vLLM `/metrics`**：查平均输入/输出长度（`prompt_tokens_total` / `generation_tokens_total` 除以 `request_success_total`）、前缀命中率（`prefix_cache_hits_total / queries_total`）与投机接受率（`vllm:spec_decode_num_accepted_tokens_total / vllm:spec_decode_num_draft_tokens_total`）。
- **二分定位与迁移**：① 长度均值倍增（思维链/Agent 膨胀）→ 长度分层路由（[AI-16](./16-semantic-cache-structured-output.md)）；② Prefix 命中骤降 → 查上游动态时间戳破坏前缀或路由退化（[AI-11](./11-kv-cache-prefix-routing.md)）；③ 接受率 $`\alpha < 0.45`$ → 3.4 节热降档或切 $`K=0`$（[AI-23](./23-speculative-decoding-sre.md)）。

#### 症状 ⑧ 队头阻塞与探针误杀（探针循环重启、KV 抢占活锁）

- **首条 `kubectl`**：`kubectl -n ai-infer describe pods -l app.kubernetes.io/part-of=llm-serving | grep -E 'Name:|Node:|Liveness|Readiness|Killing|Unhealthy|Restart Count'`
- **DCGM PromQL**：`changes(DCGM_FI_DEV_FB_USED[15m])`（抓重启显存锯齿）对照 `avg by (pod)(DCGM_FI_DEV_GPU_UTIL)`。
- **vLLM `/metrics`**：`sum by (pod, model_name)(rate(vllm:num_preemptions_total[2m]))`、`max by (pod, model_name)(vllm:kv_cache_usage_perc)` 与 `vllm:num_requests_waiting`。
- **二分定位与迁移**：① 见 `Liveness probe failed` → 默认 1 s 探针撞长 Prefill/GC，立刻放宽至 `timeoutSeconds >= 10, failureThreshold >= 6` 并网关降载 30%；② 抢占 > `0.05 req/s` 且 KV ≥ 95% → 抢占重算活锁（[AI-09](./09-inference-queueing-kv-memory.md)），网关主动 429 泄洪 60–90 s 降并发。

### 2.3 有噪二分排查的最大深度算法校正

值班定界本质是在 $`M`$ 个互斥根因中做带观测噪声的序贯二分搜索。`calc/25.py` 第 5 节构造了 $`M = 16`$ 类 GPU 线上根因（8 类症状各 2 类核心根因，先验权重参考 Meta Llama 3 405B 16,384×H100 集群 54 天 419 次意外中断的硬件/网络/软件实证占比[[16]](https://arxiv.org/abs/2407.21783)并融入推理运维分布，如 GPU Xid 掉卡 `0.14`、KV 抢占雪崩 `0.13` 至 SDC `0.015`），香农熵 $`H(P) = -\sum p_i \log_2 p_i = 3.739\text{ bits}`$，无噪平衡深度 $`D_0 = 4`$ 步，最优 Huffman 期望深度 `3.765` 步（最大 6 步）。

当单步诊断命令以概率 $`\varepsilon \in [0, 0.5)`$ 出错（把自旋误看成满载、30 s 混叠漏检尖刺、把 HTTP 200 误判为质量正常），每步最多提供二元对称信道容量 $`C(\varepsilon) = 1 - H_2(\varepsilon)`$ 比特信息。参考 Burnashev（1976）带反馈变长编码可靠性边界[[19]](https://www.mathnet.ru/eng/ppi1706)，将误诊上限控制在 $`\delta = 0.01`$（99% 置信度）的校正最大深度为：

$$D_{\max}^{\text{corr}}(M, \varepsilon, \delta) = \left\lceil \frac{\log_2 M + \log_2\!\left(\frac{1-\delta}{\delta}\right)}{1 - H_2(\varepsilon)} \right\rceil \quad (\varepsilon > 0)$$

`calc/25.py` 第 5 节同步运行 10,000 次 Horstein（1963）后验中位数贝叶斯二分蒙特卡洛[[20]](https://doi.org/10.1109/TIT.1963.1057832)（每步按后验质量最接近 `0.5` 二分根因集合，直至最大后验 $`\ge 1-\delta`$）：

![指标噪声从 0.25 压到 0.05，校正排障深度缩减逾七成](assets/25-llm-infra-runbook/fig-04.svg)

| 单步噪声 $`\varepsilon`$ | 容量 $`C(\varepsilon)`$ | 期望下界 $`H(P)/C`$ | 校正最大深度 $`D_{\max}^{\text{corr}}`$ | Horstein 均值 | P50 | P95 | 准确率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00`（理想无噪） | 1.000 b | 3.74 步 | `4 步` | 3.78 步 | 4.0 | 5.0 | 100.00% |
| `0.02`（强三联校验） | 0.859 b | 4.35 步 | `13 步` | 5.15 步 | 5.0 | 8.0 | 99.89% |
| `0.05`（标准首查三联） | 0.714 b | 5.24 步 | `15 步` | 6.06 步 | 5.0 | 11.0 | 99.63% |
| `0.10`（单源指标混查） | 0.531 b | 7.04 步 | `21 步` | 8.37 步 | 7.0 | 16.0 | 99.59% |
| `0.15`（口径未对齐） | 0.390 b | 9.58 步 | `28 步` | 11.54 步 | 10.0 | 23.0 | 99.54% |
| `0.20`（依赖 `GPU-Util`） | 0.278 b | 13.45 步 | `39 步` | 16.30 步 | 14.0 | 33.0 | 99.07% |
| `0.25`（高噪盲查） | 0.189 b | 19.81 步 | `57 步` | 23.53 步 | 20.0 | 49.0 | 98.95% |

噪声从 `0.25` 压到 `0.05` 时，$`D_{\max}^{\text{corr}}`$ 从 57 步骤降至 15 步（-73.7%），贝叶斯 P95 从 49 步压至 11 步（-77.6%）。把单步三联信号洗干净，比扩写一百条人工分支划算一个数量级。

## 第 3 章 · 运维手动变更与风险评分卡：六项高危操作的前置闸门与操作边界

日常调优与应急离不开六项底层手动操作：MIG 切分、CUDA MPS 限额调整、PP/TP 重配、MTP 降档、KV 抢占与休眠、PD 分离重配。把不可热改的操作在线硬敲，会把局部调优变成整机连坐。

![六项手动变更风险差异显著，切 MIG 与改 TP 不可热操作](assets/25-llm-infra-runbook/fig-05.svg)

图 5 从爆炸半径、排空耗时、可逆性与前置校验合成 1–10 分风险评分卡。下文逐项给出操作红线。

### 3.1 MIG 切分与重划（8/10 · 禁热改）

MIG 在硬件层将单卡划为最多 7 个带独立交叉开关、L2 与显存控制器的 GI/CI 实例[[6]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/)。操作须守三红线：① 整张物理卡先排空至零 CUDA 进程（含监控句柄），禁热切同卡空闲片；② MIG 开关仅在 Ampere（A100/A30）上存于 InfoROM 跨重启保留，从 Hopper+（H100/B200）起不再写 InfoROM、重启或卸载驱动即失效，且各代 GPU 的 GI/CI 实例布局重启均丢失，手改后务必同步节点 `nvidia.com/mig.config` 标签交 `mig-manager` 持久化；③ 核验 K8s 设备插件上报的新扩展资源名与调度请求一致（[AI-01](./01-gpu-pooling-fragmentation.md)）。

### 3.2 CUDA MPS 限额调整（7/10 · 须重启守护且无故障隔离）

MPS 经共享 `nvidia-cuda-mps-server` 重叠多进程 kernel 与拷贝[[7]](https://docs.nvidia.com/deploy/mps/)。调限额表须守三限制：① Legacy MPS v2 下 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 与 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`（如 `0=24G`）启动时分层收紧，改运行中守护环境不热生效，须重启 Server（MPS v3 支持 TOML 与命名空间覆写，上线前须验兼容）；② 客户端共享显存带宽、L2 与错误域，单客户端 Xid 31 等致命异常会连坐同卡进程，禁 P0 推理与不可信作业混卡；③ MIG 叠用 MPS 时每实例须独立 `CUDA_MPS_PIPE_DIRECTORY`，且 MIG 模式下不支持 `EXCLUSIVE_PROCESS`。

### 3.3 PP / TP 并行度重启与拓扑审查（9/10 · 禁热改）

改 `--tensor-parallel-size` 或 `--pipeline-parallel-size` 涉及重切片、NVLink/IB 通信域重建与 CUDA Graph 重捕。严禁同 Deployment 原地将 `TP=4` 改为 `TP=8`（碎片池易卡死 `Pending` 且抢卡互锁），须蓝绿新建 Deployment、验 NVSwitch 全互联与网卡 Rail 对齐（[AI-03](./03-topology-aware-placement.md)）、过黄金探针再按权重切流并排空旧池。

### 3.4 MTP / 投机解码动态现场确认与步长降档（3/10 · 允许热降档）

投机解码/MTP 是六项中唯一适合急性期热操作的止血手柄（[AI-23](./23-speculative-decoding-sre.md)）：① 查 `accepted / draft` 与实时批大小，高并发计算受限时即使接受率 0.60 也拖慢 ITL；② 伴随症状 ③ 乱码先切 $`K=0`$ 排草稿失配；③ 经双轨池切流或运行时阶梯降档（$`K: 4 \to 2 \to 0`$），秒级生效免重载权重。

### 3.5 KV 抢占切换与 vLLM Sleep Mode（5/10 · 过拐点与鉴权红线）

`calc/25.py` 第 3b 节给出 70B（4×H100 TP=4）下 `RECOMPUTE` 与散页 `SWAP` 的单请求恢复耗时：

![70B 推理上下文越过 10K 拐点，CPU Swap 才开始快过 Recompute](assets/25-llm-infra-runbook/fig-07.svg)

| 上下文 $`S`$ | BF16 KV | BF16 重算 | BF16 Swap | BF16 胜出 (4 GiB/卡容) | FP8 重算 | FP8 Swap | FP8 胜出 |
|---:|---:|---:|---:|---|---:|---:|---|
| `2,048` | 0.62 GiB | 155.3 ms | 287.8 ms | `RECOMPUTE` (25 条) | 87.2 ms | 203.9 ms | `RECOMPUTE` |
| `4,096` | 1.25 GiB | 328.8 ms | 455.5 ms | `RECOMPUTE` (12 条) | 186.7 ms | 287.8 ms | `RECOMPUTE` |
| `8,192` | 2.50 GiB | 731.0 ms | 791.1 ms | `RECOMPUTE` (6 条) | 422.2 ms | 455.5 ms | `RECOMPUTE` |
| `16,384` | 5.00 GiB | 1,755.2 ms | 1,462.2 ms | `SWAP` (3 条) | 1,039.9 ms | 791.1 ms | `SWAP` |
| `32,768` | 10.00 GiB | 4,683.2 ms | 2,804.4 ms | `SWAP` (1 条) | 2,861.7 ms | 1,462.2 ms | `SWAP` |
| `65,536` | 20.00 GiB | 14,057.6 ms | 5,488.7 ms | `SWAP` (0 条) | 8,851.0 ms | 2,804.4 ms | `SWAP` |

8K 以下坚持 vLLM V1 默认 `RECOMPUTE`；16K+ 长池启用 `kv_offloading_size`[[14]](https://docs.vllm.ai/en/stable/configuration/engine_args/)前按峰值并发扩足宿主机 RAM。

潮汐借卡与秒级替补可用 vLLM Sleep Mode 不退进程释放 90%+ 显存[[12]](https://docs.vllm.ai/en/stable/features/sleep_mode/)：Level 1（`POST /sleep?level=1`）权重迁 CPU RAM、弃 KV，FP8 唤醒 33.9 s（须留足权重独占内存防 OOM）；Level 2（`level=2`）权重与 KV 均弃、仅留 RoPE 等缓冲，官方 HTTP 唤醒须按三步执行：`POST /wake_up?tags=weights` → `POST /collective_rpc`（`{"method":"reload_weights"}`）→ `POST /wake_up?tags=kv_cache`（48.2 s）。硬红线：在线端点依赖 `VLLM_SERVER_DEV_MODE=1` 与 `--enable-sleep-mode`，须用 NetworkPolicy 与管理侧鉴权严格封锁，禁暴露给业务网关，休眠前必先摘流归零。

### 3.6 PD 分离配比与 NIXL/RDMA 路由重配（7/10 · 核对传输与租约）

调整 vLLM `NixlConnector` 或 NVIDIA Dynamo `xPyD` 拓扑[[13]](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/)[[21]](https://github.com/ai-dynamo/dynamo)须验四约束：① P/D 的 `block_size` 一致，非 MLA 下遵守 Decode TP ≤ Prefill TP 等兼容限制；② 默认 UCX 后端由 `UCX_TLS`/`UCX_NET_DEVICES` 控制而非 NCCL 变量，握手基端口 `5600 + dp_rank` 防同机冲突；③ 整池注册 MR 报 `ibv_reg_dmabuf_mr`/`NIXL_ERR_BACKEND` 时降 `--gpu-memory-utilization` 或切 `UCX_TLS=tcp,cuda_copy,cuda_ipc` 保活；④ `kv_load_failure_policy` 默认 `fail`（护 Decode 延迟），不可随意改 `recompute` 且须盯紧 Prefill 30 s `kv_lease_duration` 防拥堵/多模态下租约过期脏读。

## 第 4 章 · 被误解的十大默认配置：上线闸门必须覆写的静默放大器

GPU 软件栈由 Kubernetes、Kueue、DCGM Exporter、PyTorch/NCCL 与 vLLM 拼装而成，上游默认值多面向单机演示而非多租户高密生产。图 8 按「触发频度 × 放大半径」划出四象限，右上角三条为上线闸门硬阻断项。

![十大误解默认配置中，采集盲区与探针误杀后果最烈](assets/25-llm-infra-runbook/fig-08.svg)

| # | 组件与参数 | 上游默认值 | 常见误解 | 失效机制与量化后果 | 推荐生产覆写 |
|---:|---|---|---|---|---|
| 1 | Kueue `waitForPodsReady.timeout` | `30m`[[10]](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/) | 以为坏卡几分钟就会重排 | 单 Pod 卡死或 DRA 分配失败时配额被死占 30 min；`recoveryTimeout` 未设默认同为 30 m，阻塞同队列高优作业 | 按预热时长设 `5m–10m`，显式配 `recoveryTimeout: 3m`、`blockAdmission: true` 与指数退避 |
| 2 | DCGM Exporter `-c` 采集间隔 | `30000` ms (30 s)[[4]](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html) | 以为 Prometheus 10 s 抓取就有 10 s 精度 | 30 s 缓存致高频抓取产出 67%–83% 重复样本；8 s 瞬态脉冲漏检 `73.3%`，配 `for: 2m` 期望检出 `150.0 s` | 在线池统一配 `-c 10000`（10 s）或 `15000` 并与 `scrape_interval` 对齐，告警 `for: 30s` |
| 3 | Runbook 可靠性指标（SLI） | HTTP `2xx` 占比 | 以为 200 OK 就是模型正常 | 乱码、异语、FP8 掉点、首字 25 s 卡顿与 SSE 半程截断在接入层全报 200（见 5.1 节） | 改四维流式 Goodput SLI：完整结束 × TTFT × ITL × 黄金探针质量通过率（[AI-13](./13-llm-slo-token-rate-limiting.md)） |
| 4 | DCGM `GPU_UTIL` vs `SM_ACTIVE` / `TENSOR` | 看板常用 `DEV_GPU_UTIL` | 把 `GPU_UTIL=100%` 当算力打满 | NVML `nvmlUtilization_t.gpu` 仅测至少 1 kernel 驻留时间占比[[2]](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html)，自旋照样 100%；`SM_ACTIVE` 亦计等显存 warp[[3]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html) | 主看板用 DCP 四维（`SM`/`TENSOR`/`DRAM` + 功耗）并加 4.9/4.10 Recording Rules（[AI-24](./24-llm-infra-observability.md)） |
| 5 | 显存总量口径与 vLLM `gpu_memory_utilization` | 旧版 `0.90` / 现行非可扩展 `0.92`；可扩展 KV `1.0`[[14]](https://docs.vllm.ai/en/stable/configuration/engine_args/) | 以为留 8%–10% 或自动探底不会 OOM | 启动即一次性向驱动预占物理显存，`FB_USED` 恒贴近上限无容量指示意义；未给多模态峰值、NCCL 或 NIXL MR 留余量 | 文本池设 `0.85–0.88`，多模态/NIXL 池降为 `0.75–0.82`；业务水位盯 `vllm:kv_cache_usage_perc` |
| 6 | Kubernetes `livenessProbe` | `timeoutSeconds=1`, `period=10`, `failureThreshold=3`[[8]](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/) | 以为 1 s 探活能最快自愈 | 长 Prefill、CUDA Graph、GC 或同步 `/metrics` 轻易阻塞 > 1 s，3 次即误杀满载副本引爆雪崩（场景 C P95 达 70.62 min） | 必配 `startupProbe`；`livenessProbe` 设 `timeoutSeconds: 10`、`period: 15`、`failureThreshold: 6` 且走无锁路径 |
| 7 | Kubernetes `terminationGracePeriodSeconds` | `30` s[[9]](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/) | 以为 30 s 够跑完在途请求 | 混合流式对话 + 长推理剩余 P95 达 102.6 s、P99 达 184.5 s；默认 30 s 直接截断 `31.16%` 在途 SSE | 常规在线池 `120 s`（截断率降至 `3.55%`），长推理/Agent 池 `300 s`（`0.13%`），配 `preStop` 等摘流 |
| 8 | vLLM `swap_space`（V1 改为 `kv_offloading_size`） | 旧版 V0 `4` GiB/GPU；V1 移除 `--swap-space`，`kv_offloading_size` 默认 `None`（按 TP 总量计，默认 `RECOMPUTE`）[[14]](https://docs.vllm.ai/en/stable/configuration/engine_args/) | 以为开了 Swap 能扛任意长上下文 | TP=1 4K BF16 仅容 3 条，TP=4 32K 仅容 1 条、64K 容 0 条，突发抢占瞬间溢出 | 8K 以下坚持 `RECOMPUTE`；16K+ 长池按峰值抢占公式扩充宿主 RAM 与 Offload 限额 |
| 9 | PyTorch NCCL 心跳与异步处理 | `HEARTBEAT_TIMEOUT_SEC` `480` s（`nccl-legacy`）；`init_process_group` 超时 `600` s；`ASYNC_ERROR_HANDLING=3`[[15]](https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html) | 以为训练卡死会自动秒退 | 心跳 480 s 与集合超时 600 s 令千卡整群空晾 8–10 分钟；`=3` 不 abort 通信域（`torchrun` 默认覆写为 `1`），直接启动时在部分驱动下可能残留挂起 | 训练池收紧 `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=120–180`、开 `TORCH_FR_DUMP_ON_TIMEOUT=1` 与 Flight Recorder |
| 10 | vLLM `max_num_seqs` / `batched_tokens` | 动态默认（≥ 70 GiB 卡自动拉至 `1024`）[[14]](https://docs.vllm.ai/en/stable/configuration/engine_args/) | 以为留空最省心 | 大显存卡默认放开 1,024 并发序列，无网关硬限流时把 Decode 批拉爆 ITL 尾延迟并迅速击穿 KV 水位 | 严禁留空动态默认，按目标 ITL P99 SLO 实测显式锁定 `max_num_seqs` 与 `max_num_batched_tokens` |

其中两点需在评审时重点把关：其一，Kueue `waitForPodsReady.timeout` 不可机械设成 60 s，必须略高于「扩容冷节点 + 权重加载 + Readiness」的 P95 耗时[[10]](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)，配合本地 NVMe 预热压到 2 min 内再设 `5m–8m`，才不会制造「启动-超时-重排」活锁；其二，物理显存 `DCGM_FI_DEV_FB_USED` 只用于抓非预期进程泄漏，推理容量告警与弹性伸缩必须锚定引擎内部 KV 水位（[AI-24](./24-llm-infra-observability.md)）。

## 第 5 章 · 典型案例与事故复盘：质量静默漂移、控制面放大与厂商恢复规范

下面复盘两起一手公开事故、一组厂商规范公告与一组 `calc/25.py` 复算的 128 卡在线推理池推演。

### 5.1 【公开事故】Anthropic 2025 年 8–9 月三起重叠基础设施故障：HTTP 200 下的质量漂移与跨平台噪声

2025 年 9 月 17 日，Anthropic 发布官方复盘《A postmortem of three recent issues》[[17]](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)，披露 2025 年 8 月初至 9 月中旬三起独立但重叠的基础设施缺陷，澄清质量下降全来自工程 bug 而非按需降质：

1. **上下文窗口路由错配（8 月 5 日起）**：部分 Claude Sonnet 4 请求被误路由至 1M 上下文窗口服务器池，初期影响 0.8%，8 月 29 日负载均衡调整将其放大，8 月 31 日峰值小时达 16% Sonnet 4 请求受影响，约 30% Claude Code 用户至少有一条消息错路由；路由粘性使多轮对话持续退化，9 月 4 日上线修复、9 月 16–18 日全平台覆盖。
2. **TPU 配置失误致输出损坏（8 月 25 日起）**：推至 Claude API TPU 节点的错误配置在英文回复中随机混入泰语或中文字符，8 月 25–28 日影响 Opus 4.1/4，Sonnet 4 受影响至 9 月 2 日回滚。
3. **XLA:TPU 近似 Top-k 误编译（8 月 25 日起）**：一项 Token 选择优化触发潜伏 XLA:TPU 编译器 bug，损坏概率排序甚至丢弃最高概率 Token，影响 Claude Haiku 3.5 近两周至 9 月 4 日回滚，Opus 3 于 9 月 12 日回滚，Sonnet 4 亦作预防性回滚。

由于同时在 AWS Trainium、NVIDIA GPU 与 Google TPU 三类硬件上托管，三起缺陷在不同加速器池呈现互相矛盾的症状，常规离线评测漏检且隐私策略限制直读用户原文，定界拖延数周。这直接印证：HTTP 200 对质量漂移完全失明（第 4 章 #3），且跨池混杂线索会推高单步噪声 $`\varepsilon`$ 使定界步数按图 4 暴涨——必须部署分硬件池的在线固定种子黄金探针并按加速器池硬切隔离。

### 5.2 【公开事故】OpenAI 2024 年 12 月 11 日全球中断（4 小时 22 分钟）：遥测变更打垮控制面与运维锁死

2024 年 12 月 11 日 PST 15:16 至 19:38（4 小时 22 分钟），OpenAI 旗下 ChatGPT、API 与 Sora 全线中断或严重降级，官方状态页随后发布完整复盘[[18]](https://status.openai.com/incidents/ctrsv3lwd797)。

事故源于面向全球数百个 Kubernetes 集群的新控制面遥测服务发布。12 月 10 日在小规模 Staging 集群验收时仅看 CPU/内存未测 API Server 负载；12 月 11 日 14:23 合并、14:51–15:20 推向全网后，错误配置令每集群每台节点并发执行随规模放大的昂贵 K8s API 操作，压垮多数超大生产集群 API Server。节点本地 DNS 缓存靠旧记录撑了约 20 分钟掩盖初期异常，待缓存失效、依赖控制面的服务发现断链后，15:40 达全网最大影响。因 API Server 瘫痪，`kubectl` 回滚被彻底锁死，工程师被迫靠缩减集群规模、封堵管理 API 流量并紧急扩容 API Server 后才移除故障服务并切流恢复（API 17:36 基本恢复、19:38 全模型恢复，ChatGPT/Sora 19:01 恢复）。

教训直指第一权闸门与场景 C 防线：遥测与运维 DaemonSet 爆炸半径全网最高，必须走严格分批灰度与 API Server 压测闸门，并预置破窗紧急接入与数据面服务发现脱耦。

### 5.3 【厂商公告】NVIDIA Xid 154 恢复覆盖规则与 vLLM Sleep Mode / NIXL 安全边界

- **NVIDIA Xid 154 覆盖规则**：NVIDIA 在 Xid 指南与健康校验规范中把 Xid 154（`GPU_RECOVERY_ACTION_CHANGED`）定为跨 A100/Hopper/Blackwell 的统一恢复指令通道，明确同次爆发一旦出现 Xid 154，必须以其动作（`GPU Reset Required`/`node Reboot Required`/`Drain and Reset`）覆盖单条旧 Xid 策略，配 `gpu_xid_154` 被动检查自动隔离并留存伴随 Xid 审计[[1]](https://docs.nvidia.com/deploy/xid-errors/)[[22]](https://docs.nvidia.com/health-validation/)。
- **vLLM Sleep Mode 与 NIXL 官方边界**：vLLM 明示 HTTP `/sleep`、`/wake_up` 与 `/collective_rpc` 依赖 `VLLM_SERVER_DEV_MODE=1`，严禁暴露于不可信网络[[12]](https://docs.vllm.ai/en/stable/features/sleep_mode/)；`NixlConnector` / Dynamo 实践警示大 KV 池整块注册 RDMA MR 可能触发 `ibv_reg_dmabuf_mr` 失败（须留显存余量或备 TCP 回退），并须防范多模态/拥堵下超过 Prefill 默认 30 s `kv_lease_duration` 引发 KV 块提前释放[[13]](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/)[[21]](https://github.com/ai-dynamo/dynamo)。

### 5.4 【示意】128 卡 H100 在线推理池的探针自杀雪崩与三段预授权止血推演

以下为按机制构造的示意推演（数字由 `calc/25.py` 复算，不对应具名组织）。16 台 8×H100（128 卡）运行 32 个 TP=4 Llama 3.1 70B FP8 副本，服务 70% 对话 + 30% 长思维链，另配 2 组潮汐批处理节点。

1. **治理前（场景 C，P95 70.62 分钟）**：晚高峰 32K 突发叠加 1 台节点热限频。沿用默认 DCGM 30 s + `for: 2m`（期望检出 150 s）、`livenessProbe` 1 s / 3 次、`grace=30s` 与动态 `max_num_seqs=1024`，4 个高载副本响应 `/health` 超 1 s 被连杀；30 s 排空截断 31.16% 在途 SSE 引发重试风暴，余下 28 副本 KV 破 95% 陷 `RECOMPUTE` 活锁，冷启需 162.6 s；值班看 `GPU_UTIL` 全绿（$`\varepsilon \approx 0.25`$）多绕 20 余步，P50 止血 34.13 min、P95 达 70.62 min（163.5% 月预算）。
2. **治理后（场景 B，P50 3.35 分钟）**：上线闸门覆写十大默认值（DCGM 10 s、`livenessProbe` 10 s / 6 次、`grace=120s` 截断压至 3.55%、显式锁 `max_num_seqs`），2 组潮汐节点配私有管理侧鉴权的 Sleep L1。同等冲击下 40 s 检出、75 s 首查三联锁死单机限频（$`\varepsilon \le 0.05`$，5 步收敛）；Sleep L1 仅 33.9 s 快于 45 s 重启（$`p_{\text{hw}}^* = 0\%`$），按损害分优先牺牲潮汐批处理（24.40），35 s 落锤、15 s 切热备并 33.9 s 唤醒 2 组 Sleep L1。端到端 P50 降至 200.9 s（3.35 min）、P95 为 275.7 s（4.59 min，10.6% 月预算），P0 零越线。

## 第 6 章 · Runbook：GPU 上线与值班应急 12 项检查清单

以下 12 条清单覆盖上线准入、八类症状首查、六项手动变更护栏、十大默认配置与故障节点切换（阈值可由 `python3 calc/25.py` 复算）。

- [ ] **1. 上线闸门：核验 Xid 154、ECC/行重映射与 NVLink**：在待准入节点上（或经其 GPU 驱动 Pod）跑 `nvidia-smi -q | grep -E 'GPU Recovery Action|Remapped Rows|Pending|Failure Occurred'`（注意 `dcgm-exporter` 默认使用 distroless 镜像不含 `nvidia-smi`，且 `exec daemonset/` 只会随机命中单个 Pod）与 PromQL `sum by (node, gpu)(increase(DCGM_EXP_XID_ERRORS_TOTAL[24h])) > 0 or DCGM_FI_DEV_ROW_REMAP_FAILED == 1`。判据：恢复动作非 `None`、`ROW_REMAP_FAILED == 1`、有 DBE 或 NVLink 降速即 `kubectl taint nodes <node> nvidia.com/gpu-quarantine=true:NoSchedule`。
- [ ] **2. 上线闸门：审计十大默认配置覆写**：跑 `kubectl -n ai-infer get deploy -l app.kubernetes.io/part-of=llm-serving -o jsonpath='{range .items[*]}{.metadata.name}{" grace="}{.spec.template.spec.terminationGracePeriodSeconds}{" live="}{.spec.template.spec.containers[0].livenessProbe.timeoutSeconds}{"\n"}{end}'` 与 `kubectl -n kueue-system get cm kueue-manager-config -o yaml | grep -A6 waitForPodsReady`。判据：`grace < 120`、`live < 5`、DCGM `-c > 15000`、Kueue `timeout == 30m` 或缺显式 `max_num_seqs` 即拦发。
- [ ] **3. 急性期首分钟：首查三联硬切三大域（≤ 75 s）**：并行跑 ① `kubectl -n ai-infer get pods -l app.kubernetes.io/part-of=llm-serving -o wide`，② `(DCGM_FI_PROF_SM_ACTIVE < 0.2 and DCGM_FI_DEV_GPU_UTIL > 80) or sum by (node)(increase(DCGM_EXP_XID_ERRORS_TOTAL[10m])) > 0`，③ `max by (pod)(vllm:kv_cache_usage_perc)` 与 `sum by (pod)(rate(vllm:num_preemptions_total[2m]))`。判据：定界「基础设施 / 队列配额 / 正确性漂移」后再进分支，禁跳过三联重启。
- [ ] **4. 二分门限核定：留现场 vs 驱逐、重启 vs 换机**：按爆炸半径 $`\beta`$ 与替补耗时 $`T_{\text{evict}}`$ 落锤：同步训练（$`\beta = 1`$）取证 ≤ `150 s`，1/4 池 ≤ `10 min`，已摘流单副本 ≤ `30–40 min`；有薄热备（15 s）或 Sleep L1（34 s）时 $`p_{\text{hw}}^* = 0\%`$，先切流再查旧卡。
- [ ] **5. 被害者驱逐与秒级切换**：跑 `kubectl get pods -A -l workload-tier -o custom-columns=NS:.metadata.namespace,POD:.metadata.name,TIER:.metadata.labels.workload-tier,NODE:.spec.nodeName` 优先牺牲低分副本（批处理 `24.40`、P2 `28.71`），经管理侧鉴权发 `curl -sS -X POST http://<standby-ip>:8000/wake_up`（L2 依次发 `/wake_up?tags=weights`、`/collective_rpc` 传 `{"method":"reload_weights"}` 与 `/wake_up?tags=kv_cache`），验 `/is_sleeping` 为 `false` 后切流。
- [ ] **6. 打断探针自杀与 KV 抢占活锁（症状 ⑧）**：跑 `kubectl -n ai-infer describe pods -l app.kubernetes.io/part-of=llm-serving | grep -E 'Liveness|Killing|Unhealthy'` 与 `sum by (model_name)(rate(vllm:num_preemptions_total[2m])) > 0.05`。判据：见 Liveness 杀进程即放宽至 `timeoutSeconds=10, failureThreshold=6`；抢占 > `0.05 req/s` 且 KV ≥ `95%` 时网关主动 429 降载 30% 持续 60–90 s。
- [ ] **7. 定界 HTTP 200 乱码与量化漂移（症状 ③ / ⑥）**：逐 Pod IP 发 `temperature=0` 黄金探针：`for ip in $(kubectl -n ai-infer get endpoints vllm-svc -o jsonpath='{.subsets[*].addresses[*].ip}'); do curl -sS -m 15 http://$ip:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"llama-70b","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"Return valid JSON: {\"ok\":true}"}]}' | head -c 120; echo " <- $ip"; done`。判据：单 Pod 错先 `/reset_prefix_cache`，仍错疑似 SDC 摘流校验；全池或跨卡型错切回 BF16 热备或回滚。
- [ ] **8. 核查突发大量 429 与模式漂移（症状 ④ / ⑦）**：对比 `sum(rate(gateway_http_requests_total{status="429"}[5m]))` 与 `max by (model_name)(vllm:kv_cache_usage_perc)`，并查前缀命中率与 `rate(vllm:spec_decode_num_accepted_tokens_total[5m]) / rate(vllm:spec_decode_num_draft_tokens_total[5m])`。判据：KV < `65%` 而 429 飙升修双桶退还；前缀塌缩查动态 Prompt；$`\alpha < 0.45`$ 热降步长或切 $`K=0`$。
- [ ] **9. 排查超时、SSE 流断与 PD 分离 NIXL（症状 ⑤）**：跑 `kubectl -n ai-infer logs -l role=decode --since=10m | grep -iE 'nixl|ucx|lease|ibv_reg|kv_load|timeout'` 并查 TTFT P99。判据：TTFT 逼近网关超时停长 Prompt 重试；见 `ibv_reg_dmabuf_mr` 降 `gpu_memory_utilization` 或暂切 `UCX_TLS=tcp,cuda_copy,cuda_ipc`；见 `kv_lease_duration` 过期查 Decode 拥堵。
- [ ] **10. 高危红线：MIG 重划与 PP/TP 重配（禁热改）**：先 `kubectl drain <node> --ignore-daemonsets --delete-emptydir-data` 并验 `nvidia-smi --query-compute-apps=pid,process_name --format=csv` 零进程，再经 `kubectl label node <node> nvidia.com/mig.config=<profile> --overwrite` 由 `mig-manager` 持久化重划；改 PP/TP 一律蓝绿新建过探针切流。
- [ ] **11. 高危红线：MPS 限额与 Sleep 鉴权审计**：查 `kubectl -n ai-infer get deploy -o yaml | grep -E 'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE|CUDA_MPS_PINNED_DEVICE_MEM_LIMIT'` 确认不与 MIG `EXCLUSIVE_PROCESS` 冲突且 P0 不混不可信作业；验 `kubectl -n ai-infer get networkpolicy -l app=vllm-sleep-guard` 与业务网关访问 `/sleep`/`/wake_up`/`/collective_rpc` 返回 403/404。
- [ ] **12. 训练防空晾与控制面破窗演练**：跑 `kubectl -n ai-train exec pod/pretrain-master-0 -- env | grep -E '^TORCH_(NCCL|FR)_'` 验 `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC <= 180`、`TORCH_FR_DUMP_ON_TIMEOUT=1` 与 Flight Recorder 可写；每季演练主 API Server 拥塞下的破窗接入与数据面 DNS 存活，遥测/DaemonSet 强制分批灰度。

## 延伸阅读

- 📎 [AI-24｜运维与治理｜推理训练统一观测与口径校准](./24-llm-infra-observability.md)：DCGM 4.9/4.10 量纲校准、双引擎分位误差与三信号挂死检测。
- 📎 [AI-01｜算力池化与调度｜GPU 算力池化、虚拟化与碎片算术](./01-gpu-pooling-fragmentation.md) 与 [AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额](./02-gang-scheduling-quotas.md)：MIG/MPS 碎片算术与 Kueue 死锁规避。
- 📎 [AI-05｜大规模训练运维｜大规模分布式训练容错](./05-distributed-training-fault-tolerance.md) 与 [AI-06｜大规模训练运维｜掉队节点、降频与静默数据损坏](./06-stragglers-silent-corruption.md)：Flight Recorder 摘除与硬件 SDC 巡检。
- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学](./09-inference-queueing-kv-memory.md)、[AI-10｜在线推理集群｜Prefill 与 Decode 分离部署](./10-prefill-decode-disaggregation.md) 与 [AI-23｜在线推理集群｜投机解码线上化](./23-speculative-decoding-sre.md)：KV 抢占活锁、PD 配比与 MTP 接受率门禁。
- 📎 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流](./13-llm-slo-token-rate-limiting.md) 与 [AI-15｜模型网关与治理｜量化、推理引擎升级与线上质量漂移](./15-quantization-drift-eval-gates.md)：流式 Goodput SLO 与量化评测门禁。

## 参考文献

[1] NVIDIA. XID Errors Deployment Guide & Xid Catalog (Xid 154) [https://docs.nvidia.com/deploy/xid-errors/](https://docs.nvidia.com/deploy/xid-errors/)

[2] NVIDIA. NVML API Reference — `nvmlUtilization_t` [https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html)

[3] NVIDIA. DCGM Documentation — Feature Overview [https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)

[4] NVIDIA. GPU Telemetry — DCGM Exporter [https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)

[5] NVIDIA. DCGM Exporter GitHub Releases (4.9.0 / 4.10.0) [https://github.com/NVIDIA/dcgm-exporter/releases](https://github.com/NVIDIA/dcgm-exporter/releases)

[6] NVIDIA. Multi-Instance GPU (MIG) User Guide [https://docs.nvidia.com/datacenter/tesla/mig-user-guide/](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/)

[7] NVIDIA. CUDA Multi-Process Service (MPS) Documentation [https://docs.nvidia.com/deploy/mps/](https://docs.nvidia.com/deploy/mps/)

[8] Kubernetes Authors. Configure Liveness, Readiness and Startup Probes [https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)

[9] Kubernetes Authors. Pod Lifecycle — Termination of Pods [https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)

[10] Kubernetes SIG Scheduling. Kueue — `waitForPodsReady` [https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)

[11] vLLM Project. Production Metrics [https://docs.vllm.ai/en/stable/usage/metrics/](https://docs.vllm.ai/en/stable/usage/metrics/)

[12] vLLM Project. Sleep Mode [https://docs.vllm.ai/en/stable/features/sleep_mode/](https://docs.vllm.ai/en/stable/features/sleep_mode/)

[13] vLLM Project. `NixlConnector` Usage Guide [https://docs.vllm.ai/en/stable/features/nixl_connector_usage/](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/)

[14] vLLM Project. Engine Arguments [https://docs.vllm.ai/en/stable/configuration/engine_args/](https://docs.vllm.ai/en/stable/configuration/engine_args/)

[15] PyTorch Authors. ProcessGroupNCCL Environment Variables [https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html](https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html)

[16] Meta Llama Team. The Llama 3 Herd of Models (Table 5). arXiv:2407.21783 (2024) [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[17] Anthropic Engineering. A postmortem of three recent issues (2025-09-17) [https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)

[18] OpenAI Status. API, ChatGPT & Sora facing issues — Dec 11, 2024 Post-Mortem [https://status.openai.com/incidents/ctrsv3lwd797](https://status.openai.com/incidents/ctrsv3lwd797)

[19] M. V. Burnashev. Data transmission over a discrete channel with feedback. Random transmission time. Problems of Information Transmission, 12(4):250–265 (1976) [https://www.mathnet.ru/eng/ppi1706](https://www.mathnet.ru/eng/ppi1706)

[20] M. Horstein. Sequential transmission using noiseless feedback. IEEE Trans. Inf. Theory, 9(3):136–143 (1963) [https://doi.org/10.1109/TIT.1963.1057832](https://doi.org/10.1109/TIT.1963.1057832)

[21] NVIDIA Dynamo (`ai-dynamo/dynamo`). Disaggregated Serving & NIXL [https://github.com/ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo)

[22] NVIDIA. Health Validation — `gpu_xid_154` Node Check [https://docs.nvidia.com/health-validation/](https://docs.nvidia.com/health-validation/)

---

上一篇：[AI-24｜运维与治理｜推理训练统一观测与口径校准：DCGM/Prometheus/Grafana 与 vLLM/SGLang 指标对齐](./24-llm-infra-observability.md) · [目录](./README.md)
