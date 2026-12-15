# AI-22｜索引｜AI 基础设施可靠性算术速查：池化、ETTR、KV 显存与成本公式

> **一句话**：全书核心算式收成五组、28 个子命令，全部封装在 `tools/arith.py` 中，并保留 `run NN` 入口直调全书 25 篇正文（`calc/01..20.py` 与扩展专题 `calc/23..27.py`）完整仿真；每条公式均写明出处、成立前提、失效边界以及一行可复跑的精确命令。
>
> 🎯 **这篇文档解决什么问题**：评审 GPU 平台、分布式训练、在线推理与 Agent 系统时，常见五类反直觉算术陷阱。64 节点 × 8 卡集群在 37.5% 分配率下尚余 320 张空卡，按 `spread` 打散后整机 8 卡可用数为 0；万卡训练中 1 张卡慢 25% 每天白耗 48,000 卡时，1 小时 MTBI 下同步落盘（60 s）令 ETTR 跌至 76.74%；单条输出从 512 拉长到 4,000 Token（7.8 倍），KV 显存面积扩大 18.5 倍（110.76 GiB·s）；语义缓存命中率 35%、纠错代价 50 倍时，误召回率达 2.00% 净收益即归零；20 轮 Agent 累计输入 135,000 Token，是末轮的 11.74 倍。
>
> 使用方式：第 1–5 章按五阶段列公式、出处、失效前提与真实输出；第 6 章列脚本签名、全书 25 篇 `calc/NN.py` 委托表、精度口径对账与五类误算陷阱；评审核对直接翻到第 7 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **碎片与切分吞掉标称之外的物理算力**：64 节点 × 8 卡集群占用 192 张单卡（分配率 37.5%）时，`spread` 令整机 8 卡碎片率达 100.00%（0 台整机可用），`binpack` 降至 0.00%（40 台可用）[[1]](https://www.usenix.org/conference/atc23/presentation/weng)；H100 80 GB 的 7×8 物理切片互质[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)[[3]](https://www.nvidia.com/en-us/data-center/h100/)，`3×2g.20gb` 会同时闲置 14.3% SM 与 25.0% 带宽（837.5 GB/s）。
- **同步屏障把单点小异常放大成全集群折损**：参考 Llama 3 405B 的 16,384 卡集群规模[[7]](https://arxiv.org/abs/2407.21783)（实测 54 天 419 次非计划中断），即便按保守节点年失效率 15% 算，MTBI 也仅 28.52 小时；万卡出现 1 张慢 25% 的掉队卡，每天空转 48,000 卡时；1 小时 MTBI 下把存盘阻塞从 60 s 压到异步快照 2 s，ETTR 由 76.74% 升至 91.67%[[9]](https://doi.org/10.1145/361147.361115)[[10]](https://doi.org/10.1016/j.future.2004.11.016)。
- **推理瓶颈由 Roofline 拐点与二次 KV 面积锚定**：4×H100 SXM（BF16 3,956 TFLOPS、13.4 TB/s）硬件拐点 295.2 FLOP/B[[3]](https://www.nvidia.com/en-us/data-center/h100/)；Llama 3.1 70B（TP=4）净余 KV 池 140.58 GiB（4K 并发硬上限 112）[[7]](https://arxiv.org/abs/2407.21783)[[13]](https://arxiv.org/abs/2309.06180)；长尾输出按 $`O(L_{\text{out}}^2)`$ 膨胀面积，而输入输出比漂移直接改写 PD 分离配比[[15]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)[[16]](https://arxiv.org/abs/2311.18677)。
- **网关容灾、门禁统计与语义缓存各有隐性折损**：三项流式不良率 0.2%、0.3%、0.1% 的 Boole 联合上界达 0.600%[[19]](https://sre.google/workbook/implementing-slos/)；双商 99.5% 理论主备 99.9975%，计入 5% 兼容折损跌至 99.9726%；纠错代价 50 倍时，2.00% 误召回即抹平语义缓存全部净收益[[21]](https://arxiv.org/abs/2403.02694)。
- **Agent 成本二次增长，单价由有效 Goodput 决定**：单步 98% 成功率串行 10 步无重试端到端仅 81.71%，加 1 次独立重试升至 99.60%[[22]](https://www.anthropic.com/research/building-effective-agents)；20 轮 Agent 累计输入 135,000 Token（末轮 11.74 倍）[[23]](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)；4.00 USD/GPU-h 下有效吞吐从 200 提到 2,400 tok/s/GPU，百万 Token 成本由 5.5556 降至 0.4630 USD。

全书四维映射：算力与拓扑对应 `frag`、`mig`、`deadlock`、`drf`、`allreduce`、`mtbi` 与 `pp_bubble`；时延与显存对应 `kv_tok`、`kv_pool`、`kv_area`、`roofline`、`pd_ratio`、`kv_xfer`、`prefix_breakeven` 与 `warmpool`；正确性与韧性对应 `straggler`、`daly`、`restore_storm`、`rollout_bubble`、`slo_union`、`failover`、`samplesize`、`agent_chain` 与 `dr_rpo`；效能与经济性对应 `spot`、`semcache`、`agent_quad` 与 `cost_1m`。

![五组 28 个子命令覆盖 AI 基础设施全栈可靠性算术](assets/22-ai-arithmetic/fig-01.svg)

| 章 | 公式组 | 子命令 | 回答的线上问题 | 对应正文篇 |
|---|---|---|---|---|
| 1 | 池化、成组与潮汐 | `frag` `mig` `deadlock` `drf` `allreduce` `spot` | 碎片搁浅、切分折损、成组死锁与 Spot 盈亏 | [AI-01](./01-gpu-pooling-fragmentation.md) – [AI-04](./04-train-infer-colocation.md) |
| 2 | 训练、木桶与 ETTR | `mtbi` `straggler` `pp_bubble` `daly` `restore_storm` `rollout_bubble` | 中断间隔、慢卡损耗、最优周期与恢复风暴 | [AI-05](./05-distributed-training-fault-tolerance.md) – [AI-08](./08-training-data-pipeline-posttrain.md) |
| 3 | 在线推理与 PD 分离 | `kv_tok` `kv_pool` `kv_area` `roofline` `pd_ratio` `kv_xfer` `prefix_breakeven` `warmpool` | 并发上限、PD 配比、卸载盈亏与热池余量 | [AI-09](./09-inference-queueing-kv-memory.md) – [AI-12](./12-model-weight-distribution-scaling.md) |
| 4 | 网关、SLO 与治理 | `slo_union` `failover` `samplesize` `semcache` | 联合预算、切商兼容折损、门禁样本与缓存拐点 | [AI-13](./13-llm-slo-token-rate-limiting.md) – [AI-16](./16-semantic-cache-structured-output.md) |
| 5 | Agent 与单位经济 | `agent_chain` `agent_quad` `cost_1m` `dr_rpo` | 链式衰减、二次 Token、百万单价与跨区 RPO | [AI-17](./17-multimodal-serving-pipelines.md) – [AI-20](./20-gpu-fleet-capacity-planning.md) |

## 第 1 章 · 算力池化、成组调度与潮汐算术

GPU 集群的算力流失往往始于调度落地之前：打散碎片、切分互质、无成组死锁、单维饥饿、跨机带宽悬崖与 Spot 重算损耗直接决定可用基盘。

### 1.1 整机 8 卡碎片率（`frag`）

$$F_8 = \frac{G_{\text{free}} - N_{\text{full}} \cdot g}{G_{\text{free}}}, \qquad G_{\text{free}} = N \cdot g - G_{\text{busy}}$$

出处：Weng 等人的 FGD 论文（USENIX ATC 2023）刻画了共享 GPU 集群大量空卡因碎片无法调度整机请求的搁浅现象[[1]](https://www.usenix.org/conference/atc23/presentation/weng)；正文见 [AI-01](./01-gpu-pooling-fragmentation.md) 第 4.1–4.2 节。

适用条件：同构 $`N`$ 节点 × $`g`$ 卡集群且已占卡均为单卡任务；`spread` 先均摊铺满各节点，`binpack` 先填满整机。真实集群的 2/4 卡混合到达、随机离去与 CPU 搁浅见 AI-01 第 4.3 节动态仿真。

```text
$ python3 tools/arith.py frag 64 8 192 spread
policy=spread, free=320, ideal_8gpu=40, avail_8gpu=0, unsched=320, F8=100.00%
$ python3 tools/arith.py frag 64 8 192 binpack
policy=binpack, free=320, ideal_8gpu=40, avail_8gpu=40, unsched=0, F8=0.00%
$ python3 tools/arith.py frag 64 8 64 spread
policy=spread, free=448, ideal_8gpu=56, avail_8gpu=0, unsched=448, F8=100.00%
```

64 节点集群放进 64 个单卡任务（分配率 12.5%），`spread` 就让 448 张空卡的 8 卡碎片率达到 100.00%；192 张忙卡（37.5%）在 `binpack` 下仍保留全部 40 台整机。

### 1.2 MIG 7×8 切分折损（`mig`）

$$U_{\text{SM}} = \frac{n \cdot s_{\text{SM}}}{7}, \qquad U_{\text{HBM}} = \frac{n \cdot \lfloor M_{\text{inst}} / 10 \rfloor}{8}, \qquad \text{BW}_{\text{lost}} = \text{BW}_{\text{peak}} \cdot (1 - U_{\text{HBM}})$$

出处：NVIDIA MIG 架构定义 7 个 SM 切片与 8 个显存切片[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)，H100 80 GB 显存带宽标称 3,350 GB/s[[3]](https://www.nvidia.com/en-us/data-center/h100/)；正文见 [AI-01](./01-gpu-pooling-fragmentation.md) 第 2.1–2.2 节。

适用条件：A100/H100 80 GB 的 7×8 硬件切片几何（默认 `bw_gbs=3350.0`，算 A100 SXM 时第 6 参数传 `2039.0`）。混切须满足物理槽位对齐，重配需清空整卡容器。

```text
$ python3 tools/arith.py mig 7 1 10
SM=7/7 (100.0%), HBM=7/8 (87.5%), lost_BW=418.8 GB/s
$ python3 tools/arith.py mig 3 2 20
SM=6/7 (85.7%), HBM=6/8 (75.0%), lost_BW=837.5 GB/s
$ python3 tools/arith.py mig 2 3 40
SM=6/7 (85.7%), HBM=8/8 (100.0%), lost_BW=0.0 GB/s
$ python3 tools/arith.py mig 1 7 80
SM=7/7 (100.0%), HBM=8/8 (100.0%), lost_BW=0.0 GB/s
```

7 与 8 互质使 `3×2g.20gb` 在上述四档对称切分中折损最重（唯一同时闲置 14.3% SM 与 25.0% 显存带宽，即 837.5 GB/s；另若切为 `4×1g.20gb` 则 SM 闲置高达 42.9%）；`7×1g.10gb` 满用 SM 但失 418.8 GB/s；`2×3g.40gb` 满用 8 个显存切片（失 0.0 GB/s），仍闲置 14.3% SM。

![MIG 切分在 3×2g.20gb 时闲置 14.3% SM 与 25.0% 带宽](assets/22-ai-arithmetic/fig-02.svg)

### 1.3 无成组调度死锁概率（`deadlock`）

$$P_{\text{deadlock}}(c, k) = \frac{\sum_{x=c-k+1}^{k-1} \binom{k}{x}\binom{k}{c-x}}{\binom{2k}{c}}, \qquad k \le c < 2k$$

出处：Kubernetes KEP-4671 阐述逐 Pod 调度引发的成组循环等待[[4]](https://github.com/kubernetes/enhancements/tree/master/keps/sig-scheduling/4671-gang-scheduling)；组合概率推导见 [AI-02](./02-gang-scheduling-quotas.md) 第 1.2 节。

适用条件：$`c`$ 节点集群并发到达两个各需 $`k`$ 节点的作业，调度器无偏随机交错绑定；区间 $`k \le c < 2k`$ 外返回 0.00%（$`c = k`$ 时死锁概率达到峰值 $`1 - 2/\binom{2k}{k}`$，如 $`c=k=4`$ 为 97.14%）。严格单线程 FIFO 绑定概率更低，但多控制器并发调谐时会逼近本式。

```text
$ python3 tools/arith.py deadlock 6 4
P(deadlock) = 57.14% (combinatorial draws = 28)
$ python3 tools/arith.py deadlock 10 6
P(deadlock) = 54.55% (combinatorial draws = 66)
$ python3 tools/arith.py deadlock 14 8
P(deadlock) = 53.33% (combinatorial draws = 120)
```

6 节点集群并发提交两个 4 节点作业，28 种组合有 16 种互锁（57.14%），48 张 GPU 全空转；14 节点并发两个 8 节点作业，死锁概率仍为 53.33%。

### 1.4 主导资源公平份额（`drf`）

$$s_i = \max\left(\frac{r_{i,\text{GPU}}}{C_{\text{GPU}}},\; \frac{r_{i,\text{CPU}}}{C_{\text{CPU}}},\; \frac{r_{i,\text{Mem}}}{C_{\text{Mem}}}\right)$$

出处：Ghodsi 等人（USENIX NSDI 2011）提出 Dominant Resource Fairness[[5]](https://www.usenix.org/legacy/events/nsdi11/tech/techAbstracts.html#Ghodsi)；正文见 [AI-02](./02-gang-scheduling-quotas.md) 第 3.1–3.3 节。

适用条件：按任务在 GPU / CPU / 内存三维中的最大占比排序。Kueue DRS 与 Volcano DRF 在共享借用池权重归一上存在分歧（AI-02 第 3.3 节），且本式不含弹性训练 Goodput 边际递减。

```text
$ python3 tools/arith.py drf 8 64 512 4 16 128
dominant=GPU (50.00%), shares=GPU:50.00%, CPU:25.00%, Mem:25.00%
$ python3 tools/arith.py drf 8 64 512 1 32 128
dominant=CPU (50.00%), shares=GPU:12.50%, CPU:50.00%, Mem:25.00%
$ python3 tools/arith.py drf 8 64 512 2 8 384
dominant=Mem (75.00%), shares=GPU:25.00%, CPU:12.50%, Mem:75.00%
```

8 卡 / 64 核 / 512 GiB 节点上，只按 GPU 配额核算会放任第二、三类任务率先吃干 50.00% CPU 或 75.00% 内存，导致剩余空卡无法被调度。

### 1.5 Ring AllReduce 跨互联耗时（`allreduce`）

$$V_{\text{ring}} = 2\cdot\frac{N-1}{N}\cdot M_{\text{GB}}, \qquad T = \frac{V_{\text{ring}}}{\text{BW}_{\text{uni}}}$$

出处：Ring AllReduce 带宽下界结合 H100 单向 NVLink 4.0（450 GB/s）与 400 Gbps RDMA（50 GB/s）规格[[3]](https://www.nvidia.com/en-us/data-center/h100/)[[24]](https://aws.amazon.com/ec2/instance-types/p5/)；正文见 [AI-03](./03-topology-aware-placement.md) 第 1.3 节与第 2.1 节。

适用条件：大消息带宽主导区下界，内部将二进制 GiB 换算为十进制 GB；不含小消息跳数延迟与 PFC 拥塞抖动。

```text
$ python3 tools/arith.py allreduce 1.0 8 450 50
ring_vol=1.879 GB, NVLink=4.18 ms, RDMA=37.58 ms (ratio=9.00x)
$ python3 tools/arith.py allreduce 1.0 8 450 25
ring_vol=1.879 GB, NVLink=4.18 ms, RDMA=75.16 ms (ratio=18.00x)
$ python3 tools/arith.py allreduce 4.0 16 450 50
ring_vol=8.053 GB, NVLink=17.90 ms, RDMA=161.06 ms (ratio=9.00x)
```

8 卡同步 1.0 GiB 梯度（每卡流量 1.879 GB），机内 NVLink 仅 4.18 ms，跨机走 400G RDMA 放大 9.00 倍至 37.58 ms，跨 Rail 2:1 过订阅再翻倍至 75.16 ms（18.00 倍）。

### 1.6 Spot 有效算力与盈亏平衡（`spot`）

$$\text{ETTR}_{\text{spot}} = \frac{\tau_{\text{ckpt}}}{(M + R)\left(e^{\tau_{\text{ckpt}}/M} - 1\right)}, \qquad P_{\text{eff}} = \frac{P_{\text{spot}}}{\text{ETTR}_{\text{spot}}}, \qquad \text{Saving} = 1 - \frac{P_{\text{eff}}}{P_{\text{od}}}$$

出处：AWS EC2 Spot 中断通知给出 2 分钟最佳努力预警窗口[[6]](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)；泊松中断更新回报盈亏模型见 [AI-04](./04-train-infer-colocation.md) 第 2.2–2.3 节。

适用条件：泊松抢占平均运行间隔 $`M`$、检查点周期 $`\tau_{\text{ckpt}}`$、重启开销 $`R`$，忽略写盘阻塞（$`\tau_{\text{ckpt}} \ll M`$ 时退化为 $`M/(M + 0.5\tau_{\text{ckpt}} + R)`$）。多节点紧耦合训练的等效 MTBF 随节点数 $`K`$ 缩为 $`1/K`$，密集抢占下 Spot 有效单价会反超按需。

```text
$ python3 tools/arith.py spot 4.0 1.4 6.0 15 3
ETTR=97.12%, eff_spot=$1.441/GPU-h, saving=63.96%
$ python3 tools/arith.py spot 4.0 1.4 2.0 30 5
ETTR=84.50%, eff_spot=$1.657/GPU-h, saving=58.58%
$ python3 tools/arith.py spot 4.0 1.4 1.0 30 10
ETTR=66.06%, eff_spot=$2.119/GPU-h, saving=47.02%
```

标价 65% 折扣（4.00 vs 1.40 USD/GPU-h）下，MTBF 6 h 时真实省 63.96%；MTBF 跌至 1 h 且存盘 30 min、重启 10 min 时，ETTR 降至 66.06%，有效单价涨至 2.119 USD/GPU-h。

## 第 2 章 · 分布式训练可靠性、木桶效应与 ETTR 算术

大规模同步训练是一条强同步时钟链：故障频率随卡数线性飙高、单慢卡钉死全局步长，而存盘、重启与后训练长尾则持续蚕食 ETTR。

### 2.1 集群故障间隔 MTBI（`mtbi`）

$$N_{\text{node}} = \frac{G}{g}, \qquad \text{MTBI}_{\text{h}} = \frac{8760}{N_{\text{node}} \cdot \text{AFR}_{\text{node}}}$$

出处：Meta Llama 3 405B 报告在 16,384 张 H100 上 54 天记录 419 次非计划中断[[7]](https://arxiv.org/abs/2407.21783)；正文见 [AI-05](./05-distributed-training-fault-tolerance.md) 第 1.2 节。

适用条件：假设节点故障独立服从齐次泊松过程（1 年 8,760 h）。上线磨合期柠檬节点群发或机柜供电/交换机共因中断会令短窗口中断频率高于本均值。

```text
$ python3 tools/arith.py mtbi 16384 8 0.15
nodes=2048, MTBI=28.52 h (1710.9 min)
$ python3 tools/arith.py mtbi 16384 8 0.30
nodes=2048, MTBI=14.26 h (855.5 min)
$ python3 tools/arith.py mtbi 1024 8 0.15
nodes=128, MTBI=456.25 h (27375.0 min)
```

节点 AFR 同为 15%，千卡（128 节点）每 456.25 h 断一次，扩到 16,384 卡（2,048 节点）缩至 28.52 h；AFR 翻倍至 30% 时仅 14.26 h。

### 2.2 单慢卡同步步膨胀（`straggler`）

$$T_{\text{new}} = T_0 (1 + s), \qquad W_{\text{ratio}} = \frac{s}{1 + s}, \qquad \text{Loss}_{\text{GPU-h/d}} = G \cdot 24 \cdot W_{\text{ratio}}$$

出处：Llama 3 405B 报告记录单颗掉队卡即可拖慢数千张 GPU，且常表现为正常但缓慢的通信[[7]](https://arxiv.org/abs/2407.21783)；正文见 [AI-06](./06-stragglers-silent-corruption.md) 第 1.2 节与第 2.3 节。

适用条件：每步末尾强同步屏障，慢卡拖慢比例为确定性常数 $`s`$。背景存在重尾抖动时，慢 10% 的弱掉队卡会被次序统计量掩盖（AI-06 第 1.3 节），但慢 20%–25% 的持续降频会稳态抬高全群步长。

```text
$ python3 tools/arith.py straggler 10000 1.0 0.25
step=1.250 s, waste=20.00%, wasted=48,000.0 GPU-h/day
$ python3 tools/arith.py straggler 10000 1.0 0.10
step=1.100 s, waste=9.09%, wasted=21,818.2 GPU-h/day
$ python3 tools/arith.py straggler 16384 1.0 0.20
step=1.200 s, waste=16.67%, wasted=65,536.0 GPU-h/day
```

万卡集群中 1 张卡慢 25%，每步由 1.000 s 拖到 1.250 s，日废 48,000.0 卡时（等价 2,000 张卡空转一整天）；16,384 卡慢 20% 日废 65,536.0 卡时。

### 2.3 1F1B 流水线气泡传导（`pp_bubble`）

$$B_{\text{ideal}} = \frac{p - 1}{p - 1 + m}, \qquad B_{\text{slow}} = 1 - \frac{m}{(p - 1) + m(1 + s)}$$

出处：Narayanan 等人的 Megatron-LM 论文刻画了 1F1B 流水线气泡与微批数 $`m`$ 的关系[[8]](https://arxiv.org/abs/2104.04473)；单慢 Stage 拉伸模型见 [AI-06](./06-stragglers-silent-corruption.md) 第 2.1 节。

适用条件：$`p`$ 级 1F1B 流水线、$`m`$ 个等长微批，脚本采用精确总时间分母 $`p-1+m`$；$`B_{\text{slow}}`$ 按末级慢 Stage 给出有效吞吐折损上界（首级或中段慢 Stage 因起停重叠实测略低，位置敏感度见 `calc/06.py`）。Interleaved 1F1B 可压缩理想起停气泡，但无法消除稳态瓶颈 Stage 的背压拉伸。

```text
$ python3 tools/arith.py pp_bubble 8 32 0.0
ideal_bubble=17.95%, slow_stage_bubble=17.95%
$ python3 tools/arith.py pp_bubble 8 32 0.25
ideal_bubble=17.95%, slow_stage_bubble=31.91%
$ python3 tools/arith.py pp_bubble 8 16 0.25
ideal_bubble=30.43%, slow_stage_bubble=40.74%
```

8 级流水线配 32 微批，理想气泡 17.95%，单 Stage 慢 25% 令气泡跳至 31.91%；微批压到 16 时，慢 Stage 把气泡推高至 40.74%。

### 2.4 Young-Daly 最优检查点周期与 ETTR（`daly`）

$$\tau^* = \sqrt{2\,\delta\,M}, \qquad \text{ETTR} = 1 - \left(\frac{\delta}{\tau^*} + \frac{\tau^*}{2M} + \frac{R}{M}\right)$$

出处：Young（1974）推导出经典一阶最优间隔[[9]](https://doi.org/10.1145/361147.361115)，Daly（2006）给出含重启与高阶校正的更新回报公式[[10]](https://doi.org/10.1016/j.future.2004.11.016)；正文见 [AI-07](./07-checkpoint-orchestration-ettr.md) 第 1.1–1.3 节。

适用条件：存盘阻塞 $`\delta`$、故障间隔 $`M`$ 与重启 $`R`$ 均用秒。本式用线性减法 $`1-w`$ 做一阶近似，误差随总损耗 $`w = \sqrt{2\delta/M} + R/M`$ 的二次项增长；当 $`\delta > 0.05M`$ 或总损耗 $`w`$ 超过 20% 时（如 $`M=0.5\text{ h}`$、$`\delta=60\text{ s}`$、$`R=180\text{ s}`$ 时一阶减法 64.18% 较 `calc/07.py` 精确解 69.09% 偏低约 4.9 个百分点），需改用 `calc/07.py` 中的 Daly 高阶精确解。

```text
$ python3 tools/arith.py daly 2.0 3600 180
tau*=120.0 s (2.00 min), ETTR=91.67%
$ python3 tools/arith.py daly 60.0 3600 180
tau*=657.3 s (10.95 min), ETTR=76.74%
$ python3 tools/arith.py daly 300.0 10800 300
tau*=2545.6 s (42.43 min), ETTR=73.65%
$ python3 tools/arith.py daly 2.0 10800 180
tau*=207.8 s (3.46 min), ETTR=96.41%
```

重启 180 s 时，MTBI 扫过 0.5 h、1 h、2 h、4 h、8 h、12 h，异步内存快照（$`\delta = 2\text{ s}`$）ETTR 依次为 85.29%、91.67%、95.14%、97.08%、98.20%、98.62%，而同步落盘（$`\delta = 60\text{ s}`$）跌至 64.18%、76.74%、84.59%、89.62%、92.92%、94.31%，在 1 h 处相差 14.93 个百分点。

![同步落盘在小时级 MTBI 下令 ETTR 跌至 76.74%](assets/22-ai-arithmetic/fig-03.svg)

### 2.5 全集群检查点恢复读风暴（`restore_storm`）

$$S_{\text{GB}} = S_{\text{GiB}} \cdot \frac{1024^3}{10^9}, \qquad T_{\text{restore}} = \frac{S_{\text{GB}}}{\text{BW}_{\text{agg}}}$$

出处：全集群并行存储恢复带宽下界模型，见 [AI-07](./07-checkpoint-orchestration-ettr.md) 第 3.1–3.3 节。

适用条件：输入总读取检查点量（GiB）与存储聚合读带宽（GB/s）。若数据并行各副本重复拉盘而无单副本读取 + RDMA 树状广播，传出量会乘以 DP 倍数；元数据打开排队亦未计入本下界。

```text
$ python3 tools/arith.py restore_storm 4096 200
size=4398.0 GB, restore_time=21.99 s (0.37 min)
$ python3 tools/arith.py restore_storm 4096 50
size=4398.0 GB, restore_time=87.96 s (1.47 min)
$ python3 tools/arith.py restore_storm 10240 200
size=10995.1 GB, restore_time=54.98 s (0.92 min)
```

4 TiB（4,398.0 GB）检查点在 200 GB/s 下仅 21.99 s；并发限流把带宽压到 50 GB/s 时拖到 87.96 s，直接拉高 `daly` 中的重启开销 $`R`$；10 TiB 检查点在 200 GB/s 下需 54.98 s。

### 2.6 同步后训练长尾 Rollout 气泡（`rollout_bubble`）

$$\text{ratio} = \frac{L_{\max}}{L_{\text{mean}}}, \qquad \text{Idle}_{\text{rollout}} = 1 - \frac{L_{\text{mean}}}{L_{\max}}$$

出处：Kimi k1.5 报告揭示同步强化学习生成阶段受长尾轨迹牵制并提出 Partial Rollouts 截断[[11]](https://arxiv.org/abs/2501.12599)；正文见 [AI-08](./08-training-data-pipeline-posttrain.md) 第 3.1–3.3 节。

适用条件：同步 On-Policy 批次内并行生成 $`N`$ 条轨迹，全员收齐后再更新参数，且步时与输出长度成正比。实际解码末期随批大小缩小 ITL 略降，但 $`L_{\max}/L_{\text{mean}}`$ 达 8×–16× 时空转气泡仍超 85%。

```text
$ python3 tools/arith.py rollout_bubble 64 512 4096
N=64, max/mean=8.00x, rollout_idle=87.50%
$ python3 tools/arith.py rollout_bubble 64 512 8192
N=64, max/mean=16.00x, rollout_idle=93.75%
$ python3 tools/arith.py rollout_bubble 64 1024 2048
N=64, max/mean=2.00x, rollout_idle=50.00%
```

64 条轨迹均值 512、最长 4,096（8.00×）时空等高达 87.50%；最长 8,192（16.00×）达 93.75%；Partial Rollout 截断到 2,048 后气泡压回 50.00%。

## 第 3 章 · 在线推理 KV 显存、Roofline 与 PD 分离算术

在线 LLM 推理把显存状态与算力屋顶锁在一起：每个活跃请求按输出长度二次吃掉 KV 池，同时 Decode 始终停在 Roofline 带宽斜坡。

### 3.1 单 Token KV 显存占用（`kv_tok`）

$$m_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b_{\text{dtype}}$$

出处：PagedAttention 建立了 Token 块级 KV 显存模型[[13]](https://arxiv.org/abs/2309.06180)，Llama 3.1 70B 参数（$`L=80`$、$`n_{\text{kv}}=8`$、$`d_h=128`$）出自 Llama 3 报告[[7]](https://arxiv.org/abs/2407.21783)；正文见 [AI-09](./09-inference-queueing-kv-memory.md) 第 3.1 节。

适用条件：标准 MHA / GQA / MQA 架构（BF16 取 2 B，FP8 取 1 B）。采用 MLA 压缩潜向量或滑动窗口注意力的架构不适用本式。

```text
$ python3 tools/arith.py kv_tok 80 8 128 2
KV/token = 327,680 B = 320.0 KiB/tok
$ python3 tools/arith.py kv_tok 80 8 128 1
KV/token = 163,840 B = 160.0 KiB/tok
$ python3 tools/arith.py kv_tok 80 64 128 2
KV/token = 2,621,440 B = 2560.0 KiB/tok
```

Llama 3.1 70B 借助 8 组 GQA 把 BF16 单 Token 压到 320.0 KiB（较 64 头 MHA 的 2,560.0 KiB 省 8 倍），FP8 KV 再减半到 160.0 KiB。

### 3.2 净余 KV 池与并发上限（`kv_pool`）

$$\text{KV}_{\text{total}} = \text{TP} \cdot \left(B_{\text{gpu}} - \frac{W}{\text{TP}} - O_{\text{gpu}}\right), \qquad T_{\max} = \left\lfloor \frac{\text{KV}_{\text{total}} \cdot 2^{20}}{m_{\text{KiB}}} \right\rfloor$$

出处：PagedAttention 池化模型[[13]](https://arxiv.org/abs/2309.06180)与 4×H100 对账；正文见 [AI-09](./09-inference-queueing-kv-memory.md) 第 3.2 节与 [AI-15](./15-quantization-drift-eval-gates.md) 第 1.1 节。

适用条件：容量统一用 GiB（`72.0` = 80 GiB × 0.90，`4.0` 为激活/CUDA Graph/NCCL 预留），且需满足 $`\text{TP} \le n_{\text{kv}}`$（KV 头无跨卡复制；若 $`\text{TP} > n_{\text{kv}}`$ 则有效唯一 Token 上限需除以复制倍数 $`\text{TP}/n_{\text{kv}}`$）。口径差异：`tools/arith.py kv_pool` 传入两位小数 `131.42` GiB 得 `460,652` Token，而 `calc/09.py` 用精确参数量 $`70{,}553{,}706{,}496 \times 2 / 2^{30}`$ 得 `460,663`（差 11 Token，4K 并发均为 112、16K 均为 28）。

```text
$ python3 tools/arith.py kv_pool 131.42 4 72.0 4.0 320
w/GPU=32.85 GiB, kv/GPU=35.15 GiB, total_KV=140.58 GiB, max_tok=460,652, conc@4K=112, conc@16K=28
$ python3 tools/arith.py kv_pool 131.42 4 72.0 4.0 160
w/GPU=32.85 GiB, kv/GPU=35.15 GiB, total_KV=140.58 GiB, max_tok=921,305, conc@4K=224, conc@16K=56
$ python3 tools/arith.py kv_pool 65.71 4 72.0 4.0 160
w/GPU=16.43 GiB, kv/GPU=51.57 GiB, total_KV=206.29 GiB, max_tok=1,351,942, conc@4K=330, conc@16K=82
```

FP8 KV 把 4K 并发从 112 翻倍到 224；权重同步量化到 FP8（65.71 GiB）后净余 KV 池扩到 206.29 GiB，4K 并发升至 330。

### 3.3 单请求二次 KV 显存时间面积（`kv_area`）

$$A_{\text{KV}} = m_{\text{GiB}} \cdot t_{\text{ITL}} \cdot \left(S_{\text{in}} L_{\text{out}} + \frac{L_{\text{out}}(L_{\text{out}} + 1)}{2}\right), \qquad M_{\text{peak}} = m_{\text{GiB}} (S_{\text{in}} + L_{\text{out}})$$

出处：Orca（OSDI 2022）刻画自回归逐 Token 演化[[12]](https://www.usenix.org/conference/osdi22/presentation/yu)；二次面积推导见 [AI-09](./09-inference-queueing-kv-memory.md) 第 1.3 节。

适用条件：稳态恒定 $`t_{\text{ITL}}`$，忽略短时 Prefill 面积。池满触发 RECOMPUTE / SWAP 后 $`t_{\text{ITL}}`$ 与驻留同步拉长，实际面积呈超二次膨胀并诱发亚稳态崩塌（AI-09 第 4.2 节）。

```text
$ python3 tools/arith.py kv_area 1024 512 0.03 320
peak_KV=0.469 GiB, KV_area=6.00 GiB*s
$ python3 tools/arith.py kv_area 1024 1000 0.03 320
peak_KV=0.618 GiB, KV_area=13.96 GiB*s
$ python3 tools/arith.py kv_area 1024 2000 0.03 320
peak_KV=0.923 GiB, KV_area=37.07 GiB*s
$ python3 tools/arith.py kv_area 1024 4000 0.03 320
peak_KV=1.533 GiB, KV_area=110.76 GiB*s
```

输出从 512 增至 4,000（7.8 倍）时，峰值显存仅从 0.469 升到 1.533 GiB（3.27 倍），但 KV 面积从 6.00 升至 110.76 GiB·s（18.5 倍）。

![输出增至 7.8 倍时，单请求 KV 显存面积扩大 18.5 倍](assets/22-ai-arithmetic/fig-05.svg)

### 3.4 硬件算术强度拐点（`roofline`）

$$I_{\text{ridge}} = \frac{\text{Compute}_{\text{TFLOPS}}}{\text{BW}_{\text{TB/s}}} \quad (\text{FLOP/Byte})$$

出处：NVIDIA H100 规格（单卡 BF16 989 TFLOPS、FP8 1,979 TFLOPS、3.35 TB/s）[[3]](https://www.nvidia.com/en-us/data-center/h100/)与 Sarathi-Serve / Splitwise 两阶段刻画[[14]](https://www.usenix.org/conference/osdi24/presentation/agrawal)[[16]](https://arxiv.org/abs/2311.18677)；正文见 [AI-09](./09-inference-queueing-kv-memory.md) 第 2.1–2.2 节。

适用条件：理论稠密峰值除以标称 HBM 带宽；计入 50% MFU 与 70% 带宽利用率后，4×H100 有效拐点约 210.9 FLOP/B。

```text
$ python3 tools/arith.py roofline 3956 13.4
ridge_point = 295.2 FLOP/B
$ python3 tools/arith.py roofline 1979 3.35
ridge_point = 590.7 FLOP/B
$ python3 tools/arith.py roofline 312 2.0
ridge_point = 156.0 FLOP/B
```

4×H100 BF16 拐点在 295.2 FLOP/B。对照 `calc/09.py` 实算工作点（70B TP=4，$`S_{\text{ctx}}=4{,}096`$）：Decode 在 `B=1`、`B=32`、`B=64`、`B=112` 的算术强度仅 1.1、26.4、42.8、58.4 FLOP/B（对应 8.8、224.7、370.9、514.3 TFLOPS），撑满并发仍停在带宽斜坡；Prefill 分块 512 与 4,096 分别达 513.8 与 4,211.8 FLOP/B（1,875.8 与 1,965.0 TFLOPS），进入算力受限区。

![4×H100 拐点在 295.2 FLOP/B，Decode 停在带宽斜坡](assets/22-ai-arithmetic/fig-04.svg)

### 3.5 最优 Prefill:Decode 实例配比（`pd_ratio`）

$$\frac{N_P}{N_D} = \frac{S_{\text{in}} / r_P}{L_{\text{out}} / r_D}, \qquad \phi_P = \frac{N_P / N_D}{1 + N_P / N_D}, \qquad \phi_D = 1 - \phi_P$$

出处：DistServe（OSDI 2024）与 Splitwise（ISCA 2024）[[15]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)[[16]](https://arxiv.org/abs/2311.18677)；正文见 [AI-10](./10-prefill-decode-disaggregation.md) 第 2.1–2.2 节。

适用条件：$`r_P`$、$`r_D`$ 为各自守住 SLO 的单实例有效吞吐，假设输入输出比稳定且未跳算前缀。昼夜比例漂移会令静态切分一侧满载、另一侧空转，需预留 Flex 实例。

```text
$ python3 tools/arith.py pd_ratio 4096 512 9718 2443
P:D=2.011, P_share=66.8%, D_share=33.2%
$ python3 tools/arith.py pd_ratio 16384 512 9718 2443
P:D=8.044, P_share=88.9%, D_share=11.1%
$ python3 tools/arith.py pd_ratio 1024 1024 9718 2443
P:D=0.251, P_share=20.1%, D_share=79.9%
```

4,096/512 场景下 P 池占 66.8%；16K 长输入下 P 池升至 88.9%；1,024/1,024 均衡对话下 D 池反占 79.9%。

### 3.6 跨互联 KV Cache 传输耗时（`kv_xfer`）

$$V_{\text{GB}} = V_{\text{GiB}} \cdot \frac{1024^3}{10^9}, \qquad T_{\text{xfer,ms}} = \frac{V_{\text{GB}}}{\text{BW}_{\text{eff}}} \cdot 1000$$

出处：DistServe 与 Mooncake（FAST 2025）[[15]](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)[[17]](https://www.usenix.org/conference/fast25/presentation/qin)；正文见 [AI-10](./10-prefill-decode-disaggregation.md) 第 3.1–3.3 节。

适用条件：纯带宽传输下界。口径差异：`tools/arith.py kv_xfer 5.0 170.0` 输出 `31.58 ms`，`calc/10.py` 额外叠加 0.5 ms 控制面握手得 `32.1 ms`；多对一扇入拥塞退化见 AI-10 第 3.3 节。

```text
$ python3 tools/arith.py kv_xfer 5.0 170.0
size=5.37 GB, xfer_time=31.58 ms
$ python3 tools/arith.py kv_xfer 5.0 40.0
size=5.37 GB, xfer_time=134.22 ms
$ python3 tools/arith.py kv_xfer 20.0 170.0
size=21.47 GB, xfer_time=126.32 ms
```

16K 70B BF16（5.0 GiB = 5.37 GB）走 4×400G Rail RDMA（170 GB/s）仅 31.58 ms；落到单卡 400G（40 GB/s）则升至 134.22 ms。

### 3.7 多级 KV 卸载带宽-算力盈亏平衡（`prefix_breakeven`）

$$t_{\text{fetch}} = \frac{m_{\text{B}}}{\text{BW}_{\text{eff}}}, \qquad t_{\text{recomp}} = \frac{2 P_{\text{params}}}{F_{\text{eff}}}, \qquad \text{BW}_{\text{be}} = \frac{m_{\text{B}}}{t_{\text{recomp}}}$$

出处：Mooncake（FAST 2025）分级 KV 卸载架构[[17]](https://www.usenix.org/conference/fast25/presentation/qin)；正文见 [AI-11](./11-kv-cache-prefix-routing.md) 第 3.2–3.3 节。

适用条件：线性层近似 $`2 P_{\text{params}}`$ FLOP/token（不含超长上下文 $`O(S)`$ 注意力项）。并发争抢压低单请求读带宽时，原本划算的卸载会翻转为负收益。

```text
$ python3 tools/arith.py prefix_breakeven 320 1978 70.55 32
fetch=10.24 us/tok, recompute=71.33 us/tok, breakeven_BW=4.59 GB/s
$ python3 tools/arith.py prefix_breakeven 320 1978 70.55 10
fetch=32.77 us/tok, recompute=71.33 us/tok, breakeven_BW=4.59 GB/s
$ python3 tools/arith.py prefix_breakeven 320 1978 70.55 100
fetch=3.28 us/tok, recompute=71.33 us/tok, breakeven_BW=4.59 GB/s
```

70B BF16 在 4×H100（1,978 TFLOPS 有效算力）重算需 71.33 μs/tok，盈亏带宽仅 4.59 GB/s；32 GB/s 主机内存拉取仅 10.24 μs/tok，慢于 4.59 GB/s 的介质则不如现场重算。

### 3.8 推理冷启动最小热池比例（`warmpool`）

$$H_{\min} = r_{\text{ramp}} \cdot \frac{T_{\text{boot}}}{60}$$

出处：ServerlessLLM（OSDI 2024）量化大模型权重冷启动对弹性水位的影响[[18]](https://www.usenix.org/conference/osdi24/presentation/fu)；正文见 [AI-12](./12-model-weight-distribution-scaling.md) 第 4.1 节。

适用条件：流量每分钟线性爬坡比例 $`r_{\text{ramp}}`$，总冷启动 $`T_{\text{boot}}`$ 秒（含镜像、权重加载与编译预热）；反应式扩容需另把指标采集与判定滞后并入 $`T_{\text{boot}}`$。

```text
$ python3 tools/arith.py warmpool 0.15 240
min_warm_pool = 60.00%
$ python3 tools/arith.py warmpool 0.15 30
min_warm_pool = 7.50%
$ python3 tools/arith.py warmpool 0.10 600
min_warm_pool = 100.00%
```

每分钟 15% 爬坡下，240 s 冷启动需 60.00% 热池；冷启动压至 30 s 后热池降至 7.50%；若冷启动长达 600 s，哪怕 10%/min 爬坡也需要常驻 100.00% 冗余。

## 第 4 章 · AI SLO、多商容灾、发布样本量与语义缓存算术

模型网关与治理层用四个闭式模型钉住上线门槛：多维流式预算上限、跨商切换有效可用性、量化发布统计样本量与语义缓存误召回红线。

### 4.1 多维流式 SLO 联合不良率（`slo_union`）

$$P_{\text{boole}} = \min\left(1,\; \sum_{i=1}^{m} p_i\right), \qquad P_{\text{indep}} = 1 - \prod_{i=1}^{m}(1 - p_i)$$

出处：Google SRE Workbook 定义好事件占比 SLI[[19]](https://sre.google/workbook/implementing-slos/)；流式四维联合预算见 [AI-13](./13-llm-slo-token-rate-limiting.md) 第 4.1 节。

适用条件：Boole 上界无需独立假设，适合保守评审；独立联合假设各维违约互不相关。过载时 TTFT 与 TPOT 正相关，真实不良率落在 $`\max_i p_i`$ 与独立联合之间。

```text
$ python3 tools/arith.py slo_union 0.002 0.003 0.001
boole_upper=0.600%, indep_union=0.599%
$ python3 tools/arith.py slo_union 0.005 0.005 0.005
boole_upper=1.500%, indep_union=1.493%
$ python3 tools/arith.py slo_union 0.01 0.01 0.01
boole_upper=3.000%, indep_union=2.970%
```

三项不良率各 0.5%（单项 99.5%）时，Boole 上界已达 1.500%，无法守住 99.0% 端到端 Goodput。

### 4.2 双供应商主备容灾与兼容性折损（`failover`）

$$A_{\text{raw}} = 1 - (1 - A_1)(1 - A_2), \qquad A_{\text{eff}} = A_1 + (1 - A_1)\,A_2\,(1 - \gamma_{\text{compat}})$$

出处：并联主备可用性叠加跨商提示、工具协议与上下文不兼容折损；正文见 [AI-14](./14-model-gateway-routing-fallback.md) 第 1.2–1.3 节。

适用条件：主备失效独立且备商有足够余量接管。两商共用底盘/DNS、备商被逃逸流量打爆 429 或流式 SSE 中途断流不可重放，都会使实测低于本式。

```text
$ python3 tools/arith.py failover 0.995 0.995 0.05
raw_avail=99.9975%, eff_avail=99.9726%
$ python3 tools/arith.py failover 0.995 0.995 0.0
raw_avail=99.9975%, eff_avail=99.9975%
$ python3 tools/arith.py failover 0.995 0.995 0.20
raw_avail=99.9975%, eff_avail=99.8980%
```

双商各 99.5% 理论可达 99.9975%；计入 5% 兼容折损降至 99.9726%，折损达 20% 则跌破 3 个 9（99.8980%）。

### 4.3 发布质量门禁两比例样本量（`samplesize`）

$$n = \left\lceil \frac{\left(z_{1-\alpha/2}\sqrt{2\bar{p}(1-\bar{p})} + z_{1-\beta}\sqrt{p_0(1-p_0)+p_1(1-p_1)}\right)^2}{(p_1 - p_0)^2} \right\rceil$$

出处：基于 NIST/SEMATECH 统计手册第 7.3.3 节两比例 z 检验统计量[[20]](https://www.itl.nist.gov/div898/handbook/prc/section3/prc33.htm)按双侧检验功效反推的样本量闭式解；正文见 [AI-15](./15-quantization-drift-eval-gates.md) 第 3.1–3.3 节。

适用条件：两臂等量独立抽样，默认双侧 $`\alpha=0.05`$、功效 0.80。固定样本单次检验禁频繁偷看，偷看需换用序贯检验（AI-15 第 3.2 节）。

```text
$ python3 tools/arith.py samplesize 0.005 0.015
n_per_arm = 1,553 (total = 3,106)
$ python3 tools/arith.py samplesize 0.005 0.010
n_per_arm = 4,673 (total = 9,346)
$ python3 tools/arith.py samplesize 0.05 0.06
n_per_arm = 8,158 (total = 16,316)
```

检出缺陷率从 0.5% 升至 1.5% 需每臂 1,553 条（合计 3,106）；检出翻倍（0.5%→1.0%）需每臂 4,673 条；检出 5%→6% 则需每臂 8,158 条。

### 4.4 语义缓存净收益与误召回拐点（`semcache`）

$$S_{\text{net}} = h - h \cdot \text{fp} \cdot C_{\text{fix}}, \qquad \text{fp}_{\text{be}} = \frac{1}{C_{\text{fix}}}$$

出处：MeanCache（2024）评估了语义缓存命中率与误召回权衡[[21]](https://arxiv.org/abs/2403.02694)；净成本边界见 [AI-16](./16-semantic-cache-structured-output.md) 第 1.2 节。

适用条件：$`h`$ 为命中率，$`\text{fp}`$ 为命中后误召回率，$`C_{\text{fix}}`$ 为单次纠错与单次推理成本比（不含向量检索固定开销）。盈亏线 $`1/C_{\text{fix}}`$ 与命中率无关，越过红线后命中率越高亏得越快。

```text
$ python3 tools/arith.py semcache 0.35 0.01 50
gross_save=35.00%, fp_penalty=17.50%, net_save=17.50%, breakeven_fp=2.00%
$ python3 tools/arith.py semcache 0.35 0.02 50
gross_save=35.00%, fp_penalty=35.00%, net_save=0.00%, breakeven_fp=2.00%
$ python3 tools/arith.py semcache 0.35 0.03 50
gross_save=35.00%, fp_penalty=52.50%, net_save=-17.50%, breakeven_fp=2.00%
```

命中率 35%、纠错 50 倍时：fp 为 0.5%、1.0%、1.5% 分别净省 26.25%、17.50%、8.75%，到 2.00% 净省归零，2.5% 倒亏 8.75%，3.00% 倒亏 17.50%；纠错 20 倍时盈亏点 5.00%（fp 为 0.5% 至 3.0% 时净省由 31.5%、28.0%、24.5%、21.0%、17.5% 缓降至 14.0%）。

![纠错代价 50 倍时，2.00% 误召回吞噬语义缓存全部净收益](assets/22-ai-arithmetic/fig-06.svg)

## 第 5 章 · Agent 链式衰减、二次 Token 膨胀与单位经济/容灾算术

多步 Agent 与跨区 GPU 机群把风险放大到整条执行链与物理预算红线：成功率按步数指数衰减，上下文按轮数二次膨胀，现金成本随有效 Goodput 反比波动。

### 5.1 多步串联 Agent 成功率衰减（`agent_chain`）

$$p_{\text{eff}} = 1 - (1 - p)^{r+1}, \qquad P_{\text{e2e}} = p_{\text{eff}}^{\,k}, \qquad E[\text{calls}] = \frac{1 - (1 - p)^{r+1}}{p} \cdot \frac{1 - p_{\text{eff}}^{\,k}}{1 - p_{\text{eff}}}$$

出处：Anthropic 官方指南区分确定性工作流与自主 Agent 循环[[22]](https://www.anthropic.com/research/building-effective-agents)；正文见 [AI-18](./18-agent-runtime-reliability.md) 第 1.1–1.2 节。

适用条件：$`k`$ 步串行、每步允许 $`r`$ 次独立重试，任一步耗尽重试失败即中止整条链（$`p_{\text{eff}}=1`$ 时步数因子取 $`k`$）。若失败属确定性错误（参数幻觉、权限缺失），重试完全相关，$`p_{\text{eff}}`$ 保持 $`p`$，需靠指纹熔断止损而非盲目重试。

```text
$ python3 tools/arith.py agent_chain 0.98 10 0
step_eff=98.000%, e2e_success=81.71%, expected_calls=9.15
$ python3 tools/arith.py agent_chain 0.98 10 1
step_eff=99.960%, e2e_success=99.60%, expected_calls=10.18
$ python3 tools/arith.py agent_chain 0.95 10 0
step_eff=95.000%, e2e_success=59.87%, expected_calls=8.03
$ python3 tools/arith.py agent_chain 0.95 10 1
step_eff=99.750%, e2e_success=97.53%, expected_calls=10.38
```

单步 98% 无重试 10 步仅 81.71%，单步 95% 跌至 59.87%；独立瞬态故障下每步加 1 次重试即分别回升至 99.60% 与 97.53%。

### 5.2 多步上下文二次 Token 膨胀（`agent_quad`）

$$T_{\text{total}} = k \cdot S_0 + \Delta \cdot \frac{k(k-1)}{2}, \qquad S_{\text{final}} = S_0 + \Delta (k - 1), \qquad \text{Amp} = \frac{T_{\text{total}}}{S_{\text{final}}}$$

出处：Anthropic Prompt Caching 文档给出多轮前缀重送计费结构（缓存读取 0.1×、5 分钟写入 1.25×）[[23]](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)；二次膨胀与三元预算熔断见 [AI-18](./18-agent-runtime-reliability.md) 第 2.1–2.2 节。

适用条件：无状态接口每轮重送全量历史，初始 $`S_0`$、每轮增 $`\Delta`$。单轮拉回大日志会打破等差假设；Prompt Caching 可降价，但系统提示头部插入变化时间戳会触发 1-Token 缓存失效（AI-11 第 1.3 节）。

```text
$ python3 tools/arith.py agent_quad 2000 500 5
total_input_tokens=15,000, final_ctx=4,000, amplification=3.75x
$ python3 tools/arith.py agent_quad 2000 500 10
total_input_tokens=42,500, final_ctx=6,500, amplification=6.54x
$ python3 tools/arith.py agent_quad 2000 500 20
total_input_tokens=135,000, final_ctx=11,500, amplification=11.74x
$ python3 tools/arith.py agent_quad 2000 500 25
total_input_tokens=200,000, final_ctx=14,000, amplification=14.29x
```

初始 2,000、每轮增 500 时，5/10/15/20/25 轮累计输入分别为 15,000、42,500、82,500、135,000、200,000 Token（末轮上下文分别为 4,000、6,500、9,000、11,500、14,000），20 轮放大 11.74 倍。

![20 轮 Agent 累计输入 135,000 Token，是末轮的 11.74 倍](assets/22-ai-arithmetic/fig-07.svg)

### 5.3 每百万有效 Token 现金成本（`cost_1m`）

$$C_{1\text{M}} = \frac{P_{\text{GPU-h}}}{R_{\text{goodput}} \cdot 3600} \times 10^6 \quad (\text{USD / 1M tokens})$$

出处：云 GPU 小时价与全口径 TCO 折算模型，参照 AWS EC2 P5 规格[[24]](https://aws.amazon.com/ec2/instance-types/p5/)；正文见 [AI-19](./19-ai-finops-unit-economics.md) 第 1.3 节与第 2.3 节。

适用条件：分母 $`R_{\text{goodput}}`$ 取扣除昼夜空转、超时丢弃与抢占重算后的单卡全天平均有效吞吐（tok/s/GPU），多卡 TP 需除以卡数。误用离线峰值吞吐会让成本乐观 4–6 倍。

```text
$ python3 tools/arith.py cost_1m 4.0 200
cost = $5.5556 / 1M tokens
$ python3 tools/arith.py cost_1m 4.0 800
cost = $1.3889 / 1M tokens
$ python3 tools/arith.py cost_1m 4.0 2400
cost = $0.4630 / 1M tokens
$ python3 tools/arith.py cost_1m 3.0 600
cost = $1.3889 / 1M tokens
```

4.00 USD/GPU-h 下，有效吞吐 200 / 400 / 800 / 1,600 / 2,400 tok/s/GPU 对应 5.5556 / 2.7778 / 1.3889 / 0.6944 / 0.4630 USD/1M tokens（降为 1/12）；便宜 25% 的旧卡（3.00 USD）吞吐掉到 600 tok/s/GPU 即与新卡打平（1.3889 USD）。

![有效吞吐从 200 提到 2,400 tok/s，百万 Token 成本降为 1/12](assets/22-ai-arithmetic/fig-08.svg)

### 5.4 跨区域检查点 RPO 专线带宽（`dr_rpo`）

$$\text{BW}_{\text{net}} = \frac{S_{\text{GiB}} \cdot 1024^3 \cdot 8}{\text{RPO}_{\text{s}} \cdot 10^9} \quad (\text{Gbps}), \qquad \text{BW}_{\text{prov}} = \frac{\text{BW}_{\text{net}}}{\eta}$$

出处：跨区域检查点异步复制容量模型，正文见 [AI-20](./20-gpu-fleet-capacity-planning.md) 第 3.1 节。

适用条件：单份 $`S_{\text{GiB}}`$ 检查点在 $`\text{RPO}_{\text{s}}`$ 秒内传完，默认专线有效利用率 $`\eta = 0.80`$。仅传权重或增量分片时按实际净传输量代入，且目的区存储写吞吐不低于 $`\text{BW}_{\text{net}}`$。

```text
$ python3 tools/arith.py dr_rpo 4096 1800
net_BW=19.55 Gbps, provisioned(@80%eff)=24.43 Gbps
$ python3 tools/arith.py dr_rpo 4096 600
net_BW=58.64 Gbps, provisioned(@80%eff)=73.30 Gbps
$ python3 tools/arith.py dr_rpo 10240 1800
net_BW=48.87 Gbps, provisioned(@80%eff)=61.08 Gbps
```

4 TiB 守 30 分钟 RPO 需采购 24.43 Gbps 专线，压到 10 分钟需 73.30 Gbps；10 TiB 守 30 分钟 RPO 需 61.08 Gbps。

## 第 6 章 · 脚本约定、单位口径与五类常见误算陷阱

### 6.1 `tools/arith.py` 约定与 `run NN` 全书复算对照

`tools/arith.py` 仅依赖 Python 标准库，越界参数（如 `busy_gpus > total` 或 MIG 超出 7×8）抛出 `ValueError` 并返回非零退出码。根目录运行内置自检可一次性校验核心断言：

```text
$ python3 tools/arith.py --selftest
arith.py selftest OK (28 formulas + 25 chapter scripts)
```

| 组 | 子命令与参数（方括号为默认值） |
|---|---|
| 1 | `frag <n> <g> <busy> [spread\|binpack]`、`mig <n> <sm> <gb> [7] [8] [3350]`、`deadlock <c> <k>`、`drf <cg> <cc> <cm> <rg> <rc> <rm>`、`allreduce <GiB> <N> <nv> <rdma>`、`spot <od> <sp> <mtbf_h> <ckpt_m> <R_m>` |
| 2 | `mtbi <G> <g> <afr>`、`straggler <G> <step> <s>`、`pp_bubble <p> <m> [s=0]`、`daly <δ> <M> [R=0]`、`restore_storm <GiB> <GB/s>`、`rollout_bubble <N> <mean> <max>` |
| 3 | `kv_tok <L> <n_kv> <d_h> [B=2]`、`kv_pool <W> <tp> <B_gpu> <O> <m_KiB>`、`kv_area <S> <L> <itl> <m_KiB>`、`roofline <TF> <TB/s>`、`pd_ratio <S> <L> <r_P> <r_D>`、`kv_xfer <GiB> <GB/s>`、`prefix_breakeven <m_KiB> <TF> <P_B> <GB/s>`、`warmpool <ramp/m> <T_s>` |
| 4 | `slo_union <p1> <p2> ...`、`failover <a1> <a2> [loss=0]`、`samplesize <p0> <p1> [α=0.05] [power=0.80]`、`semcache <hit> <fp> <mult>` |
| 5 | `agent_chain <p> <k> [r=0]`、`agent_quad <S0> <Δ> <k>`、`cost_1m <$/h> <tok/s>`、`dr_rpo <GiB> <RPO_s> [eff=0.80]` |

通过 `python3 tools/arith.py run <NN|all>` 可直接执行全书 25 篇正文（AI-01..20 与 AI-23..27）配套精算与离散事件仿真脚本：

| 委托命令 | 对应篇 | 扩展仿真 |
|---|---|---|
| `run 01` | [AI-01](./01-gpu-pooling-fragmentation.md) | 64 节点动态碎片、MIG 与 MPS 模型 |
| `run 02` | [AI-02](./02-gang-scheduling-quotas.md) | 死锁扫描、潮汐抢占与四维 DRF |
| `run 03` | [AI-03](./03-topology-aware-placement.md) | 跨 Rail AllReduce、异构 Erlang-C |
| `run 04` | [AI-04](./04-train-infer-colocation.md) | 24 h 潮汐、30 s Spot 与翻转预算 |
| `run 05` | [AI-05](./05-distributed-training-fault-tolerance.md) | MTBI 与 24 h 存活率、热备池权衡 |
| `run 06` | [AI-06](./06-stragglers-silent-corruption.md) | 极值税、1F1B 传导与 SDC 巡检 |
| `run 07` | [AI-07](./07-checkpoint-orchestration-ettr.md) | Daly 高阶解、恢复风暴与四因子 ETTR |
| `run 08` | [AI-08](./08-training-data-pipeline-posttrain.md) | 预取饥饿、S3 前缀墙与 Rollout 气泡 |
| `run 09` | [AI-09](./09-inference-queueing-kv-memory.md) | 70B 精确 KV 池、Roofline 与抢占仿真 |
| `run 10` | [AI-10](./10-prefill-decode-disaggregation.md) | 5 档互联传输、Incast 与 PD 漂移 |
| `run 11` | [AI-11](./11-kv-cache-prefix-routing.md) | 1-Token 失效、16 副本与热键仿真 |
| `run 12` | [AI-12](./12-model-weight-distribution-scaling.md) | 6 档冷启动、惊群与 KV 提前量仿真 |
| `run 13` | [AI-13](./13-llm-slo-token-rate-limiting.md) | 300 RPM 过载、双桶仿真与 MWMBR |
| `run 14` | [AI-14](./14-model-gateway-routing-fallback.md) | 双商容灾、SSE 计费与重试风暴 |
| `run 15` | [AI-15](./15-quantization-drift-eval-gates.md) | 跨精度对账、二项与 SPRT / mSPRT |
| `run 16` | [AI-16](./16-semantic-cache-structured-output.md) | 缓存校验、文法掩码与长短混跑 |
| `run 17` | [AI-17](./17-multimodal-serving-pipelines.md) | 切块膨胀、EPD 配比与三级背压 |
| `run 18` | [AI-18](./18-agent-runtime-reliability.md) | 重试剪刀差、缓存盈亏与沙箱池 |
| `run 19` | [AI-19](./19-ai-finops-unit-economics.md) | 8×H100 TCO、峰谷溢出与五代拐点 |
| `run 20` | [AI-20](./20-gpu-fleet-capacity-planning.md) | 安全库存、RPO 带宽与三区保底 |
| `run 23` | [AI-23](./23-speculative-decoding-sre.md) | 投机解码接受长度、Roofline 拐点与 SPRT |
| `run 24` | [AI-24](./24-llm-infra-observability.md) | 抓取混叠、直方图口径与 CUSUM 失真仿真 |
| `run 25` | [AI-25](./25-llm-infra-runbook.md) | 75 s 定界、留现场门限与换机/SSE 截断 |
| `run 26` | [AI-26](./26-llm-infra-classic-cases.md) | 八起经典推理事故量化模型与演练成本 |
| `run 27` | [AI-27](./27-llm-infra-defaults-pitfalls.md) | MIG/MPS 折损、Kueue 抢占与 RDMA 退化 |

### 6.2 单位口径与章节精算差异对账

显存与检查点容量统一用二进制（KiB / MiB / GiB / TiB，$`1\text{ GiB}=1.07374\text{ GB}`$），互联与存储带宽用十进制（GB/s、TB/s、Gbps），算力用稠密 TFLOPS。`allreduce`、`restore_storm`、`kv_xfer`、`dr_rpo` 均在内部自动完成二进制到十进制换算。速算脚本与章节仿真有三处有意精简差异：

- **权重舍入差异（`kv_pool` vs `calc/09.py`）**：`kv_pool` 传 `131.42` GiB 得 `460,652` Token，`calc/09.py` 用精确参数量算得 `460,663`（差 11 Token，4K/16K 并发硬上限同为 112 / 28）。
- **控制面握手差异（`kv_xfer` vs `calc/10.py`）**：`kv_xfer` 输出纯带宽项 `31.58 ms`，`calc/10.py` 另加 0.5 ms RDMA 握手得 `32.1 ms`。
- **一阶与高阶检查点差异（`daly` vs `calc/07.py`）**：`daly` 用 Young 一阶周期与线性减法近似（适合 $`\delta \ll M`$ 且总损耗 $`w < 20\%`$）；存盘耗时超 MTBI 5% 或总损耗超 20% 时（如 0.5 h MTBI、$`\delta=60\text{ s}`$、$`R=180\text{ s}`$ 偏低约 4.9 pp），用 `run 07` 取 Daly（2006）高阶精确解。

### 6.3 评审中的五类常见误算陷阱

![五类常见算术误算都源于把稳态均值公式套进非线性场景](assets/22-ai-arithmetic/fig-09.svg)

五类误算分别破坏了节点连续性、独立无损切换、二进制与十进制统一（差 7.37%）、重尾分布与控制税这五条前提。线上实测偏离速算结果超过 15% 时，先查哪条前提在流量下失效，再切入 `calc/NN.py` 仿真核验。

## 第 7 章 · Runbook：架构评审与容量核对算术清单

- [ ] **整机碎片率核验**：执行 `python3 tools/arith.py frag <n> 8 <busy> spread` 与 `binpack` 对照。`F8` 超过 25% 时将单卡任务迁出训练池或切至 `MostAllocated` / FGD（1.1 节）。
- [ ] **MIG 切分折损评审**：上线固定 Profile 前跑 `python3 tools/arith.py mig <n> <sm> <gb>`。`lost_BW` 达 837.5 GB/s（`3×2g.20gb`）且承载解码服务时改选 `2×3g.40gb` 或整卡连续批（1.2 节）。
- [ ] **多节点成组准入检查**：跑 `python3 tools/arith.py deadlock <c> <k>`。满足 $`k \le c < 2k`$ 且未启用 Kueue / Volcano / KEP-4671 成组调度时，拒绝放行并发提交（1.3 节）。
- [ ] **AllReduce 跨界惩罚核算**：跑 `python3 tools/arith.py allreduce <GiB> <N> <nv> <rdma>`。`ratio` 超过 4× 时将拓扑亲和域锁定在单机 NVLink 域（1.5 节）。
- [ ] **训练 MTBI 与检查点校验**：依次跑 `mtbi`、`daly` 与 `restore_storm`。ETTR 低于 90% 时优先上线异步内存快照将 $`\delta`$ 压至 5 s 内（2.1、2.4、2.5 节）。
- [ ] **慢卡与流水线气泡门槛**：跑 `straggler` 与 `pp_bubble`。单卡慢 10% 以上日浪费超 10,000 卡时，将慢卡自动摘除窗口收紧至 5 分钟内（2.2、2.3 节）。
- [ ] **在线推理 KV 并发红线**：上线或变更 TP/精度前跑 `kv_tok`、`kv_pool` 与 P99 `kv_area`。单条 P99 面积超均值 10 倍且无并发硬顶时开启入口流控或限制最大输出（3.1–3.3 节）。
- [ ] **PD 分离与传输延迟核对**：跑 `pd_ratio` 与 `kv_xfer`。传输耗时超 TTFT 目标 15% 或输入输出比昼夜波动超 2 倍时，保留 Flex 池或退回同池 Chunked Prefill（3.5、3.6 节）。
- [ ] **KV 卸载与冷启动热池校验**：跑 `prefix_breakeven` 与 `warmpool`。有效读带宽低于 `breakeven_BW` 1.5 倍时关闭卸载；热池低于输出值时先优化权重加载再降冗余（3.7、3.8 节）。
- [ ] **流式 SLO 与双商容灾对账**：跑 `slo_union` 与 `failover`。Boole 上界超错误预算或兼容折损令有效可用性跌穿承诺档位时，收紧单项阈值并补齐跨商回归测试（4.1、4.2 节）。
- [ ] **量化门禁与语义缓存红线**：跑 `samplesize` 与 `semcache`。影子流量样本低于 `n_per_arm` 不得提前放量；离线误召回率超过 `breakeven_fp` 一半时提高相似度阈值或关闭高危租户缓存（4.3、4.4 节）。
- [ ] **Agent 预算与成本/容灾核验**：上线前跑 `agent_chain` 与 `agent_quad` 设步数、墙钟与美元三元硬熔断；季度复算 `cost_1m` 核对全天 Goodput，跨区训练按 `dr_rpo` 核对专线与目标存储写带宽（5.1–5.4 节）。

## 延伸阅读

- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)
- 📎 [AI-07｜大规模训练运维｜检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化](./07-checkpoint-orchestration-ettr.md)
- 📎 [AI-19｜Agent 与 AI 经济性｜AI 平台 FinOps 与单位经济学：每百万 Token 成本拆解、利用率陷阱与硬件选型拐点](./19-ai-finops-unit-economics.md)
- 📎 [AI-21｜索引｜AI 基础设施 Runbook 总表与公开事故案例库](./21-ai-runbook-index.md)
- 📎 [CTL-22｜索引｜控制工程算术速查：七组公式、适用条件与复算脚本](https://zyaochen.github.io/sre-control/22-control-arithmetic/)
- 📎 [FAC-22｜索引｜设施工程算术速查：七组公式、适用条件与复算脚本](https://zyaochen.github.io/sre-facility/22-facility-arithmetic/)
- 📎 [NET-22｜索引｜网络工程算术速查：七组公式、适用条件与复算脚本](https://zyaochen.github.io/sre-network/22-network-arithmetic/)
- 📎 [SRE-28｜索引｜可靠性算术速查：七组公式、适用条件与复算脚本](https://zyaochen.github.io/sre-runbook/28-reliability-arithmetic/)

## 参考文献

[1] Qizhen Weng, Lingyun Yang, Yinghao Yu, et al. Beware of Fragmentation: Scheduling GPU-Sharing Workloads with Fragmentation Gradient Descent. USENIX ATC (2023) [https://www.usenix.org/conference/atc23/presentation/weng](https://www.usenix.org/conference/atc23/presentation/weng)

[2] NVIDIA. Multi-Instance GPU User Guide: MIG Concepts (2026) [https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)

[3] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (2026) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[4] Kubernetes SIG Scheduling. KEP-4671: Gang Scheduling (2025) [https://github.com/kubernetes/enhancements/tree/master/keps/sig-scheduling/4671-gang-scheduling](https://github.com/kubernetes/enhancements/tree/master/keps/sig-scheduling/4671-gang-scheduling)

[5] Ali Ghodsi, Matei Zaharia, Benjamin Hindman, Andy Konwinski, Scott Shenker, Ion Stoica. Dominant Resource Fairness: Fair Allocation of Multiple Resource Types. USENIX NSDI (2011) [https://www.usenix.org/legacy/events/nsdi11/tech/techAbstracts.html#Ghodsi](https://www.usenix.org/legacy/events/nsdi11/tech/techAbstracts.html#Ghodsi)

[6] Amazon Web Services. Amazon EC2 Spot Instance Interruption Notices (2026) [https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)

[7] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, et al. (Meta Llama Team). The Llama 3 Herd of Models (arXiv:2407.21783, 2024) [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[8] Deepak Narayanan, Mohammad Shoeybi, Jared Casper, et al. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. SC21 (arXiv:2104.04473, 2021) [https://arxiv.org/abs/2104.04473](https://arxiv.org/abs/2104.04473)

[9] John W. Young. A First Order Approximation to the Optimum Checkpoint Interval. Communications of the ACM 17(9):530-531 (1974) [https://doi.org/10.1145/361147.361115](https://doi.org/10.1145/361147.361115)

[10] John T. Daly. A Higher Order Estimate of the Optimum Checkpoint Interval for Restart Dumps. Future Generation Computer Systems 22(3):303-312 (2006) [https://doi.org/10.1016/j.future.2004.11.016](https://doi.org/10.1016/j.future.2004.11.016)

[11] Kimi Team. Kimi k1.5: Scaling Reinforcement Learning with LLMs (arXiv:2501.12599, 2025) [https://arxiv.org/abs/2501.12599](https://arxiv.org/abs/2501.12599)

[12] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun. Orca: A Distributed Serving System for Transformer-Based Generative Models. USENIX OSDI (2022) [https://www.usenix.org/conference/osdi22/presentation/yu](https://www.usenix.org/conference/osdi22/presentation/yu)

[13] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. ACM SOSP (arXiv:2309.06180, 2023) [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

[14] Amey Agrawal, Nitin Kedia, Ashish Panwar, et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. USENIX OSDI (2024) [https://www.usenix.org/conference/osdi24/presentation/agrawal](https://www.usenix.org/conference/osdi24/presentation/agrawal)

[15] Yinmin Zhong, Shengyu Liu, Junda Chen, et al. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. USENIX OSDI (2024) [https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

[16] Pratyush Patel, Esha Choukse, Chaojie Zhang, et al. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. ISCA (arXiv:2311.18677, 2024) [https://arxiv.org/abs/2311.18677](https://arxiv.org/abs/2311.18677)

[17] Ruoyu Qin, Zheming Li, Weiran He, et al. Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot. USENIX FAST (2025) [https://www.usenix.org/conference/fast25/presentation/qin](https://www.usenix.org/conference/fast25/presentation/qin)

[18] Yao Fu, Leyang Xue, Yeqi Huang, et al. ServerlessLLM: Low-Latency Serverless Inference for Large Language Models. USENIX OSDI (2024) [https://www.usenix.org/conference/osdi24/presentation/fu](https://www.usenix.org/conference/osdi24/presentation/fu)

[19] Google. The Site Reliability Workbook, Chapter 2: Implementing SLOs (2018) [https://sre.google/workbook/implementing-slos/](https://sre.google/workbook/implementing-slos/)

[20] NIST/SEMATECH. e-Handbook of Statistical Methods, 7.3.3 How can we determine whether two processes produce the same proportion of defectives? (2012) [https://www.itl.nist.gov/div898/handbook/prc/section3/prc33.htm](https://www.itl.nist.gov/div898/handbook/prc/section3/prc33.htm)

[21] Waris Gill, Mohamed Elidrisi, Pallavi Kalapatapu, et al. MeanCache: User-Centric Semantic Caching for LLM Web Services (arXiv:2403.02694, 2024) [https://arxiv.org/abs/2403.02694](https://arxiv.org/abs/2403.02694)

[22] Anthropic. Building Effective Agents (2024) [https://www.anthropic.com/research/building-effective-agents](https://www.anthropic.com/research/building-effective-agents)

[23] Anthropic. Claude API Documentation: Prompt Caching (2026) [https://platform.claude.com/docs/en/build-with-claude/prompt-caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)

[24] Amazon Web Services. Amazon EC2 P5 Instances Specifications (2026) [https://aws.amazon.com/ec2/instance-types/p5/](https://aws.amazon.com/ec2/instance-types/p5/)

---

上一篇：[AI-21｜索引｜AI 基础设施 Runbook 总表与公开事故案例库](./21-ai-runbook-index.md) · [目录](./README.md)
