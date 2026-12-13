# AI-05｜大规模训练运维｜大规模分布式训练容错：NCCL 挂起、弹性重配置、健康预检与坏卡自动隔离

> **一句话**：同步分布式训练把数千至上万张 GPU 绑在同一条集合通信屏障链上，任意一张卡掉出总线、一条 InfiniBand/RoCE 链路失联或一次 CPU 分支脱同步，都会把整个 World Size 锁死在零产出空转；决定万卡有效算力上限的，是由 NCCL 看门狗与 Flight Recorder 诊断、先隔离后替换的坏节点控制面、与维修周期匹配的热备池水位以及入列前主动健康预检组成的四层容错闭环。
>
> 🎯 **这篇文档解决什么问题**：大规模训练集群常见四个反直觉现象。单台 8 卡节点平均 263.9 天才出一次意外故障，扩成 16,384 卡同步作业后却每 3.09 小时中断一次，连续 24 小时零中断概率仅 0.04%；InfiniBand 底层重试 30.06 秒即可报 RDMA 错，但遇到不抛底层错误的 NVLink 停顿或 CPU 脱同步时，上层默认 600 秒的 PyTorch NCCL 看门狗会让 16,384 张健康卡整整空等 10 分钟，若每次中断均等满默认超时，每日仅检测空等上界就达 21,188.0 GPU 小时；为 8,192 卡作业配置 2% 热备池在 7 天维修周期下缺机率高达 93.50%，有效训练时间比跌至 51.58%；一颗重启后能正常开机的间歇性 Xid 79 毒节点若跳过入列预检与隔离门禁，在 1,024 卡作业连撞 8 轮就会消耗 3,413.33 GPU 小时。
>
> 使用方式：第 1 章拆解串联同步链与多规模 MTBI 算术；第 2 章解剖 NCCL 分层超时与 Flight Recorder 挂起分流；第 3 章设计节点隔离、热备池占比权衡与弹性重配置；第 4 章构建 DCGM/NCCL 主动健康预检与毒节点拦截算术；第 5 章复盘三组公开集群实践与社区缺陷加一组机制推演。值班排障直翻第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **万卡同步作业的中断常态是小时级**：按 Meta Llama 3 405B 在 16,384 张 H100（2,048 台 8 卡节点）上 54 天记录的 419 次意外中断折算，单节点意外失效率 $`r_f = 3.789`$ 次/千节点天（年化 1.383 次/节点·年，单机 MTTF 263.9 天）[[1]](https://arxiv.org/abs/2407.21783)。128 / 1,024 / 16,384 卡的期望作业中断间隔（MTBI）依次为 395.91 h、49.49 h、3.09 h（24 h 存活率 94.12%、61.57%、0.04%）；在重载 Meta RSC-1（$`r_f = 6.50`$）与轻载 RSC-2（$`r_f = 2.34`$）下，16,384 卡 MTBI 分别为 1.80 h 与 5.01 h[[2]](https://arxiv.org/abs/2410.21680)。
- **默认 600 秒看门狗放大十倍空等，定位挂起靠 Flight Recorder 对齐序号**：NCCL 2.23 起默认 `NCCL_IB_TIMEOUT=20`（单次 4.295 s）与 `NCCL_IB_RETRY_CNT=7`（约 30.06 s）即可报 RDMA 错[[10]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)，而 PyTorch `init_process_group` 对 NCCL 默认超时 600 s[[6]](https://docs.pytorch.org/docs/stable/distributed.html)，看门狗心跳监控 `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` 默认 480 s[[5]](https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html)。16,384 卡日均 7.76 次中断下，600 s 检测空等每日消耗 21,188.0 GPU·h，压到 45 s 仅耗 1,589.1 GPU·h（日省 19,598.9 GPU·h）。开启 `TORCH_NCCL_TRACE_BUFFER_SIZE=2000` 与 `TORCH_NCCL_DUMP_ON_TIMEOUT=1`，用 `fr_trace.py` 对齐各 Rank 最后一个集合通信序号即可拆清 CPU 脱同步、真硬件故障与慢卡[[7]](https://docs.pytorch.org/tutorials/prototype/flight_recorder_tutorial.html)。
- **自动自愈坚持先隔离再重排，并用 `podFailurePolicy` 豁免硬件驱逐**：Kubernetes 默认给 `node.kubernetes.io/not-ready` 与 `unreachable` 注入 `tolerationSeconds=300`[[17]](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/)。将 Node Problem Detector（NPD）检测到的 Xid/掉卡写入 `NodeCondition` 并立刻施加 `NoExecute` 污点，再由 `podFailurePolicy` 对 `DisruptionTarget` 执行 `Ignore`，可把硬件换机与代码错误彻底分流[[18]](https://kubernetes.io/docs/concepts/workloads/controllers/job/)[[19]](https://github.com/kubernetes/node-problem-detector)。
- **热备池水位存在明确甜区，过低断崖缺机、过高反交闲置税**：对 8,192 卡（1,024 活跃节点）作业，在 Llama 3 失效率与 7 天 RMA 下均值同时在修 27.16 台（`calc/05.py`）。配 2%（20 台）热备时命中率仅 6.50%、期望等待 338.38 min、ETTR 51.58%、全群净有效率（NetEff）50.60%；配 4%（41 台）或 5%（51 台）时命中率达 99.21% 与 100.00%、等待 4.83 min 与 3.01 min、ETTR 96.16% 与 96.61%，NetEff 在 4% 触顶 92.46%（5% 为 92.03%）；堆到 10%（102 台）ETTR 封顶 96.62%，NetEff 反跌回 87.86%。14 天 RMA 下均值在修 54.31 台，5% 命中率跌至 30.82%，甜区右移到 7%（NetEff 89.50%）。
- **入列前主动预检加两击隔离对间歇性毒节点投产比极高**：Meta RSC 用 7 项历史特征识别出占机群 1.2%–1.7% 的 40 台柠檬节点（>85% 硬件测试失败），把 512+ GPU 大作业失败率从 14% 压到 4%[[2]](https://arxiv.org/abs/2410.21680)；MegaScale（NSDI '24）靠轻量环回与机内/跨机 NCCL 自检将检测加诊断压在 10 min 内、15 min 内追平进度，守住 90% 以上有效训练时间[[4]](https://arxiv.org/abs/2402.15627)。算例显示，1,024 卡作业混入 1 台毒节点（25 min/次、426.67 GPU·h/次），无隔离 8 击损 3,413.33 GPU·h；叠加 45 s 全员预检（12.80 GPU·h）、单机 10 min DCGM L2 复检（1.33 GPU·h）与两击隔离，90% 检出率下总代价降至 59.87 GPU·h（降损 98.2%，ROI 259.3×）。

本篇首次系统展开全书「正确性与韧性」维度，同时衔接其余三个维度：算力与拓扑量化热备水位与同步屏障对 ETTR 的硬约束（Gang 调度见 [AI-02](./02-gang-scheduling-quotas.md)，拓扑装箱见 [AI-03](./03-topology-aware-placement.md)）；时延与显存拆解多层超时对端到端步进的侵蚀；效能与经济性以 NetEff 统一对账备机闲置税与停训损耗。跨书边界：器件物理失效率与分域备机见 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)，Young/Daly 检查点与慢卡控制论见 [CTL-19](https://zyaochen.github.io/sre-control/19-training-job-control/)，单机 Xid 内核处理见 [SYS-20](https://zyaochen.github.io/sre-system/20-gpu-cluster-sre/)，底层 RDMA 拥塞与织网排障见 [NET-19](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/) 与 [NET-20](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/)。

![训练容错控制面分四层，任一层断链都会拖垮 ETTR](assets/05-distributed-training-fault-tolerance/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 串联脆弱性与 MTBI 算术 | 单卡故障为何锁死万卡作业，不同规模多久断一次 | 3D 并行屏障、串联泊松定律、检测空等算术 | `calc/05.py`、作业事件日志 |
| 第 2 章 · NCCL 看门狗与 Flight Recorder | 集合通信挂起等多久，怎样区分真故障、慢卡与脱同步 | IB 30 s / Watchdog 600 s 分层、心跳、环形缓冲对齐 | `TORCH_NCCL_*`、`torchfrtrace` |
| 第 3 章 · 隔离、热备池与弹性重配置 | 怎样先隔离再重排，热备留多少，弹性编排怎么选 | NPD + `NoExecute` + `podFailurePolicy`、泊松在修队列 | `kubectl`、NPD、`torchrun`、NVRx |
| 第 4 章 · 入列健康预检与毒节点拦截 | 怎样挡住重启能开机、满载就 Xid 的间歇性毒节点 | DCGM L1–L4、`all_reduce_perf`、两击与柠檬机门禁 | `dcgmi diag`、`nccl-tests`、`aznhc` |
| 第 5 章 · 典型故障与公开事故 | 真实万卡集群和开源控制面都在哪些环节踩过坑 | NVLink 停顿、柠檬机、看门狗强杀、CRD 缺陷 | Llama 3 / RSC / MegaScale / Issue |
| 第 6 章 · Runbook | 值班遇到 NCCL 超时、连环重启或 Xid 先查什么 | 12 条量化检查项、阈值与止损动作 | `nvidia-smi`、`dcgmi`、`fr_trace` |

## 第 1 章 · 串联同步链的脆弱性：从单卡故障到万卡集体挂起

常规微服务靠并联冗余屏蔽单机故障，千卡级同步分布式训练则把全部 GPU 焊接进一条零冗余的串联屏障链，单点失效会被直接放大为全局停机。

### 1.1 单卡故障如何把整个 World Size 锁死在集合通信屏障

大模型预训练普遍采用 TP × CP × PP × DP（FSDP/ZeRO）混合并行：机内 TP 在 NVLink 域内每层高频执行 `AllReduce` 或 `ReduceScatter`/`AllGather`；CP 传递长序列 KV 块；PP 按阶段执行点对点 `Send`/`Recv`；跨机 DP 每步执行梯度规约[[1]](https://arxiv.org/abs/2407.21783)[[4]](https://arxiv.org/abs/2402.15627)。Bulk-Synchronous Parallel（BSP）语义把故障传播缩进毫秒级：

1. **机内异常瞬间外溢全局**：单卡触发 Xid 79（掉出 PCIe 总线）[[14]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)或 NVLink 断连，同机其余 7 卡立刻卡死在 TP 集合通信 kernel 中；下游流水线等不到激活、同 DP 组数百台节点等不到梯度片，整个 World Size 迅速停在同步屏障前。
2. **NVLink 静默停顿无清晰错误码**：Meta Llama 3 报告指出，跨机 RoCE 经 RDMA 队列对收发、断链能抛错，而机内 NVLink 通常由 CUDA kernel 直接发出 load/store 指令；远端 GPU 或 NVLink 异常时，常表现为 kernel 内 load/store 无限停顿而不返回明确错误码[[1]](https://arxiv.org/abs/2407.21783)。此时显存占满、进程存活、`nvidia-smi` 利用率甚至维持 100%（实为自旋），缺少外部看门狗就会一直空转。
3. **软件脱同步呈现相同表象**：任意 1 个 Rank 因条件分支遗漏一次集合通信，或 DataLoader 读远端存储卡死，其余 $`W - 1`$ 个 Rank 同样挂死在通信屏障上，外部观测完全相同。

### 1.2 集群规模与期望中断间隔（MTBI）算术

设同步作业占用 $`N`$ 台 8 卡节点（总卡数 $`G = 8N`$），单节点独立故障率为 $`r_f`$（次/千节点天，年化 $`\lambda_{\text{yr}} = r_f \times 365 / 1000`$ 次/节点·年）。串联泊松模型给出期望作业中断间隔（MTBI）与连续 24 小时零中断概率：

$$\Lambda_{\text{day}}(N) = \frac{N \cdot r_f}{1000}, \qquad \text{MTBI}(N) = \frac{24}{\Lambda_{\text{day}}(N)}\text{ (小时)}, \qquad P(\text{24 h 无中断}) = e^{-\Lambda_{\text{day}}(N)}$$

用 `python3 calc/05.py` 对四组公开一手单节点故障率基准复算 128 至 16,384 卡六档规模：Meta RSC-2 轻载（$`r_f = 2.340`$，年化 0.854，单机 MTTF 427.4 d）[[2]](https://arxiv.org/abs/2410.21680)、Llama 3 405B 硬件三类汇总（按 Table 5 汇总 GPU/Network/Host 共 324 次，含 6 次论文归为疑似硬件的 SDC，$`r_f = 2.930`$，年化 1.069，单机 MTTF 341.3 d）[[1]](https://arxiv.org/abs/2407.21783)、Llama 3 405B 全量意外（419 次，$`r_f = 3.789`$，年化 1.383，单机 MTTF 263.9 d）[[1]](https://arxiv.org/abs/2407.21783)、Meta RSC-1 重载（$`r_f = 6.500`$，年化 2.373，单机 MTTF 153.8 d）[[2]](https://arxiv.org/abs/2410.21680)。

| 作业规模 (GPU / 节点) | RSC-2 (`2.34`) MTBI / 24h 存活 | Llama 3 硬件三类 (`2.93`) MTBI / 24h 存活 | Llama 3 全量意外 (`3.79`) MTBI / 日中断 / 24h 存活 | RSC-1 (`6.50`) MTBI / 日中断 / 24h 存活 |
|---|---:|---:|---:|---:|
| 128 卡 / 16 节点 | 641.03 h / 96.33% | 512.00 h / 95.42% | 395.91 h / 0.06 次 / 94.12% | 230.77 h / 0.10 次 / 90.12% |
| 512 卡 / 64 节点 | 160.26 h / 86.09% | 128.00 h / 82.90% | 98.98 h / 0.24 次 / 78.47% | 57.69 h / 0.42 次 / 65.97% |
| 1,024 卡 / 128 节点 | 80.13 h / 74.12% | 64.00 h / 68.73% | 49.49 h / 0.48 次 / 61.57% | 28.85 h / 0.83 次 / 43.52% |
| 4,096 卡 / 512 节点 | 20.03 h / 30.18% | 16.00 h / 22.31% | 12.37 h / 1.94 次 / 14.37% | 7.21 h / 3.33 次 / 3.59% |
| 8,192 卡 / 1,024 节点 | 10.02 h / 9.11% | 8.00 h / 4.98% | 6.19 h / 3.88 次 / 2.07% | 3.61 h / 6.66 次 / 0.13% |
| 16,384 卡 / 2,048 节点 | 5.01 h / 0.83% | 4.00 h / 0.25% | 3.09 h / 7.76 次 / 0.04% | 1.80 h / 13.31 次 / 0.00% |

跨过千卡后运维范式发生质变：128 卡下即便重载 RSC-1 也有 230.77 h（9.6 天）间隔；1,024 卡时 Llama 3 意外基准降至 49.49 h、RSC-1 降至 28.85 h（与 RSC 多租户含应用失败口径实测 1,024 卡 MTTF 7.9 h、8 卡 47.7 d 的反比缩减一致[[2]](https://arxiv.org/abs/2410.21680)）；到了 16,384 卡，三档基准全部掉进 1.80–5.01 h（Llama 3 实测 3.09 h、日均 7.76 次，RSC-1 仅 1.80 h、日均 13.31 次，24 h 存活率 0.00%）。

![集群扩到 16,384 卡后，作业中断间隔跌进 2–5 小时](assets/05-distributed-training-fault-tolerance/fig-02.svg)

### 1.3 有效训练时间比（ETTR）与检测空等的隐蔽账单

万卡集群无法靠硬件杜绝中断，核心被控指标是有效训练时间比（ETTR）[[1]](https://arxiv.org/abs/2407.21783)[[2]](https://arxiv.org/abs/2410.21680)[[4]](https://arxiv.org/abs/2402.15627)。扣除检测等待 $`D`$、换机等待 $`W_{\text{swap}}`$ 与检查点恢复回退 $`R_{\text{ckpt}}`$（单位分钟；检查点写盘阻塞与 Young/Daly 周期优化见 [CTL-19](https://zyaochen.github.io/sre-control/19-training-job-control/) 与 [AI-07](./07-checkpoint-orchestration-ettr.md)）：

$$\text{ETTR} \approx \frac{\text{MTBI}}{\text{MTBI} + \frac{D + W_{\text{swap}} + R_{\text{ckpt}}}{60}}$$

把 16,384 卡日均 7.76 次中断代入 `calc/05.py` 做最坏上界核算：若每次中断均为未抛底层错误的静默挂起并等满 PyTorch `init_process_group` 对 NCCL 的默认 600 s（10 min）看门狗超时[[6]](https://docs.pytorch.org/docs/stable/distributed.html)，每天仅检测空等上界即达 21,188.0 GPU·h；将静默检测压缩到 45 s 后降至 1,589.1 GPU·h/天，日净省上限 19,598.9 GPU·h（约合 817 张满载 GPU 一整天的算力）。

## 第 2 章 · NCCL 看门狗、超时链路与 Flight Recorder 诊断

收到 `Watchdog caught collective operation timeout` 时，往往已经跨越了三层彼此独立的计时器。理解这三层边界，才能既压低空等损耗、又不把正常长操作误杀成故障。

### 2.1 三层超时链条：IB Verbs、PyTorch Watchdog 与心跳监控

1. **传输层（InfiniBand / RoCE Verbs 超时）**：NVIDIA NCCL 由 `NCCL_IB_TIMEOUT` 与 `NCCL_IB_RETRY_CNT` 控制底层 RDMA 重试[[10]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。单次 Local Ack Timeout 公式为 $`4.096\,\mu\text{s} \times 2^{\text{timeout}}`$。自 NCCL 2.23 起默认 `NCCL_IB_TIMEOUT=20`（2.14–2.22 为 `18`，更早为 `14`；设为 `0` 或 `>= 32` 变为无限超时），单次约 4.295 s；配合默认 `NCCL_IB_RETRY_CNT=7`，对端失联时约 30.06 s（7 × 4.3 s）即从 `ibv_poll_cq` 报出错误码 12[[10]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。超大拥塞网络可调至 `21`–`22` 防瞬时拥塞误报，避免盲目拉高到 `24` 以上。
2. **进程组看门狗层（`ProcessGroupNCCL` Watchdog）**：PyTorch `init_process_group(backend="nccl")` 默认超时 10 分钟（600 s；其他后端 30 分钟）[[6]](https://docs.pytorch.org/docs/stable/distributed.html)。因为 CUDA 异步执行，主线程提交集合通信 kernel 后即返回，由后台 watchdog 线程轮询完成事件。遇到 NVLink load/store 静默停顿、CPU 死锁或未抛底层错误的卡死时，传输层 30 s 机制不会触发，整个作业硬等满 600 s。
3. **监控心跳兜底层（Monitoring Thread）**：当 watchdog 线程自身因驱动或 GPU 掉线卡死在 `cudaEventQuery`、`ncclCommAbort` 等 API 内时，开启 `TORCH_NCCL_ENABLE_MONITORING=1` 启用的独立监控线程会在超过 `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`（默认 480 s）未收到心跳后强行中止进程[[5]](https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html)，防止坏机锁死僵尸作业。

![默认 600 秒看门狗让故障后的万卡集群空等十倍时间](assets/05-distributed-training-fault-tolerance/fig-03.svg)

### 2.2 关键 `TORCH_NCCL_*` 环境变量的真实行为与配置陷阱

对照 PyTorch 官方 `ProcessGroupNCCL` 文档整理生产核心参数（旧前缀 `NCCL_ASYNC_ERROR_HANDLING` / `NCCL_BLOCKING_WAIT` 已被 `TORCH_NCCL_*` 取代）[[5]](https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html)[[7]](https://docs.pytorch.org/tutorials/prototype/flight_recorder_tutorial.html)：

| 环境变量 | 可选值与默认值 | 真实机制与生产取舍 |
|---|---|---|
| `TORCH_NCCL_ASYNC_ERROR_HANDLING` | `0` / `1` / `2` / `3`（默认 `3`） | `0` 不处理；`1` 中止通信域并销毁进程；`2` 仅中止通信域；`3` 直接销毁进程而不调 `ncclCommAbort`（避免在损坏 CUDA 上下文里卡死）。常规弹性重启保持默认 `3`。 |
| `TORCH_NCCL_BLOCKING_WAIT` | `0` / `1`（默认非阻塞） | 控制 `Work.wait()` 是否阻塞等待完成；开启会破坏计算与通信重叠、压低 MFU，仅用于线下排障复现，生产保持关闭。 |
| `TORCH_NCCL_ENABLE_MONITORING` | `0` / `1`（建议 `1`） | 启动监控线程，当 watchdog 卡在 CUDA/NCCL 调用且超时无心跳时中止进程。 |
| `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` | 正整数秒（默认 `480`） | watchdog 心跳阈值；若通信组超时压到 180–300 s，心跳同步调至 120–240 s。 |
| `TORCH_NCCL_TRACE_BUFFER_SIZE` | `0` 禁用；正整数（教程默认/推荐 `2000`） | 每 Rank 内存环形缓冲区容量，零磁盘 I/O 记录最近 `N` 条集合通信事件与栈帧。 |
| `TORCH_NCCL_DUMP_ON_TIMEOUT` | `true` / `false`（默认 `false`） | 需在 `TORCH_NCCL_TRACE_BUFFER_SIZE > 0` 时生效；超时或异常时自动落盘各 Rank 诊断文件至 `TORCH_NCCL_DEBUG_INFO_TEMP_FILE`。 |
| `TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC` | 毫秒整数 | 退出前额外等待转储落盘的宽限窗；配合 `TORCH_NCCL_COORD_CHECK_MILSEC`（默认 `1000` ms）经 `TCPStore` 侧信道同步触发全员转储。 |
| `TORCH_NCCL_ENABLE_TIMING` | `0` / `1` | 记录集合通信起始 CUDA Event 以统计单次耗时，区分慢卡与真挂起。 |
| `TORCH_NCCL_DESYNC_DEBUG` | `0` / `1` | 开启集合通信脱同步定位；有额外协调开销，日常优先常驻 Flight Recorder。 |

调低进程组超时前需核查检查点写盘、`torch.compile` 首次编译与全量评估耗时：若存在 6–8 分钟同步阻塞，贸然把全局超时压到 60 s 会引发大面积误杀。成熟做法是将检查点迁为两阶段异步快照（[AI-07](./07-checkpoint-orchestration-ettr.md)），对纯训练通信组设置 120–180 s 超时，并用心跳线程兜住进程级失联。

### 2.3 Flight Recorder 实战：区分真故障、慢卡与 CPU 脱同步

常驻 `NCCL_DEBUG=INFO` 在万卡规模下会打爆本地盘且难以跨节点拼图[[10]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)[[11]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)。PyTorch 内置的 NCCL Flight Recorder（在 Llama 3 405B 16,384 卡预训练中大规模验证[[1]](https://arxiv.org/abs/2407.21783)[[7]](https://docs.pytorch.org/tutorials/prototype/flight_recorder_tutorial.html)）平时仅向各 Rank 内存环形缓冲写入元数据，超时或向 `TORCH_NCCL_DEBUG_INFO_PIPE_FILE` 命名管道写入信号时通过 `TCPStore` 触发全员落盘，再用 `fr_trace.py`（或 `torchfrtrace`）对齐分析[[7]](https://docs.pytorch.org/tutorials/prototype/flight_recorder_tutorial.html)：

```bash
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/var/log/nccl_fr/nccl_trace_rank_
export TORCH_NCCL_ENABLE_MONITORING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=240

# 超时汇集各节点文件后运行跨 Rank 对齐
torchfrtrace /mnt/shared/fr_dumps/job_20261213/ -o /mnt/shared/fr_dumps/summary.txt
python3 -m torch.distributed.flight_recorder.fr_trace /mnt/shared/fr_dumps/job_20261213/
```

对齐全部 Rank 的最后一个集合通信序号（`seq_id`）与状态后（与 Meta RSC 总结的跨 Rank 追溯方法一致[[2]](https://arxiv.org/abs/2410.21680)），通信挂起可确定性分流为三类：

1. **部分 Rank 未入队（CPU 侧脱同步 / Desync）**：多数 Rank 已进入 `seq_id = 4812`（`started`），个别 Rank 停在 `4811 completed`。硬件与网络通常无恙，根因在缺失 Rank 的控制流分歧、动态编译不对称或 DataLoader 卡死；开启 `TORCH_NCCL_TRACE_CPP_STACK=1` 抓缺失 Rank 栈帧定位，不误踢健康节点。
2. **全员已入队但未结束（硬件故障 vs 慢卡二分）**：所有 Rank 均进入 `4812 started` 而无一 `completed`。关联内核 `dmesg` 的 `NVRM: Xid` 与 RDMA 端口误码/断链，命中即属真硬件故障，立刻隔离换机；若无任何硬错，但 `TORCH_NCCL_ENABLE_TIMING=1` 显示某节点近 50 步耗时持续抬升（热降频、PCIe 降速或 PFC 反压），则属极端慢卡触发超时（在线慢卡识别与迟滞见 [AI-06](./06-stragglers-silent-corruption.md) 与 [CTL-19](https://zyaochen.github.io/sre-control/19-training-job-control/)）。
3. **个别 Rank 无转储文件**：1,023 个 Rank 完整落盘且共同指向同一失联对端，唯独 1 个 Rank 无转储，多为该节点发生 Xid 79 掉总线引发主机冻结、NVLink load/store 停顿卡死看门狗或电源故障，由节点级心跳与控制面直接接管隔离。

![Flight Recorder 按入队对齐把通信挂起拆成三类根因](assets/05-distributed-training-fault-tolerance/fig-04.svg)

## 第 3 章 · 训练控制面闭环编排：自动隔离、热备池与弹性重配置

检测与定位之后，平台控制面需要把「隔离坏机—豁免重试计数—热备补位—弹性建组」串成无人值守闭环，避免凌晨人工介入或坏机被原路抽回。

### 3.1 从检测到隔离的自动编排：NPD、`NoExecute` Taint 与 `podFailurePolicy`

Kubernetes 底座上有三个默认行为直接拖慢甚至破坏训练自愈：

1. **默认 300 秒 `not-ready` 容忍白烧 5 分钟**：节点控制器在失联时施加 `node.kubernetes.io/not-ready:NoExecute` 与 `unreachable:NoExecute` 污点，API Server 默认自动注入 `tolerationSeconds=300`[[17]](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/)。万卡训练 Pod 需显式将其缩至 30–60 s，并由健康控制器施加训练 Pod 不容忍的自定义硬件故障 `NoExecute` 污点实现零秒驱逐[[17]](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/)。
2. **Node Problem Detector（NPD）只报不修**：NPD 以 `DaemonSet` 运行 `SystemLogMonitor`（监控 `NVRM: Xid`）与 `CustomPluginMonitor`（周期核查 DCGM/IB），把持久硬件故障写为 `NodeCondition`、瞬态异常写为 `Event`[[19]](https://github.com/kubernetes/node-problem-detector)。NPD 本身不做 cordon/drain，需配下游节点自愈控制器（如 `MachineHealthCheck` 或 GPU Remediator），在 10 s 内依次完成 `cordon`、打 `gpu.ai/hardware-fault=true:NoExecute` 污点与触发离线复检。
3. **用 `podFailurePolicy` 拆分硬件驱逐与软件退出**：Kubernetes 自 v1.31 稳定提供 `podFailurePolicy` 与 `DisruptionTarget` Pod Condition[[18]](https://kubernetes.io/docs/concepts/workloads/controllers/job/)。Taint Manager 驱逐 Pod 时附加 `type: DisruptionTarget`，Job 规则配置 `action: Ignore` 即不消耗 `backoffLimit`，同时可对确定性配置退出码配置 `FailJob` 立刻止损：

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: llm-pretrain-8k
spec:
  backoffLimit: 6
  podFailurePolicy:
    rules:
      - action: Ignore
        onPodConditions:
          - type: DisruptionTarget
      - action: FailJob
        onExitCodes:
          containerName: trainer
          operator: In
          values: [42]
```

控制面执行顺序不可颠倒：**先完成坏节点的 `cordon` 与 `NoExecute` 标记，再通知调度器重建 Pod**。若先杀 Pod 再异步隔离，调度器可能在百毫秒内把替换 Pod 重新分配到刚空出 8 卡槽位的原坏机上。

![坏节点闭环自愈要在重新排程前完成隔离，再拉热备补位](assets/05-distributed-training-fault-tolerance/fig-05.svg)

### 3.2 热备池（Spare Pool）占比权衡：2% / 5% / 10% 的有效卡时算术

隔离坏机后，热备池水位决定作业是 3 分钟内满血续训还是停机苦等。用 `python3 calc/05.py` 第 2 节的泊松在修队列模型量化 0%–10% 热备占比对替换等待、作业级 ETTR 与全群净有效卡时占比（NetEff）的权衡：
- **基准条件**：$`N_{\text{active}} = 1{,}024`$ 台 8 卡节点（8,192 卡；另附 16,384 卡对照），按 Llama 3 意外失效率 $`r_f = 3.789`$（MTBI 6.19 h，日均中断 3.88 次）；固定开销 $`D + R_{\text{ckpt}} = 2 + 8 = 10.0\text{ min}`$，命中热备时换机建组 $`t_{\text{hot}} = 3.0\text{ min}`$；
- **在修队列与条件等待**：单机维修/RMA 周期 $`T_{\text{rep}} = 7`$ 天（另附 14 天敏感度），稳态同时在修节点数 $`K \sim \text{Poisson}(\mu_{\text{rep}})`$，$`\mu_{\text{rep}} = \Lambda_{\text{day}} \cdot T_{\text{rep}} = 27.16`$ 台（14 天时为 54.31 台）。当 $`k < S`$ 时热备命中，等待 $`t_{\text{hot}}`$；当 $`k \ge S`$ 时热备耗尽，等待当前 $`k + 1`$ 台在修机最早归队的条件期望 $`T_{\text{rep}} / (k + 1)`$；
- **总有效卡时标尺**：把采购备机的闲置税计入分母：

$$\text{NetEff}(S) = \frac{N_{\text{active}}}{N_{\text{active}} + S} \times \text{ETTR}(S)$$

| 作业规模与维修周期 | 热备比例 (台) | 命中率 $`P(\text{hit})`$ | 缺机率 $`P(\text{miss})`$ | 期望等待 $`\mathbb{E}[W]`$ | 作业 ETTR | 净有效率 NetEff | 日产出 (GPU·h/d) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8,192 卡 · 7 天 RMA（在修均值 27.16） | 0% (0) | 0.00% | 100.00% | 374.17 min | 49.14% | 49.14% | 96,612 |
| 8,192 卡 · 7 天 RMA | 2% (20) | 6.50% | 93.50% | 338.38 min | 51.58% | 50.60% | 101,417 |
| 8,192 卡 · 7 天 RMA | 3% (31) | 74.55% | 25.45% | 77.01 min | 81.01% | 78.63% | 159,271 |
| 8,192 卡 · 7 天 RMA | 4% (41) | 99.21% | 0.79% | 4.83 min | 96.16% | 92.46% | 189,056 |
| 8,192 卡 · 7 天 RMA | 5% (51) | 100.00% | 0.00% | 3.01 min | 96.61% | 92.03% | 189,952 |
| 8,192 卡 · 7 天 RMA | 7% (72) | 100.00% | 0.00% | 3.00 min | 96.62% | 90.27% | 189,955 |
| 8,192 卡 · 7 天 RMA | 10% (102) | 100.00% | 0.00% | 3.00 min | 96.62% | 87.86% | 189,955 |
| 8,192 卡 · 14 天 RMA（在修均值 54.31） | 2% (20) | 0.00% | 100.00% | 374.17 min | 49.14% | 48.20% | 96,612 |
| 8,192 卡 · 14 天 RMA | 5% (51) | 30.82% | 69.18% | 241.10 min | 59.65% | 56.82% | 117,272 |
| 8,192 卡 · 14 天 RMA | 7% (72) | 98.76% | 1.24% | 6.32 min | 95.79% | 89.50% | 188,326 |
| 8,192 卡 · 14 天 RMA | 10% (102) | 100.00% | 0.00% | 3.00 min | 96.62% | 87.86% | 189,955 |
| 16,384 卡 · 7 天 RMA（在修均值 54.31） | 2% (41) | 2.62% | 97.38% | 181.79 min | 49.18% | 48.21% | 193,376 |
| 16,384 卡 · 7 天 RMA | 4% (82) | 99.97% | 0.03% | 3.03 min | 93.44% | 89.84% | 367,414 |
| 16,384 卡 · 7 天 RMA | 5% (102) | 100.00% | 0.00% | 3.00 min | 93.45% | 89.02% | 367,475 |
| 16,384 卡 · 7 天 RMA | 10% (205) | 100.00% | 0.00% | 3.00 min | 93.45% | 84.95% | 367,475 |

这组算术划出三条容量决策线：
- **2% 热备低于稳态在修均值，形同虚设**：8,192 卡 7 天 RMA 下均值在修 27.16 台，20 台备机有 93.50% 的概率处于枯竭态，等待 338.38 min，NetEff 仅 50.60%。
- **4%–5% 落在 7 天 RMA 的高产甜区**：4%（41 台）跨越 $`\mu_{\text{rep}} + 2.5\sqrt{\mu_{\text{rep}}}`$ 拐点，命中率 99.21%、NetEff 触顶 92.46%；5%（51 台）命中率 100.00%、等待 3.01 min、NetEff 92.03%，留出应对批次波动的余量；10%（102 台）ETTR 仅多 0.01 个百分点到 96.62%，NetEff 却被闲置税拖回 87.86%。
- **RMA 周转期翻倍直接右移甜区**：14 天 RMA 下均值在修 54.31 台，5% 热备命中率跌到 30.82%（NetEff 56.82%），需配到 7%（72 台）才守住 89.50% NetEff。用可抢占推理或离线批任务填充热备空窗可摊薄闲置税（[AI-04](./04-train-infer-colocation.md)），跨 Pod 轨优化分域的搁浅备机核算见 [FAC-18](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)。

![8,192 卡配 4%–5% 热备净有效率最高，10% 反被闲置税拉低](assets/05-distributed-training-fault-tolerance/fig-06.svg)

### 3.3 弹性重配置编排：`torchrun` c10d、Kubeflow `PyTorchJob` 与 NVRx `ft_launcher`

热备偶发耗尽或跑在潮汐池时，需要弹性重配置在不退回全局排队队列的前提下动态协商成员：

1. **PyTorch Elastic (`torchrun`) 与 `C10dRendezvousBackend`**：`DynamicRendezvousHandler` 默认采用内置 `c10d` 后端（基于 `TCPStore`，不依赖外部 `etcd`），同时保证动态屏障（凑齐 `min`–`max` 节点）、排他性（Exclusivity，杜绝迟到节点裂脑成第二组）、全局一致的 `WORLD_SIZE`/`RANK` 分配与故障重协商[[8]](https://docs.pytorch.org/docs/stable/elastic/rendezvous.html)[[9]](https://docs.pytorch.org/docs/stable/elastic/run.html)：

```bash
torchrun \
  --nnodes=124:128 --nproc-per-node=8 --max-restarts=3 \
  --rdzv-id=pretrain-run-05 --rdzv-backend=c10d \
  --rdzv-endpoint=rendezvous-svc.train.svc:29400 \
  train.py --resume-latest
```

在并行拓扑边界上，纯 DDP/FSDP 改变节点数只需同步调整梯度累积步数保持 Global Batch Size 不变；3D 并行（TP × PP × DP）则需按整组 `TP × PP` 的整数倍调整 `DP` 维度，或优先用热备等量替换维持固定 World Size 避免检查点重分片。

2. **Kubeflow Training Operator（现 `kubeflow/trainer`，v1 API 公告于 2027-06-04 EOL）`PyTorchJob` `elasticPolicy`**：legacy v1 `PyTorchJob` 通过 `spec.elasticPolicy`（`rdzvBackend: c10d`、`minReplicas`、`maxReplicas`、`maxRestarts` 及可选 HPA `metrics`）在控制器中自动映射 `PET_*` 变量驱动 `torchrun`[[16]](https://github.com/kubeflow/trainer/blob/release-1.9/pkg/apis/kubeflow.org/v1/pytorch_types.go)。但 CRD 迁移期存在真实缺陷（第 5.3 节复盘的 Issue #1947 与 PR #2320[[22]](https://github.com/kubeflow/trainer/issues/1947)[[23]](https://github.com/kubeflow/trainer/pull/2320)），上线前需用故障注入实测验证环境变量与 Webhook 校验。
3. **Kubernetes 原生闭环 + NVIDIA Resiliency Extension（NVRx）**：千卡以上集群普遍解耦「平台级节点自愈（NPD + Taint + `podFailurePolicy` + 热备）」与「作业内快恢」。NVRx 提供区段级挂起检测与协调式作业内重启（`ft_launcher`）[[15]](https://github.com/NVIDIA/nvidia-resiliency-ext)。值得关注的是，NVRx 曾在早期提供进程内重启（`inprocess`），但在 v0.6.0 宣布弃用、v0.7.0 保持弃用，并于 v0.7.1（2026 年 11 月，PR #453）正式移除 `nvidia_resiliency_ext.inprocess` 包，官方迁移指引统一转向基于 `ft_launcher` 的多进程作业内重启（InJob restart）[[15]](https://github.com/NVIDIA/nvidia-resiliency-ext)；从工程边界看，一旦硬件 Xid 或 ECC 异常破坏原进程 CUDA 上下文，干净销毁并重建进程也比进程内恢复更稳健。

![三种弹性编排在依赖、容错边界与扩缩粒度上各有取舍](assets/05-distributed-training-fault-tolerance/fig-07.svg)

## 第 4 章 · 入列前主动健康预检与毒节点拦截

被动自愈有一个天然盲区：节点报 Xid 79 掉卡后被冷重启，空载开机 `nvidia-smi` 能识别全部 8 张卡，调度器误判其恢复健康并放回热备池，半小时后该机满载发热再次掉卡，拖着 1,024 卡作业连续陪葬。Meta RSC 将这类逃过常规检查、反复引发失败的机器定义为柠檬节点（Lemon Nodes）[[2]](https://arxiv.org/abs/2410.21680)。

### 4.1 为什么被动检测挡不住毒节点：Meta RSC 的 7 维柠檬信号

Meta 分析 RSC-1（2,000 节点）与 RSC-2（1,000 节点）跨 11 个月、400 万作业轨迹后指出，毒节点在导致作业失败释放后立刻变为「空闲节点」，反而会被调度器优先再分配给下一个大作业[[2]](https://arxiv.org/abs/2410.21680)。团队提炼出 7 个最相关的历史特征：`excl_jobid_count`（被作业手动排除次数，实证发现噪声大、相关性弱，不宜依赖人工黑名单）、`xid_cnt`（不同 Xid 错误数）、`tickets`（维修工单数）、`out_count`（被调度器摘除下线次数）、`multi_node_node_fails`、`single_node_node_fails` 与 `single_node_node_failure_rate`[[2]](https://arxiv.org/abs/2410.21680)。

借助这套历史管线，Meta 精准识别出 40 台柠檬节点——RSC-1 24 台（占 1.2% 节点，却影响 13% 日作业）、RSC-2 16 台（占 1.7% 节点），离线硬件复测准确率超 85%，根因分布为 GPU 28.2%、DIMM 20.5%、PCIe 15.4%、EUD 10.3%、NIC 7.7%、BIOS 7.7%、PSU 5.1%、Optics 2.6%、CPU 2.6%[[2]](https://arxiv.org/abs/2410.21680)。剔除这批毒节点后，512+ GPU 大作业失败率从 14% 降至 4%（完成率提升超 30%）。

### 4.2 分级主动健康预检体系：DCGM L1–L4、`nccl-tests` 与 Xid 分级动作

将毒节点挡在训练门外需按三道关卡匹配耗时与覆盖深度。NVIDIA DCGM Active Diagnostics（`dcgmi diag -r <level>`）在 Hopper 系统的官方实测耗时如下[[13]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)：

| 预检关卡 | 工具与命令 | 官方参考耗时（Hopper 8 卡） | 覆盖故障类型 | 处置动作 |
|---|---|---|---|---|
| 入列前快检（Prologue） | `dcgmi diag -r 1 -j` + Xid/行重映射 + 机内短 `all_reduce_perf` | `< 2.5 s`（DCGM L1）+ 20–40 s 通信基线 | 驱动/NVML 权限、Pending Row Remap、致命 Xid、NVLink 断联 | 任一项不达标拒绝入列并打隔离污点 |
| 失败后复检（Epilogue） | `dcgmi diag -r 2 -j` + 宿主机内 RNIC-GPU 环回 | `< 10.5 min`（4 卡 `< 2.5 min`） | PCIe 带宽退化、HBM 基础读写与带宽异常、RNIC 失配 | 隔离区跑完通过才允许回归热备池 |
| 深度烤机（柠檬复测） | `dcgmi diag -r 3 -j` + 同 ToR 跨机 `all_reduce_perf_mpi` | `< 35 min`（4 卡 `< 10 min`） | `diagnostic` 矩阵乘与显存校验、满载功耗/热压（`targeted_power`/`targeted_stress`）、`nvbandwidth`、`nccl_tests` | 两击致败节点需过 L3，失败直转维修 |
| 返修/交付验收 | `dcgmi diag -r 4 -j` + AzureHPC NHC 全套检验 | `< 2.25 h`（4 卡 `< 45 min`） | 长周期 HBM `memtest`、输入功耗脉冲（`pulse` / Input EDPp） | 新交付与 RMA 换卡归队前全量过门禁 |

主动预检还需补齐跨机互联与 Xid 精细分类：
- **NCCL 带宽与环回基准**：用 `nccl-tests` 的 `all_reduce_perf` 核查 `busbw`[[12]](https://github.com/NVIDIA/nccl-tests)。MegaScale（NSDI '24）采用两段轻量自检：先跑宿主机内 RNIC 到内存/GPU 的全网格 Loopback 与 RNIC-to-RNIC 测试查 PCIe 降速，再跑机内 GPU `all-to-all` 验 NVLink，最后与同 ToR 邻居节点跑跨机 `all-reduce` 验 RDMA[[4]](https://arxiv.org/abs/2402.15627)。
- **开源预检套件**：Microsoft AzureHPC Node Health Checks（`aznhc`）容器化封装了 `check_gpu_xid`、`check_nvsmi_healthmon`、`check_gpu_clock_throttling`、ECC/Row Remap（`check_gpu_ecc`）、STREAM 内存带宽（`check_cpu_stream`）与 InfiniBand 活跃链路检查，检查失败时返回非零退出码供编排侧拦截或摘除问题节点[[20]](https://github.com/Azure/azurehpc-health-checks)。
- **Xid 分级动作**（对照 NVIDIA 官方 Xid 目录[[14]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)）：Xid 63（ECC 内存错误触发的行重映射/页退役事件，官方推荐动作 `RESET_GPU_DEFERRED`）记录计数并排入计划维护复位；Xid 48 + Xid 94（收敛于单应用的不可纠正 ECC 错）重启应用并核查重映射；Xid 95（波及多应用的非收敛错误）与 Xid 64（行重映射失败）立刻隔离执行 `RESET_GPU` 并过 L3/L4，重映射耗尽即报修；Xid 79（`GPU has fallen off the bus`）立刻 Cordon + `NoExecute` 驱逐，冷重启后需通过 L3 烤机，复发直进 RMA。

### 4.3 毒节点连环重启损耗与健康预检 ROI 算术

用 `python3 calc/05.py` 第 3 节核算「单颗间歇性 Xid 毒节点混入 1,024 卡（128 台 8 卡节点）同步作业」的示意算例：毒节点满载每 1.5 h（90 min）触发一次 Xid 79/95，冷重启后空载正常；未调优控制面单次崩溃损耗 25 min（10 min 看门狗 + 10 min 恢复 + 5 min 回退），单次空烧 426.67 GPU·h（调优到 15 min 仍损 256.00 GPU·h）。小缓冲池（4 台备机）不隔离时重抽中同一毒节点的概率达 96.97%（128/132），每 110 min 周期仅净推进 85 min，窗口 ETTR 压在 77.27%；连续 1 / 2 / 3 / 5 / 8 / 10 次崩溃累计消耗 426.67 / 853.33 / 1,280.00 / 2,133.33 / 3,413.33 / 4,266.67 GPU·h（8 击历时 14.67 h，10 击 18.33 h）。

以无隔离 8 击（3,413.33 GPU·h）为基线，引入「45 s 全员入列预检（12.80 GPU·h）+ 失败后单节点 10 min DCGM L2 复检（1.33 GPU·h）+ 24 小时两击硬隔离」后的总代价如下：

| 防线配置（主动预检单次检出率 $`d`$） | 期望穿透次数 $`\mathbb{E}[C]`$ | 崩溃损耗 (GPU·h) | 预检开销 (GPU·h) | 总代价 (GPU·h) | 相对 8 击净省 (GPU·h) | ROI |
|---|---:|---:|---:|---:|---:|---:|
| 无预检、无隔离（基线 8 击） | 8.000 | 3,413.33 | 0.00 | 3,413.33 | 0.00 | — |
| 仅 24 h 两击硬隔离（$`d = 0\%`$） | 2.000 | 853.33 | 0.00 | 853.33 | 2,560.00 | — |
| 预检 $`d = 50\%`$ + 复检 + 两击 | 0.750 | 320.00 | 13.47 | 333.47 | 3,079.87 | 228.7× |
| 预检 $`d = 80\%`$ + 复检 + 两击 | 0.240 | 102.40 | 13.07 | 115.47 | 3,297.87 | 252.4× |
| 预检 $`d = 90\%`$ + 复检 + 两击 | 0.110 | 46.93 | 12.93 | 59.87 | 3,353.47 | 259.3× |
| 预检 $`d = 95\%`$ + 复检 + 两击 | 0.053 | 22.40 | 12.87 | 35.27 | 3,378.07 | 262.5× |

即便单次主动预检对间歇性毒节点的检出率只有 50%，叠加两击隔离即可将总损耗压低 90.2% 至 333.47 GPU·h（ROI 228.7×）；检出率达 90% 时压低 98.2% 至 59.87 GPU·h（ROI 259.3×）。预检只需几十秒，挡住的却是整个 World Size 陪葬重启的爆炸半径。

![90% 检出率的预检叠加两击隔离，将毒节点损耗压低 98%](assets/05-distributed-training-fault-tolerance/fig-08.svg)

## 第 5 章 · 典型故障与公开事故：万卡集群自愈、看门狗强杀与弹性编排缺陷

### 5.1 【公开事故】Meta Llama 3 405B 与 RSC 集群：万卡 419 次意外中断、NVLink 静默停顿与 40 台柠檬节点治理

- **来源与规模**：Meta Llama 3 论文第 3.3 节（arXiv:2407.21783）[[1]](https://arxiv.org/abs/2407.21783) 与 Meta RSC 论文（arXiv:2410.21680，覆盖 24,000 张 A100 跨 11 个月、400 万作业、逾 1.5 亿 GPU 小时）[[2]](https://arxiv.org/abs/2410.21680)。
- **事实与中断分布**：Llama 3 405B 在最多 16,384 张 H100 上 54 天快照期内发生 466 次作业中断（47 次固件/内核升级等计划中断，419 次意外中断，意外 MTBI 3.09 h），约 78% 源于确认或疑似硬件问题（含 Faulty GPU 148 次、HBM3 72 次、Software Bug 54 次、Network Switch/Cable 35 次、Host Maintenance 32 次、GPU SRAM 19 次、GSP 17 次、NIC 7 次、NCCL Watchdog Timeouts 7 次、SDC 6 次等）[[1]](https://arxiv.org/abs/2407.21783)。
- **控制面机制与成效**：针对 NVLink load/store 静默停顿不返错误码的难题，Meta 将 PyTorch 与 NCCLX 深度协同，在生产环境常驻内置 NCCL Flight Recorder，发生看门狗或心跳超时自动全量转储，并支持在线配置热开关深度追踪[[1]](https://arxiv.org/abs/2407.21783)。54 天 419 次意外中断与每日计划维护中仅有 3 次需大量人工干预，有效训练时间保持在 90% 以上[[1]](https://arxiv.org/abs/2407.21783)。在 RSC 集群上，7 特征柠檬节点检测管线检出 40 台故障机（RSC-1 24 台 / 1.2%、RSC-2 16 台 / 1.7%，准确率 >85%），将 512+ GPU 大作业失败率从 14% 压低到 4%[[2]](https://arxiv.org/abs/2410.21680)。

### 5.2 【公开事故】MegaScale（NSDI '24）万卡生产训练：心跳检测、多层轻量自检与 15 分钟内追平进度

- **来源与规模**：Ziheng Jiang 等人《MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs》（USENIX NSDI '24，arXiv:2402.15627），报告 12,288 张 GPU 上训练 175B 参数模型（55.2% MFU，较 Megatron-LM 提升 1.34×）的数周生产容错实践[[3]](https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng)[[4]](https://arxiv.org/abs/2402.15627)。
- **控制面闭环**：系统采用 Driver–Executor–Robust Training Daemon 架构，每节点常驻守护进程周期上报心跳。一旦 Driver 察觉进程异常或心跳超时，即挂起全部 Executor 并触发轻量自检——先执行宿主机内 RNIC-GPU/内存全网格 Loopback 与 RNIC-to-RNIC 测试，再跑机内 GPU `all-to-all` 与同 ToR 跨机 `all-reduce`[[4]](https://arxiv.org/abs/2402.15627)。锁定故障节点后，Driver 将封锁 IP 与 Pod 清单提交定制 Kubernetes 驱逐，换入通过自检的等量健康热备机，并从两阶段异步检查点（先数秒写入锁页宿主机内存，后台异步落盘 HDFS）恢复训练[[4]](https://arxiv.org/abs/2402.15627)。
- **实测成效**：数周生产故障记录中超过 90% 的异常（含 CUDA 错误与段错误）完成自动检测、定位与恢复；平均检测加诊断耗时低于 10 分钟，15 分钟内追平崩溃前训练进度，有效训练时间率保持在 90% 以上；同时通过 CUDA Event 计时揪出前向计算耗时偏慢约 10% 的少数计算慢宿主机（热力图显示异常主机约占 0.5%）并隔离，使 MFU 提升约 0.7%[[4]](https://arxiv.org/abs/2402.15627)。

![三套万卡系统均靠自动隔离压缩停训，Llama 3 与 MegaScale ETTR 超 90%](assets/05-distributed-training-fault-tolerance/fig-09.svg)

### 5.3 【公开事件·审计报告】PyTorch #126544 与 Kubeflow Trainer #1947 / #2320：看门狗绕过配置强杀与弹性策略编排缺陷

开源容错栈自身的边界缺陷同样会击穿恢复闭环：

1. **PyTorch Issue #126544（2024-05-17）**：当 NCCL 集合通信在途期间 CUDA 上下文损坏时，`ProcessGroupNCCL::WorkNCCL::finishedGPUExecutionInternal` 调用 `cudaEventQuery` 经 `c10_cuda_check_implementation` 抛出异常，`ncclCommWatchdog` 直接调用 `abort` 强杀 Python 进程，忽略用户设置的 `TORCH_NCCL_ASYNC_ERROR_HANDLING=0`（NoHandling）、`2`（CleanUpOnly）及 `TORCH_NCCL_ENABLE_MONITORING=0`，阻断框架侧优雅清理与错误通告[[21]](https://github.com/pytorch/pytorch/issues/126544)。这印证了第 3.3 节的结论：面对受损 CUDA 上下文，生产容错需以进程级/Pod 级隔离重拉为兜底防线。
2. **Kubeflow Trainer Issue #1947（2023-11-17 报告，2023-11-22 关闭）与 PR #2320（2024-11-04 提交，2024-12-05 合入）**：Issue #1947 披露了弃用 `elasticPolicy.nProcPerNode` 改用顶层 `spec.nprocPerNode: "2"` 并配 2 个 Worker 副本后，弹性模式将 `WORLD_SIZE` 错设为 `replicas`（2）而非 `replicas * nprocPerNode`（4）[[22]](https://github.com/kubeflow/trainer/issues/1947)；PR #2320 修复了配置 `elasticPolicy` 但省略 `Worker` 规格（仅留 `Master`）导致 `pytorch_defaults.go` 空指针崩溃的缺陷，在 Validating Webhook 中补齐至少定义 1 个 Worker 副本的校验[[23]](https://github.com/kubeflow/trainer/pull/2320)。升级训练编排组件前需以多机多卡故障注入实测 `WORLD_SIZE` 与驱逐替换链路。

### 5.4 【示意】单颗间歇性 Xid 79 毒节点绕过裸机启动自检，在 1,024 卡作业引发 8 轮连环重启

以下为按机制构造的示意场景，数字为算例（复算见 `python3 calc/05.py` 第 3 节）。

某 128 台 8 卡节点（1,024 卡）同步预训练作业配有 4 台缓冲备机（共 132 台），无入列压力预检与历史隔离门禁。22:00，`gpu-node-087` 的 3 号卡因供电瞬态跌落在满载 90 min 后抛出 `NVRM: Xid (PCI:0000:5a:00): 79, GPU has fallen off the bus`。

1. **空等与误放行**：作业沿用默认 600 s 看门狗，127 台健康节点空等 10 分钟后退出；守护脚本对故障机冷重启，空载识别出 8 张卡后立刻标回 `Ready`。
2. **96.97% 连环重抽**：作业重建时从 132 台节点重抽 128 台，`gpu-node-087` 被再次抽中概率高达 96.97%，单轮叠加 10 min 检测、10 min 加载与 5 min 回退白烧 426.67 GPU·h，随后满载 90 min 再次复发。
3. **整夜对账**：人工介入前的 14.67 小时内连续撞毁 8 轮，累计消耗 3,413.33 GPU·h，窗口 ETTR 被压死在 77.27%。若启用 45 s 全员入列预检、失败后 10 min 单机 DCGM L2 复检与 24 小时两击隔离，在 80%–90% 检出率下期望崩溃仅 0.240–0.110 次，含体检开销总代价仅 59.87–115.47 GPU·h，单夜挽回逾 3,297 GPU·h。

## 第 6 章 · Runbook：大规模分布式训练容错值班检查清单

值班收到「训练步进停滞」「NCCL 超时」「单作业 1 小时内重启超 2 次」或「节点 Xid 告警」时，逐条核验以下 12 项：

- [ ] **核对当前规模对应的理论 MTBI 基线**：运行 `python3 calc/05.py` 对照规模与集群 $`r_f`$ 的正常 MTBI（1,024 卡 49.49 h，16,384 卡 3.09 h）；24 h 实际中断超期望均值 2 倍时转入专项排查。
- [ ] **核验 `TORCH_NCCL_*` 看门狗与心跳开关**：执行 `env | grep -E '^(TORCH_NCCL_|NCCL_IB_)' | sort`；确认 `TORCH_NCCL_ASYNC_ERROR_HANDLING=3`、`TORCH_NCCL_BLOCKING_WAIT` 关闭、`TORCH_NCCL_ENABLE_MONITORING=1` 且 `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` 不大于进程组超时（120–240 s）。检查点异步化后可将训练通信超时收紧至 180 s。
- [ ] **检查 InfiniBand / RoCE 传输层超时**：核对 `NCCL_IB_TIMEOUT` 在 `20`–`22`（默认 `20` × `NCCL_IB_RETRY_CNT=7` 约 30.06 s），不设为 `0` 或 `>= 32`；密集出现 `ibv_poll_cq` 错误码 12 时查 `ibstat` 与交换机误码（[NET-20](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/)）。
- [ ] **采集并对齐 NCCL Flight Recorder 转储**：确认 `TORCH_NCCL_TRACE_BUFFER_SIZE=2000` 与 `TORCH_NCCL_DUMP_ON_TIMEOUT=1` 开启；超时后运行 `torchfrtrace <dump_dir> -o summary.txt`。部分 Rank 未入队判 CPU 脱同步并抓栈；全员已入队或个别无转储则查硬件。
- [ ] **核查宿主机致命 Xid 与行重映射**：执行 `dmesg -T | grep -i "NVRM: Xid" | tail -n 30` 与 `nvidia-smi --query-gpu=index,pci.bus_id,remapped_rows.pending,remapped_rows.failure,ecc.errors.uncorrected.volatile.total --format=csv`；命中 Xid 79、95、64 或 `remapped_rows.failure > 0` 立即隔离。
- [ ] **验证故障节点重排前已完成隔离**：执行 `kubectl get node <node> -o jsonpath='{.spec.unschedulable}{"\t"}{.spec.taints}{"\n"}'`；告警超 10 s 仍可调度则手动 `kubectl cordon <node>` 并打 `gpu.ai/hardware-fault=true:NoExecute` 污点。
- [ ] **核查 `not-ready` 容忍与 `podFailurePolicy`**：检查 Pod `tolerations` 与 Job `podFailurePolicy`；将默认 `tolerationSeconds: 300` 压至 30–60 s，并对 `DisruptionTarget` 配置 `action: Ignore`。
- [ ] **核对热备池水位与在修均值**：对照 `python3 calc/05.py` 的 $`\mu_{\text{rep}} + 2.5\sqrt{\mu_{\text{rep}}}`$（1,024 节点 7 天 RMA 配 4%–5%，14 天配 7%）；可用热备连续 24 h 低于 1.5% 触发扩容或压缩 RMA 周期。
- [ ] **隔离节点执行 DCGM L2/L3 复检**：归队前运行 `dcgmi diag -r 2 -j`（8 卡 Hopper `< 10.5 min`）；Xid 79/95/48 或 24 h 两击节点跑 `dcgmi diag -r 3 -j`（`< 35 min`），任一 `Fail` 转维修。
- [ ] **补位前运行 `all_reduce_perf` 巡检**：机内 8 卡与同 ToR 跨机跑 `all_reduce_perf -b 8M -e 2G -f 2 -g 8`，`busbw` 低于健康基线 90% 留在隔离区查链路。
- [ ] **巡检 24 h 与 28 天柠檬节点榜**：按 RSC 7 特征统计 `multi_node_node_fails`、`xid_cnt` 与 `out_count`；24 h 致败 2 次硬隔离，28 天前 2% 跑 `dcgmi diag -r 4 -j`（`< 2.25 h`）。
- [ ] **审计重启上限与 Kubeflow 弹性字段**：核对 `torchrun --max-restarts`（2–3）与外层重试乘积并接入零步进熔断；`PyTorchJob` `elasticPolicy` 核验 `WORLD_SIZE == replicas * nprocPerNode` 且已声明 `Worker`。

## 延伸阅读

- 📘 [AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额：Kueue、Volcano、抢占公平性与死锁规避](./02-gang-scheduling-quotas.md)：换机后防止残缺 Gang 作业在队列中死锁或循环抢占。
- 📘 [AI-03｜算力池化与调度｜拓扑感知调度与异构集群：NVLink 域、Rail 对齐与多代 GPU 混跑](./03-topology-aware-placement.md)：热备替换时保持 Rail 对齐与 NVLink 域完整。
- 📘 [AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md)：用可抢占离线任务填充热备池摊薄闲置税。
- 📘 [AI-06｜大规模训练运维｜掉队节点、降频与静默数据损坏：木桶效应放大、SDC 检出与在线巡检](./06-stragglers-silent-corruption.md)：承接慢卡在线定位与静默数据损坏（SDC）巡检。
- 📘 [AI-07｜大规模训练运维｜检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化](./07-checkpoint-orchestration-ettr.md)：异步检查点落盘与恢复风暴治理。
- 📎 [FAC-18｜AI 设施｜GPU 机群硬件故障统计：公开训练报告中的中断来源、故障率与备机比例](https://zyaochen.github.io/sre-facility/18-gpu-fleet-hardware-failures/)：器件级硬件失效率与分域搁浅备机算术。
- 📎 [CTL-19｜算力与流量护栏｜训练作业控制：慢节点检测、Checkpoint 间隔的 Young/Daly 公式与自动重启预算](https://zyaochen.github.io/sre-control/19-training-job-control/)：Young/Daly 检查点最优周期与步级控制环。
- 📎 [SYS-20｜AI 系统｜异构调度与万卡节点 SRE：DRA/MIG、DCGM 遥测、Xid/ECC 自愈、降频与静默损坏](https://zyaochen.github.io/sre-system/20-gpu-cluster-sre/)：单节点驱动、容器运行时与 Xid 内核自愈。
- 📎 [NET-20｜AI 基础设施｜万卡集群网络演进与运维：包喷洒、UEC、PD 分离 KV 网络、光模块闪断与慢节点定位](https://zyaochen.github.io/sre-network/20-gpu-fabric-sre/)：光模块闪断、RDMA 误码与织网级排障。
- 📎 [OBS-18｜AI 遥测与成本｜万卡硬件与通信遥测：DCGM SM 有效利用率、毫秒级功率/PFC 微突发高频采样与训练慢节点（Straggler）定位](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)：支撑容错控制面的 DCGM 与 RDMA 遥测采集。

## 参考文献

[1] Meta Llama Team. The Llama 3 Herd of Models. arXiv:2407.21783 (2024) [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[2] Apostolos Kokolis, Michael Kuchnik, John Hoffman, Adithya Kumar, Parth Malani, Faye Ma, Zachary DeVito, Shubho Sengupta, Kalyan Saladi, Carole-Jean Wu. Revisiting Reliability in Large-Scale Machine Learning Research Clusters. arXiv:2410.21680 (2025) [https://arxiv.org/abs/2410.21680](https://arxiv.org/abs/2410.21680)

[3] Ziheng Jiang, Haibin Lin, Yinmin Zhong, Qi Huang, Yangrui Chen, Zhi Zhang, Yanghua Peng, Xiang Li, Cong Xie, Shibiao Nong, Yulu Jia, Sun He, Hongmin Chen, Zhihao Bai, Qi Hou, Shipeng Yan, Ding Zhou, Yiyao Sheng, Zhuo Jiang, Haohan Xu, Haoran Wei, Zhang Zhang, Pengfei Nie, Leqi Zou, Sida Zhao, Liang Xiang, Zherui Liu, Zhe Li, Xiaoying Jia, Jianxi Ye, Xin Jin, Xin Liu. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. USENIX NSDI '24 (2024) [https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng](https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng)

[4] Ziheng Jiang et al. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs (Full Paper). arXiv:2402.15627 (2024) [https://arxiv.org/abs/2402.15627](https://arxiv.org/abs/2402.15627)

[5] PyTorch Authors. ProcessGroupNCCL Environment Variables — PyTorch Stable Documentation (2026) [https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html](https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html)

[6] PyTorch Authors. Distributed communication package — torch.distributed — PyTorch Stable Documentation (2026) [https://docs.pytorch.org/docs/stable/distributed.html](https://docs.pytorch.org/docs/stable/distributed.html)

[7] PyTorch Authors. Flight Recorder for Debugging Stuck Jobs — PyTorch Tutorials (2026) [https://docs.pytorch.org/tutorials/prototype/flight_recorder_tutorial.html](https://docs.pytorch.org/tutorials/prototype/flight_recorder_tutorial.html)

[8] PyTorch Authors. Rendezvous — PyTorch Distributed Elastic Documentation (2026) [https://docs.pytorch.org/docs/stable/elastic/rendezvous.html](https://docs.pytorch.org/docs/stable/elastic/rendezvous.html)

[9] PyTorch Authors. torchrun (Elastic Launch) — PyTorch Distributed Elastic Documentation (2026) [https://docs.pytorch.org/docs/stable/elastic/run.html](https://docs.pytorch.org/docs/stable/elastic/run.html)

[10] NVIDIA. Environment Variables — NVIDIA NCCL User Guide (2026) [https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

[11] NVIDIA. Troubleshooting — NVIDIA NCCL User Guide (2026) [https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)

[12] NVIDIA. nccl-tests: NCCL Performance and Correctness Benchmarks. GitHub Repository (2026) [https://github.com/NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests)

[13] NVIDIA. DCGM Diagnostics — NVIDIA Data Center GPU Manager Documentation (2026) [https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)

[14] NVIDIA. Analyzing Xid Errors Catalog — NVIDIA Xid Errors Documentation (2026) [https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)

[15] NVIDIA. NVIDIA Resiliency Extension (NVRx). GitHub Repository (2026) [https://github.com/NVIDIA/nvidia-resiliency-ext](https://github.com/NVIDIA/nvidia-resiliency-ext)

[16] Kubeflow Authors. PyTorchJob v1 API (`ElasticPolicy` definition) — kubeflow/trainer `release-1.9` (`pytorch_types.go`) (2025) [https://github.com/kubeflow/trainer/blob/release-1.9/pkg/apis/kubeflow.org/v1/pytorch_types.go](https://github.com/kubeflow/trainer/blob/release-1.9/pkg/apis/kubeflow.org/v1/pytorch_types.go)

[17] Kubernetes Authors. Taints and Tolerations (Taint-based Evictions) — Kubernetes Documentation (2026) [https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/)

[18] Kubernetes Authors. Jobs (Pod Failure Policy) — Kubernetes Documentation (2026) [https://kubernetes.io/docs/concepts/workloads/controllers/job/](https://kubernetes.io/docs/concepts/workloads/controllers/job/)

[19] Kubernetes SIG Node. Node Problem Detector. GitHub Repository (2026) [https://github.com/kubernetes/node-problem-detector](https://github.com/kubernetes/node-problem-detector)

[20] Microsoft Azure. AzureHPC Node Health Checks (aznhc). GitHub Repository (2026) [https://github.com/Azure/azurehpc-health-checks](https://github.com/Azure/azurehpc-health-checks)

[21] PyTorch Contributors. Issue #126544: ncclCommWatchdog always terminates the process and prevents error handling if CUDA context is corrupted. GitHub (2024) [https://github.com/pytorch/pytorch/issues/126544](https://github.com/pytorch/pytorch/issues/126544)

[22] Kubeflow Trainer Contributors. Issue #1947: The WORLD_SIZE environment variable for elastic policy is not getting set correctly. GitHub (2023) [https://github.com/kubeflow/trainer/issues/1947](https://github.com/kubeflow/trainer/issues/1947)

[23] Kubeflow Trainer Contributors. PR #2320: Validate pytorchjob workers are configured when elasticpolicy is configured. GitHub (2024) [https://github.com/kubeflow/trainer/pull/2320](https://github.com/kubeflow/trainer/pull/2320)

---

上一篇：[AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md) · [目录](./README.md) · 下一篇：[AI-06｜大规模训练运维｜掉队节点、降频与静默数据损坏：木桶效应放大、SDC 检出与在线巡检](./06-stragglers-silent-corruption.md)
