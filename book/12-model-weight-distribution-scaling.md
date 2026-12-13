# AI-12｜在线推理集群｜大模型冷启动、权重分发与推理自动伸缩：数十 GB 镜像拉取、P2P/RDMA 加载与队列信号扩缩

> **一句话**：传统微服务把扩容视作 10–30 秒内的无状态复制，而大语言模型在线推理串行背负数十 GB 运行时镜像、上百 GB 模型权重、主机内存向 HBM 的反序列化切分，以及 `torch.compile` 编译与 CUDA Graph 捕获五道关卡，裸拉一次冷启动动辄超过 9 分钟；叠加 Decode 阶段长期卡在 HBM 带宽墙、CPU 与 Tensor Core 利用率均不反映真实饱和度，照搬传统 HPA 会把集群锁死在「扩容永远迟到、热池极其昂贵」的两难境地。
>
> 🎯 **这篇文档解决什么问题**：在线推理集群的弹性运维有四个反直觉现象。流量翻倍触发扩容后，Pod 在 `ContainerCreating` 与 `NotReady` 间卡住 7–15 分钟，新副本就绪时老副本早已被超时重试拖垮；给 18 GB 推理镜像启用 FUSE 按需懒加载后，单节点冷启动反倒比整层下载更慢；同时拉起 16 个 70B 副本，原本 2 分钟拉完的权重因共享源站出口被打满而拖成 7 分半钟，源站流出 2.26 TB；哪怕给 vLLM 挂了持久化 PVC 存编译缓存，每次重建 Pod 依然重跑全量 `torch.compile`。
>
> 使用方式：第 1 章拆解 70B 五阶段冷启动预算与 CPU/算力 HPA 失灵机理；第 2 章对比 SOCI 并行拉取、P2P/RDMA 分发与本地 NVMe 缓存；第 3 章深入机内流式 H2D、`torch.compile` 缓存复用与 CUDA Graph 裁剪；第 4 章推导最小 Warm Pool 算术并用闭环仿真量化 KV 水位相对队列的 75 秒提前量；第 5 章剖析三起真实社区与厂商缺陷及一组推演。值班排障可直接翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **70B 冷启动五段串行，裸拉一次耗 543.2 s（9.05 min）**：对齐 [AI-09](./09-inference-queueing-kv-memory.md) 的 Llama 3.1 70B BF16 口径（70,553,706,496 参数、141.11 GB 十进制 / 131.42 GiB 二进制权重[[21]](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)）与 18.0 GB 压缩 / 42.0 GB 解压镜像，`calc/12.py` 算例拆解为冷节点（120.0 s）+ 10 Gbps 镜像解压（88.0 s）+ 10 Gbps 权重下载（141.1 s）+ 默认 `safetensors` 加载（64.1 s）+ 冷编译与图捕获（130.0 s）= 543.2 s。经预拉镜像、100 Gbps P2P 与编译缓存（T4）压至 71.2 s（快 7.63×）；本地 NVMe（T5）降至 55.1 s（快 9.86×）；主机 DRAM 休眠唤醒（T6）压至 17.0 s（快 31.90×），与 ServerlessLLM 通过多级近 GPU 存储降延迟 10–200 倍的方向一致[[1]](https://www.usenix.org/conference/osdi24/presentation/fu)。
- **并发扩容下源站直拉触发惊群坍塌，P2P 网格削掉九成以上出口**：共享 40 Gbps（5.0 GB/s 有效）源站下，同时扩容 16 个 70B 副本会把单副本带宽挤塌到 0.31 GB/s，权重下载拖到 451.5 s、出口 2.26 TB；32 副本退化至 0.16 GB/s、903.1 s 与 4.52 TB。引入 Dragonfly 或 Uber Kraken 一类 P2P 网格后[[12]](https://github.com/dragonflyoss/dragonfly)[[13]](https://github.com/uber/kraken)，冷源首拉仅拉 1 份（0.14 TB），16 / 32 副本分别省 93.75% 与 96.88% 出口，集群热种 100 Gbps 互传 21.3–22.6 s 完成。
- **LLM 容器改用 SOCI 并行拉取与机内流式直灌**：AWS SOCI v0.11.0 补齐非懒加载 `parallel_pull_unpack` 模式[[9]](https://github.com/awslabs/soci-snapshotter/blob/main/docs/parallel-mode.md)[[10]](https://github.com/awslabs/soci-snapshotter/releases/tag/v0.11.0)，多流分块下载加多核解压将 88.0 s 压至 22.2 s 且无 FUSE 读放大；权重侧用 Run:ai Model Streamer、Tensorizer 或 FastSafetensors（CLOUD '25 实测快 4.8–7.5 倍，4 卡 NVMe+GDS 达 26.4 GB/s）直接并行灌入 HBM[[2]](https://docs.vllm.ai/en/stable/models/extensions/runai_model_streamer/)[[3]](https://docs.vllm.ai/en/stable/models/extensions/tensorizer/)[[7]](https://github.com/foundation-model-stack/fastsafetensors)，并按 KServe PR #4970 关闭冗余 `storageInitializer` 落盘[[25]](https://github.com/kserve/kserve/pull/4970)。
- **冷启动每慢 1 分钟，Warm Pool 冗余成本刚性膨胀**：检测滞后 $`T_{\text{detect}} = 30\text{ s}`$、安全水位 80%、流量增速 10%/min 时，最小热池满足 $`h_{\min} = \alpha T_{\text{eff}}`$。T1（543.2 s，$`T_{\text{eff}} = 9.55\text{ min}`$）需 95.5% 热池（触发水位 40.9%），20 活跃副本机群（80×H100）要多养 80 张空卡（按 3 USD/卡时示意月耗 172,800 USD）；压到 T5（55.1 s，1.42 min）后热池缩至 14.2%（触发 70.1%），仅需 12 张卡（25,920 USD/月），净省 68 卡。
- **CPU/算力 HPA 全程哑火，KV 水位叠加等待队列双信号守住 TTFT SLO**：在 32→74 req/s 五分钟爬坡仿真（$`T_{\text{boot}} = 71.2\text{ s}`$）中，CPU 封顶 33.3%、Tensor Core 封顶 46.0%，70% HPA 全程 0 次触发，TTFT 冲至 383.70 s、破线 423 s；仅靠 `vllm:num_requests_waiting >= 2` 要等到 $`t = 180\text{ s}`$ 才触发，峰值 TTFT 38.11 s；改用 `vllm:kv_cache_usage_perc >= 65%` 提前 75 s 于 $`t = 105\text{ s}`$ 触发并叠加队列幅值，峰值 TTFT 压至 10.57 s；再配 16.7% 热池（14 副本），全程最高 TTFT 0.63 s、破线 0 s。

本篇落在全书四个核心维度上：时延与显存把 [AI-09](./09-inference-queueing-kv-memory.md) 的 KV 池上限转化为扩缩提前量与 TTFT 保护公式；算力与拓扑说明本地 NVMe 亲和与 TP=4 调度对扩容落地的约束；正确性与韧性剖析编译缓存哈希漂移、惊群与探针重启循环；效能与经济性把冷启动秒数直接换算为 Warm Pool 空卡成本。通用 HPA 与预测缓冲见 [CTL-09](https://zyaochen.github.io/sre-control/09-autoscaling-loops/) 与 [CTL-10](https://zyaochen.github.io/sre-control/10-predictive-scaling-headroom/)，制品库与容器存储底层见 [PLT-06](https://zyaochen.github.io/sre-platform/06-artifact-registry-image-distribution/) 与 [SYS-12](https://zyaochen.github.io/sre-system/12-overlayfs-oci-cri/)。

![推理弹性闭环由四层衔接，任一层拖慢都吃掉热池余量](assets/12-model-weight-distribution-scaling/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 冷启动预算与 HPA 失灵 | 70B 扩容为何拖到 9 分钟，CPU/GPU HPA 为何哑火 | 五阶段串行拆解、带宽墙下算力信号盲区 | `calc/12.py`、Pod Event 时间戳 |
| 第 2 章 · 镜像与权重分发加速 | 懒加载为何反慢，并发扩容惊群怎么解 | SOCI `parallel_pull_unpack`、Dragonfly/Kraken P2P、LocalModelCache | `soci-snapshotter`、`dfdaemon`、Image Volume |
| 第 3 章 · 机内加载与运行时预热 | 权重落盘后为何仍等 3 分钟，编译缓存为何失效 | Run:ai Streamer / FastSafetensors、`torch_compile_cache`、CUDA Graph 裁剪 | vLLM 启动日志、`VLLM_CACHE_ROOT` |
| 第 4 章 · 推理信号扩缩与热池算术 | 提前多久触发扩容，Warm Pool 留多少卡划算 | 最小热池公式、KV 水位 75 s 提前量、双信号控制环、EPP 路由 | KEDA + Prometheus、Ray Serve、InferencePool |
| 第 5 章 · 典型故障与公开事故 | 真实生产中冷启动缓存与初始化怎么翻车 | vLLM 残余预热、Dynamo 哈希漂移、KServe 冗余落盘、惊群推演 | 上游 Issue/PR 日志与算例对照 |
| 第 6 章 · Runbook | 线上扩容超 90 s 或扩缩振荡，逐段排查什么 | 12 条量化检查项、PromQL 与止损处置 | `kubectl describe`、PromQL、`calc/12.py` |

## 第 1 章 · 大模型冷启动五阶段拆解：为何一次扩容拖到 5–15 分钟

常规无状态服务把水平扩容当成 10–30 秒内的轻量副本复制；把同一套假设搬到 70B 在线推理集群上，控制环会立刻撞上两个数量级以上的物理滞后。

### 1.1 常规微服务与 70B 推理实例的量级断层

依据 Meta Llama 3.1 70B Instruct 的 `config.json`[[21]](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)（80 层、`hidden_size=8192`、64 查询头、8 组 GQA 键值头、中间层 28,672、词表 128,256、`bfloat16`，口径对齐 [AI-09](./09-inference-queueing-kv-memory.md)），精确参数量 70,553,706,496（70.55B），BF16 权重总计 141.11 GB（十进制）即 131.42 GiB（二进制）。4×H100 SXM（TP=4）实例除 141.11 GB 权重外，还需拉取含 CUDA、NCCL、PyTorch、FlashAttention 与 vLLM 的容器镜像（压缩约 12–25 GB、解压 30–55 GB，`calc/12.py` 取 18.0 GB / 42.0 GB 基准）。

体量跃升之外，推理副本还包含两类常规微服务不存在的重型初始化：一是按 TP=4 跨卡切片并经主机内存/PCIe 写入每卡 32.85 GiB HBM（节点拓扑见 [SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)）；二是 vLLM V1 默认启用 `torch.compile` 算子融合、显存探针（Profile Run）与数十档批大小的 CUDA Graph 预捕获[[4]](https://docs.vllm.ai/en/stable/design/torch_compile/)[[22]](https://github.com/vllm-project/vllm/issues/19824)。未优化集群里这五段严格串行，前一段未结束则后一段无法开始，直接累加为漫长的纯滞后 $`T_{\text{boot}}`$。

### 1.2 从触发扩容到 Ready 的五阶段全链路预算

`calc/12.py` 在 4×H100 TP=4 基准下对比了六档端到端冷启动预算：

| 冷启动档位 | 节点 (s) | 镜像 (s) | 权重网络 (s) | HBM 加载 (s) | 预热与图 (s) | 总耗时 | 相对 T1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1 冷节点 + 10G 对象存储 + 无缓存 | 120.0 | 88.0 | 141.1 | 64.1 | 130.0 | 543.2 s (9.05 min) | 1.00× |
| T2 热节点 + 10G 对象存储 + 无缓存 | 5.0 | 88.0 | 141.1 | 64.1 | 130.0 | 428.2 s (7.14 min) | 1.27× |
| T3 热节点 + SOCI 并行 + 25G 流式 + 缓存 | 5.0 | 22.2 | 56.4 | 4.0 | 38.0 | 125.6 s (2.09 min) | 4.32× |
| T4 预拉镜像 + 100G P2P/RDMA + 缓存 | 5.0 | 2.0 | 16.1 | 10.1 | 38.0 | 71.2 s (1.19 min) | 7.63× |
| T5 预拉镜像 + 本地 NVMe + 缓存 | 5.0 | 2.0 | 0.0 | 10.1 | 38.0 | 55.1 s (0.92 min) | 9.86× |
| T6 预拉镜像 + DRAM 预驻留 + 唤醒 | 5.0 | 2.0 | 0.0 | 4.0 | 6.0 | 17.0 s (0.28 min) | 31.90× |

注：示意接口参数——10G/25G 有效带宽按 80% 效率取 1.0 / 2.5 GB/s，100G 集群 P2P/RDMA 按 70% 取 8.75 GB/s；单核 gzip 解压 0.6 GB/s（42.0 GB 耗 70.0 s），8 核并行解压 2.8 GB/s（15.0 s）；默认 `safetensors` 2.2 GB/s，并行流式 NVMe/GDS 跨 4 卡 14.0 GB/s，锁页 DRAM 跨 4 条 PCIe 35.0 GB/s；冷预热 130.0 s = 15.0 s 进程插件 + 70.0 s `torch.compile` + 45.0 s CUDA Graph，命中缓存 38.0 s = 15.0 s 引擎基线 + 8.0 s Dynamo 加载 + 15.0 s 裁剪图捕获。

![70B 冷启动从 543.2 s 压到 17.0 s，降幅达 31.9 倍](assets/12-model-weight-distribution-scaling/fig-02.svg)

时间轴揭示三条规律：第一，单点优化会被其余段锁死——换常驻热节点（T2）仍耗 428.2 s（7.14 min），其中权重（205.2 s）与编译图捕获（130.0 s）占去 78.3%，叠加并发限流即可轻松越过 10–15 分钟。第二，压到 1 分钟（60 s）目标线附近（T4 71.2 s、T5 55.1 s）后，瓶颈翻转为 38.0 s 的引擎基线、编译加载与图捕获（占比 53.4%–69.0%）。第三，跨进 20 s 以内（T6 17.0 s）无法靠冷进程实现，需保留已初始化上下文并做休眠唤醒。

![冷启动五阶段串行叠加，热节点下权重与编译占逾七成](assets/12-model-weight-distribution-scaling/fig-03.svg)

排障第一步是用 Pod 事件时间戳与引擎日志对账，暴露未入日志的启动前底噪：

```bash
kubectl get pod "$POD" -n "$NS" -o json | jq -r '.status.conditions[] | "\(.type)\t\(.lastTransitionTime)"'
kubectl logs "$POD" -n "$NS" | grep -E "Loading weights|torch_compile_cache|Dynamo bytecode|Graph capturing|init engine"
```

### 1.3 传统 CPU 与 GPU 算力 HPA 为何在推理池上失灵

Kubernetes HPA 的标准扩缩公式为[[18]](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)：

$$\text{desiredReplicas} = \left\lceil \text{currentReplicas} \times \frac{\text{currentMetricValue}}{\text{desiredMetricValue}} \right\rceil$$

套用到 LLM 推理 Pod 上，三类常规硬件信号全部失真：
- **CPU 利用率长期低位**：CPU 仅承担 HTTP 解析、分词与调度循环。在 `calc/12.py` 仿真里，即使副本已满 111 条活跃并发、外部排队 1,149.1 条、TTFT 达 383.70 s，CPU 峰值仍仅 33.3%，永远触不到 70% HPA 线。
- **GPU Duty Cycle（`DCGM_FI_DEV_GPU_UTIL`）二值化饱和**：该指标只统计采样期内是否有任意 Kernel 在跑（遥测口径见 [OBS-18](https://zyaochen.github.io/sre-observability/18-gpu-rdma-hardware-telemetry/)），1 条流式请求就足以将其顶到 90%–100%，完全分辨不出 1 并发与 100 并发。
- **Tensor Core 活跃度（`DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`）被带宽墙压低**：[AI-09](./09-inference-queueing-kv-memory.md) Roofline 算例已证，4×H100 跑 70B Decode 满池时算术强度仅 58.4 FLOP/B，实得算力仅占有效屋顶 26.0%。在 `calc/12.py` 仿真中，Tensor Core 峰值止步 46.0%，70% 目标全程哑火；若按低利用率缩容，反会在高并发 Decode 期误杀健康副本。

推理集群的真实饱和度由引擎内部指标 `vllm:kv_cache_usage_perc` 与 `vllm:num_requests_waiting` 直接刻画[[5]](https://docs.vllm.ai/en/stable/usage/metrics/)。

## 第 2 章 · 镜像与权重分发加速：懒加载陷阱、SOCI 并行、P2P/RDMA 与本地 NVMe

把 18.0 GB 镜像与 141.11 GB 权重快速送到新节点，是削减冷启动的最大杠杆，但通用容器的懒加载经验在 LLM 场景需要反转。

### 2.1 镜像惰性加载的适用边界：eStargz、SOCI 与并行拉取

默认 containerd `overlayfs` 串行拉取加单核 gzip 解压（底层见 [SYS-12](https://zyaochen.github.io/sre-system/12-overlayfs-oci-cri/)），18.0 GB 压缩 / 42.0 GB 解压在 1.0 GB/s 网络与 0.6 GB/s 解压下耗 88.0 s。社区两条懒加载路线分别是改写层格式的 containerd `stargz-snapshotter`（eStargz）[[11]](https://github.com/containerd/stargz-snapshotter) 与不改动原镜像、外挂 zTOC 索引的 AWS `soci-snapshotter`（SOCI）[[8]](https://github.com/awslabs/soci-snapshotter)。

但在 LLM 推理镜像上，纯 FUSE 懒加载常适得其反：常规服务启动仅读 5%–15% 镜像字节，而 vLLM/SGLang 启动 `import torch` 并加载 CUDA/cuBLAS/FlashAttention/NCCL 动态库时，几秒内会密集扫过绝大部分文件。FUSE 把顺序本地读拆成数千次同步 HTTP Range 请求，反倒拖慢冷启动。AWS `soci-snapshotter` 因此在 2025 年 6 月 v0.11.0 引入非懒加载 `parallel_pull_unpack` 模式[[9]](https://github.com/awslabs/soci-snapshotter/blob/main/docs/parallel-mode.md)[[10]](https://github.com/awslabs/soci-snapshotter/releases/tag/v0.11.0)：多连接分块并发下载落本地缓冲文件，再多核并行解压多层，将 88.0 s 压至 22.2 s（快 3.96×）且运行期零 FUSE 开销（前提是临时盘写带宽不设低上限）。

架构上将百 GB 权重与运行时镜像彻底解耦：18 GB 代码镜像走 DaemonSet 预拉（T4/T5 仅 2.0 s 挂载）或 SOCI 并行拉取；权重通过 Kubernetes 只读 Image Volume 挂载[[19]](https://kubernetes.io/docs/tasks/configure-pod-container/image-volumes/)，复用 OCI 鉴权与节点内容缓存，引擎小版本升级不触发百 GB 权重重拉：

```yaml
volumes:
  - name: model-weights
    image:
      reference: registry.example.com/models/llama-3.1-70b-instruct:bf16-v1
      pullPolicy: IfNotPresent
```

### 2.2 并发扩容的惊群效应与 P2P/RDMA 网格分发

单节点测速容易掩盖大规模扩容的源站惊群（制品库与对象存储限流见 [PLT-06](https://zyaochen.github.io/sre-platform/06-artifact-registry-image-distribution/)、[DATA-18](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)）。`calc/12.py` 对照 40 Gbps 共享源站（5.0 GB/s 有效）直拉与 100 Gbps（8.75 GB/s 有效）集群内 P2P 网格：

| 同时扩容 $`K`$ | 直拉单副本带宽 | 直拉耗时 | 源站总出口 | P2P 冷源首拉 | P2P 集群热种 | 源站出口节省 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.00 GB/s | 141.1 s | 0.14 TB | 141.1 s | 16.1 s | 0.00% |
| 4 | 1.00 GB/s | 141.1 s | 0.56 TB | 141.8 s | 18.7 s | 75.00% |
| 8 | 0.62 GB/s | 225.8 s | 1.13 TB | 142.2 s | 20.0 s | 87.50% |
| 16 | 0.31 GB/s | 451.5 s | 2.26 TB | 142.5 s | 21.3 s | 93.75% |
| 32 | 0.16 GB/s | 903.1 s | 4.52 TB | 142.9 s | 22.6 s | 96.88% |

![四条镜像与权重分发路线在扩容并发与运维成本上分化](assets/12-model-weight-distribution-scaling/fig-04.svg)

直拉越过 $`K=4`$ 后带宽按 $`1/K`$ 坍塌：$`K=16`$ 拖到 451.5 s、流出 2.26 TB；$`K=32`$ 退化至 0.16 GB/s、903.1 s（15.05 min）与 4.52 TB。CNCF 毕业项目 Dragonfly 通过 Seed Peer 从源站仅拉 1 份并经 `dfdaemon` 分片流式扩散[[12]](https://github.com/dragonflyoss/dragonfly)；Uber Kraken 在繁忙生产集群中日分发超 100 万个 Blob（含 10 万个 1 GB+ 对象），峰值 30 s 内分发 20,000 个 100 MB–1 GB 对象[[13]](https://github.com/uber/kraken)。算例中 P2P 冷源首拉仅出 0.14 TB（16 / 32 副本省 93.75% / 96.88%），32 副本稳在 142.9 s；发布前预热热种节点后，100 Gbps 东西向或 RDMA 网络（拥塞隔离见 [NET-19](https://zyaochen.github.io/sre-network/19-rdma-rocev2-pfc/)）互传仅需 21.3–22.6 s。部署时需给 P2P 设独立带宽限速，避免冲刷在途 PD 分离 KV 传输网（[AI-10](./10-prefill-decode-disaggregation.md)）。

![并发扩容到 32 副本，源站直拉拖至 903.1 s 而 P2P 稳在 22.6 s](assets/12-model-weight-distribution-scaling/fig-05.svg)

### 2.3 近 GPU 本地存储分层与局部性调度

对高频热点模型，最快的传输是零网络传输。Fu 等人在 ServerlessLLM（OSDI '24）中利用 GPU 节点闲置的本地 NVMe 与大内存，结合顺序分块检查点格式、多级加载流水线与局部性感知调度，将冷启动与推理延迟降低 10–200 倍[[1]](https://www.usenix.org/conference/osdi24/presentation/fu)。在 Kubernetes 生态中，KServe 通过 `LocalModelCache`、`LocalModelNamespaceCache` 与 `LocalModelNodeGroup` CRD 将热点权重预拉到本地持久卷并由同节点多副本只读共享[[15]](https://kserve.github.io/website/docs/model-serving/generative-inference/modelcache/localmodel)，将网络段清零（T4 71.2 s → T5 55.1 s）。为避免本地盘容不足与硬亲和引发调度碎片（[AI-03](./03-topology-aware-placement.md)），生产中采用分层策略：主力热模型走 `LocalModelCache` 配软亲和，长尾模型走 Dragonfly P2P 网格。

## 第 3 章 · 机内加载与运行时预热：流式反序列化、`torch.compile` 缓存与 CUDA Graph

权重落地或抵达网卡之后，默认单流加载与冷编译仍会吃掉 194.1 s（64.1 s + 130.0 s），成为 1 分钟弹性门槛后的主导段。

### 3.1 从 `safetensors` 单流 `mmap` 到并行流式直灌 GPU

Hugging Face `safetensors` 避免了 `pickle` 的安全隐患并支持零拷贝映射[[6]](https://huggingface.co/docs/safetensors/en/index)，但在 NFS/Lustre 上默认懒 `mmap` 会退化为浅队列随机小读（底层 I/O 见 [SYS-19](https://zyaochen.github.io/sre-system/19-ai-storage-checkpoint/)），而串联落盘再单流切分拷 HBM（64.1 s）还容易抬高容器 RSS 触发 OOM。三条机内加速路径如下：
- **Run:ai Model Streamer（`--load-format runai_streamer`）**：原生直读 `safetensors`，多线程并发经受控 CPU 环形缓冲流式灌入 GPU，支持本地盘与 S3/GCS/Azure Blob 及分布式流式[[2]](https://docs.vllm.ai/en/stable/models/extensions/runai_model_streamer/)。配合 KServe PR #4970 关闭冗余 `storageInitializer` InitContainer[[25]](https://github.com/kserve/kserve/pull/4970)，网络与 HBM 流水线重叠（T3 56.4 s + 4.0 s 收尾，合计 60.4 s）：

```bash
vllm serve s3://prod-models/meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 4 \
  --load-format runai_streamer --model-loader-extra-config '{"concurrency":16,"memory_limit":5368709120,"distributed":true}'
```

- **FastSafetensors（`--load-format fastsafetensors`）**：面向本地 NVMe 与 3FS 等并行存储的多线程加载器，支持 GPUDirect Storage（GDS）。其引用的 CLOUD 2025 实测较默认反序列化快 4.8–7.5 倍，4 卡加载 Llama-70B 达 26.4 GB/s NVMe+GDS 吞吐[[7]](https://github.com/foundation-model-stack/fastsafetensors)。按保守 14.0 GB/s 有效吞吐算，141.11 GB 入 HBM 仅 10.1 s（T4/T5）。
- **CoreWeave Tensorizer（`--load-format tensorizer`）**：预先将张量序列化为连续可流式格式（可选加密），运行期从盘、HTTP 或 S3 直接反序列化入 GPU，缩短启动时间并压低 CPU 内存峰值[[3]](https://docs.vllm.ai/en/stable/models/extensions/tensorizer/)，代价是维护离线转制制品。

### 3.2 `torch.compile` 持久化缓存与缓存失效陷阱

vLLM V1 默认启用 `torch.compile`[[4]](https://docs.vllm.ai/en/stable/design/torch_compile/)。Llama-70B-FP8（TP=8）冷编译中，Dynamo 字节码转换耗约 15 s、Inductor 编译耗约 70 s[[22]](https://github.com/vllm-project/vllm/issues/19824)。vLLM 会对配置因子做哈希后写入 `~/.cache/vllm/torch_compile_cache/<hash>/rank_0_0`（受 `VLLM_CACHE_ROOT` 控制）[[4]](https://docs.vllm.ai/en/stable/design/torch_compile/)。生产复用需防三类陷阱：其一，不在可写共享 PVC 上让多 Pod 并发冷写，改由发布期单副本 Job 在同型号 GPU 上离线预热后以只读卷挂载；其二，防止编排层把动态 Pod/连接 ID 注入引擎配置污染目录哈希（见第 5.2 节 Dynamo #10695[[24]](https://github.com/ai-dynamo/dynamo/issues/10695)）；其三，异构集群按 GPU SKU 隔离缓存路径避免架构错配重编译；另需留意 vLLM 预编译的 FlashAttention 二进制仅覆盖 SM80/SM90，在非 SM80/SM90 卡型上还会在首条请求触发 30–60 s 动态 PTX 编译[[22]](https://github.com/vllm-project/vllm/issues/19824)。

### 3.3 CUDA Graph 捕获裁剪、引擎基线与休眠唤醒

权重 10.1 s 入 HBM 且编译缓存命中（8.0 s）后，仍剩三块硬耗时：TP=8 手动 P2P 自检可耗约 60 s，固定验证机型配 `VLLM_SKIP_P2P_CHECK=1` 可跳过[[22]](https://github.com/vllm-project/vllm/issues/19824)；默认至多 51 档（512 上限按 `[1, 2, 4] + range(8, 256, 8) + range(256, 513, 16)` 生成，Blackwell 1024 上限下更多）的 CUDA Graph 捕获在 70B 上可耗约 60 s[[22]](https://github.com/vllm-project/vllm/issues/19824)（`calc/12.py` 冷基线取 45.0 s），按线上真实并发裁剪 `cudagraph_capture_sizes` 至 12–16 档可压到 15.0 s（避免用 `--enforce-eager` 牺牲稳态 ITL）；Python 导入、插件探测与子进程派生底噪约 15.0 s。全链路机内耗时由此从 194.1 s 压至 48.1 s。

![机内加速用流式加载与缓存复用，把 194.1 s 压到 48.1 s](assets/12-model-weight-distribution-scaling/fig-06.svg)

若需进入 20 s 以内（T6 17.0 s），可将温备或混部实例置于休眠态：把权重卸载至锁页主机 DRAM、保留已编译图与 CUDA 上下文，按 35.0 GB/s 跨 4 条 PCIe 4.0 s 拷回 + 6.0 s 唤醒校验（混部与休眠缺陷边界见 [AI-04](./04-train-infer-colocation.md) 与 [AI-08](./08-training-data-pipeline-posttrain.md) 5.2 节）。同时 `startupProbe` 预算需覆盖实测 P99 冷启动的 1.5 倍以上，防探针误杀循环（[RT-17](https://zyaochen.github.io/sre-runtime/17-graceful-shutdown-startup-probes/)）。

## 第 4 章 · 推理专属自动伸缩：信号提前量、Warm Pool 算术与防抖控制环

压缩 $`T_{\text{boot}}`$ 之后，弹性平台的核心算术落在两个问题上：给定时延与增速，Warm Pool 要留多大；控制器用哪个信号才能抢出足够提前量。

### 4.1 流量爬坡与冷启动滞后下的最小 Warm Pool 算术

设检测滞后为 $`T_{\text{detect}}`$（如 15 s 抓取 + 15 s 控制同步 = 30 s），有效总滞后为 $`T_{\text{eff}} = T_{\text{detect}} + T_{\text{boot}}`$（通用推导见 [CTL-09](https://zyaochen.github.io/sre-control/09-autoscaling-loops/)、[CTL-10](https://zyaochen.github.io/sre-control/10-predictive-scaling-headroom/)）。安全 KV 水位取 $`u_{\text{safe}} = 80\%`$（[AI-09](./09-inference-queueing-kv-memory.md)），流量相对增速为 $`\alpha`$（%/min），则不越红线所需的最小热池余量 $`h_{\min}`$ 与最高扩容触发水位 $`u_{\text{trigger}}`$ 为：

$$T_{\text{eff}} = T_{\text{detect}} + T_{\text{boot}}, \qquad h_{\min} = \alpha \cdot \frac{T_{\text{eff}}}{60}, \qquad u_{\text{trigger}} = \frac{u_{\text{safe}}}{1 + h_{\min}}$$

代入 `calc/12.py` 六档 $`T_{\text{boot}}`$（20 活跃副本 = 80×H100，按 3 USD/卡时示意测算 10%/min 爬坡月度冗余成本）：

| 冷启动档位 ($`T_{\text{boot}}`$) | $`T_{\text{eff}}`$ | 5%/min 热池 / 触发 | 10%/min 热池 / 触发 | 20%/min 热池 / 触发 | 20 副本热池 (10%/min) | 月度冗余示意成本 |
|---|---:|---:|---:|---:|---:|---:|
| T1 冷节点裸拉 (543.2 s) | 9.55 min | 47.8% / 54.1% | 95.5% / 40.9% | 191.1% / 27.5% | 20 副本 (80 卡) | 172,800 USD |
| T2 热节点裸拉 (428.2 s) | 7.64 min | 38.2% / 57.9% | 76.4% / 45.4% | 152.7% / 31.7% | 16 副本 (64 卡) | 138,240 USD |
| T3 SOCI+25G 流式 (125.6 s) | 2.59 min | 13.0% / 70.8% | 25.9% / 63.5% | 51.9% / 52.7% | 6 副本 (24 卡) | 51,840 USD |
| T4 预拉+P2P (71.2 s) | 1.69 min | 8.4% / 73.8% | 16.9% / 68.5% | 33.7% / 59.8% | 4 副本 (16 卡) | 34,560 USD |
| T5 本地 NVMe (55.1 s) | 1.42 min | 7.1% / 74.7% | 14.2% / 70.1% | 28.4% / 62.3% | 3 副本 (12 卡) | 25,920 USD |
| T6 DRAM 唤醒 (17.0 s) | 0.78 min | 3.9% / 77.0% | 7.8% / 74.2% | 15.7% / 69.2% | 2 副本 (8 卡) | 17,280 USD |

![冷启动越慢热池越贵：543.2 s 需 95.5% 冗余而 55.1 s 仅需 14.2%](assets/12-model-weight-distribution-scaling/fig-07.svg)

这张表把冷启动直接换算成现金（单位经济学见 [AI-19](./19-ai-finops-unit-economics.md)）：T1 裸拉在 10%/min 爬坡下需要 95.5% 冗余（额外养 80 张空 H100、月耗 172,800 USD），20%/min 更膨胀到 191.1%；压至 T4（71.2 s）与 T5（55.1 s）后，热池缩至 16.9%（16 卡、34,560 USD/月）与 14.2%（12 卡、25,920 USD/月），T1→T5 净省 68 卡（146,880 USD/月）。冷启动低于 55 s 后，30 s 检测滞后占去 T6 总滞后 47.0 s 的 63.8%，进一步收益来自缩短指标采集与控制周期。

### 4.2 闭环信号仿真：KV 水位 75 秒提前量与双信号融合

`calc/12.py` 在 600 s 闭环里对照五种扩缩信号：初始 12 副本（单副本 KV 池 460,663 Token、85% 准入上限 111 并发、均值驻留 30 s）；前 60 s 稳态 32.0 req/s（KV 60.8%，TTFT 0.54 s），$`t = 60\text{–}360\text{ s}`$ 线性爬坡至 74.0 req/s，之后保持 74.0 req/s，SLO 线 2.0 s，控制周期 15 s、$`T_{\text{boot}} = 71.2\text{ s}`$、上限 30 副本：

| 扩缩策略（$`T_{\text{boot}} = 71.2\text{ s}`$，12 副本） | 首次触发 | 首批就绪 | 破线时长 | 峰值 TTFT | 峰值排队/副本 | 峰值 CPU / Tensor | 最终副本 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU HPA（70%） | 未触发 | 未就绪 | 423 s | 383.70 s | 1,149.1 | 33.3% / 46.0% | 12 |
| GPU Tensor Active（70%） | 未触发 | 未就绪 | 423 s | 383.70 s | 1,149.1 | 33.3% / 46.0% | 12 |
| 仅等待队列（`waiting >= 2`） | 180 s | 252 s | 89 s | 38.11 s | 112.4 | 28.1% / 46.0% | 30 |
| 仅 KV 水位（`KV >= 65%`） | 105 s | 177 s | 156 s | 10.57 s | 29.8 | 27.7% / 46.0% | 30 |
| 双信号（`KV >= 65%` 或 `waiting >= 2`） | 105 s | 177 s | 96 s | 10.57 s | 29.8 | 27.7% / 46.0% | 30 |

仿真揭示三点反直觉结论：
1. **KV 水位比等待队列早 75 秒触发**：$`t = 60\text{–}180\text{ s}`$ 间 KV 从 60.8% 平滑爬到 84.3%，`waiting` 全程为 0。KV 信号在 $`t = 105\text{ s}`$ 触发、$`t = 177\text{ s}`$ 首批就绪；纯队列等到 $`t = 180\text{ s}`$（`wait = 6.8`、TTFT 已破 2.91 s）才触发，滞后 75 s，$`t = 240\text{ s}`$ TTFT 冲到 31.37 s（峰值 38.11 s、排队 112.4/副本）并恐慌性一次拉起 18 副本冲顶 30。
2. **纯 KV 水位在饱和区失明**：一旦触及 84.3% 准入上限，KV 被钉死而溢出请求堆进 `waiting`，只看 `KV / 65%` 最多算得出 1.30× 步长，扩容爬行反把破线拉长到 156 s。
3. **双信号加最小热池归零破线**：两信号取最大值融合，既有 75 s 提前量（峰值 TTFT 压至 10.57 s，$`t = 240\text{ s}`$ 为 7.12 s），又在饱和区按排队幅值补步长（$`t = 300\text{ s}`$ 扩至 24 副本、TTFT 回 0.60 s，破线缩至 96 s）。按第 4.1 节算术把初始副本从 12 增至 14（+16.7% 热池），双信号于 $`t = 150\text{ s}`$ 触发、$`t = 222\text{ s}`$ 就绪，全程最高 KV 83.8%、最高 TTFT 0.63 s（每 60 s 采样为 0.52 / 0.52 / 0.54 / 0.58 / 0.61 / 0.60 / 0.59 / 0.57 s）、破线 0 s，且最终只扩到 26 副本不过冲。

![KV 水位比队列早 75 s 触发，叠加 16.7% 热池实现 TTFT 零破线](assets/12-model-weight-distribution-scaling/fig-08.svg)

同一爬坡下双信号（12 初始副本）对 $`T_{\text{boot}}`$ 的灵敏度如下：

| 冷启动耗时 $`T_{\text{boot}}`$ | 首次触发 | 首批就绪 | 破线时长 | 峰值 TTFT | 峰值排队/副本 | 最终副本 |
|---|---:|---:|---:|---:|---:|---:|
| T1 543.2 s（冷节点裸拉） | 105 s | >600 s | 423 s | 383.70 s | 1,149.1 | 12 |
| T3 125.6 s（SOCI + 25G 流式） | 105 s | 231 s | 163 s | 44.72 s | 132.3 | 30 |
| T4 71.2 s（预拉 + 100G P2P） | 105 s | 177 s | 96 s | 10.57 s | 29.8 | 30 |
| T5 55.1 s（本地 NVMe 缓存） | 105 s | 161 s | 0 s | 0.61 s | 0.0 | 26 |
| T6 17.0 s（主机 DRAM 唤醒） | 105 s | 123 s | 0 s | 0.58 s | 0.0 | 26 |

冷启动跨进 55 s（T5 55.1 s）后，75 s 提前量足以完全覆盖启动滞后，无额外热池亦实现 0 s 破线与 0.61 s 峰值 TTFT；若停在 T1（543.2 s），任何信号都救不了 10 分钟内的高峰。

### 4.3 生产控制栈：KEDA、Ray Serve、Gateway API Inference Extension 与防抖窗口

- **KServe + KEDA 双信号配置**：KServe Standard 模式支持用 KEDA `ScaledObject` 消费 `vllm:kv_cache_usage_perc` 与 `vllm:num_requests_waiting`，既可走 Prometheus Scaler（`threshold` / `activationThreshold`）[[14]](https://kserve.github.io/website/docs/model-serving/generative-inference/autoscaling)[[20]](https://keda.sh/docs/2.16/scalers/prometheus/)，也可经 OpenTelemetry 推送至 `keda-otel-add-on` 降采集延迟[[14]](https://kserve.github.io/website/docs/model-serving/generative-inference/autoscaling)。同一 `ScaledObject` 并列两条触发器即自动取目标副本数最大值：

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: llama70b-dual-signal-scaler
spec:
  scaleTargetRef: { name: llama70b-vllm-deployment }
  pollingInterval: 15
  minReplicaCount: 14
  maxReplicaCount: 30
  advanced:
    horizontalPodAutoscalerConfig:
      behavior:
        scaleDown:
          stabilizationWindowSeconds: 900
          policies: [{ type: Percent, value: 15, periodSeconds: 300 }]
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring:9090
        query: avg(vllm:kv_cache_usage_perc{model_name="llama-3.1-70b"})
        threshold: "0.65"
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring:9090
        query: avg(vllm:num_requests_waiting{model_name="llama-3.1-70b"})
        threshold: "2"
```

- **Ray Serve 队列扩缩**：Ray Serve 以 `target_ongoing_requests`（`num_replicas="auto"` 时默认 2、`min_replicas=1`、`max_replicas=100`）与 `max_ongoing_requests` 控制应用层副本[[16]](https://docs.ray.io/en/latest/serve/autoscaling-guide.html)。重尾长上下文场景下，建议叠加自定义策略引入 KV 水位防止仅看请求数低估显存压力。
- **Gateway API Inference Extension 路由联动**：Kubernetes 官方 Gateway API Inference Extension 通过 Envoy `ext-proc` 挂载 Endpoint Picker（EPP），按各副本实时 KV 占用、等待队列与 Prefix 能力选址[[17]](https://gateway-api-inference-extension.sigs.k8s.io/)（前缀路由见 [AI-11](./11-kv-cache-prefix-routing.md)），让新就绪空副本在十几秒内快速承接增量、拉低老副本水位。
- **缩容防抖与长连接排空**：HPA 默认缩容稳定窗口仅 300 s 且单次可缩 100% 副本[[18]](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)。缩容即丢弃 131.42 GiB 已加载权重与 CUDA Graph，波浪流量下极易振荡（[CTL-04](https://zyaochen.github.io/sre-control/04-oscillation-stability/)）；生产常将稳定窗口拉至 600–900 s、单次步长限 10%–15% / 5 min，并将 `terminationGracePeriodSeconds` 设在 180–300 s 覆写长生成排空。

## 第 5 章 · 典型故障与公开事故：冷启动黑盒、编译缓存漂移与初始化阻塞

推理冷启动缺陷很少表现为启动崩溃，多表现为每扩容一次就静默多耗一两分钟，直到大促或批量换机才击穿热池。

### 5.1 【公开事件·审计报告】vLLM 启动耗时剖析与持久化缓存下的残余冷启动（Issue #19824 与 #20264，2025 年 6 月）

2025 年 6 月 19 日，vLLM 维护者建立主跟踪 Issue #19824（`[Feature]: Improve startup time UX`），指出启动缓慢已成为自动扩缩与模型切换的主要痛点，迫使用户开启 `--enforce-eager` 牺牲性能[[22]](https://github.com/vllm-project/vllm/issues/19824)。Issue 披露的 Llama-70B-FP8（TP=8）实测分项为：手动 P2P 自检约 60 s（可设 `VLLM_SKIP_P2P_CHECK=1` 跳过）、热页缓存加载权重约 10 s、Dynamo 字节码转换约 15 s、`torch.compile` 约 70 s、CUDA Graph 捕获约 60 s——权重全热仍超 215 s；非 SM80/SM90 节点还会在首请求触发 30–60 s 动态 PTX 编译[[22]](https://github.com/vllm-project/vllm/issues/19824)。

6 月 30 日，社区在 Issue #20264 贴出持久化 `/root/.cache/vllm/torch_compile_cache/8715b0a56a/rank_0_0` 后的 A100 Kubernetes 扩容日志（1 扩 2 副本）[[23]](https://github.com/vllm-project/vllm/issues/20264)：权重加载仅 0.69 s（总模型加载 3.4213 GiB、0.90 s），命中缓存后 Dynamo 转换仍耗 7.51 s，CUDA Graph 捕获耗 17 s（0.48 GiB），`init engine` 共计 34.11 s；但 Pod 从 `0/1` 到 `1/1` Ready 仍耗 59 s，有约 25–30 s 未计入 `init engine` 日志的启动前开销[[23]](https://github.com/vllm-project/vllm/issues/20264)；`#19824` 后续社区火焰图剖析显示，这类未入引擎初始化日志的时间主要来自 Python 依赖导入与模型检查/引擎子进程派生[[22]](https://github.com/vllm-project/vllm/issues/19824)。这要求预算以 K8s 端到端壁钟时间为准，并同步治理 P2P 自检与图捕获档位。

### 5.2 【公开事件·审计报告】NVIDIA Dynamo v1.2.0 动态 Worker ID 污染 vLLM 编译缓存哈希（Issue #10695，2026 年 6 月）

2026 年 6 月 13 日，用户在 NVIDIA Dynamo 提交 Issue #10695：部署 `nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.2.0` 并将 PVC 挂载至容器用户主目录 `.cache` 后，每次删除或扩容 Decode Worker 仍打印 `torch.compile took 22.56 s in total`，缩容归零后拉起耗 1–2 分钟[[24]](https://github.com/ai-dynamo/dynamo/issues/10695)。日志显示同配置前后两个 Pod（`pnt7z` 与 `xz2pl`）算出的 `torch_compile_cache` 目录哈希由 `d404ab212a` 变为 `ab867ead74`（AOT 目录亦全变），旧缓存完全未命中[[24]](https://github.com/ai-dynamo/dynamo/issues/10695)。

社区贡献者同日指出首层根因：v1.2.0 通过 `generate_endpoint.connection_id()` 每轮动态生成 `fpm_worker_id` 并注入 vLLM 的 `additional_config`，而 vLLM 将 `additional_config` 纳入编译缓存哈希，导致每个新 Pod 哈希恒不相同（上游 PR #10165 于 `v1.3.0-dev.1` 起将其迁至环境变量）[[24]](https://github.com/ai-dynamo/dynamo/issues/10695)。报告者在 v1.2.0 合入该补丁后复测发现哈希仍会漂移，最终通过 `VLLM_LOGGING_LEVEL=DEBUG` 定位到第二层因素：NIXL 分离部署下按 Pod 变化的环境变量 `VLLM_NIXL_SIDE_CHANNEL_HOST` 同样被 vLLM 纳入编译环境因子，叠加 vLLM 侧对应修复（v0.22.0 起将该变量移出 `compile_factors()`）后才真正复用缓存[[24]](https://github.com/ai-dynamo/dynamo/issues/10695)。上线前通过「连续重启两次 Pod 比对缓存目录哈希一致」即可拦截此类静默退化。

### 5.3 【厂商公告】KServe `LLMInferenceService` 移除冗余 `storageInitializer` 落盘阻塞（PR #4970，2026 年 2 月）

KServe 传统模式默认注入 `storage-initializer` InitContainer 先将权重下到本地盘再由主容器读入。2026 年 1 月 17 日提交、2 月 6 日合入的 PR #4970（修复 Issue #4899）将 `LLMInferenceService` 的 `storageInitializer` 设为可选（`enabled=false` 时不注入）[[25]](https://github.com/kserve/kserve/pull/4970)。PR 说明指出，配合 Run:ai Model Streamer 直接将权重流式灌入显存时无需先落盘，强制执行该 InitContainer 只会白白多出一轮百 GB 写盘与读盘并耗尽临时盘空间[[25]](https://github.com/kserve/kserve/pull/4970)。结合 `LocalModelCache`[[15]](https://kserve.github.io/website/docs/model-serving/generative-inference/modelcache/localmodel)，热点走本地卷零 InitContainer、长尾走流式直灌或 P2P 成为清晰分流方案。

### 5.4 【示意】突发爬坡下纯等待队列扩容叠加源站惊群引发连续破线推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/12.py`）。12 个 4×H100 TP=4 副本运行 Llama 3.1 70B BF16（141.11 GB），默认从 40 Gbps（5.0 GB/s 有效）对象存储直拉权重，扩缩仅配 `vllm:num_requests_waiting >= 2`。

1. **盲区期（T+60 s 至 T+180 s）**：流量 5 分钟内从 32.0 爬至 74.0 req/s。前 2 分钟单副本 KV 从 60.8% 升至 84.3%，因未超 111 并发，`waiting` 全程为 0，扩缩器零动作。
2. **滞后与惊群叠杀（T+180 s 起）**：排队首次溢出（6.8/副本、TTFT 2.91 s）后 60 s 内急剧堆积，控制器一口气拉起 18 副本。40 Gbps 源站下 16+ 副本并发把单副本带宽压塌至 0.31 GB/s 以下，仅下载就超 451.5 s，整波高峰淹没在超时重试中；即便换 T4 级 71.2 s 启动，纯队列滞后仍制造 89 s 破线与 38.11 s 峰值 TTFT。
3. **根治架构**：分发层切 Dragonfly 100 Gbps P2P（16 副本 21.3 s、省 93.75% 源站出口）或热点 `LocalModelCache`（55.1 s 启动）；控制层改 KEDA `KV >= 65%` 与 `waiting >= 2` 双信号并联（提前 75 s），并按热池公式增配至 14 副本（+16.7%）。同爬坡下 T+150 s 触发、T+222 s 就绪，全程最高 TTFT 0.63 s、破线 0 s。

![推理扩容慢按五段耗时分流，先剥离节点与存储再查编译缓存](assets/12-model-weight-distribution-scaling/fig-09.svg)

## 第 6 章 · Runbook：大模型冷启动加速与推理自动伸缩排障清单

以下 12 条检查项以 4×H100 TP=4 跑 Llama 3.1 70B BF16 为基线，变更模型体量或流速前先运行 `python3 calc/12.py`（收口后亦可通过 `python3 tools/arith.py` 调用）重算五段耗时与热池规模。

- [ ] **1. 拆解单副本五段壁钟时间**：执行 `kubectl describe pod <pod>` 提取 `Scheduled → Pulled → Created → Started → Ready`，并对照 `Loading weights`、`Dynamo bytecode`、`Graph capturing` 与 `init engine` 日志。端到端超 90 s 时先治占比超 30% 的主导段（图 9），不以局部引擎日志代替就绪壁钟。
- [ ] **2. 排查镜像拉取模式与解压瓶颈**：核查 `/etc/containerd/config.toml` 与 `Pulled - Pulling` 耗时。拉镜像超 30 s 且开了 FUSE 懒加载时，切换 SOCI v0.11.0+ `parallel_pull_unpack` 或主力镜像 DaemonSet 预拉，并将权重剥离至 OCI Image Volume 或独立缓存卷。
- [ ] **3. 拦截并发扩容源站惊群**：监控扩容窗口内对象存储/制品库出口带宽与 `429`/`503`。并发拉起 ≥ 4 个 70B 副本若单副本速率低于网卡 50%（或 16 副本超 60 s），停增单节点并发连接，改由 Dragonfly/Kraken P2P（发布前预热热种）或 `LocalModelCache` 承接。
- [ ] **4. 核对并移除冗余 `storageInitializer` 落盘**：执行 `kubectl get pod <pod> -o jsonpath='{.spec.initContainers[*].name}'`。已用 `runai_streamer` 或本地 NVMe 缓存却仍带百 GB 下载 InitContainer 时，按 KServe PR #4970 设 `storageInitializer` `enabled: false`。
- [ ] **5. 校验机内权重加载器吞吐底线**：以 `权重 GB / Loading weights 秒数` 核算。本地 NVMe 或并行存储吞吐低于 5 GB/s（70B 超 28 s）时，将 `--load-format auto` 换为 `fastsafetensors`（GDS）或 `runai_streamer` 并设 `concurrency` 与 `memory_limit`。
- [ ] **6. 验收 `torch_compile_cache` 跨 Pod 复用**：连续重建两次 Pod 并核对 `kubectl logs <pod> | grep -E "torch_compile_cache|Directly load|torch.compile took"`。若目录哈希漂移（第 5.2 节）或编译超 15 s，排查注入 `additional_config` 的动态字段，并改为只读挂载离线预构建缓存。
- [ ] **7. 审计 P2P 自检与 CUDA Graph 档位**：检查启动日志 P2P 与 `Graph capturing` 秒数。已巡检同构机型 P2P 超 10 s 配 `VLLM_SKIP_P2P_CHECK=1`；图捕获超 25 s 时将 `cudagraph_capture_sizes` 收窄至线上并发区间（如 12–16 档），避免默认全量 51 档（512 上限）拖慢或 `--enforce-eager` 损 ITL。
- [ ] **8. 清退失效的 CPU / GPU 算力 HPA**：执行 `kubectl get hpa,scaledobject -A -o yaml`，若推理池仍挂 `cpu`、`DCGM_FI_DEV_GPU_UTIL` 或 `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`，切换为 KEDA `vllm:kv_cache_usage_perc` 与 `vllm:num_requests_waiting` 双信号。
- [ ] **9. 核算双信号阈值与最小 Warm Pool**：按线上 P95 增速 $`\alpha`$ 与实测 $`T_{\text{eff}} = T_{\text{detect}} + T_{\text{boot}}`$ 跑 `python3 calc/12.py` 校验 `h_min = alpha * (T_eff / 60)` 与 `u_trigger = 0.80 / (1 + h_min)`。KV 触发阈值高于 `u_trigger`（如 T4 10%/min 超过 68.5%）时下调阈值或补足热池副本。
- [ ] **10. 监控信号滞后与排队剪刀差**：PromQL 并排看 `avg(vllm:kv_cache_usage_perc)`、`avg(vllm:num_requests_waiting)` 与 TTFT P99。若每次爬坡都在 KV 超 80% 后才创建首批新 Pod，将 KEDA `pollingInterval` 压至 10–15 s 或切 OpenTelemetry 推送。
- [ ] **11. 检查缩容稳定窗口与长生成排空**：核查 `scaleDown.stabilizationWindowSeconds` 与 `terminationGracePeriodSeconds`。30 分钟内出现超 2 次扩缩振荡时，将缩容窗口调至 600–900 s、单次步长收至 15%，优雅终止宽限期覆盖 P99 生成时长（180–300 s）。
- [ ] **12. 核对 Startup Probe 与新副本分流**：核查 `startupProbe.failureThreshold * periodSeconds` 是否大于实测 P99 冷启动的 1.5 倍（防误杀重启循环），并在 Gateway API Inference Extension（EPP）侧确认新副本按低 KV 水位优先承接新流量。

## 延伸阅读

- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：本篇 Llama 3.1 70B 权重与 KV 池常量来源，及 80% 安全水位与 90%+ 抢占悬崖推导。
- 📎 [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)：P 池与 D 池独立弹性配比与 RDMA KV 传输隔离。
- 📎 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)：配合 EPP 路由器做前缀感知选址，防扩容冲散缓存命中率。
- 📎 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md)：冷启动窗口内通过入口 Token 限流与弃载为弹性扩容兜底。
- 📎 [AI-20｜Agent 与 AI 经济性｜GPU 机群容量规划与多区域容灾：交付周期、配额枯竭、跨区流量切换与架构演进](./20-gpu-fleet-capacity-planning.md)：单区 GPU 配额枯竭使冷节点拉起失败时的跨区容量与切换方案。
- 📎 [CTL-09｜伸缩与编排｜自动扩缩控制环：HPA 算法与稳定窗口、KEDA 事件驱动、节点扩缩时延与冷启动](https://zyaochen.github.io/sre-control/09-autoscaling-loops/)：HPA/KEDA 通用相位滞后、死区与稳定窗口控制论。
- 📎 [CTL-10｜伸缩与编排｜预测式扩缩与容量缓冲：预测误差、提前量、缓冲量算术与预测失效时的回退](https://zyaochen.github.io/sre-control/10-predictive-scaling-headroom/)：周期波峰的预测提前量与回退护栏。
- 📎 [PLT-06｜交付与自依赖｜制品库、镜像分发与大规模拉取风暴：OCI Registry 高可用、限流熔断与 P2P 加速](https://zyaochen.github.io/sre-platform/06-artifact-registry-image-distribution/)：OCI 制品库高可用、限流熔断与拉取风暴治理。
- 📎 [SYS-12｜容器运行时｜镜像存储与运行时链路：OverlayFS、按需拉取、containerd、runc 与 PLEG](https://zyaochen.github.io/sre-system/12-overlayfs-oci-cri/)：containerd 快照器、OverlayFS 与按需拉取存储栈底层。
- 📎 [SYS-19｜AI 系统｜AI 存储与 Checkpoint 工程：数据供给瓶颈、GPUDirect Storage 与百 GB 秒级落盘](https://zyaochen.github.io/sre-system/19-ai-storage-checkpoint/)：NVMe、并行文件系统与 GDS 高带宽数据路径。
- 📎 [DATA-18｜AI 数据底座｜超大规模对象存储与缓存加速：纠删码重建带宽、强一致元数据、前缀限流与 JuiceFS/Alluxio 预热](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)：对象存储出口限流、并发读放大与缓存预热。
- 📎 [RT-17｜韧性与诊断｜优雅启动、预热与零中断停机：JIT 预热、端点收敛竞态、SIGTERM 排空预算与探针陷阱](https://zyaochen.github.io/sre-runtime/17-graceful-shutdown-startup-probes/)：探针预算、编译预热与优雅停机排空防线。

## 参考文献

[1] Yao Fu, Leyang Xue, Yeqi Huang, Andrei-Octavian Brabete, Dmitrii Ustiugov, Yuvraj Patel, Luo Mai. ServerlessLLM: Low-Latency Serverless Inference for Large Language Models. USENIX OSDI '24 (2024) [https://www.usenix.org/conference/osdi24/presentation/fu](https://www.usenix.org/conference/osdi24/presentation/fu)

[2] vLLM Authors. Loading models with Run:ai Model Streamer — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/models/extensions/runai_model_streamer/](https://docs.vllm.ai/en/stable/models/extensions/runai_model_streamer/)

[3] vLLM Authors. Loading models with CoreWeave's Tensorizer — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/models/extensions/tensorizer/](https://docs.vllm.ai/en/stable/models/extensions/tensorizer/)

[4] vLLM Authors. torch.compile integration — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/design/torch_compile/](https://docs.vllm.ai/en/stable/design/torch_compile/)

[5] vLLM Authors. Production Metrics — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/usage/metrics/](https://docs.vllm.ai/en/stable/usage/metrics/)

[6] Hugging Face. Safetensors Documentation (2025) [https://huggingface.co/docs/safetensors/en/index](https://huggingface.co/docs/safetensors/en/index)

[7] Foundation Model Stack Contributors. fastsafetensors: High-performance safetensors model loader (CLOUD 2025 benchmark). GitHub (2026) [https://github.com/foundation-model-stack/fastsafetensors](https://github.com/foundation-model-stack/fastsafetensors)

[8] AWS Labs. SOCI Snapshotter: Seekable OCI containerd snapshotter plugin. GitHub (2026) [https://github.com/awslabs/soci-snapshotter](https://github.com/awslabs/soci-snapshotter)

[9] AWS Labs. SOCI Snapshotter: Parallel Pull and Unpack Mode Documentation. GitHub (2025) [https://github.com/awslabs/soci-snapshotter/blob/main/docs/parallel-mode.md](https://github.com/awslabs/soci-snapshotter/blob/main/docs/parallel-mode.md)

[10] AWS Labs. soci-snapshotter Release v0.11.0 (parallel_pull_unpack mode). GitHub (2025) [https://github.com/awslabs/soci-snapshotter/releases/tag/v0.11.0](https://github.com/awslabs/soci-snapshotter/releases/tag/v0.11.0)

[11] containerd Contributors. Stargz Snapshotter (eStargz): Fast container image distribution plugin with lazy pulling. GitHub (2026) [https://github.com/containerd/stargz-snapshotter](https://github.com/containerd/stargz-snapshotter)

[12] Dragonfly Authors. Dragonfly: P2P-based file distribution and image acceleration system (CNCF Graduated). GitHub (2026) [https://github.com/dragonflyoss/dragonfly](https://github.com/dragonflyoss/dragonfly)

[13] Uber Engineering. Kraken: P2P-powered Docker registry. GitHub (2024) [https://github.com/uber/kraken](https://github.com/uber/kraken)

[14] KServe Authors. Autoscale InferenceService with LLM metrics (KEDA). KServe Documentation (2026) [https://kserve.github.io/website/docs/model-serving/generative-inference/autoscaling](https://kserve.github.io/website/docs/model-serving/generative-inference/autoscaling)

[15] KServe Authors. KServe Local Model Cache (LocalModelCache). KServe Documentation (2026) [https://kserve.github.io/website/docs/model-serving/generative-inference/modelcache/localmodel](https://kserve.github.io/website/docs/model-serving/generative-inference/modelcache/localmodel)

[16] Ray Authors. Ray Serve Autoscaling Guide. Ray Documentation (2026) [https://docs.ray.io/en/latest/serve/autoscaling-guide.html](https://docs.ray.io/en/latest/serve/autoscaling-guide.html)

[17] Kubernetes SIG Network. Gateway API Inference Extension Documentation (2026) [https://gateway-api-inference-extension.sigs.k8s.io/](https://gateway-api-inference-extension.sigs.k8s.io/)

[18] Kubernetes Authors. Horizontal Pod Autoscaling — Kubernetes Documentation (2026) [https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)

[19] Kubernetes Authors. Use an Image Volume With a Pod — Kubernetes Documentation (2026) [https://kubernetes.io/docs/tasks/configure-pod-container/image-volumes/](https://kubernetes.io/docs/tasks/configure-pod-container/image-volumes/)

[20] KEDA Authors. Prometheus Scaler — KEDA v2.16 Documentation (2025) [https://keda.sh/docs/2.16/scalers/prometheus/](https://keda.sh/docs/2.16/scalers/prometheus/)

[21] Meta / NousResearch Mirror. Meta-Llama-3.1-70B-Instruct config.json. Hugging Face (2024) [https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/raw/main/config.json)

[22] vLLM Contributors. Issue #19824: [Feature]: Improve startup time UX. GitHub (2025) [https://github.com/vllm-project/vllm/issues/19824](https://github.com/vllm-project/vllm/issues/19824)

[23] vLLM Contributors. Issue #20264: [Performance]: vllm taking high startup time even with persisting the torch compile between pod scaling. GitHub (2025) [https://github.com/vllm-project/vllm/issues/20264](https://github.com/vllm-project/vllm/issues/20264)

[24] NVIDIA Dynamo Contributors. Issue #10695: [BUG]: Persistent vLLM cache not reused for torch.compile, causing slow startup. GitHub (2026) [https://github.com/ai-dynamo/dynamo/issues/10695](https://github.com/ai-dynamo/dynamo/issues/10695)

[25] KServe Contributors. Pull Request #4970: feat: make LLMInferenceService storageInitializer optional. GitHub (2026) [https://github.com/kserve/kserve/pull/4970](https://github.com/kserve/kserve/pull/4970)

---

上一篇：[AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md) · [目录](./README.md) · 下一篇：[AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md)
