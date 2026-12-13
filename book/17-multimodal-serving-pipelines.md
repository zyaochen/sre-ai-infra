# AI-17｜Agent 与 AI 经济性｜多模态与扩散模型推理运维：视觉编码器、视频/图像长任务队列与异构流水线背压

> **一句话**：多模态大语言模型（VLM）与生成式扩散模型（DiT）从两端击穿纯文本推理的运维前提：前者借高分辨率动态切块把 200 字提示膨胀成上万视觉 Token，并将媒体解码与二次复杂度 ViT 插在 LLM 前；后者以 20–50 步固定去噪、CFG 批翻倍与 15–90 s 耗时绕开 Continuous Batching，使同步超时演变成吞噬 89% 以上算力的僵尸去噪。守住 Goodput 的关键在像素帧率前置预算、编码器分离（EPD）、异步队列配中止排空，以及三级异构流水线配比与在途背压。
>
> 🎯 **这篇文档解决什么问题**：线上多模态与文生图/视频集群有四个反直觉现象。请求文本只有 200 字、QPS 不变，仅因上传 4K 截图，4×H100 并发上限便从 972 跌至 40，TTFT 拉长超百倍；GPU SM 近 0%、调度队列 `wait=0`，延迟却卡在数秒，根源在 API 进程单线程 CPU 图像预处理堵死异步事件循环；15 s 文生图刚过 8 卡容量 3%，同步 HTTP 超时率跳到 89.1%，GPU 仍满载跑完僵尸去噪；拆出三级流水线后，18 张 H100 半空转，下游 VAE 节点却在 2–16 分钟内耗尽 32 GiB 内存。
>
> 使用方式：第 1 章讲动态切块、ViT 复杂度与 KV 并发算术；第 2 章讲 CPU 预处理背压与 EPD 分离；第 3 章讲 DiT/CFG、xDiT 并行与 15 s / 90 s 同步及异步队列仿真；第 4 章讲三级异构流水线配比、OOM 倒计时与 `max_inflight_requests`；第 5 章对照三起开源公告/缺陷与一组推演；值班排障直翻第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **未限像素的 4K 图让输入膨胀 53.7 倍、硬并发跌 95.9%**：Qwen2-VL-72B（BF16 权重 136.67 GiB、单 Token KV 320 KiB、`28×28` 像素合 1 视觉 Token、默认 `max_pixels=12,845,056` 上限 16,384 Token）[[1]](https://arxiv.org/abs/2409.12191)[[2]](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/raw/main/preprocessor_config.json)[[3]](https://huggingface.co/Qwen/Qwen2-VL-72B-Instruct/raw/main/config.json)在 4×H100（TP=4，净余 KV 池 135.33 GiB / 443,443 Token）上，200 字纯文本并发 972 条，附带 1 张 4K 截图后总输入达 10,749 Token、TTFT 算力耗时 1,749.3 ms、峰值 KV 3.358 GiB（约 3.36 GiB），并发跌至 40 条。限 `max_pixels=1,003,520` 压回 1,422 Token 与 264 并发；在支持多模态剪枝的同规格 72B 模型（如 Qwen2.5-VL-72B；Qwen2-VL 本身未实现该接口）上对 32 帧视频开 EVS 50% 剪枝[[6]](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)，并发可从 45 升至 87 条。
- **CPU 预处理阻塞与编码器耦合会先于 GPU 打垮吞吐**：vLLM #49317 与 PR #49608 实测在事件循环同步做图像预处理会制造 6.14 s 停顿并饿死 GPU（`sm ≈ 0`）；卸至线程池后平均延迟从 6.17 s 降至 3.50 s[[21]](https://github.com/vllm-project/vllm/issues/49317)[[22]](https://github.com/vllm-project/vllm/pull/49608)。分离视觉编码器（EPD）后，vLLM 在 4×A100 获 2×–2.5× 有效吞吐与 30%–50% P99 TTFT 降幅[[7]](https://docs.vllm.ai/en/stable/features/disagg_encoder/)[[8]](https://vllm.ai/blog/2025-12-15-vllm-epd)；跨实例缓存使 512 张复用图重复编码归零，TTFT P90 从 1.656 s 降至 0.891 s[[9]](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd)。
- **扩散模型算力受限且 CFG 批翻倍，文本连续批在此失效**：DiT 在定长潜变量上执行固定 20–50 步前向[[10]](https://arxiv.org/abs/2212.09748)，CFG 拼批使 $`B_{\text{eff}} = 2B`$[[11]](https://arxiv.org/abs/2207.12598)。12B DiT 跑 `1024×1024` 图像在单卡 CFG=2 下 `B=1` 即耗 429.3 ms/步（12.9 s），`B=4` 线性拉长至 51.5 s；720p×48 帧视频（43,200 Token）单卡占 65.74 GiB、耗 385.9 s，经 xDiT `CFG2+USP2` 切 4 卡后压至 42.01 GiB 与 110.9 s[[14]](https://arxiv.org/abs/2411.01738)。
- **长任务同步超时加未排空中止，会把 GPU 烧成僵尸计算**：15 s 文生图（8 卡容量 0.533 req/s）挂 30 s 同步网关时，0.55 req/s 下超时率跳至 89.1%、僵尸 GPU 占比 89.1%、Goodput 跌至 0.059 req/s；90 s 视频挂 60 s 网关恒定 100.0% 超时。切换 HTTP 202 异步队列、派发前排空中止（对应 vLLM-Omni #11852[[23]](https://github.com/vllm-project/vllm-omni/issues/11852)）与弹性池（8→12 卡），可在 0.65 req/s 守住 0.0% 超时与 0.654 req/s Goodput。
- **三级异构流水线按木桶定上限，欠配下游数分钟内 OOM**：目标 1.20 req/s 的扩散三级流水线（0.25 s → 12.0 s → 1.50 s），全 H100 混部需 21 卡（USD 73.50/hr）；欠配为 `2:18:1` 被锁死在 0.667 req/s（约 0.67 req/s），无背压下 32 GiB 缓冲在 16.0 min（64 MiB 图）或 2.0 min（512 MiB 视频）内即 OOM。配为 `2:18:3` 并按级设在途背压（阶段 3 单级限 8 条在途；单组 Triton Ensemble 因 `max_inflight_requests` 对每步统一生效，需设 ≥ 18 以免饿死 18 张 H100，如设 24[[17]](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/ensemble_models.html)），上限达 1.500 req/s，成本降至 USD 66.90/hr（省 9.0%，约 9%）。

本篇将全书四维延伸至多模态与扩散管线：「时延与显存」扩展 [AI-09](./09-inference-queueing-kv-memory.md) 至视觉 Token、ViT 二次注意力与 CFG 激活；「算力与拓扑」覆盖 EPD、CFG/USP 与异构配比（节点见 [SYS-18](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)）；「正确性与韧性」拆解缓存失步、事件循环阻塞与中止竞态；「效能与经济性」以异步 Goodput、NIRVANA 缓存与分池衔接 [AI-18](./18-agent-runtime-reliability.md) 和 [AI-19](./19-ai-finops-unit-economics.md)。

![多模态与扩散推理把前端解码、编码器和后处理变成新瓶颈](assets/17-multimodal-serving-pipelines/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 动态切块与隐式 Token 爆炸 | 为什么 200 字带一张图就把 TTFT 拖慢百倍、并发掉 96% | Naive Dynamic Resolution、AnyRes、ViT $`O(P^2)`$、EVS 剪枝 | `python3 calc/17.py`、`max_pixels` 预算表 |
| 第 2 章 · CPU 预处理背压与 EPD 分离 | 为什么 GPU 利用率近零却延迟高企，编码器何时拆池 | 事件循环阻塞、NVDEC 解码、vLLM EPD、EC 缓存复用 | `disagg_epd_proxy`、Mooncake/NIXL、`--api-server-count` |
| 第 3 章 · 扩散推理、CFG 与异步长任务队列 | 为什么扩散模型不能套连续批，同步超时为何演变成僵尸算力 | DiT 固定步数、CFG 批倍增、xDiT USP、HTTP 202 + 双队列 | `python3 calc/17.py` 仿真、Triton Decoupled gRPC |
| 第 4 章 · 三级异构流水线背压与配比 | 拆分后为何仍会 OOM 或 H100 空转，三级副本比怎么算 | 木桶瓶颈、无界缓冲 OOM 计时、`max_inflight_requests`、异构配比 | Triton Ensemble 配置、EPD/三级配比公式 |
| 第 5 章 · 典型故障与公开事故 | 真实引擎在多模态缓存、预处理与扩散取消上怎么踩坑 | `GHSA-ph3r-5jfg-f84f`、vLLM #49317、vLLM-Omni #11852 | 安全公告、GitHub Issue 追踪与推演 |
| 第 6 章 · Runbook | 值班遇到多模态延迟毛刺、僵尸去噪或流水线 OOM 怎么处置 | 12 条量化检查项、PromQL、安全护栏与止损动作 | PromQL、`vllm serve` 启动参数核对 |

## 第 1 章 · 多模态 LLM 的隐式 Token 爆炸：动态切块、ViT 瓶颈与 KV 放大

纯文本推理把请求字节数与计算成本视为大致成正比。图像、音频与视频接入后这一映射失效：请求体里仅是一个 URL 或数百 KB JPEG，经视觉前端动态高分辨率切块展开后，会向 LLM 注入数千至上万个隐式视觉 Token，并把双向全注意力的视觉编码器插在 Prefill 之前。

### 1.1 两类主流动态高分辨率切块规则

早期视觉语言模型把图像缩放到固定低分辨率（`224×224` 或 `336×336`），算力可预测但文档 OCR 与图表识别严重失真。2024 年起，生产级多模态模型普遍转向两类可变 Token 切分机制：

1. **网格切块（Dynamic Tiling / AnyRes）**：以 LLaVA-NeXT 为代表，按纵横比匹配候选网格 `{2×2, 1×{2,3,4}, {2,3,4}×1}`，最高支持 `672×672`、`336×1344` 与 `1344×336`（像素量 4 倍），各子图加 1 张全局缩略图经预训练 ViT 后拼接 Token[[5]](https://llava-vl.github.io/blog/2024-01-30-llava-next/)。以 CLIP ViT-L/14@336（每块 576 补丁）算，`672×672`（5 块）展开为 2,880 视觉 Token；其后续工作 LLaVA-NeXT-Video（2024 年 4 月）进一步将视频帧零样本排成 `{1×N}` 网格（`https://llava-vl.github.io/blog/2024-04-30-llava-next-video/`）。
2. **原生动态分辨率（Naive Dynamic Resolution）**：Qwen2-VL 与 Qwen2.5-VL 取消固定模板，按原生尺寸对齐补丁步长后送入带 M-RoPE 的 ViT[[1]](https://arxiv.org/abs/2409.12191)[[4]](https://arxiv.org/abs/2502.13923)。核对 Qwen2-VL 官方 `preprocessor_config.json`[[2]](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/raw/main/preprocessor_config.json)：`patch_size=14`、`merge_size=2`、`temporal_patch_size=2`、`min_pixels=3136`、`max_pixels=12845056`。相邻 `2×2` 补丁合并为 1 视觉 Token，每 $`28 \times 28 = 784`$ 像素对应 1 视觉 Token：

$$V_{\text{img}} = \frac{\bar{H}}{28} \times \frac{\bar{W}}{28}, \qquad V_{\text{vid}} = \left\lceil \frac{F}{2} \right\rceil \times \frac{\bar{H}}{28} \times \frac{\bar{W}}{28}$$

其中 $`\bar{H}`$、$`\bar{W}`$ 为按 28 像素对齐并受 `[min_pixels, max_pixels]` 截断后的高宽。容易被忽略的隐患藏在默认上限里：$`12{,}845{,}056 / 784 = 16{,}384`$ 个视觉 Token。服务启动时若不覆盖默认的 `max_pixels`，单张高分辨率长图就能吃掉 32K 上下文窗口的一半。

### 1.2 ViT 编码器与 LLM 后端的计算形态错位

视觉编码器与 LLM 解码器在同一个推理进程里运行时，计算图与访存特征截然不同：

- **双向全注意力放大原始补丁平方项**：空间 `2×2` 合并发生在 ViT 末端，编码器内部面对的是合并前 4 倍长度的原始补丁序列 $`P = 4 V_{\text{img}}`$。对 Qwen2-VL 一类采用全局自注意力的 ViT（`depth=32`、`embed_dim=1280`、`num_heads=16`[[3]](https://huggingface.co/Qwen/Qwen2-VL-72B-Instruct/raw/main/config.json)），单图编码浮点量为：

$$\text{FLOPs}_{\text{ViT}}(P) = 2 N_{\text{ViT}} P + 4 L_{\text{ViT}} d_{\text{ViT}} P^2$$

4K 截图生成 $`V = 10{,}549`$ 个视觉 Token 时，ViT 实际计算 $`P = 42{,}196`$ 长度的双向全注意力；达到默认 `max_pixels` 上限（`3584×3584`）时，$`P = 65{,}536`$，平方项主导下仅 0.67B 参数的 ViT 即耗时超 2 秒。这正是 Qwen2.5-VL 在绝大多数 ViT 层改用局部 Window Attention 以压回线性复杂度的工程动机[[4]](https://arxiv.org/abs/2502.13923)。
- **参数小、并行形态与 LLM 错配**：Qwen2-VL-72B 的 LLM 主干占 72.70B 参数，ViT 仅占 0.67B（不足 1%），却在超长补丁下产生瞬时高激活。在 TP=4 下对小维度 ViT 强行跨卡切分会导致每层 AllReduce 通信占比过高；若留在 Rank 0 或每卡复制又造成显存峰值不均（vLLM 因此引入 ViT 数据并行 + LLM 张量并行策略（对应启动参数 `--mm-encoder-tp-mode data`）[[8]](https://vllm.ai/blog/2025-12-15-vllm-epd)及独立编码器分池[[7]](https://docs.vllm.ai/en/stable/features/disagg_encoder/)[[8]](https://vllm.ai/blog/2025-12-15-vllm-epd)）。
- **无 KV Cache 复用但强依赖内容哈希缓存**：LLM 侧按前缀块复用 PagedAttention 与 RadixAttention（见 [AI-11](./11-kv-cache-prefix-routing.md)），ViT 编码是一次性前向算子，输入像素相同则嵌入完全相同，跨请求复用的键是媒体内容哈希（`mm_hash`）或客户端传入的稳定 `multi_modal_uuids`[[6]](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)。

### 1.3 算例 1：Qwen2-VL-72B 在 4×H100 上的分辨率膨胀、Prefill 与 KV 并发算术

运行 `python3 calc/17.py` 对 Qwen2-VL-72B-Instruct 逐字节复算。口径对齐 [AI-09](./09-inference-queueing-kv-memory.md)：NVIDIA H100 SXM 厂商标称 80 GB HBM3（BF16 稠密 989 TFLOPS，HBM3 带宽 3.35 TB/s[[19]](https://www.nvidia.com/en-us/data-center/h100/)；实机 `nvidia-smi` 约 79.65 GiB），预算按 80.0 GiB/卡、利用率 0.90、每卡 4.00 GiB 运行时预留计，4 卡（TP=4）总预算 272.00 GiB。由官方 `config.json`[[3]](https://huggingface.co/Qwen/Qwen2-VL-72B-Instruct/raw/main/config.json)算得 LLM 72.70B、ViT 0.67B、总计 73.38B，BF16 权重 136.67 GiB，净余总 KV 池 135.33 GiB；80 层 × 8 KV 头 × 128 维 × BF16 得 $`m_{\text{kv}} = 320\text{ KiB/tok}`$，全池精确容纳 443,443 Token。

假设每条请求含 200 Token 文本提示与 256 Token 文本回复，LLM Prefill 按 4×H100 50% 有效 MFU（1,978 TFLOPS）加 2.0 ms TP 开销计，单卡 ViT 按 40% 有效 MFU（395.6 TFLOPS）计（示意有效屋顶）：

| 输入场景（固定 200 字文本 + 256 字回复） | 视觉 Tok | ViT 原始块 $`P`$ | 总输入 $`S_{\text{in}}`$ | 输入膨胀 | ViT 耗时 (ms) | Prefill 耗时 (ms) | 计算 TTFT (ms) | 峰值 KV (GiB) | 4×H100 硬并发 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 纯文本基线 (0 图) | 0 | 0 | 200 | 1.0× | 0.0 | 16.7 | 16.7 | 0.139 | 972 |
| 缩略图 `224×224` | 64 | 256 | 264 | 1.3× | 0.9 | 21.5 | 22.3 | 0.159 | 852 |
| 网页标准 `672×672` | 576 | 2,304 | 776 | 3.9× | 10.0 | 59.4 | 69.5 | 0.315 | 429 |
| 高清 1080p (`1920×1080`) | 2,691 | 10,764 | 2,891 | 14.5× | 84.5 | 220.1 | 304.6 | 0.960 | 140 |
| 4K 截图 (`3840×2160`) | 10,549 | 42,196 | 10,749 | 53.7× | 880.6 | 868.8 | 1,749.3 | 3.358 | 40 |
| 4K 上限 (`3584×3584`) | 16,384 | 65,536 | 16,584 | 82.9× | 2,001.1 | 1,403.4 | 3,404.5 | 5.139 | 26 |
| 4K 限 `max_pixels=1,003,520` | 1,222 | 4,888 | 1,422 | 7.1× | 26.5 | 107.9 | 134.4 | 0.512 | 264 |
| 32 帧视频 `672×672` (原帧) | 9,216 | 36,864 | 9,416 | 47.1× | 160.2 | 752.9 | 913.2 | 2.952 | 45 |
| 32 帧视频 `672×672` (EVS 50%) | 4,608 | 36,864 | 4,808 | 24.0× | 160.2 | 370.8 | 531.0 | 1.545 | 87 |

![4K 截图把 200 字提示撑到 10,749 词，限像素可压回 1,422 词](assets/17-multimodal-serving-pipelines/fig-02.svg)

这组数字揭示三条容量断层：

1. **像素上限不封口，单张 4K 图制造百倍 TTFT 偏移**：从 200 字纯文本到 1 张 `3840×2160` 4K 截图，总输入从 200 跳至 10,749 Token（53.7 倍），计算 TTFT 从 16.7 ms 升至 1,749.3 ms（104.7 倍）。ViT 耗时（880.6 ms）反超 72B Prefill（868.8 ms）；达 `3584×3584` 默认上限时 ViT 独占 2,001.1 ms。
2. **隐式视觉 Token 抽干 KV 块池**：4K 截图单请求峰值 KV 占 3.358 GiB（约 3.36 GiB），硬并发从 972 条压缩 95.9% 至 40 条；4 张 1080p 截图（约 10,764 Token）同样只剩约 40 条并发。按 [AI-09](./09-inference-queueing-kv-memory.md) 显存动力学，混入少量高分辨率多图请求即在数秒内撞破 KV 水位诱发 RECOMPUTE 抢占。
3. **像素裁剪与编码后剪枝是高性价比防线**：限 `max_pixels=1,003,520`（上限 1,280 视觉 Token），4K 截图缩至 1,222 视觉 Token（总输入 1,422 Token，7.1 倍），ViT 降至 26.5 ms、TTFT 降至 134.4 ms（提速 13.0 倍），并发回升 6.6 倍至 264 条。在实现 `SupportsMultiModalPruning` 的同规格 72B 视觉模型（如同样 320 KiB/tok KV 与 `28×28` 合并口径的 Qwen2.5-VL-72B 或 Qwen3-VL；注意 vLLM 中 `Qwen2-VL` 本身不支持该标志，启动会报错拒绝）上，对 32 帧视频开免训练剪枝 `--video-pruning-rate 0.5`（默认 `evs`）[[6]](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)，可按同算术将总输入从 9,416 压至 4,808 Token，Prefill 由 752.9 ms 降至 370.8 ms，峰值 KV 由 2.952 降至 1.545 GiB，并发由 45 升至 87 条（精度经 [AI-15](./15-quantization-drift-eval-gates.md) 校准）。

![未限像素时 4K 截图单图占 3.36 GiB，并发上限跌到 40 条](assets/17-multimodal-serving-pipelines/fig-03.svg)

## 第 2 章 · 前端媒体解码背压与编码器分离（EPD）架构

把像素和视觉 Token 关进笼子后，多模态集群仍常出现 GPU 算力与 KV 池远未打满、`sm` 利用率接近零、P99 TTFT 却居高不下的故障。原因在于请求抵达 GPU 之前，还要穿过「远程拉取 → 解封装与解码 → 缩放归一化与切块 → 视觉编码 → 张量跨进程传输」五个非 LLM 环节。

### 2.1 媒体下载安全边界与 CPU / 事件循环预处理背压

客户端通过 OpenAI Vision 格式传入远程图像或视频 URL 时，推理服务器被迫充当 HTTP 下载客户端与媒体转码节点，立刻引入三类风险：

1. **SSRF 与重定向穿透**：未受控 URL 拉取允许探测容器私网元数据或借 302 跳转绕过白名单。vLLM 文档建议配 `--allowed-media-domains` 白名单、`VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` 禁重定向、本地读取经 `--allowed-local-media-path` 沙箱化[[6]](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)。更稳妥的做法由前置媒体网关在独立 DMZ 池完成下载与转码，再经对象存储私网地址或预签名 URI（[DATA-18](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)）交推理层。
2. **单进程异步事件循环被 CPU 解码锁死**：Pillow / OpenCV / Hugging Face `ImageProcessor` 的解码与缩放均为 CPU 同步操作。在 `asyncio` 事件循环线程内直接调用会令多图并发在进入 `EngineCore` 前串行堵死并阻塞心跳（第 5.2 节 vLLM #49317 / PR #49608）。上线前用 `--limit-mm-per-prompt`（如 `image=4,video=1`）封顶单请求媒体数，并用 `--api-server-count` 扩展预处理进程。
3. **视频帧解码击穿 CPU 核数与跨池重解码风险**：1 条 1080p 30 fps、60 s 视频抽 32–64 帧，在 4–8 核容器下软件解码即耗数百毫秒至数秒。vLLM 2026 年 EPD 演进引入 GPU 硬件 NVDEC 视频解码路径[[9]](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd)，并以元数据透传（metadata-only）避免编码与预填充/解码节点重复解码。PD 分离下 Decode 端重跑视频解码还会击穿 NIXL 默认 30 s KV 租约造成乱码（完整复盘见 [AI-10](./10-prefill-decode-disaggregation.md) 第 5.3 节 NVIDIA Dynamo #19329），全链路原则是媒体解码与视觉编码仅执行一次。

### 2.2 编码器分离（EPD Disaggregation）与跨实例嵌入复用

在混部（`E+PD`）部署里，同一组 GPU 既跑 ViT 又跑 LLM Prefill/Decode。混入高清多图请求时，长耗时 ViT 前向会卡停同批纯文本请求；而把 72B LLM 整体按多图峰值扩容，又会把昂贵 HBM 浪费在仅占 1% 参数的 ViT 上。

vLLM 自 0.11.1 起引入并在 2025 年 12 月与 2026 年 11 月两轮演进中落地了编码器分离（Encoder Disaggregation，EPD）架构[[7]](https://docs.vllm.ai/en/stable/features/disagg_encoder/)[[8]](https://vllm.ai/blog/2025-12-15-vllm-epd)[[9]](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd)，把视觉编码拆成独立 `E` 池，与 `PD` 或分离的 `P` / `D` 组成 `XeYpZd` 拓扑：

1. **纯编码实例轻量独立伸缩**：`E` 实例加 `--mm-encoder-only` 跳过 LLM 权重初始化、加 `--disable-prefix-caching` 关闭无意义的 KV 缓存，并调高 `--max-num-batched-tokens` 让编码器缓存管理器掌控批次预算。纯文本请求经 `disagg_epd_proxy` 绕过 `E` 池直达 `PD`。
2. **远程 EC 传输与故障隔离**：`E` 实例将视觉嵌入写入远程编码器缓存（EC Connector），支持共享存储 `ECExampleConnector` 与 RDMA/TCP 路径的 `ECMooncakeConnector` / NIXL 后端。代理仅向 `PD` 转发元数据与哈希，`PD` 按需拉取嵌入；单次传输失败只令受影响请求报错，不拖垮整机进程。
3. **实测收益与跨实例缓存复用**：vLLM 2025 年 12 月在 4×A100 80G 上对 Qwen3-VL-4B-Instruct（1E3PD 对比 DP=4；1–4 张 `640×640` 图约 400 视觉 Token/张，SLO 为 TTFT ≤ 20,000 ms、TPOT ≤ 100 ms）的基准显示：在约 2,000 文本 Token 长文本组中，无 EPD 基线 1 图稳态 8 QPS、3–4 图跌至 4 QPS，开启 EPD 后 1–4 图维持 18 / 11 / 9 / 8 QPS（2×–2.5× 有效吞吐），解码吞吐升 10%–30%，P99 TTFT 降 30%–50%，P99 TPOT 降 20%–40%（约 400 Token 短文本组 1 图为 23 → 24 QPS，4 图翻倍为 6 → 12 QPS）[[8]](https://vllm.ai/blog/2025-12-15-vllm-epd)。2026 年 11 月在 6×H20（InternVL3_5-38B-HF、2E+4PD、Mooncake TCP）的受控跨实例重分配最好情景实验中，经 Mooncake Store 跨 `E` 实例共享嵌入后，128 条请求 512 张复用图的重复编码归零，TTFT P50 从 1.209 s 降至 0.819 s，P90 从 1.656 s 降至 0.891 s[[9]](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd)。

![EPD 拆分加共享编码缓存，把 512 张复用图编码压到零次](assets/17-multimodal-serving-pipelines/fig-04.svg)

### 2.3 EPD 配比算术：`E` 池与 `PD` 池随图数和缓存命中率的换算

将第 1.3 节算出的 Qwen2-VL-72B 单图 ViT 耗时（单卡 H100 `E`）与 `4×H100` `PD` 单请求服务耗时（Prefill 加 256 输出 Token 按 32 并发 1,480 tok/s 摊销的 0.173 s 解码份额）代入 `python3 calc/17.py`，按目标吞吐 10.0 req/s、安全利用率 80%（$`n_i = \lceil \lambda / (0.80 \cdot \mu_i) \rceil`$）计算 `E : PD` 副本比：

| 业务负载形态（目标 10 req/s，1×H100 `E` + 4×H100 `PD`） | 单请求 ViT (ms) | 单请求 PD (ms) | 单 `E` 容量 (req/s) | 单 `PD` 容量 (req/s) | `E : PD` 副本比 | 集群总 GPU 数 |
|---|---:|---:|---:|---:|---:|---:|
| `1×672px`（编码缓存 0%） | 10.0 | 232.4 | 99.85 | 4.30 | `1 : 3` | 13 |
| `4×672px`（编码缓存 0%） | 40.1 | 410.8 | 24.96 | 2.43 | `1 : 6` | 25 |
| `1×1080p`（编码缓存 0%） | 84.5 | 393.0 | 11.83 | 2.54 | `2 : 5` | 22 |
| `2×1080p`（编码缓存 0%） | 169.0 | 613.1 | 5.92 | 1.63 | `3 : 8` | 35 |
| `2×1080p`（编码缓存 50%） | 84.5 | 613.1 | 11.83 | 1.63 | `2 : 8` | 34 |
| `4×1080p`（编码缓存 0%） | 338.0 | 1,053.2 | 2.96 | 0.95 | `5 : 14` | 61 |

注：多图 PD Prefill 此处采用单图线性叠加示意（实际长序列二次项会略高于线性值，上线前按目标总上下文压测校准）。在低分辨率（`672px`）场景下，1 张 `E` 卡即可喂饱 3–6 组 4 卡 `PD`（仅占总卡数 4%–8%），独立 `E` 池以极低成本消除混部抖动；进入高清多图（`4×1080p`）后 `E` 池需求升至 5 卡，开启 50% 共享编码缓存可直接砍掉三分之一的 `E` 池副本。

## 第 3 章 · 扩散模型推理动力学：CFG 显存翻倍、序列并行与长任务异步队列

多模态 LLM 只是在自回归流水线前端插入了重量级预处理与视觉编码器，生成式扩散模型（文生图、文生视频）则彻底换掉了计算与排队契约。把服务 LLM 的 Continuous Batching 和同步 HTTP 网关套给扩散模型，在中等负载下就会诱发大面积超时与算力空转。

### 3.1 为什么文本式 Continuous Batching 在扩散模型上失效

Peebles & Xie（ICCV 2023）的 Diffusion Transformers（DiT）用潜变量补丁上的 Transformer 取代 U-Net，证明生成质量随前向 Gflops 单调扩展[[10]](https://arxiv.org/abs/2212.09748)；随后的 Rectified Flow MMDiT（SD3 等）[[12]](https://arxiv.org/abs/2403.03206)与 3D 专家 Transformer 视频模型（如支持 10 秒 16 fps `768×1360` 生成的 CogVideoX）[[13]](https://arxiv.org/abs/2408.06072)把 DiT 推成主流骨干。对照自回归 LLM，DiT 存在五项结构性差异：

1. **固定步数、无早期退出**：采样器入队即锁定去噪总步数 $`T`$（常见 20–50 步；蒸馏模型 4–8 步），每步都在完整潜变量张量上执行双向全注意力前向，不存在遇 EOS 提前离场。
2. **显存形态定长、无增量 KV Cache**：去噪步间传递固定形状噪声潜变量 $`z_t`$，不需要保存跨步历史 KV Cache，显存峰值在全部 $`T`$ 步中恒定。
3. **单请求即顶到算力屋顶，攒批换不来免费吞吐**：[AI-09](./09-inference-queueing-kv-memory.md) 证明 LLM Decode 在 `B=1` 时算术强度仅 1.1 FLOP/B，攒到 `B=64` 能放大 42 倍吞吐。DiT 则相反——单张 `1024×1024` 潜变量有 4,096 补丁，配合 CFG 翻倍后单步即处理 8,192 双向注意力 Token，从 `B=1` 起就触顶 Tensor Core 算力屋顶。把 4 条请求拼成批只会把每步耗时线性拉长 4 倍。
4. **首结果延迟等于完整生成耗时**：扩散模型在走完最后一步去噪与 VAE 解码前无法交付成图/成片，单次耗时天然达 10–20 s（文生图）乃至 60–180 s（文生视频）。
5. **跨步冗余带来专属加速维度**：相邻去噪步潜变量高度相似，DistriFusion（CVPR 2024）异步复用上一步陈旧补丁激活隐藏通信，在 `3840×3840` 超高分辨率 SDXL U-Net 上于 2/4/8 张 A100 最高将单图延迟压缩 1.8× / 3.4× / 6.1×（`1024×1024` 常规分辨率受限于单卡利用率，8 卡约 2.7×–2.8×）[[15]](https://arxiv.org/abs/2402.19481)；NIRVANA（USENIX NSDI '24）用 CLIP 向量检索复用相近提示的中间噪声状态跳过前 $`K`$ 步，配 LCBFU 驱逐策略，在两套真实生产负载上实现 19.8% 端到端延迟下降与 19% 成本节约[[16]](https://arxiv.org/abs/2312.04429)。

![扩散模型步数固定且无 KV 增长，文本连续批在此失效](assets/17-multimodal-serving-pipelines/fig-05.svg)

### 3.2 算例 2A：CFG 批内翻倍显存管理与 xDiT 多卡并行拆图

Ho & Salimans（2022）的 Classifier-Free Guidance（CFG）在每一步同时计算有条件与无条件两份噪声预测并线性外推[[11]](https://arxiv.org/abs/2207.12598)。工程上常将两份输入沿 Batch 维拼接，使单步有效批大小翻倍为 $`B_{\text{eff}} = 2B`$。

以 `python3 calc/17.py` 中的示意 12B BF16 DiT（38 层、`H=3,072`，权重 22.35 GiB）加 4B 文本编码器（7.45 GiB）与 0.16B VAE（0.30 GiB）部署在 H100 80 GiB（单卡 50% MFU = 494.5 TFLOPS，安全显存线 72.0 GiB，运行时预留 4.0 GiB，激活工作集按 384 KiB/tok 示意）为例：

| 配置（12B BF16 DiT，含文本编码器与 VAE 共驻） | 潜变量序列 $`S_{\text{lat}}`$ | 有效批 $`B_{\text{eff}}`$ | GPU 卡数 | 单卡激活 (GiB) | 单卡总显存 (GiB) | 单步耗时 (ms) | 总生成耗时 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 图像 `1024×1024` · CFG=1 (`B=1`, 30 步) | 4,096 | 1 | 1 | 1.50 | 35.60 | 214.6 | 6.4 |
| 图像 `1024×1024` · CFG=2 单卡 (`B=1`, 30 步) | 4,096 | 2 | 1 | 3.00 | 37.10 | 429.3 | 12.9 |
| 图像 `1024×1024` · CFG=2 单卡 (`B=4`, 30 步) | 4,096 | 8 | 1 | 12.00 | 46.10 | 1,717.1 | 51.5 |
| 图像 `1024×1024` · CFG 并行 2 卡 (`B=1`, 30 步) | 4,096 | 2 | 2 | 1.50 | 35.60 | 231.8 | 7.0 |
| 视频 `720p×48 帧` · CFG=2 单卡 (`B=1`, 50 步) | 43,200 | 2 | 1 | 31.64 | 65.74 | 7,717.8 | 385.9 |
| 视频 `720p×48 帧` · CFG2+USP2 4 卡 (`B=1`, 50 步) | 43,200 | 2 | 4 | 7.91 | 42.01 | 2,218.9 | 110.9 |

两组对比直接决定并行策略：第一，CFG 条件与无条件分支在步内完全独立，只在步末做一次轻量 AllGather，2 卡 CFG 并行（计 8% 通信开销）把 1024×1024 图像从 12.9 s 压到 7.0 s，单卡激活减半回 1.50 GiB。第二，48 帧 720p 视频经 `4×8×8` 3D-VAE 与 `2×2` 补丁压缩后仍有 $`12 \times 45 \times 80 = 43{,}200`$ 个时空潜变量 Token，单卡 CFG=2 仅激活就占 31.64 GiB、总显存逼近 65.74 GiB（`B=2` 即 OOM），50 步耗时 385.9 s。xDiT 引擎把 CFG 并行、Ulysses/Ring 统一序列并行（USP）与补丁级 PipeFusion 组合到异构互联集群上，在 12 张 L40 上为 CogVideoX-5B 实现最高 6.0× 加速[[14]](https://arxiv.org/abs/2411.01738)；本算例中 4 卡 `CFG2 + USP2`（计 15% 通信开销）将单卡显存压到 42.01 GiB、总耗时缩短 3.5 倍至 110.9 s。

### 3.3 算例 2B：同步 HTTP vs 异步队列 + 弹性 Worker 池（15 s T2I / 90 s T2V）

传统同步 HTTP API 经由 CDN 与负载均衡，默认超时常在 30 s 或 60 s。一旦排队加去噪超过网关超时，客户端收到 504 并重试，而若队列或执行器未中止已断连任务（见第 5.3 节 vLLM-Omni #11852[[23]](https://github.com/vllm-project/vllm-omni/issues/11852)），GPU 就会跑完剩余全部去噪步数，产出零价值的僵尸去噪。

使用 `python3 calc/17.py` 对两类扩散服务运行 1–2 小时离散事件仿真（`seed=42`，单次去噪在均值 ±10% 内小幅波动）：

场景 A（文生图 T2I）：单次 15.0 s，基础 8 卡总容量 0.533 req/s；同步组挂 30 s 超时；异步静态组 8 卡、硬放弃 SLA 120 s；异步弹性组在队列 ≥ 4 时扩容（60 s 冷启动，上限 12 卡容量 0.80 req/s）：

| 到达率 $`\lambda`$ (req/s) | 同步超时率 | 同步僵尸 GPU 占比 | 同步 Goodput (req/s) | 同步排队 P95 (s) | 异步静态 Goodput | 异步静态排队 P95 (s) | 异步弹性 Goodput | 异步弹性排队 P95 (s) | 异步弹性超时 / 终态卡数 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.0% | 0.0% | 0.198 | 0.0 | 0.198 | 0.0 | 0.198 | 0.0 | 0.0% / 8 卡 |
| 0.30 | 0.0% | 0.0% | 0.300 | 1.8 | 0.300 | 1.8 | 0.300 | 0.0 | 0.0% / 10 卡 |
| 0.40 | 0.0% | 0.0% | 0.396 | 6.7 | 0.396 | 6.7 | 0.396 | 0.0 | 0.0% / 12 卡 |
| 0.48 | 7.7% | 7.8% | 0.438 | 17.1 | 0.474 | 17.1 | 0.474 | 0.8 | 0.0% / 12 卡 |
| 0.55 | 89.1% | 89.1% | 0.059 | 89.5 | 0.533 | 89.5 | 0.541 | 3.1 | 0.0% / 12 卡 |
| 0.65 | 100.0% | 100.0% | 0.000 | 712.9 | 0.533 | 119.5 | 0.654 | 5.9 | 0.0% / 12 卡 |

![T2I 越过 0.48 req/s 同步 Goodput 断崖归零，异步弹性池稳步上行](assets/17-multimodal-serving-pipelines/fig-06.svg)

场景 B（文生视频 T2V）：单次 90.0 s，基础 4 组 4-GPU 并行 Worker 共 16 卡（容量 0.0444 req/s）；同步对比 60 s 与 120 s 超时；异步弹性组在队列 ≥ 2 时 90 s 冷启扩至 6 组共 24 卡（容量 0.0667 req/s，异步 SLA 360 s）：

| 到达率 $`\lambda`$ (req/s) | 同步 60 s 超时率 | 同步 120 s 超时率 | 同步 120 s 僵尸 GPU 占比 | 同步 120 s Goodput | 异步弹性 Goodput | 异步弹性排队 P95 (s) | 异步弹性端到端 P95 (s) | 异步弹性超时 / 终态组数 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.015 | 100.0% | 1.2% | 1.2% | 0.0137 | 0.0138 | 0.0 | 98.0 | 0.0% / 6 组 |
| 0.025 | 100.0% | 5.2% | 5.1% | 0.0212 | 0.0223 | 0.0 | 98.3 | 0.0% / 6 组 |
| 0.035 | 100.0% | 16.7% | 16.9% | 0.0267 | 0.0320 | 0.0 | 98.6 | 0.0% / 6 组 |
| 0.042 | 100.0% | 63.1% | 63.2% | 0.0145 | 0.0393 | 19.0 | 108.9 | 0.0% / 6 组 |
| 0.052 | 100.0% | 98.7% | 98.7% | 0.0007 | 0.0495 | 38.9 | 131.6 | 0.0% / 6 组 |

仿真结论清晰明确：

1. **同步 HTTP 只有 15 s 排队缓冲，过载 3% 即坍塌**：T2I 在 $`\lambda = 0.48\text{ req/s}`$（90% 利用率）时超时 7.7%；升至 0.55 req/s（仅超 8 卡容量 3.1%），排队 P95 跳至 89.5 s，超时与僵尸 GPU 均升至 89.1%，Goodput 跌至 0.059 req/s；0.65 req/s 时归零。T2V 在 60 s 网关恒定 100.0% 失败，120 s 网关在 0.042 req/s 仍有 63.1% 超时与 63.2% 僵尸浪费。
2. **异步契约配步级回调是稳态解**：入口落持久化队列即返 `HTTP 202` 与 `job_id`，经 SSE/WebSocket 或 gRPC 双向流推步级进度（Triton Decoupled 模型在 C API 以 `TRITONSERVER_RESPONSE_COMPLETE_FINAL` 标志、流式 gRPC 以 `triton_final_response` 参数标定完结[[18]](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/decoupled_models.html)）。8 卡异步加有界准入（超 SLA 返 429，见 [CTL-06](https://zyaochen.github.io/sre-control/06-load-shedding/)）在 0.55–0.65 req/s 守住 0.533 req/s 的 8 卡满载上限；弹性池（8→12 卡）在 0.65 req/s 达 0.654 req/s、排队 P95 5.9 s、0.0% 超时。
3. **双优先级队列吸收潮汐**：拆出高优 Fast 队列（严格 SLA 与热池）与低优 Relax 队列（填充空闲与 Spot GPU，见 [AI-04](./04-train-infer-colocation.md)），兼顾体验与利用率。

## 第 4 章 · 三级异构流水线隔离、背压与最优副本配比

把多模态或扩散推理拆成三级独立服务后，如果凭感觉配副本、不在级间设在途上限，系统反而会同时出现「最贵的 H100 空转」与「廉价节点数分钟内 OOM」。

### 4.1 为什么要隔离编码器、主干与 VAE/后处理三级流水线

以 SD3 / Flux / CogVideoX 一类扩散模型为例，请求依次经过三个硬件需求错配的阶段：

- **阶段 1（媒体预处理与文本编码）**：下载参考媒体、CPU 缩放抽帧、运行 T5-XXL / CLIP 文本编码器。耗时短（约 0.25 s），吃 CPU、网络带宽与 7–10 GiB 静态权重显存，适合 L4/A10G 或高核 CPU 节点。
- **阶段 2（DiT 多步去噪主干）**：耗时最长（图像 10–15 s，视频 60–120 s），纯 BF16/FP8 Tensor Core 算力密集，依赖 H100/H200 及机内 NVLink 跑 CFG/USP 并行。混部不仅占掉 7.75 GiB 辅权重显存，还令每张 H100 在每单里空等 1.75 s 非主干工作。
- **阶段 3（VAE 解码、转码与对象存储写入）**：将潜变量还原为高清像素或 48 帧视频，完成 PNG/H.264 编码并上传对象存储（见 [DATA-18](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)）。耗时中等（约 1.50 s），存在高分辨率显存尖峰（常需 Tiled VAE）与编码 CPU/I/O 开销，适合独立 L4/A10G + CPU 池。

![三级异构流水线按 2:18:3 配比，把 H100 完整留给 DiT 主干](assets/17-multimodal-serving-pipelines/fig-07.svg)

### 4.2 算例 3：吞吐木桶、无背压 OOM 倒计时与最优副本配比

设三级单副本服务时间与示意小时单价为：阶段 1 $`t_1 = 0.25\text{ s}`$（$`\mu_1 = 4.000\text{ req/s}`$，L4/CPU 节点 USD 0.60/hr）、阶段 2 $`t_2 = 12.0\text{ s}`$（$`\mu_2 = 0.0833\text{ req/s}`$，H100 节点 USD 3.50/hr）、阶段 3 $`t_3 = 1.50\text{ s}`$（$`\mu_3 = 0.6667\text{ req/s}`$，L4 节点 USD 0.90/hr）。目标稳态吞吐 $`\lambda = 1.20\text{ req/s}`$（72 图/分钟），各阶段安全利用率封顶 $`\rho_{\max} = 0.80`$（排队论依据见 [CTL-02](https://zyaochen.github.io/sre-control/02-queueing-for-controllers/)）。

串联流水线的系统容量与最优副本数为：

$$\mu_{\text{sys}} = \min\big(n_1 \mu_1,\; n_2 \mu_2,\; n_3 \mu_3\big), \qquad n_i^* = \max\!\left(n_{i,\text{HA}},\; \left\lceil \frac{\lambda}{\rho_{\max}\,\mu_i} \right\rceil\right)$$

用 `python3 calc/17.py` 对照三种方案：

| 部署方案 | 副本配置 (`S1 : S2 : S3`) | 各级容量 (req/s) | 整链有效容量 (req/s) | 小时成本 (USD/hr) | 单千图成本 (USD/1k) | 关键工程表现 |
|---|---|---|---:|---:|---:|---|
| 全 H100 混部 | 21×H100（串行 13.75 s） | 整机 1.527 | 1.527 | 73.50 | 17.01 | H100 有 12.7% 时间耗在非 DiT 环节并背负 7.75 GiB 辅权重 |
| 失衡分池（欠配 S3） | `2 : 18 : 1` | `8.00 / 1.50 / 0.67` | 0.667 | 65.10 | 不可达标 | 18 张 H100 被 1 张 VAE 卡锁死，无背压下 2–16 min 即 OOM |
| 最优异构分池 | `2 : 18 : 3` | `8.00 / 1.50 / 2.00` | 1.500 | 66.90 | 15.49 | 较全 H100 省 9.0%（约 9%），H100 专注 DiT，每级独立扩缩 |

在失衡分池 `2:18:1` 下，上游以 1.20 req/s 推送潜变量，1 副本阶段 3 仅能以 0.667 req/s（约 0.67 req/s）消化，级间队列以净速率 $`\Delta r = 0.533\text{ req/s}`$ 堆积。容器内存上限 32 GiB（32,768 MiB）下的 OOM 倒计时为：

$$T_{\text{OOM}} = \frac{M_{\text{limit}}}{\Delta r \cdot B_{\text{payload}}}$$

- 单条高分辨率图像中间缓冲 64 MiB 时，960.0 s（16.0 分钟）即触发内核 OOM Kill；
- 单条 48 帧视频帧张量 512 MiB 时，仅 120.0 s（2.0 分钟）即彻底耗尽 32 GiB 内存。

![阶段 3 欠配把整条流水线锁死在 0.67 req/s，按 2:18:3 省 9% 成本](assets/17-multimodal-serving-pipelines/fig-08.svg)

### 4.3 用 Triton `max_inflight_requests` 与令牌桶落地跨级背压

NVIDIA Triton Inference Server 的 Ensemble Models 文档专门警示（上游 100 req/s 预处理喂给 10 req/s 推理模型）：无背压时中间张量会在流水线内无界累积直至 OOM；因此 `ensemble_scheduling` 提供 `max_inflight_requests` 限制每步全局并发在途数，触顶即暂停上游投递[[17]](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/ensemble_models.html)[[18]](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/decoupled_models.html)。

按利特尔定律加 2.5 倍突发缓冲与副本余量标定在途上限：

$$L_{\text{inflight}, i} = \left\lceil \lambda \cdot t_i \cdot 2.5 \right\rceil + n_i$$

对阶段 3（$`\lambda = 1.20`$、$`t_3 = 1.50\text{ s}`$、$`n_3 = 3`$），算得单级在途上限 $`L_{\text{inflight},3} = \lceil 4.5 \rceil + 3 = 8`$，可在分布式编排中由阶段 3 消费信号量执行，将单条 512 MiB 视频张量的级间峰值缓冲锁死在 4.0 GiB 以内。需特别注意：Triton `ensemble_scheduling.max_inflight_requests` 是对 Ensemble 内**每一步统一生效**的单一上限（`StepInflightRequestLimiter` 按步各建一个同值实例），若在包含 18×H100 阶段 2（12.0 s/单，1.20 req/s 需 14.4 条平均并发、满载 18 条）的单组 3 步 Ensemble 里直接填 `8`，会反过来把阶段 2 限死在 8/12 = 0.667 req/s。单组 3 步 Ensemble 须按最高并发步（阶段 2）取不低于 18 的值（例如 `24`，将阶段 3 最坏缓冲封顶在 12.0 GiB / 1.5 GiB），或拆分为跨节点独立队列由阶段 3 单独限 8。单组 Triton Ensemble `config.pbtxt` 核心片段如下：

```protobuf
name: "diffusion_3stage_pipeline"
platform: "ensemble"
max_batch_size: 1
ensemble_scheduling {
  max_inflight_requests: 24
  step [
    {
      model_name: "text_encoder_stage1"
      model_version: -1
      input_map { key: "PROMPT" value: "PROMPT" }
      output_map { key: "COND_EMBEDS" value: "cond_embeds" }
    },
    {
      model_name: "dit_denoiser_stage2"
      model_version: -1
      input_map { key: "COND_EMBEDS" value: "cond_embeds" }
      output_map { key: "LATENTS" value: "latents" }
    },
    {
      model_name: "vae_postproc_stage3"
      model_version: -1
      input_map { key: "LATENTS" value: "latents" }
      output_map { key: "MEDIA_URI" value: "MEDIA_URI" }
    }
  ]
}
```

跨节点分布式编排遵循相同法则：级间消息只传对象存储 URI 或 RDMA/NIXL 张量句柄，不把百 MB 原始像素塞进 MQ Broker；下游按在途信号量 Pull 拉取，触顶时逐级向入口异步队列传导背压并触发 429 弃载或扩容。

## 第 5 章 · 典型故障与公开事故：缓存失步、事件循环锁死与僵尸去噪

2025 至 2026 年，多模态与扩散推理引擎在高并发投产中密集暴露了三类纯文本推理未曾遇到的缺陷：跨进程多模态缓存失步、同步 CPU 预处理锁死事件循环，以及扩散批准入窗口中止竞态。

### 5.1 【厂商公告】vLLM 镜像多模态缓存失步漏洞 GHSA-ph3r-5jfg-f84f（CVE-2026-105753，2026 年 9 月）：拒绝请求污染 P0 哈希触发核心断言

2026 年 9 月 28 日，vLLM 发布安全公告 `GHSA-ph3r-5jfg-f84f`（`CVE-2026-105753`，CVSS 3.1 评分 6.5，`CWE-617` 可达断言，影响 `< 0.28.0`，在 `v0.25.1` 提交 `752a3a504485` 确认，修复版本 `>= 0.28.0`）[[20]](https://github.com/vllm-project/vllm/security/advisories/GHSA-ph3r-5jfg-f84f)。

vLLM 默认镜像 LRU 多模态缓存（`mm_processor_cache_type="lru"`）跨两进程维护状态：前端（P0）`MultiModalProcessorSenderCache` 仅存哈希元数据，引擎核心（P1）`MultiModalReceiverCache` 存真实张量，依赖双方按请求严格锁步调用 `get_and_update()`。当带图超长请求在 P0 完成渲染并写入 `mm_hash` 后，因超过 `max_model_len` 被拒绝而未送达 P1 时，锁步不变量破裂：后续复用该图的请求命中 P0 缓存，P0 只向 P1 发 `None` 占位符，从未见过该哈希的 P1 在 `vllm/multimodal/cache.py` 中直接触发 `assert mm_item is not None, f"Expected a cached item for {mm_hash=}"` 断言异常。该缺陷可由低权限用户经标准入口远程触发可用性中断（不涉代码执行或数据泄露）；升级 `v0.28.0+` 前可通过 `--mm-processor-cache-type shm` 切换共享内存缓存，或设 `--mm-processor-cache-gb 0` 禁用多模态处理器缓存规避（公告提及不受影响的 `processor_only` 是非 IPC 场景下的内部回退路径，并非 `--mm-processor-cache-type` 的可选 CLI 值）。

### 5.2 【公开事件·审计报告】vLLM Issue #49317 与 PR #49608（2026 年 7–8 月）：同步多模态 CPU 预处理锁死事件循环饿死 GPU

2026 年 7 月 21 日，社区在 vLLM Issue #49317 报告了多模态相关性打分服务的吞吐坍塌（vLLM `v0.19.1` 至 `v0.25.1`，V1 `AsyncLLM`，Qwen3.5 多模态模型）[[21]](https://github.com/vllm-project/vllm/issues/49317)。单请求含 1 张共享查询图加约 200 张互异文档图（`max_tokens=1`）。压测时 GPU `sm ≈ 0` 近乎闲置、调度器无排队，放大 `max_num_batched_tokens`（8,192 → 32,768）毫无起色。

根因在 `vllm/v1/engine/async_llm.py`（v0.25.1 第 349 行 / v0.19.1 第 356 行）：`AsyncLLM.add_request()` 在 `await self.engine_core.add_request_async(request)` 前同步调用 `self.input_processor.process_inputs(...)`，未作线程池卸载。200 张不重复文档图无法命中哈希缓存，CPU 缩放与切块霸占了唯一的 `asyncio` 事件循环线程，把并发协程串行堵在调度器门外。2026 年 8 月 1 日合入的 PR #49608 将原始提示预处理卸至渲染线程池[[22]](https://github.com/vllm-project/vllm/pull/49608)；H100 跑 Qwen2-VL-2B（32 并发 × 4 张不同 `1024×1024` 图）复测显示，平均端到端延迟由 6.17 s 降至 3.50 s，最大事件循环停顿由 6.14 s 压至 0.99 s，平均心跳间隔由 323 ms 降至 2 ms。

### 5.3 【公开事件·审计报告】vLLM-Omni Issue #11852（2026 年 12 月）：扩散批准入窗口已取消请求仍派发形成僵尸去噪

2026 年 12 月 8 日，`vllm-project/vllm-omni` 公开 Issue #11852（`Diffusion requests aborted during batch admission can still be dispatched`）[[23]](https://github.com/vllm-project/vllm-omni/issues/11852)。开启扩散请求批处理时，若调用方在请求处于 `WAITING` 态等待准入窗口期间调用 `abort()`，引擎接受了取消，却在窗口返回后未先排空 `abort` 队列，仍将已取消 ID 派发给扩散执行器。提交 `da3d1a4d3ce8` 的复现记录到派发波次为 `[['cancelled']]` 与 `[['cancelled', 'peer']]`（而非 `[]` 与 `[['peer']]`），调用方甚至在取消后仍收到 `request_started` 事件。在 15–90 s 扩散去噪里，漏排一条取消请求即白烧 15–90 GPU 秒并拖累同批正常请求。

![超时不断连与未排空中止形成僵尸算力环，入口背压才能斩断](assets/17-multimodal-serving-pipelines/fig-09.svg)

### 5.4 【示意】三级异构扩散流水线阶段 3 欠配与同步超时叠加的 OOM 及僵尸算力推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/17.py` 算例 2B 与算例 3）。某生成平台将 12B DiT 拆成三级异构池支撑 1.20 req/s 图像流量（安全利用率 80%），运维误将阶段 3 VAE 节点仅配 1 个 L4（配比 `2 : 18 : 1`）且未设 Triton `max_inflight_requests`；同时 8 卡灰度 T2I 池（15 s/单）仍挂 30 s 同步 HTTP 网关且未开启派发前 `abort` 排空。

1. **下游 OOM 倒计时（T+0 到 T+16 min）**：流量爬至 1.20 req/s 后，18 张 H100 以 1.20 req/s 推送潜变量，1 张 VAE 卡上限仅 0.667 req/s，级间队列按 0.533 req/s 净增速堆积。64 MiB 图像缓冲在 960.0 s（16.0 分钟）触及 32 GiB 容器上限触发 OOM Kill（512 MiB 视频帧张量仅 120.0 s 即崩溃），重启后重放积压消息陷入循环。
2. **灰度同步池僵尸锁死（T+5 min 起）**：8 卡灰度池到达率升至 0.55 req/s，排队 P95 达 89.5 s，同步超时率升至 89.1%；未排空中止队列令 89.1% 的 H100 算力消耗在已返回 504 的僵尸去噪上，Goodput 跌至 0.059 req/s，而 GPU 利用率监控仍报 99%。
3. **止损与根治**：网关全量切换 `HTTP 202` 异步队列、入口排队估算 429 弃载并开启派发前中止排空；按 `python3 calc/17.py` 将三级配比补齐为 `2 : 18 : 3`（小时成本 USD 66.90/hr，较 21 卡全 H100 混部 USD 73.50/hr 省 9.0%），阶段 3 消费信号量限在途 8 将级间缓冲封顶在 4.0 GiB（单组 3 步 Triton Ensemble 则需将统一 `max_inflight_requests` 设为 ≥ 18 如 24 以免限死阶段 2）；灰度池接入队列深度 ≥ 4 触发的 8→12 卡弹性伸缩，在 0.55–0.65 req/s 保持 0.0% 超时与 0.541–0.654 req/s 全额 Goodput。

## 第 6 章 · Runbook：多模态与扩散推理流水线排障与护栏清单

以下 12 条检查项以 Qwen2-VL-72B + vLLM 及 12B DiT + 异步队列/Triton 三级流水线为基线；换模型或卡型前先运行 `python3 calc/17.py` 重算隐式视觉 Token 并发上限与三级配比。

- [ ] **1. 封顶 `max_pixels` 与单请求媒体数**：核查 `preprocessor_config.json`、`--mm-processor-kwargs` 与 `--limit-mm-per-prompt`。若仍为默认 `max_pixels=12845056`（16,384 视觉 Token/图），调至 `1003520`–`2007040` 并设 `--limit-mm-per-prompt '{"image":4,"video":1}'`，防 4K 截图将 4×H100 并发从 972 压至 40。
- [ ] **2. 审计媒体 URL 拉取 SSRF 护栏**：核查 `--allowed-media-domains` 白名单、`VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` 与 `--allowed-local-media-path`；对外服务将下载隔离至 DMZ 预处理池。
- [ ] **3. 排查 GPU 闲置下的事件循环阻塞**：比对 `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`、`vllm:num_requests_waiting` 与 `asyncio` 心跳。若 GPU < 15%、等待为 0、单核 CPU 100% 且心跳 > 50 ms（PR #49608 前达 323 ms），升级含该修复的 vLLM、调高 `--api-server-count`，视频启用 NVDEC 硬件解码。
- [ ] **4. 核查多模态镜像缓存漏洞版本**：查 `vllm.__version__` 与 `--mm-processor-cache-type`。凡 `< 0.28.0` 且用默认 `lru` 镜像缓存的共享实例存在 `GHSA-ph3r-5jfg-f84f`（CVE-2026-105753）断言风险，升级 `>= 0.28.0`，临时止损切 `--mm-processor-cache-type shm` 或设 `--mm-processor-cache-gb 0` 禁用缓存（`processor_only` 非有效 CLI 枚举值）。
- [ ] **5. 长视频启用编码后剪枝与帧率封顶**：单请求视频视觉 Token P95 > 6,000（32 帧 `672×672` 占 9,216 Token，并发跌至 45）且精度达标时，对实现 `SupportsMultiModalPruning` 的模型（如 Qwen2.5-VL / Qwen3-VL；Qwen2-VL 本身不支持，启动会报错拒绝）开 `--video-pruning-rate 0.5 --video-pruning-method evs` 压缩约 50% Prefill 与 KV（同规格 72B 并发升至 87）；不支持剪枝的模型在入口限抽帧数与分辨率上限。
- [ ] **6. 评估 EPD 分离与共享缓存配比**：多图请求拖累纯文本 P99 TTFT > 30% 或单请求 ViT > 80 ms 时，拆独立 `E` 池（`--mm-encoder-only --disable-prefix-caching`）与 `PD` 池，经 Mooncake/NIXL 传嵌入并按 `python3 calc/17.py` 配 `E:PD`（`2×1080p` 0% 缓存 `3:8`，50% 缓存 `2:8`）。
- [ ] **7. 确认跨池零重复媒体解码**：查 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/) Trace 中同一 `request_id` 的解码 Span 数。出现双次解码（[AI-10](./10-prefill-decode-disaggregation.md) 5.3 节 Dynamo #19329）即启用 metadata-only 透传，并确保 NIXL KV 租约 > 3× 跨阶段交接 P99。
- [ ] **8. 清查扩散同步 HTTP 与超时红线**：单次去噪 P95 > 5 s 且同步网关超时 ≤ 60 s（90 s 视频 100% 超时；15 s 图像过 90% 利用率即断崖）时，改 `HTTP 202` 异步提交 + `job_id` 或 SSE/gRPC 步级回调。
- [ ] **9. 监控并阻断扩散僵尸去噪算力**：按 `1 - (rate(diffusion_jobs_delivered_total[5m]) / rate(diffusion_jobs_executed_total[5m]))` 监控僵尸占比；超 5% 核查批准入窗口唤醒前是否排空 `abort` 队列（vLLM-Omni #11852），并在步边界查取消标记。
- [ ] **10. 校验 CFG 显存峰值与多卡并行**：上线前用 `python3 calc/17.py` 按 $`B_{\text{eff}} = 2B`$ 核算激活。单卡总显存超 90%（H100 为 72.0 GiB，720p×48 帧单卡已达 65.74 GiB）或耗时超 SLA 时，开 2 卡 CFG 并行或 4 卡 `CFG2+USP2`（xDiT），勿盲调 `batch_size`。
- [ ] **11. 对账三级吞吐比与级间背压**：核对 $`\rho_i = \lambda / (n_i \mu_i)`$，任一级 > 0.80 或下游容量低于上游推送速率即按 $`n_i^* = \lceil \lambda / (0.80 \mu_i) \rceil`$ 补齐（`2:18:1` → `2:18:3`）；对阶段 3 消费队列按 $`\lceil 2.5 \lambda t_i \rceil + n_i`$ 设在途信号量上限（阶段 3 为 8，锁缓冲 < 25% 容器内存）；若使用单组多步 Triton Ensemble，其统一的 `max_inflight_requests` 须取各步最高并发需求之上（如本例阶段 2 需 ≥ 18，可设 24），避免反过来饿死主干步。
- [ ] **12. 配置队列驱动扩散扩缩与双队列隔离**：摘除仅按 GPU 利用率缩容的规则（防误杀在途 90 s 视频），改按队列深度与估算等待扩容（T2I ≥ 4、T2V ≥ 2），配 `preStop` 排空完整去噪，并用 Fast / Relax 双队列隔离交互与低优流量。

## 延伸阅读

- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：纯文本 KV 显存面积、Roofline 与 RECOMPUTE 亚稳态基线。
- 📎 [AI-10｜在线推理集群｜Prefill 与 Decode 分离部署：PD 池配比算术、KV 传输拥塞与异构卡型分工](./10-prefill-decode-disaggregation.md)：PD 分离与 NIXL/Mooncake 传输，含 5.3 节 Dynamo #19329 视频重解码击穿 KV 租约复盘。
- 📎 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)：文本前缀复用与编码器缓存（EC Cache）协同降 TTFT。
- 📎 [AI-13｜模型网关与治理｜AI 服务 SLO 与 Token 级限流：TTFT/TPOT/ITL 分解、成本加权配额与并发/Token 双桶](./13-llm-slo-token-rate-limiting.md)：将视觉 Token 与扩散 GPU 秒纳入成本加权配额限流。
- 📎 [AI-18｜Agent 与 AI 经济性｜Agent 运行时可靠性与防失控：工具调用循环、步数/成本熔断、状态持久化与沙箱池化](./18-agent-runtime-reliability.md)：多模态与生成工具接入 Agent 循环时的步数与预算熔断。
- 📎 [DATA-18｜AI 数据底座｜超大规模对象存储与缓存加速：纠删码重建带宽、强一致元数据、前缀限流与 JuiceFS/Alluxio 预热](https://zyaochen.github.io/sre-data/18-object-storage-ec-cache/)：多模态输入拉取与扩散产出持久化的对象存储底座。
- 📎 [CTL-02｜控制论底座｜排队论给控制器的约束：利特尔定律、利用率拐点、尾延迟放大与滞后信号](https://zyaochen.github.io/sre-control/02-queueing-for-controllers/)：利特尔定律、80% 拐点与串联排队推导。
- 📎 [CTL-06｜过载与准入｜弃载：自适应 LIFO 与 CoDel、优先级与按成本弃载、弃载点选在哪一层](https://zyaochen.github.io/sre-control/06-load-shedding/)：异步长任务入口估算等待弃载与优先级分级。
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)：跨阶段媒体解码、视觉编码与扩散作业的链路追踪。
- 📎 [SYS-18｜AI 系统｜AI 节点系统解剖：HGX/NVL72 机内拓扑、内核驱动、锁页内存风暴与统一内存](https://zyaochen.github.io/sre-system/18-ai-node-architecture/)：H100 NVLink、PCIe 与 NVDEC 硬件解码拓扑。

## 参考文献

[1] Peng Wang, Shuai Bai, Sinan Tan, et al. Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution. arXiv:2409.12191 (2024) [https://arxiv.org/abs/2409.12191](https://arxiv.org/abs/2409.12191)

[2] Qwen Team. Qwen2-VL-7B-Instruct preprocessor_config.json. Hugging Face (2024) [https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/raw/main/preprocessor_config.json](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/raw/main/preprocessor_config.json)

[3] Qwen Team. Qwen2-VL-72B-Instruct config.json. Hugging Face (2024) [https://huggingface.co/Qwen/Qwen2-VL-72B-Instruct/raw/main/config.json](https://huggingface.co/Qwen/Qwen2-VL-72B-Instruct/raw/main/config.json)

[4] Shuai Bai, Keqin Chen, Xuejing Liu, et al. Qwen2.5-VL Technical Report. arXiv:2502.13923 (2025) [https://arxiv.org/abs/2502.13923](https://arxiv.org/abs/2502.13923)

[5] Haotian Liu, Chunyuan Li, Yuheng Li, Bo Li, Yuanhan Zhang, Sheng Shen, Yong Jae Lee. LLaVA-NeXT: Improved reasoning, OCR, and world knowledge. LLaVA Project Blog (2024) [https://llava-vl.github.io/blog/2024-01-30-llava-next/](https://llava-vl.github.io/blog/2024-01-30-llava-next/)

[6] vLLM Authors. Multimodal Inputs — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/multimodal_inputs/](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)

[7] vLLM Authors. Disaggregated Encoder — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/disagg_encoder/](https://docs.vllm.ai/en/stable/features/disagg_encoder/)

[8] vLLM Team. Encoder Disaggregation for Scalable Multimodal Model Serving. vLLM Blog (2025) [https://vllm.ai/blog/2025-12-15-vllm-epd](https://vllm.ai/blog/2025-12-15-vllm-epd)

[9] Inferact, InferMatrix, IBM, and Mooncake Teams. Encoder Disaggregation in vLLM: Scaling Multimodal Serving with EPD. vLLM Blog (2026) [https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd)

[10] William Peebles, Saining Xie. Scalable Diffusion Models with Transformers. IEEE/CVF ICCV '23, arXiv:2212.09748 (2023) [https://arxiv.org/abs/2212.09748](https://arxiv.org/abs/2212.09748)

[11] Jonathan Ho, Tim Salimans. Classifier-Free Diffusion Guidance. arXiv:2207.12598 (2022) [https://arxiv.org/abs/2207.12598](https://arxiv.org/abs/2207.12598)

[12] Patrick Esser, Sumith Kulal, Andreas Blattmann, et al. Scaling Rectified Flow Transformers for High-Resolution Image Synthesis. ICML '24, arXiv:2403.03206 (2024) [https://arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206)

[13] Zhuoyi Yang, Jiayan Teng, Wendi Zheng, et al. CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer. arXiv:2408.06072 (2024) [https://arxiv.org/abs/2408.06072](https://arxiv.org/abs/2408.06072)

[14] Jiarui Fang, Jinzhe Pan, Xibo Sun, Aoyu Li, Jiannan Wang. xDiT: an Inference Engine for Diffusion Transformers (DiTs) with Massive Parallelism. arXiv:2411.01738 (2024) [https://arxiv.org/abs/2411.01738](https://arxiv.org/abs/2411.01738)

[15] Muyang Li, Tianle Cai, Jiaxin Cao, et al. DistriFusion: Distributed Parallel Inference for High-Resolution Diffusion Models. IEEE/CVF CVPR '24, arXiv:2402.19481 (2024) [https://arxiv.org/abs/2402.19481](https://arxiv.org/abs/2402.19481)

[16] Shubham Agarwal, Subrata Mitra, Sarthak Chakraborty, Srikrishna Karanam, Koyel Mukherjee, Shiv Kumar Saini. Approximate Caching for Efficiently Serving Text-to-Image Diffusion Models (NIRVANA). USENIX NSDI '24, arXiv:2312.04429 (2024) [https://arxiv.org/abs/2312.04429](https://arxiv.org/abs/2312.04429)

[17] NVIDIA. Ensemble Models — NVIDIA Triton Inference Server User Guide (2026) [https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/ensemble_models.html](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/ensemble_models.html)

[18] NVIDIA. Decoupled Backends and Models — NVIDIA Triton Inference Server User Guide (2026) [https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/decoupled_models.html](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/decoupled_models.html)

[19] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[20] vLLM Security Team. GHSA-ph3r-5jfg-f84f (CVE-2026-105753): Mirrored multimodal IPC caches desync after a rejected request — a later request reusing the same media hash trips a receiver assertion in the engine core. GitHub Security Advisories (2026) [https://github.com/vllm-project/vllm/security/advisories/GHSA-ph3r-5jfg-f84f](https://github.com/vllm-project/vllm/security/advisories/GHSA-ph3r-5jfg-f84f)

[21] vLLM Contributors. Issue #49317: AsyncLLM add_request runs multimodal process_inputs (HF processor) synchronously on the event-loop thread, serializing per-request image preprocessing and starving the GPU under concurrent multi-image requests. GitHub (2026) [https://github.com/vllm-project/vllm/issues/49317](https://github.com/vllm-project/vllm/issues/49317)

[22] vLLM Contributors. PR #49608: [Core] Offload raw-prompt preprocessing to renderer thread pool in AsyncLLM. GitHub (2026) [https://github.com/vllm-project/vllm/pull/49608](https://github.com/vllm-project/vllm/pull/49608)

[23] vLLM-Omni Contributors. Issue #11852: Diffusion requests aborted during batch admission can still be dispatched. GitHub (2026) [https://github.com/vllm-project/vllm-omni/issues/11852](https://github.com/vllm-project/vllm-omni/issues/11852)

---

上一篇：[AI-16｜模型网关与治理｜语义缓存、结构化输出与长上下文护栏：命中率与误召回权衡、文法约束开销与 OOM 拦截](./16-semantic-cache-structured-output.md) · [目录](./README.md) · 下一篇：[AI-18｜Agent 与 AI 经济性｜Agent 运行时可靠性与防失控：工具调用循环、步数/成本熔断、状态持久化与沙箱池化](./18-agent-runtime-reliability.md)
