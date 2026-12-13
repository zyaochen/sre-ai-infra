# AI-15｜模型网关与治理｜量化、推理引擎升级与线上质量漂移：FP8/INT4 数值退化、非确定性复现与发布评测门禁

> **一句话**：AI 推理最隐蔽的故障是「HTTP 200 全绿、延迟更低、吞吐更高，但模型在长尾开始乱答」。权重量化与 KV 量化在离群值、超长规约维与反量化边界处会诱发精度断崖，引擎升级与动态合批会经浮点非结合律击碎 `temperature=0` 复现性；守住线上质量靠「离线黄金集 + 全量影子比对 + 序贯哨兵 + 秒级回滚」四道门禁。
>
> 🎯 **这篇文档解决什么问题**：线上发布反复出现四个反直觉现象。70B 模型压成 FP8 或 INT4 后，平均困惑度几乎不变，代码、多步数学与严格 JSON 工具调用却在长尾成倍出错；开启 `--kv-cache-dtype fp8` 在 4K–16K 压测全绿，128K 长文档检索准确率却从 91% 坠落至 13% 且零报错；锁定 `temperature=0` 连续发 1,000 次相同请求，依然吐出 80 种回答，复现不了用户截图乱码；引擎小版本升级或开 CUDA Graph 后监控全绿，数小时后用户投诉才暴露数万条夹杂异语种或语法损坏的 HTTP 200 响应。
>
> 使用方式：第 1 章给定量化显存算术与退化机制；第 2 章拆解非确定性与引擎升级漂移；第 3 章用二项检验与 SPRT/mSPRT 算清样本量与窗口；第 4 章构建黄金集、影子流量、四类哨兵与回滚闭环；第 5 章复盘四组真实案例与推演。值班排障翻到第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **量化把 70B 显存门槛压至双卡乃至单卡，但精度断崖专挑长尾与超长上下文出现**：Llama 3.1 70B（70.55B，BF16 131.42 GiB）[[9]](https://arxiv.org/abs/2407.21783)在 H100 80 GB（净可用 68.0 GiB/卡）上保留 `embed_tokens` 与 `lm_head` 为 BF16 时，FP8 权重占 67.68 GiB（TP=2 净 KV 68.32 GiB，109 条 4K 并发，半数卡数持平 BF16 TP=4 的 112 条），INT4 AWQ（`group_size=128`）压至 37.04 GiB，单卡装下并余 30.96 GiB KV（24 条 BF16 或 49 条 FP8 4K 并发）。Kurtic 等人逾 50 万次评测（ACL 2025）证实 W8A8-FP8 跨规模近无损、调优 W4A16 退化可控[[6]](https://arxiv.org/abs/2411.02355)，但 Hopper FP8 KV 在 128K 大海捞针时曾因硬件累加失准从 91% 跌至 13%，经两级累加恢复至 89%[[22]](https://vllm.ai/blog/2026-04-22-fp8-kvcache)。
- **`temperature=0` 不保逐位复现，核心诱因是批不变性缺失**：Thinking Machines Lab（2025）指出常规前向核并无原子加竞态，非确定性源于并发波动改变批大小，触发 Split-K 与 Split-KV 切分变化并经浮点非结合律改写舍入[[14]](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)。Qwen3-235B-A22B 零温度采样 1,000 次在第 103 字首分叉并衍生 80 种回答；启用批不变核后 1,000/1,000 逐位一致，单卡 Qwen3-8B 耗时从 26 s 升至 42 s[[14]](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)。PyTorch 与 cuBLAS 亦声明跨版本、跨架构与多流共享句柄不保逐位一致[[15]](https://docs.pytorch.org/docs/2.15/notes/randomness.html)[[16]](https://docs.nvidia.com/cuda/cublas/index.html)。
- **稀疏格式退化所需样本远超直觉，反复偷看会把误报推高六倍**：基线 JSON 错率 $`p_0 = 0.5\%`$，以 80% 功效、单侧 $`\alpha = 0.05`$ 检出 $`p_1 = 1.5\%`$，正态近似低估为 477 条，精确二项需 604 条（$`c \ge 7`$，功效 80.1%）；5% 金丝雀双样本需金丝雀侧 520 条（全站 10,400 条），10 req/s 需 17.3 分钟（1% 需 81.0 分钟）。16 次朴素偷看使健康版误报从 5% 胀至 30.5%；Wald SPRT 压至 292 条（误报 3.36%），Beta-mSPRT[[19]](https://arxiv.org/abs/1512.04922)始终有效严守误报（实测 2.27%，中位 451 条）。
- **前置 100% 异步影子流量，让低 QPS 检出提速数十倍且零暴露**：10 req/s 开启 100% 影子加 SPRT 仅需 0.49 分钟（292 条）；2 req/s 端点把 1% 金丝雀的 405.0 分钟压至 2.43 分钟，用户零暴露。
- **四类零模型成本在线哨兵联动 120 s 回滚，将 HTTP 200 爆炸半径压低三个数量级**：200 req/s 遇 +1.0% 静默坏响应，人工发现（6 h + 30 m）放出 46,800 条、1 h 批检放出 7,800 条；接入 JSON SPRT + 8-gram 死循环 + 非预期字符 + 长度 CUSUM（`ARL0 = 40,390`、`ARL1 = 93`）配 5% 金丝雀回滚降至 15 条，前置 Golden Eval 与影子门禁清零。

本篇落在全书「正确性与韧性」与「效能与经济性」的交汇点：沿用 [AI-09](./09-inference-queueing-kv-memory.md) 显存口径量化压缩红利，再拆解数值退化、批不变性缺失与发布统计门禁。相邻分工：[AI-06](./06-stragglers-silent-corruption.md) 讲训练侧 SDC，[AI-11](./11-kv-cache-prefix-routing.md) 讲前缀路由与 SGLang PR #24198，[AI-14](./14-model-gateway-routing-fallback.md) 讲容灾与 Anthropic 1M 池误路由，[AI-16](./16-semantic-cache-structured-output.md) 讲语义缓存与文法约束；统计理论见 [CTL-15](https://zyaochen.github.io/sre-control/15-canary-sequential-testing/)，埋点见 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)，权重安全见 [SEC-19](https://zyaochen.github.io/sre-security/19-model-supply-weight-security/)。

![四道门禁拦住 HTTP 200 下的量化与内核漂移](assets/15-quantization-drift-eval-gates/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · 量化与退化 | 70B 压成 FP8/INT4 省多少卡，长尾为何先崩 | 离群值、E4M3/E5M2、两级累加、校准偏倚 | `calc/15.py`、`llm-compressor` |
| 第 2 章 · 非确定性与升级 | `temperature=0` 为何分叉，升级镜像为何漂移 | 非结合律、批不变性缺失、Split-K/KV、cuBLAS | `VLLM_BATCH_INVARIANT=1` |
| 第 3 章 · 统计样本算术 | 0.5%→1.5% 需多少样本与时间，偷看为何失灵 | 精确二项、偏斜双样本、Wald SPRT、mSPRT | `calc/15.py`、序贯状态机 |
| 第 4 章 · 哨兵与回滚 | 如何秒级抓 HTTP 200 乱码并压低爆炸半径 | Golden Eval、100% 影子、4 类哨兵、CUSUM | `lm-eval`、网关镜像 |
| 第 5 章 · 公开事故 | 编译器、硬件累加、反量化与图捕获如何出错 | XLA 近似 Top-K、FA3 100K、Marlin、Graph | 官方复盘与社区 PR/Issue |
| 第 6 章 · Runbook | 量化上线、引擎升级与质量投诉的处置顺序 | 12 条检查项与二分止损流程 | Eager 对照、120 s 回滚 |

## 第 1 章 · 权重量化与 KV 量化的显存收益与数值退化机制

把 70B 模型从 BF16 量化到 FP8 或 INT4，是推理集群降低单 Token 硬件成本最直接的杠杆：权重显存直接削减 48.5% 至 71.8%，Decode 阶段 HBM 搬运同步缩水。但精度误差从不均匀分摊——它在常规闲聊中隐身，专门在激活离群值通道、校准盲区与超长规约维上触发断崖。

### 1.1 70B 模型跨精度显存、单卡可行性与吞吐对账

沿用 [AI-09](./09-inference-queueing-kv-memory.md) 核自 Llama 3.1 70B Instruct 的精确参数[[9]](https://arxiv.org/abs/2407.21783)：80 层、$`H = 8{,}192`$、64 查询头（$`d_h = 128`$）、8 组 GQA 键值头、SwiGLU 中间维 $`28{,}672`$、词表 $`128{,}256`$，总参数 70,553,706,496（70.55B）。`embed_tokens`、`lm_head` 与 RMSNorm 共 2.10B 参数保留 BF16（3.92 GiB），仅压缩其余 68.45B 线性权重（vLLM FP8 默认跳过 `lm_head`[[11]](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/)，TensorRT-LLM #652 亦证实误量化 `lm_head` 致掉点[[25]](https://github.com/NVIDIA/TensorRT-LLM/issues/652)）。计入元数据后，`python3 calc/15.py` 算得四档权重体积：

- **BF16（W16A16）**：全量 2 B/param，131.42 GiB；单 Token BF16 KV 320 KiB。
- **FP8（W8A8-FP，128×128 块缩放）**：3.92 + 63.75 + 0.016 = 67.68 GiB（BF16 的 51.5%）；FP8 KV 160 KiB/tok。
- **INT8（W8A8-INT，逐通道缩放）**：同为 67.68 GiB（51.5%）。
- **INT4 AWQ / GPTQ（W4A16，`group_size=128`）**：3.92 + 31.88 + 1.25（FP16 scale + INT4 zero）= 37.04 GiB（BF16 的 28.2%）。

![70B 权重压至 37.04 GiB，INT4 单卡留 30.96 GiB KV](assets/15-quantization-drift-eval-gates/fig-02.svg)

硬件预算对齐 [AI-09](./09-inference-queueing-kv-memory.md)：H100 SXM 标称 80 GB HBM3（带宽 3.35 TB/s，BF16 稠密 989 TFLOPS、FP8 稠密 1,979 TFLOPS[[10]](https://www.nvidia.com/en-us/data-center/h100/)；实机约 79.65 GiB），以 80.0 GiB 基数按 0.90 利用率取 72.0 GiB/卡、扣 4.00 GiB/卡运行时，净可用 68.0 GiB/卡。Decode 按 70% 有效带宽（2.345 TB/s/GPU）、$`S_{\text{ctx}} = 4{,}096`$、固定开销 0.5 ms（TP=1）或 2.0 ms（TP≥2）及 W4A16 高批（$`B \ge 16`$）1.15× 示意反量化系数复算：

| 精度组合 | 权重 (GiB) | TP 档位 | 净余 KV (GiB) | 最大 KV Token | 4K 并发上限 | $`B=1`$ 耗时 (吞吐) | 高批 $`B`$ 聚合吞吐 (单卡) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 + BF16 KV | 131.42 | TP=2 | 4.58 | 15,019 | 3 条 | 32.4 ms (30.9 tok/s) | $`B=3`$: 91 (46 tok/s/GPU) |
| BF16 + BF16 KV | 131.42 | TP=4 | 140.58 | 460,663 | 112 条 | 17.2 ms (58.2 tok/s) | $`B=32`$: 1,480 (370 tok/s/GPU) |
| FP8 W8A8 + FP8 KV | 67.68 | TP=1 | 0.32 | 2,083 | 0 条 | 31.8 ms (31.5 tok/s) | 无法承载 4K 并发 |
| FP8 W8A8 + FP8 KV | 67.68 | TP=2 | 68.32 | 447,728 | 109 条 | 17.6 ms (56.7 tok/s) | $`B=32`$: 1,450 (725 tok/s/GPU) |
| FP8 W8A8 + FP8 KV | 67.68 | TP=4 | 204.32 | 1,339,017 | 326 条 | 9.8 ms (101.8 tok/s) | $`B=32`$: 2,658 (665 tok/s/GPU) |
| INT8 W8A8 + BF16 KV | 67.68 | TP=2 | 68.32 | 223,864 | 54 条 | 17.8 ms (56.2 tok/s) | $`B=32`$: 1,201 (600 tok/s/GPU) |
| INT4 AWQ + BF16 KV | 37.04 | TP=1 | 30.96 | 101,460 | 24 条 | 18.0 ms (55.5 tok/s) | $`B=24`$: 670 (670 tok/s/GPU) |
| INT4 AWQ + BF16 KV | 37.04 | TP=2 | 98.96 | 324,283 | 79 条 | 10.8 ms (92.9 tok/s) | $`B=32`$: 1,436 (718 tok/s/GPU) |
| INT4 AWQ + FP8 KV | 37.04 | TP=1 | 30.96 | 202,921 | 49 条 | 17.7 ms (56.4 tok/s) | $`B=32`$: 1,048 (1,048 tok/s/GPU) |
| INT4 AWQ + FP8 KV | 37.04 | TP=2 | 98.96 | 648,566 | 158 条 | 10.6 ms (94.1 tok/s) | $`B=32`$: 1,880 (940 tok/s/GPU) |

这组对账给出三条部署选型判断：第一，FP8 单卡（67.68 GiB）虽能勉强拉起进程，但净 KV 仅剩 0.32 GiB（2,083 Token），连 1 条 4K 请求都装不下；升至 TP=2 后净 KV 达 68.32 GiB（109 条 4K 并发、725 tok/s/GPU），以一半卡数持平 BF16 TP=4，与 vLLM 官方标注的 FP8 约 2× 显存节省与最高 1.6× 吞吐收益一致[[11]](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/)。第二，上表四档中，4-bit 权重量化（INT4 AWQ / GPTQ）是唯一能在单张 80 GB H100 上真正运行 70B 在线并发的方案，留出 30.96 GiB KV（24 条 BF16 或 49 条 FP8 4K 并发）且省去跨卡 AllReduce。第三，W4A16 需借助 Marlin 等混合精度内核在寄存器反量化回 16-bit 乘加[[7]](https://arxiv.org/abs/2408.11743)，在低并发内存受限区占优，而在 H100 高并发连续批与长 Prefill 算力区，可直调 1,979 TFLOPS 原生 FP8 Tensor Core 的 W8A8-FP8 更具综合优势——这与 Kurtic 等人（ACL 2025）横跨 A6000/A100/H100 的实测结论完全一致[[6]](https://arxiv.org/abs/2411.02355)。

![FP8 双卡持平 BF16 四卡并发，INT4 单卡可用但须控长尾](assets/15-quantization-drift-eval-gates/fig-03.svg)

### 1.2 数值编码边界与五类长尾退化机制

下表对照推理引擎主流格式的编码特性（E4M3 / E5M2 规范出自 Micikevicius 等人[[5]](https://arxiv.org/abs/2209.05433)与 vLLM 文档[[11]](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/)）：

| 数值格式 | 符号 / 指数 / 尾数 | 最大正规值 | 特殊值与关键边界 | 核心退化风险 |
|---|---|---|---|---|
| FP32 | 1 / 8 / 23 | $`\approx 3.40 \times 10^{38}`$ | IEEE 754（Inf / NaN） | 累加器与缩放基准，显存最贵 |
| BF16 | 1 / 8 / 7 | $`\approx 3.39 \times 10^{38}`$ | 与 FP32 同动态范围 | 7 bit 尾数，大小数相加易吞低位 |
| FP16 | 1 / 5 / 10 | 65,504 | 动态范围窄 | 激活越 65,504 即上溢 Inf/NaN |
| FP8 E4M3 | 1 / 4 / 3 | 448 | 无 Inf，仅 1 组尾数位型给 NaN（±NaN 共 2 编码） | 权重/KV 主力，超 ±448 即硬截断 |
| FP8 E5M2 | 1 / 5 / 2 | 57,344 | IEEE 754（含 Inf / NaN） | SM80 兼容 KV，仅 2 bit 尾数噪声粗 |
| INT8 / INT4 | 均匀整数网格 | ±127 / [-8, 7] | 依赖分组 scale 与 zero-point | 均匀刻度对极端离群值高度敏感 |

五类长尾退化机制由此展开：

1. **涌现激活离群值**：Dettmers 等人在 `LLM.int8()`（NeurIPS 2022）发现，参数过 6.7B 后约 0.1% 特征维会涌现幅值大数十倍的离群值[[1]](https://arxiv.org/abs/2208.07339)。均匀 INT8 缩放 $`s = \max(|X|)/127`$ 会把其余 99.9% 特征压进 $`[-2, 2]`$ 甚至归零。`LLM.int8()` 将离群列拆回 FP16 混合计算[[1]](https://arxiv.org/abs/2208.07339)；SmoothQuant（ICML 2023）以对角变换 $`Y = (X S^{-1})(S W)`$ 把尖刺平滑移向权重端，在 175B–530B 模型上兼顾 W8A8-INT8 精度与最高 1.56× 加速[[3]](https://arxiv.org/abs/2211.10438)。
2. **4-bit 校准偏倚**：GPTQ（ICLR 2023）以近似 Hessian 逆逐列补偿误差，将 OPT-175B 压至 4-bit 仅增 0.03 困惑度[[2]](https://arxiv.org/abs/2210.17323)；AWQ（MLSys 2024）依激活幅值保护约 1% 显著通道，避免过拟合校准集[[4]](https://arxiv.org/abs/2306.00978)。Kurtic 等人（ACL 2025）指出指令数据（OpenPlatypus）配 MSE 裁剪的 128 分组 GPTQ 在代码任务上优于默认 AWQ[[6]](https://arxiv.org/abs/2411.02355)；若校准集仅含英文闲聊，生产 SQL、代码与多语言 JSON 通道会集中失真。
3. **FP8 缩放粒度与未校准 `scale = 1.0`**：TensorRT-LLM 与 vLLM 支持 Per-Tensor、Rowwise、128×128 Block Scaling 与动态/静态激活配方[[11]](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/)[[13]](https://nvidia.github.io/TensorRT-LLM/features/quantization.html)。动态逐 Token 缩放跨规模近无损[[6]](https://arxiv.org/abs/2411.02355)，而静态缩放遇超极值输入会被截在 ±448。对 KV Cache，未加载 `llm-compressor` 校准尺度时 vLLM 默认令 `k_scale`/`v_scale` 为 `1.0`[[12]](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)，高幅值模型易在长窗静默饱和。
4. **Hopper FP8 长规约维累加失准**：2026 年 4 月 vLLM 联合 AWS 与 Red Hat AI 证实，Hopper FP8 Tensor Core 中间累加在规约维超约 100K Token 时丢精度（DeepSeek-V3 技术报告图 7(b) 亦有记载[[8]](https://arxiv.org/abs/2412.19437)），致 128K 大海捞针从 91% 跌至 13%，经 FlashAttention-3 两级累加冲刷至真 FP32 寄存器方恢复至 89%；短窗滑窗层可用 `--kv-cache-dtype-skip-layers` 保原精度[[12]](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)[[22]](https://vllm.ai/blog/2026-04-22-fp8-kvcache)。
5. **困惑度钝化与串联零容错**：困惑度把误差摊在数千普通虚词上，而代码、数学与嵌套 JSON 呈严格串联可靠性——250 字里错 1 个闭合引号即整条废止。

### 1.3 量化制品与启动日志核查命令

```bash
# 1. 核查 quantization_config：确认 lm_head / embed_tokens 未被误量化
python3 -c 'import json, pathlib; p = pathlib.Path("/models/Llama-3.1-70B-FP8/config.json"); print(json.dumps(json.loads(p.read_text()).get("quantization_config", {}), indent=2))'

# 2. 启动 vLLM FP8 权重 + FP8 KV（混合滑窗模型追加 --kv-cache-dtype-skip-layers sliding_window）
vllm serve /models/Llama-3.1-70B-FP8 \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8_e4m3 --max-model-len 32768 \
  --kv-cache-dtype-skip-layers sliding_window

# 3. 核对启动日志实际 KV 池是否与 calc/15.py 对齐（TP=2 FP8 约 447,728 tok）
grep -E "GPU KV cache size|scaling factor|quantization" /var/log/vllm/serve.log
```

## 第 2 章 · 非确定性复现与推理引擎升级漂移：为什么 `temperature=0` 仍会变脸

静态量化改变权重网格，而引擎升级、算子切换与在线连续合批改变的是同一份权重在运行时的算术求和顺序。离线单机用 `temperature=0` 重跑 10 次全对、一上生产却偶发损坏 JSON，正是这一层的典型症状。

### 2.1 浮点非结合律与批不变性缺失的因果链

IEEE 754 有限尾数浮点加法不满足结合律：$`(a + b) + c \neq a + (b + c)`$。运行 `python3 calc/15.py` 对理论和恒为 0 的 8 个 FP64 数值 `[1e-10, 1e-5, 1e-2, 1.0, -1e-10, -1e-5, -1e-2, -1.0]` 执行 10,000 次随机打乱求和，即使在 52 位显式尾数（53 位有效精度）的 FP64 下仍产生 258 种不同结果（其中 257 种非零，范围 $`[-2.220 \times 10^{-16}, +2.220 \times 10^{-16}]`$）；而在 7 位尾数的 BF16 与 3 位尾数的 FP8 E4M3 下，求和顺序变化足以改写末位有效数字。

但为何同一张 GPU 上发两次相同请求求和顺序会变？Thinking Machines Lab（Horace He 等，2025）推翻了常见的「`atomicAdd` 线程并发竞态假说」[[14]](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)：常规前向核函数并无异步原子加，单次固定形状执行高度确定；真正根因是批不变性缺失（Lack of Batch Invariance）。在线连续批（[AI-09](./09-inference-queueing-kv-memory.md)）把同时到达的请求动态拼批，批大小 $`B`$ 随外部流量起伏，导致三大含规约操作的核函数切换切分策略[[14]](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)：

1. **RMSNorm**：低并发时为填满 SM，优化核会把单行拆给多个核心分段求平方和再合并，改变行内规约树。
2. **GEMM（矩阵乘）**：小批下 cuBLAS / CUTLASS 自动切入 Split-K 或 Stream-K 沿内积规约维 $`K`$ 切块并行，不同 $`B`$ 落入不同段数，点积末位随 $`B`$ 漂移；Stream-K 甚至破坏同批内不同槽位的一致性。
3. **Attention**：Decode 与长上下文中按负载动态调整 Split-KV 分块数，若将当前步新 KV 与历史前缀/前序 Chunk 分开两段规约，命中 Prefix Cache 或改变 Chunk 尺寸都会改写注意力求和顺序。

当某步 Top-1 与 Top-2 的 Logit 差值小于规约顺序扰动时，`temperature=0` 仍会翻盘，并在自回归循环中滚雪球放大。Thinking Machines Lab 在 `Qwen/Qwen3-235B-A22B-Instruct-2507` 上以同一提示「Tell me about Richard Feynman」在 `temperature=0` 下生成 1,000 条 1,000 Token 回复，得到 80 种不同结果（最高频一种仅 78 次）：前 102 字全部一致，第 103 字首现分叉（992 条生成「Queens, New York」，8 条生成「New York City」），随后彻底发散[[14]](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)。

![负载改变批大小与规约顺序，零温度仍会在 103 字处分叉](assets/15-quantization-drift-eval-gates/fig-04.svg)

按 `calc/15.py` 的自回归分叉模型，设每步遇极近竞争触发翻转的概率为 $`p_{\text{flip}}`$，生成 $`L`$ 字后至少偏离一次的概率为 $`P_{\text{div}}(L) = 1 - (1 - p_{\text{flip}})^L`$：

| 单步翻转概率 $`p_{\text{flip}}`$ | $`L = 50`$ tok | $`L = 100`$ tok | $`L = 200`$ tok | $`L = 500`$ tok | $`L = 1{,}000`$ tok |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 4.9% | 9.5% | 18.1% | 39.4% | 63.2% |
| 0.005 | 22.2% | 39.4% | 63.3% | 91.8% | 99.3% |
| 0.010 | 39.5% | 63.4% | 86.6% | 99.3% | 100.0% |
| 0.020 | 63.6% | 86.7% | 98.2% | 100.0% | 100.0% |

单步 0.5% 翻转率在 500 字输出下即导致 91.8% 样本偏离复现（1,000 字达 99.3%）。因此线上不可用逐字精确比对做灰度门禁，而离线仅发 $`B=1`$ 单请求也永远复现不出仅在特定线上批大小下触发的编译器或核函数缺陷（如第 5.1 节 Anthropic XLA 近似 Top-K 误编译[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)）。

![单步 0.5% 翻转率在 500 字输出后致 91.8% 偏离复现](assets/15-quantization-drift-eval-gates/fig-05.svg)

### 2.2 引擎、CUDA 与算子库升级的四层漂移源

即使权重文件 SHA-256 逐字节不动，升级推理栈仍会在四层改写数值路径：

| 变更层 | 典型变动 | 官方确定性边界 | 线上常见漂移 |
|---|---|---|---|
| 数学库 | CUDA Toolkit / cuBLAS / cuDNN 升级 | cuBLAS 2.1.4 声明跨 Toolkit 版本不保逐位一致，多流共享 Handle 动态选 Workspace 亦破确定性[[16]](https://docs.nvidia.com/cuda/cublas/index.html) | 数学/代码长链边界翻转 |
| 框架与编译器 | PyTorch / `torch.compile` / XLA 升级 | PyTorch 文档声明跨版本、跨 commit、跨平台与 CPU/GPU 间不保复现[[15]](https://docs.pytorch.org/docs/2.15/notes/randomness.html) | 融合重排、精度自动升格失配（第 5.1 节） |
| 推理算子 | FA2→FA3、FlashInfer、Marlin、DeepGemm | vLLM 声明仅同硬件同版本加批不变模式可复现[[18]](https://docs.vllm.ai/en/stable/usage/reproducibility/) | 长窗累加漂移、尺度下溢、图捕获损坏（第 5.2–5.3 节） |
| GPU 微架构 | SM80 (A100/A800) ↔ SM90 (H100) ↔ SM100 (B200) | 原生精度支持（E5M2 vs E4M3 vs FP4）与累加器不同 | 同模型名在不同卡型池表现分化 |

### 2.3 批不变确定性模式的启用边界与性能代价

vLLM 提供 `VLLM_BATCH_INVARIANT=1` 开启批不变模式[[17]](https://docs.vllm.ai/en/stable/features/batch_invariance/)：RMSNorm 固定单核整行规约，GEMM 关闭动态 Split-K/Stream-K，Attention 在调用核前统一写入 KV 并固定 Split-KV 块，TP 启用固定序自定义 AllReduce（禁用 FlashInfer/AITER/QuickReduce 变序归约）[[14]](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)[[17]](https://docs.vllm.ai/en/stable/features/batch_invariance/)。Thinking Machines Lab 在 Qwen3-235B 上由此实现 1,000/1,000 逐位一致；性能基准方面，单卡 Qwen3-8B 处理 1,000 条 90–110 Token 请求时，默认 vLLM 耗 26 s，初版确定性模式耗 55 s（2.12×），优化批不变注意力核后压至 42 s（仍慢 61.5%）[[14]](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)。

受限于 38% 左右的吞吐代价以及硬件约束（NVIDIA 算力 8.0+ / AMD `gfx90a`、`gfx942`、`gfx950` / Intel XPU 配 `TRITON_ATTN`，TP AllReduce 需 16 字节对齐，且仅限同硬件同版本[[17]](https://docs.vllm.ai/en/stable/features/batch_invariance/)[[18]](https://docs.vllm.ai/en/stable/usage/reproducibility/)），生产采用分层策略：在线池保留默认高性能内核，离线 Golden Eval、故障复现沙箱与 On-Policy RL 采样（消除采样与训练间 KL 散度防止奖励崩塌[[14]](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)）则固化全栈确定性环境：

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # cuBLAS 多流确定性（CUDA >= 10.2，约增 24 MiB 显存）
export VLLM_BATCH_INVARIANT=1            # 启用批不变 RMSNorm/GEMM/Attention/AllReduce
# 离线批跑可补 VLLM_ENABLE_V1_MULTIPROCESSING=0；PyTorch 独立脚本补 torch.use_deterministic_algorithms(True)
vllm serve /models/Llama-3.1-70B-FP8 --tensor-parallel-size 2 --seed 42 --kv-cache-dtype fp8_e4m3
```

## 第 3 章 · 发布质量门禁的统计样本算术：二项检验、SPRT 与观察窗口

在线池运行在非确定性内核上，质量门禁本质是统计假设检验。以下算术由 `python3 calc/15.py` 复算，通用序贯理论见 [CTL-15](https://zyaochen.github.io/sre-control/15-canary-sequential-testing/)。

### 3.1 基线 0.5% → 1.5%：精确二项检验与双样本偏斜分流

设线上 JSON Schema 解析失败率稳态基线为 $`p_0 = 0.5\%`$，目标是在单侧显著性 $`\alpha = 0.05`$ 下以 80% 功效（$`\beta = 0.20`$）检出退化至 $`p_1 = 1.5\%`$（+1.0 个百分点）。

1. **已知基线单样本检验（离线黄金集 / 稳定大盘）**：正态近似公式为
   $$n_{\text{norm}} = \left\lceil \left( \frac{z_{1-\alpha}\sqrt{p_0(1-p_0)} + z_{1-\beta}\sqrt{p_1(1-p_1)}}{p_1 - p_0} \right)^2 \right\rceil$$
   得 $`n_{\text{norm}} = 477`$ 条。但因 $`n p_0 = 2.385 < 5`$，稀疏二项分布呈强右偏与离散跳跃；`calc/15.py` 精确求解 $`P(\text{Bin}(n, p_0) \ge c) \le 0.05`$ 且 $`P(\text{Bin}(n, p_1) \ge c) \ge 0.80`$，真实最小样本量为 604 条（临界错误数 $`c \ge 7`$，精确 $`\alpha = 3.41\%`$、功效 80.1%）——正态近似低估了 21.0%（精确解比正态近似多 26.6%）。若收紧为单侧 90% 功效（$`\alpha=0.05`$）、单侧 $`\alpha=0.01`$（80% 功效）或双侧 $`\alpha=0.05`$（80% 功效），正态近似分别为 739、710 与 579 条。
2. **线上双样本金丝雀对照（对冲昼夜流量难度波动）**：设金丝雀占比 $`f`$、对照与金丝雀样本比 $`k = (1 - f)/f`$、合并率 $`\bar{p} = (p_1 + k p_0)/(1 + k)`$，金丝雀侧与全站样本量为：
   $$n_{\text{canary}} = \left\lceil \frac{\left(z_{1-\alpha}\sqrt{\bar{p}(1-\bar{p})(1 + 1/k)} + z_{1-\beta}\sqrt{p_1(1-p_1) + p_0(1-p_0)/k}\right)^2}{(p_1 - p_0)^2} \right\rceil, \qquad N_{\text{total}} = \left\lceil \frac{n_{\text{canary}}}{f} \right\rceil$$

| 金丝雀占比 $`f`$ | 单侧金丝雀样本 $`n_{\text{canary}}`$ | 单侧全站总流量 $`N_{\text{total}}`$ | 双侧金丝雀样本 | 双侧全站总流量 | 工程取舍 |
|---:|---:|---:|---:|---:|---|
| 50% (1:1) | 1,224 | 2,448 | 1,553 | 3,106 | 总请求最少，半数用户直面风险 |
| 10% | 567 | 5,670 | 696 | 6,960 | 兼顾速度与风险，适合小版本升级 |
| 5% | 520 | 10,400 | 635 | 12,700 | 对照组方差极小，总流量过万 |
| 1% | 486 | 48,600 | 590 | 59,000 | 暴露最小，低 QPS 下拖至数小时 |

分流比从 50% 降至 5% 时，95% 对照组稀释了基线估计方差，使金丝雀侧样本从 1,224 减至 520，但全站总流量反而放大 4.25 倍至 10,400（1% 分流达 48,600）。

### 3.2 偷看陷阱与序贯检验（Wald SPRT 与 Beta-mSPRT）

值班时不断刷新看板做固定样本检验（Peeking）会摧毁假阳性控制。`calc/15.py` 对健康版本（$`p_0 = 0.5\%`$）跑 5,000 次蒙特卡洛仿真，在 604 条窗口内每隔 37 条做一次单侧 $`\alpha = 0.05`$ 的 $`z`$ 检验（共 16 次）：朴素偷看的实测误报率从 5.0% 膨胀至 30.5%，每 3 次正常上线就误杀近 1 次。

两类序贯检出器同时解决早停与误报控制：

- **Wald SPRT**：逐请求累加对数似然比 $`\Lambda_n = \Lambda_{n-1} + \Delta_i`$，出错记 $`\Delta_{\text{err}} = \ln(p_1/p_0) = +1.0986`$，正常记 $`\Delta_{\text{ok}} = \ln((1-p_1)/(1-p_0)) = -0.01010`$。越过上界 $`\ln A = \ln((1-\beta)/\alpha) = 2.773`$ 立刻回滚，跌破下界 $`\ln B = \ln(\beta/(1-\alpha)) = -1.558`$ 提前放行。由 Bernoulli KL 散度 $`D_{\text{KL}}(p_1 \| p_0) = 0.006530\text{ nats}`$ 算得理论期望检出样本 $`\mathbb{E}[N \mid H_1] = 292`$ 条（健康放行 $`\mathbb{E}[N \mid H_0] = 295`$ 条），比精确固定样本 604 条缩短 51.7%。5,000 次仿真验证（含离散越界）：实测误报 3.36%、功效 79.6%、实测均值 333 条。
- **Beta-mSPRT（始终有效推断）**：真实退化幅度 $`p_1`$ 事先未知时，Johari 等人的始终有效推断[[19]](https://arxiv.org/abs/1512.04922)以混合先验构造边缘似然比。`calc/15.py` 取 $`\text{Beta}(a=2, b=100)`$ 先验，第 $`n`$ 步累计 $`s`$ 次错误时计算：
  $$\ln \Lambda_n^{\text{mix}} = \ln B(a + s, b + n - s) - \ln B(a, b) - \left[s \ln p_0 + (n - s)\ln(1 - p_0)\right]$$
  只要 $`\ln \Lambda_n^{\text{mix}} \ge \ln(1/\alpha) = 2.996`$ 即报警，Ville 不等式保证任意停机时刻误报均不超过 5%。4,000 次仿真给出实测误报 2.27%、4,000 条内功效 100.0%、中位检出 451 条（均值 590 条，P90 1,295 条）。

不同退化幅度 $`p_1`$ 下的最小样本灵敏度（$`p_0 = 0.5\%`$，单侧 $`\alpha = 0.05`$，功效 80%）如下：

| 退化后错误率 $`p_1`$ | 已知基线正态近似 | 50% 双样本 (每臂) | 5% 金丝雀侧样本 (总流量) | Wald SPRT $`\mathbb{E}[N \mid H_1]`$ | Wald SPRT $`\mathbb{E}[N \mid H_0]`$ |
|---:|---:|---:|---:|---:|---:|
| 0.8% (+0.3pp) | 4,054 | 8,872 | 4,312 (86,240) | 2,494 | 2,050 |
| 1.0% (+0.5pp) | 1,597 | 3,681 | 1,711 (34,220) | 981 | 868 |
| 1.5% (+1.0pp) | 477 (精确 604) | 1,224 | 520 (10,400) | 292 | 295 |
| 2.0% (+1.5pp) | 244 | 678 | 270 (5,400) | 149 | 164 |
| 3.0% (+2.5pp) | 108 | 340 | 123 (2,460) | 66 | 83 |
| 5.0% (+4.5pp) | 45 | 163 | 53 (1,060) | 27 | 39 |
| 10.0% (+9.5pp) | 16 | 68 | 20 (400) | 10 | 16 |

![检出 0.5% 升至 1.5% 退化，SPRT 把样本从 604 压到 292](assets/15-quantization-drift-eval-gates/fig-06.svg)

可见 +0.3pp 这类微小退化即便用 SPRT 也要 2,494 条金丝雀样本（5% 分流近 5 万总流量），宜交离线大样本黄金集或全量影子比对；而 +1.0pp 及以上的线上事故级退化，SPRT 可把样本压在 292 条直至 10 条。

### 3.3 换算成墙钟窗口：全量影子流量解救低 QPS 大模型

将样本量除以服务到达率 $`\lambda`$，拦截 0.5% → 1.5% 退化所需观察时间（分钟）如下：

| 服务总 QPS | 1% 金丝雀固定 | 5% 金丝雀固定 | 10% 金丝雀固定 | 5% 金丝雀 + SPRT | 100% 影子 + 精确固定 (604) | 100% 影子 + SPRT (292) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 req/s（重推理/Agent） | 405.0 min (6.75 h) | 86.7 min | 47.2 min | 48.67 min | 5.03 min | 2.43 min |
| 10 req/s（企业级 70B） | 81.0 min | 17.3 min | 9.4 min | 9.73 min | 1.01 min | 0.49 min |
| 50 req/s（中型对话） | 16.2 min | 3.5 min | 1.9 min | 1.95 min | 0.20 min | 0.10 min |
| 200 req/s（大型 API） | 4.0 min | 0.9 min | 0.5 min | 0.49 min | 0.05 min | 0.02 min |

高价值 70B/405B 端点常落在 2–10 req/s：1% 金丝雀要等 81.0 至 405.0 分钟，5% 金丝雀配 SPRT 亦需 5,840 条总请求（10 req/s 下 9.73 分钟）；而网关开启 100% 异步影子镜像叠加 SPRT，仅需 0.49 至 2.43 分钟即可完成同等统计功效拦截，且零真实用户暴露。

![全量影子加 SPRT 把 10 QPS 检出窗口从 81 分钟压到 0.49 分钟](assets/15-quantization-drift-eval-gates/fig-07.svg)

## 第 4 章 · 线上质量门禁体系：黄金集、影子流量、在线哨兵与快速回滚

统计标尺落地为防护，需把离线黄金集、异步影子、零模型成本在线哨兵与温备回滚串成控制环。

### 4.1 离线黄金集门禁（Golden Eval）

每次量化配方变更、引擎或 CUDA/cuBLAS 镜像升级，在进入生产流量前先于 `VLLM_BATCH_INVARIANT=1` 环境下过两级离线门禁（可用 EleutherAI `lm-evaluation-harness`[[20]](https://github.com/EleutherAI/lm-evaluation-harness) 与业务脚本编排）：

1. **Eager 与 CUDA Graph 双模式对账（5–10 分钟）**：64 条探针提示在 `--enforce-eager` 与生产默认 CUDA Graph 下比对首字 Top-1 一致率（≥ 99%）与 Logit KL 散度（< 0.01），离线拦截 vLLM #50881 这类图捕获污染[[24]](https://github.com/vllm-project/vllm/issues/50881)及 PR #34577 这类反量化尺度下溢[[23]](https://github.com/vllm-project/vllm/pull/34577)。
2. **四维长尾任务与满窗口回归（20–45 分钟）**：对照「同模型 BF16 基线 + 当前生产镜像」，覆盖多步数学（GSM8K/MATH）、代码单测（HumanEval+/MBPP）、至少 604 条严格 JSON Schema 工具调用，以及覆盖 32K/64K 至线上 `max_model_len`（如 128K）的大海捞针，专治 Hopper FP8 FA3 在 100K 规约维暴露的累加漂移[[22]](https://vllm.ai/blog/2026-04-22-fp8-kvcache)。FP8 配方相对 BF16 数学/代码跌幅超 1.0pp、JSON 失败率升超 0.3pp 或满窗口捞针跌超 3.0pp 即阻断晋级。

### 4.2 异步影子流量（Shadowing）与配对差分

离线集难穷举线上脏输入与真实混合批大小。网关层（协同 [AI-14](./14-model-gateway-routing-fallback.md)）将实时请求异步镜像至独立候选池，响应仅入评分旁路、不回用户：主池与候选池处理完全相同提示词（Matched Pairs），配对 McNemar 检验与长度差可剔除流量难度方差。写操作工具调用仅镜像推理步、不执行外部副作用（[AI-18](./18-agent-runtime-reliability.md)），影子池配独立超时防反压；低 QPS（≤ 10 req/s）100% 镜像 3–5 分钟，高 QPS（≥ 200 req/s）按 10%–25% 采样 5–10 分钟。

### 4.3 四类零模型成本在线哨兵与漂移检测延迟

进入 5% 金丝雀与全量运行期后，网关响应旁路以纯 CPU（< 1 ms/请求）运行四类确定性在线哨兵，字段对齐 [OBS-19](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/) GenAI 约定：

1. **JSON / 工具协议解析哨兵**：对声明结构化输出或 `tools` 的请求执行语法解析与字段类型校验，喂入 SPRT / Beta-mSPRT。
2. **N-gram 重复死循环哨兵**：检测输出尾部连续 4 次以上相同 8-gram 或末尾 512 字节 `zlib` 压缩比跌破 0.25，极速捕获量化下溢与采样复读。
3. **非预期字符集与语种哨兵**：比对输入与输出的 Unicode Script 分布及 `U+FFFD` 替换符比例，专防纯英文/中文任务混入泰文或乱码（Anthropic 2025 年 9 月复盘后即增设同类检测[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)）。
4. **输出长度高斯 CUSUM 哨兵**：监测响应长度、空回复率、异常截断（`finish_reason="length"`）与模板拒答率。单侧 CUSUM 递推 $`S_t = \max(0, S_{t-1} + (L_t - \mu_0)/\sigma_0 - k)`$（对称维护负向统计量捕获提前吐 EOS）。在 `calc/15.py` 中，设稳态 $`\mu_0 = 320, \sigma_0 = 180`$ Token、$`k = 0.25, h = 16.0`$：无故障平均误报间隔 `ARL0 = 40,390` 请求（10 req/s 下超 1.1 小时无误报），均值右移 +0.4σ（+72 Token 至 392）时平均仅需 `ARL1 = 93` 请求报警。

200 req/s 线上服务（5% 金丝雀 = 10 req/s，100% 影子 = 200 req/s）下四类哨兵的检测延迟对账如下：

| 在线质量哨兵 | 健康基线 | 退化目标 | 统计检出器 | 平均检出样本 $`N_{\text{det}}`$ | 5% 金丝雀 TTD | 100% 影子 TTD |
|---|---|---|---|---:|---:|---:|
| JSON/Schema 解析失败率 | 0.50% | 1.50% | Wald SPRT | 292 | 29.2 s | 1.46 s |
| 8-gram 重复死循环率 | 0.10% | 1.00% | Wald SPRT | 136 | 13.6 s | 0.68 s |
| 非预期字符/语种异常率 | 0.02% | 0.50% | Wald SPRT | 169 | 16.9 s | 0.84 s |
| 输出长度均值漂移 (+0.4σ) | 320±180 tok | 392±180 tok | CUSUM ($`k=0.25, h=16`$) | 93 | 9.3 s | 0.47 s |

### 4.4 自动破粘、温备回滚与 HTTP 200 爆炸半径

金丝雀池须配两项止损兜底：一是自动破粘，同一会话触发格式校验失败或 30 s 内重生成即清粘性切回主池，避免前缀亲和把单一受害用户反复锁死在坏池（[AI-11](./11-kv-cache-prefix-routing.md)、[AI-14](./14-model-gateway-routing-fallback.md)）；二是保留旧镜像温备池至全量稳定 24 小时后才缩容，避开 70B 权重冷启动耗时（[AI-12](./12-model-weight-distribution-scaling.md)），确保告警至回滚生效 TTR ≤ 120 s。

在 200 req/s 服务遭遇 +1.0%（0.5% → 1.5%）静默坏响应退化时，`calc/15.py` 算出的四套治理架构爆炸半径如下：

| 发布治理架构 | 暴露流量比 | 检出时间 TTD | 回滚时间 TTR | 暴露总请求数 | 额外损坏 HTTP 200 响应 | 相对无哨兵压降 |
|---|---:|---:|---:|---:|---:|---:|
| 无质量哨兵（全量上线 + 人工工单） | 100% | 21,600.0 s (6 h) | 1,800 s (30 m) | 4,680,000 | 46,800 条 | 1×（基线） |
| 离线定时抽检（全量上线 + 1 小时批跑） | 100% | 3,600.0 s (1 h) | 300 s (5 m) | 780,000 | 7,800 条 | 6× |
| 5% 金丝雀 + 在线 SPRT 哨兵 + 自动回滚 | 5% | 29.2 s | 120 s | 1,492 | 15 条 | 3,120× |
| Golden Eval + 100% 影子流量前置拦截 | 0% | 1.5 s | 0 s | 0 | 0 条 | 完全拦截 |

![四阶段门禁把静默坏响应从 46,800 条压至 15 条以内](assets/15-quantization-drift-eval-gates/fig-08.svg)

至于不触发规则的软语义滑坡，可在旁路按 1%–2% 抽样送锁定版 LLM-as-a-Judge 跟踪小时至周级慢漂移。

## 第 5 章 · 典型故障与公开事故：编译器失配、硬件累加漂移与内核静默损坏

2025 至 2026 年的多起公开事故与开源社区缺陷均呈现同一危险模式：进程不崩、HTTP 200 全绿，唯有在特定批大小、超长上下文或图捕获路径上输出损坏（图 9）。注：Cloudflare / SGLang 分离拒绝路径见 [AI-09 · 5.1](./09-inference-queueing-kv-memory.md)，SGLang FP8 KV Prefix Cache 漏传尺度（PR #24198）见 [AI-11 · 5.2](./11-kv-cache-prefix-routing.md)，Anthropic 2025-09-17 中的「1M 上下文误路由」见 [AI-14 · 5.2](./14-model-gateway-routing-fallback.md)；本章聚焦四类完全不同的数值精度与编译内核机制。

![四起精度故障皆返回 HTTP 200，根因横跨编译器、累加与图捕获](assets/15-quantization-drift-eval-gates/fig-09.svg)

### 5.1 【公开事故】Anthropic 2025 年 8–9 月 TPU 采样与编译精度退化：XLA 近似 Top-K 误编译与字符损坏

2025 年 9 月 17 日，Anthropic 发表复盘《A postmortem of three recent issues》[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。除 [AI-14 · 5.2](./14-model-gateway-routing-fallback.md) 的 1M 池误路由外，同期两起缺陷暴露了编译器与采样精度失配风险：

1. **TPU 性能优化致字符损坏**：2025 年 8 月 25 日，Claude API TPU 配置变更偶发给无关 Token 赋高概率，令英文回复混入泰文「สวัสดี」、中文或代码语法错；8 月 25–28 日影响 Opus 4.1/4，8 月 25 日至 9 月 2 日影响 Sonnet 4（第三方平台未受影响）。9 月 2 日回滚并补建非预期字符检测[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。
2. **XLA:TPU 精度失配与近似 Top-K 误编译**：2024 年 12 月团队曾针对 TPU 在 `temperature=0` 偶发丢最高概率词上线临时补丁；后查明模型用 BF16 算概率而 TPU 向量核原生 FP32，默认 `xla_allow_excess_precision=true` 静默升格部分算子至 FP32，令相邻算子在最高概率词上分歧并将最高概率词滤出[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。2025 年 8 月 26 日采样重写移除该旧补丁，反而暴露被其掩盖的 XLA:TPU 近似 Top-K（approximate top-k）潜伏缺陷——仅在特定批大小与配置下返回错排[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。缺陷确认波及 Haiku 3.5（9 月 4 日回滚）并可能影响 Opus 3（9 月 12 日回滚）与 Sonnet 4（审慎回滚），最终改为增强精度的精确 Top-K 并联手 XLA 修复编译器[[21]](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)。

### 5.2 【厂商公告】vLLM Hopper FlashAttention-3 128K FP8 KV 精度跌落（2026 年 4 月）：长规约维硬件累加漂移

2026 年 4 月 22 日，AWS 与 Red Hat AI 的 vLLM 贡献者发布《The State of FP8 KV-Cache and Attention Quantization in vLLM》[[22]](https://vllm.ai/blog/2026-04-22-fp8-kvcache)。在 Hopper（H100）压测 `--kv-cache-dtype fp8`（E4M3，QK 与 ScoreV 全程 FP8）时，128K 大海捞针准确率从 BF16 的 91% 坠至 13% 且零报错[[22]](https://vllm.ai/blog/2026-04-22-fp8-kvcache)。根因是 Hopper FP8 Tensor Core 中间累加器有效精度不足（DeepSeek-V3 技术报告图 7(b) 亦有记载[[8]](https://arxiv.org/abs/2412.19437)），上下文规约维过约 100K 后误差累积致检索失效。

团队在 FlashAttention-3 实现两级累加（定期冲刷至真 FP32 寄存器，`flash-attention#104`），将 128K 捞针恢复至 89%（`head_dim=256` 预填充因寄存器压力略慢于 BF16，B200 无需该补丁）[[22]](https://vllm.ai/blog/2026-04-22-fp8-kvcache)。修复后 H100 跑 Llama 3.1 8B 的 Decode KV 开销降至 BF16 的 54%，高负载输出吞吐升 14.9%（450.3 → 517.5 tok/s）、中位 ITL 降 14.8%（15.18 → 12.93 ms）；对含滑窗的 `gpt-oss-20b`（全层 FP8 斜率仍占 BF16 96%、盈亏点超 700K），经 `--kv-cache-dtype-skip-layers` 跳过滑窗层后吞吐较 BF16 升 4.8%[[22]](https://vllm.ai/blog/2026-04-22-fp8-kvcache)。离线门禁测试长度须直抵线上 `max_model_len`。

### 5.3 【公开事件·审计报告】开源推理引擎量化核函数三联静默损坏（vLLM PR #34577、Issue #50881 与 TensorRT-LLM Issue #652）

1. **Marlin BF16 反量化尺度下溢归零（vLLM PR #34577，2026-02 提交、2026-03 合并）**：Marlin NVFP4 核将 FP8 尺度乘 $`2^7`$ 转为 S0E5M3 并假定非零尺度 MSB 为 1；`global_scale=1` 等小尺度打破该假定，在 `--dtype bfloat16` 下 `dequant_fp8_scales` 指数扩展误译为约 $`2^{-112}`$，致权重下溢归零吐出乱码（FP16 无影响）[[23]](https://github.com/vllm-project/vllm/pull/34577)。修复在 Python 加载端以 2 的幂预缩放并在 `global_scale` 做倒数补偿[[23]](https://github.com/vllm-project/vllm/pull/34577)。
2. **SM80 上 FP8 KV 在 Eager 正常而 CUDA Graph 乱码（vLLM Issue #50881，2026-08）**：8×A800（SM80）跑 `MiniMax-M3-AWQ-INT4` 配 `--kv-cache-dtype fp8_e5m2` 与 1M 窗口时输出垃圾[[24]](https://github.com/vllm-project/vllm/issues/50881)。实测 E5M2 读写误差仅 4.5%；加 `--enforce-eager` 立刻连贯（5.2 tok/s），任意 CUDA Graph 即变垃圾[[24]](https://github.com/vllm-project/vllm/issues/50881)。根因是 FP8 路径落入纯 Python `MiniMaxM3SparseAttention._insert_kv` 动态分配与索引散射，图捕获损坏索引 K 缓存；在社区分支补 `@eager_break_during_capture`（并配合 `reshape_and_cache_flash` 与放开 SM80 守卫）后，可容纳 1,048,576 Token 窗口、840K 提示干净预填充并在约 100K 深度恢复正常捞针（该 Issue 后于 2026-12 因不活跃自动关闭）[[24]](https://github.com/vllm-project/vllm/issues/50881)。
3. **量化工具链默认参数差异致精度倒挂（NVIDIA TensorRT-LLM Issue #652）**：用户反馈早期 AMMO 量化 AWQ 掉点大于原版 `llm-awq`；维护者证实三处默认差异：早期误量化 `lm_head`（后禁用）、改用对称量化替代非对称、跳过裁剪[[25]](https://github.com/NVIDIA/TensorRT-LLM/issues/652)。上线门禁须认具体制品哈希与实测分数，不凭算法名免检。

### 5.4 【示意】70B 模型升级 FP8 KV 引发长尾 JSON 退化：四套门禁爆炸半径推演

以下为按机制构造的示意场景，数字为算例（`calc/15.py` 第 4 节）。200 req/s 网关以 BF16 TP=4 运行 Llama 3.1 70B，稳态 JSON 失败率 0.50%。升级至 FP8 权重 + FP8 KV（TP=2，4K 并发 109 条、725 tok/s/GPU）后短提示性能全优，但线上长工具定义触发部分层未校准截断，失败率升至 1.50%（+1.00pp）且全返 HTTP 200：

1. **无质量哨兵全量**：监控全绿，6 h 后工单爆发、排查回滚 30 min，4,680,000 条暴露，额外放出 46,800 条损坏 HTTP 200。
2. **全量 + 1 h 批检**：T+60 min 报警、5 min 回滚，780,000 条暴露，额外放出 7,800 条坏响应。
3. **5% 金丝雀 + SPRT + 120 s 回滚**：10 req/s 下 SPRT 29.2 s（292 条）击穿 $`\ln A = 2.773`$，破粘切回温备旧池，暴露 1,492 条、坏响应 15 条（降 3,120 倍）。
4. **Golden Eval + 100% 影子门禁**：200 req/s 全量影子仅 1.5 s（292 条）阻断发布，真实暴露 0 条、坏响应 0 条。

## 第 6 章 · Runbook：量化上线、引擎升级与质量漂移排障清单

以下 12 条检查项用于量化准入、引擎/CUDA 升级与 HTTP 200 质量投诉；显存与样本用 `python3 calc/15.py` 复算。

- [ ] **1. 核验 `lm_head` 保精度与净余 KV**：查 `config.json` / `hf_quant_config.json` 确认 `ignore` 含 `lm_head` 与 `embed_tokens`，以 `python3 calc/15.py` 对照启动日志 `GPU KV cache size`。净 KV 低于 `2 * max_model_len`（如 70B FP8 单卡仅余 0.32 GiB）则阻断部署并升档 TP 或改 W4A16。
- [ ] **2. 执行 `--enforce-eager` 与 CUDA Graph 对账**：64 条探针在 `VLLM_BATCH_INVARIANT=1` 下双模式推理比对。Top-1 一致率低于 99% 或图模式乱码（第 5.3 节 #50881）即拦截镜像。
- [ ] **3. 离线 Golden Eval 覆盖四维任务与满窗口捞针**：在 `VLLM_BATCH_INVARIANT=1` 下跑数学（GSM8K/MATH）、代码（HumanEval+/MBPP）、至少 604 条 JSON Schema 及至 `max_model_len`（128K）大海捞针。FP8 相对 BF16 数学/代码跌超 1.0pp、JSON 升超 0.3pp 或满窗捞针跌超 3.0pp 即阻断。
- [ ] **4. 审计 Hopper FP8 KV 校准、两级累加与滑窗跳过**：H100/H200 开启 `--kv-cache-dtype fp8` 前确认 FA3 已含两级累加修复、日志无 `Using KV cache scaling factor 1.0 for fp8_e4m3` 等未校准告警；混合滑窗模型配 `--kv-cache-dtype-skip-layers sliding_window`。
- [ ] **5. 按四元组隔离路由池**：确认 SM80（A100/A800）、SM90（H100/H200）与 SM100（B200）按「模型 × 精度 × 引擎版本 × GPU 架构」分池，异构卡逐架构过门禁。
- [ ] **6. 金丝雀之前跑满 100% 异步影子样本**：网关开启异步影子镜像（写工具调用禁执行副作用），按 `python3 calc/15.py` 跑满 292–604 条配对样本（2 req/s 仅 2.43–5.03 min）方放行真实金丝雀。
- [ ] **7. 用 Wald SPRT / Beta-mSPRT 替代重复偷看**：关闭固定窗口周期性 $`z`$ 检验（16 次偷看误报 30.5%），发布控制器统一切至 Wald SPRT（$`\ln A = 2.773, \ln B = -1.558`$）或 Beta-mSPRT（$`\ln(1/\alpha) = 2.996`$）。
- [ ] **8. 校验四类零模型成本在线哨兵**：核查网关旁路指标与告警——JSON 解析失败率（0.50% → 1.50% SPRT）、8-gram 连续 4 次重复率（0.10% → 1.00%）、非预期 Unicode Script / `U+FFFD` 率（0.02% → 0.50%）、输出长度 CUSUM（$`k=0.25, h=16.0`$，$`\text{ARL}_0 > 40{,}000`$）。
- [ ] **9. 校验破粘与 120 s 温备回滚**：金丝雀格式失败或 30 s 内重生成自动破粘回主池；全量稳定 24 小时前保留旧镜像温备池，演练 TTR ≤ 120 s。
- [ ] **10. HTTP 200 乱码投诉 5 分钟二分定位**：按 `model_version`、`engine_image`、`gpu_arch` 与 `quant_recipe` 定位异常池并摘流；抽 3 条样本在 `VLLM_BATCH_INVARIANT=1` 沙箱复现，再切 `--enforce-eager` 二分权重/量化与图/算子故障。
- [ ] **11. 固化非确定性复现环境**：排查 `temperature=0` 分叉先核跨版本、跨卡型与动态批；复现沙箱锁定镜像哈希与同型 GPU，设 `VLLM_BATCH_INVARIANT=1` 与 `CUBLAS_WORKSPACE_CONFIG=:4096:8`（离线补 `VLLM_ENABLE_V1_MULTIPROCESSING=0`）。
- [ ] **12. 基础镜像与采样改动视同模型变更**：将 PyTorch、CUDA、cuBLAS、FlashAttention/FlashInfer、DeepGemm、XLA 标志及 Top-K/Top-P 采样升级全数纳入 Golden Eval + 影子 + 金丝雀门禁，不因「未改权重」豁免。

## 延伸阅读

- 📎 [AI-06｜大规模训练运维｜掉队节点、降频与静默数据损坏：木桶效应放大、SDC 检出与在线巡检](./06-stragglers-silent-corruption.md)：训练侧 SDC 检出与本篇推理侧数值漂移互为对照。
- 📎 [AI-09｜在线推理集群｜推理服务的排队论与显存动力学：Continuous Batching、抢占抖动与重尾输出尾延迟](./09-inference-queueing-kv-memory.md)：70B 权重与 KV 容量口径及 FP8 KV 扩容对抢占拐点的影响。
- 📎 [AI-11｜在线推理集群｜KV Cache 分级复用与 Prefix-Aware 路由：RadixAttention、多级卸载与热键倾斜](./11-kv-cache-prefix-routing.md)：复盘 SGLang PR #24198（FP8 KV 混合前缀路径漏传 scale 乱码）。
- 📎 [AI-14｜模型网关与治理｜多模型网关、动态路由与降级护栏：多供应商容灾、上下文溢写与重试风暴防线](./14-model-gateway-routing-fallback.md)：复盘 Anthropic 2025-09-17 中的 1M 池误路由与粘性会话放大。
- 📎 [AI-16｜模型网关与治理｜语义缓存、结构化输出与长上下文护栏：命中率与误召回权衡、文法约束开销与 OOM 拦截](./16-semantic-cache-structured-output.md)：结构化输出文法约束解码开销与长上下文防护。
- 📎 [CTL-15｜变更控制｜金丝雀的统计判定：样本量与功效、SPRT 与 mSPRT 序贯检验、多重比较与偷看问题](https://zyaochen.github.io/sre-control/15-canary-sequential-testing/)：通用金丝雀统计推断与序贯检验理论。
- 📎 [OBS-19｜AI 遥测与成本｜大模型推理与 Agent 链路可观测：流式 TTFT/TPOT 口径、KV Cache 命中遥测、GenAI 语义约定与长链路成本归因](https://zyaochen.github.io/sre-observability/19-llm-inference-agent-tracing/)：OpenTelemetry GenAI 遥测与质量哨兵字段埋点。
- 📎 [SEC-19｜AI 安全与韧性｜模型供应链与权重防泄漏：Pickle 反序列化远程执行、safetensors 校验、训练网隔离与权重加密加载](https://zyaochen.github.io/sre-security/19-model-supply-weight-security/)：量化权重哈希签名与供应链防篡改。

## 参考文献

[1] Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. NeurIPS 2022, arXiv:2208.07339 (2022) [https://arxiv.org/abs/2208.07339](https://arxiv.org/abs/2208.07339)

[2] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. ICLR 2023, arXiv:2210.17323 (2023) [https://arxiv.org/abs/2210.17323](https://arxiv.org/abs/2210.17323)

[3] Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, Song Han. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. ICML 2023, arXiv:2211.10438 (2023) [https://arxiv.org/abs/2211.10438](https://arxiv.org/abs/2211.10438)

[4] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, Song Han. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. MLSys 2024, arXiv:2306.00978 (2024) [https://arxiv.org/abs/2306.00978](https://arxiv.org/abs/2306.00978)

[5] Paulius Micikevicius, Dusan Stosic, Neil Burgess, Marius Cornea, Pradeep Dubey, Richard Grisenthwaite, Sangwon Ha, Alexander Heinecke, Patrick Judd, John Kamalu, Naveen Mellempudi, Stuart Oberman, Mohammad Shoeybi, Michael Siu, Hao Wu. FP8 Formats for Deep Learning. arXiv:2209.05433 (2022) [https://arxiv.org/abs/2209.05433](https://arxiv.org/abs/2209.05433)

[6] Eldar Kurtic, Alexandre Marques, Shubhra Pandit, Mark Kurtz, Dan Alistarh. "Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization. ACL 2025, arXiv:2411.02355 (2025) [https://arxiv.org/abs/2411.02355](https://arxiv.org/abs/2411.02355)

[7] Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, Dan Alistarh. MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models. arXiv:2408.11743 (2024) [https://arxiv.org/abs/2408.11743](https://arxiv.org/abs/2408.11743)

[8] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv:2412.19437 (2024) [https://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

[9] Meta Llama Team. The Llama 3 Herd of Models. arXiv:2407.21783 (2024) [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[10] NVIDIA. NVIDIA H100 Tensor Core GPU Specifications (online documentation) [https://www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[11] vLLM Authors. FP8 W8A8 — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/)

[12] vLLM Authors. Quantized KV Cache — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)

[13] NVIDIA. Quantization — TensorRT LLM Documentation (2026) [https://nvidia.github.io/TensorRT-LLM/features/quantization.html](https://nvidia.github.io/TensorRT-LLM/features/quantization.html)

[14] Horace He, Thinking Machines Lab. Defeating Nondeterminism in LLM Inference. Thinking Machines Lab: Connectionism (2025) [https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

[15] PyTorch Authors. Reproducibility — PyTorch 2.15 Documentation (2026) [https://docs.pytorch.org/docs/2.15/notes/randomness.html](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

[16] NVIDIA. cuBLAS Documentation: Section 2.1.4 Results Reproducibility (2026) [https://docs.nvidia.com/cuda/cublas/index.html](https://docs.nvidia.com/cuda/cublas/index.html)

[17] vLLM Authors. Batch Invariance — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/features/batch_invariance/](https://docs.vllm.ai/en/stable/features/batch_invariance/)

[18] vLLM Authors. Reproducibility — vLLM Stable Documentation (2026) [https://docs.vllm.ai/en/stable/usage/reproducibility/](https://docs.vllm.ai/en/stable/usage/reproducibility/)

[19] Ramesh Johari, Pete Koomen, Leonid Pekelis, David Walsh. Always Valid Inference: Continuous Monitoring of A/B Tests. Operations Research 70(3) (2022); 预印本（R. Johari, L. Pekelis, D. J. Walsh, Always Valid Inference: Bringing Sequential Analysis to A/B Testing）见 arXiv:1512.04922 [https://arxiv.org/abs/1512.04922](https://arxiv.org/abs/1512.04922)

[20] EleutherAI. lm-evaluation-harness: A Framework for Few-Shot Evaluation of Language Models. GitHub (2026) [https://github.com/EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

[21] Anthropic. A postmortem of three recent issues. Anthropic Research (2025) [https://www.anthropic.com/research/a-postmortem-of-three-recent-issues](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)

[22] Jonas Kübler, Eldar Kurtić, Lucas Wilkinson, Matthew Bonanni, Michael Goin, Alexandre Marques, Kailash Budhathoki. The State of FP8 KV-Cache and Attention Quantization in vLLM. vLLM Blog (2026) [https://vllm.ai/blog/2026-04-22-fp8-kvcache](https://vllm.ai/blog/2026-04-22-fp8-kvcache)

[23] vLLM Contributors. PR #34577: [Bugfix] Rescale NVFP4 weight scales to fix BF16 dequant underflow. GitHub (2026) [https://github.com/vllm-project/vllm/pull/34577](https://github.com/vllm-project/vllm/pull/34577)

[24] vLLM Contributors. Issue #50881: [Bug]: MiniMax-M3 fp8 KV cache on SM80 (A100/A800): coherent with --enforce-eager, garbage under CUDA graphs. GitHub (2026) [https://github.com/vllm-project/vllm/issues/50881](https://github.com/vllm-project/vllm/issues/50881)

[25] NVIDIA TensorRT-LLM Contributors. Issue #652: AWQ performs worse than llm-awq. GitHub (2023) [https://github.com/NVIDIA/TensorRT-LLM/issues/652](https://github.com/NVIDIA/TensorRT-LLM/issues/652)

---

上一篇：[AI-14｜模型网关与治理｜多模型网关、动态路由与降级护栏：多供应商容灾、上下文溢写与重试风暴防线](./14-model-gateway-routing-fallback.md) · [目录](./README.md) · 下一篇：[AI-16｜模型网关与治理｜语义缓存、结构化输出与长上下文护栏：命中率与误召回权衡、文法约束开销与 OOM 拦截](./16-semantic-cache-structured-output.md)
