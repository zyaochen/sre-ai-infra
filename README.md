# SRE-AI Infra

AI 基础设施 SRE 专著：面向 GPU 算力池化、万卡训练平台（含 RL 在线 Rollout）、LLM 在线推理集群（含投机解码与 MoE EP）、模型网关、Agent 工作负载与推理训练统一运维治理的机制拆解、可复算算术、公开案例与值班 Runbook。全书 29 篇（27 篇正文 AI-01–20、AI-23–29 + 2 篇索引卷 AI-21–22，外加总览 AI-00），约 116 万字符、261 张配图、348 项 Runbook 检查。

正文在 [`book/`](book/README.md)，从总览 AI-00 读起。在线阅读：<https://zyaochen.github.io/sre-ai-infra/>，推送到 `main` 后自动发布；本地预览：`pip install -r docs-site/requirements.txt && mkdocs serve`。

交互游乐场：<https://zyaochen.github.io/sre-ai-infra/playground/>，纯浏览器绘制的手绘风格交互演示，把 Gang 调度死锁与串行、KV Cache 显存碎片、prefill/decode 拆分、Checkpoint ETTR 有效训练时间、Daly 最优间隔、Speculative 解码速度提升、GPU 单位经济、MoE 专家并行路由倾斜与 RL 在线 Rollout 气泡（AI-28/29）等八个 AI 基础设施问题做成可拖参数、可回放的实验，另有时间剧场当全书结构总览；附通关徽章与单幅图导出。入口与电子书一致：免装依赖、深浅色初始化、分享链接直达具体实验。

## SRE 系列十二书

本书是十二卷 SRE 工程电子书系列的 AI 基础设施卷，各卷分工如下：

- [SRE-RunBook](https://zyaochen.github.io/sre-runbook/)（可靠性目标、度量、事故、变更、大规模组织演进与 Agent 完整链路）
- [SRE-Network](https://zyaochen.github.io/sre-network/)（协议栈、Clos 机房、骨干多活、云原生 eBPF 与万卡 RDMA 网络）
- [SRE-System](https://zyaochen.github.io/sre-system/)（Linux 内核、NUMA/KVM 虚拟化、容器运行时、K8s 混部与 AI 节点系统）
- [SRE-Data](https://zyaochen.github.io/sre-data/)（B+Tree/LSM 引擎、Raft/无主复制与一致性谱系、数据库多活、缓存/流存储/派生数据与 AI 数据基础设施）
- [SRE-Security](https://zyaochen.github.io/sre-security/)（PKI/mTLS 证书防雪崩、零信任与 KMS/Vault、内核 eBPF 安全、供应链与 GPU 机密计算）
- [SRE-Observability](https://zyaochen.github.io/sre-observability/)（直方图与 OTel 采集背压、TSDB 高基数治理、列式日志/尾部采样、持续剖析与 FinOps）
- [SRE-Control](https://zyaochen.github.io/sre-control/)（限流、弃载、重试、熔断、自动扩缩、配置推送、渐进发布、功率封顶与全局切流的运行时控制）
- [SRE-Facility](https://zyaochen.github.io/sre-facility/)（供电链、UPS 与柴发、制冷与热余量、物理故障域、硬件故障率与维修完整链路）
- **[SRE-AI Infra](https://zyaochen.github.io/sre-ai-infra/)**（本仓：GPU 算力池化、万卡训练容错与检查点、在线推理显存与投机解码、模型网关与 Agent 运维治理）
- [SRE-Runtime](https://zyaochen.github.io/sre-runtime/)（JVM/Go/Python/Node.js 内存与 GC、进程内并发舱壁、客户端 SDK、消息幂等与在线真实取证）
- [SRE-Platform](https://zyaochen.github.io/sre-platform/)（IaC 状态与漂移、CI/CD 自依赖、GitOps 多集群、压测 FinOps、混沌工程与区域级冷启动）
- [SRE-Edge](https://zyaochen.github.io/sre-edge/)（全球 Anycast/DNS/多 CDN 调度、多级缓存护源、边缘计算与抗 DDoS、移动端弱网/离线韧性与 95 计费 FinOps）

延伸编外体系（4 卷独立手绘插画专著，不写值班 Runbook，与十二卷正传互补互链）：

- [分布式算法演进录](https://zyaochen.github.io/distributed-algorithms/)：1978–2026 分布式共识、复制、事务与形式化验证算法的理论推演、企业魔改与仿真
- [世界级生产事故解剖录](https://zyaochen.github.io/outage-anatomy/)：22 起跨层公开生产大停机的逐分钟全栈解剖、级联分类学与 12 书反查表
- [SRE 架构评审与故障推演](https://zyaochen.github.io/sre-review-drills/)：覆盖全部 12 层的 50 道生产级开放推演题、快速量级估算与三档评估标尺
- [可靠性形式化验证与故障仿真](https://zyaochen.github.io/reliability-verification/)：9 套 CI 实跑 TLA+ 双配置反例与 10 个纯标准库离散事件仿真相变实验
- [生产故障现场取证与排障实录](https://zyaochen.github.io/sre-debugging-labs/)：18 起六大故障域现场破案实录、干扰假线索证伪与确定性取证引擎 `tools/forensics.py`

## 目录结构

| 路径 | 内容 |
|---|---|
| `book/README.md` | AI-00 总览：地图、篇目与阅读路径 |
| `book/NN-slug.md` | 第 NN 篇正文，文件名编号与标题里的 `AI-NN` 一致 |
| `book/assets/NN-slug/fig-KK.svg` | 配图 SVG，提交在仓库中，直接可用 |
| `figures/NN-slug/KK.json` | 配图 spec：一句判断标题、要素、数字与来源，版式由排版引擎生成 |
| `calc/NN.py` | 各篇正文对应的纯标准库可复算脚本（27 篇正文 AI-01–20、AI-23–29 各 1 份），改动正文算例同步改脚本 |
| `tools/arith.py` | 汇总全书五组 28 个公式子命令与 `run NN` 全书 27 篇章节脚本入口（对应 AI-22） |
| `book.json` | 篇号前缀、阶段名与校验机制阈值 |
| `tools/check_book.py` | 全书校验机制：标题格式、引用与参考文献一一对应、配图标题对账、Runbook 清单、篇幅与禁用词 |
| `tools/build_figures.py` | 从 spec 生成 SVG；`--check` 校验已提交的 SVG 是否与 spec 一致 |
| `mkdocs.yml`、`docs-site/` | 在线阅读站配置、构建钩子与锁定依赖 |

## 怎么检查

```bash
python3 -m unittest discover -s tools     # check_book 单测
python3 -m unittest discover -s docs-site # MkDocs 构建钩子单测
python3 tools/check_book.py --all         # 全部 Markdown 门禁检查
python3 tools/arith.py --selftest         # 全书算术速查自检
```

## 限制

- 事实只用公开来源；案例章节按五类标签区分信息源：`【公开事故】`（运营方一手复盘）、`【公开事故·媒体报道】`（媒体或监管公开文件）、`【厂商公告】`（厂商安全公告或官方工程实践）、`【公开事件·审计报告】`（独立测试或开源社区缺陷调查）、`【示意】`（按机制构造的推演，不出现具名组织）。
- 算例是理论模型与示意参数，不替代真实负载压测；正文与配图中的计算均由 `calc/NN.py` 与 `tools/arith.py` 可复算脚本产出。
- 公开云 GPU 定价、托管 API 定价与开源推理引擎默认值随版本与时间演变，文中均注明核对日期（2026 年 12 月）。
- 配图排版引擎不在本仓库里，渲染好的 SVG 已全部提交。

## 许可

[MIT](LICENSE)。正文引用的标准文档、论文与公开技术报告，版权归原作者所有。
