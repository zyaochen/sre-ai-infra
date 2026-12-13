# AI-02｜算力池化与调度｜Gang Scheduling 与多租户配额：Kueue、Volcano、抢占公平性与死锁规避

> **一句话**：分布式 AI 训练以全有或全无（All-or-Nothing）的集合通信方式消耗异构多维资源，而原生 Kubernetes 调度器逐 Pod 独立绑定且缺乏层级配额借用语义。把共享 GPU 集群的分配率转化为有效产出（Goodput），需要将配额准入（Kueue）、原子 Gang 放置（Volcano 或原生 WAS）与带盈亏边界的优雅抢占拼成闭环，防范多维资源饥饿、抢占死循环与节点修复后的作业搁浅。
>
> 🎯 **这篇文档解决什么问题**：共享 GPU 集群值班常见四个反直觉现象。监控显示 48 张 GPU 100% 绑定且 Pod 全呈 `Running`，6 小时却零训练步，空烧 288.0 GPU·h；切到 Cohort 借用配抢占后分配率拉到 100.00%，有效产出反跌破硬隔离底线（3,737.6 vs 3,840.0 GPU·h）；按 GPU 等分配额，低卡高 CPU 的 ETL 租户仅占 8 卡（12.50%）便吃满 512 核 CPU，把其余 56 张 GPU（87.50%）锁死；故障节点经 cordon/drain 修复归队后，缺卡训练作业仍永久卡在 `minAvailable` 以下，空位反复被同优先级新任务夺走。
>
> 使用方式：第 1 章讲死锁组合算术与 Kueue、Volcano、Kubernetes v1.37 原生 WAS 三路线；第 2 章建立三租户 Cohort 潮汐借用与抢占收益模型；第 3 章推演四维 DRF 并对照 Kueue DRS 与 Volcano DRF 分歧；第 4 章推导优雅落盘盈亏边界与防震荡护栏；第 5 章剖析 Kueue、Volcano 两起一手公开缺陷与一组倒挂推演。值班排障可直翻第 6 章。文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **缺乏 Gang 原子约束，多节点训练在随机到达下大概率互锁空转**：Microsoft 多租户集群轨迹与 Tiresias 表明，DNN 训练依赖全有或全无模型，缺一颗 Worker 即卡死在集合通信握手[[2]](https://www.usenix.org/conference/atc19/presentation/jeon)[[4]](https://www.usenix.org/conference/nsdi19/presentation/gu)。6 节点（48 卡）跑两个 4 节点（32 卡）作业，随机逐 Pod 绑定死锁概率 57.14%；32 节点跑两个 20 节点作业升至 99.67%。48 卡被 3+3 锁死后，2 / 6 / 24 小时超时分别空烧 96.0 / 288.0 / 1,152.0 GPU·h；改用 Gang 串行，4 小时交付 128.0 GPU·h（66.67%），余下 2 节点（16 卡）可回填释放 64.0 GPU·h。
- **配额准入层与底层原子放置层职责分离，生产上常组合使用**：Kueue 治理 `ClusterQueue` / `CohortTree` 配额、借用与 Fair Sharing[[10]](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)[[11]](https://kueue.sigs.k8s.io/docs/concepts/cohort/)，其 `waitForPodsReady` 默认按 30 分钟超时回滚；Volcano 与 Kubernetes v1.37 Beta 原生 WAS（KEP-4671，`GenericWorkload` 默认关闭）在绑定周期内校验原子 `PodGroup` 放置[[6]](https://github.com/kubernetes/enhancements/tree/master/keps/sig-scheduling/4671-gang-scheduling)[[8]](https://kubernetes.io/blog/2026/09/08/kubernetes-v1-37-advancing-workload-aware-scheduling/)[[18]](https://volcano.sh/en/docs/podgroup/)。
- **Cohort 借用可挖出 +20.00% 毛红利，但高频强杀会把净 Goodput 打穿硬隔离**：24 节点（192 卡、4,608.0 GPU·h/日）三租户潮汐池中，硬隔离交付 3,840.0 GPU·h（83.33%），Cohort 借用将毛占用推至 4,608.0 GPU·h（+768.0 GPU·h）。60 min 检查点周期与 4 min 重启下，单次 32 卡强杀损 18.13 GPU·h，48 次/日损 870.40 GPU·h，净 Goodput 跌到 3,737.6 GPU·h（81.11%，反低硬隔离 2.67%）；90 s（1.5 min）SIGTERM 优雅落盘单次仅损 2.93 GPU·h，48 次/日守住 4,467.2 GPU·h（96.94%）。
- **单维 GPU 配额会在混合负载下锁死 87.50% 的 GPU，加权 DRF 将装填率拉至 85.94%**：Alibaba 6,000+ GPU 集群研究指出 CPU 易成为异构集群隐性瓶颈[[3]](https://www.usenix.org/conference/nsdi22/presentation/weng)。在 64 GPU / 512 CPU / 4,096 GiB RAM / 64 RDMA NIC 混合池中，单维 GPU 配额让 ETL 租户仅占 8 卡（12.50%）便吃光 512 核 CPU，锁死 56 张 GPU；静态三等分仅用出 40.62% GPU（26/64 卡）。引入 NSDI 2011 DRF[[1]](https://www.usenix.org/legacy/events/nsdi11/tech/techAbstracts.html#Ghodsi)后，等权（1:1:1）达 75.00% GPU（48/64 卡）与 100.00% RAM，加权 DRF（2:1:1）达 85.94% GPU（55/64 卡）。
- **优雅等待受规模比 $`R = G_p / G_v`$ 强约束，且公平调度在多卡型与节点修复下有已知退化**：优雅落盘盈亏上限 $`t_{\text{save}}^* = \min(1, 1/R)\cdot(T_{\text{ckpt}}/2)`$——60 min 周期下，128 卡抢 8 卡（$`R=16\times`$）时上限仅 112.5 s。Kueue Issue #16666 与 #14543 暴露多 Flavor 与 `fillBackWorkloads` 引发的无限抢占循环[[19]](https://github.com/kubernetes-sigs/kueue/issues/14543)[[20]](https://github.com/kubernetes-sigs/kueue/issues/16666)；Volcano Issue #5805 揭示节点修复后 `drf` 将残缺 Gang 压在 0 份额新任务之后、且默认 `proportion` 忽略 `Queue.Spec.Deserved`[[21]](https://github.com/volcano-sh/volcano/issues/5805)。

本篇处于全书「算力与拓扑」维度的集群编排中枢，并串联其余三维度：算力与拓扑承接 [AI-01](./01-gpu-pooling-fragmentation.md) 碎片算术，推进到跨节点原子配额（下游网络拓扑见 [AI-03](./03-topology-aware-placement.md)，节点调度见 [SYS-14](https://zyaochen.github.io/sre-system/14-k8s-scheduler-numa/)）；时延与显存覆盖排队等待与 CPU/RAM/RDMA 协同；正确性与韧性聚焦死锁规避、防震荡（[CTL-04](https://zyaochen.github.io/sre-control/04-oscillation-stability/)）与维护自愈；效能与经济性以扣除重算损耗的 Goodput 衡量借用收益，衔接 [AI-07](./07-checkpoint-orchestration-ettr.md) 检查点编排。

![配额准入、Gang 绑定与优雅抢占构成三层防线](assets/02-gang-scheduling-quotas/fig-01.svg)

| 章节 | 回答的线上问题 | 核心机制 | 首选工具 |
|---|---|---|---|
| 第 1 章 · Gang 原理与三条路线 | 为什么 48 卡全 Running 却零进度，Kueue/Volcano/原生 WAS 怎么选 | Coffman 死锁、组合概率、`PodGroup` 与 `waitForPodsReady` | `calc/02.py`、`kubectl get podgroups` |
| 第 2 章 · Cohort 借用与潮汐算术 | 跨团队借用能赚多少卡时，强杀为何让 Goodput 跌穿硬隔离 | `ClusterQueue` / `CohortTree`、借用上限、抢占损耗 | `calc/02.py`、`kueue_cluster_queue_resource_usage` |
| 第 3 章 · 多维 DRF 与实现分歧 | 按 GPU 配额为何仍饿死 56 张卡，Kueue DRS 与 Volcano DRF 差在哪 | 四维步进 DRF、加权份额、借用区 vs 全局份额 | `calc/02.py`、`kueue_cluster_queue_weighted_share` |
| 第 4 章 · 优雅抢占与防震荡 | 优雅落盘最多等多久划算，如何压住抢占级联与抖动 | SIGTERM 宽限期、$`t_{\text{save}}^*`$ 曲线、指数退避 | `calc/02.py`、`kueue_preempted_workloads_total` |
| 第 5 章 · 典型故障与公开事故 | 公平抢占与节点维护在真实集群如何触发死循环或永久搁浅 | 多 Flavor DRS 分歧、`drf` 压制残缺 Gang、`proportion` 忽略 `Deserved` | 上游 Issue 日志、`-v=4` 调度追踪 |
| 第 6 章 · Runbook | 值班遇到 Gang 互锁、抢占率攀升或队列饥饿如何排查止损 | 12 条量化检查项、PromQL 与配置核验 | `kubectl`、PromQL、`python3 calc/02.py` |

## 第 1 章 · 全有或全无：Gang Scheduling 原理、死锁算术与三条工程实现路线

多节点分布式训练把原本独立的容器捆成强同步计算图，而原生 Kubernetes 调度器逐个评估单 Pod 的节点可行性。把强同步训练直接交给逐 Pod 调度器，会以高概率在多作业并发时触发资源死锁。

### 1.1 为什么逐 Pod 调度在分布式训练中极易诱发死锁

Jeon 等人（USENIX ATC '19）分析 Microsoft 生产多租户 GPU 集群两个月轨迹后指出，DNN 训练与传统大数据作业有两处差异：GPU 难以按细粒度跨用户共享，且框架要求 Gang Scheduling，使作业在调度期缺乏弹性、在运行期对局部失败敏感[[2]](https://www.usenix.org/conference/atc19/presentation/jeon)。Tiresias（NSDI '19）与 Alibaba PAI 6,000+ GPU 集群研究（NSDI '22）均证实了同样的全有或全无模型[[3]](https://www.usenix.org/conference/nsdi22/presentation/weng)[[4]](https://www.usenix.org/conference/nsdi19/presentation/gu)。

以 PyTorch `torchrun` / NCCL 作业为例：全部 $`k`$ 个 Worker 启动后经 `TCPStore` 握手并初始化集合通信域。只要任意 1 个 Pod 停在 `Pending`，已绑定的其余 $`k-1`$ 个 `Running` Pod 就会卡死在同步栅栏处，算力利用率 0% 却持续占卡。并发作业总需求超出空闲容量时，逐 Pod 调度同时满足 Coffman 四项死锁条件：互斥（单张 GPU 或 8 卡整机仅归属一 Pod）、占有并等待（作业 A 持有部分节点等待其余 Pod）、不可抢占（同优先级无自动驱逐）与循环等待（A 与 B 互持对方凑齐整组所需节点）。`kube-scheduler` 逐个执行 Filter/Score/Bind，无法识别同组边界，Pod 交错入队即锁死在 100% 分配、0% 进度的僵局。

### 1.2 死锁算术：组合爆炸概率与 48 卡全空转损失

用 `calc/02.py` 算例 1 量化死锁概率与卡时损耗。设集群有 $`N`$ 台 8 卡节点，同时到达 2 个相同的 $`k`$ 节点大作业（$`k \le N < 2k`$，集群恰好能跑 1 个但装不下 2 个）。逐 Pod 随机绑定前 $`N`$ 个 Pod 时，总等概率组合数为 $`\binom{2k}{N}`$，仅当某一方拿满全部 $`k`$ 个节点（另一方拿 $`N-k`$ 个）才不死锁，因此精确死锁概率为：

$$P_{\text{deadlock}}(N, k) = 1 - \frac{2 \binom{k}{k}\binom{k}{N-k}}{\binom{2k}{N}} = 1 - \frac{2\binom{k}{N-k}}{\binom{2k}{N}}$$

运行 `python3 calc/02.py`（收口后并入 `python3 tools/arith.py`），集群越大，组合质量越向 50/50 中间互锁态坍缩：

| 集群节点数 $`N`$ | 单作业需求 $`k`$ | 总组合数 $`\binom{2k}{N}`$ | 随机逐 Pod 到达死锁概率 $`P_{\text{deadlock}}`$ |
|---:|---:|---:|---:|
| 6 | 4 | 28 | 57.14% |
| 12 | 8 | 1,820 | 92.31% |
| 16 | 10 | 4,845 | 91.33% |
| 32 | 20 | 76,904,685 | 99.67% |

6 节点（48 卡）跑两个 4 节点（32 卡）作业时，28 种绑定有 16 种落入 3+3 互锁（57.14%）；到 32 节点跑两个 20 节点作业，7,690 万种到达次序中 99.67% 必然互锁。在 6 节点（48 卡）基准算例中，两作业各需 4 节点（32 卡）、训练 120 min（2.0 h）。无 Gang 时双方各占 3 节点（24 卡），全池 48 卡进度为 0%，不同超时窗口下的浪费如下：

| 调度模式 / 死锁超时窗口 | 时长 (min / h) | 无效空烧 (GPU·h) | 有效产出 (GPU·h) | 有效利用率 |
|---|---:|---:|---:|---:|
| 无 Gang 死锁（30 min 兜底超时） | 30 / 0.5 | 24.0 | 0.0 | 0.00% |
| 无 Gang 死锁（2 h 巡检发现） | 120 / 2.0 | 96.0 | 0.0 | 0.00% |
| 无 Gang 死锁（6 h 夜间挂起） | 360 / 6.0 | 288.0 | 0.0 | 0.00% |
| 无 Gang 死锁（24 h 周末无人值守） | 1,440 / 24.0 | 1,152.0 | 0.0 | 0.00% |
| Gang 串行（A、B 依次完成，240 min） | 240 / 4.0 | 0.0 | 128.0 / 192.0 | 66.67% |
| Gang 串行 + 2 节点余池回填小作业 | 240 / 4.0 | 0.0 | 192.0 / 192.0 | 100.00% |

启用 Gang 后，作业 A 先占满 4 节点在 0–120 min 交付 64.0 GPU·h，120 min 完工交棒给作业 B 在 120–240 min 再交付 64.0 GPU·h，4 小时（240 min）总容量 192.0 GPU·h 中稳定产出 128.0 GPU·h（66.67%），零无效空等。余下 2 节点（16 卡）保持连续空闲，可回填小作业再释放 64.0 GPU·h（最高达 100.00%）。

![无 Gang 时 6 节点互锁空转，Gang 串行交付 128 GPU·h](assets/02-gang-scheduling-quotas/fig-02.svg)

### 1.3 三条工程实现路线：Kueue、Volcano 与 Kubernetes v1.37 原生 WAS

围绕原子调度与队列配额，Kubernetes 生态演化出三条主力路线与一套插件过渡方案：

1. **Kueue（作业级配额准入层）**：Kueue 不替代 `kube-scheduler`，而是在提交入口挂起 Job（`suspend: true` 或 Scheduling Gate），待 `ClusterQueue` / `Cohort` 配额校验通过再解挂放行。自 v0.3.0 起提供 `waitForPodsReady`：已准入作业在 `timeout`（默认 `30m`）内未能全部 `PodsReady=True` 时，Kueue 取消准入、驱逐并按 `requeuingStrategy` 退避重排；v0.20 新增 Alpha 门控 `WorkloadLevelWaitForPodsReady` 按资源类型细化超时[[14]](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)。配额大于物理健康卡数时，它属于事后回滚而非绑定前原子校验。
2. **Coscheduling 插件与 Volcano（独立批调度路线）**：`scheduler-plugins` 的 `coscheduling` 插件（Beta）基于 `PodGroup` CRD 与 `scheduling.x-k8s.io/pod-group` 标签，借 `queueSort`、`permit`、`unreserve`（可选 `preFilter`）统计 `Running` 与 `Waiting` Pod 之和，达 `minMember` 方批量绑定，超 `scheduleTimeoutSeconds`（样例 10 s）则全组回滚[[9]](https://github.com/kubernetes-sigs/scheduler-plugins/blob/master/pkg/coscheduling/README.md)。Volcano 作为独立调度器，以 `PodGroup`（`scheduling.volcano.sh/v1beta1`，字段 `minMember`、`minResources`、`queue`）和 `Queue` 为核心，每轮 Session 顺序执行 `enqueue`、`allocate`、`preempt`、`reclaim`、`backfill`，由 `gang`、`drf`、`proportion` / `capacity` 插件承载算法[[16]](https://volcano.sh/en/docs/plugins/)[[17]](https://volcano.sh/en/docs/queue/)[[18]](https://volcano.sh/en/docs/podgroup/)。
3. **Kubernetes 原生 Workload-Aware Scheduling（KEP-4671，v1.35 Alpha → v1.37 Beta）**：SIG Scheduling 通过 KEP-4671 将 Gang 调度纳入 `kube-scheduler` 原生周期[[6]](https://github.com/kubernetes/enhancements/tree/master/keps/sig-scheduling/4671-gang-scheduling)。v1.35（2025 年 12 月）引入 Alpha 版 `Workload` API[[7]](https://kubernetes.io/blog/2025/12/29/kubernetes-v1-35-introducing-workload-aware-scheduling/)；v1.37（2026 年 9 月）将 `Workload` / `PodGroup`（`scheduling.k8s.io/v1beta1`）、Workload-Aware Preemption（WAP）及 PodGroup 共享 DRA `ResourceClaim` 一并推至 Beta[[8]](https://kubernetes.io/blog/2026/09/08/kubernetes-v1-37-advancing-workload-aware-scheduling/)：
   - **原生 PodGroup 入队与原子校验**：调度队列以顶层 `PodGroup` 为排队对象；`GangScheduling` 插件借 `PreEnqueue` 等待成员凑齐，借 `PlacementFeasible` 校验整组落地或整组抢占落地。
   - **WAP 并入 `GenericWorkload` 与弹性增强**：默认单 Pod 抢占现已尊重受害 PodGroup 的 `disruptionMode`（Beta 更名为 `all` / `single`），受害者赦免降为单次调度模拟；`minCount` 变为可变字段；新增 `CompositePodGroup`（Alpha，`v1alpha3`）支撑 JobSet / LeaderWorkerSet 多层级树状调度。
   - **门控与分工**：v1.37 Beta 特性门控 `GenericWorkload` 在 `kube-apiserver`、`kube-controller-manager`、`kube-scheduler` 上默认关闭，需显式开启；原生 WAS 不负责多租户配额借用，官方定位由 Kueue 承接队列治理并逐步对接 WAS 作为底层原子引擎。

![Kueue 管队列配额，Volcano 与 K8s 原生管原子放置](assets/02-gang-scheduling-quotas/fig-03.svg)

### 1.4 准入层与放置层的双层协同：防备配额与物理容量的投影失真

仅部署 Kueue 而底层沿用逐 Pod 调度，在坏卡维修或节点碎片期仍会互锁。原因在于标量配额视图与物理拓扑之间存在投影失真：Kueue 按标量 `nominalQuota`（如 48 卡）放行作业，但物理池可能因节点 Xid 故障被自动 cordon（[AI-05](./05-distributed-training-fault-tolerance.md)、[SYS-20](https://zyaochen.github.io/sre-system/20-gpu-cluster-sre/)）或因零散小作业切碎 8 卡整机（[AI-01](./01-gpu-pooling-fragmentation.md)），导致放行后的 Pod 无法凑齐整机并在 `waitForPodsReady.timeout` 内持续空等。生产架构采取双层协同：Kueue 管多租户队列配额、借用与退避，底层配原生 WAS（v1.37+）或 Volcano / `coscheduling` 保绑定原子性，并将预热训练池的 `waitForPodsReady.timeout` 从 30 分钟压至 5–10 分钟作最后保险丝。

## 第 2 章 · 多租户配额与借用动力学：CohortTree、回收边界与潮汐算术

解决单作业死锁后，共享集群面临第二道权衡：硬隔离让各团队错峰闲置的 GPU 白白空转；开放跨团队借用能把分配率拉满，但若回收抢占缺乏保护，重算损失会把全部借用红利吞噬殆尽。

### 2.1 三层队列模型：LocalQueue、ClusterQueue 与 CohortTree

Kueue 用三层资源对象分离「租户提交入口」与「平台配额治理」[[10]](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)[[11]](https://kueue.sigs.k8s.io/docs/concepts/cohort/)：

- **LocalQueue（命名空间级）**：租户在 Namespace 提交作业时仅指定 `kueue.x-k8s.io/queue-name`，屏蔽集群配额细节。
- **ClusterQueue（集群级）**：经 `ResourceFlavor` 绑定卡型节点组，为每维资源声明 `nominalQuota`（保底额定配额，额定内免受跨队列回收）、`borrowingLimit`（借入上限，防单租户抽干共享池）与 `lendingLimit`（闲置借出上限，为核心业务留热备）。
- **Cohort 与 CohortTree（层级共享池）**：多个 `ClusterQueue` 归入同一 `Cohort`，层级模式下拼成树状 `CohortTree` 逐级借用；`Cohort` 自身可挂共享 `nominalQuota`，纯弹性队列可将 `nominalQuota` 设为 `0` 仅靠借卡运行。

在 `calc/02.py` 算例 2 的 24 节点（192 卡）三租户模型中，预训练（CQ-A）、精调实验（CQ-B）与离线评估（CQ-C）各持 64 卡额定配额、可借上限 +32 卡，汇聚在同一 192 卡 Cohort 内按 DRS 排序准入与回收。

![CohortTree 汇总闲置配额，借用受限额与回收边界约束](assets/02-gang-scheduling-quotas/fig-04.svg)

Volcano `Queue` 提供近似三元组：`guarantee`（绝对预留，$`\le`$ `deserved`）、`deserved`（应得额度，超额后可被 `reclaim`）与 `capability`（队列硬顶）[[17]](https://volcano.sh/en/docs/queue/)。但 `deserved` 仅在启用 `capacity` 插件时直接生效，默认 `proportion` 插件改由 `weight / totalWeight × totalResource` 推导。

### 2.2 24 节点三租户潮汐模型：硬隔离与共享借用的收益天花板

`calc/02.py` 算例 2 在 24 节点（192 卡）集群上建立 24 小时可复算潮汐模型，总容量 $`C_{\text{24h}} = 192 \times 24 = 4{,}608.0\text{ GPU}\cdot\text{h}`$。三租户额定各 8 节点（64 卡），全天按 6 个 4 小时阶段轮替波动（单位：节点）：

| 时段（4 h） | A 需求 | B 需求 | C 需求 | 硬隔离运行节点 | Cohort 借用运行节点 | 切换回收事件 |
|---|---:|---:|---:|---:|---:|---|
| P1 00–04 | 4 | 12 | 8 | 4 + 8 + 8 = 20 | 24（B 借 A 4） | 0 |
| P2 04–08 | 8 | 12 | 4 | 8 + 8 + 4 = 20 | 24（A 回 4，B 借 C 4） | 1 次 32 卡回收 |
| P3 08–12 | 8 | 4 | 12 | 8 + 4 + 8 = 20 | 24（C 回收 B 4） | 1 次 32 卡回收 |
| P4 12–16 | 12 | 4 | 8 | 8 + 4 + 8 = 20 | 24（C 自愿降，A 借 B 4） | 0（自愿释放） |
| P5 16–20 | 12 | 8 | 4 | 8 + 8 + 4 = 20 | 24（B 归队回收 A 4） | 1 次 32 卡回收 |
| P6 20–24 | 4 | 12 | 8 | 4 + 8 + 8 = 20 | 24（C 归队回收 A 4） | 1 次 32 卡回收 |

硬隔离模式（禁止借用）下，每阶段均有 1 个低谷租户闲置 4 节点、另 1 个高峰租户卡死在 8 节点，全天仅跑 20 节点（160 卡），产出 $`E_{\text{iso}} = 20 \times 8 \times 24 = 3{,}840.0\text{ GPU}\cdot\text{h}`$（83.33%）。开放 Cohort 借用后全天 24 节点满载，毛占用达 4,608.0 GPU·h（100.00%），毛红利 +768.0 GPU·h（相对硬隔离 +20.00%）。

### 2.3 抢占吞噬红利：强杀 48 次如何让共享池跌穿硬隔离

每次额度归队回收都要驱逐一个借卡运行的 4 节点（32 卡）作业。设被抢占卡数 $`G_v = 32`$、抢占者卡数 $`G_p = 32`$、常规检查点周期 $`T_{\text{ckpt}} = 60\text{ min}`$、重启开销（排队重放 + NCCL 建链 + 加载检查点）$`t_{\text{restart}} = 4.0\text{ min}`$。均匀随机时刻强杀平均丢弃 $`T_{\text{lost}} = T_{\text{ckpt}}/2 = 30.0\text{ min}`$ 未落盘进度：

- **强杀单次损耗**：$`L_{\text{hard}} = 32 \times (30.0 + 4.0)/60 = 18.13\text{ GPU}\cdot\text{h}`$。
- **优雅检查点单次损耗**：SIGTERM 触发 $`t_{\text{save}} = 1.5\text{ min}`$（90 s）落盘（零进度丢失），该 1.5 min 内被争用的 32 卡忙于落盘（抢占者待这同一批 32 卡释放，不重复计卡），受害者后续恢复耗 4.0 min：
  $$L_{\text{grace}} = \frac{\max(32, 32) \times 1.5 + 32 \times 4.0}{60} = 2.93\text{ GPU}\cdot\text{h}$$

线上除 4 次/日潮汐切换外，高频短实验与高优插入常将日抢占推升至 12、24 乃至 48 次/日。`python3 calc/02.py` 扫描结果如下：

| 日抢占次数 | 强杀损耗 (GPU·h) | 强杀净 Goodput (GPU·h) | 强杀占比 (vs 硬隔离) | 优雅损耗 (GPU·h) | 优雅净 Goodput (GPU·h) | 优雅占比 (vs 硬隔离) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 次/日 | 72.53 | 4,535.47 | 98.43% (+18.11%) | 11.73 | 4,596.27 | 99.75% (+19.69%) |
| 12 次/日 | 217.60 | 4,390.40 | 95.28% (+14.33%) | 35.20 | 4,572.80 | 99.24% (+19.08%) |
| 24 次/日 | 435.20 | 4,172.80 | 90.56% (+8.67%) | 70.40 | 4,537.60 | 98.47% (+18.17%) |
| 48 次/日 | 870.40 | 3,737.60 | 81.11% (-2.67%) | 140.80 | 4,467.20 | 96.94% (+16.33%) |

这揭示了共享池的利用率陷阱：强杀达 48 次/日（每小时 2 次）时，870.40 GPU·h 的回滚损耗彻底吃穿 +768.0 GPU·h 毛红利，净 Goodput 滑落至 3,737.6 GPU·h（81.11%），反而比硬隔离（3,840.0 GPU·h，83.33%）倒挂 -2.67%；12 次/日下强杀净产出为 4,390.4 GPU·h（95.28%，约 95.3%）。接入 90 s 优雅落盘后，4 / 12 / 48 次/日分别保住 4,596.3 GPU·h（99.7%）、4,572.8 GPU·h（99.2%）与 4,467.2 GPU·h（96.9%）。

![强杀 48 次让借用跌穿硬隔离，优雅检查点保住 96.9%](assets/02-gang-scheduling-quotas/fig-05.svg)

固定 12 次/日抢占对检查点周期做敏感性扫描，差异更加悬殊：

| 检查点周期 $`T_{\text{ckpt}}`$ | 强杀单次损耗 (GPU·h) | 强杀 12 次损耗 (GPU·h) | 强杀净 Goodput (GPU·h) | 优雅 12 次损耗 (GPU·h) | 优雅净 Goodput (GPU·h) |
|---:|---:|---:|---:|---:|---:|
| 15 min | 6.13 | 73.60 | 4,534.40 | 35.20 | 4,572.80 |
| 30 min | 10.13 | 121.60 | 4,486.40 | 35.20 | 4,572.80 |
| 60 min | 18.13 | 217.60 | 4,390.40 | 35.20 | 4,572.80 |
| 120 min | 34.13 | 409.60 | 4,198.40 | 35.20 | 4,572.80 |

当常规检查点周期放宽到 120 min 以减缓存储压力时，强杀单次损耗跳至 34.13 GPU·h，12 次抢占即烧掉 409.60 GPU·h；SIGTERM 优雅落盘则将抢占损耗与常规检查点周期完全解耦，恒定在 35.20 GPU·h（异步落盘管线见 [AI-07](./07-checkpoint-orchestration-ettr.md)）。

## 第 3 章 · 多维资源公平性：Dominant Resource Fairness 与两套实现分歧

AI 集群的争用不止于 GPU 单维。稠密预训练吃 GPU 与 RDMA NIC，多模态 ETL 吃宿主 CPU，CPU-Offload 精调吃主机大内存。在异构混合负载下，单按 GPU 切配额极易在其余维度上制造隐性饥饿。

### 3.1 为什么按单维 GPU 配额会在混合 AI 集群中触发隐性饥饿

Weng 等人（USENIX NSDI '22）对 Alibaba 6,000+ GPU 生产 MLaaS 集群的分析指出，除高端 GPU 排队长与异构不均外，CPU 是极易触发的隐性瓶颈[[3]](https://www.usenix.org/conference/nsdi22/presentation/weng)。一旦低卡高 CPU 任务耗尽宿主机核数，即便每台节点空着 7 张 GPU，分布式训练也因缺 `DataLoader` CPU 而整体挂起。

Ghodsi 等人（USENIX NSDI '11）提出的主导资源公平性（DRF）将最大最小公平推广到多维向量[[1]](https://www.usenix.org/legacy/events/nsdi11/tech/techAbstracts.html#Ghodsi)。对容量向量 $`C = (C_1, \dots, C_m)`$，租户 $`i`$ 已分配向量 $`u_i`$ 对应的主导份额（Dominant Share）与加权主导份额为：

$$s_i = \max_{r \in \{1,\dots,m\}} \frac{u_{i,r}}{C_r}, \qquad s_i^{(w)} = \frac{s_i}{w_i}$$

渐进式 DRF 每步挑选当前 $`s_i^{(w)}`$ 最小且剩余容量可容纳新任务的租户。NSDI '11 证明 DRF 同时满足四条性质[[1]](https://www.usenix.org/legacy/events/nsdi11/tech/techAbstracts.html#Ghodsi)：

1. **共享激励**：任何租户所得不低于全维静态均分，鼓励私有卡入池；
2. **防策略谎报**：虚报非瓶颈资源需求无法换取更多主导资源；
3. **无嫉妒性**：没有租户愿意与他方互换资源分配包；
4. **帕累托最优**：不削减他方份额就无法再增加任一租户分配。

### 3.2 四维集群 DRF 步进算术：从 12.5% 饥饿到 85.94% 有效装配

`calc/02.py` 算例 3 在 8 节点四维集群 $`C = (64\text{ GPU},\; 512\text{ CPU},\; 4{,}096\text{ GiB RAM},\; 64\text{ RDMA NIC})`$ 上对比三类租户的四种分配策略：

| 租户与负载 | 单任务需求 (GPU / CPU / RAM / NIC) | 占集群比例 | 主导资源（单任务份额） |
|---|---|---|---|
| A（稠密预训练） | 8 GPU, 32 CPU, 256 GiB, 8 NIC | 12.50% / 6.25% / 6.25% / 12.50% | GPU / NIC（12.50%） |
| B（多模态 ETL） | 1 GPU, 64 CPU, 384 GiB, 1 NIC | 1.56% / 12.50% / 9.38% / 1.56% | CPU（12.50%） |
| C（Offload 精调） | 4 GPU, 32 CPU, 512 GiB, 4 NIC | 6.25% / 6.25% / 12.50% / 6.25% | RAM（12.50%） |

标准 DRF（1:1:1）第 1–9 步按 A → B → C 轮转，三方份额同步升至 37.50%（已用 39 GPU / 384 CPU / 3,456 GiB / 39 NIC）；第 10 步 A 取第 4 任务（50.00%），第 11 步 B 取第 4 任务（50.00%）恰将 4,096 GiB RAM 填至 100.00%，C 停在 3 任务（37.50%）。四种策略最终结果如下：

| 分配策略 | 任务数 (A/B/C) | 最终主导份额 (A/B/C) | GPU 利用率（已用） | CPU 利用率 | RAM 利用率 | NIC 利用率 |
|---|---|---|---|---:|---:|---:|
| 仅按 GPU 配额（B 先交 8 任务） | 0 / 8 / 0 | 0% / 100% / 0% | 12.50%（8/64，56 卡空转） | 100.00% | 75.00% | 12.50% |
| 静态三等分（各 1/3 下取整） | 2 / 2 / 2 | 25.00% / 25.00% / 25.00% | 40.62%（26/64） | 50.00% | 56.25% | 40.62% |
| 标准 DRF（权重 1:1:1） | 4 / 4 / 3 | 50.00% / 50.00% / 37.50% | 75.00%（48/64） | 93.75% | 100.00% | 75.00% |
| 加权 DRF（权重 2:1:1） | 5 / 3 / 3 | 62.50% / 37.50% / 37.50% | 85.94%（55/64） | 87.50% | 96.88% | 85.94% |

仅按 GPU 限额（每租户约 21 卡）时，B 提交 8 个 ETL 任务仅占 8 卡（12.50%）却吃满 512 核 CPU（100.00%），把 56 张 GPU（87.50%）彻底闲置；静态三等分（每队 21 GPU / 170 CPU / 1,365 GiB / 21 NIC）让三方各自撞顶，仅用出 26/64 卡（40.62%）；等权 DRF 借多维互补将 GPU 拉至 75.00%（48/64 卡）、RAM 100.00%；给核心预训练租户 A 赋 2 倍权重后，加权 DRF 进一步推升至 55/64 卡（85.94%，图注记作 85.9%）、CPU 87.50%（448 核）、RAM 96.88%（约 96.9%，3,968 GiB）。

![加权 DRF 把 GPU 利用率从 12.5% 拉升至 85.9%](assets/02-gang-scheduling-quotas/fig-06.svg)

### 3.3 Kueue Fair Sharing（DRS）与 Volcano DRF 的工程语义分歧

Kueue 与 Volcano 虽同源 NSDI 2011 DRF 思想，但作用域与分母不同，直接决定抢占行为：

1. **Kueue Fair Sharing（DRS，仅算超额借用区）**：Kueue 区分面向 `LocalQueue` 历史用量的 Admission Fair Sharing 与面向 `ClusterQueue` / `CohortTree` 的 Preemption-based Fair Sharing[[12]](https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/)。后者以超额借用量除以 Cohort 可借总量再除以权重得出 DRS（`kueue_cluster_queue_weighted_share`[[15]](https://kueue.sigs.k8s.io/docs/reference/metrics/)）。未超 `nominalQuota` 时 `DRS = 0`，`nextTarget` 将其从跨队列抢占候选中剪除，守住保底额度；准入排序自底向上优先低 DRS 队列。抢占提供 Classic、Fair Sharing 及 Configurable Preemptions（v0.20 引入 Alpha `PreemptionConfig`，v0.21 增补 Alpha `PreemptionLimit`）[[13]](https://kueue.sigs.k8s.io/docs/concepts/preemption/)。Kueue 文档给出了单层 Cohort 两作业不互抢的反证法，同时注明其依赖「准入抬高 DRS、抢占压低 DRS」假设且尚未证明层级 Cohort 抢占链无环——这正是第 5.1 节死循环的根源。
2. **Volcano `drf` 插件（全局已占份额）**：Volcano `drf` 作用于集群内单个 Job / `PodGroup`，分子为已分配全部资源、分母为集群总容量，默认不区分额定区与借用区（队列保底另交 `proportion` 或 `capacity` 插件）。`allocate` 按已占份额升序遍历，0 份额新作业恒排在已持有部分卡的残缺 Gang 前面，详见第 5.2 节 Issue #5805。

![Kueue DRS 仅算超额借用区，Volcano DRF 算全局已占份额](assets/02-gang-scheduling-quotas/fig-07.svg)

### 3.4 从静态资源份额到 Goodput 公平：Tiresias 与 Pollux 的边界

DRF 衡量瞬间资源份额，而深度学习作业的边际价值还取决于剩余时长与统计效率。Tiresias（NSDI '19）以二维最少已获服务（2D-LAS）与二维 Gittins 指数，在 60 张 P100 与大规模轨迹仿真中把平均 JCT 较生产 YARN 缩短最高 5.5 倍，并在通信不敏感作业上放松局部性约束[[4]](https://www.usenix.org/conference/nsdi19/presentation/gu)。Pollux（OSDI '21）把系统吞吐与统计效率合成 Goodput，训练期动态共调 GPU 数与批大小，在尊重公平性的同时提升全集群有效进度[[5]](https://www.usenix.org/conference/osdi21/presentation/qiao)。生产集群通常分层解耦：集群层用 Kueue 守住跨部门配额，作业层用 v1.37 可变 `minCount` 或弹性训练（[AI-05](./05-distributed-training-fault-tolerance.md)）吸收单作业扩缩，同队列内按 `WorkloadPriorityClass` 近似短作业优先。

## 第 4 章 · 优雅抢占、检查点盈亏边界与控制面抖动抑制

第 2 章说明无保护强杀会把共享收益打成负值；反过来，如果不加区分地让百卡主作业干等小作业慢速刷盘，同样会净亏 GPU 秒。本章把生命周期、盈亏公式与防震荡护栏一次算清。

### 4.1 强杀与优雅驱逐的生命周期：SIGTERM 宽限期与检查点协同

Kueue 抢占时先在受害 `Workload` 的 `.status.conditions` 写入 `type: Evicted, reason: Preempted` 与 `type: Preempted`（附抢占者 `UID` / `JobUID`），再挂起底层 Job 删除 Pod[[13]](https://kueue.sigs.k8s.io/docs/concepts/preemption/)。随后 `kubelet` 发送 `SIGTERM` 并启动 `terminationGracePeriodSeconds`（默认 30 s）倒计时[[22]](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)：训练进程捕获 `SIGTERM` 在步边界把权重与优化器状态刷入本地 NVMe/内存 staging 区后退出，GPU 即刻释放；超时未退则触发 `SIGKILL`，半成品检查点作废并回滚至上一份周期检查点。沿用 30 s 默认值易截断落盘，盲目拉到 600 s 又会拖垮等待中的大作业，宽限期需按规模比精确设界。

### 4.2 优雅等待的盈亏边界算术：$`t_{\text{save}}^*`$ 公式与规模比陷阱

设抢占者需 $`G_p`$ 卡、受害者持 $`G_v`$ 卡、平均未落盘进度 $`T_{\text{lost}} = T_{\text{ckpt}}/2`$、重启耗时 $`t_{\text{restart}}`$、优雅落盘耗时 $`t_{\text{save}}`$。在最坏 Gang 预留情形下，落盘期 $`t_{\text{save}}`$ 内受害者占 $`G_v`$ 卡刷盘，若 $`G_p > G_v`$ 则抢占者另有 $`G_p - G_v`$ 张已空卡干等凑整，全集群非产出物理卡总数为 $`G_v + \max(0, G_p - G_v) = \max(G_p, G_v)`$（不重复计入被争用的 $`\min(G_p, G_v)`$ 张卡）。强杀与优雅等待的全集群物理 GPU 秒损耗分别为：

$$L_{\text{hard}} = G_v (T_{\text{lost}} + t_{\text{restart}}), \qquad L_{\text{grace}} = \max(G_p, G_v)\, t_{\text{save}} + G_v t_{\text{restart}}$$

两端消去共有的 $`G_v t_{\text{restart}}`$，令 $`L_{\text{grace}} < L_{\text{hard}}`$ 并记规模比 $`R = G_p / G_v`$，解得优雅等待净赚 GPU 秒的盈亏上限：

$$t_{\text{save}}^* = \frac{G_v}{\max(G_p, G_v)} \cdot T_{\text{lost}} = \min\!\left(1,\; \frac{1}{R}\right) \cdot \frac{T_{\text{ckpt}}}{2}$$

`python3 calc/02.py` 给出的全梯度盈亏上限如下：

| 规模比 $`R = G_p / G_v`$（卡数示例） | $`T_{\text{ckpt}} = 30\text{ min}`$ | $`T_{\text{ckpt}} = 60\text{ min}`$ | $`T_{\text{ckpt}} = 120\text{ min}`$ |
|---|---:|---:|---:|
| 0.25×（8 卡抢 32 卡） | 900.0 s | 1,800.0 s | 3,600.0 s |
| 0.5×（16 卡抢 32 卡） | 900.0 s | 1,800.0 s | 3,600.0 s |
| 1.0×（32 卡抢 32 卡） | 900.0 s | 1,800.0 s | 3,600.0 s |
| 2.0×（64 卡抢 32 卡） | 450.0 s | 900.0 s | 1,800.0 s |
| 4.0×（128 卡抢 32 卡） | 225.0 s | 450.0 s | 900.0 s |
| 8.0×（64 卡抢 8 卡） | 112.5 s | 225.0 s | 450.0 s |
| 16.0×（128 卡抢 8 卡） | 56.25 s | 112.5 s | 225.0 s |

规律一目了然：当 $`R \le 1.0\times`$（小作业回收大作业或同规模互抢）时，落盘期并无额外空等卡，只要 $`t_{\text{save}} < T_{\text{ckpt}}/2`$（60 min 周期下 1,800.0 s）即净赚，同规模 90 s 优雅落盘单次净赚 15.20 GPU·h；一旦 $`R > 1`$，上限按 $`1/R`$ 急剧收窄——128 卡主作业回收 8 卡小借用者（$`16.0\times`$）时，60 min 周期盈亏边界收窄至 112.5 s，30 min 周期下仅余 56.25 s。因为 128 卡每多空转 1 分钟就烧掉 128 GPU·min，而 8 卡半小时未落盘进度仅值 240 GPU·min（$`240/128 = 1.875\text{ min} = 112.5\text{ s}`$）。落地时将两件事配套推进：高借用风险队列接入本地 NVMe/内存异步检查点将同步阶段压进 30–60 s（见 [AI-07](./07-checkpoint-orchestration-ettr.md)），并按队列规模比分级设置 `terminationGracePeriodSeconds`（小卡借用池封顶 90–120 s，大卡借用池设 180–300 s）。

![抢占者比受害者大 16 倍时，优雅等待边界收窄到 112.5 s](assets/02-gang-scheduling-quotas/fig-08.svg)

### 4.3 抢占级联、准入抖动与四道防震荡护栏

被驱逐作业若瞬间重排回队首，极易引发连锁回收并压垮控制面（[CTL-04](https://zyaochen.github.io/sre-control/04-oscillation-stability/)、[CTL-11](https://zyaochen.github.io/sre-control/11-k8s-control-plane-overload/)）。四道护栏掐断震荡：

1. **指数退避重排**：在 Kueue `waitForPodsReady.requeuingStrategy` 配 `backoffBaseSeconds: 60`、`backoffMaxSeconds: 3600`、`backoffLimitCount: 5` 与 `timestamp: Eviction`，阻断坏作业反复抢占重排。
2. **收窄跨队列借用抢占面**：借 `ClusterQueue.spec.preemption` 区分 `reclaimWithinCohort`、`withinClusterQueue` 与 Classic 模式专用的 `borrowWithinCohort.maxPriorityThreshold`（Kueue 三项默认值均为 `Never`，且 Fair Sharing 不支持 `borrowWithinCohort`），策略上建议仅在额定归队时跨队列驱逐。
3. **离散优先级分层与借出封顶**：把在线推理、预训练、精调与离线评估划入离散 `WorkloadPriorityClass`，核心队列设 `lendingLimit` 防借用穿透（[PLT-11](https://zyaochen.github.io/sre-platform/11-multi-tenancy-noisy-neighbors/)）。
4. **以抢占与驱逐速率作控制面主信号**：盯紧 `kueue_preempted_workloads_total`、`kueue_evicted_workloads_total`、`kueue_admission_cycle_preemption_skips`、`kueue_cluster_queue_weighted_share` 与 `kueue_pending_workloads`；无外部新提交而抢占率持续非零即疑似策略死循环。

## 第 5 章 · 典型故障与公开事故：公平抢占死循环、节点修复后永久搁浅与强杀倒挂

以下两起 2026 年上游社区的真实缺陷调查与一组算例推演，覆盖多卡型、层级队列与节点维护三类高频控制面故障。关于大型异构生产集群因碎片化导致数百张空卡搁浅的公开实证（Alibaba PAI Cluster H，NSDI '22 & ATC '23），已在 [AI-01](./01-gpu-pooling-fragmentation.md) 第 5.1 节完整拆解，此处不重复。

### 5.1 【公开事件·审计报告】Kueue Fair Sharing 无限抢占-再准入死循环（Issue #16666 与 #14543，2026 年 8–10 月）

2026 年 8–10 月，Kubernetes SIGs `kueue` 披露并修复了两起不同根因的 Fair Sharing 无限抢占循环。

第一起为多 ResourceFlavor 与层级 Cohort 下的抢占-再准入口径分歧（Issue #16666）。2026 年 10 月 5 日，用户在 Kubernetes `v1.34.11`、Kueue `v0.19.0` 报告了最小复现：根 Cohort 下两个子 Cohort 共享 `gpu-x` 与 `gpu-y`（共 24 张 GPU），所有队列设 `reclaimWithinCohort: Any`[[20]](https://github.com/kubernetes-sigs/kueue/issues/16666)：

| Cohort | ClusterQueue | `gpu-x` 额定 | `gpu-y` 额定 | 当前运行 Workload |
|---|---|---:|---:|---|
| Cohort A | `a-train` | 8 | 8 | `A1`（8 张 `gpu-x`） |
| Cohort B | `b-owner` | 8 | 0 | `Y1`（6 张 `gpu-y`，借自 A） |
| Cohort B | `b-inf` | 0 | 0 | `I1`、`I2`（各 4 张 `gpu-x`，借自 `b-owner`） |

新作业 `P`（4 张 `gpu-x`）抵达 `a-train` 时，`calc/02.py` 复算的两步决策闭合出死循环：

1. **抢占按全局多 Flavor DRS 判定**：接纳 `P` 后 A 借用 4 张 `gpu-x`，全局 `DRS(A+P) = 4/24 = 0.1667`（约 `0.17`）；B 失去 `I1` 后仍因 `Y1` 借用 6 张 `gpu-y`，`DRS(B-I1) = 6/24 = 0.2500`。因 `0.17 < 0.25`，抢占器驱逐 `I1`。
2. **再准入锦标赛仅看争用卡型翻盘**：`I1` 退回队列与 `P` 争夺 4 张 `gpu-x`。准入第一规则优先「在所请求卡型上不借用」的队列——B 合计有 8 张 `gpu-x` 额定，接回 `I1` 恰用 `8/8`（不借用 `gpu-x`），而 A 接纳 `P` 需借用 `gpu-x`。于是锦标赛不比 DRS 直接重新准入 `I1` 并跳过 `P`，集群回到原点，下一周期 `P` 再次驱逐 `I1`，无限循环。

2026 年 10 月 9 日合入的 PR #16738 在抢占候选阶段直接修剪「仅在非争用卡型上借用」的候选队列，统一了抢占与再准入的卡型口径。

![抢占按多 Flavor 总 DRS、再准入仅看争用卡型触发死循环](assets/02-gang-scheduling-quotas/fig-09.svg)

第二起为同队列回填抬高 DRS 引发非法跨队列抢占（Issue #14543）。2026 年 8 月 17 日，Kueue 维护者汇总了多名用户在真实集群遇到的 Fair Sharing 死循环（10 月 8 日关闭）[[19]](https://github.com/kubernetes-sigs/kueue/issues/14543)：筛选阶段将同 `ClusterQueue` 受害者计入拟驱逐集，暂时压低了抢占者 DRS 并放宽跨队列候选；随后的 `fillBackWorkloads` 精简掉部分同队列目标，导致抢占者 DRS 反弹，使最终跨队列驱逐违反 Fair Sharing 严格不等式，破坏无环反证法前提，诱发互抢或受害者立即重入。多卡型与层级 Cohort 开启 Fair Sharing 前需核验补丁版本，并对同作业短时重复 `Preempted` 设独立告警。

### 5.2 【公开事件·审计报告】Volcano v1.15.1 节点修复后 Gang 永久搁浅与 `Spec.Deserved` 静默失效（Issue #5805，2026 年 7–8 月）

2026 年 7 月 31 日，社区研究者在 Volcano `v1.15.1` 提交 Issue #5805，结合源码审阅与 4 节点 `kind` 集群（2 个节点配置模拟扩展资源 `example.com/gpu: 1`）活体复现，并于 8 月 1 日获社区成员独立复现确认[[21]](https://github.com/volcano-sh/volcano/issues/5805)。

一个 `minAvailable = 2` 的 Gang 作业正常运行后，某 GPU 节点因维护执行 `cordon` + `drain`，`worker-1` 被驱逐而 `worker-0` 仍在另一节点保持 `Running` 占卡。节点修复 `uncordon` 归队后，空出的卡位被同优先级无关作业（filler Pod）抢走，原 Gang 作业永久卡死在 `1/2` 残缺态，`worker-0` 空等 NCCL 同伴且默认安装零自愈路径。这是三重机制叠加的确定性结果：

1. **默认无抢占动作，且同优先级严格不可抢占**：Volcano 默认 `actions` 为 `"enqueue, allocate, backfill"`（无 `preempt` / `reclaim`）；即便手动开启，`priority.go` 要求抢占者优先级严格大于受害者，且默认 `gang` / `drf` 的 `enablePreemptable` 均为 `false`。
2. **`drf` 排序结构性压制残缺 Gang**：即便复现故意让残缺任务排队 28 s、晚于其创建的 filler 仅 16 s，残缺 Gang 依然落败——`drf.go` 的 `jobOrderFn` 按已分配主导份额升序排序，持有 1/2 GPU 的残缺作业份额大于 0，恒排在 0 份额新任务之后。
3. **`reclaim + Queue.Spec.Deserved` 在默认插件下静默失效**：配置 `gang-q`（`spec.deserved: {example.com/gpu: "2"}`, `weight: 10`）与 `filler-q`（`spec.deserved: "0"`, `weight: 1`）后，调度器 `-v=4` 日志输出：
   ```text
   proportion.go:350  Queue <gang-q>: deserved <..., example.com/gpu 1818.18, ...>, allocated <..., example.com/gpu 1000.00, ...>; Candidates total request <..., example.com/gpu 1000.00, ...>
   allocate.go:745    Queue <gang-q> is overused when considering task <gang-training-worker-1>, ignore it.
   ```
   源码确认默认 `proportion` 插件（`proportion.go`）从未读取 `Queue.Spec.Deserved`，而是按权重切分剩余容量 $`10/(10+1) \times 2 = 1.818`$ 卡（`1818.18` milli-GPU）`< 2` 卡，直接拒派 `worker-1`。补配 `Spec.Capability` 或切换为非默认的 `capacity` 插件后，PodGroup 才恢复 `RUNNINGS: 2 / MINMEMBER: 2`[[17]](https://volcano.sh/en/docs/queue/)。

维护者在 8 月 3–5 日回复中明确：`minAvailable` 仅约束初次准入而不提供运行期持续预留，需恢复完整 Gang 的作业应在 Job 策略中显式配置 `PodEvicted → RestartJob`。值班监控除 `Pending` 数外，还需直接巡检 `0 < running < minMember` 的残缺 PodGroup。

### 5.3 【示意】三租户潮汐池高频强杀导致有效算力跌穿硬隔离的退化推演

以下为按机制构造的示意场景，数字为算例（取自 `calc/02.py` 算例 2）。某 24 节点（192 卡）共享训练池将原硬隔离的预训练（CQ-A）、精调（CQ-B）、离线评估（CQ-C）（每队 64 卡，合计日产出 3,840.0 GPU·h / 83.33%）并入同一 192 卡 Cohort（借用上限 +32 卡），但沿用默认 30 s `terminationGracePeriodSeconds` 且未接入 `SIGTERM` 检查点，常规检查点周期 60 min、重启 4.0 min。

1. **上线假象**：开放借用后错峰需求填满 24 节点，GPU 分配率跳至 100.00%（4,608.0 GPU·h），报表表面增加 768.0 GPU·h/日。
2. **高频强杀倒挂**：自动化超参搜索与高优实验接入后，32 卡抢占频次从 4 次/日攀升至 48 次/日。30 s 宽限期截断落盘使每次驱逐退化为硬强杀（单次损 18.13 GPU·h），日损耗高达 870.40 GPU·h，集群净 Goodput 滑落至 3,737.6 GPU·h（81.11%），比硬隔离倒挂 -2.67%。
3. **止损与根治**：先收敛跨队列非额定抢占并设冷却将频次压回 12 次/日内，再在训练镜像封装 `SIGTERM` 90 s 本地 NVMe 异步检查点，按 $`t_{\text{save}}^*`$ 曲线放宽 `terminationGracePeriodSeconds` 至 120–180 s。单次损耗降至 2.93 GPU·h，12 次/日下净 Goodput 回升到 4,572.8 GPU·h（99.24%，净增硬隔离 +19.08%），即使突发 48 次/日仍保住 4,467.2 GPU·h（96.94%）。

## 第 6 章 · Runbook：Gang Scheduling 与多租户配额排障清单

以下 12 条检查项适用于 Kueue、Volcano 或 Kubernetes 原生 WAS（v1.37+）GPU 集群；容量与盈亏边界重算统一执行 `python3 calc/02.py`（收口后并入 `python3 tools/arith.py`）。Kueue 指标名对齐官方文档[[15]](https://kueue.sigs.k8s.io/docs/reference/metrics/)。

- [ ] **1. 捕获「Running 但零进度」的逐 Pod 死锁或残缺 Gang**：执行 `kubectl get podgroups -A` 并比对 `kubectl get workloads.kueue.x-k8s.io -A` 与实际 Running Pod 数。任意分布式作业持续 5 分钟满足 `0 < running_pods < minMember` 且 DCGM 算力利用率接近 0%，即判为互锁或搁浅，人工 suspend 较晚或较小一方释放卡位，并核查底层 Gang 插件是否启用。
- [ ] **2. 校验 Kueue `waitForPodsReady` 超时与退避**：检查 `kueue-controller-manager` ConfigMap。镜像预热池若 `timeout` 仍为默认 `30m`，收紧至 `5m–10m` 并配 `backoffBaseSeconds: 60`、`backoffMaxSeconds: 3600`、`backoffLimitCount: 5`。
- [ ] **3. 对账 Kueue 总额定配额与真实健康 GPU 数**：比对非 `Unschedulable` 且 `Ready=True` 节点的 `nvidia.com/gpu` 总数与 `sum(kueue_cluster_queue_nominal_quota{resource="nvidia.com/gpu"})`。声明配额高出健康卡数超 1 台整机（8 卡）时下调 Cohort 缓冲或隔离坏机配额。
- [ ] **4. 核验 Kubernetes v1.37 原生 WAS 门控与 API**：核对 `kube-apiserver`、`kube-controller-manager`、`kube-scheduler` 的 `--feature-gates=GenericWorkload=true`（v1.37 Beta 默认关闭），确认清单为 `scheduling.k8s.io/v1beta1` 且 `disruptionMode` 为 `all` / `single`。
- [ ] **5. 监测公平抢占速率与死循环信号**：PromQL 查 `sum by (preempting_cluster_queue) (increase(kueue_preempted_workloads_total[15m]))` 与 `sum by (cluster_queue, reason) (increase(kueue_evicted_workloads_total[15m]))`。单队列 15 分钟抢占超 6 次，或同 Workload 10 分钟内连续 2 次以上 `reason: Preempted`，先暂停冲突队列的 `reclaimWithinCohort`（Classic 模式同步核查 `borrowWithinCohort`）止血并核查 Issue #16666 / #14543 补丁。
- [ ] **6. 审计多卡型 Cohort 的跨 Flavor 误驱逐**：核对跨多 `ResourceFlavor` 的 `CohortTree` 及 `kueue_cluster_queue_weighted_share`、`kueue_cohort_weighted_share`。Kueue `v0.19.8` 及以下或 `v0.20.0–v0.20.1` 开启层级 Cohort + 多卡型 Fair Sharing 时，升级至含 PR #16738 及其回移补丁的版本（`v0.19.9+` / `v0.20.2+` / `v0.21.0+`），或按 GPU 代际拆 Cohort。
- [ ] **7. 审计 Volcano 队列插件与 `Spec.Deserved` 生效状态**：查 `volcano-scheduler-configmap` 的 `actions` 与 `tiers`。依赖 `Queue.Spec.Deserved` 回收份额时确认启用 `capacity` 插件而非默认 `proportion`；若保留 `proportion`，需为每个扩展资源配置 `Spec.Capability` 并开启 `reclaim`。
- [ ] **8. 为 Volcano 训练作业配置驱逐自愈策略**：核查生产 PyTorch / MPI `vcjob` 模板，确认声明 `PodEvicted → RestartJob` 策略，防止节点 `drain` 修复后残缺 Gang 被 `drf` 压在 0 份额新任务之后。
- [ ] **9. 排查单维 GPU 配额引发的多维隐性饥饿**：PromQL 对比 GPU 节点池 CPU、RAM 与 `nvidia.com/gpu` 请求占比。GPU 低于 60% 而 CPU 或 RAM 超 90% 时，检查 `ClusterQueue` `coveredResources` 是否漏纳 `cpu`、`memory` 与 RDMA 资源，将 ETL 迁出主池或纳入四维加权 DRF。
- [ ] **10. 按规模比 $`R`$ 校准优雅宽限期**：运行 `python3 calc/02.py` 核算最大规模比 $`R = G_p / G_v`$ 的 $`t_{\text{save}}^* = \min(1, 1/R)\cdot(T_{\text{ckpt}}/2)`$。小卡借用池（$`R \ge 8\times`$）将 `terminationGracePeriodSeconds` 封顶 90–180 s 并接入本地 NVMe 异步落盘；落盘慢于 $`t_{\text{save}}^*`$ 则缩短常规检查点或快速回滚。
- [ ] **11. 监控日抢占损耗占比防 Goodput 倒挂**：汇总 `sum(increase(kueue_preempted_workloads_total[24h]))` 折算浪费卡时；超过 Cohort 借用增量卡时 30% 时，排查宽限期截断、检查点过长或高优插队过频并开启冷却窗口。
- [ ] **12. 排查大作业队首饥饿**：PromQL 查 `histogram_quantile(0.95, sum by (le, cluster_queue) (rate(kueue_admission_wait_time_seconds_bucket[1h])))` 与 `kueue_pending_workloads{status="active"}`。16–32 节点大作业等待 P95 超 SLO 而小作业持续插队时，核查 Reservation / Preemption 留位机制，调高队列权重或划设独立 `nominalQuota` 与 `lendingLimit`。

## 延伸阅读

- 📎 [AI-01｜算力池化与调度｜GPU 算力池化、虚拟化与碎片算术：MIG、MPS、时间片与整卡装箱](./01-gpu-pooling-fragmentation.md)：单卡切片与整卡碎片如何造成配额视图与物理容量的投影失真。
- 📎 [AI-03｜算力池化与调度｜拓扑感知调度与异构集群：NVLink 域、Rail 对齐与多代 GPU 混跑](./03-topology-aware-placement.md)：在 Gang 放置上叠加 NVLink 域、Rail 对齐与多代混跑约束。
- 📎 [AI-04｜算力池化与调度｜潮汐弹性与训推混部：Spot GPU 回收、空闲算力回收与内存/PCIe 干扰隔离](./04-train-infer-colocation.md)：将 Cohort 借用延伸到 Spot 回收与训推跨池混部。
- 📎 [AI-07｜大规模训练运维｜检查点编排与有效训练时间算术：最优周期、异步持久化、恢复风暴与 ETTR 优化](./07-checkpoint-orchestration-ettr.md)：`SIGTERM` 90 s 优雅落盘的异步持久化管线与检查点周期优化。
- 📎 [SYS-14｜集群与混部｜Kubernetes 调度与拓扑对齐：打分流水线、CPU/Topology Manager 与调度吞吐](https://zyaochen.github.io/sre-system/14-k8s-scheduler-numa/)：`kube-scheduler` 扩展点与节点 NUMA 对齐机制。
- 📎 [PLT-11｜多集群平台｜多租户平台隔离与噪声邻居治理：APF 优先级公平、配额超卖、Namespace 边界与虚拟集群](https://zyaochen.github.io/sre-platform/11-multi-tenancy-noisy-neighbors/)：GPU 调度器之外的多租户隔离、APF 与超卖治理。
- 📎 [CTL-04｜控制论底座｜控制器振荡与稳定性：采样周期、PID 与积分饱和、抖动抑制与多控制器互扰](https://zyaochen.github.io/sre-control/04-oscillation-stability/)：抢占循环、迟滞冷却与多控制器互扰的控制论分析。
- 📎 [CTL-19｜算力与流量护栏｜训练作业控制：慢节点检测、Checkpoint 间隔的 Young/Daly 公式与自动重启预算](https://zyaochen.github.io/sre-control/19-training-job-control/)：将抢占驱逐与故障重启纳入训练步级控制环。

## 参考文献

[1] Ali Ghodsi, Matei Zaharia, Benjamin Hindman, Andy Konwinski, Scott Shenker, Ion Stoica. Dominant Resource Fairness: Fair Allocation of Multiple Resource Types. USENIX NSDI '11 (2011) [https://www.usenix.org/legacy/events/nsdi11/tech/techAbstracts.html#Ghodsi](https://www.usenix.org/legacy/events/nsdi11/tech/techAbstracts.html#Ghodsi)

[2] Myeongjae Jeon, Shivaram Venkataraman, Amar Phanishayee, Junjie Qian, Wencong Xiao, Fan Yang. Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads. USENIX ATC '19 (2019) [https://www.usenix.org/conference/atc19/presentation/jeon](https://www.usenix.org/conference/atc19/presentation/jeon)

[3] Qizhen Weng, Wencong Xiao, Yinghao Yu, Wei Wang, Cheng Wang, Jian He, Yong Li, Liping Zhang, Wei Lin, Yu Ding. MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters. USENIX NSDI '22 (2022) [https://www.usenix.org/conference/nsdi22/presentation/weng](https://www.usenix.org/conference/nsdi22/presentation/weng)

[4] Juncheng Gu, Mosharaf Chowdhury, Kang G. Shin, Yibo Zhu, Myeongjae Jeon, Junjie Qian, Hongqiang Liu, Chuanxiong Guo. Tiresias: A GPU Cluster Manager for Distributed Deep Learning. USENIX NSDI '19 (2019) [https://www.usenix.org/conference/nsdi19/presentation/gu](https://www.usenix.org/conference/nsdi19/presentation/gu)

[5] Aurick Qiao, Sang Keun Choe, Suhas Jayaram Subramanya, Willie Neiswanger, Qirong Ho, Hao Zhang, Gregory R. Ganger, Eric P. Xing. Pollux: Co-adaptive Cluster Scheduling for Goodput-Optimized Deep Learning. USENIX OSDI '21 (2021) [https://www.usenix.org/conference/osdi21/presentation/qiao](https://www.usenix.org/conference/osdi21/presentation/qiao)

[6] Kubernetes SIG Scheduling. KEP-4671: Gang Scheduling using Workload Object (2026) [https://github.com/kubernetes/enhancements/tree/master/keps/sig-scheduling/4671-gang-scheduling](https://github.com/kubernetes/enhancements/tree/master/keps/sig-scheduling/4671-gang-scheduling)

[7] Kubernetes Blog. Kubernetes v1.35: Introducing Workload Aware Scheduling (2025) [https://kubernetes.io/blog/2025/12/29/kubernetes-v1-35-introducing-workload-aware-scheduling/](https://kubernetes.io/blog/2025/12/29/kubernetes-v1-35-introducing-workload-aware-scheduling/)

[8] Antoni Zawodny, Bartosz Rejman, Heba Elayoty, Jon Huhn, Maciej Skoczeń, Maciej Wyrzuc, Matt Matejczyk. Kubernetes v1.37: Advancing Workload-Aware Scheduling. Kubernetes Blog (2026) [https://kubernetes.io/blog/2026/09/08/kubernetes-v1-37-advancing-workload-aware-scheduling/](https://kubernetes.io/blog/2026/09/08/kubernetes-v1-37-advancing-workload-aware-scheduling/)

[9] Kubernetes SIG Scheduling. Coscheduling Plugin based on PodGroup CRD (scheduler-plugins) (2026) [https://github.com/kubernetes-sigs/scheduler-plugins/blob/master/pkg/coscheduling/README.md](https://github.com/kubernetes-sigs/scheduler-plugins/blob/master/pkg/coscheduling/README.md)

[10] Kueue Authors. Cluster Queue — Kueue Documentation (2026) [https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)

[11] Kueue Authors. Cohort — Kueue Documentation (2026) [https://kueue.sigs.k8s.io/docs/concepts/cohort/](https://kueue.sigs.k8s.io/docs/concepts/cohort/)

[12] Kueue Authors. Fair Sharing — Kueue Documentation (2026) [https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/](https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/)

[13] Kueue Authors. Preemption — Kueue Documentation (2026) [https://kueue.sigs.k8s.io/docs/concepts/preemption/](https://kueue.sigs.k8s.io/docs/concepts/preemption/)

[14] Kueue Authors. Setup All-or-nothing with ready Pods — Kueue Documentation (2026) [https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)

[15] Kueue Authors. Prometheus Metrics — Kueue Documentation (2026) [https://kueue.sigs.k8s.io/docs/reference/metrics/](https://kueue.sigs.k8s.io/docs/reference/metrics/)

[16] Volcano Authors. Plugins and Actions — Volcano Documentation (2026) [https://volcano.sh/en/docs/plugins/](https://volcano.sh/en/docs/plugins/)

[17] Volcano Authors. Queue — Volcano Documentation (2026) [https://volcano.sh/en/docs/queue/](https://volcano.sh/en/docs/queue/)

[18] Volcano Authors. PodGroup — Volcano Documentation (2026) [https://volcano.sh/en/docs/podgroup/](https://volcano.sh/en/docs/podgroup/)

[19] Kueue Contributors. Issue #14543: FairSharing: infinite preemption loop. GitHub (2026) [https://github.com/kubernetes-sigs/kueue/issues/14543](https://github.com/kubernetes-sigs/kueue/issues/14543)

[20] Kueue Contributors. Issue #16666: Infinite preemption/admission loop with fair-share and hierarchical cohorts. GitHub (2026) [https://github.com/kubernetes-sigs/kueue/issues/16666](https://github.com/kubernetes-sigs/kueue/issues/16666)

[21] Volcano Contributors. Issue #5805: Gang-scheduled PodGroup can be permanently stuck below minAvailable after node remediation frees capacity. GitHub (2026) [https://github.com/volcano-sh/volcano/issues/5805](https://github.com/volcano-sh/volcano/issues/5805)

[22] Kubernetes Authors. Pod Lifecycle — Kubernetes Documentation (2026) [https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)

---

上一篇：[AI-01｜算力池化与调度｜GPU 算力池化、虚拟化与碎片算术：MIG、MPS、时间片与整卡装箱](./01-gpu-pooling-fragmentation.md) · [目录](./README.md) · 下一篇：[AI-03｜算力池化与调度｜拓扑感知调度与异构集群：NVLink 域、Rail 对齐与多代 GPU 混跑](./03-topology-aware-placement.md)
