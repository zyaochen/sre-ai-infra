/* ==========================================================================
   SRE-AI-Infra 手绘交互游乐场 · Modules
   8 个模块：GPU 碎片与 gang / KV cache 拼柟 / prefill/decode 拆分 /
   Checkpoint ETTR / Daly 最优间隔 / Speculative 接受率 / AI 单位经济 / AI 剧场。
   数字口径取自 calc/02,04,07,09,10,19,23 与正文。
   ========================================================================== */
(function () {
  "use strict";

  const PG = window.PG;
  const { appState, awardBadge } = PG;
  const {
    $, esc, f1, toneVar, mkRng, hashSeed,
    sketchLine, sketchArrow, sketchRect, sketchCircle, sketchZigzag, sketchSpeechBubble,
    svgText, measureApprox, formatTs, wrapSvg,
    renderStatusCard, renderExplainer,
    setCaption, setPlaybackUI, stopPlayback,
  } = PG;

  /* =========================================================================
     TAB 0: GPU 碎片与 Gang 调度（calc/02 deadlock_waste_example）
     ========================================================================= */

  const tabGang = {
    mode: "gang", // gang | deadlock
    clusterNodes: 6, gpusPerNode: 8, jobNodes: 4,
    held() { const hn = Math.floor(this.clusterNodes / 2); return { nodes: hn, gpus: hn * this.gpusPerNode }; },
    render() {
      const W = 780, H = 440;
      let svg = "";
      const dead = this.mode === "deadlock";
      const held = this.held();

      // cluster map 6 nodes × 8 GPUs
      const cols = 6, rows = 8, sw = 20, gap = 6, ox = 130, oy = 100;
      svg += svgText(ox, oy - 18, "6 node × 8 GPU 集群", { anchor: "start", size: 12, weight: 700, fill: "var(--ink)" });
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const x = ox + c * (sw + gap), y = oy + r * (sw + gap);
          let fill = "var(--green-fill)", stroke = "var(--green-stroke)";
          if (dead) {
            fill = (c < 3 ? "var(--red-fill)" : "var(--amber-fill)");
            stroke = (c < 3 ? "var(--red-stroke)" : "var(--amber-stroke)");
          } else {
            fill = (c < 4 ? "var(--blue-fill)" : "var(--paper-card)");
            stroke = (c < 4 ? "var(--blue-stroke)" : "var(--ink-muted)");
          }
          svg += sketchRect(x, y, sw, sw, { seed: `gn-${r}-${c}`, fill, stroke, width: 1.4 });
        }
      }
      svg += svgText(ox + cols * (sw + gap) + 16, oy + 30, dead ? "A/B 互相等着，谁也到不了 4 节点——整集群 0% progress" : "Gang 排成串行：Job A 跑完 4 节点 → Job B 跑 4 节点，剩 2 节点可回填", { anchor: "start", size: 11, weight: 700, fill: dead ? "var(--red-text)" : "var(--ink)" });

      const tot = this.clusterNodes * this.gpusPerNode;
      const deadWasted = this.clusterNodes * this.gpusPerNode; // 100%
      const gangEff = (2 * this.jobNodes * this.gpusPerNode * 2) / (tot * 4) * 100;
      svg += sketchRect(70, 300, W - 140, 128, { seed: "gn-card", fill: dead ? "var(--red-fill)" : "var(--green-fill)", stroke: "var(--ink)", width: 2, shadow: true });
      svg += svgText(94, 326, dead ? `per-Pod 调度死锁：Job A/B 各占 ${held.nodes} node (${held.gpus} GPU)，互相吃 4th node —— 集群 0% progress × ${((deadWasted * 4) / 60).toFixed(0)} GPU·min` : `Gang 调度：Job A 与 Job B 串行各跑 ${this.jobNodes} node，makespan 4h，有效利用率 ${gangEff.toFixed(0)}%`, { anchor: "start", size: 12, weight: 700, fill: "var(--ink)" });
      svg += svgText(94, 354, dead ? `Hold 着 32 GPU 但 0 训练应用——死锁的代价就是「占着员工不让干活」` : `剩 2 node（16 GPU）可回填小作业；Gang 不消除富余，但消除了互锁`, { anchor: "start", size: 11.5, fill: "var(--ink)" });
      svg += svgText(94, 382, dead ? "✗ 0% progress、24 GPU·h 毎 timeout、DDP/NCCL 血脱" : "✓ NCCL 能起来，所有节点都推一个任务——利用率与安全双双上来", { anchor: "start", size: 11.5, weight: 700, fill: dead ? "var(--red-text)" : "var(--green-text)" });

      $("stage-host").innerHTML = wrapSvg(W, H, svg);
      setCaption(
        dead
          ? "per-Pod 调度把 A/B 两个 4-node 作业拆到 3+3 node：两边互相等着第 4 个 node，NCCL 起不来——集群 0% progress。切到 Gang 看串行保证全部节点可用。"
          : "Gang 调度把整-GPU 需求打包调度：Job A 跑完 4 node、Job B 接着跑 4 node，被占 node 要么全有要么全无——消除互锁。剩 2 node 可以 回填。",
        dead
      );
      setPlaybackUI(0, 0, false);
      $("stage-title").textContent = "Gang 调度：全部到位 或 空板凳";
      $("stage-subtitle").textContent = "分布式训练的最小调度单元是整个 job 而不是单个 pod——拆开调度就是死锁";
      $("stage-header-extra").innerHTML = `<span class="stamp-badge" style="color:${dead ? "var(--red-stroke)" : "var(--green-stroke)"}">${dead ? "0%" : gangEff.toFixed(0) + "%"}</span>`;

      $("invariant-panel").innerHTML = renderStatusCard(
        dead ? "violated" : "ok",
        "GPU 利用",
        dead ? "0% progress" : `${gangEff.toFixed(0)}% 有效`,
        [
          { label: "集群 GPU", val: `${tot}`, cls: "blue" },
          { label: "Job GPU", val: `${this.jobNodes * this.gpusPerNode}`, cls: "amber" },
          { label: "模式", val: dead ? "per-Pod 拆分" : "Gang 串行", cls: dead ? "red" : "green" },
          { label: "有效利用", val: dead ? "0%" : `${gangEff.toFixed(0)}%`, cls: dead ? "red" : "green" },
        ]
      );

      $("controls-panel").innerHTML = `
        <div class="panel-heading"><span>调度方案</span></div>
        <div class="ctrl-group">
          <div class="seg-control">
            <button class="seg-btn ${dead ? "active red-active" : ""}" data-gn-m="deadlock" type="button">per-Pod 死锁</button>
            <button class="seg-btn ${!dead ? "active green-active" : ""}" data-gn-m="gang" type="button">Gang 串行</button>
          </div>
        </div>
        <div class="ctrl-group"><div class="ctrl-label"><span>Job 节点数 = <strong>${this.jobNodes}</strong> of ${this.clusterNodes} node 集群</span></div>
          <input class="ctrl-slider" type="range" min="2" max="5" step="1" value="${this.jobNodes}" data-gn="jobNodes" /></div>
      `;

      $("explainer-panel").innerHTML = renderExplainer(
        "为什么「调度」在 GPU 集群是个生死问题？",
        `<p>分布式训练（DDP/NCCL/jaxjust pjit）要求 job 的所有 rank 同时到位：互相等着小偷都能起不来。kube-scheduler 的默认 per-Pod 分片，在高负载集群里常常把多个大 job 拆到互相不足的碎片节点——每个都「占着资源、0 progress」。</p>
         <ul>
           <li><strong>本案</strong>：2 个 4-node 作业交错在 6-node 集群：每个持 24 GPU 都急着要另外一个节点 → 100% 浪费 24 GPU·h per timeout vs Gang 不浪费。</li>
           <li><strong>关键</strong>：调度或队列必须 knows 「job 是原子的」——一堆 pod ≠一个可以针对 gangsales；Volcano/ KubeRay/ Kueue/Coscheduling 都是为此设计。</li>
           <li><strong>处理</strong>：用了 Gang 还需要解决 Gang 相互间的「Hetereous-node 树状反资」碎片</li>
         </ul>`,
        "../02-gang-scheduling-quotas/",
        "AI-02 Gang 调度与 Quota"
      );

      $("controls-panel").querySelectorAll("[data-gn-m]").forEach((b) => {
        b.onclick = () => { this.mode = b.dataset.gnM; this.render(); };
      });
      $("controls-panel").querySelectorAll("[data-gn]").forEach((el) => {
        el.oninput = () => { this[el.dataset.gn] = Number(el.value); this.render(); };
      });
      if (!dead) awardBadge("gang_fixed");
    },
    next() {}, prev() {}, seek() {},
    reset() { stopPlayback(); this.mode = "gang"; this.clusterNodes = 6; this.gpusPerNode = 8; this.jobNodes = 4; this.render(); },
  };

  /* =========================================================================
     TAB 1: KV Cache 显存碎片（calc/09 llama31_70b_kv_capacity）
     ========================================================================= */

  const tabKv = {
    layers: 80, kvHeads: 8, headDim: 128, dtype: 2, // bf16
    kvBytes() { return 2 * this.layers * this.kvHeads * this.headDim * this.dtype; }, // 327,680B = 320KiB
    poolTokens(totGib) { return Math.floor(totGib * (1024 ** 3) / this.kvBytes()); },
    render() {
      const W = 780, H = 440;
      let svg = "";
      const kv = this.kvBytes();
      const gpuGib = 80;
      const usable = gpuGib * 0.9; // 90% budget
      const weightsGib = 140; // HF checkpoint bf16
      const kvAvail = 4 * usable - weightsGib;
      const poolT = Math.floor(kvAvail * (1024 ** 3) / kv);

      const lanes = [
        { icon: "📦", name: "4×H100 可用 HBM", val: `${4 * usable} GiB`, tone: "blue", x: 110 },
        { icon: "🏋", name: "Llama 3.1 70B BF16 权重", val: `${weightsGib} GiB`, tone: "purple", x: 330 },
        { icon: "🗄", name: "可用作 KV cache 的空间", val: `${kvAvail.toFixed(0)} GiB`, tone: "green", x: 550 },
      ];
      lanes.forEach((l, i) => {
        const h = [120, 80, 130][i];
        const y = 90 + i * 6;
        svg += sketchRect(l.x, y, 150, h, { seed: `kv-${i}`, fill: toneVar(l.tone, "fill"), stroke: toneVar(l.tone, "stroke"), width: 2, shadow: i === 2 });
        svg += svgText(l.x + 75, y + h / 2 - 4, l.icon, { size: 22 });
        svg += svgText(l.x + 75, y + h / 2 + 22, l.name, { size: 10, weight: 700, fill: "var(--ink)" });
        svg += svgText(l.x + 75, y + h + 18, l.val, { size: 12, mono: true, weight: 700, fill: toneVar(l.tone, "text") });
      });

      // KV per token
      svg += sketchRect(70, 360, W - 140, 72, { seed: "kv-card", fill: "var(--green-fill)", stroke: "var(--green-stroke)", width: 2, shadow: true });
      svg += svgText(94, 384, `Llama 3.1 70B：每 token KV cache = 2×L80×H8×D128×${this.dtype}B = ${(kv / 1024).toFixed(0)} KiB；4×H100 能装 ${(poolT / 1e6).toFixed(1)}M token`, { anchor: "start", size: 12, mono: true, weight: 700, fill: "var(--ink)" });
      svg += svgText(94, 410, `每 token 320KiB、30K token 会话 ≈9.6GiB KV；拼柟 KV 复用前缀才能用上非常限的 CoT/SFT 上下文`, { anchor: "start", size: 11, weight: 700, fill: "var(--green-text)" });

      $("stage-host").innerHTML = wrapSvg(W, H, svg);
      setCaption(
        `KV cache 的体积是还双密（K+V） × 层数 × KV 头数 × head dim × dtype，Llama 3.1 70B 每 token 吃 ${(kv / 1024).toFixed(0)}KiB：长上下文不是「token 数量」而是「KV 内存」。拼柟（prefix caching）把重复前缀的 KV 只留一份——在 multi-tenant 服务里是 4-8× 内存 liberations。`,
        false
      );
      setPlaybackUI(0, 0, false);
      $("stage-title").textContent = "KV cache：上下文不是「token」，是「内存」";
      $("stage-subtitle").textContent = "每 token KV 体积是双头×层×维×dtype——拼柟前缀能为 multi-tenant 释放 4-8×";
      $("stage-header-extra").innerHTML = `<span class="stamp-badge" style="color:var(--green-stroke)">${(poolT / 1e6).toFixed(1)}M tok</span>`;

      $("invariant-panel").innerHTML = renderStatusCard(
        "ok", "推理容量",
        `${(poolT / 1e6).toFixed(1)}M token 池`,
        [
          { label: "模型", val: "Llama 3.1 70B", cls: "blue" },
          { label: "权重 BF16", val: `${weightsGib} GiB`, cls: "purple" },
          { label: "每 token KV", val: `${(kv / 1024).toFixed(0)} KiB`, cls: "amber" },
          { label: "可用 KV 池", val: `${(poolT / 1e6).toFixed(1)}M tok`, cls: "green" },
        ]
      );

      $("controls-panel").innerHTML = `
        <div class="panel-heading"><span>KV 结构</span></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>dtype = <strong>${this.dtype === 2 ? "BF16 (2B)" : "FP8 (1B)"}</strong>·层数 ${this.layers}·kv-heads ${this.kvHeads}·head-dim ${this.headDim}</span></div>
          <input class="ctrl-slider" type="range" min="1" max="2" step="1" value="${this.dtype}" data-kv="dtype" /></div>
      `;

      $("explainer-panel").innerHTML = renderExplainer(
        "为什么 70B 模型「只在 4 卡上」不能都装下？",
        `<p>Llama 3.1 70B 权重 BF16 要 ~140GiB。4×H100 80GiB 总 HBM 320GiB 里去掉权重 140GiB + 各框架中阵 ~30GiB，剩下才是给 KV cache 的空间。KV cache 每 token ${(kv / 1024).toFixed(0)}KiB：4×H100 大约能装 ${(poolT / 1e6).toFixed(1)}M token。</p>
         <ul>
           <li><strong>大坝</strong>：长上下文（64K-128K）×多并发能把 KV 房量全吃下；P/D 拆分把 prefill 放在例用 KV 计算较大、context 较长的节点，decode 放在 decode 业本上</li>
           <li><strong>拼柟（prefix caching） </strong>：多个请求共享一个固定前缀（系统提示、few-shot、工具说明），他们的 KV 可以只存一份、被引用走—— 这是「免费的」多住提升</li>
           <li><strong>体积算式</strong>：$$\\text{KV/token} = 2 \\times L \\times H_\\mathrm{kv} \\times d_\\mathrm{head} \\times \\text{dtype}$$：FP8 可把 KV 包直接</li>
         </ul>`,
        "../09-inference-queueing-kv-memory/",
        "AI-09 推理队列与 KV 内存"
      );

      $("controls-panel").querySelectorAll("[data-kv]").forEach((el) => {
        el.oninput = () => { this[el.dataset.kv] = Number(el.value); this.render(); };
      });
      awardBadge("kv_pool");
    },
    next() {}, prev() {}, seek() {},
    reset() { stopPlayback(); this.layers = 80; this.kvHeads = 8; this.headDim = 128; this.dtype = 2; this.render(); },
  };

  /* =========================================================================
     TAB 2: prefill vs decode 拆分（calc/10 model_constants prefill vs decode）
     ========================================================================= */

  const tabPd = {
    sIn: 8000, mode: "split", // merged|split
    prefillMs() { return this.mode === "split" ? 630 : 4 * this.sIn / 8; },
    tpotMs() { return 15; }, // Llama 70B TP4 H100
    render() {
      const W = 780, H = 440;
      let svg = "";
      const prefill = this.prefillMs(), tpot = this.tpotMs();

      // Gantt: merged vs split
      svg += sketchRect(90, 90, W - 180, 90, { seed: "pd-m", fill: this.mode === "merged" ? "var(--red-fill)" : "var(--paper-card)", stroke: "var(--ink-muted)", width: 2 });
      svg += svgText(110, 116, "合并（merged）", { anchor: "start", size: 12, weight: 700, fill: "var(--ink)" });
      for (let i = 0; i < 3; i++) {
        svg += sketchRect(180 + i * 55, 130, 12, 30, { seed: `pd-m-p${i}`, fill: "var(--red-stroke)", stroke: "var(--ink)" });
        svg += sketchRect(195 + i * 55, 140, 6, 20, { seed: `pd-m-d${i}`, fill: "var(--blue-stroke)", stroke: "var(--ink)" });
      }
      svg += svgText(196, 170, "prefill 80% time、decode 与计算下分难解：TTFT 与 TPOT 同池抢码", { anchor: "start", size: 9.5, mono: true, fill: "var(--red-text)" });

      svg += sketchRect(90, 210, W - 180, 120, { seed: "pd-s", fill: this.mode === "split" ? "var(--green-fill)" : "var(--paper-card)", stroke: "var(--ink-muted)", width: 2 });
      svg += svgText(110, 236, "拆分（prefill/decode）", { anchor: "start", size: 12, weight: 700, fill: "var(--ink)" });
      for (let i = 0; i < 3; i++) {
        svg += sketchRect(180 + i * 90, 246, 20, 30, { seed: `pd-s-p${i}`, fill: "var(--red-stroke)", stroke: "var(--ink)" });
        svg += sketchRect(330 + i * 40, 250, 8, 20, { seed: `pd-s-d${i}`, fill: "var(--blue-stroke)", stroke: "var(--ink)" });
      }
      svg += svgText(196, 296, "prefill 池专注 TTFT（粗粒度计算）；decode 池专注 TPOT（银粒度访存）；各配 GPU 池与归比", { anchor: "start", size: 9.5, mono: true, fill: "var(--green-text)" });

      svg += sketchRect(70, 356, W - 140, 74, { seed: "pd-card", fill: this.mode === "split" ? "var(--green-fill)" : "var(--red-fill)", stroke: "var(--ink)", width: 2, shadow: true });
      svg += svgText(94, 382, `Llama 3.1 70B · TP4 H100 · ${this.sIn} token 输入：prefill ${prefill.toFixed(0)}ms / decode TPOT ${tpot}ms`, { anchor: "start", size: 12, mono: true, weight: 700, fill: "var(--ink)" });
      svg += svgText(94, 408, this.mode === "split" ? "拆分后：prefill 长尾文固定计算与 KV，decode 长尾文厚重访存——資源使用率都高" : "合并池里 prefill 与 decode 抢用同一 SM，TTFT 与 TPOT 互相拉高尾延", { anchor: "start", size: 11.5, weight: 700, fill: this.mode === "split" ? "var(--green-text)" : "var(--red-text)" });

      $("stage-host").innerHTML = wrapSvg(W, H, svg);
      setCaption(
        this.mode === "split"
          ? `prefill（${prefill.toFixed(0)}ms）与 decode（TPOT ${tpot}ms）解耦：prefill 吃 SM、decode 吃访存带宽——不拆分就互相分珒尾延迟。这就是 vLLM P/D、DistServe、Moonshot Prefill 池分家的原因。`
          : "看一下拆分怎么把 prefill 与 decode 从「同一池互抢 SM」拆出来成各持续高的池。",
        false
      );
      setPlaybackUI(0, 0, false);
      $("stage-title").textContent = "P/D 拆分：TTFT 与 TPOT 是两种学位";
      $("stage-subtitle").textContent = "prefill 是计算密集、decode 是访存密集——同池抢资源就互涨尾延迟";
      $("stage-header-extra").innerHTML = `<span class="stamp-badge" style="color:${this.mode === "split" ? "var(--green-stroke)" : "var(--red-stroke)"}">P+D = ${this.mode === "split" ? "拆" : "合"}</span>`;

      $("invariant-panel").innerHTML = renderStatusCard(
        "ok", "PI 拆分",
        this.mode === "split" ? "prefill/decode 拆池" : "合并互抢",
        [
          { label: "输入", val: `${this.sIn} tok`, cls: "blue" },
          { label: "prefill", val: `${prefill.toFixed(0)} ms`, cls: "red" },
          { label: "decode TPOT", val: `${tpot} ms`, cls: "blue" },
          { label: "模式", val: this.mode === "split" ? "拆分池" : "合并池", cls: this.mode === "split" ? "green" : "red" },
        ]
      );

      $("controls-panel").innerHTML = `
        <div class="panel-heading"><span>池结构</span></div>
        <div class="ctrl-group">
          <div class="seg-control">
            <button class="seg-btn ${this.mode === "merged" ? "active red-active" : ""}" data-pd-m="merged" type="button">合并（merged）</button>
            <button class="seg-btn ${this.mode === "split" ? "active green-active" : ""}" data-pd-m="split" type="button">拆分（prefill/decode）</button>
          </div>
        </div>
        <div class="ctrl-group"><div class="ctrl-label"><span>上下文 s_in = <strong>${(this.sIn / 1000).toFixed(0)}K</strong> token</span></div>
          <input class="ctrl-slider" type="range" min="1000" max="32000" step="1000" value="${this.sIn}" data-pd="sIn" /></div>
      `;

      $("explainer-panel").innerHTML = renderExplainer(
        "为什么「GPU 贡献一样」拆分远比合并快？",
        `<p>prefill 是计算密集（按 Tensor Core 算）、decode 是访存带宽密集（每步全体 KV 读）。让两类对方共用同一队列/GPU，TTFT（time to first token）与 TPOT（time per output token）互相拖尾，SM 都被「计算+访存同时争用」拍瞎，尾延迟超线性增长。</p>
         <ul>
           <li><strong>本案</strong>：Llama 3.1 70B TP4 H100、8K token 入、prefill ${prefill.toFixed(0)}ms（粗）、TPOT ${tpot}ms（银）——硬件型互岭不一样，分别用不同节点池效益最高。</li>
           <li><strong>産業</strong>：vLLM prefill/decode 解耦、Moonshot 専用 Prefill 池、DistServe/Splitwise 的 goodput 提升 2-5×.</li>
           <li><strong>交换</strong>：拆分后要在 P 时最终写赢走 KV 存到 D 节点；RDMA + Namespace 一致.</li>
         </ul>`,
        "../10-prefill-decode-disaggregation/",
        "AI-10 Prefill/Decode 拆分"
      );

      $("controls-panel").querySelectorAll("[data-pd]").forEach((el) => {
        el.oninput = () => { this[el.dataset.pd] = Number(el.value); this.render(); };
      });
      $("controls-panel").querySelectorAll("[data-pd-m]").forEach((b) => {
        b.onclick = () => { this.mode = b.dataset.pdM; this.render(); };
      });
      if (this.mode === "split") awardBadge("pd_split");
    },
    next() {}, prev() {}, seek() {},
    reset() { stopPlayback(); this.sIn = 8000; this.mode = "split"; this.render(); },
  };

  /* =========================================================================
     TAB 3: Checkpoint ETTR（calc/04 _exact_periodic_ettr）
     ========================================================================= */

  const tabEttr = {
    tauMin: 60, deltaMin: 2, restartMin: 6,
    mtbfMin: 30,
    wall() { const tc = this.tauMin + this.deltaMin; const x = tc / this.mtbfMin; return (this.mtbfMin + this.restartMin) * (Math.expm1 ? Math.exp(x) - 1 : Math.exp(x) - 1); },
    ettr() { if (this.mtbfMin < 1) return 0; const wall = (this.mtbfMin + this.restartMin) * (Math.exp((this.tauMin + this.deltaMin) / this.mtbfMin) - 1); if (wall <= 0) return 0; return this.tauMin / wall; },
    render() {
      const W = 780, H = 440;
      let svg = "";
      const ettr = this.ettr();

      // timeline of one cycle
      const x0 = 80, x1 = W - 40, y = 130;
      const tTot = this.tauMin + this.deltaMin + this.restartMin;
      const wTau = (this.tauMin / tTot) * (x1 - x0 - 60);
      const wDelta = (this.deltaMin / tTot) * (x1 - x0 - 60);
      const wRestart = (this.restartMin / tTot) * (x1 - x0 - 60);
      let px = x0;
      svg += sketchRect(px, y, wTau, 40, { seed: "ee-t", fill: "var(--green-fill)", stroke: "var(--green-stroke)", width: 2 });
      svg += svgText(px + wTau / 2, y + 24, `τ=${this.tauMin}m 计算`, { size: 10.5, mono: true, weight: 700, fill: "var(--green-text)" });
      px += wTau;
      svg += sketchRect(px, y, wDelta, 40, { seed: "ee-d", fill: "var(--amber-fill)", stroke: "var(--amber-stroke)", width: 2 });
      svg += svgText(px + wDelta / 2, y + 24, `δ=${this.deltaMin}m`, { size: 10, mono: true, weight: 700, fill: "var(--amber-text)" });
      px += wDelta;
      svg += sketchRect(px, y, wRestart, 40, { seed: "ee-r", fill: "var(--red-fill)", stroke: "var(--red-stroke)", width: 2 });
      svg += svgText(px + wRestart / 2, y + 24, `R=${this.restartMin}m`, { size: 10, mono: true, weight: 700, fill: "var(--red-text)" });

      // failures timeline
      svg += sketchLine(x0, y + 90, x1 - 30, y + 90, { seed: "ee-x", stroke: "var(--ink)", width: 2, single: true });
      const rng = mkRng(hashSeed("ettr"));
      for (let i = 0; i < 4; i++) {
        const fx = x0 + rng() * (x1 - x0 - 60);
        svg += sketchZigzag(fx - 10, y + 82, fx + 10, y + 98, { stroke: "var(--red-stroke)", width: 2 });
        svg += sketchCircle(fx, y + 78, 5, { seed: `ee-f-${i}`, fill: "var(--red-fill)", stroke: "var(--red-stroke)", width: 2 });
      }
      svg += svgText(x1 - 28, y + 90, `MTBF=${this.mtbfMin}m`, { anchor: "start", size: 10, mono: true, fill: "var(--red-stroke)" });

      svg += sketchRect(70, 240, W - 140, 118, { seed: "ee-card", fill: ettr < 0.5 ? "var(--red-fill)" : ettr < 0.8 ? "var(--amber-fill)" : "var(--green-fill)", stroke: "var(--ink)", width: 2, shadow: true });
      svg += svgText(94, 268, `τ=${this.tauMin}m 计算 + δ=${this.deltaMin}m 写盘 + R=${this.restartMin}m 重启 / MTBF=${this.mtbfMin}m：ETTR = ${(ettr * 100).toFixed(1)}%`, { anchor: "start", size: 12.5, mono: true, weight: 700, fill: "var(--ink)" });
      svg += svgText(94, 296, `每 cycle 需要（MTBF+R）× (e^((τ+δ)/MTBF) − 1) 的 wall-clock 才能完整跑出 τ 分钟应用——ETTR=计算/墙时间`, { anchor: "start", size: 11, fill: "var(--ink)" });
      svg += svgText(94, 324, ettr < 0.5 ? "✗ τ≈MTBF 时：写盘等捡算完，一故障就重来——把 τ 拉长或拉长 MTBF" : "✓ ETTR越高越好；τ 与 MTBF 的比例是关键", { anchor: "start", size: 11.5, weight: 700, fill: ettr < 0.5 ? "var(--red-text)" : "var(--green-text)" });

      $("stage-host").innerHTML = wrapSvg(W, H, svg);
      setCaption(
        `真实计算的「使用时间」不是你跑的 wall-clock：每个周期等捡「τ 计算 + δ 写盘 + 失败重启 R」全部过一遍，才能完整走完一个 τ。MTBF=${this.mtbfMin}min 下 τ=${this.tauMin} 你实际只有 ${(ettr * 100).toFixed(1)}%「有效训练时间」。拖 τ 与 MTBF 看房门的齿线。`,
        ettr < 0.5
      );
      setPlaybackUI(0, 0, false);
      $("stage-title").textContent = "Checkpoint ETTR：重启复浆不是费用";
      $("stage-subtitle").textContent = "ETTR = 有效计算 / 总墙时间——tau 与 MTBF 的比例决定你能不能跑赢故障";
      $("stage-header-extra").innerHTML = `<span class="stamp-badge" style="color:${ettr < 0.5 ? "var(--red-stroke)" : "var(--green-stroke)"}">${(ettr * 100).toFixed(0)}%</span>`;

      $("invariant-panel").innerHTML = renderStatusCard(
        ettr < 0.5 ? "violated" : ettr < 0.8 ? "warn" : "ok",
        "训练备灾",
        `ETTR ${(ettr * 100).toFixed(0)}%`,
        [
          { label: "τ 计算", val: `${this.tauMin} min`, cls: "green" },
          { label: "δ 写盘", val: `${this.deltaMin} min`, cls: "amber" },
          { label: "MTBF", val: `${this.mtbfMin} min`, cls: "red" },
          { label: "ETTR", val: `${(ettr * 100).toFixed(1)}%`, cls: ettr < 0.5 ? "red" : "green" },
        ]
      );

      $("controls-panel").innerHTML = `
        <div class="panel-heading"><span>周期参数</span></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>计算 τ = <strong>${this.tauMin}</strong> min · 写 δ = ${this.deltaMin} min</span></div>
          <input class="ctrl-slider" type="range" min="15" max="240" step="15" value="${this.tauMin}" data-ee="tauMin" /></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>故障 MTBF = <strong>${this.mtbfMin}</strong> min（30=Spot、720=on-demand）</span></div>
          <input class="ctrl-slider" type="range" min="15" max="720" step="15" value="${this.mtbfMin}" data-ee="mtbfMin" /></div>
      `;

      $("explainer-panel").innerHTML = renderExplainer(
        "为什么「90% 记在检查点」实际只好 40% 使用？",
        `<p>训练不是「完一点一点」：每 ckpt 周期都要「计算 τ + 写盘 δ」，故障就来了就重启 R 后重新跑这一段。所以 wall-clock 完一个 τ 分钟应用要付 （MTBF+R) × (e^((τ+δ)/MTBF) −1)。ETTR = τ / Wall，是「你的 GPU 有多少在做真实训练」。</p>
         <ul>
           <li><strong>本案</strong>：τ=60、δ=2、R=6、MTBF=30（Spot）：ETTR≈53%——一半 GPU 时间在「重启复浆」。</li>
           <li><strong>改善</strong>：Daly/Young 公式给一讲最合理的 τ；平时开 Spot 可以用「接通知 notice 提前 flush」把 ETTR 拉上 80%-90%。</li>
           <li><strong>限制</strong>：τ 不能太长（写盘太长）、也不能太短（写盘频度高）；MTBF一致决定了你过不起含密度。</li>
         </ul>`,
        "../07-checkpoint-orchestration-ettr/",
        "AI-07 Checkpoint 编排与 ETTR"
      );

      $("controls-panel").querySelectorAll("[data-ee]").forEach((el) => {
        el.oninput = () => { this[el.dataset.ee] = Number(el.value); this.render(); };
      });
      if (ettr < 0.4) awardBadge("ettr_low");
    },
    next() {}, prev() {}, seek() {},
    reset() { stopPlayback(); this.tauMin = 60; this.deltaMin = 2; this.restartMin = 6; this.mtbfMin = 30; this.render(); },
  };

  /* =========================================================================
     TAB 4: Daly 最优间隔（calc/07 young_interval + daly）
     ========================================================================= */

  const tabDaly = {
    deltaS: 120, mtbiS: 1800, // seconds
    young() { return Math.sqrt(2 * this.deltaS * this.mtbiS); },
    daly() { const r = Math.sqrt(this.deltaS / (2 * this.mtbiS)); return Math.sqrt(2 * this.deltaS * this.mtbiS) * (1 + r / 3 + (r * r) / 9) - this.deltaS; },
    render() {
      const W = 780, H = 440;
      let svg = "";
      const y = this.young(), d = this.daly();
      const x0 = 96, x1 = W - 40, yBot = 330;
      const bw = 140;
      const rows = [
        { label: "Young 一阶 √2δM", v: y, tone: "blue", x: x0 + 60 },
        { label: "Daly 修正 √2δM(1+r/3+r²/9)−δ", v: d, tone: "purple", x: x0 + 320 },
      ];
      const maxV = Math.max(y, d) * 1.2;
      rows.forEach((r, i) => {
        const h = (r.v / maxV) * 180;
        svg += sketchRect(r.x, yBot - h, bw, h, { seed: `dl-${i}`, fill: toneVar(r.tone, "fill"), stroke: toneVar(r.tone, "stroke"), width: 2, shadow: true });
        svg += svgText(r.x + bw / 2, yBot - h - 8, `${(r.v / 60).toFixed(0)} 分 (${(r.v).toFixed(0)}s)`, { size: 11.5, mono: true, weight: 700, fill: toneVar(r.tone, "text") });
        svg += svgText(r.x + bw / 2, yBot + 18, r.label, { size: 9.5, weight: 700, fill: "var(--ink)" });
      });

      svg += sketchRect(70, 362, W - 140, 74, { seed: "dl-card", fill: "var(--purple-fill)", stroke: "var(--purple-stroke)", width: 2, shadow: true });
      svg += svgText(94, 388, `写盘 δ=${this.deltaS}s · MTBI=${(this.mtbiS / 60).toFixed(0)} min：Young一阶 ${(y / 60).toFixed(0)} 分、Daly修正 ${(d / 60).toFixed(0)} 分 —— Daly更保守`, { anchor: "start", size: 12.5, mono: true, weight: 700, fill: "var(--ink)" });
      svg += svgText(94, 414, `公式「最能减少总白等 +总重作」：不是「 ckpt 多准不会错」，而是「错一次损失较小」`, { anchor: "start", size: 11, weight: 700, fill: "var(--purple-text)" });

      $("stage-host").innerHTML = wrapSvg(W, H, svg);
      setCaption(
        `Young (1974) 一阶 √2δM = ${(y / 60).toFixed(0)} 分；Daly (2006) 修正价 +${((d / y - 1) * 100).toFixed(0)}%：不是「多久写一次最好」，是「多频讲一次故障会白等 + ckpt 本身写盘多费」的平衡。拖 δ 和 M 看房线。`,
        false
      );
      setPlaybackUI(0, 0, false);
      $("stage-title").textContent = "Daly 最优间隔：故障与写盘的扳手";
      $("stage-subtitle").textContent = "太繁写盘等一点白作、太疏等一次之前的算就看浪费的错算；Daly 平衡两个代价";
      $("stage-header-extra").innerHTML = `<span class="stamp-badge" style="color:var(--purple-stroke)">${(d / 60).toFixed(0)} 分</span>`;

      $("invariant-panel").innerHTML = renderStatusCard(
        "ok", "检查点间隔",
        `Daly ${(d / 60).toFixed(0)} 分`,
        [
          { label: "δ 写盘", val: `${this.deltaS}s`, cls: "amber" },
          { label: "MTBI M", val: `${(this.mtbiS / 60).toFixed(0)} min`, cls: "blue" },
          { label: "Young", val: `${(y / 60).toFixed(0)} 分`, cls: "blue" },
          { label: "Daly", val: `${(d / 60).toFixed(0)} 分`, cls: "purple" },
        ]
      );

      $("controls-panel").innerHTML = `
        <div class="panel-heading"><span>写盘与故障</span></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>写盘 δ = <strong>${this.deltaS}</strong> s（60–600）</span></div>
          <input class="ctrl-slider" type="range" min="60" max="600" step="30" value="${this.deltaS}" data-dl="deltaS" /></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>MTBI M = <strong>${(this.mtbiS / 60).toFixed(0)}</strong> min</span></div>
          <input class="ctrl-slider" type="range" min="15" max="1440" step="15" value="${this.mtbiS / 60}" data-dl="mtbiMin" /></div>
      `;

      $("explainer-panel").innerHTML = renderExplainer(
        "为什么「越常写越安全」不是答案？",
        `<p>检查点写入本身费expensive（δ）；但如果间隔太长，一次故障丢失这间隔内所有计算（τ/2 均摊 ）。 Young 和 Daly 给出「错地一次就损失小」的间隔：写盘代价 + 失败平均重算代价的最小值。</p>
         <ul>
           <li><strong>Young (1974)</strong>：τ = √(2δM)，只考虑一阶（故障损失均摊低计、ckpt 代价低计）。</li>
           <li><strong>Daly (2006) </strong>：τ = Young × (1 + r/3 + r²/9) − δ，r=√(δ/2M)，更进一步考虑交错代价；Daly 给出更保守更准的值（低一点 ckpt 计作慢折扣）。</li>
           <li><strong>現代</strong>：异步写、共享 S3/DFE、incremental ckpt 把 δ 均摊下， 能让实际 τ 拉长 2-3×、MTBI 低的情况付出失利的预算降。</li>
         </ul>`,
        "../07-checkpoint-orchestration-ettr/",
        "AI-07 Checkpoint 编排与 ETTR"
      );

      $("controls-panel").querySelectorAll("[data-dl]").forEach((el) => {
        el.oninput = () => {
          if (el.dataset.dl === "mtbiMin") this.mtbiS = Number(el.value) * 60;
          else this[el.dataset.dl] = Number(el.value);
          this.render();
        };
      });
      awardBadge("daly_interval");
    },
    next() {}, prev() {}, seek() {},
    reset() { stopPlayback(); this.deltaS = 120; this.mtbiS = 1800; this.render(); },
  };

  /* =========================================================================
     TAB 5: Speculative 接受率（calc/23 theoretical_speedup）
     ========================================================================= */

  const tabSpec = {
    alpha: 0.78, k: 5, c: 0.05,
    expected() { return (1 - Math.pow(this.alpha, this.k + 1)) / (1 - this.alpha); },
    speedup() { return this.expected() / (this.k * this.c + 1); },
    render() {
      const W = 780, H = 440;
      let svg = "";
      const sp = this.speedup(), exp = this.expected();

      const x0 = 96, x1 = W - 40, yBot = 330, yTop = 60;
      const xOf = (k) => x0 + (k / 10) * (x1 - x0);
      svg += sketchLine(x0, yBot, x1, yBot, { seed: "sp-ax", stroke: "var(--ink)", width: 2, single: true });
      svg += svgText(x1, yBot + 20, "draft 深度 K →", { anchor: "end", size: 11, mono: true, fill: "var(--ink-muted)" });
      svg += sketchLine(x0, yBot, x0, yTop, { seed: "sp-ay", stroke: "var(--ink)", width: 2, single: true });
      svg += svgText(x0 - 8, yTop - 4, "speedup", { anchor: "end", size: 11, mono: true, fill: "var(--ink-muted)" });

      const maxS = 2.8;
      let prev = null;
      for (let k = 1; k <= 10; k++) {
        const e = (1 - Math.pow(this.alpha, k + 1)) / (1 - this.alpha);
        const s = e / (k * this.c + 1);
        const px = xOf(k), py = yBot - (s / maxS) * (yBot - yTop);
        if (prev) svg += sketchLine(prev[0], prev[1], px, py, { seed: `sp-${k}`, stroke: "var(--blue-stroke)", width: 2.6, single: true });
        prev = [px, py];
      }
      const mx = xOf(this.k), mv = (1 - Math.pow(this.alpha, this.k + 1)) / (1 - this.alpha);
      const msp = mv / (this.k * this.c + 1);
      const my = yBot - (msp / maxS) * (yBot - yTop);
      svg += sketchCircle(mx, my, 9, { seed: "sp-m", fill: "var(--blue-fill)", stroke: "var(--blue-stroke)", width: 2.4 });
      svg += svgText(mx + 12, my, `K=${this.k}：接受 ${this.alpha} → 每轮出 ${exp.toFixed(2)} tok ×${sp.toFixed(2)}`, { anchor: "start", size: 10.5, mono: true, weight: 700, fill: "var(--blue-stroke)" });

      svg += sketchRect(70, 358, W - 140, 74, { seed: "sp-card", fill: sp > 1.5 ? "var(--green-fill)" : "var(--amber-fill)", stroke: "var(--ink)", width: 2, shadow: true });
      svg += svgText(94, 384, `本轮炼出 ${exp.toFixed(2)} token：墙时间 = K×c(${this.k}×${this.c}) + verify(1) = ${(this.k * this.c + 1).toFixed(2)}x`, { anchor: "start", size: 12, mono: true, weight: 700, fill: "var(--ink)" });
      svg += svgText(94, 410, `速度提升 ×${sp.toFixed(2)}：α=0.78 是最恰当（每先出绝偶期同样多），K=5 和 c=0.05 合起来同收的`, { anchor: "start", size: 11.5, weight: 700, fill: sp > 1.5 ? "var(--green-text)" : "var(--amber-text)" });

      $("stage-host").innerHTML = wrapSvg(W, H, svg);
      setCaption(
        `Speculative decoding 让 draft 模型先出 K 个 token，目标模型一次用小代价 verify 后接受。接受率 α=${this.alpha}、K=${this.k}：speedup= E[accepted]/(K×c + verify)=${sp.toFixed(2)}×。把 α 高看能拉到多少。`,
        sp < 1
      );
      setPlaybackUI(0, 0, false);
      $("stage-title").textContent = "Speculative：小车预写，大车决断";
      $("stage-subtitle").textContent = "接受枚 （α）、K 与模型比不合 speedup——合通高先得低给回";
      $("stage-header-extra").innerHTML = `<span class="stamp-badge" style="color:${sp > 1.5 ? "var(--green-stroke)" : "var(--amber-stroke)"}">×${sp.toFixed(2)}</span>`;

      $("invariant-panel").innerHTML = renderStatusCard(
        sp > 1.5 ? "ok" : "warn",
        "Speculative speedup",
        `×${sp.toFixed(2)}`,
        [
          { label: "接受率 α", val: `${(this.alpha * 100).toFixed(0)}%`, cls: "blue" },
          { label: "draft K", val: `${this.k}`, cls: "blue" },
          { label: "模型成本 c/v", val: `${this.c} / 1`, cls: "amber" },
          { label: "speedup", val: `×${sp.toFixed(2)}`, cls: "green" },
        ]
      );

      $("controls-panel").innerHTML = `
        <div class="panel-heading"><span>Speculative 参数</span></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>接受率 α = <strong>${(this.alpha * 100).toFixed(0)}%</strong>（70-90% 是好区）</span></div>
          <input class="ctrl-slider" type="range" min="0.5" max="0.95" step="0.01" value="${this.alpha}" data-sp="alpha" /></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>draft 深度 K = <strong>${this.k}</strong></span></div>
          <input class="ctrl-slider" type="range" min="1" max="10" step="1" value="${this.k}" data-sp="k" /></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>draft/target 模型服本比 c = <strong>${this.c}</strong></span></div>
          <input class="ctrl-slider" type="range" min="0.02" max="0.3" step="0.01" value="${this.c}" data-sp="c" /></div>
      `;

      $("explainer-panel").innerHTML = renderExplainer(
        "为什么 draft 越快越好但不是「最准」？",
        `<p>speculative decoding 付「小模型 draft K 个 token」与「大模型一次verify」 的两种量：每场收 token = (1-α^(K+1))/(1-α)，墙时间 = K×c + verify。α 太低不值得，太高成本低； K 太高 draft 的花费用不完。</p>
         <ul>
           <li><strong>本案</strong>：α=0.78、K=5、c=0.05：每轮出 ${exp.toFixed(2)} tok，×${sp.toFixed(2)} speedup——和多费 5% 成本 拿到每到出 1 之期 6-8% 时间。</li>
           <li><strong>界线</strong>：α_min=0.62↓（α_0=0.78）时不莫及用 speculative；需用 CUSUM/SPRT 在运行时检测表征改变。</li>
           <li><strong>联合</strong>：拉长上下集结构 galvan joint P/D 拆的 decode 池，超长文是先只 draft ≤4。</li>
         </ul>`,
        "../23-speculative-decoding-sre/",
        "AI-23 Speculative Decoding SRE"
      );

      $("controls-panel").querySelectorAll("[data-sp]").forEach((el) => {
        el.oninput = () => { this[el.dataset.sp] = Number(el.value); this.render(); };
      });
      if (sp > 2.0) awardBadge("spec_speed");
    },
    next() {}, prev() {}, seek() {},
    reset() { stopPlayback(); this.alpha = 0.78; this.k = 5; this.c = 0.05; this.render(); },
  };

  /* =========================================================================
     TAB 6: AI 单位经济学（calc/19 utilization_trap_comparison）
     ========================================================================= */

  const tabFinops = {
    gpuUtil: 100, smActive: 8, goodputTokS: 610.75, costGpuHr: 6.88,
    costPerMTok() { return this.goodputTokS > 0 ? this.costGpuHr / (this.goodputTokS * 3600) * 1e6 : null; },
    render() {
      const W = 780, H = 440;
      let svg = "";
      const scenarios = [
        { name: "1/132 SM 空转微内核", util: 100, sm: 0.008, tok: 0, tone: "red" },
        { name: "NCCL spin-wait 掉队", util: 100, sm: 0.12, tok: 0, tone: "red" },
        { name: "小 batch B=8", util: 60, sm: 0.55, tok: 110, tone: "amber" },
        { name: "大 batch B=64", util: 95, sm: 0.92, tok: 610.75, tone: "green", active: true },
      ];
      const x0 = 96, x1 = W - 40, yB = 320;
      const bw = (x1 - x0) / scenarios.length / 1.6;
      scenarios.forEach((s, i) => {
        const x = x0 + i * ((x1 - x0) / scenarios.length) + 8;
        const costMT = s.tok > 0 ? 6.88 / (s.tok * 3600) * 1e6 : null;
        const h = s.tok > 0 ? (s.sm / 1) * 200 : 30;
        svg += sketchRect(x, yB - h, bw, h, { seed: `fn-${i}`, fill: toneVar(s.tone, "fill"), stroke: toneVar(s.tone, "stroke"), width: 2 });
        svg += svgText(x + bw / 2, yB - h - 8, costMT ? `$${costMT.toFixed(3)}/Mtok` : "∞", { size: 10.5, mono: 1, weight: 700, fill: toneVar(s.tone, "text") });
        svg += svgText(x + bw / 2, yB + 16, s.name, { size: 9, weight: 700, fill: "var(--ink)" });
        svg += svgText(x + bw / 2, yB + 32, `${s.util}% util / SM ${(s.sm * 100).toFixed(1)}%`, { size: 8.5, mono: true, fill: "var(--ink-muted)" });
      });

      const c = this.costPerMTok();
      svg += sketchRect(70, 356, W - 140, 76, { seed: "fn-card", fill: "var(--green-fill)", stroke: "var(--green-stroke)", width: 2, shadow: true });
      svg += svgText(94, 382, `大 batch：B=64 每 GPU ${this.goodputTokS} tok/s · H100 $${this.costGpuHr}/hr → 每 M token $${c.toFixed(3)}`, { anchor: "start", size: 12.5, mono: true, weight: 700, fill: "var(--ink)" });
      svg += svgText(94, 408, `GPU-Util 95% 但单位成本 4×差：NVML「至少 1 kernel 在跑」不是「资源有效的使用」`, { anchor: "start", size: 11.5, weight: 700, fill: "var(--green-text)" });

      $("stage-host").innerHTML = wrapSvg(W, H, svg);
      setCaption(
        `四种 nvidia-smi 都显示 GPU-Util 95%-100%的场景：空转微内核、NCCL spin-wait、小 batch、大 batch。单位成本从「∞」到 $${c.toFixed(3)}/Mtok——gpu util 是「有没有 kernel 在跑」不是「资源有没有被有效用」。`,
        false
      );
      setPlaybackUI(0, 0, false);
      $("stage-title").textContent = "GPU 使用率的骗视：util != 有效产出";
      $("stage-subtitle").textContent = "nvidia-smi 的 100% util 可能是 spin-wait，只有 goodput/成本才是「真实工作」";
      $("stage-header-extra").innerHTML = `<span class="stamp-badge" style="color:var(--green-stroke)">$${c.toFixed(3)}/Mtok</span>`;

      $("invariant-panel").innerHTML = renderStatusCard(
        "ok", "AI 单位经济",
        `$${c.toFixed(3)}/Mtok`,
        [
          { label: "单价", val: `$${this.costGpuHr}/GPU·h`, cls: "blue" },
          { label: "goodput", val: `${this.goodputTokS} tok/s`, cls: "green" },
          { label: "util 显示", val: `${this.gpuUtil}%`, cls: "amber" },
          { label: "SM active", val: `${(this.smActive).toFixed(0)}%`, cls: "red" },
        ]
      );

      $("controls-panel").innerHTML = `
        <div class="panel-heading"><span>有效产出</span></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>goodput = <strong>${this.goodputTokS}</strong> tok/s/GPU · 单价 ${this.costGpuHr}$/hr</span></div>
          <input class="ctrl-slider" type="range" min="50" max="1000" step="50" value="${this.goodputTokS}" data-fn="goodputTokS" /></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>每 M token 成本 = ${c ? `$${c.toFixed(3)}` : "∞"}</span></div></div>
      `;

      $("explainer-panel").innerHTML = renderExplainer(
        "为什么 GPU 都占满了还是「什么提交也没完」？",
        `<p>NVML GPU-Util 定义为「采样期间至少一个 kernel 在运行」——它会在空转（spin-wait）、微内核空控制环、NCCL 掉队都显示 100%。真正决定成本的是「SM 实际指令吞吐率」（DCGM profiling）与「每 GPU 每秒可以出的有效 token」。</p>
         <ul>
           <li><strong>本案</strong>：1/132 SM 空转微内核、NCCL 掉队等待、小 batch B=8 的 流量都显示 「Util 100%」——只有最后 B=64 的 SM 92% 与 610 tok/s 是真实有效工作。</li>
           <li><strong>成本</strong>：B=64 每 M token $0.0031 一下，小 batch 也许是十几倍、空转是「∞」—— 监控要抓 goodput/成本 而不是 GPU-Util。</li>
           <li><strong>举证</strong>：DCGM_PROF_SM_ACTIVE + FAN_ACTIVE + DRAM_ACTIVE + power_w；以 GPU/s token成本报配额（reserved/unreserved辅口）。</li>
         </ul>`,
        "../19-ai-finops-unit-economics/",
        "AI-19 AI FinOps 与单位经济"
      );

      $("controls-panel").querySelectorAll("[data-fn]").forEach((el) => {
        el.oninput = () => { this[el.dataset.fn] = Number(el.value); this.render(); };
      });
      awardBadge("finops_trap");
    },
    next() {}, prev() {}, seek() {},
    reset() { stopPlayback(); this.gpuUtil = 100; this.smActive = 8; this.goodputTokS = 610.75; this.costGpuHr = 6.88; this.render(); },
  };

  /* =========================================================================
     TAB 7: AI-Infra 时间剧场
     ========================================================================= */

  const tabTheater = {
    sel: 1,
    items: [
      { icon: "🧩", name: "Gang 调度", tab: 0, tone: "purple", line: "全部或全无" },
      { icon: "🗄", name: "KV cache 拼柟", tab: 1, tone: "red", line: "上下文是内存" },
      { icon: "⚖", name: "P/D 拆分", tab: 2, tone: "blue", line: "TTFT 与 TPOT 两学位" },
      { icon: "🔁", name: "ETTR 算", tab: 3, tone: "amber", line: "重启与故障的比率" },
      { icon: "⏱", name: "Daly 间隔", tab: 4, tone: "green", line: "写与等平衔" },
      { icon: "🚀", name: "Speculative", tab: 5, tone: "teal", line: "小预大断" },
      { icon: "💹", name: "AI 单位经济", tab: 6, tone: "blue", line: "Util != 产出" },
    ],
    render() {
      const W = 780, H = 460;
      let svg = "";
      const x0 = 80, x1 = W - 60, y = 130;
      svg += sketchLine(x0, y, x1, y, { seed: "ai-ax", stroke: "var(--ink)", width: 2.4, single: true });
      svg += sketchArrow(x1 - 20, y, x1, y, { seed: "ai-ax-a", stroke: "var(--ink)", width: 2, single: true });
      this.items.forEach((it, i) => {
        const x = x0 + (i / (this.items.length - 1)) * (x1 - x0);
        const up = i % 2 === 0;
        const yy = up ? y - 40 : y + 40;
        const active = i === this.sel;
        svg += sketchLine(x, y, x, yy + (up ? 10 : -10), { seed: `ai-t-${i}`, stroke: active ? toneVar(it.tone, "stroke") : "var(--paper-border)", width: active ? 2.6 : 1.6 });
        svg += sketchCircle(x, yy, active ? 17 : 12, { seed: `ai-c-${i}`, fill: active ? toneVar(it.tone, "fill") : "var(--paper-card)", stroke: toneVar(it.tone, "stroke"), width: active ? 2.6 : 2, shadow: active });
        svg += svgText(x, yy + 3, it.icon, { size: active ? 14 : 11 });
        svg += `<g class="svg-clickable" data-ai="${i}"><circle cx="${x}" cy="${yy}" r="22" fill="transparent"/></g>`;
        svg += svgText(x, yy + (up ? -24 : 24), it.name, { size: 10.5, weight: 700, fill: active ? toneVar(it.tone, "text") : "var(--ink-muted)" });
      });
      const m = this.items[this.sel];
      svg += sketchRect(80, 230, W - 160, 140, { seed: "ai-card", fill: toneVar(m.tone, "fill"), stroke: toneVar(m.tone, "stroke"), width: 2.4, shadow: true });
      svg += svgText(W / 2, 268, `${m.icon} ${m.name}`, { size: 20, hand: true, weight: 800, fill: toneVar(m.tone, "text") });
      svg += svgText(W / 2, 300, m.line, { size: 13, fill: "var(--ink)" });
      svg += svgText(W / 2, 332, "点上方里程碑切换，或下方按钮直达对应实验", { size: 11.5, mono: true, fill: toneVar(m.tone, "stroke") });
      svg += `<g><rect x="${W / 2 - 190}" y="${H - 42}" width="380" height="30" rx="8" fill="var(--paper-card)" stroke="${toneVar(m.tone, "stroke")}" stroke-width="2"/>`;
      svg += svgText(W / 2, H - 22, "七个 AI 基础设施课题：从调度到成本", { size: 12, weight: 700, fill: "var(--ink)" });
      svg += `</g>`;

      $("stage-host").innerHTML = wrapSvg(W, H, svg);
      setCaption(`选中「${m.name}」：${m.line}。`, "AI 基础设施的难点不在「GPU 在跑」，而在「被默认假设藏起来的并行、队列与成本结构」。");
      setPlaybackUI(0, 0, false);
      $("stage-title").textContent = "SRE-AI-Infra 时间剧场：从调度到成本";
      $("stage-subtitle").textContent = "Gang 拼片、KV 拼柟、P/D 拆、ETTR/Daly、Speculative 与单位经济";
      $("stage-header-extra").innerHTML = `<span class="stamp-badge" style="color:${toneVar(m.tone, "stroke")}">${m.name}</span>`;

      $("invariant-panel").innerHTML = renderStatusCard("ok", "AI 主线", "7 个实验",
        [
          { label: "当前选中", val: m.name, cls: m.tone },
          { label: "主线", val: m.line, cls: "" },
          { label: "直达实验", val: `Tab ${m.tab + 1}`, cls: "blue" },
        ]
      );

      $("controls-panel").innerHTML = `
        <div class="panel-heading"><span>进入实验</span></div>
        <div class="ctrl-group"><div class="btn-row">
          <button class="action-btn" data-ai-go="${m.tab}" type="button">打开「${esc(m.name)}」实验 →</button>
        </div></div>
        <div class="ctrl-group"><div class="ctrl-label"><span>点上方任一里程碑圆点切换选中</span></div></div>
      `;

      $("explainer-panel").innerHTML = renderExplainer(
        "为什么按「调度、KV、启动、产出」展开？",
        `<p>AI 基础设施是新入手方向：以 GPU 为中心，遇到了并行调度死锁（Gang）、动态空间分配（KV 拼柟）、prefill/decode 两学位之争、酒练 vs 推础的成本结构差异、投机算法的接受枚、以及单月开现成本的计算。</p>
         <ul>
           <li><strong>训练</strong>：Gang 调度 + ETTR/Daly 解决了分布式超额、重启、检查点；</li>
           <li><strong>推理</strong>：KV 拼柟 + P/D 拆分 加出有效内存与 SM 使用；</li>
           <li><strong>成本/性能</strong>：Speculative 的枚率与 AI FinOps 的单位经济学。</li>
         </ul>`,
        "../README/",
        "SRE-AI-Infra 全书地图"
      );

      $("stage-host").querySelectorAll("[data-ai]").forEach((g) => { g.onclick = () => { this.sel = Number(g.dataset.ai); this.render(); }; });
      $("controls-panel").querySelectorAll("[data-ai-go]").forEach((b) => { b.onclick = () => { PG.switchTab(Number(b.dataset.aiGo)); }; });
      awardBadge("ai_map");
    },
    next() { this.sel = (this.sel + 1) % this.items.length; this.render(); },
    prev() { this.sel = (this.sel - 1 + this.items.length) % this.items.length; this.render(); },
    seek(i) { this.sel = i % this.items.length; this.render(); },
    reset() { stopPlayback(); this.sel = 1; this.render(); },
  };

  /* -- Badges & boot ----------------------------------------------------------- */


  /* =========================================================================
     TAB 09: 前沿新章交互实验台（数字口径 100% 取自对应章节 calc/NN.py 实跑）
     ========================================================================= */
  const FRONTIER_SCENARIOS = [
  {
    "id": "ai28",
    "chapter": "AI-28",
    "href": "../28-moe-ep-routing-all2all/",
    "name": "MoE EP=64 Zipf 路由倾斜负载倍率（calc/28.py）",
    "xLabel": "Zipf 专家路由倾斜指数 α",
    "yLabel": "最热 Rank / 均值负载比 (×)",
    "xMin": 0.0,
    "xMax": 1.2,
    "xStep": 0.2,
    "xDefault": 0.8,
    "critX": 0.6,
    "critNote": "α=0.6 已达 3.76×",
    "riskName": "EP=64 无冗余负载比 (×)",
    "safeName": "EP=8 域内 LPT 调度 (×)",
    "xs": [
      0.0,
      0.4,
      0.6,
      0.8,
      1.0,
      1.2
    ],
    "riskYs": [
      1.0,
      2.17,
      3.76,
      6.64,
      8.68,
      9.0
    ],
    "safeYs": [
      1.0,
      1.02,
      1.04,
      1.1,
      1.18,
      1.11
    ],
    "unit": "×",
    "blurb": "E=256 top-8（DeepSeek-V3 口径）：EP=64 在 α=0.8 时最热 Rank 负载冲至均值 6.64 倍（α=1.2 达 9.00×），拖死 All-to-All 屏障。"
  },
  {
    "id": "ai29",
    "chapter": "AI-29",
    "href": "../29-rl-posttrain-rollout-sre/",
    "name": "RL 后训练重尾 CoT 同步 Rollout 气泡（calc/29.py）",
    "xLabel": "Batch 序列规模 N",
    "yLabel": "GPU 空等气泡占比 (%)",
    "xMin": 128,
    "xMax": 4096,
    "xStep": 128,
    "xDefault": 1024,
    "critX": 512,
    "critNote": "N≥512 气泡突破 74%",
    "riskName": "锁步同步气泡 (%)",
    "safeName": "Continuous Batching 气泡 (%)",
    "xs": [
      128,
      256,
      512,
      1024,
      2048,
      4096
    ],
    "riskYs": [
      85.4,
      88.0,
      89.6,
      90.3,
      90.5,
      90.5
    ],
    "safeYs": [
      65.6,
      71.3,
      74.7,
      76.5,
      77.2,
      77.6
    ],
    "unit": "%",
    "blurb": "长尾 CoT（P99=17.7K 是均值 5.69 倍）：N=1024 时纯同步 FIFO 气泡达 76.5%（有效算力仅 23.5%），需异步流式解耦。"
  }
];

  function interpSeries(xs, ys, x) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    for (let i = 0; i < xs.length - 1; i++) {
      if (x >= xs[i] && x <= xs[i + 1]) {
        const t = (x - xs[i]) / (xs[i + 1] - xs[i]);
        return ys[i] + t * (ys[i + 1] - ys[i]);
      }
    }
    return ys[ys.length - 1];
  }

  const tabFrontier = {
    scenIdx: 0,
    x: FRONTIER_SCENARIOS[0].xDefault,
    render() {
      const s = FRONTIER_SCENARIOS[this.scenIdx % FRONTIER_SCENARIOS.length];
      if (this.x < s.xMin || this.x > s.xMax) this.x = s.xDefault;
      const W = 780, H = 430;
      const x0 = 74, x1 = W - 46, y0 = 64, y1 = 286;
      const allYs = [...s.riskYs, ...s.safeYs];
      const minY = Math.min(0, ...allYs);
      const maxY = Math.max(...allYs) * 1.12 || 1;
      const px = (xv) => x0 + ((xv - s.xMin) / (s.xMax - s.xMin)) * (x1 - x0);
      const py = (yv) => y1 - ((yv - minY) / (maxY - minY)) * (y1 - y0);

      let svg = "";
      svg += svgText(W / 2, 24, `${s.chapter} · ${s.name}`, { size: 13.5, weight: 800, fill: "var(--ink)" });
      svg += sketchLine(x0, y1, x1, y1, { seed: `fr-ax-${s.id}`, stroke: "var(--ink)", width: 2, single: true });
      svg += sketchLine(x0, y1, x0, y0, { seed: `fr-ay-${s.id}`, stroke: "var(--ink)", width: 2, single: true });
      svg += svgText(x0 - 10, y0 - 6, s.yLabel, { size: 10, mono: true, fill: "var(--ink-muted)", anchor: "end" });
      svg += svgText((x0 + x1) / 2, y1 + 24, s.xLabel, { size: 10.5, mono: true, fill: "var(--ink-muted)" });

      // 临界参考虚线（不用 sketchZigzag，用标准虚线 + 圆点）
      const cx = px(s.critX);
      svg += sketchLine(cx, y1, cx, y0, { seed: `fr-cr-${s.id}`, stroke: "var(--amber-stroke)", width: 1.8, dashed: "6 4", single: true });
      svg += svgText(Math.min(x1 - 54, Math.max(x0 + 54, cx)), y0 + 10, s.critNote, { size: 10, mono: true, weight: 700, fill: "var(--amber-text)" });

      // 风险曲线（红）与稳态/治理曲线（绿）
      for (let i = 0; i < s.xs.length - 1; i++) {
        svg += sketchLine(px(s.xs[i]), py(s.riskYs[i]), px(s.xs[i + 1]), py(s.riskYs[i + 1]), { seed: `fr-r-${s.id}-${i}`, stroke: "var(--red-stroke)", width: 2.8 });
        svg += sketchLine(px(s.xs[i]), py(s.safeYs[i]), px(s.xs[i + 1]), py(s.safeYs[i + 1]), { seed: `fr-g-${s.id}-${i}`, stroke: "var(--green-stroke)", width: 2.4, dashed: "6 4" });
      }
      const curRisk = interpSeries(s.xs, s.riskYs, this.x);
      const curSafe = interpSeries(s.xs, s.safeYs, this.x);
      const curPx = px(this.x);
      svg += sketchLine(curPx, y1, curPx, y0, { seed: `fr-cur-${s.id}`, stroke: "var(--blue-stroke)", width: 2, dashed: "4 4", single: true });
      svg += sketchCircle(curPx, py(curRisk), 7, { seed: `fr-pr-${s.id}`, fill: "var(--red-fill)", stroke: "var(--red-stroke)", width: 2.4, shadow: true });
      svg += sketchCircle(curPx, py(curSafe), 6, { seed: `fr-pg-${s.id}`, fill: "var(--green-fill)", stroke: "var(--green-stroke)", width: 2.2 });

      // 图例 + 底栏判词
      svg += sketchLine(x0 + 10, y1 + 48, x0 + 38, y1 + 48, { seed: `fr-lr-${s.id}`, stroke: "var(--red-stroke)", width: 2.8, single: true });
      svg += svgText(x0 + 46, y1 + 52, `${s.riskName}: ${curRisk.toFixed(2)}${s.unit}`, { size: 10.5, mono: true, fill: "var(--red-text)", anchor: "start" });
      svg += sketchLine(W / 2 + 10, y1 + 48, W / 2 + 38, y1 + 48, { seed: `fr-lg-${s.id}`, stroke: "var(--green-stroke)", width: 2.4, dashed: "5 3", single: true });
      svg += svgText(W / 2 + 46, y1 + 52, `${s.safeName}: ${curSafe.toFixed(2)}${s.unit}`, { size: 10.5, mono: true, fill: "var(--green-text)", anchor: "start" });

      const crossed = this.x >= s.critX;
      svg += sketchRect(x0, y1 + 72, x1 - x0, 44, {
        seed: `fr-box-${s.id}`,
        fill: crossed ? "var(--red-fill)" : "var(--green-fill)",
        stroke: crossed ? "var(--red-stroke)" : "var(--green-stroke)",
        width: 1.8, shadow: true, rx: 8,
      });
      svg += svgText((x0 + x1) / 2, y1 + 98, crossed ? `⚠ 参数 ${this.x} 已跨过临界区（${s.critNote}）· 对比红/绿曲线落差` : `✓ 参数 ${this.x} 尚处安全区 · 继续向右拖动可触发临界拐点`, {
        size: 11.5, weight: 800, fill: crossed ? "var(--red-text)" : "var(--green-text)",
      });

      $("stage-host").innerHTML = wrapSvg(W, H, svg);
      setCaption(s.blurb, crossed);
      setPlaybackUI(0, 0, false);
      $("stage-title").textContent = `${s.chapter} · ${s.name}`;
      $("stage-subtitle").textContent = "前沿补篇可拖参数实验室 · 红线无治理 vs 绿线护栏口径（全部源自 calc/ 实算）";
      $("stage-header-extra").innerHTML = `<span class="stamp-badge" style="color:${crossed ? "var(--red-stroke)" : "var(--green-stroke)"}">${s.chapter}</span>`;

      $("invariant-panel").innerHTML = renderStatusCard(
        crossed ? "violated" : "ok",
        crossed ? "已跨临界拐点" : "处于稳态安全区",
        `${s.chapter} · x=${this.x}`,
        [
          { label: s.riskName, val: `${curRisk.toFixed(2)}${s.unit}`, cls: "red" },
          { label: s.safeName, val: `${curSafe.toFixed(2)}${s.unit}`, cls: "green" },
          { label: "临界阈值", val: s.critNote, cls: "blue" },
        ]
      );
      if (crossed) awardBadge("frontier_lab");

      const scenButtons = FRONTIER_SCENARIOS.length > 1
        ? `<div class="ctrl-group"><div class="ctrl-label"><span>切换前沿新章场景</span></div><div class="seg-control">${FRONTIER_SCENARIOS.map((sc, i) => `<button class="seg-btn ${i === this.scenIdx ? "active" : ""}" data-fr-sc="${i}" type="button">${esc(sc.chapter)}</button>`).join("")}</div></div>`
        : "";
      $("controls-panel").innerHTML = `
        <div class="panel-heading"><span>前沿新章参数调节</span></div>
        ${scenButtons}
        <div class="ctrl-group">
          <div class="ctrl-label"><span>${esc(s.xLabel)} = <strong>${this.x}</strong></span></div>
          <input type="range" id="fr-slider" min="${s.xMin}" max="${s.xMax}" step="${s.xStep}" value="${this.x}" style="width:100%" />
        </div>
      `;
      $("controls-panel").querySelectorAll("[data-fr-sc]").forEach((b) => {
        b.onclick = () => {
          this.scenIdx = Number(b.dataset.frSc);
          this.x = FRONTIER_SCENARIOS[this.scenIdx].xDefault;
          this.render();
        };
      });
      const sl = $("fr-slider");
      if (sl) sl.oninput = () => { this.x = Number(sl.value); this.render(); };

      $("explainer-panel").innerHTML = renderExplainer(
        `${s.chapter} 为什么必须用定量曲线卡红线？`,
        `<p>${esc(s.blurb)}</p>`,
        s.href,
        `阅读 ${s.chapter} 完整正文章节`
      );
    },
    next() { stopPlayback(); },
    prev() { stopPlayback(); },
    seek() {},
    reset() {
      const s = FRONTIER_SCENARIOS[this.scenIdx % FRONTIER_SCENARIOS.length];
      this.x = s.xDefault;
      this.render();
    },
  };

  const BADGES = {
    gang_fixed: { icon: "🧩", name: "Gang 消死锁", desc: "切到 Gang 看 0% → 有效利用" },
    kv_pool: { icon: "🗄", name: "KV 池算过", desc: "算出 4×H100 Llama 70B 能装的 token 上限" },
    pd_split: { icon: "⚖", name: "拆分选池", desc: "在 P/D 拆分上看 TTFT 与 TPOT 的不同质性" },
    ettr_low: { icon: "🔁", name: "ETTR 低", desc: "让 ETTR < 40%看故障重启复浆" },
    daly_interval: { icon: "⏱", name: "Daly 最优", desc: "看见青年与 Daly 的最优间隔不同" },
    spec_speed: { icon: "🚀", name: "Speculative 2×", desc: "把接受率 · 深度 · 拖到 2× speedup" },
    finops_trap: { icon: "💹", name: "util 骗视", desc: "看出 GPU-Util 与「每 token 成本」的背离" },
    ai_map: { icon: "🗺", name: "AI 地图", desc: "打开 AI-Infra 时间剧场看全书结构" },
    frontier_lab: { icon: "🤖", name: "MoE & RL 通关", desc: "在 AI-28/29 前沿实验台复现专家倾斜或 Rollout 气泡" },
  };

  const TABS = [tabGang, tabKv, tabPd, tabEttr, tabDaly, tabSpec, tabFinops, tabTheater, tabFrontier];

  const TAB_STATE_FIELDS = {
    0: ["mode", "jobNodes"],
    1: ["layers", "kvHeads", "headDim", "dtype"],
    2: ["sIn", "mode"],
    3: ["tauMin", "deltaMin", "restartMin", "mtbfMin"],
    4: ["deltaS", "mtbiS"],
    5: ["alpha", "k", "c"],
    6: ["goodputTokS", "costGpuHr"],
    7: ["sel"],
    8: ["scenIdx", "x"],
  };

  PG.boot({
    book: { slug: "sre-ai-infra", title: "SRE-AI-Infra", siteTitle: "SRE-AI-Infra", home: "../" },
    tabs: TABS,
    badges: BADGES,
    stateFields: TAB_STATE_FIELDS,
  });
})();
