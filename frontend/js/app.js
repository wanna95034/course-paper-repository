/* KGQA-Hybrid Frontend Application (Zero-CDN ECharts + FastAPI Integration) */

const state = {
  presets: null,
  compareData: null,
  charts: {},
  loadedTabs: new Set(["workbench"]),
};

function getChart(id) {
  const dom = document.getElementById(id);
  if (!dom) return null;
  if (!state.charts[id]) {
    state.charts[id] = echarts.init(dom);
  }
  return state.charts[id];
}

window.addEventListener("resize", () => {
  Object.values(state.charts).forEach((c) => c && c.resize());
});

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    if (!state.loadedTabs.has(tab)) {
      state.loadedTabs.add(tab);
      if (tab === "calibration") loadCalibrationView();
      if (tab === "experiments") loadExperimentsView();
    }
    setTimeout(() => Object.values(state.charts).forEach((c) => c && c.resize()), 60);
  });
});

async function initApp() {
  try {
    const health = await fetch("/api/health").then((r) => r.json());
    const g = health.graph;
    const m = health.modules;
    const extra = g.demo_evidence_docs ? `+${g.demo_evidence_docs}` : "";
    document.getElementById("health-pill").textContent =
      `图谱 ${g.num_entities} 实体 / ${g.num_triples} 三元组 / ${g.num_evidence_docs}${extra} 证据 | ` +
      `LLM:${m.llm_configured ? "在线" : "离线"} · NLI:${m.verifier_loaded ? "就绪" : "轻模式"}`;
  } catch (e) {
    document.getElementById("health-pill").textContent = "后台连接失败";
  }

  const presets = await fetch("/api/presets").then((r) => r.json());
  state.presets = presets;

  // Render QA presets
  const qaBar = document.getElementById("qa-presets");
  qaBar.innerHTML = "";
  presets.qa_presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.className = "preset-chip";
    btn.title = p.desc;
    btn.textContent = `[${p.tag}] ${p.question.slice(0, 26)}${p.question.length > 26 ? "…" : ""}`;
    btn.onclick = () => {
      document.getElementById("qa-input").value = p.question;
      document.getElementById("opt-noise").value = Number(p.noise_ratio).toFixed(1);
      runQA();
    };
    qaBar.appendChild(btn);
  });

  // Render Compare presets
  const sel = document.getElementById("compare-preset-select");
  sel.innerHTML = presets.compare_presets.map((p, idx) => `<option value="${idx}">${p.label}</option>`).join("");
  document.getElementById("qa-input").value = presets.qa_presets[0].question;

  // Optional query params for reproducible demo/screenshot capture: ?preset=0&autorun=1&use_llm=0
  const params = new URLSearchParams(window.location.search);
  const tabParam = params.get("tab");
  if (tabParam) {
    const tabBtn = document.querySelector(`.tab-btn[data-tab="${tabParam}"]`);
    if (tabBtn) tabBtn.click();
  }
  if (params.has("use_llm")) {
    document.getElementById("opt-llm").checked = params.get("use_llm") !== "0";
  }
  const presetParam = params.get("preset");
  if (presetParam !== null && presets.qa_presets[Number(presetParam)]) {
    const p = presets.qa_presets[Number(presetParam)];
    document.getElementById("qa-input").value = p.question;
    document.getElementById("opt-noise").value = Number(p.noise_ratio).toFixed(1);
  }
  if (params.get("autorun") === "1") {
    await runQA();
  }
}

async function runQA() {
  const question = document.getElementById("qa-input").value.trim();
  if (!question) return;
  const loadEl = document.getElementById("qa-loading");
  const resEl = document.getElementById("qa-result");
  loadEl.classList.remove("hidden");

  const payload = {
    question,
    engine_name: document.getElementById("opt-engine").value,
    budget: 100,
    use_calibration: document.getElementById("opt-calibration").checked,
    use_reranker: document.getElementById("opt-reranker").checked,
    use_verifier: document.getElementById("opt-verifier").checked,
    use_llm: document.getElementById("opt-llm").checked,
    noise_ratio: parseFloat(document.getElementById("opt-noise").value) || 0.0,
  };

  try {
    const data = await fetch("/api/qa/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => r.json());
    renderQAResult(data);
    resEl.classList.remove("hidden");
  } finally {
    loadEl.classList.add("hidden");
  }
}

function renderQAResult(data) {
  // Hero Answer + Badges
  document.getElementById("final-answer-text").textContent = data.final_answer;
  const badges = [];
  if (data.abstained) {
    badges.push(`<span class="badge badge-amber">保守拒答 ABSTAIN</span>`);
  } else {
    const vf = data.correction_adopted ? data.verification_after : data.verification_before;
    if (vf && !vf.has_hallucination) {
      badges.push(`<span class="badge badge-green">NLI 事实核验通过 (${(vf.overall_score * 100).toFixed(1)}%)</span>`);
    } else if (vf && vf.has_hallucination) {
      badges.push(`<span class="badge badge-red">检出风险陈述 (${(vf.overall_score * 100).toFixed(1)}%)</span>`);
    }
  }
  if (data.correction_adopted) badges.push(`<span class="badge badge-blue">已触发幻觉自修正</span>`);
  badges.push(`<span class="meta-tag">耗时 ${data.elapsed_ms} ms</span>`);
  document.getElementById("answer-badges").innerHTML = badges.join("");

  const corrBox = document.getElementById("correction-box");
  if (data.self_corrected) {
    corrBox.classList.remove("hidden");
    corrBox.innerHTML =
      `<strong>自修正追踪（${data.correction_adopted ? "已采纳，一致度提升 ≥ 0.03" : "未达增益阈值，保留原稿"}）：</strong><br/>` +
      `修正前初稿：${data.initial_answer}`;
  } else {
    corrBox.classList.add("hidden");
  }

  // Claims verification list
  const vfShow = data.correction_adopted ? data.verification_after : data.verification_before;
  const claimsEl = document.getElementById("claims-list");
  if (vfShow && vfShow.claims && vfShow.claims.length > 0) {
    claimsEl.innerHTML = vfShow.claims
      .map(
        (c) => `
      <div class="claim-item ${c.supported ? "claim-ok" : "claim-bad"}">
        <span>${c.supported ? "✔" : "✖"} ${c.claim}</span>
        <span class="meta-tag">蕴含 ${(c.entail_prob * 100).toFixed(0)}% · 对比 ${(c.contrastive_sim * 100).toFixed(0)}% · 综合 ${(c.combined_score * 100).toFixed(0)}%</span>
      </div>`
      )
      .join("");
  } else {
    claimsEl.innerHTML = vfShow ? `<div class="meta-tag">${vfShow.diagnostic_hint}</div>` : "";
  }

  // Plan panel
  const p = data.plan;
  document.getElementById("plan-source").textContent = p.source === "llm" ? "DeepSeek LLM 规划" : "离线规则解析";
  document.getElementById("plan-content").innerHTML = `
    <div class="kv-box"><div class="kv-label">起点实体提及</div><div class="kv-val">${p.start_entity_text || "—"}</div></div>
    <div class="kv-box"><div class="kv-label">任务模式</div><div class="kv-val">${p.task_mode === "set" ? "结构多跳枚举 (set)" : "证据综合问答 (hybrid_text)"}</div></div>
    <div class="kv-box"><div class="kv-label">多跳关系约束</div><div class="kv-val">${p.relation_constraints.length ? p.relation_constraints.join(" → ") : "直接证据检索"}</div></div>
    <div class="kv-box"><div class="kv-label">目标答案类型 / 置信度</div><div class="kv-val">${p.answer_type || "综合文本"} (${(p.confidence * 100).toFixed(0)}%)</div></div>
  `;

  // Entity Linker panel
  const linkEl = document.getElementById("linker-content");
  if (!data.linked_entities || !data.linked_entities.length) {
    linkEl.innerHTML = `<div class="meta-tag">未在知识图谱中链接到候选实体</div>`;
  } else {
    linkEl.innerHTML = `<table class="data-table">
      <thead><tr><th>实体名</th><th>类型</th><th>通道</th><th>综合分</th><th>校准前后</th></tr></thead>
      <tbody>${data.linked_entities
        .map(
          (e) => `<tr>
          <td><strong>${e.name}</strong></td><td>${e.entity_type}</td><td>${e.channel}</td>
          <td>${e.score.toFixed(3)}</td>
          <td>${e.raw_semantic_score != null ? `${e.raw_semantic_score.toFixed(3)} → ${e.calibrated_semantic_score != null ? e.calibrated_semantic_score.toFixed(3) : "未开"}` : "词法精确"}</td>
        </tr>`
        )
        .join("")}</tbody></table>`;
  }

  // Search Tree Visualization
  const s = data.search;
  const treeChart = getChart("search-tree-chart");
  const ansStrip = document.getElementById("kg-answers-strip");
  if (s && s.tree_nodes && s.tree_nodes.length) {
    document.getElementById("search-meta").textContent =
      `${s.engine_name} · 扩展 ${s.expanded_nodes} 节点 · 步数 ${s.search_steps} · 冗余 ${(s.redundancy_ratio * 100).toFixed(1)}%`;
    renderSearchGraphChart(treeChart, s.tree_nodes, s.tree_edges);
    const ans = s.all_found_answers || [];
    ansStrip.innerHTML = ans.length
      ? ans.slice(0, 12).map((a) => `<span class="entity-pill">${a.name} (${a.type})</span>`).join("")
      : `<span class="meta-tag">未找到满足约束的终点实体</span>`;
  } else {
    document.getElementById("search-meta").textContent = "本次走论文证据检索通道（未触发多跳展开）";
    treeChart.clear();
    treeChart.setOption({ title: { text: "当前问题为直接证据检索模式", left: "center", top: "middle", textStyle: { color: "#94a3b8", fontSize: 14 } } });
    ansStrip.innerHTML = "";
  }

  // Evidence list
  const evs = data.evidences || [];
  const keptCount = evs.filter((e) => e.kept).length;
  const noiseFiltered = evs.filter((e) => e.is_noise && !e.kept).length;
  document.getElementById("evidence-meta").textContent =
    `保留 ${keptCount}/${evs.length} 条 · 已滤除噪声 ${noiseFiltered} 条`;
  const evEl = document.getElementById("evidence-list");
  const kgCards = (data.kg_evidences || []).map(
    (k) => `<div class="ev-card ev-kept"><div class="ev-head"><span>[图谱路径证据] ${k.id}</span><span class="badge badge-blue">符号验证</span></div><div>${k.text}</div></div>`
  );
  const docCards = evs.map(
    (e) => `<div class="ev-card ${e.kept ? "ev-kept" : "ev-drop"}">
      <div class="ev-head">
        <span>${e.kept ? "✅ 保留" : "🚫 滤除"} · ${e.paper_title.slice(0, 48)}</span>
        <span class="badge ${e.is_noise ? "badge-red" : e.kept ? "badge-green" : "badge-amber"}">
          ${e.is_noise ? "噪声干扰" : e.source} · 重排 ${e.rerank_score.toFixed(3)}
        </span>
      </div>
      <div>${e.text.slice(0, 220)}...</div>
    </div>`
  );
  evEl.innerHTML = (kgCards.concat(docCards)).join("") || `<div class="meta-tag">无可用候选证据</div>`;
}

function renderSearchGraphChart(chart, nodes, edges) {
  const colorMap = { root: "#1d4ed8", winning: "#059669", goal: "#dc2626", expanded: "#94a3b8" };
  const option = {
    tooltip: {
      formatter: (p) => {
        if (p.dataType === "edge") return `关系：${p.data.relation}`;
        const d = p.data;
        return `<strong>${d.label}</strong><br/>类型：${d.entity_type}<br/>深度：${d.depth} 跳<br/>状态：${d.status}`;
      },
    },
    legend: { data: ["起点", "命中路径", "终点答案", "普通扩展"], bottom: 0 },
    series: [
      {
        type: "graph",
        layout: "force",
        roam: true,
        draggable: true,
        left: "12%",
        right: "12%",
        top: "8%",
        bottom: "14%",
        force: { repulsion: 220, gravity: 0.18, edgeLength: [55, 100], layoutAnimation: false },
        categories: [
          { name: "起点", itemStyle: { color: "#1d4ed8" } },
          { name: "命中路径", itemStyle: { color: "#059669" } },
          { name: "终点答案", itemStyle: { color: "#dc2626" } },
          { name: "普通扩展", itemStyle: { color: "#94a3b8" } },
        ],
        nodes: nodes.map((n) => ({
          ...n,
          name: n.id,
          symbolSize: n.status === "root" || n.status === "goal" ? 28 : n.status === "winning" ? 22 : 14,
          category: n.status === "root" ? 0 : n.status === "winning" ? 1 : n.status === "goal" ? 2 : 3,
          itemStyle: { color: colorMap[n.status] || "#94a3b8" },
          label: { show: n.status !== "expanded", formatter: n.label.slice(0, 18), fontSize: 11 },
        })),
        links: edges.map((e) => ({
          source: e.source,
          target: e.target,
          relation: e.relation,
          lineStyle: {
            color: e.on_winning_path ? "#059669" : "#cbd5e1",
            width: e.on_winning_path ? 3 : 1.2,
          },
          label: { show: e.on_winning_path, formatter: e.relation, fontSize: 10 },
        })),
        edgeSymbol: ["none", "arrow"],
        edgeSymbolSize: 7,
      },
    ],
  };
  chart.setOption(option, true);
}

// Tab 2: Compare Engines
async function runCompare() {
  const idx = parseInt(document.getElementById("compare-preset-select").value, 10);
  const preset = state.presets.compare_presets[idx];
  const budget = parseInt(document.getElementById("compare-budget").value, 10) || 100;
  const data = await fetch("/api/search/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      start_entity_id: preset.start_entity_id,
      relations: preset.relations,
      answer_type: preset.answer_type,
      budget,
    }),
  }).then((r) => r.json());
  state.compareData = data;

  const names = Object.keys(data.results);
  const expanded = names.map((n) => data.results[n].expanded_nodes);
  const steps = names.map((n) => data.results[n].search_steps);
  const chart = getChart("compare-bar-chart");
  chart.setOption({
    tooltip: { trigger: "axis" },
    legend: { data: ["扩展节点数", "搜索步数"] },
    xAxis: { type: "category", data: names },
    yAxis: { type: "value" },
    series: [
      { name: "扩展节点数", type: "bar", data: expanded, itemStyle: { color: "#1d4ed8" } },
      { name: "搜索步数", type: "bar", data: steps, itemStyle: { color: "#059669" } },
    ],
  });

  document.getElementById("compare-table-wrap").innerHTML = `<table class="data-table">
    <thead><tr><th>搜索引擎</th><th>命中</th><th>扩展节点</th><th>搜索步数</th><th>冗余占比</th><th>耗时 (ms)</th></tr></thead>
    <tbody>${names
      .map((n) => {
        const r = data.results[n];
        return `<tr><td><strong>${n}</strong></td><td>${r.found_answers.length ? "✅" : "❌"}</td>
          <td>${r.expanded_nodes}</td><td>${r.search_steps}</td><td>${(r.redundancy_ratio * 100).toFixed(1)}%</td><td>${r.elapsed_ms}</td></tr>`;
      })
      .join("")}</tbody></table>`;

  const treeSel = document.getElementById("compare-tree-select");
  treeSel.innerHTML = names.map((n) => `<option value="${n}">${n}</option>`).join("");
  treeSel.onchange = () => {
    const r = state.compareData.results[treeSel.value];
    renderSearchGraphChart(getChart("compare-tree-chart"), r.tree_nodes, r.tree_edges);
  };
  treeSel.value = "Hybrid-A*";
  treeSel.onchange();
}

// Tab 3: Calibration View
async function loadCalibrationView() {
  const resp = await fetch("/api/calibration/diagnose").then((r) => r.json());
  if (!resp.ready) {
    document.getElementById("cal-kpis").innerHTML = `<div class="card">尚未运行实验二（请运行 run_calibration_exp.py）</div>`;
    return;
  }
  const d = resp.data;
  const dr = d.drift_diagnostics;
  const fisherGain = dr.fisher_gain_pct != null ? `+${dr.fisher_gain_pct}%` : `${dr.calibrated.fisher_ratio}`;
  document.getElementById("cal-kpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">新类到基类距离 base_dist_l2 (blend=0.05)</div><div class="kpi-val">${dr.raw.base_dist_l2} → ${dr.calibrated.base_dist_l2}</div></div>
    <div class="kpi-card"><div class="kpi-label">Fisher 判别比增益</div><div class="kpi-val">${fisherGain}</div></div>
    <div class="kpi-card"><div class="kpi-label">通道平均偏度 |Skew|</div><div class="kpi-val">${dr.raw.mean_abs_skewness} → ${dr.calibrated.mean_abs_skewness}</div></div>
    <div class="kpi-card"><div class="kpi-label">尺度不变 Fisher 判别比</div><div class="kpi-val">${dr.raw.fisher_ratio} → ${dr.calibrated.fisher_ratio}</div></div>
  `;

  const renderPca = (id, pts, labels) => {
    const grouped = {};
    labels.forEach((l, i) => {
      if (!grouped[l]) grouped[l] = [];
      grouped[l].push(pts[i]);
    });
    const series = Object.entries(grouped).map(([name, data]) => ({
      name: name.replace(/^paper_|^ent_/, ""),
      type: "scatter",
      symbolSize: 7,
      data,
    }));
    getChart(id).setOption({
      tooltip: { trigger: "item" },
      legend: { type: "scroll", bottom: 0 },
      xAxis: { type: "value", scale: true },
      yAxis: { type: "value", scale: true },
      series,
    });
  };
  renderPca("cal-pca-raw", d.pca_visualization.raw_xy, d.pca_visualization.labels);
  renderPca("cal-pca-cal", d.pca_visualization.cal_xy, d.pca_visualization.labels);

  const ablNames = Object.keys(d.episodic_ablation);
  getChart("cal-ablation-chart").setOption({
    tooltip: { trigger: "axis" },
    legend: { data: ["1-shot 准确率 (%)", "5-shot 准确率 (%)"] },
    xAxis: { type: "category", data: ablNames.map((n) => n.slice(0, 18)), axisLabel: { rotate: 18 } },
    yAxis: { type: "value", min: 0, max: 100 },
    series: [
      { name: "1-shot 准确率 (%)", type: "bar", data: ablNames.map((n) => +(d.episodic_ablation[n]["1_shot_acc"] * 100).toFixed(2)) },
      { name: "5-shot 准确率 (%)", type: "bar", data: ablNames.map((n) => +(d.episodic_ablation[n]["5_shot_acc"] * 100).toFixed(2)) },
    ],
  });

  const lk = d.longtail_entity_linking;
  const lkNames = Object.keys(lk);
  getChart("cal-linking-chart").setOption({
    tooltip: { trigger: "axis" },
    legend: { data: ["Recall@1", "Recall@5", "MRR"] },
    xAxis: { type: "category", data: lkNames },
    yAxis: { type: "value", min: 0, max: 100 },
    series: [
      { name: "Recall@1", type: "bar", data: lkNames.map((n) => +(lk[n].recall_at_1 * 100).toFixed(2)) },
      { name: "Recall@5", type: "bar", data: lkNames.map((n) => +(lk[n].recall_at_5 * 100).toFixed(2)) },
      { name: "MRR", type: "bar", data: lkNames.map((n) => +(lk[n].mrr * 100).toFixed(2)) },
    ],
  });
}

// Tab 4: Experiments Dashboard
async function loadExperimentsView() {
  const data = await fetch("/api/experiments/summary").then((r) => r.json());
  if (data.exp1_search_ga) {
    const b100 = data.exp1_search_ga.test_by_budget["100"];
    const names = Object.keys(b100);
    getChart("exp1-chart").setOption({
      tooltip: { trigger: "axis" },
      legend: { data: ["准确率 (%)", "平均扩展节点"] },
      xAxis: { type: "category", data: names, axisLabel: { rotate: 15 } },
      yAxis: [{ type: "value", name: "准确率%", min: 50, max: 100 }, { type: "value", name: "扩展节点" }],
      series: [
        { name: "准确率 (%)", type: "bar", data: names.map((n) => +(b100[n].accuracy_mean * 100).toFixed(2)) },
        { name: "平均扩展节点", type: "line", yAxisIndex: 1, data: names.map((n) => b100[n].mean_expanded) },
      ],
    });
  }
  if (data.exp3_4_hallucination) {
    const e3 = data.exp3_4_hallucination.exp3_main_comparison;
    const names = Object.keys(e3);
    getChart("exp3-chart").setOption({
      tooltip: { trigger: "axis" },
      legend: { data: ["综合准确率%", "幻觉率%", "不可答拒答率%"] },
      xAxis: { type: "category", data: names.map((n) => n.slice(0, 16)), axisLabel: { rotate: 15 } },
      yAxis: { type: "value", max: 100 },
      series: [
        { name: "综合准确率%", type: "bar", data: names.map((n) => +(e3[n].overall_accuracy * 100).toFixed(1)), itemStyle: { color: "#1d4ed8" } },
        { name: "幻觉率%", type: "bar", data: names.map((n) => +(e3[n].hallucination_rate * 100).toFixed(1)), itemStyle: { color: "#dc2626" } },
        { name: "不可答拒答率%", type: "bar", data: names.map((n) => +(e3[n].abstention_accuracy * 100).toFixed(1)), itemStyle: { color: "#059669" } },
      ],
    });

    const ns = data.exp3_4_hallucination.exp4_noise_sweep;
    const nKeys = Object.keys(ns);
    const mKeys = Object.keys(ns[nKeys[0]] || {});
    getChart("exp4-noise-chart").setOption({
      tooltip: { trigger: "axis" },
      legend: { data: mKeys.map((k) => k.slice(0, 18)) },
      xAxis: { type: "category", data: nKeys },
      yAxis: { type: "value", name: "综合准确率%" },
      series: mKeys.map((mk) => ({
        name: mk.slice(0, 18),
        type: "line",
        data: nKeys.map((nk) => +(ns[nk][mk].overall_accuracy * 100).toFixed(1)),
      })),
    });

    const ts = data.exp3_4_hallucination.exp4_threshold_sweep;
    const tKeys = Object.keys(ts);
    getChart("exp4-tau-chart").setOption({
      tooltip: { trigger: "axis" },
      legend: { data: ["综合准确率%", "幻觉率%", "不可答拒答率%"] },
      xAxis: { type: "category", data: tKeys },
      yAxis: { type: "value", max: 100 },
      series: [
        { name: "综合准确率%", type: "line", data: tKeys.map((k) => +(ts[k].overall_accuracy * 100).toFixed(1)) },
        { name: "幻觉率%", type: "line", data: tKeys.map((k) => +(ts[k].hallucination_rate * 100).toFixed(1)) },
        { name: "不可答拒答率%", type: "line", data: tKeys.map((k) => +(ts[k].abstention_accuracy * 100).toFixed(1)) },
      ],
    });

    const cases = data.exp3_4_hallucination.case_studies || [];
    document.getElementById("case-audit-list").innerHTML = cases
      .map(
        (c) => `<div class="case-card">
        <div><strong>[${c.question_id}] ${c.question}</strong>
          <span class="badge ${c.answerable ? "badge-blue" : "badge-amber"}">${c.answerable ? "可答题 · 幻觉自修正" : "不可答题 · 保守拒答"}</span>
        </div>
        <div style="margin-top:6px;color:#b91c1c;">原生 LLM：${c.native_llm_answer}</div>
        <div style="margin-top:4px;color:#047857;">本文框架：${c.hybrid_final_answer}</div>
      </div>`
      )
      .join("") || `<div class="meta-tag">暂无案例记录</div>`;
  }
}

document.getElementById("qa-submit").addEventListener("click", runQA);
document.getElementById("qa-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runQA();
});
document.getElementById("compare-run-btn").addEventListener("click", runCompare);

initApp();
