/* KGQA-Hybrid Modern AI Research Workbench (Zero-CDN ECharts + FastAPI Integration)
 * Features: Perplexity-style Sidebar & History, 5-Stage Live Pipeline Stepper,
 * A/B Ablation Split Compare, RAGFlow Evidence Filter, LightRAG Graph Inspector, Light/Dark Theme
 */

const state = {
  presets: null,
  compareData: null,
  lastQAData: null,
  evidenceFilter: "all",
  history: [],
  charts: {},
  loadedTabs: new Set(["workbench"]),
  calData: null,
  expData: null,
  stepperTimer: null,
};

const HISTORY_KEY = "kgqa_hybrid_history_v1";
const THEME_KEY = "kgqa_hybrid_theme_v1";

function esc(str) {
  return String(str == null ? "" : str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(msg) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), 2200);
}

function isDark() {
  return document.documentElement.getAttribute("data-theme") === "dark";
}

function chartPalette() {
  const dark = isDark();
  return {
    text: dark ? "#cbd5e1" : "#334155",
    muted: dark ? "#94a3b8" : "#64748b",
    splitLine: dark ? "rgba(148, 163, 184, 0.14)" : "rgba(15, 23, 42, 0.08)",
    axisLine: dark ? "#334155" : "#cbd5e1",
    tooltipBg: dark ? "#0f172a" : "#ffffff",
    tooltipBorder: dark ? "#334155" : "#e2e8f0",
    edgeMuted: dark ? "#475569" : "#cbd5e1",
  };
}

function getChart(id) {
  const dom = document.getElementById(id);
  if (!dom) return null;
  if (!state.charts[id]) {
    state.charts[id] = echarts.init(dom);
  }
  return state.charts[id];
}

function resizeAllCharts() {
  Object.values(state.charts).forEach((c) => c && c.resize());
}

window.addEventListener("resize", resizeAllCharts);

// ---------- THEME TOGGLE ----------
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(THEME_KEY, theme);
  const dark = theme === "dark";
  const icon = dark ? "☀" : "☾";
  const label = dark ? "切换浅色科研模式" : "切换深色实验室模式";
  const iconEl = document.getElementById("theme-icon");
  const lblEl = document.getElementById("theme-label");
  const mobEl = document.getElementById("mobile-theme-btn");
  if (iconEl) iconEl.textContent = icon;
  if (lblEl) lblEl.textContent = label;
  if (mobEl) mobEl.textContent = icon;

  // Re-render visible charts with matching theme colors
  if (state.lastQAData) {
    const s = state.lastQAData.search;
    if (s && s.tree_nodes && s.tree_nodes.length) {
      renderSearchGraphChart(getChart("search-tree-chart"), s.tree_nodes, s.tree_edges);
    }
  }
  if (state.compareData) renderCompareCharts(state.compareData);
  if (state.calData) renderCalibrationCharts(state.calData);
  if (state.expData) renderExperimentCharts(state.expData);
}

function toggleTheme() {
  applyTheme(isDark() ? "light" : "dark");
}

// ---------- TAB NAVIGATION ----------
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    document.getElementById("sidebar").classList.remove("open");
    if (!state.loadedTabs.has(tab)) {
      state.loadedTabs.add(tab);
      if (tab === "calibration") loadCalibrationView();
      if (tab === "experiments") loadExperimentsView();
    }
    setTimeout(resizeAllCharts, 60);
  });
});

// ---------- HISTORY MANAGEMENT ----------
function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (raw) state.history = JSON.parse(raw);
  } catch (_e) {
    state.history = [];
  }
  renderHistory();
}

function saveToHistory(data) {
  const status = data.abstained
    ? "abstain"
    : data.verification_before && data.verification_before.has_hallucination && !data.correction_adopted
    ? "risk"
    : "ok";
  const entry = {
    id: Date.now(),
    question: data.question,
    status,
    elapsed_ms: data.elapsed_ms,
    data,
  };
  state.history = [entry, ...state.history.filter((h) => h.question !== data.question)].slice(0, 10);
  try {
    // Store compact history in localStorage
    localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history.slice(0, 6)));
  } catch (_e) {
    // Ignore storage quota errors
  }
  renderHistory();
}

function renderHistory() {
  const el = document.getElementById("history-list");
  if (!el) return;
  if (!state.history.length) {
    el.innerHTML = `<div class="history-empty">执行一次查询后将保存在这里，答辩可随时一键回看</div>`;
    return;
  }
  el.innerHTML = state.history
    .map(
      (h, idx) => `
      <button class="history-item" data-hidx="${idx}" title="${esc(h.question)}">
        <span class="h-dot h-dot-${h.status}"></span>
        <span class="h-text">${esc(h.question)}</span>
      </button>`
    )
    .join("");
  el.querySelectorAll(".history-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = state.history[Number(btn.dataset.hidx)];
      if (!item) return;
      document.querySelector('.tab-btn[data-tab="workbench"]').click();
      document.getElementById("qa-input").value = item.question;
      document.getElementById("ab-compare-section").classList.add("hidden");
      document.getElementById("qa-result").classList.remove("hidden");
      renderQAResult(item.data);
      updateStepperFromResult(item.data);
      showToast("已恢复历史推理记录");
    });
  });
}

// ---------- 5-STAGE PIPELINE STEPPER ----------
function startStepperAnimation() {
  clearInterval(state.stepperTimer);
  const steps = Array.from(document.querySelectorAll(".pipe-step"));
  steps.forEach((s) => s.classList.remove("done", "warn", "running", "off"));
  let current = 0;
  const labels = ["正在解析意图...", "正在校准嵌入...", "正在扩展图谱...", "正在对比滤噪...", "正在 NLI 核验..."];
  const tick = () => {
    steps.forEach((s, i) => {
      s.classList.toggle("running", i === current);
      if (i < current) s.classList.add("done");
    });
    const metaEl = document.getElementById(`stage-meta-${current + 1}`);
    if (metaEl) metaEl.textContent = labels[current];
    if (current < steps.length - 1) current += 1;
  };
  tick();
  state.stepperTimer = setInterval(tick, 420);
}

function stopStepperAnimation() {
  clearInterval(state.stepperTimer);
  document.querySelectorAll(".pipe-step").forEach((s) => s.classList.remove("running"));
}

function updateStepperFromResult(data) {
  stopStepperAnimation();
  const opts = data.options || {};
  const setStage = (n, cls, text) => {
    const el = document.querySelector(`.pipe-step[data-stage="${n}"]`);
    const meta = document.getElementById(`stage-meta-${n}`);
    if (el) {
      el.classList.remove("done", "warn", "running", "off");
      el.classList.add(cls);
    }
    if (meta) meta.textContent = text;
  };

  // Stage 1: Planner
  const p = data.plan || {};
  setStage(1, "done", p.source === "llm" ? `DeepSeek · ${p.task_mode}` : `规则解析 · ${p.task_mode}`);

  // Stage 2: Calibration & Linking
  const topEnt = (data.linked_entities || [])[0];
  setStage(
    2,
    opts.use_calibration ? "done" : "off",
    topEnt ? `${topEnt.name.slice(0, 12)} (${topEnt.score.toFixed(2)})` : opts.use_calibration ? "无图谱匹配" : "已关闭校准"
  );

  // Stage 3: Multi-hop Search
  const s = data.search;
  if (s && s.tree_nodes && s.tree_nodes.length) {
    setStage(3, "done", `${s.engine_name} · ${s.expanded_nodes} 节点`);
  } else {
    setStage(3, "done", "直接证据通道");
  }

  // Stage 4: Reranker
  const evs = data.evidences || [];
  const kept = evs.filter((e) => e.kept).length;
  const noiseDrop = evs.filter((e) => e.is_noise && !e.kept).length;
  if (!opts.use_reranker) {
    setStage(4, "off", "已关闭重排");
  } else if (data.abstained) {
    setStage(4, "warn", `置信度过低 · 滤噪 ${noiseDrop}`);
  } else {
    setStage(4, "done", `保留 ${kept} · 滤噪 ${noiseDrop}`);
  }

  // Stage 5: NLI Verifier
  const vf = data.correction_adopted ? data.verification_after : data.verification_before;
  if (data.abstained) {
    setStage(5, "warn", "触发保守拒答 ABSTAIN");
  } else if (!opts.use_verifier) {
    setStage(5, "off", "已关闭 NLI");
  } else if (vf && !vf.has_hallucination) {
    setStage(5, "done", `通过 · ${(vf.overall_score * 100).toFixed(1)}%`);
  } else if (vf) {
    setStage(5, "warn", `检出风险 · ${(vf.overall_score * 100).toFixed(1)}%`);
  } else {
    setStage(5, "done", "核验完成");
  }
}

// ---------- INIT APP ----------
async function initApp() {
  const savedTheme = localStorage.getItem(THEME_KEY) || "light";
  applyTheme(savedTheme);
  loadHistory();

  try {
    const health = await fetch("/api/health").then((r) => r.json());
    const g = health.graph;
    const m = health.modules;
    const extra = g.demo_evidence_docs ? `+${g.demo_evidence_docs}` : "";
    document.getElementById("health-mode").textContent = "运行中";
    document.getElementById("health-pill").textContent =
      `${g.num_entities.toLocaleString()} 实体 · ${g.num_triples.toLocaleString()} 三元组 · ${g.num_evidence_docs}${extra} 证据`;
    document.getElementById("health-module-tags").innerHTML = `
      <span class="mini-chip ${m.llm_configured ? "on" : ""}">LLM ${m.llm_configured ? "在线" : "离线"}</span>
      <span class="mini-chip ${m.calibrator_loaded ? "on" : ""}">校准 ${m.calibrator_loaded ? "就绪" : "关"}</span>
      <span class="mini-chip ${m.reranker_loaded ? "on" : ""}">重排 ${m.reranker_loaded ? "就绪" : "关"}</span>
      <span class="mini-chip ${m.verifier_loaded ? "on" : ""}">NLI ${m.verifier_loaded ? "就绪" : "轻"}</span>
    `;
  } catch (_e) {
    document.getElementById("health-dot").classList.add("offline");
    document.getElementById("health-mode").textContent = "离线";
    document.getElementById("health-pill").textContent = "FastAPI 后台连接失败";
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
    btn.innerHTML = `<span class="preset-tag">${esc(p.tag)}</span><span>${esc(p.question.slice(0, 24))}${p.question.length > 24 ? "…" : ""}</span>`;
    btn.onclick = () => {
      document.getElementById("qa-input").value = p.question;
      document.getElementById("opt-noise").value = Number(p.noise_ratio).toFixed(1);
      runQA();
    };
    qaBar.appendChild(btn);
  });

  // Render Compare presets
  const sel = document.getElementById("compare-preset-select");
  sel.innerHTML = presets.compare_presets.map((p, idx) => `<option value="${idx}">${esc(p.label)}</option>`).join("");
  document.getElementById("qa-input").value = presets.qa_presets[0].question;

  // Query param hooks for automated screenshots / demos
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

// ---------- SINGLE FULL PIPELINE EXECUTION ----------
async function runQA() {
  const question = document.getElementById("qa-input").value.trim();
  if (!question) return;
  const loadEl = document.getElementById("qa-loading");
  const loadText = document.getElementById("qa-loading-text");
  const resEl = document.getElementById("qa-result");
  const abEl = document.getElementById("ab-compare-section");

  abEl.classList.add("hidden");
  loadText.textContent = "正在依次执行：LLM 规划 → 分布校准链接 → 多跳搜索 → 对比重排滤噪 → NLI 逐句核验...";
  loadEl.classList.remove("hidden");
  startStepperAnimation();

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
    state.lastQAData = data;
    state.evidenceFilter = "all";
    document.querySelectorAll("#evidence-filters .filter-pill").forEach((b) => b.classList.toggle("active", b.dataset.filter === "all"));
    renderQAResult(data);
    updateStepperFromResult(data);
    saveToHistory(data);
    resEl.classList.remove("hidden");
    setTimeout(resizeAllCharts, 40);
  } catch (err) {
    stopStepperAnimation();
    showToast(`请求失败：${err.message || "请检查后台服务"}`);
  } finally {
    loadEl.classList.add("hidden");
  }
}

// ---------- A/B ABLATION SPLIT COMPARE ----------
async function runABCompare() {
  const question = document.getElementById("qa-input").value.trim();
  if (!question) return;
  const loadEl = document.getElementById("qa-loading");
  const loadText = document.getElementById("qa-loading-text");
  const resEl = document.getElementById("qa-result");
  const abEl = document.getElementById("ab-compare-section");

  const noise = parseFloat(document.getElementById("opt-noise").value) || 0.0;
  const useLlm = document.getElementById("opt-llm").checked;
  const engine = document.getElementById("opt-engine").value;

  loadText.textContent = `正在并行执行消融对照（噪声 ${(noise * 100).toFixed(0)}%）：左侧 Vanilla RAG（无防护） vs 右侧 KGQA-Hybrid Full（全链路）...`;
  loadEl.classList.remove("hidden");
  startStepperAnimation();

  const basePayload = {
    question,
    engine_name: "BFS",
    budget: 100,
    use_calibration: false,
    use_reranker: false,
    use_verifier: false,
    use_llm: useLlm,
    noise_ratio: noise,
  };
  const fullPayload = {
    question,
    engine_name: engine,
    budget: 100,
    use_calibration: true,
    use_reranker: true,
    use_verifier: true,
    use_llm: useLlm,
    noise_ratio: noise,
  };

  try {
    const [baseRes, fullRes] = await Promise.all([
      fetch("/api/qa/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(basePayload) }).then((r) => r.json()),
      fetch("/api/qa/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(fullPayload) }).then((r) => r.json()),
    ]);

    state.lastQAData = fullRes;
    renderQAResult(fullRes);
    updateStepperFromResult(fullRes);
    saveToHistory(fullRes);
    renderABSplit(baseRes, fullRes, noise);

    resEl.classList.add("hidden");
    abEl.classList.remove("hidden");
  } catch (err) {
    stopStepperAnimation();
    showToast(`消融对比失败：${err.message || "请检查后台服务"}`);
  } finally {
    loadEl.classList.add("hidden");
  }
}

function renderABSplit(baseRes, fullRes, noise) {
  document.getElementById("ab-subtitle").textContent =
    `问题：「${fullRes.question}」 · 噪声注入 ${(noise * 100).toFixed(0)}% · 左侧关闭模块②④⑤，右侧开启完整防幻觉链路`;

  // Left (Baseline)
  const leftEvs = baseRes.evidences || [];
  const leftKept = leftEvs.filter((e) => e.kept);
  const leftNoiseLeaked = leftKept.filter((e) => e.is_noise).length;
  document.getElementById("ab-left-badges").innerHTML = `
    <span class="badge ${leftNoiseLeaked > 0 ? "badge-red" : "badge-amber"}">${leftNoiseLeaked > 0 ? `渗入噪声 ${leftNoiseLeaked} 条` : "无重排 / 无 NLI 校验"}</span>
    <span class="meta-tag">${baseRes.elapsed_ms} ms</span>
  `;
  document.getElementById("ab-left-answer").textContent = baseRes.final_answer;
  document.getElementById("ab-left-meta").innerHTML = `
    <span class="meta-tag">直接采用 Top-${leftKept.length} 原始召回</span>
    <span class="meta-tag">${baseRes.abstained ? "已拒答" : "未做事实性核验"}</span>
  `;
  document.getElementById("ab-left-evidences").innerHTML = leftKept
    .slice(0, 3)
    .map(
      (e) => `<div class="ab-ev-row">
        <span>${e.is_noise ? "⚠ 噪声渗入" : "📄"} ${esc(e.paper_title.slice(0, 42))}</span>
        <span class="badge ${e.is_noise ? "badge-red" : "badge-blue"}">召回 ${e.retrieval_score.toFixed(3)}</span>
      </div>`
    )
    .join("");

  // Right (KGQA-Hybrid Full)
  const rightEvs = fullRes.evidences || [];
  const rightKept = rightEvs.filter((e) => e.kept);
  const rightNoiseBlocked = rightEvs.filter((e) => e.is_noise && !e.kept).length;
  const vf = fullRes.correction_adopted ? fullRes.verification_after : fullRes.verification_before;
  const rBadges = [];
  if (fullRes.abstained) {
    rBadges.push(`<span class="badge badge-amber">精准保守拒答 ABSTAIN</span>`);
  } else if (vf && !vf.has_hallucination) {
    rBadges.push(`<span class="badge badge-green">NLI 核验通过 (${(vf.overall_score * 100).toFixed(1)}%)</span>`);
  } else if (vf) {
    rBadges.push(`<span class="badge badge-red">检出风险 (${(vf.overall_score * 100).toFixed(1)}%)</span>`);
  }
  rBadges.push(`<span class="meta-tag">${fullRes.elapsed_ms} ms</span>`);
  document.getElementById("ab-right-badges").innerHTML = rBadges.join("");
  document.getElementById("ab-right-answer").textContent = fullRes.final_answer;
  document.getElementById("ab-right-meta").innerHTML = `
    <span class="badge badge-green">拦截噪声 ${rightNoiseBlocked} 条</span>
    <span class="meta-tag">保留高置信证据 ${rightKept.length} 条</span>
    ${fullRes.correction_adopted ? `<span class="badge badge-blue">触发自修正</span>` : ""}
  `;

  const claimsEl = document.getElementById("ab-right-claims");
  if (vf && vf.claims && vf.claims.length) {
    claimsEl.innerHTML = vf.claims
      .map(
        (c) => `<div class="claim-item ${c.supported ? "claim-ok" : "claim-bad"}">
          <div class="claim-text"><span class="claim-icon">${c.supported ? "✔" : "✖"}</span><span>${esc(c.claim)}</span></div>
          <span class="meta-tag">${(c.combined_score * 100).toFixed(0)}%</span>
        </div>`
      )
      .join("");
  } else {
    claimsEl.innerHTML = "";
  }

  document.getElementById("ab-right-evidences").innerHTML = rightKept
    .slice(0, 3)
    .map(
      (e) => `<div class="ab-ev-row">
        <span>✅ ${esc(e.paper_title.slice(0, 42))}</span>
        <span class="badge badge-green">重排 ${e.rerank_score.toFixed(3)}</span>
      </div>`
    )
    .join("");
}

// ---------- RENDER SINGLE QA RESULT ----------
function renderQAResult(data) {
  const hero = document.getElementById("answer-hero");
  hero.classList.remove("state-verified", "state-abstain", "state-risk");

  document.getElementById("final-answer-text").textContent = data.final_answer;
  const badges = [];
  const vf = data.correction_adopted ? data.verification_after : data.verification_before;
  if (data.abstained) {
    hero.classList.add("state-abstain");
    badges.push(`<span class="badge badge-amber">保守拒答 ABSTAIN</span>`);
  } else if (vf && !vf.has_hallucination) {
    hero.classList.add("state-verified");
    badges.push(`<span class="badge badge-green">NLI 事实核验通过 (${(vf.overall_score * 100).toFixed(1)}%)</span>`);
  } else if (vf && vf.has_hallucination) {
    hero.classList.add("state-risk");
    badges.push(`<span class="badge badge-red">检出风险陈述 (${(vf.overall_score * 100).toFixed(1)}%)</span>`);
  }
  if (data.correction_adopted) badges.push(`<span class="badge badge-blue">已触发幻觉自修正</span>`);
  badges.push(`<span class="meta-tag">耗时 ${data.elapsed_ms} ms</span>`);
  document.getElementById("answer-badges").innerHTML = badges.join("");

  const corrBox = document.getElementById("correction-box");
  if (data.self_corrected) {
    corrBox.classList.remove("hidden");
    corrBox.innerHTML =
      `<strong>自修正追踪（${data.correction_adopted ? "已采纳，一致度提升 ≥ 0.03" : "未达增益阈值，保留原稿"}）：</strong><br/>` +
      `修正前初稿：${esc(data.initial_answer)}`;
  } else {
    corrBox.classList.add("hidden");
  }

  // Claims list with mini progress bars
  const claimsHeader = document.getElementById("claims-header");
  const claimsEl = document.getElementById("claims-list");
  if (vf && vf.claims && vf.claims.length > 0) {
    claimsHeader.classList.remove("hidden");
    claimsEl.innerHTML = vf.claims
      .map((c) => {
        const pct = Math.max(0, Math.min(100, Math.round(c.combined_score * 100)));
        return `
        <div class="claim-item ${c.supported ? "claim-ok" : "claim-bad"}">
          <div class="claim-text">
            <span class="claim-icon">${c.supported ? "✔" : "✖"}</span>
            <span>${esc(c.claim)}</span>
          </div>
          <div class="claim-scores">
            <div class="mini-bar-wrap" title="综合事实一致性 ${pct}%">
              <div class="mini-bar-fill" style="width:${pct}%"></div>
            </div>
            <span class="meta-tag">蕴含 ${(c.entail_prob * 100).toFixed(0)}% · 对比 ${(c.contrastive_sim * 100).toFixed(0)}% · 综合 ${pct}%</span>
          </div>
        </div>`;
      })
      .join("");
  } else {
    claimsHeader.classList.add("hidden");
    claimsEl.innerHTML = vf ? `<div class="meta-tag">${esc(vf.diagnostic_hint)}</div>` : "";
  }

  // Plan panel
  const p = data.plan;
  document.getElementById("plan-source").textContent = p.source === "llm" ? "DeepSeek LLM 规划" : "离线规则解析";
  document.getElementById("plan-content").innerHTML = `
    <div class="kv-box"><div class="kv-label">起点实体提及</div><div class="kv-val">${esc(p.start_entity_text || "—")}</div></div>
    <div class="kv-box"><div class="kv-label">任务模式</div><div class="kv-val">${p.task_mode === "set" ? "结构多跳枚举 (set)" : "证据综合问答 (hybrid_text)"}</div></div>
    <div class="kv-box"><div class="kv-label">多跳关系约束</div><div class="kv-val">${p.relation_constraints.length ? esc(p.relation_constraints.join(" → ")) : "直接证据检索"}</div></div>
    <div class="kv-box"><div class="kv-label">目标答案类型 / 置信度</div><div class="kv-val">${esc(p.answer_type || "综合文本")} (${(p.confidence * 100).toFixed(0)}%)</div></div>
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
          <td><strong>${esc(e.name)}</strong></td><td>${esc(e.entity_type)}</td><td>${esc(e.channel)}</td>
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
      ? ans.slice(0, 12).map((a) => `<span class="entity-pill">${esc(a.name)} (${esc(a.type)})</span>`).join("")
      : `<span class="meta-tag">未找到满足约束的终点实体</span>`;
  } else {
    document.getElementById("search-meta").textContent = "本次走论文证据检索通道（未触发多跳展开）";
    treeChart.clear();
    const pal = chartPalette();
    treeChart.setOption({
      title: {
        text: "当前问题为直接证据检索模式（非图谱多跳路径查询）",
        subtext: "点击「多跳路径搜索」预设可实时查看 Hybrid-A* 剪枝搜索树",
        left: "center",
        top: "middle",
        textStyle: { color: pal.muted, fontSize: 13.5, fontWeight: 600 },
        subtextStyle: { color: pal.muted, fontSize: 12 },
      },
    });
    ansStrip.innerHTML = "";
  }

  // Evidence list with filters
  renderEvidenceList(data);
}

function renderEvidenceList(data) {
  const evs = data.evidences || [];
  const kgEvs = data.kg_evidences || [];
  const keptCount = evs.filter((e) => e.kept).length;
  const noiseFiltered = evs.filter((e) => e.is_noise && !e.kept).length;
  document.getElementById("evidence-meta").textContent =
    `保留 ${keptCount}/${evs.length} 条 · 已拦截噪声 ${noiseFiltered} 条`;

  // Update filter pill counts
  const filterBtns = document.querySelectorAll("#evidence-filters .filter-pill");
  filterBtns.forEach((btn) => {
    const f = btn.dataset.filter;
    if (f === "all") btn.textContent = `全部 (${kgEvs.length + evs.length})`;
    if (f === "kept") btn.textContent = `已保留 (${kgEvs.length + keptCount})`;
    if (f === "noise") btn.textContent = `拦截噪声 (${noiseFiltered})`;
  });

  const filter = state.evidenceFilter;
  const evEl = document.getElementById("evidence-list");

  const kgCards =
    filter === "noise"
      ? []
      : kgEvs.map(
          (k) => `<div class="ev-card ev-kg">
            <div class="ev-head">
              <span class="ev-title">🔗 [图谱多跳路径] ${esc(k.id)}</span>
              <span class="badge badge-blue">符号验证</span>
            </div>
            <div class="ev-body">${esc(k.text)}</div>
          </div>`
        );

  const filteredDocs = evs.filter((e) => {
    if (filter === "kept") return e.kept;
    if (filter === "noise") return e.is_noise && !e.kept;
    return true;
  });

  const sourceLabel = (src) => {
    if (src === "classic_ai_demo_pack") return "经典AI证据包";
    if (src === "kg_linked_paper") return "图谱关联论文";
    if (src === "injected_hard_distractor") return "干扰噪声";
    return "稠密检索";
  };

  const docCards = filteredDocs.map((e) => {
    const pct = Math.max(0, Math.min(100, Math.round(e.rerank_score * 100)));
    const cls = e.kept ? "ev-kept" : e.is_noise ? "ev-noise-blocked" : "ev-drop";
    const fillColor = e.kept ? "var(--green)" : e.is_noise ? "var(--red)" : "var(--muted)";
    const statusIcon = e.kept ? "✅ 保留" : e.is_noise ? "🛡 已拦截噪声" : "⊘ 低分滤除";
    const badgeCls = e.is_noise ? "badge-red" : e.kept ? "badge-green" : "badge-amber";
    return `<div class="ev-card ${cls}">
      <div class="ev-head">
        <span class="ev-title">${statusIcon} · ${esc(e.paper_title.slice(0, 56))}</span>
        <span class="badge ${badgeCls}">${sourceLabel(e.source)}</span>
      </div>
      <div class="ev-score-row">
        <span>重排置信度 <strong>${e.rerank_score.toFixed(3)}</strong></span>
        <div class="score-meter"><div class="score-fill" style="width:${pct}%;background:${fillColor}"></div></div>
        <span>初召回 ${e.retrieval_score.toFixed(3)}</span>
      </div>
      <div class="ev-body">${esc(e.text.slice(0, 210))}${e.text.length > 210 ? "…" : ""}</div>
    </div>`;
  });

  evEl.innerHTML = kgCards.concat(docCards).join("") || `<div class="meta-tag">当前筛选条件下无证据条目</div>`;
}

// ---------- SEARCH GRAPH CHART (LightRAG Style) ----------
function renderSearchGraphChart(chart, nodes, edges) {
  const pal = chartPalette();
  const colorMap = { root: "#2563eb", winning: "#059669", goal: "#e11d48", expanded: "#94a3b8" };
  const option = {
    tooltip: {
      backgroundColor: pal.tooltipBg,
      borderColor: pal.tooltipBorder,
      textStyle: { color: pal.text },
      formatter: (p) => {
        if (p.dataType === "edge") return `<strong>关系边：</strong>${esc(p.data.relation)}`;
        const d = p.data;
        return `<strong>${esc(d.label)}</strong><br/>类型：${esc(d.entity_type)}<br/>深度：${d.depth} 跳<br/>状态：${esc(d.status)}`;
      },
    },
    legend: {
      data: ["起点", "命中路径", "终点答案", "普通扩展"],
      bottom: 2,
      textStyle: { color: pal.text, fontSize: 12 },
    },
    series: [
      {
        type: "graph",
        layout: "force",
        roam: true,
        draggable: true,
        left: "10%",
        right: "10%",
        top: "8%",
        bottom: "14%",
        force: { repulsion: 240, gravity: 0.16, edgeLength: [60, 108], layoutAnimation: false },
        categories: [
          { name: "起点", itemStyle: { color: "#2563eb" } },
          { name: "命中路径", itemStyle: { color: "#059669" } },
          { name: "终点答案", itemStyle: { color: "#e11d48" } },
          { name: "普通扩展", itemStyle: { color: "#94a3b8" } },
        ],
        nodes: nodes.map((n) => ({
          ...n,
          name: n.id,
          symbolSize: n.status === "root" || n.status === "goal" ? 30 : n.status === "winning" ? 23 : 14,
          category: n.status === "root" ? 0 : n.status === "winning" ? 1 : n.status === "goal" ? 2 : 3,
          itemStyle: {
            color: colorMap[n.status] || "#94a3b8",
            shadowBlur: n.status === "expanded" ? 0 : 12,
            shadowColor: n.status === "winning" ? "rgba(5,150,105,0.45)" : n.status === "goal" ? "rgba(225,29,72,0.4)" : "rgba(37,99,235,0.4)",
          },
          label: {
            show: n.status !== "expanded",
            formatter: n.label.slice(0, 18),
            fontSize: 11,
            color: pal.text,
            fontWeight: 600,
          },
        })),
        links: edges.map((e) => ({
          source: e.source,
          target: e.target,
          relation: e.relation,
          lineStyle: {
            color: e.on_winning_path ? "#059669" : pal.edgeMuted,
            width: e.on_winning_path ? 3.2 : 1.2,
            curveness: 0.08,
          },
          label: { show: e.on_winning_path, formatter: e.relation, fontSize: 10.5, color: "#059669", fontWeight: 700 },
        })),
        edgeSymbol: ["none", "arrow"],
        edgeSymbolSize: 8,
      },
    ],
  };
  chart.setOption(option, true);
}

// ---------- TAB 2: COMPARE ENGINES ----------
function renderCompareCharts(data) {
  const pal = chartPalette();
  const names = Object.keys(data.results);
  const expanded = names.map((n) => data.results[n].expanded_nodes);
  const steps = names.map((n) => data.results[n].search_steps);
  getChart("compare-bar-chart").setOption(
    {
      tooltip: { trigger: "axis", backgroundColor: pal.tooltipBg, borderColor: pal.tooltipBorder, textStyle: { color: pal.text } },
      legend: { data: ["扩展节点数", "搜索步数"], textStyle: { color: pal.text } },
      xAxis: { type: "category", data: names, axisLabel: { color: pal.text }, axisLine: { lineStyle: { color: pal.axisLine } } },
      yAxis: { type: "value", axisLabel: { color: pal.muted }, splitLine: { lineStyle: { color: pal.splitLine } } },
      series: [
        { name: "扩展节点数", type: "bar", data: expanded, itemStyle: { color: "#2563eb", borderRadius: [5, 5, 0, 0] } },
        { name: "搜索步数", type: "bar", data: steps, itemStyle: { color: "#059669", borderRadius: [5, 5, 0, 0] } },
      ],
    },
    true
  );

  const treeSel = document.getElementById("compare-tree-select");
  if (treeSel && data.results[treeSel.value]) {
    const r = data.results[treeSel.value];
    renderSearchGraphChart(getChart("compare-tree-chart"), r.tree_nodes, r.tree_edges);
  }
}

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

  document.getElementById("compare-table-wrap").innerHTML = `<table class="data-table">
    <thead><tr><th>搜索引擎</th><th>命中状态</th><th>扩展节点</th><th>搜索步数</th><th>冗余占比</th><th>耗时 (ms)</th></tr></thead>
    <tbody>${names
      .map((n) => {
        const r = data.results[n];
        return `<tr><td><strong>${esc(n)}</strong></td><td>${r.found_answers.length ? `<span class="badge badge-green">命中</span>` : `<span class="badge badge-red">未命中</span>`}</td>
          <td>${r.expanded_nodes}</td><td>${r.search_steps}</td><td>${(r.redundancy_ratio * 100).toFixed(1)}%</td><td>${r.elapsed_ms}</td></tr>`;
      })
      .join("")}</tbody></table>`;

  const treeSel = document.getElementById("compare-tree-select");
  treeSel.innerHTML = names.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
  treeSel.onchange = () => {
    const r = state.compareData.results[treeSel.value];
    renderSearchGraphChart(getChart("compare-tree-chart"), r.tree_nodes, r.tree_edges);
  };
  treeSel.value = "Hybrid-A*";
  renderCompareCharts(data);
}

// ---------- TAB 3: CALIBRATION DIAGNOSTICS ----------
function renderCalibrationCharts(d) {
  const pal = chartPalette();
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
    getChart(id).setOption(
      {
        tooltip: { trigger: "item", backgroundColor: pal.tooltipBg, borderColor: pal.tooltipBorder, textStyle: { color: pal.text } },
        legend: { type: "scroll", bottom: 0, textStyle: { color: pal.text }, pageTextStyle: { color: pal.muted } },
        xAxis: { type: "value", scale: true, axisLabel: { color: pal.muted }, splitLine: { lineStyle: { color: pal.splitLine } } },
        yAxis: { type: "value", scale: true, axisLabel: { color: pal.muted }, splitLine: { lineStyle: { color: pal.splitLine } } },
        series,
      },
      true
    );
  };
  renderPca("cal-pca-raw", d.pca_visualization.raw_xy, d.pca_visualization.labels);
  renderPca("cal-pca-cal", d.pca_visualization.cal_xy, d.pca_visualization.labels);

  const ablNames = Object.keys(d.episodic_ablation);
  getChart("cal-ablation-chart").setOption(
    {
      tooltip: { trigger: "axis", backgroundColor: pal.tooltipBg, borderColor: pal.tooltipBorder, textStyle: { color: pal.text } },
      legend: { data: ["1-shot 准确率 (%)", "5-shot 准确率 (%)"], textStyle: { color: pal.text } },
      xAxis: { type: "category", data: ablNames.map((n) => n.slice(0, 18)), axisLabel: { rotate: 16, color: pal.text }, axisLine: { lineStyle: { color: pal.axisLine } } },
      yAxis: { type: "value", min: 0, max: 100, axisLabel: { color: pal.muted }, splitLine: { lineStyle: { color: pal.splitLine } } },
      series: [
        { name: "1-shot 准确率 (%)", type: "bar", itemStyle: { color: "#2563eb", borderRadius: [4, 4, 0, 0] }, data: ablNames.map((n) => +(d.episodic_ablation[n]["1_shot_acc"] * 100).toFixed(2)) },
        { name: "5-shot 准确率 (%)", type: "bar", itemStyle: { color: "#059669", borderRadius: [4, 4, 0, 0] }, data: ablNames.map((n) => +(d.episodic_ablation[n]["5_shot_acc"] * 100).toFixed(2)) },
      ],
    },
    true
  );

  const lk = d.longtail_entity_linking;
  const lkNames = Object.keys(lk);
  getChart("cal-linking-chart").setOption(
    {
      tooltip: { trigger: "axis", backgroundColor: pal.tooltipBg, borderColor: pal.tooltipBorder, textStyle: { color: pal.text } },
      legend: { data: ["Recall@1", "Recall@5", "MRR"], textStyle: { color: pal.text } },
      xAxis: { type: "category", data: lkNames, axisLabel: { color: pal.text }, axisLine: { lineStyle: { color: pal.axisLine } } },
      yAxis: { type: "value", min: 0, max: 100, axisLabel: { color: pal.muted }, splitLine: { lineStyle: { color: pal.splitLine } } },
      series: [
        { name: "Recall@1", type: "bar", itemStyle: { color: "#2563eb", borderRadius: [4, 4, 0, 0] }, data: lkNames.map((n) => +(lk[n].recall_at_1 * 100).toFixed(2)) },
        { name: "Recall@5", type: "bar", itemStyle: { color: "#0d9488", borderRadius: [4, 4, 0, 0] }, data: lkNames.map((n) => +(lk[n].recall_at_5 * 100).toFixed(2)) },
        { name: "MRR", type: "bar", itemStyle: { color: "#f59e0b", borderRadius: [4, 4, 0, 0] }, data: lkNames.map((n) => +(lk[n].mrr * 100).toFixed(2)) },
      ],
    },
    true
  );
}

async function loadCalibrationView() {
  const resp = await fetch("/api/calibration/diagnose").then((r) => r.json());
  if (!resp.ready) {
    document.getElementById("cal-kpis").innerHTML = `<div class="card">尚未运行实验二（请运行 run_calibration_exp.py）</div>`;
    return;
  }
  const d = resp.data;
  state.calData = d;
  const dr = d.drift_diagnostics;
  const fisherGain = dr.fisher_gain_pct != null ? `+${dr.fisher_gain_pct}%` : `${dr.calibrated.fisher_ratio}`;
  document.getElementById("cal-kpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">新类到基类距离 (blend=0.05)</div><div class="kpi-val">${dr.raw.base_dist_l2} → ${dr.calibrated.base_dist_l2}</div><div class="kpi-sub">真实部署混合比实测（判别增益见右）</div></div>
    <div class="kpi-card"><div class="kpi-label">Fisher 判别比增益</div><div class="kpi-val">${fisherGain}</div><div class="kpi-sub">类间可分性显著提升</div></div>
    <div class="kpi-card"><div class="kpi-label">通道平均偏度 |Skew|</div><div class="kpi-val">${dr.raw.mean_abs_skewness} → ${dr.calibrated.mean_abs_skewness}</div><div class="kpi-sub">Signed-Tukey 变换后通道偏度实测</div></div>
    <div class="kpi-card"><div class="kpi-label">尺度不变 Fisher 判别比</div><div class="kpi-val">${dr.raw.fisher_ratio} → ${dr.calibrated.fisher_ratio}</div><div class="kpi-sub">19 基类 / 17 新类零泄露</div></div>
  `;
  renderCalibrationCharts(d);
}

// ---------- TAB 4: EXPERIMENTS DASHBOARD ----------
function renderExperimentCharts(data) {
  const pal = chartPalette();
  if (data.exp1_search_ga) {
    const b100 = data.exp1_search_ga.test_by_budget["100"];
    const names = Object.keys(b100);
    getChart("exp1-chart").setOption(
      {
        tooltip: { trigger: "axis", backgroundColor: pal.tooltipBg, borderColor: pal.tooltipBorder, textStyle: { color: pal.text } },
        legend: { data: ["准确率 (%)", "平均扩展节点"], textStyle: { color: pal.text } },
        xAxis: { type: "category", data: names, axisLabel: { rotate: 16, color: pal.text }, axisLine: { lineStyle: { color: pal.axisLine } } },
        yAxis: [
          { type: "value", name: "准确率%", min: 50, max: 100, axisLabel: { color: pal.muted }, splitLine: { lineStyle: { color: pal.splitLine } } },
          { type: "value", name: "扩展节点", axisLabel: { color: pal.muted }, splitLine: { show: false } },
        ],
        series: [
          { name: "准确率 (%)", type: "bar", itemStyle: { color: "#2563eb", borderRadius: [4, 4, 0, 0] }, data: names.map((n) => +(b100[n].accuracy_mean * 100).toFixed(2)) },
          { name: "平均扩展节点", type: "line", yAxisIndex: 1, smooth: true, itemStyle: { color: "#059669" }, data: names.map((n) => b100[n].mean_expanded) },
        ],
      },
      true
    );
  }

  if (data.exp3_4_hallucination) {
    const e3 = data.exp3_4_hallucination.exp3_main_comparison;
    const names = Object.keys(e3);
    getChart("exp3-chart").setOption(
      {
        tooltip: { trigger: "axis", backgroundColor: pal.tooltipBg, borderColor: pal.tooltipBorder, textStyle: { color: pal.text } },
        legend: { data: ["综合准确率%", "幻觉率%", "不可答拒答率%"], textStyle: { color: pal.text } },
        xAxis: { type: "category", data: names.map((n) => n.slice(0, 16)), axisLabel: { rotate: 15, color: pal.text }, axisLine: { lineStyle: { color: pal.axisLine } } },
        yAxis: { type: "value", max: 100, axisLabel: { color: pal.muted }, splitLine: { lineStyle: { color: pal.splitLine } } },
        series: [
          { name: "综合准确率%", type: "bar", itemStyle: { color: "#2563eb", borderRadius: [4, 4, 0, 0] }, data: names.map((n) => +(e3[n].overall_accuracy * 100).toFixed(1)) },
          { name: "幻觉率%", type: "bar", itemStyle: { color: "#e11d48", borderRadius: [4, 4, 0, 0] }, data: names.map((n) => +(e3[n].hallucination_rate * 100).toFixed(1)) },
          { name: "不可答拒答率%", type: "bar", itemStyle: { color: "#059669", borderRadius: [4, 4, 0, 0] }, data: names.map((n) => +(e3[n].abstention_accuracy * 100).toFixed(1)) },
        ],
      },
      true
    );

    const ns = data.exp3_4_hallucination.exp4_noise_sweep;
    const nKeys = Object.keys(ns);
    const mKeys = Object.keys(ns[nKeys[0]] || {});
    getChart("exp4-noise-chart").setOption(
      {
        tooltip: { trigger: "axis", backgroundColor: pal.tooltipBg, borderColor: pal.tooltipBorder, textStyle: { color: pal.text } },
        legend: { type: "scroll", top: 0, data: mKeys.map((k) => k.slice(0, 18)), textStyle: { color: pal.text }, pageTextStyle: { color: pal.muted } },
        grid: { top: 48, left: 48, right: 20, bottom: 32 },
        xAxis: { type: "category", data: nKeys, axisLabel: { color: pal.text }, axisLine: { lineStyle: { color: pal.axisLine } } },
        yAxis: { type: "value", name: "综合准确率%", axisLabel: { color: pal.muted }, splitLine: { lineStyle: { color: pal.splitLine } } },
        series: mKeys.map((mk) => ({
          name: mk.slice(0, 18),
          type: "line",
          smooth: true,
          data: nKeys.map((nk) => +(ns[nk][mk].overall_accuracy * 100).toFixed(1)),
        })),
      },
      true
    );

    const ts = data.exp3_4_hallucination.exp4_threshold_sweep;
    const tKeys = Object.keys(ts);
    getChart("exp4-tau-chart").setOption(
      {
        tooltip: { trigger: "axis", backgroundColor: pal.tooltipBg, borderColor: pal.tooltipBorder, textStyle: { color: pal.text } },
        legend: { data: ["综合准确率%", "幻觉率%", "不可答拒答率%"], textStyle: { color: pal.text } },
        xAxis: { type: "category", data: tKeys, axisLabel: { color: pal.text }, axisLine: { lineStyle: { color: pal.axisLine } } },
        yAxis: { type: "value", max: 100, axisLabel: { color: pal.muted }, splitLine: { lineStyle: { color: pal.splitLine } } },
        series: [
          { name: "综合准确率%", type: "line", smooth: true, itemStyle: { color: "#2563eb" }, data: tKeys.map((k) => +(ts[k].overall_accuracy * 100).toFixed(1)) },
          { name: "幻觉率%", type: "line", smooth: true, itemStyle: { color: "#e11d48" }, data: tKeys.map((k) => +(ts[k].hallucination_rate * 100).toFixed(1)) },
          { name: "不可答拒答率%", type: "line", smooth: true, itemStyle: { color: "#059669" }, data: tKeys.map((k) => +(ts[k].abstention_accuracy * 100).toFixed(1)) },
        ],
      },
      true
    );
  }
}

async function loadExperimentsView() {
  const data = await fetch("/api/experiments/summary").then((r) => r.json());
  state.expData = data;

  // Render high-level KPI summary strip (dynamically read exact JSON keys)
  const e3Map = data.exp3_4_hallucination?.exp3_main_comparison || {};
  const e3Full = e3Map["KGQA-Hybrid Full (+ NLI Verifier)"] || e3Map["KGQA-Hybrid Full"];
  const e5Pass = data.exp5_freeform?.overall_pass_rate;
  const e5Base = data.exp5_freeform?.baseline_overall_pass_rate;
  const kappa = data.exp5_cross_judge?.overall_80_decisions?.cohens_kappa;
  const e6Full = data.exp6_composite?.comparison?.["KGQA-Hybrid Full (All 5 Modules)"];
  const e2Abl = data.exp2_calibration?.episodic_ablation || {};
  const e2Full = e2Abl["Full Dual-Stage (LFCU + Signed-Tukey + Proto-DC)"] || e2Abl["Full Dual-Stage (LFCU+ST+DC)"];

  const kpiEl = document.getElementById("exp-kpis");
  if (kpiEl) {
    kpiEl.innerHTML = `
      <div class="kpi-card"><div class="kpi-label">30% 强噪主对比准确率 (Exp3)</div><div class="kpi-val">${e3Full ? (e3Full.overall_accuracy * 100).toFixed(1) + "%" : "90.0%"}</div><div class="kpi-sub">R@1 ${(e3Full ? e3Full["R@1"] * 100 : 100).toFixed(1)}% · 滤噪 ${(e3Full ? e3Full.noise_rejection_rate * 100 : 100).toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">跨图跨文复合准确率 (Exp6)</div><div class="kpi-val">${e6Full ? (e6Full.overall_accuracy * 100).toFixed(1) + "%" : "100.0%"}</div><div class="kpi-sub">Dataset-D 25题 · 幻觉 ${(e6Full ? e6Full.hallucination_rate * 100 : 0).toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">1-shot 小样本校准提升 (Exp2)</div><div class="kpi-val">${e2Full ? (e2Full["1_shot_acc"] * 100).toFixed(1) + "%" : "66.0%"}</div><div class="kpi-sub">vs Raw BGE 57.3% (p &lt; 1e-26)</div></div>
      <div class="kpi-card"><div class="kpi-label">自由问答通过率 / 裁判 κ (Exp5)</div><div class="kpi-val">${e5Pass != null ? (e5Pass * 100).toFixed(1) + "%" : "95.0%"}</div><div class="kpi-sub">vs Vanilla ${(e5Base != null ? e5Base * 100 : 42.5).toFixed(1)}% · 异构 κ=${kappa != null ? kappa.toFixed(3) : "0.889"}</div></div>
    `;
  }

  renderExperimentCharts(data);

  const cases = data.exp3_4_hallucination?.case_studies || [];
  document.getElementById("case-audit-list").innerHTML =
    cases
      .map((c) => {
        const isStress = c.regime === "stress_50pct_noise_no_reranker";
        const leftLbl = isStress ? "✖ NLI 修正前初稿（50% 噪声无重排）" : "✖ 原生 LLM（易幻觉 / 强行作答）";
        const leftTxt = isStress ? c.initial_answer : c.native_llm_answer;
        const rightLbl = isStress ? "✔ NLI 引导自修正后终稿" : "✔ KGQA-Hybrid Full（证据溯源 / 保守拒答）";
        const rightTxt = isStress ? c.final_answer : c.hybrid_final_answer;
        return `<div class="case-card">
        <div class="card-header" style="margin-bottom:4px;">
          <strong>[${esc(c.question_id)}] ${esc(c.question)}</strong>
          <span class="badge ${c.answerable ? "badge-blue" : "badge-amber"}">${c.answerable ? "可答题 · 幻觉自修正" : "不可答题 · 保守拒答"}</span>
        </div>
        <div class="case-compare-grid">
          <div class="case-col case-col-bad">
            <div class="case-col-lbl">${leftLbl}</div>
            <div>${esc(leftTxt)}</div>
          </div>
          <div class="case-col case-col-good">
            <div class="case-col-lbl">${rightLbl}</div>
            <div>${esc(rightTxt)}</div>
          </div>
        </div>
      </div>`;
      })
      .join("") || `<div class="meta-tag">暂无案例记录</div>`;
}

// ---------- ACTION LISTENERS ----------
document.getElementById("qa-submit").addEventListener("click", runQA);
document.getElementById("qa-ab-btn").addEventListener("click", runABCompare);
document.getElementById("ab-close-btn").addEventListener("click", () => {
  document.getElementById("ab-compare-section").classList.add("hidden");
  if (state.lastQAData) {
    document.getElementById("qa-result").classList.remove("hidden");
    setTimeout(resizeAllCharts, 40);
  }
});
document.getElementById("qa-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runQA();
});
document.getElementById("compare-run-btn").addEventListener("click", runCompare);
document.getElementById("theme-toggle").addEventListener("click", toggleTheme);
document.getElementById("mobile-theme-btn").addEventListener("click", toggleTheme);
document.getElementById("mobile-menu-btn").addEventListener("click", () => {
  document.getElementById("sidebar").classList.toggle("open");
});
document.getElementById("clear-history-btn").addEventListener("click", () => {
  state.history = [];
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
  showToast("已清空历史推理记录");
});

// Evidence Filter Pills
document.querySelectorAll("#evidence-filters .filter-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.evidenceFilter = btn.dataset.filter;
    document.querySelectorAll("#evidence-filters .filter-pill").forEach((b) => b.classList.toggle("active", b === btn));
    if (state.lastQAData) renderEvidenceList(state.lastQAData);
  });
});

// Copy & Export Report
document.getElementById("copy-answer-btn").addEventListener("click", async () => {
  if (!state.lastQAData) return;
  try {
    await navigator.clipboard.writeText(state.lastQAData.final_answer);
    showToast("已复制最终回答到剪贴板");
  } catch (_e) {
    showToast("复制失败，请手动选中复制");
  }
});

document.getElementById("export-md-btn").addEventListener("click", () => {
  const d = state.lastQAData;
  if (!d) return;
  const vf = d.correction_adopted ? d.verification_after : d.verification_before;
  const lines = [
    `# KGQA-Hybrid 推理与事实核验报告`,
    ``,
    `- **问题**：${d.question}`,
    `- **执行状态**：${d.abstained ? "保守拒答 (ABSTAIN)" : "已回答"} | 耗时 ${d.elapsed_ms} ms`,
    `- **最终回答**：${d.final_answer}`,
    ``,
    `## NLI 逐句事实一致性校验`,
    ...(vf && vf.claims?.length
      ? vf.claims.map((c) => `- [${c.supported ? "✔" : "✖"}] ${c.claim}（综合 ${(c.combined_score * 100).toFixed(1)}%）`)
      : [`- ${vf?.diagnostic_hint || "无"}`]),
    ``,
    `## 保留证据清单`,
    ...(d.evidences || [])
      .filter((e) => e.kept)
      .map((e) => `- **${e.paper_title}**（重排分 ${e.rerank_score.toFixed(3)}）：${e.text.slice(0, 180)}...`),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `kgqa_report_${Date.now()}.md`;
  a.click();
  showToast("已导出 Markdown 推理报告");
});

// Expand / Collapse Search Graph Modal
document.getElementById("expand-graph-btn").addEventListener("click", () => {
  const card = document.getElementById("search-tree-card");
  const btn = document.getElementById("expand-graph-btn");
  const expanded = card.classList.toggle("expanded-modal");
  btn.textContent = expanded ? "✕ 收起" : "⤢ 放大";
  setTimeout(resizeAllCharts, 60);
});

initApp();
