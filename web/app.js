const SECTION_LABELS = {
  biology: "生物学机制 Biology",
  cancer_types: "相关癌种 Cancer Types",
  approved_drugs: "已获批药物 Approved Drugs",
  pipeline: "在研管线 Pipeline",
  resistance: "耐药机制 Resistance",
  risks: "风险评估 Risks",
};

const STATUS_META = {
  running: { label: "调研中…", cls: "badge-running" },
  awaiting_review: { label: "等待人工复核", cls: "badge-warn" },
  complete: { label: "已完成", cls: "badge-ok" },
  needs_review: { label: "含待复核结论", cls: "badge-warn" },
  rejected: { label: "已拦截", cls: "badge-err" },
  error: { label: "出错", cls: "badge-err" },
  incomplete: { label: "未完成", cls: "badge-warn" },
};

const DECISION_OPTIONS = [
  { action: "approve", label: "通过" },
  { action: "reject", label: "剔除" },
  { action: "keep", label: "保留标记" },
];

const form = document.getElementById("run-form");
const targetInput = document.getElementById("target-input");
const presetSelect = document.getElementById("preset-select");
const hitlCheckbox = document.getElementById("hitl-checkbox");
const runBtn = document.getElementById("run-btn");
const historySelect = document.getElementById("history-select");
const pipelineMeta = document.getElementById("pipeline-meta");
const pipelineBody = document.getElementById("pipeline-body");
const reportStatus = document.getElementById("report-status");
const reportBody = document.getElementById("report-body");
const filterBtns = document.querySelectorAll(".filter-btn");

let currentRunId = null;
let currentData = null;
let currentFilter = "all";
let reviewDecisions = {};
let pollTimer = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function makeBadge(status) {
  const info = STATUS_META[status] || { label: status || "未知", cls: "badge-warn" };
  return el("span", `badge ${info.cls}`, info.label);
}

function citationLink(cit) {
  const src = cit.source;
  const id = cit.id;
  if (src === "pubmed") {
    return { label: `PMID ${id}`, url: `https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(id)}/` };
  }
  if (src === "open_targets") {
    const isTarget = id.startsWith("ENSG");
    const url = isTarget
      ? `https://platform.opentargets.org/target/${encodeURIComponent(id)}`
      : `https://platform.opentargets.org/disease/${encodeURIComponent(id)}`;
    return { label: `Open Targets ${id}`, url };
  }
  if (src === "chembl") {
    return {
      label: `ChEMBL ${id}`,
      url: `https://www.ebi.ac.uk/chembl/compound_report_card/${encodeURIComponent(id)}/`,
    };
  }
  if (src === "clinicaltrials") {
    return { label: id, url: `https://clinicaltrials.gov/study/${encodeURIComponent(id)}` };
  }
  return { label: `${src}:${id}`, url: null };
}

function renderPipeline(data) {
  pipelineBody.replaceChildren();
  let metaText = "";
  if (data.duration_s != null) metaText = `总耗时 ${data.duration_s}s`;
  else if (data.status === "running") metaText = "实时更新中…";
  else if (data.status === "awaiting_review") metaText = "已暂停 · 等待人工复核";
  pipelineMeta.textContent = metaText;

  if (data.error) {
    pipelineBody.append(el("div", "step-error", data.error));
  }

  const steps = data.steps || [];
  if (!steps.length) {
    pipelineBody.append(
      el("p", "empty-hint", data.status === "running" ? "正在启动 MCP 工具并校验靶点…" : "暂无链路记录。")
    );
    return;
  }

  for (const step of steps) {
    const card = el("div", "step-card");
    card.append(el("span", `step-dot ${step.status || ""}`));

    const top = el("div", "step-top");
    top.append(el("span", "step-title", step.title));
    const durLabel =
      step.status === "awaiting_review"
        ? "等待复核"
        : step.duration_s != null
          ? `${step.duration_s}s`
          : "进行中";
    top.append(el("span", "step-dur", durLabel));
    card.append(top);

    if (step.summary) {
      card.append(el("p", "step-summary", step.summary));
    }
    if (step.error) {
      card.append(el("div", "step-error", step.error));
    }

    if (step.tools && step.tools.length) {
      const details = el("details", "step-details");
      details.append(el("summary", null, `查看 ${step.tools.length} 次工具调用`));
      const list = el("ul", "tool-list");
      for (const tool of step.tools) {
        const li = el("li", "tool-item");
        const row = el("div", "tool-row");
        row.append(el("span", "tool-name", tool.name));
        row.append(
          el("span", "step-dur", tool.duration_s != null ? `${tool.duration_s}s` : "…")
        );
        li.append(row);
        if (tool.args) li.append(el("span", "tool-args", tool.args));
        if (tool.error) li.append(el("span", "step-error", tool.error));
        list.append(li);
      }
      details.append(list);
      card.append(details);
    }

    if (step.plan && step.plan.length) {
      const details = el("details", "step-details");
      details.append(el("summary", null, "查看各章节研究重点"));
      const list = el("ul", "tool-list");
      for (const p of step.plan) {
        const li = el("li", "tool-item");
        li.append(el("span", "tool-name", p.label || p.section));
        if (p.focus) li.append(el("span", "tool-args", p.focus));
        list.append(li);
      }
      details.append(list);
      card.append(details);
    }

    pipelineBody.append(card);
  }
}

async function submitReview(submitBtn) {
  if (!currentData || !currentData.pending_review) return;
  submitBtn.disabled = true;
  submitBtn.textContent = "提交中…";
  const decisions = currentData.pending_review.map((item) => ({
    claim_key: item.claim_key,
    action: reviewDecisions[item.claim_key] || "keep",
  }));
  try {
    const res = await fetch(`/api/runs/${encodeURIComponent(currentRunId)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decisions }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "提交复核失败" }));
      alert(err.detail || "提交复核失败");
      submitBtn.disabled = false;
      submitBtn.textContent = "提交复核并继续";
      return;
    }
    currentData = await res.json();
    reviewDecisions = {};
    renderPipeline(currentData);
    renderReport(currentData);
    await fetchRuns(currentRunId);
  } catch (err) {
    alert(`请求失败: ${err.message}`);
    submitBtn.disabled = false;
    submitBtn.textContent = "提交复核并继续";
  }
}

function renderReport(data) {
  reportStatus.replaceChildren(makeBadge(data.status));
  reportBody.replaceChildren();

  if (data.error && !data.report) {
    reportBody.append(el("div", "reject-box", `运行失败：${data.error}`));
    return;
  }

  const report = data.report;
  if (!report) {
    reportBody.append(
      el(
        "p",
        "empty-hint",
        data.status === "running"
          ? "正在调研各章节并核查引用，完成后将在此展示结果…"
          : "本次运行尚未产出最终报告。"
      )
    );
    return;
  }

  if (report.status === "rejected") {
    reportBody.append(
      el("div", "reject-box", `输入校验未通过：${report.rejection_reason || "无效靶点"}`)
    );
    return;
  }

  const isAwaitingReview = data.status === "awaiting_review" && Array.isArray(data.pending_review);
  const pendingKeys = new Set((data.pending_review || []).map((p) => p.claim_key));

  // Target summary banner
  const banner = el("div", "target-banner");
  banner.append(el("div", "target-name", report.target));
  if (report.resolved_target) {
    const rt = report.resolved_target;
    const sub = el("div", "target-sub");
    sub.append(document.createTextNode(`${rt.symbol}`));
    if (rt.name) sub.append(document.createTextNode(` · ${rt.name} · `));
    else sub.append(document.createTextNode(" · "));
    const a = el("a", null, rt.ensembl_id);
    a.href = `https://platform.opentargets.org/target/${encodeURIComponent(rt.ensembl_id)}`;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    sub.append(a);
    banner.append(sub);
  }
  reportBody.append(banner);

  // Action bar when paused at human_review
  if (isAwaitingReview) {
    const bar = el("div", "review-bar");
    bar.append(
      el(
        "span",
        "review-bar-text",
        `流程已暂停：有 ${data.pending_review.length} 条结论需要人工复核，请逐条选择「通过 / 剔除 / 保留标记」后继续。`
      )
    );
    const submitBtn = el("button", "review-submit-btn", "提交复核并继续");
    submitBtn.type = "button";
    submitBtn.addEventListener("click", () => submitReview(submitBtn));
    bar.append(submitBtn);
    reportBody.append(bar);
  }

  // Sections
  let shownClaims = 0;
  for (const sec of report.sections || []) {
    const indexedClaims = (sec.claims || [])
      .map((claim, idx) => ({ claim, idx, key: `${sec.name}:${idx}` }))
      .filter(({ claim }) => currentFilter === "all" || claim.status === currentFilter);
    if (currentFilter !== "all" && !indexedClaims.length) continue;

    const block = el("article", "section-block");
    const head = el("div", "section-head");
    head.append(el("h3", null, SECTION_LABELS[sec.name] || sec.name));
    if (sec.status === "needs_review") {
      head.append(el("span", "badge badge-warn", "章节待复核"));
    }
    block.append(head);

    if (sec.summary) {
      block.append(el("p", "section-summary", sec.summary));
    }

    if (sec.note) {
      const noteText =
        sec.note === "turn limit reached"
          ? "已达检索轮次上限，已基于已获取证据生成结论（可确认是否需要补充）"
          : sec.note;
      block.append(el("p", "section-note", `备注：${noteText}`));
    }

    if (!indexedClaims.length) {
      block.append(el("p", "step-summary", "该章节暂无结论。"));
    } else {
      const ul = el("ul", "claim-list");
      for (const { claim, key } of indexedClaims) {
        shownClaims += 1;
        const canDecide = isAwaitingReview && pendingKeys.has(key);
        const chosen = reviewDecisions[key] || "keep";
        const li = el("li", `claim-item${canDecide && chosen === "reject" ? " is-rejected" : ""}`);
        li.append(el("p", "claim-text", claim.text));

        if (claim.review_reason) {
          li.append(el("p", "review-reason", `复核原因：${claim.review_reason}`));
        }

        const footer = el("div", "claim-footer");
        const isOk = claim.status === "supported";
        footer.append(
          el("span", `badge ${isOk ? "badge-ok" : "badge-warn"}`, isOk ? "已验证" : "待复核")
        );
        for (const cit of claim.citations || []) {
          const info = citationLink(cit);
          if (info.url) {
            const a = el("a", "cite-chip", info.label);
            a.href = info.url;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            footer.append(a);
          } else {
            footer.append(el("span", "cite-chip", info.label));
          }
        }

        if (canDecide) {
          const group = el("div", "decision-group");
          group.setAttribute("role", "group");
          group.setAttribute("aria-label", "人工复核决策");
          for (const opt of DECISION_OPTIONS) {
            const btn = el(
              "button",
              `decision-btn${chosen === opt.action ? " active" : ""}`,
              opt.label
            );
            btn.type = "button";
            btn.dataset.action = opt.action;
            btn.addEventListener("click", () => {
              reviewDecisions[key] = opt.action;
              renderReport(currentData);
            });
            group.append(btn);
          }
          footer.append(group);
        }

        li.append(footer);
        ul.append(li);
      }
      block.append(ul);
    }

    reportBody.append(block);
  }

  if (currentFilter !== "all" && shownClaims === 0) {
    reportBody.append(el("p", "empty-hint", "当前筛选条件下没有匹配的结论。"));
  }
}

async function fetchRuns(selectId = null) {
  const res = await fetch("/api/runs");
  const { runs } = await res.json();
  historySelect.replaceChildren();

  if (!runs.length) {
    historySelect.append(el("option", null, "暂无历史记录"));
    return;
  }

  for (const r of runs) {
    const opt = document.createElement("option");
    opt.value = r.run_id;
    const statusLabel = (STATUS_META[r.status] || {}).label || r.status;
    const dur = r.duration_s != null ? ` · ${r.duration_s}s` : "";
    opt.textContent = `${r.target} (${statusLabel}${dur})`;
    historySelect.append(opt);
  }

  const targetId = selectId || currentRunId || runs[0].run_id;
  if (runs.some((r) => r.run_id === targetId)) {
    historySelect.value = targetId;
    if (targetId !== currentRunId) {
      await loadRun(targetId);
    }
  }
}

async function loadRun(runId) {
  clearTimeout(pollTimer);
  if (runId !== currentRunId) {
    reviewDecisions = {};
  }
  currentRunId = runId;
  const res = await fetch(`/api/runs/${encodeURIComponent(runId)}`);
  if (!res.ok) return;
  currentData = await res.json();
  renderPipeline(currentData);
  renderReport(currentData);

  if (currentData.status === "running") {
    runBtn.disabled = true;
    pollTimer = setTimeout(() => loadRun(runId), 1500);
  } else {
    runBtn.disabled = false;
    fetchRuns(runId).catch(() => {});
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const target = targetInput.value.trim();
  if (!target) return;

  const sections =
    presetSelect.value === "quick" ? ["biology", "cancer_types"] : null;

  runBtn.disabled = true;
  try {
    const res = await fetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target,
        sections,
        use_planner: true,
        human_in_the_loop: hitlCheckbox.checked,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "启动失败" }));
      alert(err.detail || "启动失败");
      runBtn.disabled = false;
      return;
    }
    const { run_id } = await res.json();
    await fetchRuns(run_id);
    await loadRun(run_id);
  } catch (err) {
    alert(`请求失败: ${err.message}`);
    runBtn.disabled = false;
  }
});

historySelect.addEventListener("change", () => {
  if (historySelect.value) {
    loadRun(historySelect.value);
  }
});

for (const btn of filterBtns) {
  btn.addEventListener("click", () => {
    currentFilter = btn.dataset.filter;
    for (const b of filterBtns) b.classList.toggle("active", b === btn);
    if (currentData) renderReport(currentData);
  });
}

fetchRuns();
