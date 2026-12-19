/* E-CommRAG 控制台前端：原生 JS，无构建步骤。 */
(() => {
  "use strict";

  const $ = (selector, scope = document) => scope.querySelector(selector);
  const $$ = (selector, scope = document) => Array.from(scope.querySelectorAll(selector));

  const state = {
    sessionId: localStorage.getItem("ecomm_session") || crypto.randomUUID(),
    lastResponse: null,
    evalReport: null,
    loaded: new Set(),
    skus: [],
  };
  localStorage.setItem("ecomm_session", state.sessionId);

  const ROUTE_LABEL = { doc: "文档类", param: "参数类", compliance: "合规类", chitchat: "通用/闲聊" };
  const REASON_LABEL = {
    knowledge_gap: "知识缺口",
    recall_miss: "召回缺失",
    generation_wrong: "答案错误",
    route_wrong: "路由错误",
    slot_wrong: "槽位错误",
    compliance_misjudge: "合规误判",
    citation_wrong: "引用不符",
  };

  // ---------- 基础工具 ----------
  function esc(text) {
    return String(text == null ? "" : text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmt(text) {
    return esc(text)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\[(\d+)\]/g, '<span class="badge ghost">[$1]</span>')
      .replace(/\n/g, "<br>");
  }

  function toast(message) {
    const node = $("#toast");
    node.textContent = message;
    node.classList.add("show");
    clearTimeout(node._timer);
    node._timer = setTimeout(() => node.classList.remove("show"), 2600);
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const payload = await response.json();
        detail = payload.detail || detail;
      } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    return response.json();
  }

  function pct(value) {
    return `${(Number(value || 0) * 100).toFixed(1)}%`;
  }

  function scoreBar(value) {
    return `<div class="score-bar"><i style="width:${Math.max(2, Math.min(100, value * 100))}%"></i></div>`;
  }

  // ---------- 页面切换 ----------
  function switchPage(name) {
    $$("#nav button").forEach((btn) => btn.classList.toggle("active", btn.dataset.page === name));
    $$(".page").forEach((page) => page.classList.toggle("active", page.id === `page-${name}`));
    if (!state.loaded.has(name)) {
      state.loaded.add(name);
      if (name === "kb") loadKb();
      if (name === "params") loadParams();
      if (name === "traces") loadTraces();
      if (name === "eval") loadEvalReport();
    }
  }

  // ---------- 系统信息 ----------
  async function loadSystem() {
    try {
      const detail = await api("/api/system/detail");
      const sys = detail.system;
      $("#sideChips").innerHTML = [
        sys.vector_backend,
        sys.embedding_backend,
        sys.rerank_backend,
        sys.llm_provider,
        sys.db_backend,
      ].map((item) => `<span class="mini-chip">${esc(item)}</span>`).join("");
      $("#sideIndex").textContent = `索引 ${sys.index_version} · ${sys.doc_count} 文档 / ${sys.chunk_count} 块`;
      const mode = `embedding=${sys.embedding_backend} · rerank=${sys.rerank_backend} · store=${sys.vector_backend} · db=${sys.db_backend} · threshold=${sys.threshold}`;
      const node = $("#archMode");
      if (node) node.textContent = mode;
    } catch (error) {
      toast(`系统信息加载失败：${error.message}`);
    }
  }

  // ---------- 示例问题 ----------
  async function loadSamples() {
    try {
      const samples = await api("/api/samples");
      const chips = [];
      Object.keys(samples).forEach((route) => {
        (samples[route] || []).slice(0, 3).forEach((question) => {
          chips.push(`<button class="sample-chip" data-q="${esc(question)}">${esc(question)}</button>`);
        });
      });
      $("#samples").innerHTML = chips.join("");
      $$("#samples .sample-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          $("#chatInput").value = chip.dataset.q;
          sendChat();
        });
      });
    } catch (_) { /* 示例为空不阻塞 */ }
  }

  // ---------- 问答 ----------
  function appendMessage(role, html) {
    const node = document.createElement("div");
    node.className = `msg ${role}`;
    node.innerHTML = `<div class="avatar">${role === "user" ? "我" : "AI"}</div><div class="bubble">${html}</div>`;
    $("#chatLog").appendChild(node);
    $("#chatLog").scrollTop = $("#chatLog").scrollHeight;
    return node;
  }

  async function sendChat() {
    const input = $("#chatInput");
    const query = input.value.trim();
    if (!query) return;
    input.value = "";
    input.style.height = "auto";
    appendMessage("user", `<div class="answer">${esc(query)}</div>`);
    const bubble = appendMessage("bot", `<div class="answer"><span class="loading"></span> 检索与生成中…</div>`);

    try {
      const response = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({ query, session_id: state.sessionId }),
      });
      state.lastResponse = response;
      renderAnswer(bubble, response);
      renderRequestPanel(response);
      refreshTraceStats();
    } catch (error) {
      bubble.querySelector(".bubble").innerHTML = `<div class="answer" style="color:var(--bad)">请求失败：${esc(error.message)}</div>`;
    }
  }

  function renderAnswer(node, response) {
    const route = response.route;
    const rejected = Boolean(response.retrieval && response.retrieval.rejected) || /拒答|违规/.test(response.answer);
    const chips = response.citations
      .map((cite) => `<button class="cite" data-doc="${esc(cite.doc_id)}" data-page="${cite.page}">[${cite.index}] ${esc(cite.doc_name)} · P${cite.page}</button>`)
      .join("");
    const paramTable = response.param && response.param.items && response.param.items.length
      ? `<div class="quote">${response.param.items.map((item) => `${esc(item.param_name)}：<strong>${esc(item.param_value)}${esc(item.unit || "")}</strong>`).join("　")}</div>`
      : "";
    const compliance = response.compliance
      ? `<div class="quote">合规判定：<strong>${esc(response.compliance.verdict)}</strong>　${esc(response.compliance.reason || "")}</div>`
      : "";

    node.querySelector(".bubble").innerHTML = `
      <div class="answer">${fmt(response.answer)}</div>
      ${paramTable}
      ${compliance}
      ${chips ? `<div class="quote">${chips}</div>` : ""}
      <div class="meta">
        <span class="badge ${route.route}">${ROUTE_LABEL[route.route] || route.route}</span>
        <span class="badge ${rejected ? "bad" : "ok"}">${rejected ? "拒绝/转人工" : "已生成"}</span>
        <span class="badge ghost">置信度 ${route.confidence}</span>
        <span class="badge ghost">${response.latency_ms} ms</span>
        <span class="badge ghost">${esc(response.generation_mode)}</span>
        <button class="btn small" data-fb="up" data-trace="${response.trace_id}">有用</button>
        <button class="btn small" data-fb="down" data-trace="${response.trace_id}">不准</button>
        <span class="mono" style="color:var(--muted)">${esc(response.trace_id.slice(0, 8))}</span>
      </div>`;

    node.querySelectorAll("[data-fb]").forEach((button) => {
      button.addEventListener("click", async () => {
        try {
          const result = await api("/api/feedback", {
            method: "POST",
            body: JSON.stringify({ trace_id: button.dataset.trace, value: button.dataset.fb, comment: "" }),
          });
          toast(result.reason_code ? `已记录，归因：${REASON_LABEL[result.reason_code] || result.reason_code}` : "已记录反馈");
          refreshTraceStats();
        } catch (error) {
          toast(`反馈失败：${error.message}`);
        }
      });
    });

    node.querySelectorAll(".cite").forEach((chip) => {
      chip.addEventListener("click", () => {
        const cite = (state.lastResponse?.citations || []).find((item) => String(item.page) === chip.dataset.page && item.doc_id === chip.dataset.doc);
        if (cite) {
          appendMessage("bot", `<div class="answer"><strong>引用原文</strong><br>《${esc(cite.doc_name)}》第 ${cite.page} 页<br><span style="color:#475569">${esc(cite.snippet)}</span></div>`);
        }
      });
    });
  }

  function renderRequestPanel(response) {
    const retrieval = response.retrieval;
    $("#reqTrace").textContent = response.trace_id.slice(0, 8);
    const top1 = retrieval ? retrieval.top1_score : null;
    const threshold = retrieval ? retrieval.threshold : null;
    $("#reqMeta").className = "";
    $("#reqMeta").innerHTML = `
      <div class="kv"><span class="k">原始问题</span><span class="v">${esc(response.route.resolved_query)}</span></div>
      <div class="kv"><span class="k">路由依据</span><span class="v">${esc(response.route.reason)}</span></div>
      <div class="kv"><span class="k">Top-1 相关分</span><span class="v">${top1 == null ? "-" : top1.toFixed(3)} / 阈值 ${threshold == null ? "-" : threshold}</span></div>
      <div class="kv"><span class="k">生成模式</span><span class="v">${esc(response.generation_mode)}</span></div>
      <div class="kv"><span class="k">耗时</span><span class="v">${response.latency_ms} ms</span></div>
      ${retrieval && retrieval.reject_reason ? `<div class="kv"><span class="k">拒答原因</span><span class="v" style="color:var(--bad)">${esc(retrieval.reject_reason)}</span></div>` : ""}
      ${retrieval && retrieval.conflict_note ? `<div class="kv"><span class="k">版本冲突</span><span class="v">${esc(retrieval.conflict_note)}</span></div>` : ""}
    `;

    const hits = retrieval ? retrieval.reranked : [];
    $("#reqHits").className = hits.length ? "" : "empty";
    $("#reqHits").innerHTML = hits.length
      ? hits.map((hit) => `
        <div class="hit">
          <div class="row"><span class="doc">${esc(hit.doc_name)} · P${hit.page}</span><span class="num">${hit.rerank_score.toFixed(3)}</span></div>
          ${scoreBar(hit.rerank_score)}
          <div class="txt">${esc(hit.text)}</div>
        </div>`).join("")
      : "本次未进入检索链路";

    $("#reqCites").innerHTML = (response.citations || []).map((cite) => `
      <div class="kv"><span class="k">[${cite.index}]</span><span class="v" style="font-weight:500">${esc(cite.doc_name)} · P${cite.page}</span></div>
    `).join("");
  }

  // ---------- 检索链路 ----------
  async function runTrace() {
    const query = $("#traceQuery").value.trim();
    if (!query) {
      toast("请输入检索问题");
      return;
    }
    $("#traceRoute").innerHTML = `<span class="loading"></span> 检索中…`;
    try {
      const data = await api("/api/search", { method: "POST", body: JSON.stringify({ query, top_k: 5 }) });
      $("#traceRoute").innerHTML = `
        <div class="toolbar" style="gap:14px">
          <span class="badge ${data.route.route}">${ROUTE_LABEL[data.route.route] || data.route.route}</span>
          <span class="page-desc">消解后：${esc(data.route.resolved_query)}</span>
          <span class="page-desc">耗时 ${data.latency_ms} ms · 阈值 ${data.threshold}</span>
        </div>`;
      const columns = [
        ["稠密召回", data.retrieval.dense, "dense_score"],
        ["BM25 召回", data.retrieval.sparse, "sparse_score"],
        ["RRF 融合", data.retrieval.fused, "rrf_score"],
        ["精排 Top-5", data.retrieval.reranked, "rerank_score"],
      ];
      $("#traceColumns").innerHTML = columns.map(([title, hits, key]) => `
        <div class="card card-pad">
          <h3 class="card-title">${title} <span class="tag">${hits.length}</span></h3>
          ${hits.length ? hits.map((hit) => `
            <div class="hit">
              <div class="row"><span class="doc">${esc(hit.doc_id)} · P${hit.page}</span><span class="num">${Number(hit[key]).toFixed(4)}</span></div>
              <div class="txt">${esc(hit.text)}</div>
            </div>`).join("") : '<div class="empty">无结果</div>'}
        </div>`).join("");
    } catch (error) {
      $("#traceRoute").innerHTML = `<span style="color:var(--bad)">检索失败：${esc(error.message)}</span>`;
    }
  }

  // ---------- 知识库 ----------
  async function loadKb() {
    try {
      const docs = await api("/api/kb/docs");
      renderKb(docs);
      $("#kbSearch").oninput = () => {
        const keyword = $("#kbSearch").value.trim();
        renderKb(docs.filter((doc) => !keyword || `${doc.doc_id}${doc.title}${doc.category}`.includes(keyword)));
      };
    } catch (error) {
      $("#kbBody").innerHTML = `<tr><td colspan="5" class="empty">加载失败：${esc(error.message)}</td></tr>`;
    }
  }

  function renderKb(docs) {
    $("#kbBody").innerHTML = docs.length ? docs.map((doc) => `
      <tr data-doc="${esc(doc.doc_id)}" style="cursor:pointer">
        <td><div style="font-weight:550">${esc(doc.title)}</div><div class="mono" style="color:var(--muted)">${esc(doc.doc_id)} · ${esc(doc.file_name)}</div></td>
        <td>${esc(doc.category)}</td>
        <td>${esc(doc.version)}</td>
        <td>${esc(doc.effective_date)}</td>
        <td class="num">${doc.chunks}</td>
      </tr>`).join("") : '<tr><td colspan="5" class="empty">没有匹配的文档</td></tr>';

    $$("#kbBody tr[data-doc]").forEach((row) => {
      row.addEventListener("click", () => loadKbDetail(row.dataset.doc));
    });
  }

  async function loadKbDetail(docId) {
    $("#kbDetail").className = "doc-detail";
    $("#kbDetail").innerHTML = '<span class="loading"></span> 加载中…';
    try {
      const detail = await api(`/api/kb/docs/${encodeURIComponent(docId)}`);
      const meta = detail.meta;
      $("#kbDetail").innerHTML = `
        <div class="kv"><span class="k">文档</span><span class="v">${esc(meta.title)}</span></div>
        <div class="kv"><span class="k">分类 / 部门</span><span class="v">${esc(meta.category)} / ${esc(meta.dept || "-")}</span></div>
        <div class="kv"><span class="k">版本 / 生效</span><span class="v">${esc(meta.version)} / ${esc(meta.effective_date)}</span></div>
        <div class="kv"><span class="k">来源</span><span class="v">${meta.source_url ? `<a href="${esc(meta.source_url)}" target="_blank" rel="noreferrer">${esc(meta.source || "公开链接")}</a>` : esc(meta.source || "-")}</span></div>
        <div class="kv"><span class="k">父块 / 子块</span><span class="v">${detail.parents.length} / ${detail.chunks.length}</span></div>
        <div style="margin-top:10px">${detail.parents.map((parent) => `
          <div class="parent-block">
            <div class="ph">${esc(parent.parent_id)} · P${parent.page} · ${esc(parent.heading || "正文")}</div>
            <div class="pt">${esc(parent.text)}</div>
          </div>`).join("")}</div>`;
    } catch (error) {
      $("#kbDetail").innerHTML = `<span style="color:var(--bad)">加载失败：${esc(error.message)}</span>`;
    }
  }

  async function rebuildIndex() {
    const button = $("#rebuildBtn");
    button.disabled = true;
    button.innerHTML = '<span class="loading"></span> 重建中';
    try {
      const data = await api("/api/index/rebuild", { method: "POST" });
      const report = data.report;
      toast(`索引 ${report.version}：文档 ${report.doc_count}，子块 ${report.chunk_count}，新编码 ${report.reencoded}，新增 ${report.added.length}，更新 ${report.updated.length}`);
      await loadSystem();
      await loadKb();
    } catch (error) {
      toast(`重建失败：${error.message}`);
    } finally {
      button.disabled = false;
      button.textContent = "增量重建索引";
    }
  }

  // ---------- 参数库 ----------
  async function loadParams(skuId) {
    if (skuId === undefined) {
      return loadParamsImpl();
    }
    try {
      const data = await api(`/api/params?sku_id=${encodeURIComponent(skuId)}`);
      renderParams(data.rows);
    } catch (error) {
      toast(`参数加载失败：${error.message}`);
    }
  }

  function renderParams(rows) {
    $("#paramBody").innerHTML = rows.length ? rows.map((row) => `
      <tr>
        <td><div>${esc(row.sku_name)}</div><div class="mono" style="color:var(--muted)">${esc(row.sku_id)}</div></td>
        <td>${esc(row.param_name)}</td>
        <td><strong>${esc(row.param_value)}${esc(row.unit || "")}</strong></td>
        <td>${esc(row.update_time)}</td>
        <td>${row.source_url ? `<a href="${esc(row.source_url)}" target="_blank" rel="noreferrer">规格页</a>` : "-"}</td>
      </tr>`).join("") : '<tr><td colspan="5" class="empty">暂无数据</td></tr>';
  }

  async function loadParams(skuId) {
    if (skuId === undefined) {
      return loadParamsImpl();
    }
    try {
      const data = await api(`/api/params?sku_id=${encodeURIComponent(skuId)}`);
      renderParams(data.rows);
    } catch (error) {
      toast(`参数加载失败：${error.message}`);
    }
  }

  async function loadParamsImpl() {
    try {
      const data = await api("/api/params");
      state.skus = data.skus;
      const select = $("#skuSelect");
      select.innerHTML = '<option value="">全部 SKU</option>' + data.skus
        .map((sku) => `<option value="${esc(sku.sku_id)}">${esc(sku.sku_name)}（${sku.param_count}）</option>`).join("");
      select.onchange = () => loadParams(select.value);
      renderParams(data.rows);
    } catch (error) {
      $("#paramBody").innerHTML = `<tr><td colspan="5" class="empty">加载失败：${esc(error.message)}</td></tr>`;
    }
  }

  // ---------- 合规 ----------
  async function checkCompliance() {
    const text = $("#compInput").value.trim();
    if (!text) {
      toast("请输入待检测文案");
      return;
    }
    $("#compResult").className = "empty";
    $("#compResult").innerHTML = '<span class="loading"></span> 检测中…';
    try {
      const result = await api("/api/compliance/check", { method: "POST", body: JSON.stringify({ text }) });
      const verdictText = { pass: "未发现违规", violation: "违规", suspect: "疑似违规" }[result.verdict] || result.verdict;
      $("#compResult").className = "";
      $("#compResult").innerHTML = `
        <div class="verdict ${result.verdict}"><strong>${verdictText}</strong>　${esc(result.reason || "")}</div>
        ${result.hits && result.hits.length ? `<div style="margin-top:10px">${result.hits.map((hit) => `
          <div class="hit-item">
            <span class="word">${esc(hit.word || hit.category)}</span>
            <span class="badge ghost">${esc(hit.category)}</span>
            <span class="badge ghost">${esc(hit.level)}</span>
            <div class="page-desc">依据：${esc(hit.basis || "-")}　建议：${esc(hit.suggestion || "-")}</div>
          </div>`).join("")}</div>` : ""}
        ${result.suggestion ? `<div class="quote" style="margin-top:10px">${esc(result.suggestion)}</div>` : ""}`;
    } catch (error) {
      $("#compResult").className = "empty";
      $("#compResult").textContent = `检测失败：${error.message}`;
    }
  }

  // ---------- 评测 ----------
  async function loadEvalReport() {
    try {
      const report = await api("/api/eval/report");
      state.evalReport = report;
      renderEval(report);
    } catch (_) {
      $("#evalBody").className = "empty";
      $("#evalBody").textContent = "尚未生成评测报告，点击「重新跑评测」。";
    }
  }

  async function runEval() {
    const button = $("#runEvalBtn");
    button.disabled = true;
    button.innerHTML = '<span class="loading"></span> 评测中（120 条）';
    $("#evalBody").className = "empty";
    $("#evalBody").innerHTML = '<span class="loading"></span> 正在逐条跑测试集…';
    try {
      const report = await api("/api/eval/run", { method: "POST", body: JSON.stringify({ limit: 0, include_baseline: true }) });
      state.evalReport = report;
      renderEval(report);
      toast(`评测完成：准确率 ${pct(report.overall.accuracy)}，Recall@5 ${pct(report.overall.recall_at_5)}`);
    } catch (error) {
      $("#evalBody").className = "empty";
      $("#evalBody").textContent = `评测失败：${error.message}`;
    } finally {
      button.disabled = false;
      button.textContent = "重新跑评测";
    }
  }

  function metricCard(label, value, sub, tone) {
    return `<div class="card metric"><div class="label">${label}</div><div class="value ${tone || ""}">${value}</div><div class="sub">${sub}</div></div>`;
  }

  function renderEval(report) {
    const overall = report.overall;
    const baseline = report.baseline;
    $("#evalStamp").textContent = `生成于 ${report.generated_at} · 索引 ${report.index_version}`;
    $("#evalBody").className = "";
    $("#evalBody").innerHTML = `
      <div class="grid grid-4">
        ${metricCard("端到端准确率", pct(overall.accuracy), `${report.total} 条用例，关键词/精确值判分`, "ok")}
        ${metricCard("Recall@5", pct(overall.recall_at_5), baseline ? `基线 ${pct(baseline.recall_at_5)}` : "文档级召回", "brand")}
        ${metricCard("MRR@5", Number(overall.mrr_at_5).toFixed(3), baseline ? `基线 ${Number(baseline.mrr_at_5).toFixed(3)}` : "", "brand")}
        ${metricCard("Top-1 命中率", pct(overall.top1_accuracy), baseline ? `基线 ${pct(baseline.top1_accuracy)}` : "", "brand")}
      </div>
      <div class="grid grid-4" style="margin-top:14px">
        ${metricCard("幻觉率", pct(overall.hallucination_rate), "句级 token 支撑率反推", overall.hallucination_rate > 0.05 ? "warn" : "ok")}
        ${metricCard("引用率", pct(overall.citation_rate), "答案带 [n] 引用的比例", "ok")}
        ${metricCard("P95 延迟", `${overall.p95_latency_ms} ms`, "单条问答端到端", "brand")}
        ${metricCard("拒答率", pct(overall.reject_rate), "文档类问题中低于阈值", "warn")}
      </div>

      <div class="grid grid-3" style="margin-top:14px">
        <div class="card card-pad">
          <h3 class="card-title">分类型表现</h3>
          <div class="kv"><span class="k">文档类（60）准确率</span><span class="v">${pct(report.by_type.doc.accuracy)}</span></div>
          <div class="kv"><span class="k">文档类 Recall@5</span><span class="v">${pct(report.by_type.doc.recall_at_5)}</span></div>
          <div class="kv"><span class="k">无答案拒答准确率</span><span class="v">${pct(report.by_type.doc.no_answer_accuracy)}</span></div>
          <div class="kv"><span class="k">参数类（30）准确率</span><span class="v">${pct(report.by_type.param.accuracy)}</span></div>
          <div class="kv"><span class="k">合规类（30）准确率</span><span class="v">${pct(report.by_type.compliance.accuracy)}</span></div>
        </div>
        <div class="card card-pad">
          <h3 class="card-title">与基线对比 <span class="tag">同测试集</span></h3>
          ${baseline ? `
            <div class="compare">
              <span>Recall@5</span><div class="bar"><i class="full" style="width:${overall.recall_at_5 * 100}%"></i></div><span class="num">${pct(overall.recall_at_5)}</span>
              <span style="color:var(--muted)">基线</span><div class="bar"><i class="base" style="width:${baseline.recall_at_5 * 100}%"></i></div><span class="num" style="color:var(--muted)">${pct(baseline.recall_at_5)}</span>
              <span>MRR@5</span><div class="bar"><i class="full" style="width:${overall.mrr_at_5 * 100}%"></i></div><span class="num">${Number(overall.mrr_at_5).toFixed(3)}</span>
              <span style="color:var(--muted)">基线</span><div class="bar"><i class="base" style="width:${baseline.mrr_at_5 * 100}%"></i></div><span class="num" style="color:var(--muted)">${Number(baseline.mrr_at_5).toFixed(3)}</span>
              <span>Top-1</span><div class="bar"><i class="full" style="width:${overall.top1_accuracy * 100}%"></i></div><span class="num">${pct(overall.top1_accuracy)}</span>
              <span style="color:var(--muted)">基线</span><div class="bar"><i class="base" style="width:${baseline.top1_accuracy * 100}%"></i></div><span class="num" style="color:var(--muted)">${pct(baseline.top1_accuracy)}</span>
            </div>
            <div class="footer-note">${esc(baseline.label)}，共 ${baseline.total} 条有答案用例。</div>` : ""}
        </div>
        <div class="card card-pad">
          <h3 class="card-title">本次运行形态</h3>
          <div class="kv"><span class="k">向量化</span><span class="v">${esc(report.mode.embedding)}</span></div>
          <div class="kv"><span class="k">精排</span><span class="v">${esc(report.mode.rerank)}</span></div>
          <div class="kv"><span class="k">向量库</span><span class="v">${esc(report.mode.vector_store)}</span></div>
          <div class="kv"><span class="k">生成</span><span class="v">${esc(report.mode.llm)}</span></div>
          <div class="kv"><span class="k">拒答阈值</span><span class="v">${report.threshold}</span></div>
          <div class="footer-note">切换 bge-m3 / bge-reranker / Milvus / Qwen 后重跑即可对比，指标口径不变。</div>
        </div>
      </div>

      <div class="card card-pad" style="margin-top:14px">
        <h3 class="card-title">未通过用例 <span class="tag">${report.failures.length}</span></h3>
        <table>
          <thead><tr><th>ID</th><th>问题</th><th>原因</th></tr></thead>
          <tbody>${report.failures.map((item) => `
            <tr><td class="mono">${esc(item.id)}</td><td>${esc(item.question)}</td><td class="page-desc">${esc(item.detail || "-")}</td></tr>`).join("")}</tbody>
        </table>
      </div>`;
  }

  // ---------- Trace ----------
  async function loadTraces() {
    try {
      const onlyBad = $("#onlyBad").checked ? "&only_bad=true" : "";
      const data = await api(`/api/traces?limit=50${onlyBad}`);
      renderTraceStats(data.stats);
      renderTraces(data.items);
    } catch (error) {
      $("#traceBody").innerHTML = `<tr><td colspan="8" class="empty">加载失败：${esc(error.message)}</td></tr>`;
    }
  }

  function renderTraceStats(stats) {
    $("#traceStats").innerHTML = [
      ["总请求", stats.total, "trace 总量"],
      ["拒答率", pct(stats.reject_rate), `${stats.rejects} 次拒答`],
      ["正反馈", stats.feedback_up, "用户点「有用」"],
      ["负反馈", stats.feedback_down, "用户点「不准」"],
    ].map(([label, value, sub]) => metricCard(label, value, sub, "")).join("");
  }

  function renderTraces(items) {
    $("#traceBody").innerHTML = items.length ? items.map((item) => `
      <tr>
        <td class="mono">${esc((item.created_at || "").replace("T", " ").slice(5))}</td>
        <td><details><summary class="clip">${esc(item.query)}</summary><div class="page-desc" style="max-width:520px;white-space:pre-wrap">${esc(item.answer || "")}</div></details></td>
        <td><span class="badge ${item.route}">${ROUTE_LABEL[item.route] || item.route}</span></td>
        <td class="num">${Number(item.top1_score || 0).toFixed(2)}</td>
        <td class="num">${item.latency_ms}</td>
        <td>${item.reject_reason ? '<span class="badge bad">拒答</span>' : '<span class="badge ok">通过</span>'}</td>
        <td>${item.feedback === "down" ? '<span class="badge bad">点踩</span>' : item.feedback === "up" ? '<span class="badge ok">有用</span>' : '<span class="badge ghost">-</span>'}</td>
        <td class="mono" style="color:var(--muted)">${esc(item.trace_id.slice(0, 8))}</td>
      </tr>`).join("") : '<tr><td colspan="8" class="empty">暂无记录，先去问几个问题</td></tr>';
  }

  async function refreshTraceStats() {
    try {
      const data = await api("/api/traces?limit=1");
      renderTraceStats(data.stats);
    } catch (_) { /* ignore */ }
  }

  // ---------- 事件绑定 ----------
  function bind() {
    $$("#nav button").forEach((button) => button.addEventListener("click", () => switchPage(button.dataset.page)));
    $("#sendBtn").addEventListener("click", sendChat);
    $("#chatInput").addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendChat();
      }
    });
    $("#chatInput").addEventListener("input", (event) => {
      const node = event.target;
      node.style.height = "auto";
      node.style.height = `${Math.min(node.scrollHeight, 120)}px`;
    });
    $("#newSession").addEventListener("click", () => {
      state.sessionId = crypto.randomUUID();
      localStorage.setItem("ecomm_session", state.sessionId);
      $("#chatLog").innerHTML = "";
      toast("已新建会话");
    });

    $("#traceBtn").addEventListener("click", runTrace);
    $("#traceQuery").addEventListener("keydown", (event) => {
      if (event.key === "Enter") runTrace();
    });

    $("#kbReload").addEventListener("click", loadKb);
    $("#rebuildBtn").addEventListener("click", rebuildIndex);
    $("#paramReload").addEventListener("click", () => loadParamsImpl());

    $("#compBtn").addEventListener("click", checkCompliance);
    $$("[data-comp-sample]").forEach((button) => button.addEventListener("click", () => {
      $("#compInput").value = button.dataset.compSample;
      checkCompliance();
    }));

    $("#runEvalBtn").addEventListener("click", runEval);
    $("#traceReload").addEventListener("click", loadTraces);
    $("#onlyBad").addEventListener("change", loadTraces);
  }

  document.addEventListener("DOMContentLoaded", () => {
    bind();
    loadSystem();
    loadSamples();
    appendMessage("bot", `<div class="answer">你好，我是电商企业知识库助手。<br>可以问我：七天无理由怎么算、退货运费谁承担、iPhone 17 屏幕多大，或者让我判断一句宣传语是否违规。</div>`);
  });
})();
