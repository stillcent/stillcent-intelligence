/* StillCent Dataset Studio — Main Application Controller (Zero External CDNs) */
(function () {
  "use strict";

  const FIELD_ORDER = ["amount", "direction", "account", "counterparty"];
  const FIELD_META = {
    amount: { label: "Amount", color: "#0F766E", tint: "#ECFDF5" },
    direction: { label: "Direction", color: "#C2410C", tint: "#FFF7ED" },
    account: { label: "Account", color: "#4338CA", tint: "#EEF2FF" },
    counterparty: { label: "Counterparty", color: "#9333EA", tint: "#FAF5FF" },
  };
  const MACRO_COLORS = {
    posted_candidate: "#0F766E",
    hard_negative: "#C2410C",
    noise: "#78716C",
  };
  const MACRO_LABELS = {
    posted_candidate: "Posted Candidate",
    hard_negative: "Hard Negative",
    noise: "Noise / Non-Financial",
  };

  const state = {
    activeTab: "explorer",
    overview: null,
    currencies: ["INR", "USD", "EUR", "GBP"],
    categorySpecs: {},

    explorer: {
      filters: {
        macro_group: "",
        category: "",
        prefilter_decision: "",
        split: "",
        source_channel: "",
        sender_family: "",
        received_month: "",
        dataset_origin: "",
        labeled: "",
        representatives_only: false,
        search: "",
      },
      limit: 50,
      offset: 0,
      total: 0,
      items: [],
      compMode: "macro",
      compMetric: "row_count",
      paretoMode: "pareto",
      sliceMode: "channels",
    },

    labeling: {
      queue: [],
      queueIndex: 0,
      sliceLabel: "All rows",
      current: null,
      prefillEnabled: false,
      usedAnalyzerPrefill: false,
      activeField: "amount",
      draft: createEmptyDraft("INR"),
      validation: { valid: false, target: null, error: null, inferred: {} },
      validateSeq: 0,
    },

    benchmarks: {
      runs: [],
      sortCol: "strict_end_to_end_exact_match",
      sortDir: "desc",
      metricKey: "strict_end_to_end_exact_match",
      selectedRunId: null,
      selectedRun: null,
      errors: { total: 0, items: [], limit: 20, offset: 0, error_type: "" },
    },
  };

  function createEmptyDraft(defaultCurrency) {
    return {
      decision: "posted",
      amount_tokens: [],
      amount_value: "",
      currency: defaultCurrency || "INR",
      direction_tokens: [],
      direction: "",
      account_tokens: [],
      account_reference: "",
      account_null: false,
      counterparty_tokens: [],
      counterparty_value: "",
      counterparty_null: false,
      notes: "",
    };
  }

  /* ==================== DOM & API HELPERS ==================== */

  const $ = (id) => document.getElementById(id);

  function clearChildren(el) {
    while (el && el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function makeEl(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  let toastTimer = null;
  function showToast(message, isError) {
    const el = $("toast-banner");
    if (!el) return;
    el.textContent = message;
    el.classList.toggle("is-error", Boolean(isError));
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.hidden = true;
    }, isError ? 4200 : 2600);
  }

  async function apiFetch(path, opts) {
    const options = Object.assign({ headers: {} }, opts || {});
    if (options.body && typeof options.body === "object") {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(options.body);
    }
    const resp = await fetch(path, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }

  function fmtInt(n) {
    return Number(n || 0).toLocaleString();
  }

  function fmtPctRatio(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const num = Number(v);
    const pct = num <= 1.0 && num >= 0 ? num * 100 : num;
    return pct.toFixed(1) + "%";
  }

  function fmtNum(v, decimals) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(decimals === undefined ? 1 : decimals);
  }

  function toPct100(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return null;
    const num = Number(v);
    return num <= 1.0 && num >= 0 ? num * 100 : num;
  }

  function buildSourcesQuery(filters, limit, offset) {
    const params = new URLSearchParams();
    Object.entries(filters).forEach(([key, val]) => {
      if (key === "representatives_only") {
        if (val) params.set(key, "true");
      } else if (val !== "" && val !== null && val !== undefined) {
        params.set(key, String(val));
      }
    });
    params.set("limit", String(limit));
    params.set("offset", String(offset));
    return params.toString();
  }

  /* ==================== NAVIGATION ==================== */

  function switchTab(tabName) {
    state.activeTab = tabName;
    ["explorer", "labeling", "benchmarks"].forEach((name) => {
      const btn = $(`tab-btn-${name}`);
      const panel = $(`panel-${name}`);
      const active = name === tabName;
      if (btn) {
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      }
      if (panel) {
        panel.hidden = !active;
        panel.classList.toggle("is-active", active);
      }
    });
    if (tabName === "benchmarks") {
      loadBenchmarks();
    } else if (tabName === "labeling" && !state.labeling.current && state.labeling.queue.length === 0) {
      loadDefaultLabelingQueue();
    }
  }

  /* ==================== TAB 1: DATASET EXPLORER ==================== */

  async function loadOverview() {
    try {
      const data = await apiFetch("/api/overview");
      state.overview = data;
      if (Array.isArray(data.currencies) && data.currencies.length) {
        state.currencies = data.currencies;
        populateCurrencyDropdown();
      }
      if (data.category_specs && typeof data.category_specs === "object") {
        state.categorySpecs = data.category_specs;
      }
      renderKpis(data);
      populateOriginFilter(data);
      renderExplorerCharts();
    } catch (err) {
      showToast(`Overview load failed: ${err.message}`, true);
    }
  }

  function extractKpis(ov) {
    const k = ov.kpis || ov;
    return {
      total_rows: Number(k.total_rows || 0),
      incoming_rows: Number(k.incoming_rows || 0),
      outgoing_rows: Number(k.outgoing_rows || 0),
      unique_templates: Number(k.unique_templates || 0),
      reaches_slm_rows: Number(k.reaches_slm_rows || 0),
      reaches_slm_templates: Number(k.reaches_slm_templates || 0),
      labeled_rows: Number(k.labeled_rows || 0),
      labeled_slm_rows: Number(k.labeled_slm_rows || 0),
      labeled_templates: Number(k.labeled_templates || 0),
    };
  }

  function renderKpis(ov) {
    const k = extractKpis(ov);
    $("kpi-total-rows").textContent = fmtInt(k.total_rows);
    $("kpi-total-sub").textContent = `${fmtInt(k.incoming_rows)} incoming · ${fmtInt(k.outgoing_rows)} outgoing`;
    $("kpi-unique-templates").textContent = fmtInt(k.unique_templates);
    const ratio = k.unique_templates > 0 ? (k.total_rows / k.unique_templates).toFixed(1) : "0.0";
    $("kpi-templates-sub").textContent = `${ratio}× avg rows / template`;

    $("kpi-reaches-slm").textContent = fmtInt(k.reaches_slm_rows);
    const slmShare = k.incoming_rows > 0 ? ((k.reaches_slm_rows / k.incoming_rows) * 100).toFixed(1) : "0.0";
    $("kpi-slm-sub").textContent = `${slmShare}% of incoming · ${fmtInt(k.reaches_slm_templates)} templates`;

    const denom = k.reaches_slm_rows || k.incoming_rows || k.total_rows || 0;
    const covPct = denom > 0 ? Math.min(100, (k.labeled_slm_rows / denom) * 100) : 0;
    $("kpi-labeled-pct").textContent = `${covPct.toFixed(1)}%`;
    $("kpi-labeled-bar").style.width = `${covPct.toFixed(1)}%`;
    $("kpi-labeled-sub").textContent = `${fmtInt(k.labeled_rows)} labeled rows · ${fmtInt(k.labeled_templates)} templates`;

    $("tab-badge-explorer").textContent = fmtInt(k.total_rows);

    // Split isolation badge
    const iso = ov.split_isolation || {};
    const isoBadge = $("kpi-isolation-badge");
    if (iso.ok === true) {
      isoBadge.textContent = "Isolated · 0 leaks";
      isoBadge.className = "isolation-badge is-ok";
    } else if (iso.ok === false) {
      const leaks = Number(iso.template_overlaps || 0) + Number(iso.exact_body_overlaps || 0);
      isoBadge.textContent = `${leaks} overlap warning`;
      isoBadge.className = "isolation-badge is-warn";
    } else {
      isoBadge.textContent = "Not split yet";
      isoBadge.className = "isolation-badge";
    }

    // Split pills
    const pillsWrap = $("kpi-split-pills");
    clearChildren(pillsWrap);
    const splits = normalizeListOrMap(ov.splits, "split");
    const order = ["train", "val", "test", "unassigned", "excluded_outgoing"];
    splits.sort((a, b) => {
      const ia = order.indexOf(a.split);
      const ib = order.indexOf(b.split);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
    if (!splits.length) {
      pillsWrap.appendChild(makeEl("span", "card-hint", "Run Assign Splits to partition templates."));
    } else {
      splits.forEach((sp) => {
        const count = Number(sp.total ?? sp.total_rows ?? sp.row_count ?? sp.count ?? 0);
        const labeled = Number(sp.labeled ?? sp.labeled_rows ?? 0);
        const btn = makeEl("button", "split-chip-btn", `${sp.split}: ${fmtInt(count)} (${fmtInt(labeled)} lbl)`);
        btn.type = "button";
        btn.addEventListener("click", () => toggleExplorerFilter("split", sp.split));
        pillsWrap.appendChild(btn);
      });
    }
  }

  function normalizeListOrMap(raw, keyField) {
    if (!raw) return [];
    if (Array.isArray(raw)) return raw;
    if (typeof raw === "object") {
      return Object.entries(raw).map(([k, v]) => {
        if (v && typeof v === "object") {
          return Object.assign({ [keyField]: k }, v);
        }
        return { [keyField]: k, count: Number(v || 0) };
      });
    }
    return [];
  }

  function populateOriginFilter(ov) {
    const sel = $("filter-origin");
    if (!sel) return;
    const current = sel.value;
    const origins = normalizeListOrMap(ov.origins || ov.dataset_origins, "dataset_origin");
    while (sel.options.length > 1) {
      sel.remove(1);
    }
    const seen = new Set();
    origins.forEach((o) => {
      const key = o.dataset_origin || o.origin || o.name;
      if (key && !seen.has(key)) {
        seen.add(key);
        const opt = document.createElement("option");
        opt.value = key;
        opt.textContent = `Origin: ${key}`;
        sel.appendChild(opt);
      }
    });
    if (current) sel.value = current;
  }

  function renderExplorerCharts() {
    const ov = state.overview;
    if (!ov || !window.StudioCharts) return;

    // 1. Composition Donut
    const metric = state.explorer.compMetric;
    const metricLabel =
      metric === "reaches_slm_rows"
        ? "Reaches SLM"
        : metric === "unique_templates"
          ? "Templates"
          : "All Rows";

    if (state.explorer.compMode === "macro") {
      const macros = normalizeListOrMap(ov.macro_composition, "macro_group");
      const items = macros.map((m) => ({
        key: m.macro_group,
        label: MACRO_LABELS[m.macro_group] || m.macro_group,
        value: Number(m[metric] ?? m.row_count ?? m.count ?? 0),
        color: MACRO_COLORS[m.macro_group] || "#57534E",
        subtitle: `Templates: ${fmtInt(m.unique_templates || 0)} · Labeled: ${fmtInt(m.labeled_rows || 0)}`,
      }));
      window.StudioCharts.renderDonut($("chart-composition"), items, {
        centerLabel: metricLabel,
        selectedKey: state.explorer.filters.macro_group,
        onSelect: (item) => toggleExplorerFilter("macro_group", item.key),
      });
    } else {
      const cats = normalizeListOrMap(ov.category_composition, "category");
      const items = cats
        .map((c) => {
          const spec = state.categorySpecs[c.category] || {};
          return {
            key: c.category,
            label: spec.label || c.label || c.category,
            value: Number(c[metric] ?? c.row_count ?? c.count ?? 0),
            color: spec.color || c.color || MACRO_COLORS[c.macro_group] || "#57534E",
            subtitle: `${c.macro_group || spec.macro_group || ""} · Templates: ${fmtInt(c.unique_templates || 0)}`,
          };
        })
        .sort((a, b) => b.value - a.value);
      window.StudioCharts.renderDonut($("chart-composition"), items, {
        centerLabel: metricLabel,
        selectedKey: state.explorer.filters.category,
        onSelect: (item) => toggleExplorerFilter("category", item.key),
      });
    }

    // 2. Prefilter & Labeling Funnel
    renderFunnelChart(ov);

    // 3. Template Leverage Pareto / Per-Category Unique Templates
    renderParetoChart(ov);

    // 4. Channel / Top Senders / Timeline
    renderSliceChart(ov);
  }

  function renderFunnelChart(ov) {
    const rawFunnel = ov.funnel;
    let stages = [];
    if (Array.isArray(rawFunnel) && rawFunnel.length) {
      stages = rawFunnel.map((s) => ({
        key: s.stage || s.key || s.label,
        label: s.label || s.stage || s.key,
        value: Number(s.count ?? s.value ?? 0),
        color: s.color || funnelColorFor(s.stage || s.key),
        filter: s.filter || funnelFilterFor(s.stage || s.key),
      }));
    } else if (rawFunnel && typeof rawFunnel === "object") {
      const f = rawFunnel;
      stages = [
        { key: "total", label: "Total Ingested", value: f.total ?? f.total_rows ?? 0, color: "#1C1917", filter: {} },
        { key: "incoming", label: "Incoming Alerts", value: f.incoming ?? f.incoming_rows ?? 0, color: "#44403C", filter: {} },
        { key: "dropped_prefilter", label: "Dropped (Prefilter)", value: f.dropped_prefilter ?? f.excluded_prefilter ?? 0, color: "#A8A29E", filter: { prefilter_decision: "exclude" } },
        { key: "reaches_slm", label: "Reaches SLM", value: f.reaches_slm ?? f.reaches_slm_rows ?? 0, color: "#0F766E", filter: { prefilter_decision: "pass" } },
        { key: "labeled_train", label: "Labeled · Train", value: f.labeled_train ?? 0, color: "#0D9488", filter: { split: "train", labeled: "true" } },
        { key: "labeled_val", label: "Labeled · Val", value: f.labeled_val ?? 0, color: "#4338CA", filter: { split: "val", labeled: "true" } },
        { key: "labeled_test", label: "Labeled · Test", value: f.labeled_test ?? 0, color: "#C2410C", filter: { split: "test", labeled: "true" } },
        { key: "unlabeled_slm", label: "Unlabeled (SLM)", value: f.unlabeled_slm ?? f.unlabeled ?? 0, color: "#D97706", filter: { prefilter_decision: "pass", labeled: "false" } },
      ];
    }

    window.StudioCharts.renderFunnel($("chart-funnel"), stages, {
      onSelect: (stage) => {
        const flt = stage.filter || funnelFilterFor(stage.key);
        if (!flt || !Object.keys(flt).length) {
          clearAllExplorerFilters();
          return;
        }
        Object.entries(flt).forEach(([k, v]) => {
          state.explorer.filters[k] = v;
        });
        syncFilterControlsFromState();
        state.explorer.offset = 0;
        refreshExplorerTable();
      },
    });
  }

  function funnelColorFor(key) {
    const k = String(key || "").toLowerCase();
    if (k.includes("total")) return "#1C1917";
    if (k.includes("incoming")) return "#57534E";
    if (k.includes("drop") || k.includes("exclude")) return "#A8A29E";
    if (k.includes("reaches") || k.includes("slm") && !k.includes("unlabel")) return "#0F766E";
    if (k.includes("train")) return "#0D9488";
    if (k.includes("val")) return "#4338CA";
    if (k.includes("test")) return "#C2410C";
    if (k.includes("unlabel")) return "#D97706";
    return "#0F766E";
  }

  function funnelFilterFor(key) {
    const k = String(key || "").toLowerCase();
    if (k.includes("drop") || k.includes("exclude")) return { prefilter_decision: "exclude" };
    if (k === "reaches_slm") return { prefilter_decision: "pass" };
    if (k.includes("train")) return { split: "train", labeled: "true" };
    if (k.includes("val")) return { split: "val", labeled: "true" };
    if (k.includes("test")) return { split: "test", labeled: "true" };
    if (k.includes("unlabel")) return { prefilter_decision: "pass", labeled: "false" };
    if (k === "labeled") return { labeled: "true" };
    return {};
  }

  function renderParetoChart(ov) {
    const tp = ov.template_pareto || {};
    if (state.explorer.paretoMode === "pareto") {
      const pts = Array.isArray(tp)
        ? tp
        : tp.points || tp.cumulative_points || tp.top_templates || [];
      window.StudioCharts.renderPareto($("chart-pareto"), pts, {
        emptyMessage: "Ingest rows to see template long-tail Pareto coverage.",
      });
    } else {
      const perCat = Array.isArray(tp.per_category_templates)
        ? tp.per_category_templates
        : Array.isArray(tp.per_category)
          ? tp.per_category
          : normalizeListOrMap(ov.category_composition, "category");
      const bars = perCat
        .map((c) => {
          const spec = state.categorySpecs[c.category] || {};
          return {
            key: c.category,
            label: spec.label || c.label || c.category,
            value: Number(c.unique_templates ?? c.template_count ?? c.count ?? 0),
            color: spec.color || MACRO_COLORS[c.macro_group] || "#0F766E",
          };
        })
        .filter((b) => b.value > 0)
        .sort((a, b) => b.value - a.value);
      window.StudioCharts.renderHorizontalBars($("chart-pareto"), bars, {
        selectedKey: state.explorer.filters.category,
        onSelect: (item) => toggleExplorerFilter("category", item.key),
        emptyMessage: "No templates by category yet.",
      });
    }
  }

  function renderSliceChart(ov) {
    const mode = state.explorer.sliceMode;
    const titleEl = $("chart-slice-title");
    if (mode === "channels") {
      titleEl.textContent = "Channel Mix";
      const rows = normalizeListOrMap(ov.channels, "source_channel").map((r) => ({
        key: r.source_channel || r.channel,
        label: r.source_channel || r.channel,
        value: Number(r.row_count ?? r.count ?? 0),
      }));
      window.StudioCharts.renderHorizontalBars($("chart-slice"), rows, {
        selectedKey: state.explorer.filters.source_channel,
        onSelect: (item) => toggleExplorerFilter("source_channel", item.key),
      });
    } else if (mode === "senders") {
      titleEl.textContent = "Top 15 Senders";
      const rows = normalizeListOrMap(ov.top_senders, "sender_family").map((r) => ({
        key: r.sender_family || r.sender,
        label: r.sender_family || r.sender,
        value: Number(r.row_count ?? r.count ?? 0),
      }));
      window.StudioCharts.renderHorizontalBars($("chart-slice"), rows, {
        maxItems: 15,
        selectedKey: state.explorer.filters.sender_family,
        onSelect: (item) => toggleExplorerFilter("sender_family", item.key),
      });
    } else {
      titleEl.textContent = "Monthly Timeline (YYYY-MM)";
      const rows = normalizeListOrMap(ov.timeline, "received_month").map((r) => ({
        month: r.received_month || r.month,
        count: Number(r.row_count ?? r.count ?? 0),
      }));
      window.StudioCharts.renderTimeline($("chart-slice"), rows, {
        selectedKey: state.explorer.filters.received_month,
        onSelect: (pt) => toggleExplorerFilter("received_month", pt.month),
      });
    }
  }

  function toggleExplorerFilter(key, value) {
    if (state.explorer.filters[key] === value) {
      state.explorer.filters[key] = "";
    } else {
      state.explorer.filters[key] = value;
    }
    syncFilterControlsFromState();
    state.explorer.offset = 0;
    renderExplorerCharts();
    refreshExplorerTable();
  }

  function clearAllExplorerFilters() {
    state.explorer.filters = {
      macro_group: "",
      category: "",
      prefilter_decision: "",
      split: "",
      source_channel: "",
      sender_family: "",
      received_month: "",
      dataset_origin: "",
      labeled: "",
      representatives_only: false,
      search: "",
    };
    syncFilterControlsFromState();
    state.explorer.offset = 0;
    renderExplorerCharts();
    refreshExplorerTable();
  }

  function syncFilterControlsFromState() {
    const f = state.explorer.filters;
    $("filter-search").value = f.search || "";
    $("filter-prefilter").value = f.prefilter_decision || "";
    $("filter-split").value = f.split || "";
    $("filter-labeled").value = f.labeled || "";
    $("filter-origin").value = f.dataset_origin || "";
    $("filter-reps-only").checked = Boolean(f.representatives_only);
    renderActiveFilterChips();
  }

  function renderActiveFilterChips() {
    const bar = $("active-filters-bar");
    const wrap = $("active-filter-chips");
    clearChildren(wrap);

    const labels = {
      macro_group: "Macro",
      category: "Category",
      prefilter_decision: "Prefilter",
      split: "Split",
      source_channel: "Channel",
      sender_family: "Sender",
      received_month: "Month",
      dataset_origin: "Origin",
      labeled: "Labeled",
      representatives_only: "Reps only",
      search: "Search",
    };

    let count = 0;
    Object.entries(state.explorer.filters).forEach(([k, v]) => {
      if (v === "" || v === false || v === null || v === undefined) return;
      count += 1;
      const chip = makeEl("span", "filter-chip");
      const text = k === "representatives_only" ? "1 / template" : `${labels[k] || k}: ${v}`;
      chip.appendChild(document.createTextNode(text));
      const xBtn = makeEl("button", "", "×");
      xBtn.type = "button";
      xBtn.setAttribute("aria-label", `Remove ${labels[k] || k} filter`);
      xBtn.addEventListener("click", () => {
        state.explorer.filters[k] = k === "representatives_only" ? false : "";
        syncFilterControlsFromState();
        state.explorer.offset = 0;
        renderExplorerCharts();
        refreshExplorerTable();
      });
      chip.appendChild(xBtn);
      wrap.appendChild(chip);
    });
    bar.hidden = count === 0;
  }

  async function refreshExplorerTable() {
    renderActiveFilterChips();
    const qs = buildSourcesQuery(
      state.explorer.filters,
      state.explorer.limit,
      state.explorer.offset
    );
    try {
      const data = await apiFetch(`/api/sources?${qs}`);
      state.explorer.total = Number(data.total || 0);
      state.explorer.items = Array.isArray(data.items) ? data.items : [];
      renderExplorerTable();
    } catch (err) {
      showToast(`Failed to query sources: ${err.message}`, true);
    }
  }

  function renderExplorerTable() {
    const tbody = $("sources-tbody");
    clearChildren(tbody);
    const items = state.explorer.items;
    const total = state.explorer.total;

    const ctaBtn = $("btn-label-slice");
    ctaBtn.textContent = `Label this slice (${fmtInt(total)}) →`;
    ctaBtn.disabled = total === 0;
    $("tab-badge-labeling").textContent = fmtInt(total);

    if (!items.length) {
      const tr = document.createElement("tr");
      const td = makeEl("td", "empty-cell", "No messages match the current filters.");
      td.colSpan = 7;
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      items.forEach((row) => {
        const tr = document.createElement("tr");

        // Column 1: Message & Sender
        const tdMsg = makeEl("td", "col-msg");
        const meta = makeEl("div", "msg-meta");
        meta.appendChild(makeEl("span", "badge badge-neutral", row.source_channel || "sms"));
        meta.appendChild(makeEl("span", "msg-sender", row.sender || row.sender_family || "Unknown"));
        if (row.received_month) {
          meta.appendChild(makeEl("span", "", `· ${row.received_month}`));
        }
        tdMsg.appendChild(meta);
        tdMsg.appendChild(makeEl("div", "msg-body-preview", row.text || ""));
        tr.appendChild(tdMsg);

        // Column 2: Category & Macro
        const tdCat = document.createElement("td");
        const spec = state.categorySpecs[row.category] || {};
        tdCat.appendChild(
          makeEl("div", `badge badge-macro-${row.macro_group || "noise"}`, spec.label || row.category || "—")
        );
        tr.appendChild(tdCat);

        // Column 3: Template Leverage
        const tdLev = document.createElement("td");
        const rowCnt = Number(row.template_row_count || 1);
        const slmCnt = Number(row.template_slm_count || 0);
        tdLev.appendChild(makeEl("span", "badge badge-leverage", `×${fmtInt(rowCnt)} rows · ${fmtInt(slmCnt)} SLM`));
        tr.appendChild(tdLev);

        // Column 4: Prefilter
        const tdPre = document.createElement("td");
        const pf = row.prefilter_decision || "pass";
        tdPre.appendChild(makeEl("span", `badge badge-${pf}`, pf));
        tr.appendChild(tdPre);

        // Column 5: Split
        const tdSplit = document.createElement("td");
        const sp = row.split || "unassigned";
        tdSplit.appendChild(makeEl("span", `badge badge-${sp}`, sp));
        tr.appendChild(tdSplit);

        // Column 6: Label status
        const tdLbl = document.createElement("td");
        if (row.labeled) {
          const dec = row.label_decision || "labeled";
          tdLbl.appendChild(makeEl("span", `badge badge-${dec}`, dec));
          if (row.label_origin) {
            const sub = makeEl("div", "card-hint", row.label_origin);
            tdLbl.appendChild(sub);
          }
        } else {
          tdLbl.appendChild(makeEl("span", "badge badge-neutral", "unlabeled"));
        }
        tr.appendChild(tdLbl);

        // Column 7: Action
        const tdAct = makeEl("td", "col-action");
        const btn = makeEl("button", "btn btn-secondary btn-sm", "Label →");
        btn.type = "button";
        btn.addEventListener("click", () => openSliceInLabeler(row.source_id));
        tdAct.appendChild(btn);
        tr.appendChild(tdAct);

        tbody.appendChild(tr);
      });
    }

    const start = total === 0 ? 0 : state.explorer.offset + 1;
    const end = Math.min(total, state.explorer.offset + items.length);
    const page = Math.floor(state.explorer.offset / state.explorer.limit) + 1;
    const pages = Math.max(1, Math.ceil(total / state.explorer.limit));
    $("sources-range-info").textContent = `Showing ${fmtInt(start)}–${fmtInt(end)} of ${fmtInt(total)}`;
    $("sources-page-info").textContent = `Page ${page} of ${pages}`;
    $("btn-sources-prev").disabled = state.explorer.offset <= 0;
    $("btn-sources-next").disabled = state.explorer.offset + state.explorer.limit >= total;
  }

  /* ==================== TAB 2: TAP-THE-WORD GROUNDED LABELING ==================== */

  function populateCurrencyDropdown() {
    const sel = $("select-currency");
    if (!sel) return;
    const prev = sel.value;
    clearChildren(sel);
    state.currencies.forEach((code) => {
      const opt = document.createElement("option");
      opt.value = code;
      opt.textContent = code;
      sel.appendChild(opt);
    });
    sel.value = prev && state.currencies.includes(prev) ? prev : "INR";
  }

  function describeActiveSlice(filters) {
    const parts = [];
    if (filters.category) parts.push(filters.category);
    else if (filters.macro_group) parts.push(filters.macro_group);
    if (filters.split) parts.push(`split:${filters.split}`);
    if (filters.prefilter_decision) parts.push(`prefilter:${filters.prefilter_decision}`);
    if (filters.labeled === "false") parts.push("unlabeled");
    if (filters.labeled === "true") parts.push("labeled");
    if (filters.representatives_only) parts.push("1/template");
    if (filters.source_channel) parts.push(filters.source_channel);
    if (filters.sender_family) parts.push(filters.sender_family);
    if (filters.search) parts.push(`"${filters.search}"`);
    return parts.length ? parts.join(" · ") : "All rows";
  }

  async function openSliceInLabeler(targetSourceId) {
    const filters = Object.assign({}, state.explorer.filters);
    const qs = buildSourcesQuery(filters, 500, 0);
    try {
      const data = await apiFetch(`/api/sources?${qs}`);
      const ids = (data.items || []).map((r) => r.source_id);
      if (targetSourceId && !ids.includes(targetSourceId)) {
        ids.unshift(targetSourceId);
      }
      state.labeling.queue = ids;
      state.labeling.sliceLabel = describeActiveSlice(filters);
      const startIdx = targetSourceId ? Math.max(0, ids.indexOf(targetSourceId)) : 0;
      state.labeling.queueIndex = startIdx;
      switchTab("labeling");
      if (ids.length) {
        await loadEditorRow(ids[startIdx], { forceResetPrefill: true });
      } else {
        renderEmptyLabelingState();
      }
    } catch (err) {
      showToast(`Could not load slice queue: ${err.message}`, true);
    }
  }

  async function loadDefaultLabelingQueue() {
    await openSliceInLabeler(null);
  }

  function renderEmptyLabelingState() {
    $("labeling-empty-state").hidden = false;
    $("labeling-workspace").hidden = true;
    $("queue-progress").textContent = "0 / 0";
    $("btn-queue-prev").disabled = true;
    $("btn-queue-next").disabled = true;
  }

  async function loadEditorRow(sourceId, opts) {
    const options = opts || {};
    $("labeling-empty-state").hidden = true;
    $("labeling-workspace").hidden = false;

    // Force prefill OFF initially when switching rows on test split (or if requested)
    let wantPrefill = options.includePrefill !== undefined
      ? Boolean(options.includePrefill)
      : state.labeling.prefillEnabled;
    if (options.forceResetPrefill) {
      wantPrefill = false;
    }

    const url = `/api/sources/${encodeURIComponent(sourceId)}/editor${wantPrefill ? "?include_prefill=1" : ""}`;
    try {
      const data = await apiFetch(url);
      const src = data.source || {};
      const isTestSplit = src.split === "test";

      // Automatically force OFF when loading a new test-split row
      if (isTestSplit && options.includePrefill === undefined) {
        wantPrefill = false;
        if (data.analyzer_prefill) {
          delete data.analyzer_prefill;
        }
      }

      state.labeling.prefillEnabled = wantPrefill;
      $("toggle-prefill").checked = wantPrefill;
      $("blinded-warning-banner").hidden = !(isTestSplit && wantPrefill);

      state.labeling.current = data;
      if (!options.preserveDraft) {
        state.labeling.usedAnalyzerPrefill = false;
        state.labeling.activeField = "amount";
        state.labeling.draft = hydrateDraftFromSavedLabel(data);
      }

      renderEditorChrome();
      renderTokenCanvas();
      renderAdvisoryCard();
      renderFieldInspectors();
      await runLiveValidation();
    } catch (err) {
      showToast(`Failed to load editor row: ${err.message}`, true);
    }
  }

  function mapSpanToTokenIndices(tokens, span) {
    if (!span || span.start_scalar === undefined || span.end_scalar === undefined) return [];
    const s = Number(span.start_scalar);
    const e = Number(span.end_scalar);
    return tokens
      .filter((t) => Number(t.end_scalar) > s && Number(t.start_scalar) < e)
      .map((t) => Number(t.index));
  }

  function hydrateDraftFromSavedLabel(editorData) {
    const src = editorData.source || {};
    const tokens = editorData.tokens || [];
    const saved = editorData.label;
    const defaultCurr = src.primary_currency || "INR";
    const draft = createEmptyDraft(defaultCurr);

    if (!saved) return draft;
    draft.notes = saved.notes || "";
    const target = saved.target || saved.target_json || null;
    if (!target || typeof target !== "object") {
      draft.decision = saved.decision || "posted";
      return draft;
    }

    draft.decision = target.decision || saved.decision || "posted";
    if (draft.decision !== "posted") {
      return draft;
    }

    if (target.amount) {
      draft.amount_tokens = mapSpanToTokenIndices(tokens, target.amount.evidence);
      draft.amount_value = target.amount.value || "";
      draft.currency = target.amount.currency || defaultCurr;
    }
    if (target.direction) {
      draft.direction_tokens = mapSpanToTokenIndices(tokens, target.direction.evidence);
      draft.direction = target.direction.value || "";
    }
    if (target.account === null) {
      draft.account_null = true;
    } else if (target.account) {
      draft.account_tokens = mapSpanToTokenIndices(tokens, target.account.evidence);
      draft.account_reference = target.account.reference || "";
    }
    if (target.counterparty === null) {
      draft.counterparty_null = true;
    } else if (target.counterparty) {
      draft.counterparty_tokens = mapSpanToTokenIndices(tokens, target.counterparty.evidence);
      draft.counterparty_value = target.counterparty.value || "";
    }
    return draft;
  }

  function renderEditorChrome() {
    const cur = state.labeling.current;
    if (!cur) return;
    const src = cur.source || {};
    const qLen = state.labeling.queue.length;
    const idx = state.labeling.queueIndex;

    $("queue-progress").textContent = `${qLen ? idx + 1 : 0} / ${fmtInt(qLen)}`;
    $("btn-queue-prev").disabled = idx <= 0;
    $("btn-queue-next").disabled = idx >= qLen - 1;
    $("queue-slice-summary").textContent = state.labeling.sliceLabel;

    const split = src.split || "unassigned";
    const splitEl = $("editor-split-badge");
    splitEl.textContent = split.toUpperCase();
    splitEl.className = `badge badge-${split}`;

    $("editor-channel-badge").textContent = `${src.source_channel || "sms"} · ${src.sender || src.sender_family || "—"}`;
    const spec = state.categorySpecs[src.category] || {};
    $("editor-category-badge").textContent = spec.label || src.category || "—";

    const rawCount = Number(cur.template_row_count ?? src.template_row_count ?? 1);
    const slmCount = Number(cur.template_slm_count ?? src.template_slm_count ?? 0);
    $("editor-leverage-badge").textContent = `Template covers ${fmtInt(rawCount)} raw rows · ${fmtInt(slmCount)} → SLM`;

    const ts = src.received_at_iso || src.received_month || "";
    $("editor-source-sender").textContent = `${src.sender || src.sender_family || "Alert"}${ts ? " · " + ts : ""}`;

    $("btn-editor-delete").hidden = !cur.label;
    renderDecisionButtons();
    renderActiveFieldPill();
  }

  function renderDecisionButtons() {
    const dec = state.labeling.draft.decision;
    document.querySelectorAll(".decision-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.decision === dec);
    });
    $("field-inspector-col").classList.toggle("is-non-posted", dec !== "posted");
  }

  function renderActiveFieldPill() {
    const f = state.labeling.activeField;
    const meta = FIELD_META[f];
    const pill = $("active-field-pill");
    pill.textContent = `Editing: ${meta.label}`;
    pill.style.color = meta.color;
    pill.style.background = meta.tint;

    FIELD_ORDER.forEach((field) => {
      const card = $(`field-card-${field}`);
      if (card) card.classList.toggle("is-active", field === f);
    });
  }

  function tokenOwnerMap() {
    const d = state.labeling.draft;
    const map = {};
    d.amount_tokens.forEach((i) => { map[i] = "amount"; });
    d.direction_tokens.forEach((i) => { map[i] = "direction"; });
    d.account_tokens.forEach((i) => { map[i] = "account"; });
    d.counterparty_tokens.forEach((i) => { map[i] = "counterparty"; });
    return map;
  }

  function prefillOwnerMap() {
    if (!state.labeling.prefillEnabled) return {};
    const pf = state.labeling.current && state.labeling.current.analyzer_prefill;
    if (!pf || typeof pf !== "object") return {};
    const map = {};
    const assign = (arr, field) => {
      if (Array.isArray(arr)) {
        arr.forEach((i) => {
          if (map[i] === undefined) map[i] = field;
        });
      }
    };
    assign(pf.amount_tokens, "amount");
    assign(pf.direction_tokens, "direction");
    assign(pf.account_tokens, "account");
    assign(pf.counterparty_tokens, "counterparty");
    return map;
  }

  function renderTokenCanvas() {
    const canvas = $("token-canvas");
    clearChildren(canvas);
    const cur = state.labeling.current;
    const tokens = (cur && cur.tokens) || [];
    if (!tokens.length) {
      canvas.appendChild(makeEl("div", "card-hint", "Empty alert body."));
      return;
    }

    const owners = tokenOwnerMap();
    const prefills = prefillOwnerMap();

    // Group tokens by line index
    const linesMap = new Map();
    tokens.forEach((tok) => {
      const ln = Number(tok.line ?? 0);
      if (!linesMap.has(ln)) linesMap.set(ln, []);
      linesMap.get(ln).push(tok);
    });

    const sortedLines = Array.from(linesMap.keys()).sort((a, b) => a - b);
    sortedLines.forEach((ln) => {
      const lineDiv = makeEl("div", "token-line");
      linesMap.get(ln).forEach((tok) => {
        const idx = Number(tok.index);
        const owner = owners[idx];
        const pfOwner = prefills[idx];
        let cls = "token-btn";
        if (owner) cls += ` owner-${owner}`;
        if (pfOwner) cls += ` prefill-${pfOwner}`;

        const btn = makeEl("button", cls, tok.text);
        btn.type = "button";
        btn.dataset.tokenIndex = String(idx);
        btn.title = `[${tok.start_scalar}, ${tok.end_scalar})${owner ? " · " + FIELD_META[owner].label : ""}`;
        btn.addEventListener("click", () => handleTokenTap(idx));
        lineDiv.appendChild(btn);
      });
      canvas.appendChild(lineDiv);
    });
  }

  function handleTokenTap(tokenIndex) {
    const d = state.labeling.draft;
    if (d.decision !== "posted") {
      d.decision = "posted";
      renderDecisionButtons();
    }
    const active = state.labeling.activeField;
    const key = `${active}_tokens`;
    const hadInActive = d[key].includes(tokenIndex);

    // Unassign from all fields first
    FIELD_ORDER.forEach((f) => {
      const fk = `${f}_tokens`;
      d[fk] = d[fk].filter((i) => i !== tokenIndex);
    });

    if (!hadInActive) {
      d[key] = d[key].concat([tokenIndex]).sort((a, b) => a - b);
      if (active === "account") d.account_null = false;
      if (active === "counterparty") d.counterparty_null = false;
      // Clear manual text override when tapping new tokens so backend auto-infers cleanly
      if (active === "amount") d.amount_value = "";
      if (active === "account") d.account_reference = "";
      if (active === "counterparty") d.counterparty_value = "";
    }

    renderTokenCanvas();
    renderFieldInspectors();
    runLiveValidation();
  }

  function renderAdvisoryCard() {
    const card = $("advisory-card");
    const body = $("advisory-body");
    const pf = state.labeling.current && state.labeling.current.analyzer_prefill;
    if (!state.labeling.prefillEnabled || !pf) {
      card.hidden = true;
      return;
    }
    card.hidden = false;
    clearChildren(body);

    const pills = [];
    if (pf.suggested_decision) {
      pills.push(`Suggested: ${pf.suggested_decision}`);
    }
    if (pf.amount_value || (pf.amount_tokens && pf.amount_tokens.length)) {
      pills.push(`Amount: ${pf.amount_value || "tokens"} ${pf.currency || ""}`.trim());
    }
    if (pf.direction || (pf.direction_tokens && pf.direction_tokens.length)) {
      pills.push(`Direction: ${pf.direction || "tokens"}`);
    }
    if (pf.account_reference || (pf.account_tokens && pf.account_tokens.length)) {
      pills.push(`Account: ${pf.account_reference || "tokens"}`);
    }
    if (pf.counterparty_value || (pf.counterparty_tokens && pf.counterparty_tokens.length)) {
      pills.push(`Counterparty: ${pf.counterparty_value || "tokens"}`);
    }
    if (Array.isArray(pf.cues) && pf.cues.length) {
      const kinds = Array.from(new Set(pf.cues.map((c) => c.kind).filter(Boolean)));
      if (kinds.length) pills.push(`Cues: ${kinds.join(", ")}`);
    }
    if (!pills.length) {
      body.appendChild(makeEl("span", "card-hint", "Analyzer found no high-confidence transaction candidates."));
    } else {
      pills.forEach((p) => body.appendChild(makeEl("span", "advisory-pill", p)));
    }
  }

  function applyAnalyzerPrefill() {
    const pf = state.labeling.current && state.labeling.current.analyzer_prefill;
    if (!pf) return;
    const d = state.labeling.draft;
    d.decision = pf.suggested_decision === "none" ? "none" : "posted";
    d.amount_tokens = Array.isArray(pf.amount_tokens) ? pf.amount_tokens.slice() : [];
    d.amount_value = pf.amount_value || "";
    if (pf.currency && state.currencies.includes(pf.currency)) {
      d.currency = pf.currency;
    }
    d.direction_tokens = Array.isArray(pf.direction_tokens) ? pf.direction_tokens.slice() : [];
    d.direction = pf.direction || "";
    d.account_tokens = Array.isArray(pf.account_tokens) ? pf.account_tokens.slice() : [];
    d.account_reference = pf.account_reference || "";
    d.account_null = d.account_tokens.length === 0;
    d.counterparty_tokens = Array.isArray(pf.counterparty_tokens) ? pf.counterparty_tokens.slice() : [];
    d.counterparty_value = pf.counterparty_value || "";
    d.counterparty_null = d.counterparty_tokens.length === 0;

    state.labeling.usedAnalyzerPrefill = true;
    renderDecisionButtons();
    renderTokenCanvas();
    renderFieldInspectors();
    runLiveValidation();
    showToast("Applied analyzer pre-fill (marked as pre-filled)");
  }

  function renderSpanSummary(elId, tokens, indices, isNull, emptyText) {
    const el = $(elId);
    if (!el) return;
    if (isNull) {
      el.textContent = "Explicitly set to null";
      el.classList.remove("has-span");
      return;
    }
    if (!indices || !indices.length) {
      el.textContent = emptyText;
      el.classList.remove("has-span");
      return;
    }
    const chosen = tokens.filter((t) => indices.includes(Number(t.index)));
    if (!chosen.length) {
      el.textContent = emptyText;
      el.classList.remove("has-span");
      return;
    }
    const start = Math.min(...chosen.map((t) => Number(t.start_scalar)));
    const end = Math.max(...chosen.map((t) => Number(t.end_scalar)));
    const srcText = (state.labeling.current && state.labeling.current.source && state.labeling.current.source.text) || "";
    const exact = srcText.slice(start, end);
    el.textContent = `"${exact}"  [${start}, ${end})`;
    el.classList.add("has-span");
  }

  function renderFieldInspectors() {
    const cur = state.labeling.current;
    const tokens = (cur && cur.tokens) || [];
    const d = state.labeling.draft;
    const inferred = state.labeling.validation.inferred || {};

    renderSpanSummary("span-preview-amount", tokens, d.amount_tokens, false, "Tap amount word(s) in alert");
    renderSpanSummary("span-preview-direction", tokens, d.direction_tokens, false, "Tap direction word(s) or wallet header");
    renderSpanSummary("span-preview-account", tokens, d.account_tokens, d.account_null, "Tap account mask / VPA / app name, or Set Null");
    renderSpanSummary("span-preview-counterparty", tokens, d.counterparty_tokens, d.counterparty_null, "Tap merchant / person span, or Set Null");

    const amtInput = $("input-amount-value");
    if (document.activeElement !== amtInput) {
      amtInput.value = d.amount_value || "";
      amtInput.placeholder = inferred.amount_value ? `Auto: ${inferred.amount_value}` : "Auto-inferred";
    }
    const curSel = $("select-currency");
    if (curSel && d.currency) {
      curSel.value = d.currency;
    }

    const effDir = d.direction || inferred.direction || "";
    $("btn-dir-debit").classList.toggle("is-active", effDir === "debit");
    $("btn-dir-credit").classList.toggle("is-active", effDir === "credit");

    $("btn-account-null").classList.toggle("is-active", d.account_null);
    $("btn-counterparty-null").classList.toggle("is-active", d.counterparty_null);

    const accInput = $("input-account-ref");
    if (document.activeElement !== accInput) {
      accInput.value = d.account_null ? "" : (d.account_reference || "");
      accInput.disabled = d.account_null;
      accInput.placeholder = inferred.account_reference ? `Auto: ${inferred.account_reference}` : "Auto from span";
    }

    const cptyInput = $("input-counterparty-val");
    if (document.activeElement !== cptyInput) {
      cptyInput.value = d.counterparty_null ? "" : (d.counterparty_value || "");
      cptyInput.disabled = d.counterparty_null;
      cptyInput.placeholder = inferred.counterparty_value ? `Auto: ${inferred.counterparty_value}` : "Auto from span";
    }

    const notesInput = $("input-label-notes");
    if (document.activeElement !== notesInput) {
      notesInput.value = d.notes || "";
    }
  }

  function buildValidatePayload() {
    const d = state.labeling.draft;
    const src = (state.labeling.current && state.labeling.current.source) || {};
    return {
      decision: d.decision,
      amount_tokens: d.amount_tokens,
      amount_value: d.amount_value.trim() || null,
      currency: d.currency || null,
      direction_tokens: d.direction_tokens,
      direction: d.direction || null,
      account_tokens: d.account_null ? [] : d.account_tokens,
      account_reference: d.account_null ? null : (d.account_reference.trim() || null),
      counterparty_tokens: d.counterparty_null ? [] : d.counterparty_tokens,
      counterparty_value: d.counterparty_null ? null : (d.counterparty_value.trim() || null),
      primary_currency: src.primary_currency || "INR",
    };
  }

  async function runLiveValidation() {
    const cur = state.labeling.current;
    if (!cur || !cur.source) return;
    const seq = ++state.labeling.validateSeq;
    const pill = $("validation-pill");
    const errBox = $("validation-error-box");
    const preview = $("json-preview");

    pill.textContent = "Validating…";
    pill.className = "validation-pill is-pending";

    try {
      const res = await apiFetch(
        `/api/sources/${encodeURIComponent(cur.source.source_id)}/validate`,
        { method: "POST", body: buildValidatePayload() }
      );
      if (seq !== state.labeling.validateSeq) return;

      const valid = Boolean(res.valid);
      const target = res.target || null;
      const inferred = res.inferred || {};
      if (target && target.amount && target.amount.currency && !state.labeling.draft.amount_value) {
        if (state.currencies.includes(target.amount.currency)) {
          state.labeling.draft.currency = target.amount.currency;
        }
      }
      state.labeling.validation = {
        valid,
        target,
        error: res.error || null,
        inferred: Object.assign(
          {
            amount_value: target && target.amount ? target.amount.value : inferred.amount_value,
            direction: target && target.direction ? target.direction.value : inferred.direction,
            account_reference: target && target.account ? target.account.reference : inferred.account_reference,
            counterparty_value: target && target.counterparty ? target.counterparty.value : inferred.counterparty_value,
          },
          inferred
        ),
      };

      if (valid) {
        pill.textContent = "Valid · strict Unicode scalars";
        pill.className = "validation-pill is-valid";
        errBox.hidden = true;
      } else {
        pill.textContent = "Incomplete / Invalid";
        pill.className = "validation-pill is-invalid";
        errBox.textContent = res.error || "Target does not satisfy alert-extractor/2 contract.";
        errBox.hidden = false;
      }
      preview.textContent = JSON.stringify(target || { decision: state.labeling.draft.decision }, null, 2);
      $("btn-editor-save").disabled = !valid;
      renderFieldInspectors();
    } catch (err) {
      if (seq !== state.labeling.validateSeq) return;
      state.labeling.validation = { valid: false, target: null, error: err.message, inferred: {} };
      pill.textContent = "Validation Error";
      pill.className = "validation-pill is-invalid";
      errBox.textContent = err.message;
      errBox.hidden = false;
      $("btn-editor-save").disabled = true;
    }
  }

  async function saveCurrentLabel() {
    const cur = state.labeling.current;
    if (!cur || !cur.source) return;
    if (!state.labeling.validation.valid || !state.labeling.validation.target) {
      showToast(state.labeling.validation.error || "Fix validation errors before saving.", true);
      return;
    }

    const payload = Object.assign(buildValidatePayload(), {
      target: state.labeling.validation.target,
      label_origin: "human",
      notes: state.labeling.draft.notes || "",
      used_analyzer_prefill: Boolean(state.labeling.usedAnalyzerPrefill),
    });

    try {
      await apiFetch(`/api/sources/${encodeURIComponent(cur.source.source_id)}/label`, {
        method: "POST",
        body: payload,
      });
      showToast(`Saved ${state.labeling.draft.decision} label`);
      // Refresh explorer stats in background
      loadOverview();
      refreshExplorerTable();
      // Advance to next item in queue
      if (state.labeling.queueIndex < state.labeling.queue.length - 1) {
        state.labeling.queueIndex += 1;
        await loadEditorRow(state.labeling.queue[state.labeling.queueIndex]);
      } else {
        await loadEditorRow(cur.source.source_id);
        showToast("Reached end of labeling slice!");
      }
    } catch (err) {
      showToast(`Save failed: ${err.message}`, true);
    }
  }

  async function deleteCurrentLabel() {
    const cur = state.labeling.current;
    if (!cur || !cur.source) return;
    try {
      await apiFetch(`/api/sources/${encodeURIComponent(cur.source.source_id)}/label`, {
        method: "DELETE",
      });
      showToast("Label deleted");
      loadOverview();
      refreshExplorerTable();
      await loadEditorRow(cur.source.source_id);
    } catch (err) {
      showToast(`Delete failed: ${err.message}`, true);
    }
  }

  async function stepQueue(delta) {
    const nextIdx = state.labeling.queueIndex + delta;
    if (nextIdx < 0 || nextIdx >= state.labeling.queue.length) return;
    state.labeling.queueIndex = nextIdx;
    await loadEditorRow(state.labeling.queue[nextIdx]);
  }

  function clearField(field) {
    const d = state.labeling.draft;
    d[`${field}_tokens`] = [];
    if (field === "amount") d.amount_value = "";
    if (field === "direction") d.direction = "";
    if (field === "account") {
      d.account_reference = "";
      d.account_null = false;
    }
    if (field === "counterparty") {
      d.counterparty_value = "";
      d.counterparty_null = false;
    }
    renderTokenCanvas();
    renderFieldInspectors();
    runLiveValidation();
  }

  /* ==================== TAB 3: BENCHMARK COMPARISON ==================== */

  function normalizeBenchmarkRun(raw) {
    const m = raw.metrics || raw.summary || {};
    const dec = m.decision || {};
    const em = m.exact_match || {};
    const pf = m.per_field || {};
    const eff = m.efficiency || {};

    return Object.assign({}, raw, {
      run_id: raw.run_id || raw.id,
      model_name: raw.model_name || raw.model_identifier || "Unknown Model",
      grounding_format: raw.grounding_format || raw.format || "format_a_offsets",
      dataset_source: raw.dataset_source || raw.source || raw.split || "—",
      gguf_size_mb: raw.gguf_size_mb ?? eff.gguf_size_mb ?? null,
      decision_accuracy: raw.decision_accuracy ?? dec.accuracy ?? null,
      decision_macro_f1: raw.decision_macro_f1 ?? dec.macro_f1 ?? null,
      hard_negative_fpr: raw.hard_negative_fpr ?? dec.hard_negative_fpr ?? dec.none_fpr ?? null,
      strict_end_to_end_exact_match:
        raw.strict_end_to_end_exact_match ?? em.strict_end_to_end_exact_match ?? null,
      amount_currency_accuracy: raw.amount_currency_accuracy ?? pf.amount_currency_accuracy ?? null,
      direction_accuracy: raw.direction_accuracy ?? pf.direction_accuracy ?? null,
      account_accuracy: raw.account_accuracy ?? pf.account_accuracy ?? null,
      counterparty_accuracy: raw.counterparty_accuracy ?? pf.counterparty_accuracy ?? null,
      span_offset_error_rate: raw.span_offset_error_rate ?? pf.span_offset_error_rate ?? null,
      tokens_per_sec: raw.tokens_per_sec ?? eff.tokens_per_sec ?? null,
      ms_per_alert_mean: raw.ms_per_alert_mean ?? eff.ms_per_alert_mean ?? null,
      _metrics: m,
    });
  }

  async function loadBenchmarks() {
    try {
      const data = await apiFetch("/api/benchmarks");
      const list = Array.isArray(data) ? data : data.runs || [];
      state.benchmarks.runs = list.map(normalizeBenchmarkRun);
      $("tab-badge-benchmarks").textContent = fmtInt(state.benchmarks.runs.length);
      renderBenchmarksView();
    } catch (err) {
      showToast(`Failed to load benchmarks: ${err.message}`, true);
    }
  }

  function renderBenchmarksView() {
    const runs = state.benchmarks.runs;
    $("benchmarks-empty-state").hidden = runs.length > 0;
    $("benchmarks-workspace").hidden = runs.length === 0;
    if (!runs.length) return;

    renderBenchmarkGroupedChart();
    renderBenchmarkTable();
  }

  function renderBenchmarkGroupedChart() {
    const key = state.benchmarks.metricKey;
    const isPercent = key !== "tokens_per_sec" && key !== "ms_per_alert_mean";
    const byModel = new Map();

    state.benchmarks.runs.forEach((run) => {
      const mKey = `${run.model_name}`;
      if (!byModel.has(mKey)) {
        byModel.set(mKey, { label: run.model_name, formatA: null, formatB: null, runA: null, runB: null });
      }
      const entry = byModel.get(mKey);
      const val = isPercent ? toPct100(run[key]) : (run[key] != null ? Number(run[key]) : null);
      const fmt = String(run.grounding_format || "").toLowerCase();
      if (fmt.includes("format_b") || fmt.includes("text_only")) {
        if (entry.formatB === null) {
          entry.formatB = val;
          entry.runB = run;
        }
      } else if (entry.formatA === null) {
        entry.formatA = val;
        entry.runA = run;
      }
    });

    window.StudioCharts.renderGroupedBars($("chart-bench-compare"), Array.from(byModel.values()), {
      isPercent,
      onSelect: (group, seriesLabel) => {
        const picked = seriesLabel.includes("Format B") ? group.runB : group.runA;
        if (picked) selectBenchmarkRun(picked.run_id);
      },
    });
  }

  function renderBenchmarkTable() {
    const col = state.benchmarks.sortCol;
    const dir = state.benchmarks.sortDir === "asc" ? 1 : -1;
    const sorted = state.benchmarks.runs.slice().sort((a, b) => {
      const va = a[col];
      const vb = b[col];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "string" || typeof vb === "string") {
        return String(va).localeCompare(String(vb)) * dir;
      }
      return (Number(va) - Number(vb)) * dir;
    });

    document.querySelectorAll("#bench-table th[data-sort]").forEach((th) => {
      th.classList.remove("sort-asc", "sort-desc");
      if (th.dataset.sort === col) {
        th.classList.add(dir === 1 ? "sort-asc" : "sort-desc");
      }
    });

    const tbody = $("bench-tbody");
    clearChildren(tbody);
    sorted.forEach((run) => {
      const tr = document.createElement("tr");
      if (run.run_id === state.benchmarks.selectedRunId) {
        tr.classList.add("is-selected");
      }
      const isFmtB = String(run.grounding_format || "").includes("format_b");
      const cells = [
        { text: run.model_name, cls: "" },
        { text: fmtNum(run.gguf_size_mb, 0), cls: "num" },
        { badge: isFmtB ? "Format B · Text" : "Format A · Offsets", badgeCls: isFmtB ? "badge-posted" : "badge-val" },
        { text: run.dataset_source, cls: "" },
        { text: fmtPctRatio(run.decision_accuracy), cls: "num" },
        { text: fmtPctRatio(run.decision_macro_f1), cls: "num" },
        { text: fmtPctRatio(run.hard_negative_fpr), cls: "num" },
        { text: fmtPctRatio(run.strict_end_to_end_exact_match), cls: "num" },
        { text: fmtPctRatio(run.amount_currency_accuracy), cls: "num" },
        { text: fmtPctRatio(run.direction_accuracy), cls: "num" },
        { text: fmtPctRatio(run.account_accuracy), cls: "num" },
        { text: fmtPctRatio(run.counterparty_accuracy), cls: "num" },
        { text: fmtPctRatio(run.span_offset_error_rate), cls: "num" },
        { text: fmtNum(run.tokens_per_sec, 1), cls: "num" },
        { text: fmtNum(run.ms_per_alert_mean, 0), cls: "num" },
      ];
      cells.forEach((c) => {
        const td = makeEl("td", c.cls || "");
        if (c.badge) {
          td.appendChild(makeEl("span", `badge ${c.badgeCls}`, c.badge));
        } else {
          td.textContent = c.text;
        }
        tr.appendChild(td);
      });
      tr.addEventListener("click", () => selectBenchmarkRun(run.run_id));
      tbody.appendChild(tr);
    });
  }

  async function selectBenchmarkRun(runId) {
    state.benchmarks.selectedRunId = runId;
    state.benchmarks.errors.offset = 0;
    state.benchmarks.errors.error_type = "";
    $("bench-error-type-filter").value = "";
    renderBenchmarkTable();

    try {
      const detail = await apiFetch(`/api/benchmarks/${encodeURIComponent(runId)}`);
      state.benchmarks.selectedRun = normalizeBenchmarkRun(detail);
      renderSelectedRunDetail();
      await loadBenchmarkErrors();
    } catch (err) {
      // Fallback to summary run object if detail endpoint unavailable
      const fallback = state.benchmarks.runs.find((r) => r.run_id === runId);
      if (fallback) {
        state.benchmarks.selectedRun = fallback;
        renderSelectedRunDetail();
        await loadBenchmarkErrors();
      } else {
        showToast(`Failed to load run details: ${err.message}`, true);
      }
    }
  }

  function renderSelectedRunDetail() {
    const run = state.benchmarks.selectedRun;
    const sec = $("bench-detail-section");
    if (!run) {
      sec.hidden = true;
      return;
    }
    sec.hidden = false;
    $("bench-detail-title").textContent = `${run.model_name} · ${run.grounding_format}`;
    $("bench-detail-meta").textContent = `Run ${run.run_id} · ${run.dataset_source}`;

    const m = run._metrics || {};
    const dec = m.decision || {};
    const pf = m.per_field || {};

    // 1. Confusion Matrix
    const cmWrap = $("bench-confusion-matrix");
    clearChildren(cmWrap);
    const cm = dec.confusion_matrix || run.confusion_matrix || {};
    const labels = ["posted", "none", "abstain"];
    const tbl = makeEl("table", "confusion-table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    hr.appendChild(makeEl("th", "", "Gold \\ Pred"));
    labels.forEach((p) => hr.appendChild(makeEl("th", "", p)));
    thead.appendChild(hr);
    tbl.appendChild(thead);

    const tb = document.createElement("tbody");
    labels.forEach((g) => {
      const tr = document.createElement("tr");
      tr.appendChild(makeEl("th", "", g));
      labels.forEach((p) => {
        const val = Number((cm[g] && cm[g][p]) ?? cm[`${g}->${p}`] ?? 0);
        const cls = g === p ? "confusion-diag" : (val > 0 ? "confusion-err" : "");
        tr.appendChild(makeEl("td", cls, fmtInt(val)));
      });
      tb.appendChild(tr);
    });
    tbl.appendChild(tb);
    cmWrap.appendChild(tbl);

    // 2. Per-Field Accuracies
    const fieldItems = [
      { key: "amount", label: "Amount + Currency", value: toPct100(run.amount_currency_accuracy) || 0, color: "#0F766E" },
      { key: "direction", label: "Direction", value: toPct100(run.direction_accuracy) || 0, color: "#C2410C" },
      { key: "account", label: "Account", value: toPct100(run.account_accuracy) || 0, color: "#4338CA" },
      { key: "counterparty", label: "Counterparty", value: toPct100(run.counterparty_accuracy) || 0, color: "#9333EA" },
    ];
    if (pf.by_channel && typeof pf.by_channel === "object") {
      const chLabels = {
        sms: "SMS",
        app_notification: "App Push",
        email_notification: "Email Push",
      };
      Object.entries(pf.by_channel).forEach(([ch, stats]) => {
        const v = toPct100(stats && (stats.strict_end_to_end_exact_match ?? stats.exact_match ?? stats.accuracy));
        if (v !== null) {
          fieldItems.push({
            key: `ch_${ch}`,
            label: `Channel: ${chLabels[ch] || ch}`,
            value: v,
            color: "#57534E",
          });
        }
      });
    }
    window.StudioCharts.renderHorizontalBars($("chart-bench-fields"), fieldItems, {
      fixedMax: 100,
      labelWidth: 162,
      valueFormatter: (v) => `${v.toFixed(1)}%`,
    });

    // 3. Failure Reason Breakdown
    const reasonCounts = dec.reason_code_counts || run.reason_code_counts || {};
    const reasonBars = Object.entries(reasonCounts)
      .map(([code, count]) => ({
        key: code,
        label: code,
        value: Number(count || 0),
        color: "#C2410C",
      }))
      .filter((r) => r.value > 0)
      .sort((a, b) => b.value - a.value);
    window.StudioCharts.renderHorizontalBars($("chart-bench-reasons"), reasonBars, {
      labelWidth: 150,
      emptyMessage: "Zero validation / failure reason codes.",
    });
  }

  async function loadBenchmarkErrors() {
    const runId = state.benchmarks.selectedRunId;
    if (!runId) return;
    const eState = state.benchmarks.errors;
    const params = new URLSearchParams({
      limit: String(eState.limit),
      offset: String(eState.offset),
    });
    if (eState.error_type) params.set("error_type", eState.error_type);

    try {
      const data = await apiFetch(
        `/api/benchmarks/${encodeURIComponent(runId)}/errors?${params.toString()}`
      );
      eState.total = Number(data.total || 0);
      eState.items = Array.isArray(data.items) ? data.items : [];
      renderBenchmarkErrors();
    } catch (err) {
      showToast(`Failed to load benchmark errors: ${err.message}`, true);
    }
  }

  function renderBenchmarkErrors() {
    const eState = state.benchmarks.errors;
    const list = $("bench-errors-list");
    clearChildren(list);

    $("bench-errors-count").textContent = `${fmtInt(eState.total)} errors`;

    if (!eState.items.length) {
      list.appendChild(makeEl("div", "chart-empty", "No errors found for this filter."));
    } else {
      eState.items.forEach((item) => {
        const card = makeEl("div", "error-item");

        const head = makeEl("div", "error-item-head");
        const left = makeEl("div", "queue-meta");
        left.appendChild(makeEl("span", "badge badge-abstain", item.error_type || "mismatch"));
        if (item.reason_code) left.appendChild(makeEl("span", "badge badge-neutral", item.reason_code));
        if (item.source_channel) left.appendChild(makeEl("span", "badge badge-neutral", item.source_channel));
        if (item.category) left.appendChild(makeEl("span", "badge badge-neutral", item.category));
        head.appendChild(left);

        const right = makeEl("span", "card-hint", `${item.source_id || ""}${item.latency_ms ? " · " + fmtNum(item.latency_ms, 0) + " ms" : ""}`);
        head.appendChild(right);
        card.appendChild(head);

        if (item.source_text || item.text) {
          card.appendChild(makeEl("div", "error-source-text", item.source_text || item.text));
        }

        const grid = makeEl("div", "error-diff-grid");
        const goldBox = makeEl("div", "diff-box");
        goldBox.appendChild(makeEl("div", "eyebrow", "GOLD (alert-extractor/2)"));
        goldBox.appendChild(makeEl("pre", "", formatMaybeJson(item.gold || item.gold_json)));

        const predBox = makeEl("div", "diff-box");
        predBox.appendChild(makeEl("div", "eyebrow", "PREDICTED"));
        predBox.appendChild(
          makeEl("pre", "", formatMaybeJson(item.predicted || item.predicted_json || item.raw_output))
        );

        grid.appendChild(goldBox);
        grid.appendChild(predBox);
        card.appendChild(grid);
        list.appendChild(card);
      });
    }

    const start = eState.total === 0 ? 0 : eState.offset + 1;
    const end = Math.min(eState.total, eState.offset + eState.items.length);
    const page = Math.floor(eState.offset / eState.limit) + 1;
    const pages = Math.max(1, Math.ceil(eState.total / eState.limit));
    $("bench-errors-range").textContent = `Showing ${fmtInt(start)}–${fmtInt(end)} of ${fmtInt(eState.total)}`;
    $("bench-errors-page").textContent = `Page ${page} of ${pages}`;
    $("btn-errors-prev").disabled = eState.offset <= 0;
    $("btn-errors-next").disabled = eState.offset + eState.limit >= eState.total;
  }

  function formatMaybeJson(val) {
    if (val === null || val === undefined) return "null";
    if (typeof val === "string") {
      try {
        return JSON.stringify(JSON.parse(val), null, 2);
      } catch (_err) {
        return val;
      }
    }
    return JSON.stringify(val, null, 2);
  }

  /* ==================== MODALS (SPLITS & EXPORT) ==================== */

  function openModal(id) {
    const el = $(id);
    if (el) el.hidden = false;
  }

  function closeModal(id) {
    const el = $(id);
    if (el) el.hidden = true;
  }

  async function handleAssignSplits(evt) {
    evt.preventDefault();
    const resBox = $("splits-result-box");
    const btn = $("btn-run-splits");
    btn.disabled = true;
    try {
      const payload = {
        train_ratio: parseFloat($("split-train-ratio").value),
        val_ratio: parseFloat($("split-val-ratio").value),
        test_ratio: parseFloat($("split-test-ratio").value),
        seed: parseInt($("split-seed").value, 10),
        reset: $("split-reset").checked,
      };
      const result = await apiFetch("/api/splits/assign", { method: "POST", body: payload });
      resBox.textContent = JSON.stringify(result, null, 2);
      resBox.hidden = false;
      showToast("Stratified template-disjoint splits assigned");
      await loadOverview();
      await refreshExplorerTable();
    } catch (err) {
      resBox.textContent = `Error: ${err.message}`;
      resBox.hidden = false;
      showToast(`Split assignment failed: ${err.message}`, true);
    } finally {
      btn.disabled = false;
    }
  }

  async function handleExportColab(evt) {
    evt.preventDefault();
    const resBox = $("export-result-box");
    const btn = $("btn-run-export");
    const formats = [];
    if ($("export-fmt-a").checked) formats.push("format_a");
    if ($("export-fmt-b").checked) formats.push("format_b");
    if (!formats.length) {
      showToast("Select at least one export format.", true);
      return;
    }
    btn.disabled = true;
    try {
      const payload = {
        name: $("export-name").value.trim(),
        formats,
        include_prefilter_excluded: $("export-include-excluded").checked,
      };
      const result = await apiFetch("/api/export", { method: "POST", body: payload });
      resBox.textContent = JSON.stringify(result, null, 2);
      resBox.hidden = false;
      showToast("Exported Colab JSONL under PRIVATE_DATA/sms_processing/exports/");
    } catch (err) {
      resBox.textContent = `Error: ${err.message}`;
      resBox.hidden = false;
      showToast(`Export failed: ${err.message}`, true);
    } finally {
      btn.disabled = false;
    }
  }

  /* ==================== EVENT BINDINGS ==================== */

  function bindEvents() {
    // Top tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Modals
    $("btn-open-splits").addEventListener("click", () => {
      $("splits-result-box").hidden = true;
      openModal("modal-splits");
    });
    $("btn-open-export").addEventListener("click", () => {
      $("export-result-box").hidden = true;
      openModal("modal-export");
    });
    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => closeModal(btn.dataset.closeModal));
    });
    $("form-splits").addEventListener("submit", handleAssignSplits);
    $("form-export").addEventListener("submit", handleExportColab);

    // Explorer chart toggles
    document.querySelectorAll("[data-comp-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.explorer.compMode = btn.dataset.compMode;
        document.querySelectorAll("[data-comp-mode]").forEach((b) => b.classList.toggle("is-active", b === btn));
        renderExplorerCharts();
      });
    });
    $("comp-metric-select").addEventListener("change", (e) => {
      state.explorer.compMetric = e.target.value;
      renderExplorerCharts();
    });
    document.querySelectorAll("[data-pareto-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.explorer.paretoMode = btn.dataset.paretoMode;
        document.querySelectorAll("[data-pareto-mode]").forEach((b) => b.classList.toggle("is-active", b === btn));
        renderExplorerCharts();
      });
    });
    document.querySelectorAll("[data-slice-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.explorer.sliceMode = btn.dataset.sliceMode;
        document.querySelectorAll("[data-slice-mode]").forEach((b) => b.classList.toggle("is-active", b === btn));
        renderExplorerCharts();
      });
    });

    // Explorer table filters
    let searchTimer = null;
    $("filter-search").addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.explorer.filters.search = e.target.value.trim();
        state.explorer.offset = 0;
        refreshExplorerTable();
      }, 220);
    });
    [
      ["filter-prefilter", "prefilter_decision"],
      ["filter-split", "split"],
      ["filter-labeled", "labeled"],
      ["filter-origin", "dataset_origin"],
    ].forEach(([elId, filterKey]) => {
      $(elId).addEventListener("change", (e) => {
        state.explorer.filters[filterKey] = e.target.value;
        state.explorer.offset = 0;
        renderExplorerCharts();
        refreshExplorerTable();
      });
    });
    $("filter-reps-only").addEventListener("change", (e) => {
      state.explorer.filters.representatives_only = e.target.checked;
      state.explorer.offset = 0;
      refreshExplorerTable();
    });
    $("btn-clear-filters").addEventListener("click", clearAllExplorerFilters);

    $("btn-sources-prev").addEventListener("click", () => {
      state.explorer.offset = Math.max(0, state.explorer.offset - state.explorer.limit);
      refreshExplorerTable();
    });
    $("btn-sources-next").addEventListener("click", () => {
      state.explorer.offset += state.explorer.limit;
      refreshExplorerTable();
    });
    $("btn-label-slice").addEventListener("click", () => openSliceInLabeler(null));

    // Tab 2: Grounded Labeling controls
    $("btn-queue-back").addEventListener("click", () => switchTab("explorer"));
    $("btn-empty-go-explorer").addEventListener("click", () => switchTab("explorer"));
    $("btn-queue-prev").addEventListener("click", () => stepQueue(-1));
    $("btn-queue-next").addEventListener("click", () => stepQueue(1));

    $("toggle-prefill").addEventListener("change", async (e) => {
      const enabled = e.target.checked;
      state.labeling.prefillEnabled = enabled;
      const cur = state.labeling.current;
      if (cur && cur.source) {
        if (enabled && !cur.analyzer_prefill) {
          await loadEditorRow(cur.source.source_id, { includePrefill: true, preserveDraft: true });
        } else {
          $("blinded-warning-banner").hidden = !(cur.source.split === "test" && enabled);
          renderTokenCanvas();
          renderAdvisoryCard();
        }
      }
    });
    $("btn-apply-prefill").addEventListener("click", applyAnalyzerPrefill);

    document.querySelectorAll(".decision-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.labeling.draft.decision = btn.dataset.decision;
        renderDecisionButtons();
        runLiveValidation();
      });
    });

    $("btn-editor-save").addEventListener("click", saveCurrentLabel);
    $("btn-editor-skip").addEventListener("click", () => stepQueue(1));
    $("btn-editor-delete").addEventListener("click", deleteCurrentLabel);

    $("btn-clear-all-tokens").addEventListener("click", () => {
      FIELD_ORDER.forEach(clearField);
    });

    document.querySelectorAll("[data-select-field]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.labeling.activeField = btn.dataset.selectField;
        renderActiveFieldPill();
      });
    });
    document.querySelectorAll(".field-card").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target.closest("button, input, select")) return;
        state.labeling.activeField = card.dataset.field;
        renderActiveFieldPill();
      });
    });
    document.querySelectorAll("[data-clear-field]").forEach((btn) => {
      btn.addEventListener("click", () => clearField(btn.dataset.clearField));
    });

    let valTimer = null;
    const scheduleValidate = () => {
      clearTimeout(valTimer);
      valTimer = setTimeout(runLiveValidation, 180);
    };

    $("input-amount-value").addEventListener("input", (e) => {
      state.labeling.draft.amount_value = e.target.value;
      scheduleValidate();
    });
    $("select-currency").addEventListener("change", (e) => {
      state.labeling.draft.currency = e.target.value;
      runLiveValidation();
    });
    [$("btn-dir-debit"), $("btn-dir-credit")].forEach((btn) => {
      btn.addEventListener("click", () => {
        state.labeling.draft.direction = btn.dataset.dir;
        renderFieldInspectors();
        runLiveValidation();
      });
    });
    $("btn-account-null").addEventListener("click", () => {
      const d = state.labeling.draft;
      d.account_null = !d.account_null;
      if (d.account_null) {
        d.account_tokens = [];
        d.account_reference = "";
      }
      renderTokenCanvas();
      renderFieldInspectors();
      runLiveValidation();
    });
    $("btn-counterparty-null").addEventListener("click", () => {
      const d = state.labeling.draft;
      d.counterparty_null = !d.counterparty_null;
      if (d.counterparty_null) {
        d.counterparty_tokens = [];
        d.counterparty_value = "";
      }
      renderTokenCanvas();
      renderFieldInspectors();
      runLiveValidation();
    });
    $("input-account-ref").addEventListener("input", (e) => {
      state.labeling.draft.account_reference = e.target.value;
      scheduleValidate();
    });
    $("input-counterparty-val").addEventListener("input", (e) => {
      state.labeling.draft.counterparty_value = e.target.value;
      scheduleValidate();
    });
    $("input-label-notes").addEventListener("input", (e) => {
      state.labeling.draft.notes = e.target.value;
    });

    // Keyboard shortcuts for Tab 2
    document.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape") {
        closeModal("modal-splits");
        closeModal("modal-export");
        return;
      }
      if (state.activeTab !== "labeling" || !state.labeling.current) return;
      const tag = (evt.target && evt.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
        return;
      }
      if (evt.metaKey || evt.ctrlKey || evt.altKey) return;

      const k = evt.key.toLowerCase();
      if (k === "1") {
        evt.preventDefault();
        state.labeling.draft.decision = "posted";
        renderDecisionButtons();
        runLiveValidation();
      } else if (k === "2") {
        evt.preventDefault();
        state.labeling.draft.decision = "none";
        renderDecisionButtons();
        runLiveValidation();
      } else if (k === "3") {
        evt.preventDefault();
        state.labeling.draft.decision = "abstain";
        renderDecisionButtons();
        runLiveValidation();
      } else if (k === "q") {
        evt.preventDefault();
        state.labeling.activeField = "amount";
        renderActiveFieldPill();
      } else if (k === "w") {
        evt.preventDefault();
        state.labeling.activeField = "direction";
        renderActiveFieldPill();
      } else if (k === "e") {
        evt.preventDefault();
        state.labeling.activeField = "account";
        renderActiveFieldPill();
      } else if (k === "r") {
        evt.preventDefault();
        state.labeling.activeField = "counterparty";
        renderActiveFieldPill();
      } else if (k === "d") {
        evt.preventDefault();
        state.labeling.draft.direction = "debit";
        renderFieldInspectors();
        runLiveValidation();
      } else if (k === "c") {
        evt.preventDefault();
        state.labeling.draft.direction = "credit";
        renderFieldInspectors();
        runLiveValidation();
      } else if (k === "x") {
        evt.preventDefault();
        clearField(state.labeling.activeField);
      } else if (k === "s") {
        evt.preventDefault();
        stepQueue(1);
      } else if (evt.key === "ArrowLeft") {
        evt.preventDefault();
        stepQueue(-1);
      } else if (evt.key === "ArrowRight") {
        evt.preventDefault();
        stepQueue(1);
      } else if (evt.key === "Enter") {
        evt.preventDefault();
        saveCurrentLabel();
      }
    });

    // Tab 3: Benchmarks
    $("bench-metric-select").addEventListener("change", (e) => {
      state.benchmarks.metricKey = e.target.value;
      renderBenchmarkGroupedChart();
    });
    $("btn-bench-refresh").addEventListener("click", loadBenchmarks);
    document.querySelectorAll("#bench-table th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (state.benchmarks.sortCol === col) {
          state.benchmarks.sortDir = state.benchmarks.sortDir === "asc" ? "desc" : "asc";
        } else {
          state.benchmarks.sortCol = col;
          state.benchmarks.sortDir = "desc";
        }
        renderBenchmarkTable();
      });
    });
    $("bench-error-type-filter").addEventListener("change", (e) => {
      state.benchmarks.errors.error_type = e.target.value;
      state.benchmarks.errors.offset = 0;
      loadBenchmarkErrors();
    });
    $("btn-errors-prev").addEventListener("click", () => {
      state.benchmarks.errors.offset = Math.max(0, state.benchmarks.errors.offset - state.benchmarks.errors.limit);
      loadBenchmarkErrors();
    });
    $("btn-errors-next").addEventListener("click", () => {
      state.benchmarks.errors.offset += state.benchmarks.errors.limit;
      loadBenchmarkErrors();
    });
  }

  /* ==================== BOOTSTRAP ==================== */

  async function init() {
    bindEvents();
    populateCurrencyDropdown();
    await Promise.all([loadOverview(), refreshExplorerTable(), loadBenchmarks()]);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
