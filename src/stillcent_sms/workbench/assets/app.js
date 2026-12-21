"use strict";

const params = new URLSearchParams(window.location.search);
const incomingToken = params.get("token");
if (incomingToken) {
  sessionStorage.setItem("workbenchToken", incomingToken);
  history.replaceState({}, "", "/");
}
const token = sessionStorage.getItem("workbenchToken") || "";

const state = {
  activeTab: "segregation",
  segregationData: null,
  segregationDirty: true,
  offset: 0,
  limit: 50,
  total: 0,
  rowIds: [],
  focusedSpans: {},
  focusedDirty: false,
  activeFocusedField: null,
  armedPickField: null,
  selectedId: null,
  selectedRecord: null,
  selectedReviewer: null,
  correctionRevision: 0,
  hasDisagreement: false,
  exportSelections: [],
  listHistory: [],
  groupFilters: {
    normalized_template_group: null,
    sender_family_group: null,
    sender_template_group: null,
  },
};

const classes = ["posted_candidate", "financial_non_posted", "non_financial", "ambiguous", "invalid_outgoing"];
const eventStates = ["posted", "not_posted", "no_event", "unknown"];
const families = ["", "bank_transfer", "bill_payment", "card_purchase", "cash_deposit", "cash_withdrawal", "fee_charge", "insurance", "interest", "investment", "loan", "merchant_payment", "refund", "salary_income", "upi_transfer", "wallet", "other_financial", "unknown"];
const rails = ["", "bank_internal", "card", "cash", "imps", "nach", "neft", "other", "rtgs", "upi", "wallet", "unknown"];
const focusFields = ["amount_span", "direction_span", "account_span", "counterparty_span"];

const resumeControlIds = {
  source_set: "sourceSetFilter",
  pool: "poolFilter",
  operational_class: "classFilter",
  event_state: "eventStateFilter",
  financial_family: "familyFilter",
  payment_rail: "railFilter",
  disposition: "dispositionFilter",
  selector_action: "selectorActionFilter",
  review_state: "reviewFilter",
  reviewer_state: "reviewerStateFilter",
  disagreement: "disagreementFilter",
  candidate_coverage: "candidateCoverageFilter",
  imported_feedback: "importedFeedbackFilter",
  time_group: "timeGroupFilter",
  time_from: "fromDate",
  time_to: "toDate",
};

const FILTER_CHANGE_IDS = [
  "prefilterFilter",
  "reviewFilter",
  "poolFilter",
  "classFilter",
  "eventStateFilter",
  "familyFilter",
  "railFilter",
  "dispositionFilter",
  "reviewerStateFilter",
  "selectorActionFilter",
  "disagreementFilter",
  "candidateCoverageFilter",
  "importedFeedbackFilter",
  "timeGroupFilter",
  "fromDate",
  "toDate",
  "sortBy",
  "sortDesc",
];

let focusedAutosaveTimer = null;
let focusedSaveInFlight = Promise.resolve();
let searchDebounceTimer = null;

function el(id) { return document.getElementById(id); }

function reviewer() {
  const value = el("reviewerId").value.trim();
  if (!value) throw new Error("Enter a local reviewer name first.");
  localStorage.setItem("workbenchReviewer", value);
  return value;
}

function hasReviewer() {
  return Boolean(el("reviewerId").value.trim());
}

function optionList(target, values, firstLabel) {
  target.textContent = "";
  values.forEach((value, index) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = index === 0 && value === "" ? firstLabel : value.replaceAll("_", " ");
    target.append(option);
  });
}

optionList(el("classFilter"), ["", ...classes], "All classes");
optionList(el("eventStateFilter"), ["", ...eventStates], "All states");
optionList(el("familyFilter"), families, "All families");
optionList(el("railFilter"), rails, "All rails");
optionList(el("focusClass"), ["", ...classes], "Choose…");
optionList(el("focusState"), ["", ...eventStates], "Choose…");
optionList(el("focusFamily"), families, "None");
optionList(el("focusRail"), rails, "None");
el("reviewerId").value = localStorage.getItem("workbenchReviewer") || "";

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {"X-Workbench-Token": token, ...(options.headers || {})},
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "Local workbench request failed.");
  return body;
}

async function post(path, body) {
  return api(path, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
}

function toast(message, error = false) {
  const node = el("toast");
  node.textContent = message;
  node.className = error ? "show error" : "show";
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => { node.className = ""; }, 3500);
}

function queryString(extra = {}) {
  const values = {reviewer_id: reviewer(), ...extra};
  const query = new URLSearchParams();
  Object.entries(values).forEach(([key, value]) => {
    if (value !== "" && value !== null && value !== undefined) query.set(key, value);
  });
  return query.toString();
}

async function run(task) {
  try {
    await task();
  } catch (error) {
    toast(error.message || "Operation failed.", true);
  }
}

/* Tab switching */
async function switchTab(tab, {refreshSegregation = false} = {}) {
  if (tab === state.activeTab && !refreshSegregation) return;
  if (state.activeTab === "annotate" && tab !== "annotate") {
    await flushFocusedDraft();
  }
  state.activeTab = tab;
  const isSeg = tab === "segregation";
  el("segregationView").hidden = !isSeg;
  el("annotateView").hidden = isSeg;
  el("tabSegregation").classList.toggle("active", isSeg);
  el("tabSegregation").setAttribute("aria-selected", String(isSeg));
  el("tabAnnotate").classList.toggle("active", !isSeg);
  el("tabAnnotate").setAttribute("aria-selected", String(!isSeg));
  if (isSeg && hasReviewer() && (state.segregationDirty || refreshSegregation || !state.segregationData)) {
    await loadSegregation();
  }
}

/* Source sets */
async function loadSourceSets() {
  const sets = await api("/api/source-sets?" + queryString());
  const select = el("sourceSetFilter");
  const previous = select.value;
  select.textContent = "";
  const all = document.createElement("option");
  all.value = "";
  all.textContent = "All messages";
  select.append(all);
  sets.forEach((set) => {
    const option = document.createElement("option");
    option.value = set.id;
    option.textContent = set.name + " (" + Number(set.count).toLocaleString() + ")";
    select.append(option);
  });
  if (previous) select.value = previous;
}

/* Tab 1: Dataset & Prefilter Segregation + Pipeline Health */
async function loadSegregation() {
  if (!hasReviewer()) {
    el("segregationReviewerPrompt").hidden = false;
    el("segregationContent").hidden = true;
    return;
  }
  el("segregationReviewerPrompt").hidden = true;
  el("segregationContent").hidden = false;
  const data = await api(`/api/segregation?${queryString()}`);
  state.segregationData = data;
  state.segregationDirty = false;
  renderSegregation(data);
}

function renderMetricCard(label, value, sub = "") {
  const card = document.createElement("div");
  card.className = "metric-card";
  const lbl = document.createElement("div");
  lbl.className = "metric-label";
  lbl.textContent = label;
  const val = document.createElement("div");
  val.className = "metric-value";
  val.textContent = Number(value || 0).toLocaleString();
  card.append(lbl, val);
  if (sub) {
    const subEl = document.createElement("div");
    subEl.className = "metric-sub";
    subEl.textContent = sub;
    card.append(subEl);
  }
  return card;
}

function renderBucketRow(bucket) {
  const row = document.createElement("button");
  row.type = "button";
  row.className = "bucket-row";

  const info = document.createElement("div");
  info.className = "bucket-info";
  const label = document.createElement("span");
  label.className = "bucket-label";
  label.textContent = bucket.label || bucket.reason;
  const pill = document.createElement("span");
  pill.className = "reason-pill";
  pill.textContent = bucket.reason;
  info.append(label, pill);

  const track = document.createElement("div");
  track.className = "bucket-bar-track";
  const fill = document.createElement("div");
  fill.className = "bucket-bar-fill " + (bucket.decision === "pass" ? "pass" : "exclude");
  const pct = Math.max(0, Math.min(100, Number(bucket.pct || 0)));
  fill.style.width = `${bucket.count > 0 ? Math.max(pct, 1.5) : 0}%`;
  track.append(fill);

  const stats = document.createElement("div");
  stats.className = "bucket-stats";
  const count = document.createElement("span");
  count.className = "bucket-count";
  count.textContent = Number(bucket.count || 0).toLocaleString();
  const pctNode = document.createElement("span");
  pctNode.className = "bucket-pct";
  pctNode.textContent = `${pct.toFixed(1)}%`;
  stats.append(count, pctNode);

  if (bucket.reviewed_count > 0) {
    const rev = document.createElement("span");
    rev.className = "mini-pill";
    rev.textContent = `${bucket.reviewed_count} rev`;
    stats.append(rev);
    if (bucket.submitted_posted > 0) {
      const tx = document.createElement("span");
      tx.className = "mini-pill tx";
      tx.textContent = `${bucket.submitted_posted} tx`;
      stats.append(tx);
    }
    if (bucket.submitted_none > 0) {
      const none = document.createElement("span");
      none.className = "mini-pill none";
      none.textContent = `${bucket.submitted_none} none`;
      stats.append(none);
    }
    if (bucket.submitted_abstain > 0) {
      const abs = document.createElement("span");
      abs.className = "mini-pill abstain";
      abs.textContent = `${bucket.submitted_abstain} abs`;
      stats.append(abs);
    }
  }

  row.append(info, track, stats);
  row.addEventListener("click", () => run(() => openAnnotateWithFilter({
    prefilterValue: `${bucket.decision}:${bucket.reason}`,
    toastText: `Filtered to ${bucket.label || bucket.reason} (${bucket.decision}: ${bucket.reason}).`,
  })));
  return row;
}

function renderSegregation(data) {
  el("segregationPolicyId").textContent = data.policy_id || "stillcent.alert-prefilter/2";
  el("healthAnalysisContract").textContent = data.analysis_contract || "stillcent.sms-analysis/2";

  const summary = el("segregationSummary");
  summary.textContent = "";
  summary.append(
    renderMetricCard("Total SMS", data.total_rows, "All corpus rows"),
    renderMetricCard("Browsable (non-blind)", data.non_blind_total, "Inspectable in queue"),
    renderMetricCard("Blind-locked", data.blind_locked_total, "Protected + holdout"),
    renderMetricCard("Annotated", data.annotated_total, "Committed or in review"),
  );

  const bucketsRoot = el("segregationBuckets");
  bucketsRoot.textContent = "";
  const buckets = Array.isArray(data.buckets) ? data.buckets : [];
  const passed = buckets.filter((b) => b.decision === "pass");
  const excluded = buckets.filter((b) => b.decision === "exclude");

  if (passed.length > 0) {
    const group = document.createElement("div");
    const heading = document.createElement("div");
    heading.className = "bucket-group-title";
    heading.textContent = "Passed (eligible)";
    const list = document.createElement("div");
    list.className = "bucket-list";
    passed.forEach((b) => list.append(renderBucketRow(b)));
    group.append(heading, list);
    bucketsRoot.append(group);
  }

  if (excluded.length > 0) {
    const group = document.createElement("div");
    const heading = document.createElement("div");
    heading.className = "bucket-group-title";
    heading.textContent = "Excluded by category";
    const list = document.createElement("div");
    list.className = "bucket-list";
    excluded.forEach((b) => list.append(renderBucketRow(b)));
    group.append(heading, list);
    bucketsRoot.append(group);
  }

  const blindPools = data.blind_pools || {};
  const protectedCount = Number(blindPools.protected_test || 0);
  const holdoutCount = Number(blindPools.later_time_holdout || 0);
  el("blindProtectedCount").textContent = protectedCount.toLocaleString();
  el("blindHoldoutCount").textContent = holdoutCount.toLocaleString();
  el("reviewProtectedPoolButton").disabled = protectedCount === 0;
  el("reviewHoldoutPoolButton").disabled = holdoutCount === 0;

  renderPipelineHealth(data.pipeline_health);
}

function renderPipelineHealth(health) {
  const pfRoot = el("prefilterHealth");
  const anRoot = el("analyzerHealth");
  pfRoot.textContent = "";
  anRoot.textContent = "";

  if (!health) {
    el("pipelineHealthSummary").textContent = "No committed non-blind rows evaluated yet.";
    return;
  }

  const totalEval = Number(health.annotated_non_blind_total || 0);
  const postedTotal = Number(health.annotated_posted_total || 0);
  const noneTotal = Number(health.annotated_none_total || 0);
  const abstainTotal = Number(health.annotated_abstain_total || 0);
  el("pipelineHealthSummary").textContent = totalEval > 0
    ? `${totalEval.toLocaleString()} committed non-blind rows (${postedTotal} tx · ${noneTotal} non-tx · ${abstainTotal} abstain)`
    : "Computed on committed non-blind rows only (none committed yet).";

  const pfTitle = document.createElement("h3");
  pfTitle.textContent = "Prefilter health";
  const pfMetrics = document.createElement("div");
  pfMetrics.className = "health-metrics";

  const pf = health.prefilter || {};
  const falseExcl = Number(pf.false_exclusions || 0);
  const falseRow = document.createElement("div");
  falseRow.className = "health-row " + (falseExcl > 0 ? "health-danger" : "health-ok");
  const falseLeft = document.createElement("div");
  falseLeft.className = "health-row-label";
  const falseStrong = document.createElement("strong");
  falseStrong.textContent = "False exclusions";
  const falseSub = document.createElement("span");
  falseSub.className = "muted-text";
  falseSub.textContent = falseExcl > 0
    ? "Annotated transactions wrongly excluded by prefilter"
    : "Zero annotated transactions excluded";
  falseLeft.append(falseStrong, falseSub);
  const falseRight = document.createElement("div");
  falseRight.className = "health-row-right";
  const falseNum = document.createElement("span");
  falseNum.className = "health-num";
  falseNum.textContent = falseExcl.toLocaleString();
  const inspectBtn = document.createElement("button");
  inspectBtn.type = "button";
  inspectBtn.className = "secondary compact";
  inspectBtn.textContent = "Inspect";
  inspectBtn.disabled = falseExcl === 0;
  inspectBtn.addEventListener("click", () => run(() => openAnnotateWithFilter({
    prefilterValue: "false_exclusion",
    toastText: "Showing prefilter false exclusions.",
  })));
  falseRight.append(falseNum, inspectBtn);
  falseRow.append(falseLeft, falseRight);
  pfMetrics.append(falseRow);

  const avoidedRow = document.createElement("div");
  avoidedRow.className = "health-row";
  const avoidedLeft = document.createElement("div");
  avoidedLeft.className = "health-row-label";
  const avoidedStrong = document.createElement("strong");
  avoidedStrong.textContent = "Avoided SLM calls";
  const avoidedSub = document.createElement("span");
  avoidedSub.className = "muted-text";
  avoidedSub.textContent = "Annotated non-transactions excluded before inference";
  avoidedLeft.append(avoidedStrong, avoidedSub);
  const avoidedNum = document.createElement("span");
  avoidedNum.className = "health-num";
  avoidedNum.textContent = Number(pf.avoided_calls || 0).toLocaleString();
  avoidedRow.append(avoidedLeft, avoidedNum);
  pfMetrics.append(avoidedRow);

  const passedNonTxRow = document.createElement("div");
  passedNonTxRow.className = "health-row";
  const passedLeft = document.createElement("div");
  passedLeft.className = "health-row-label";
  const passedStrong = document.createElement("strong");
  passedStrong.textContent = "Non-transactions passing prefilter";
  const passedSub = document.createElement("span");
  passedSub.className = "muted-text";
  passedSub.textContent = `${Number(pf.passed_transactions || 0).toLocaleString()} transactions passed · candidates for new exclude rules`;
  passedLeft.append(passedStrong, passedSub);
  const passedNum = document.createElement("span");
  passedNum.className = "health-num";
  passedNum.textContent = Number(pf.passed_non_transactions || 0).toLocaleString();
  passedNonTxRow.append(passedLeft, passedNum);
  pfMetrics.append(passedNonTxRow);

  pfRoot.append(pfTitle, pfMetrics);

  const anTitle = document.createElement("h3");
  anTitle.textContent = "Analyzer suggestion accuracy";
  anRoot.append(anTitle);

  const an = health.analyzer || {};
  const evalPosted = Number(an.evaluated_posted_count || 0);
  if (evalPosted === 0) {
    const empty = document.createElement("p");
    empty.className = "muted-text";
    empty.textContent = "No committed non-blind transaction annotations yet. Submit a few transactions to measure deterministic suggestion accuracy.";
    anRoot.append(empty);
    return;
  }

  const bars = document.createElement("div");
  bars.className = "analyzer-bars";
  const fields = an.fields || {};
  [
    ["amount", "Amount"],
    ["direction", "Direction"],
    ["account", "Account"],
    ["counterparty", "Counterparty"],
  ].forEach(([key, label]) => {
    const stat = fields[key] || {exact_span_hits: 0, value_hits: 0, total: 0};
    const total = Number(stat.total || 0);
    const exact = Number(stat.exact_span_hits || 0);
    const val = Number(stat.value_hits || 0);
    const exactPct = total > 0 ? Math.round((exact / total) * 100) : 0;
    const valPct = total > 0 ? Math.round((val / total) * 100) : 0;

    const item = document.createElement("div");
    item.className = "analyzer-row";
    const top = document.createElement("div");
    top.className = "analyzer-row-top";
    const nameEl = document.createElement("strong");
    nameEl.textContent = label;
    const detailEl = document.createElement("span");
    detailEl.className = "muted-text";
    detailEl.textContent = total > 0
      ? `Exact span ${exactPct}% (${exact}/${total}) · Value match ${valPct}% (${val}/${total})`
      : "No labeled occurrences yet (0/0)";
    top.append(nameEl, detailEl);

    const track = document.createElement("div");
    track.className = "analyzer-track";
    const valBar = document.createElement("div");
    valBar.className = "analyzer-value-bar";
    valBar.style.width = `${valPct}%`;
    const exactBar = document.createElement("div");
    exactBar.className = "analyzer-exact-bar";
    exactBar.style.width = `${exactPct}%`;
    track.append(valBar, exactBar);

    item.append(top, track);
    bars.append(item);
  });
  anRoot.append(bars);
}

/* Filters & Queue */
function parsePrefilterControl() {
  const value = el("prefilterFilter").value;
  if (!value) return {};
  if (value === "false_exclusion") {
    return {prefilter_false_exclusion: "yes"};
  }
  const idx = value.indexOf(":");
  if (idx > 0) {
    return {
      prefilter_decision: value.slice(0, idx),
      prefilter_reason: value.slice(idx + 1),
    };
  }
  return {};
}

function resetAllFilters() {
  el("searchInput").value = "";
  el("prefilterFilter").value = "";
  Object.values(resumeControlIds).forEach((id) => { el(id).value = ""; });
  el("sortBy").value = "timestamp";
  el("sortDesc").checked = false;
  state.groupFilters = {
    normalized_template_group: null,
    sender_family_group: null,
    sender_template_group: null,
  };
  state.listHistory = [];
}

function hasActiveFilters() {
  const f = filters();
  return Boolean(
    f.search || f.prefilter_decision || f.prefilter_reason || f.prefilter_false_exclusion ||
    f.source_set || f.pool || f.operational_class || f.event_state ||
    f.financial_family || f.payment_rail || f.disposition || f.selector_action ||
    f.review_state || f.reviewer_state || f.disagreement || f.candidate_coverage ||
    f.imported_feedback || f.time_group || f.time_from || f.time_to ||
    f.normalized_template_group || f.sender_family_group || f.sender_template_group
  );
}

function filters() {
  return {
    source_set: el("sourceSetFilter").value,
    pool: el("poolFilter").value,
    operational_class: el("classFilter").value,
    event_state: el("eventStateFilter").value,
    financial_family: el("familyFilter").value,
    payment_rail: el("railFilter").value,
    disposition: el("dispositionFilter").value,
    selector_action: el("selectorActionFilter").value,
    review_state: el("reviewFilter").value,
    reviewer_state: el("reviewerStateFilter").value,
    disagreement: el("disagreementFilter").value,
    candidate_coverage: el("candidateCoverageFilter").value,
    imported_feedback: el("importedFeedbackFilter").value,
    time_group: el("timeGroupFilter").value,
    time_from: el("fromDate").value,
    time_to: el("toDate").value,
    ...parsePrefilterControl(),
    ...state.groupFilters,
    search: el("searchInput").value,
    sort: el("sortBy").value,
    descending: String(el("sortDesc").checked),
    limit: state.limit,
    offset: state.offset,
  };
}

async function openAnnotateWithFilter({prefilterValue = "", poolValue = "", toastText = ""} = {}) {
  await flushFocusedDraft();
  resetAllFilters();
  if (prefilterValue) el("prefilterFilter").value = prefilterValue;
  if (poolValue) el("poolFilter").value = poolValue;
  await switchTab("annotate");
  await showQueuePage(0);
  if (toastText) toast(toastText);
}

async function loadRows() {
  const result = await api(`/api/rows?${queryString(filters())}`);
  state.total = result.total;
  state.rowIds = result.rows.map((row) => row.source_id);
  updateFocusedPosition();
  el("rowCount").textContent = `${result.total.toLocaleString()} rows`;
  el("clearActiveFiltersBtn").hidden = !hasActiveFilters();
  el("pageLabel").textContent = `${Math.floor(state.offset / state.limit) + 1} / ${Math.max(1, Math.ceil(state.total / state.limit))}`;
  el("previousPage").disabled = state.offset === 0;
  el("nextPage").disabled = state.offset + state.limit >= state.total;

  const list = el("messageList");
  list.textContent = "";
  result.rows.forEach((row) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "message-card" + (row.source_id === state.selectedId ? " active" : "");

    const snippet = document.createElement("span");
    snippet.className = "snippet";
    snippet.textContent = row.body;

    const meta = document.createElement("span");
    meta.className = "meta";

    const poolSpan = document.createElement("span");
    poolSpan.textContent = row.pool;
    meta.append(poolSpan);

    const revBadge = document.createElement("span");
    revBadge.className = "badge";
    revBadge.textContent = row.review_state;
    meta.append(revBadge);

    const pfBadge = document.createElement("span");
    if (row.blind_locked) {
      pfBadge.className = "badge blind";
      pfBadge.textContent = "Blind";
    } else if (row.prefilter_decision) {
      pfBadge.className = "badge " + (row.prefilter_decision === "pass" ? "pass" : "exclude");
      pfBadge.textContent = row.prefilter_decision === "pass"
        ? "eligible"
        : (row.prefilter_reason || "excluded");
    } else if (row.disposition) {
      pfBadge.className = "badge";
      pfBadge.textContent = row.disposition;
    }
    if (pfBadge.textContent) meta.append(pfBadge);

    button.append(snippet, meta);
    button.addEventListener("click", () => run(() => selectRow(row.source_id)));
    list.append(button);
  });
}

async function saveResume() {
  const current = filters();
  const savedFilters = {};
  Object.keys(resumeControlIds).forEach((key) => { savedFilters[key] = current[key]; });
  Object.assign(savedFilters, state.groupFilters);
  await post("/api/resume", {
    reviewer_id: state.selectedReviewer,
    source_id: state.selectedId,
    offset: state.offset,
    filters: savedFilters,
    search: current.search,
    sort: current.sort,
    descending: current.descending === "true",
  });
}

async function resumeQueue() {
  state.listHistory = [];
  const saved = await api("/api/resume?" + queryString());
  if (saved) {
    Object.entries(resumeControlIds).forEach(([key, id]) => {
      el(id).value = saved.filters[key] || "";
    });
    if (saved.filters.source_set && el("sourceSetFilter").value !== saved.filters.source_set) {
      throw new Error("The saved message set is unavailable in this local workbench.");
    }
    state.groupFilters = {
      normalized_template_group: saved.filters.normalized_template_group || null,
      sender_family_group: saved.filters.sender_family_group || null,
      sender_template_group: saved.filters.sender_template_group || null,
    };
    el("prefilterFilter").value = "";
    el("searchInput").value = saved.search || "";
    el("sortBy").value = saved.sort || "timestamp";
    el("sortDesc").checked = Boolean(saved.descending);
    state.offset = saved.offset || 0;
  } else {
    resetAllFilters();
    el("reviewerStateFilter").value = "unfinished";
    state.offset = 0;
  }
  await loadRows();
  if (state.total && !state.rowIds.length) {
    state.offset = 0;
    await loadRows();
  }
  let target = saved && state.rowIds.includes(saved.source_id) ? saved.source_id : null;
  if (target) {
    const record = await api("/api/row?" + queryString({source_id: target}));
    const status = record.latest_annotation && record.latest_annotation.status;
    if (status === "submitted" || status === "adjudicated") {
      target = null;
      el("reviewerStateFilter").value = "unfinished";
      el("reviewFilter").value = "";
      state.offset = 0;
      await loadRows();
    }
  }
  if (!target) target = state.rowIds[0];
  if (target) {
    await selectRow(target);
  } else {
    clearSelectedDetail();
  }
}

function clearSelectedDetail() {
  state.selectedId = null;
  state.selectedRecord = null;
  el("detailContent").hidden = true;
  el("emptyDetail").hidden = false;
  el("groupNavigation").textContent = "";
  updateExportControls();
}

/* Export controls */
function exportIdentity(annotation, sourceId) {
  if (!annotation || !["submitted", "adjudicated"].includes(annotation.status) ||
      !annotation.canonical_label || !annotation.revision_hash) return null;
  return {
    source_id: sourceId,
    reviewer_id: annotation.reviewer_id || state.selectedReviewer,
    revision: annotation.revision,
    revision_hash: annotation.revision_hash,
  };
}

function sameExportRevision(first, second) {
  return first.source_id === second.source_id &&
    first.reviewer_id === second.reviewer_id &&
    first.revision === second.revision;
}

function updateExportControls() {
  el("exportButton").textContent = `Export selected (${state.exportSelections.length})`;
  const current = state.selectedRecord && exportIdentity(
    state.selectedRecord.latest_annotation, state.selectedId,
  );
  el("selectExportButton").disabled = !current;
  el("selectExportButton").textContent = current && state.exportSelections.some(
    (item) => sameExportRevision(item, current)
  ) ? "Remove this revision from export" : "Select this revision for export";
}

function toggleExportRevision(annotation, sourceId) {
  const selected = exportIdentity(annotation, sourceId);
  if (!selected) throw new Error("Only submitted or adjudicated revisions can be exported.");
  const index = state.exportSelections.findIndex((item) => sameExportRevision(item, selected));
  if (index >= 0) state.exportSelections.splice(index, 1);
  else state.exportSelections.push(selected);
  updateExportControls();
}

/* Row selection & Annotation Canvas */
async function selectRow(sourceId) {
  if (state.selectedId && state.selectedId !== sourceId) await flushFocusedDraft();
  const record = await api(`/api/row?${queryString({source_id: sourceId})}`);
  state.selectedId = sourceId;
  state.selectedRecord = record;
  state.selectedReviewer = reviewer();
  state.hasDisagreement = false;
  state.armedPickField = null;
  state.correctionRevision = record.latest_weak_correction ? record.latest_weak_correction.revision : 0;

  el("emptyDetail").hidden = true;
  el("detailContent").hidden = false;
  el("detailContent").closest(".detail").scrollTop = 0;

  el("detailSourceId").textContent = record.source_id;
  el("detailPoolBadge").textContent = record.pool;
  el("detailTimestamp").textContent = (record.source_metadata && record.source_metadata.timestamp) || "unknown time";
  el("senderText").textContent = record.source.sender;
  el("messageText").textContent = record.source.body;
  el("reviewBadge").textContent = record.review_state;
  el("revisionLabel").textContent = record.latest_annotation ? `Rev ${record.latest_annotation.revision}` : "New";

  const pfBadge = el("prefilterBadge");
  if (record.blind_locked) {
    pfBadge.className = "badge blind";
    pfBadge.textContent = "Blind-locked";
  } else if (record.prefilter) {
    pfBadge.className = "badge " + (record.prefilter.decision === "pass" ? "pass" : "exclude");
    pfBadge.textContent = record.prefilter.decision === "pass"
      ? `Passed: ${record.prefilter.reason}`
      : `Excluded: ${record.prefilter.reason}`;
  } else {
    pfBadge.className = "badge";
    pfBadge.textContent = "Prefilter unavailable";
  }

  el("blindBanner").hidden = !record.blind_locked;
  el("revealButton").hidden = !record.can_reveal;
  el("analysisPanel").hidden = record.blind_locked;
  el("validationFeedback").hidden = true;
  el("validationFeedback").textContent = "";

  populateFocused(record);
  updateExportControls();
  renderSuggestionChips(record);
  renderAnalysis(record);
  renderRevisionHistory(record);
  renderGroupNavigation(record);
  renderFocusedEvidence();
  updateSelectionHint();
  await loadDisagreements(record);
  await loadRows();
  updateFocusedPosition();
  await saveResume();
}

function populateFocused(record) {
  clearTimeout(focusedAutosaveTimer);
  state.focusedDirty = false;
  state.focusedSpans = {};
  state.activeFocusedField = null;

  const latest = record.latest_annotation;
  const payload = latest && latest.payload ? latest.payload : {};

  el("focusedEditor").hidden = false;

  const event = payload.event && typeof payload.event === "object" ? payload.event : {};
  focusFields.forEach((field) => {
    if (event[field]) state.focusedSpans[field] = event[field];
  });

  el("focusDecision").value = payload.decision || "";
  el("focusClass").value = payload.operational_class || "";
  el("focusState").value = payload.event_state || "";
  el("focusFamily").value = payload.financial_family || "";
  el("focusRail").value = payload.payment_rail || "";
  el("focusUncertain").checked = Boolean(payload.uncertain);
  el("focusNotes").value = payload.notes || "";
  el("focusAmount").value = event.amount_value || "";
  el("focusCurrency").value = event.currency || "";
  el("focusDirection").value = event.direction || "";
  el("focusAccount").value = event.account_reference || "";
  el("focusAccountId").value = event.existing_account_id || "";
  el("focusCounterparty").value = event.counterparty || "";

  syncDecisionButtons();
  syncDirectionButtons();
  el("focusEvent").hidden = el("focusDecision").value !== "posted";
  el("focusSaveState").textContent = latest ? `Loaded ${latest.status}` : "";
  el("focusCorrection").disabled = !latest || !["submitted", "adjudicated"].includes(latest.status);
  el("focusPreviewOutput").textContent = "";
  renderFocusedSpanSummary();
}

function syncDecisionButtons() {
  const current = el("focusDecision").value;
  document.querySelectorAll("[data-decision]").forEach((btn) => {
    const active = btn.dataset.decision === current;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
}

function syncDirectionButtons() {
  const current = el("focusDirection").value;
  document.querySelectorAll("[data-direction-choice]").forEach((btn) => {
    const active = btn.dataset.directionChoice === current;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
}

function setDecisionValue(decision) {
  const defaults = {
    posted: ["posted_candidate", "posted"],
    none: ["non_financial", "no_event"],
    abstain: ["ambiguous", "unknown"],
  };
  el("focusDecision").value = decision;
  const selected = defaults[decision];
  if (selected) {
    el("focusClass").value = selected[0];
    el("focusState").value = selected[1];
  }
  syncDecisionButtons();
  el("focusEvent").hidden = decision !== "posted";
  if (decision !== "posted") disarmPickField();
  clearValidationFeedback();
  scheduleFocusedDraft();
}

function updateFocusedPosition() {
  const node = el("focusedPosition");
  if (!node) return;
  const index = state.rowIds.indexOf(state.selectedId);
  if (index < 0) {
    node.textContent = state.total ? `${state.total.toLocaleString()} in queue` : "0 in queue";
    return;
  }
  const position = state.offset + index + 1;
  node.textContent = `${position.toLocaleString()} / ${state.total.toLocaleString()}`;
}

/* Span handling: supports both start_scalar/end_scalar AND start_char/end_char */
function scalarSpan(value) {
  const source = Array.from(state.selectedRecord.source.body);
  const start = Number.isInteger(value.start_scalar) ? value.start_scalar : value.start_char;
  const end = Number.isInteger(value.end_scalar) ? value.end_scalar : value.end_char;
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > source.length) {
    throw new Error("Select exact message text.");
  }
  return {start_scalar: start, end_scalar: end, text: source.slice(start, end).join("")};
}

function currentTextSelectionSpan() {
  const selection = window.getSelection();
  if (!selection || selection.rangeCount !== 1 || selection.isCollapsed) return null;
  const range = selection.getRangeAt(0);
  const root = el("messageText");
  if (!root.contains(range.commonAncestorContainer)) return null;
  const before = range.cloneRange();
  before.selectNodeContents(root);
  before.setEnd(range.startContainer, range.startOffset);
  const start = Array.from(before.toString()).length;
  const end = start + Array.from(range.toString()).length;
  if (end <= start) return null;
  return {start_scalar: start, end_scalar: end};
}

/* Smart auto-fill when user manually highlights text in #messageText */
function autoFillFromSpan(field, span) {
  const text = span.text;
  if (field === "amount_span") {
    const parsedAmount = extractAmountAndCurrency(text);
    if (parsedAmount.amountValue) el("focusAmount").value = parsedAmount.amountValue;
    if (parsedAmount.currency) {
      el("focusCurrency").value = parsedAmount.currency;
    } else if (!el("focusCurrency").value.trim()) {
      el("focusCurrency").value = "INR";
    }
    return;
  }
  if (field === "direction_span") {
    const dir = inferDirectionFromText(text);
    if (dir) {
      el("focusDirection").value = dir;
      syncDirectionButtons();
    }
    return;
  }
  if (field === "account_span") {
    const ref = inferAccountReference(text);
    if (ref) el("focusAccount").value = ref;
    return;
  }
  if (field === "counterparty_span") {
    el("focusCounterparty").value = text.trim().replace(/\s+/g, " ");
  }
}

function extractAmountAndCurrency(rawText) {
  const text = rawText.normalize("NFKC");
  let currency = "";
  const isoMatch = text.match(/\b(INR|USD|EUR|GBP|AED|SGD|AUD|CAD|JPY|CHF)\b/i);
  if (isoMatch) {
    currency = isoMatch[1].toUpperCase();
  } else {
    const lower = text.toLowerCase();
    if (/₹/.test(text) || /(?<![a-z])(?:rs\.?|inr|rupees?)(?![a-z])/.test(lower)) currency = "INR";
    else if (/€/.test(text)) currency = "EUR";
    else if (/£/.test(text)) currency = "GBP";
    else if (/\$/.test(text)) currency = "USD";
    else if (/¥/.test(text)) currency = "JPY";
  }

  const numMatches = text.match(/(?:\d{1,3}(?:,\d{2})+,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?/g);
  let amountValue = "";
  if (numMatches && numMatches.length === 1) {
    const cleaned = numMatches[0].replaceAll(",", "");
    if (/^(?:0|[1-9]\d*)(?:\.\d+)?$/.test(cleaned)) {
      amountValue = cleaned;
    } else if (/^\d+(?:\.\d+)?$/.test(cleaned)) {
      amountValue = String(Number(cleaned));
    }
  }
  return {amountValue, currency};
}

function inferDirectionFromText(rawText) {
  const normalized = rawText.normalize("NFKC").toLowerCase().trim().replace(/\s+/g, " ");
  const debitTerms = [
    "debit", "debited", "deducted", "withdrawn", "spent", "paid", "charged",
    "sent", "txn", "transaction", "payment", "transfer", "transferred",
    "purchase", "purchased", "autopaid", "without otp", "dr", "used",
  ];
  const creditTerms = [
    "credit", "credited", "deposited", "deposit", "received", "refunded",
    "refund", "reversed", "reversal", "cr", "cashback", "adjusted",
  ];
  const hasDebit = debitTerms.some((term) => new RegExp(`\\b${term.replace(" ", "\\s+")}\\b`).test(normalized));
  const hasCredit = creditTerms.some((term) => new RegExp(`\\b${term.replace(" ", "\\s+")}\\b`).test(normalized));
  if (hasDebit && !hasCredit) return "debit";
  if (hasCredit && !hasDebit) return "credit";
  return "";
}

function inferAccountReference(rawText) {
  const normalized = rawText.normalize("NFKC").trim();
  const vpa = normalized.toLowerCase().match(/[a-z0-9][a-z0-9._-]{1,}@[a-z0-9][a-z0-9.-]+/);
  if (vpa) return vpa[0];
  const masked = normalized.match(/(?:[xX*\u2022-]{2,}\s*)?\d{3,8}/g);
  if (masked && masked.length === 1) {
    const digits = masked[0].replace(/\D/g, "");
    if (digits.length >= 3 && digits.length <= 8) {
      return normalized;
    }
  }
  return normalized;
}

function setFocusedSpan(field, value, {autoFill = true} = {}) {
  if (el("focusedEditor").hidden) throw new Error("Start a v2 revision before assigning evidence.");
  if (el("focusDecision").value !== "posted") throw new Error("Choose Transaction before assigning field evidence.");
  if (!focusFields.includes(field)) throw new Error("Choose a supported field.");
  const span = scalarSpan(value);
  state.focusedSpans[field] = span;
  state.activeFocusedField = field;
  if (autoFill) autoFillFromSpan(field, span);
  disarmPickField();
  clearValidationFeedback();
  renderFocusedSpanSummary();
  renderFocusedEvidence();
  refreshSuggestionChipActiveStates();
  scheduleFocusedDraft();
}

function clearFocusedField(field) {
  delete state.focusedSpans[field];
  if (field === "counterparty_span") el("focusCounterparty").value = "";
  if (state.armedPickField === field) disarmPickField();
  renderFocusedSpanSummary();
  renderFocusedEvidence();
  refreshSuggestionChipActiveStates();
  scheduleFocusedDraft();
}

function armPickField(field) {
  if (el("focusedEditor").hidden) return;
  if (el("focusDecision").value !== "posted") {
    setDecisionValue("posted");
  }
  const existing = currentTextSelectionSpan();
  if (existing) {
    setFocusedSpan(field, existing, {autoFill: true});
    window.getSelection()?.removeAllRanges();
    return;
  }
  state.armedPickField = state.armedPickField === field ? null : field;
  updatePickButtons();
  updateSelectionHint();
}

function disarmPickField() {
  state.armedPickField = null;
  updatePickButtons();
  updateSelectionHint();
}

function updatePickButtons() {
  document.querySelectorAll("[data-pick-field]").forEach((btn) => {
    const isArmed = btn.dataset.pickField === state.armedPickField;
    btn.classList.toggle("pick-btn-armed", isArmed);
    btn.textContent = isArmed ? "Select in SMS…" : "Pick in SMS";
  });
  document.querySelectorAll("[data-field-row]").forEach((row) => {
    row.classList.toggle("armed", row.dataset.fieldRow === state.armedPickField);
  });
}

function updateSelectionHint() {
  const hint = el("selectionHint");
  if (!hint) return;
  if (state.armedPickField) {
    const name = state.armedPickField.replace("_span", "");
    hint.className = "selection-hint armed";
    hint.textContent = `Picking ${name}: highlight exact text in the SMS above (Esc to cancel).`;
  } else {
    hint.className = "selection-hint";
    hint.textContent = "Highlight text in the SMS and click Pick in SMS, or click a suggestion chip below.";
  }
}

/* Inline 1-click Suggestion Chips from record.live_suggestions */
function renderSuggestionChips(record) {
  const mapping = [
    ["amount_span", "amount"],
    ["direction_span", "direction"],
    ["account_span", "account"],
    ["counterparty_span", "counterparty"],
  ];
  const live = !record.blind_locked && record.live_suggestions ? record.live_suggestions : null;
  mapping.forEach(([spanField, key]) => {
    const container = el(`chips_${spanField}`);
    container.textContent = "";
    if (!live || !Array.isArray(live[key]) || live[key].length === 0) return;

    live[key].forEach((suggestion) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip-btn";
      chip.dataset.chipField = spanField;
      chip.dataset.startScalar = String(suggestion.start_scalar);
      chip.dataset.endScalar = String(suggestion.end_scalar);

      if (key === "amount") {
        chip.textContent = `${suggestion.text} → ${suggestion.amount_value} ${suggestion.currency}`;
      } else if (key === "direction") {
        chip.textContent = `${suggestion.text} → ${suggestion.direction}`;
      } else if (key === "account") {
        chip.textContent = suggestion.account_reference && suggestion.account_reference !== suggestion.text
          ? `${suggestion.text} → ${suggestion.account_reference}`
          : suggestion.text;
      } else {
        chip.textContent = suggestion.counterparty && suggestion.counterparty !== suggestion.text
          ? `${suggestion.text} → ${suggestion.counterparty}`
          : suggestion.text;
      }

      chip.addEventListener("click", () => run(() => applySuggestionChip(spanField, key, suggestion)));
      container.append(chip);
    });
  });
  refreshSuggestionChipActiveStates();
}

function applySuggestionChip(spanField, key, suggestion) {
  if (el("focusedEditor").hidden) throw new Error("Start a v2 revision before applying suggestions.");
  if (el("focusDecision").value !== "posted") setDecisionValue("posted");

  const span = scalarSpan({start_scalar: suggestion.start_scalar, end_scalar: suggestion.end_scalar});
  state.focusedSpans[spanField] = span;
  state.activeFocusedField = spanField;

  if (key === "amount") {
    el("focusAmount").value = suggestion.amount_value || "";
    el("focusCurrency").value = (suggestion.currency || "").toUpperCase();
  } else if (key === "direction") {
    el("focusDirection").value = suggestion.direction || "";
    syncDirectionButtons();
  } else if (key === "account") {
    el("focusAccount").value = suggestion.account_reference || span.text;
  } else if (key === "counterparty") {
    el("focusCounterparty").value = suggestion.counterparty || span.text;
  }

  disarmPickField();
  clearValidationFeedback();
  renderFocusedSpanSummary();
  renderFocusedEvidence();
  refreshSuggestionChipActiveStates();
  scheduleFocusedDraft();
}

function refreshSuggestionChipActiveStates() {
  document.querySelectorAll(".chip-btn").forEach((chip) => {
    const field = chip.dataset.chipField;
    const activeSpan = state.focusedSpans[field];
    const isMatch = Boolean(
      activeSpan &&
      String(activeSpan.start_scalar) === chip.dataset.startScalar &&
      String(activeSpan.end_scalar) === chip.dataset.endScalar
    );
    chip.classList.toggle("active", isMatch);
  });
}

function renderFocusedSpanSummary() {
  focusFields.forEach((field) => {
    const node = el(`span_${field}`);
    if (!node) return;
    const span = state.focusedSpans[field];
    if (span) {
      node.className = "span-pill";
      node.textContent = `"${span.text}" [${span.start_scalar}, ${span.end_scalar})`;
      node.title = `${span.text} [${span.start_scalar}, ${span.end_scalar})`;
    } else {
      node.className = "span-pill empty";
      node.textContent = "Unassigned";
      node.title = "";
    }
  });
  updatePickButtons();
}

function renderFocusedEvidence() {
  const record = state.selectedRecord;
  if (!record) return;
  const root = el("messageText");
  const chars = Array.from(record.source.body);
  root.textContent = "";
  const boundaries = new Set([0, chars.length]);
  focusFields.forEach((field) => {
    const span = state.focusedSpans[field];
    if (span) {
      boundaries.add(span.start_scalar);
      boundaries.add(span.end_scalar);
    }
  });
  const points = [...boundaries].sort((a, b) => a - b);
  for (let index = 0; index < points.length - 1; index += 1) {
    const start = points[index];
    const end = points[index + 1];
    const text = chars.slice(start, end).join("");
    const covering = focusFields.filter((field) => {
      const span = state.focusedSpans[field];
      return span && span.start_scalar <= start && span.end_scalar >= end;
    });
    if (covering.length === 0) {
      root.append(document.createTextNode(text));
    } else {
      const mark = document.createElement("mark");
      mark.className = "field-mark " + (covering.length === 1 ? covering[0] : "overlap");
      if (covering.includes(state.activeFocusedField)) mark.classList.add("active-field");
      mark.title = covering.map((field) => field.replace("_span", "")).join(", ");
      mark.textContent = text;
      root.append(mark);
    }
  }
}

/* Secondary Drawers rendering */
function section(title) {
  const node = document.createElement("div");
  node.className = "analysis-section";
  const h = document.createElement("h3");
  h.textContent = title;
  node.append(h);
  return node;
}

function renderAnalysis(record) {
  const root = el("analysisContent");
  root.textContent = "";
  if (!record.analysis) return;

  const reasons = section("Queue reasons");
  const reasonList = document.createElement("div");
  reasonList.className = "reason-list";
  (record.weak_facets && record.weak_facets.reason_codes || []).forEach((reason) => {
    const node = document.createElement("span");
    node.className = "reason";
    node.textContent = reason;
    reasonList.append(node);
  });
  reasons.append(reasonList);
  root.append(reasons);

  if (record.candidate_coverage) {
    const coverage = section("Candidate-oracle coverage");
    const counts = record.candidate_coverage.field_candidate_counts;
    const summary = document.createElement("p");
    summary.className = "muted-text";
    summary.textContent = `Amount ${counts.amount} · direction ${counts.direction} · account ${counts.account} · counterparty ${counts.counterparty} · complete core clauses ${record.candidate_coverage.complete_core_clause_count}`;
    coverage.append(summary);
    root.append(coverage);
  }

  const candidates = section("Raw analyzer candidates");
  record.analysis.candidates.forEach((candidate) => {
    const item = document.createElement("div");
    item.className = "candidate-item";
    const label = document.createElement("span");
    label.textContent = candidate.explicit_absence ? `${candidate.kind}: explicit absent` : `${candidate.kind}: ${candidate.evidence.text}`;
    const id = document.createElement("span");
    id.className = "candidate-id";
    id.textContent = candidate.candidate_id;
    item.append(label, id);
    if (candidate.evidence) {
      const use = document.createElement("button");
      use.type = "button";
      use.className = "secondary compact";
      use.textContent = "Use span";
      use.addEventListener("click", () => run(() => setFocusedSpan(`${candidate.kind}_span`, candidate.evidence)));
      item.append(use);
    }
    candidates.append(item);
  });
  root.append(candidates);

  const cues = section("Structural cues");
  record.analysis.cues.forEach((cue) => {
    const item = document.createElement("div");
    item.className = "cue-item";
    item.textContent = `${cue.kind} · ${cue.reason_code} · ${cue.evidence.text}`;
    cues.append(item);
  });
  root.append(cues);

  if (Array.isArray(record.native_suggestions) && record.native_suggestions.length > 0) {
    const suggestions = section("Imported native correction evidence");
    record.native_suggestions.forEach((suggestion) => {
      const item = document.createElement("div");
      item.className = "candidate-item";
      const label = document.createElement("span");
      label.textContent = `${suggestion.source_platform} · ${suggestion.field}: ${suggestion.evidence.text}`;
      const use = document.createElement("button");
      use.type = "button";
      use.className = "secondary compact";
      use.textContent = "Use native evidence";
      use.addEventListener("click", () => run(() => setFocusedSpan(`${suggestion.field}_span`, suggestion.evidence)));
      item.append(label, use);
      suggestions.append(item);
    });
    root.append(suggestions);
  }

  if (Array.isArray(record.native_traces) && record.native_traces.length > 0) {
    const traces = section("Imported native traces");
    record.native_traces.forEach((trace, index) => {
      const heading = document.createElement("p");
      heading.className = "muted-text";
      const coverage = trace.candidate_coverage;
      heading.textContent = `${index + 1}. ${trace.source_platform} · candidates ${coverage.deterministic_candidate_count} · selected ${coverage.selected_candidate_count} · misses ${coverage.candidate_miss_count}`;
      const pre = document.createElement("pre");
      pre.className = "preview";
      pre.textContent = trace.record_json;
      traces.append(heading, pre);
    });
    root.append(traces);
  }

  if (record.processing_trace) {
    const trace = section("Processing trace");
    const pre = document.createElement("pre");
    pre.className = "preview";
    pre.textContent = JSON.stringify(record.processing_trace, null, 2);
    trace.append(pre);
    root.append(trace);
  }
}

function renderRevisionHistory(record) {
  const root = el("revisionHistoryContent");
  root.textContent = "";
  const history = Array.isArray(record.annotation_history) ? record.annotation_history : [];
  if (history.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted-text";
    empty.textContent = "No revisions saved yet.";
    root.append(empty);
    return;
  }
  history.forEach((revision) => {
    const row = document.createElement("div");
    row.className = "history-row";
    const text = document.createElement("span");
    text.textContent = `Rev ${revision.revision} · ${revision.status} · ${revision.revision_hash || "draft"}`;
    row.append(text);
    if (exportIdentity(revision, record.source_id)) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "secondary compact";
      button.textContent = "Toggle export";
      button.addEventListener("click", () => run(() => toggleExportRevision(revision, record.source_id)));
      row.append(button);
    }
    root.append(row);
  });
}

function renderGroupNavigation(record) {
  const root = el("groupNavigation");
  root.textContent = "";
  if (!record || !record.grouping) return;
  const groups = [
    ["normalized_template_group", record.grouping.normalized_template_hash, "Show template family"],
    ["sender_family_group", record.grouping.sender_family_hash, "Show sender family"],
    ["sender_template_group", record.grouping.sender_template_group_hash, "Show sender-template group"],
  ];
  groups.forEach(([key, value, label]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary compact";
    button.textContent = label;
    button.addEventListener("click", () => run(async () => {
      state.listHistory.push({filters: filters(), selectedId: state.selectedId});
      state.groupFilters = {normalized_template_group: null, sender_family_group: null, sender_template_group: null};
      state.groupFilters[key] = value;
      await showQueuePage(0);
      toast(`${label} filter applied.`);
    }));
    root.append(button);
  });
  if (state.listHistory.length) {
    const back = document.createElement("button");
    back.type = "button";
    back.className = "secondary compact";
    back.textContent = "Back to previous list";
    back.addEventListener("click", () => run(async () => {
      const previous = state.listHistory.at(-1);
      Object.entries(resumeControlIds).forEach(([key, id]) => { el(id).value = previous.filters[key] || ""; });
      state.groupFilters = {
        normalized_template_group: previous.filters.normalized_template_group || null,
        sender_family_group: previous.filters.sender_family_group || null,
        sender_template_group: previous.filters.sender_template_group || null,
      };
      el("searchInput").value = previous.filters.search || "";
      el("sortBy").value = previous.filters.sort || "timestamp";
      el("sortDesc").checked = previous.filters.descending === "true";
      await showQueuePage(previous.filters.offset, previous.selectedId);
      state.listHistory.pop();
      renderGroupNavigation(state.selectedRecord);
    }));
    root.append(back);
  }
  const clear = document.createElement("button");
  clear.type = "button";
  clear.className = "secondary compact";
  clear.textContent = "Clear group filter";
  clear.addEventListener("click", () => run(async () => {
    state.listHistory = [];
    state.groupFilters = {normalized_template_group: null, sender_family_group: null, sender_template_group: null};
    await showQueuePage(0);
  }));
  root.append(clear);
}

async function loadDisagreements(record) {
  const root = el("disagreementContent");
  root.textContent = "";
  el("focusAdjudicate").disabled = true;
  if (record.blind_locked) {
    root.textContent = "Agreement details remain hidden during blind review.";
    return;
  }
  const value = await api(`/api/disagreements?${queryString({source_id: record.source_id})}`);
  state.hasDisagreement = value.has_disagreement;
  el("focusAdjudicate").disabled = !value.has_disagreement;
  if (value.review_count === 0) {
    root.textContent = "No submitted reviews yet.";
    return;
  }
  value.annotations.forEach((annotation) => {
    const item = document.createElement("p");
    item.className = "muted-text";
    const decision = annotation.canonical_label ? annotation.canonical_label.decision : "unavailable";
    item.textContent = `${annotation.reviewer_id} · ${decision} · rev ${annotation.revision} · ${annotation.revision_hash}`;
    root.append(item);
  });
}

/* Serialization, validation, draft & submit */
function currentRevision() {
  return state.selectedRecord && state.selectedRecord.latest_annotation
    ? state.selectedRecord.latest_annotation.revision
    : 0;
}

function focusedPayload() {
  const decision = el("focusDecision").value;
  const cpText = el("focusCounterparty").value.trim();
  const cpSpan = state.focusedSpans.counterparty_span || null;
  const event = decision === "posted" ? {
    amount_value: el("focusAmount").value.trim(),
    currency: el("focusCurrency").value.trim().toUpperCase(),
    amount_span: state.focusedSpans.amount_span || null,
    direction: el("focusDirection").value,
    direction_span: state.focusedSpans.direction_span || null,
    account_reference: el("focusAccount").value.trim(),
    account_span: state.focusedSpans.account_span || null,
    existing_account_id: el("focusAccountId").value.trim() || null,
    counterparty: cpText || null,
    counterparty_span: cpSpan,
  } : null;
  return {
    contract: "stillcent.canonical-label/2",
    decision,
    operational_class: el("focusClass").value,
    event_state: el("focusState").value,
    financial_family: el("focusFamily").value || null,
    payment_rail: el("focusRail").value || null,
    event,
    uncertain: el("focusUncertain").checked,
    notes: el("focusNotes").value,
  };
}

function validateBeforeSubmit(payload) {
  if (!payload.decision) return "Choose a decision first (Transaction, Not a transaction, or Abstain).";
  if (payload.decision !== "posted") return "";
  const ev = payload.event;
  const missing = [];
  if (!ev.amount_value) missing.push("Amount value");
  if (!ev.currency || ev.currency.length !== 3) missing.push("3-letter Currency");
  if (!ev.amount_span) missing.push("Amount span in SMS");
  if (!ev.direction) missing.push("Direction (debit/credit)");
  if (!ev.direction_span) missing.push("Direction span in SMS");
  if (!ev.account_reference) missing.push("Account reference");
  if (!ev.account_span) missing.push("Account span in SMS");
  if (missing.length > 0) return `Required for Transaction: ${missing.join(", ")}.`;
  if ((ev.counterparty !== null) !== (ev.counterparty_span !== null)) {
    return "Counterparty name and counterparty span must either both be set or both be cleared.";
  }
  return "";
}

function showValidationFeedback(message) {
  const box = el("validationFeedback");
  box.textContent = message;
  box.hidden = !message;
}

function clearValidationFeedback() {
  showValidationFeedback("");
}

function scheduleFocusedDraft() {
  if (!state.selectedId || el("focusedEditor").hidden) return;
  state.focusedDirty = true;
  el("focusSaveState").textContent = "Unsaved draft…";
  clearTimeout(focusedAutosaveTimer);
  focusedAutosaveTimer = setTimeout(() => run(saveFocusedDraft), 1000);
}

async function saveFocusedDraft() {
  clearTimeout(focusedAutosaveTimer);
  await focusedSaveInFlight;
  if (!state.focusedDirty || !state.selectedId || el("focusedEditor").hidden) return;
  const sourceId = state.selectedId;
  const payload = focusedPayload();
  const revision = currentRevision();
  state.focusedDirty = false;
  const save = post("/api/draft", {
    source_id: sourceId,
    reviewer_id: state.selectedReviewer,
    expected_revision: revision,
    payload,
  });
  focusedSaveInFlight = save;
  try {
    const result = await save;
    if (state.selectedId === sourceId) {
      state.selectedRecord.latest_annotation = {
        revision: result.revision,
        status: "draft",
        payload,
        canonical_label: null,
      };
      el("revisionLabel").textContent = `Rev ${result.revision}`;
      el("reviewBadge").textContent = "draft";
      el("focusSaveState").textContent = "Draft saved";
      state.segregationDirty = true;
    }
  } catch (error) {
    state.focusedDirty = true;
    throw error;
  } finally {
    focusedSaveInFlight = Promise.resolve();
  }
}

async function flushFocusedDraft() {
  clearTimeout(focusedAutosaveTimer);
  await focusedSaveInFlight;
  if (state.focusedDirty) await saveFocusedDraft();
}

async function submitFocused(adjudicated = false) {
  if (!state.selectedId || el("focusedEditor").hidden) throw new Error("Choose a v2 annotation first.");
  const payload = focusedPayload();
  const validationError = validateBeforeSubmit(payload);
  if (validationError) {
    showValidationFeedback(validationError);
    throw new Error(validationError);
  }
  clearValidationFeedback();
  clearTimeout(focusedAutosaveTimer);
  await focusedSaveInFlight;
  const path = adjudicated ? "/api/adjudicate" : "/api/submit";
  try {
    await post(path, {
      source_id: state.selectedId,
      reviewer_id: state.selectedReviewer,
      expected_revision: currentRevision(),
      payload,
    });
  } catch (error) {
    showValidationFeedback(error.message || "Validation failed.");
    throw error;
  }
  state.focusedDirty = false;
  state.segregationDirty = true;
  const sourceId = state.selectedId;
  await selectRow(sourceId);
  toast(adjudicated ? "Adjudication saved." : "Label submitted.");
}

async function navigateFocused(direction) {
  await flushFocusedDraft();
  const index = state.rowIds.indexOf(state.selectedId);
  let target = index + direction;
  if (index < 0) target = direction > 0 ? 0 : state.rowIds.length - 1;
  if (target >= 0 && target < state.rowIds.length) {
    await selectRow(state.rowIds[target]);
    return;
  }
  const nextOffset = state.offset + (direction > 0 ? state.limit : -state.limit);
  if (nextOffset < 0 || nextOffset >= state.total) {
    toast("End of the current queue.");
    return;
  }
  state.offset = nextOffset;
  await loadRows();
  await selectRow(state.rowIds[direction > 0 ? 0 : state.rowIds.length - 1]);
}

async function showQueuePage(offset, preferredId = null) {
  await flushFocusedDraft();
  state.offset = offset;
  await loadRows();
  if (state.rowIds[0]) {
    await selectRow(preferredId && state.rowIds.includes(preferredId) ? preferredId : state.rowIds[0]);
  } else {
    clearSelectedDetail();
    updateFocusedPosition();
  }
}

/* Event wiring */
el("tabSegregation").addEventListener("click", () => run(() => switchTab("segregation")));
el("tabAnnotate").addEventListener("click", () => run(() => switchTab("annotate")));
el("refreshSegregationButton").addEventListener("click", () => run(() => loadSegregation()));
el("continueAnnotatingButton").addEventListener("click", () => run(() => switchTab("annotate")));
el("reviewProtectedPoolButton").addEventListener("click", () => run(() => openAnnotateWithFilter({
  poolValue: "protected_test",
  toastText: "Showing protected_test blind pool.",
})));
el("reviewHoldoutPoolButton").addEventListener("click", () => run(() => openAnnotateWithFilter({
  poolValue: "later_time_holdout",
  toastText: "Showing later_time_holdout blind pool.",
})));

el("refreshButton").addEventListener("click", () => run(() => showQueuePage(0)));
el("resetFiltersButton").addEventListener("click", () => run(async () => {
  resetAllFilters();
  await showQueuePage(0);
  toast("Filters reset.");
}));
el("clearActiveFiltersBtn").addEventListener("click", () => run(async () => {
  resetAllFilters();
  await showQueuePage(0);
}));

el("sourceSetFilter").addEventListener("change", () => run(async () => {
  const selected = el("sourceSetFilter").value;
  Object.entries(resumeControlIds).forEach(([key, id]) => {
    if (key !== "source_set") el(id).value = "";
  });
  el("prefilterFilter").value = "";
  state.groupFilters = {
    normalized_template_group: null,
    sender_family_group: null,
    sender_template_group: null,
  };
  state.listHistory = [];
  el("searchInput").value = "";
  await showQueuePage(0);
  toast(selected ? "Message set selected. Narrow it with the other filters if needed." : "Showing all messages.");
}));

FILTER_CHANGE_IDS.forEach((id) => {
  el(id).addEventListener("change", () => run(() => showQueuePage(0)));
});

el("searchInput").addEventListener("input", () => {
  clearTimeout(searchDebounceTimer);
  searchDebounceTimer = setTimeout(() => run(() => showQueuePage(0)), 250);
});
el("searchInput").addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    clearTimeout(searchDebounceTimer);
    run(() => showQueuePage(0));
  }
});

el("previousPage").addEventListener("click", () => run(() => showQueuePage(Math.max(0, state.offset - state.limit))));
el("nextPage").addEventListener("click", () => run(() => showQueuePage(state.offset + state.limit)));

el("revealButton").addEventListener("click", () => run(async () => {
  await post("/api/reveal", {source_id: state.selectedId, reviewer_id: state.selectedReviewer});
  state.segregationDirty = true;
  await selectRow(state.selectedId);
  toast("Deterministic analysis revealed.");
}));

el("correctionButton").addEventListener("click", () => run(async () => {
  const facets = {
    operational_class: el("focusClass").value,
    event_state: el("focusState").value,
    financial_family: el("focusFamily").value || null,
    payment_rail: el("focusRail").value || null,
    reason: el("correctionReason").value,
  };
  const value = await post("/api/correction", {
    source_id: state.selectedId,
    reviewer_id: state.selectedReviewer,
    expected_revision: state.correctionRevision,
    facets,
  });
  state.correctionRevision = value.revision;
  toast("Weak segregation correction saved separately.");
}));

el("backupButton").addEventListener("click", () => run(async () => {
  const value = await post("/api/backup", {});
  el("toolsMenu").open = false;
  toast(`Backup created: ${value.backup}`);
}));

el("exportButton").addEventListener("click", () => run(async () => {
  if (!state.exportSelections.length) throw new Error("Select at least one submitted revision first.");
  if (!window.confirm(`Create a local encrypted export of these ${state.exportSelections.length} selected revisions?`)) return;
  const value = await post("/api/export", {
    explicit_consent: true,
    selected_revisions: state.exportSelections,
  });
  state.exportSelections = [];
  updateExportControls();
  el("toolsMenu").open = false;
  toast(`Encrypted export ${value.export_id} created with ${value.label_count} labels.`);
}));

el("selectExportButton").addEventListener("click", () => run(() => {
  toggleExportRevision(state.selectedRecord.latest_annotation, state.selectedId);
}));

document.querySelectorAll("[data-decision]").forEach((btn) => {
  btn.addEventListener("click", () => setDecisionValue(btn.dataset.decision));
});

el("focusDecision").addEventListener("change", () => {
  setDecisionValue(el("focusDecision").value);
});

document.querySelectorAll("[data-direction-choice]").forEach((btn) => {
  btn.addEventListener("click", () => {
    el("focusDirection").value = btn.dataset.directionChoice;
    syncDirectionButtons();
    clearValidationFeedback();
    scheduleFocusedDraft();
  });
});

document.querySelectorAll("[data-pick-field]").forEach((btn) => {
  btn.addEventListener("click", () => run(() => armPickField(btn.dataset.pickField)));
});

document.querySelectorAll("[data-clear-field]").forEach((btn) => {
  btn.addEventListener("click", () => run(() => clearFocusedField(btn.dataset.clearField)));
});

function handleMessageTextSelection() {
  if (!state.armedPickField) return;
  const span = currentTextSelectionSpan();
  if (!span) return;
  const field = state.armedPickField;
  run(() => {
    setFocusedSpan(field, span, {autoFill: true});
    window.getSelection()?.removeAllRanges();
  });
}

el("messageText").addEventListener("mouseup", handleMessageTextSelection);
el("messageText").addEventListener("keyup", handleMessageTextSelection);

el("focusedEditor").querySelectorAll("input, select, textarea").forEach((control) => {
  if (control.id !== "focusDecision") {
    control.addEventListener("input", () => {
      clearValidationFeedback();
      scheduleFocusedDraft();
    });
    control.addEventListener("change", () => {
      if (control.id === "focusDirection") syncDirectionButtons();
      clearValidationFeedback();
      scheduleFocusedDraft();
    });
  }
});

el("focusSaveDraft").addEventListener("click", () => run(async () => {
  if (!state.focusedDirty) scheduleFocusedDraft();
  await saveFocusedDraft();
}));

el("focusCorrection").addEventListener("click", () => run(async () => {
  const latest = state.selectedRecord && state.selectedRecord.latest_annotation;
  if (!latest || !["submitted", "adjudicated"].includes(latest.status)) {
    throw new Error("Choose a submitted label to correct.");
  }
  scheduleFocusedDraft();
  await saveFocusedDraft();
  el("focusCorrection").disabled = true;
  toast("New draft revision saved. The submitted revision remains in history.");
}));

el("focusSubmit").addEventListener("click", () => run(() => submitFocused(false)));
el("focusAdjudicate").addEventListener("click", () => run(() => submitFocused(true)));
el("focusPreview").addEventListener("click", () => run(async () => {
  const value = await api("/api/preview?" + queryString({source_id: state.selectedId}));
  el("focusPreviewOutput").textContent = JSON.stringify(value, null, 2);
}));
el("focusPrevious").addEventListener("click", () => run(() => navigateFocused(-1)));
el("focusSkip").addEventListener("click", () => run(() => navigateFocused(1)));
el("focusSubmitNext").addEventListener("click", () => run(async () => {
  await submitFocused(false);
  await navigateFocused(1);
}));

document.addEventListener("click", (event) => {
  const menu = el("toolsMenu");
  if (menu.open && !menu.contains(event.target)) {
    menu.open = false;
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    if (state.armedPickField) disarmPickField();
    if (el("toolsMenu").open) el("toolsMenu").open = false;
    return;
  }
  if (state.activeTab !== "annotate" || !state.selectedId || el("focusedEditor").hidden) return;
  if ((event.ctrlKey || event.metaKey) && !event.altKey &&
      (event.key === "Enter" || event.code === "Enter" || event.code === "NumpadEnter")) {
    event.preventDefault();
    run(async () => {
      await submitFocused(false);
      await navigateFocused(1);
    });
    return;
  }
  if (event.altKey && !event.ctrlKey && !event.metaKey) {
    const decisionByCode = {
      Digit1: "posted", Numpad1: "posted",
      Digit2: "none", Numpad2: "none",
      Digit3: "abstain", Numpad3: "abstain",
    };
    const decisionByKey = {"1": "posted", "2": "none", "3": "abstain"};
    const decision = decisionByCode[event.code] || decisionByKey[event.key];
    if (decision) {
      event.preventDefault();
      setDecisionValue(decision);
    }
  }
});

el("reviewerId").addEventListener("change", () => run(async () => {
  await flushFocusedDraft();
  state.selectedId = null;
  state.selectedRecord = null;
  state.selectedReviewer = null;
  state.segregationDirty = true;
  if (!hasReviewer()) {
    await loadSegregation();
    return;
  }
  await loadSegregation();
  await loadSourceSets();
  await resumeQueue();
}));

run(async () => {
  if (!hasReviewer()) {
    await loadSegregation();
    return;
  }
  await loadSegregation();
  await loadSourceSets();
  await resumeQueue();
});
