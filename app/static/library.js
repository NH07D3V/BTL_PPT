"use strict";

const STATIC_MODE = document.querySelector('meta[name="mlmath-mode"]')?.content === "static";
const staticCache = new Map();
const byId = id => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role="tab"]')];
const resultPane = byId("result-pane");
const solutionLayout = resultPane.parentElement;
const sourcePanel = byId("source");
const number = new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 5});
const scientific = new Intl.NumberFormat("vi-VN", {notation: "scientific", maximumFractionDigits: 2});
const groups = {lecture: "Đề mẫu bài giảng", self: "Bài tự đặt", experiment: "Thực nghiệm"};
const repository = "https://github.com/NH07D3V/BTL_PPT/blob/main/";
let chapters = [];
let simulations = [];
let simulationError = "";
let simChapterFilter = "all";
const simChapterOptions = [["all", "Tất cả"], ["1", "I"], ["2", "II"], ["3", "III"], ["4", "IV"], ["5", "V"], ["6", "VI"]];
let vaultData = {counts: null, items: []};
let vaultError = "";
const vaultState = {query: "", chapter: "all", kind: "all"};
const sourceCache = new Map();
const vaultKindLabels = {all: "Tất cả", algorithm: "Thuật toán", formula: "Công thức", theorem: "Định lý"};
const vaultChapterOptions = [
  ["all", "Tất cả"], ["1", "I"], ["2", "II"], ["3", "III"],
  ["4", "IV"], ["5", "V"], ["6", "VI"], ["C1", "C1"],
];
let lesson = null;
let simulation = null;
let routeVersion = 0;
let activeRun = null;
let simAnimFrame = null;
let simVisualInputs = null;
let simVisualId = null;
let updatingTimer = null;
let boatBounds = null;
let boatFrame = null;
let boatDrag = null;
let boatTimer = null;

function stopSimAnimation() {
  if (simAnimFrame !== null) {
    cancelAnimationFrame(simAnimFrame);
    simAnimFrame = null;
  }
}

function setStageState(state) {
  clearTimeout(updatingTimer);
  updatingTimer = null;
  const stage = resultPane.querySelector(".result-stage");
  const simMetrics = byId("sim-metrics");
  for (const el of [stage, simMetrics]) {
    if (!el) continue;
    el.classList.toggle("is-pending", state === "pending");
    el.classList.toggle("is-updating", state === "updating");
  }
}

function hasRenderedOutput() {
  const results = byId("run-results");
  const drag = byId("drag-plot");
  const metrics = byId("sim-metrics");
  return Boolean(
    results?.childElementCount ||
    (drag && !drag.hidden && drag.childElementCount) ||
    (metrics && !metrics.hidden && metrics.childElementCount)
  );
}

function solveSync(runner, inputs) {
  if (window.StaticSolvers && window.StaticSolvers[runner]) {
    return {...window.StaticSolvers[runner](inputs), inputs};
  }
  if (runner === "boat_simulation") {
    return {...solveBoatStatic(inputs.x, inputs.y, false), inputs};
  }
  return null;
}

function make(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Không đọc được dữ liệu.");
  return data;
}

function routeForChapter(id) {
  return "#chapter/" + id;
}

function routeForLesson(id) {
  return "#lesson/" + id;
}

function lessonEndpoint(id) {
  const path = id.split("/").map(encodeURIComponent).join("/");
  return STATIC_MODE ? "./api/lessons/" + path + ".json" : "/api/lessons/" + path;
}

function activeExercise() {
  return simulation || lesson;
}

function simulationRoute(id) {
  return "#simulation/" + id;
}

function simulationEndpoint(id) {
  const slug = encodeURIComponent(id);
  return STATIC_MODE ? "./api/simulations/" + slug + ".json" : "/api/simulations/" + slug;
}

async function cachedStaticJson(path) {
  if (!staticCache.has(path)) {
    staticCache.set(path, request(path).catch(error => {
      staticCache.delete(path);
      throw error;
    }));
  }
  return staticCache.get(path);
}

function markArea(area, hasSidebar = false) {
  const active = typeof area === "boolean" ? (area ? "simulation" : "library") : area;
  const showChapterSidebar = active === "library";
  const showSimSidebar = active === "simulation" && hasSidebar;
  document.body.classList.toggle("simulating", !showChapterSidebar && !showSimSidebar);
  document.body.classList.toggle("sim-detail-mode", showSimSidebar);
  const chSide = byId("chapter-sidebar");
  const simSide = byId("sim-sidebar");
  if (chSide) chSide.hidden = !showChapterSidebar;
  if (simSide) simSide.hidden = !showSimSidebar;
  const navMap = {library: "library-nav", simulation: "simulation-nav", vault: "vault-nav"};
  for (const [key, id] of Object.entries(navMap)) {
    const el = byId(id);
    if (!el) continue;
    if (key === active) el.setAttribute("aria-current", "page");
    else el.removeAttribute("aria-current");
  }
}

function roman(value) {
  const numerals = [[10, "X"], [9, "IX"], [5, "V"], [4, "IV"], [1, "I"]];
  let rest = Number(value);
  let text = "";
  for (const [size, glyph] of numerals) {
    while (rest >= size) { text += glyph; rest -= size; }
  }
  return text || String(value);
}

function renderChapters(active) {
  byId("chapters").replaceChildren(...chapters.map(chapter => {
    const entry = make("li");
    const link = make("a");
    link.href = routeForChapter(chapter.id);
    if (chapter.id === active) link.setAttribute("aria-current", "page");
    link.append(make("span", roman(chapter.number), "chapter-index"), make("span", chapter.title, "chapter-name"));
    entry.append(link);
    return entry;
  }));
}

function renderChapterMeta(chapter) {
  const parts = [chapter.lessons.length + " bài"];
  const short = {lecture: "đề mẫu", self: "tự đặt", experiment: "thực nghiệm"};
  for (const kind of Object.keys(groups)) {
    const count = chapter.lessons.filter(entry => entry.kind === kind).length;
    if (count) parts.push(count + " " + short[kind]);
  }
  byId("chapter-meta").textContent = parts.join(" · ");
}

function renderCatalog(chapter) {
  clearRun();
  lesson = null;
  simulation = null;
  markArea("library");
  setPresentation(false);
  byId("simulation-catalog").hidden = true;
  byId("simulation-detail").hidden = true;
  byId("vault").hidden = true;
  byId("catalog").hidden = false;
  byId("lesson").hidden = true;
  byId("presentation").hidden = true;
  byId("chapter-context").textContent = "Chương " + roman(chapter.number);
  byId("chapter-title").textContent = chapter.title;
  byId("chapter-summary").textContent = chapter.summary;
  renderChapterMeta(chapter);
  const list = byId("lesson-list");
  list.replaceChildren();
  let counter = 0;
  for (const [kind, heading] of Object.entries(groups)) {
    const entries = chapter.lessons.filter(entry => entry.kind === kind);
    if (entries.length === 0) continue;
    const group = make("section", undefined, "group kind-" + kind);
    const header = make("header", undefined, "group-head");
    header.append(make("h2", heading), make("span", entries.length + " bài", "group-count"));
    const items = make("ol", undefined, "toc");
    for (const entry of entries) {
      counter += 1;
      const item = make("li");
      const link = make("a", undefined, "entry");
      link.href = routeForLesson(entry.id);
      const text = make("span", undefined, "entry-text");
      text.append(make("strong", entry.title), make("small", entry.summary));
      link.append(make("span", chapter.number + "." + counter, "entry-number"), text);
      item.append(link);
      items.append(item);
    }
    group.append(header, items);
    list.append(group);
  }
  if (!list.childElementCount) list.append(make("p", "Chương này chưa có bài."));
  renderChapters(chapter.id);
}

function groupSimulationsByChapter(entries) {
  const map = new Map();
  for (const entry of entries) {
    const chNum = Number(entry.chapter);
    if (!map.has(chNum)) map.set(chNum, []);
    map.get(chNum).push(entry);
  }
  return [...map.entries()].sort((a, b) => a[0] - b[0]);
}

function renderSimulationSidebar(activeId) {
  const container = byId("sim-nav-groups");
  if (!container) return;
  const grouped = groupSimulationsByChapter(simulations);
  container.replaceChildren(...grouped.map(([chNum, items]) => {
    const chMeta = chapters.find(c => Number(c.number) === chNum);
    const section = make("div", undefined, "sim-nav-group");
    section.append(make("div", "Chương " + roman(chNum) + (chMeta ? " · " + chMeta.title : ""), "sim-nav-heading"));
    const list = make("ol", undefined, "sim-nav-list");
    for (const item of items) {
      const li = make("li");
      const link = make("a", undefined, "sim-nav-link");
      link.href = simulationRoute(item.id);
      if (item.id === activeId) link.setAttribute("aria-current", "page");
      link.append(
        make("span", String(item.order).padStart(2, "0"), "chapter-index"),
        make("span", item.title, "chapter-name"));
      li.append(link);
      list.append(li);
    }
    section.append(list);
    return section;
  }));
}

function renderSimulationCards() {
  const visible = simChapterFilter === "all"
    ? simulations
    : simulations.filter(entry => String(entry.chapter) === simChapterFilter);
  const grouped = groupSimulationsByChapter(visible);
  byId("simulation-list").replaceChildren(...grouped.map(([chNum, items]) => {
    const chMeta = chapters.find(c => Number(c.number) === chNum);
    const block = make("section", undefined, "sim-chapter-section");
    const head = make("header", undefined, "sim-chapter-head");
    const titleWrap = make("div", undefined, "sim-chapter-title-wrap");
    titleWrap.append(
      make("span", "Chương " + roman(chNum), "figure-number"),
      make("h2", chMeta ? chMeta.title : ("Chương " + roman(chNum)), "sim-chapter-name"));
    const right = make("div", undefined, "sim-chapter-right");
    right.append(make("span", items.length + " mô phỏng", "group-count"));
    if (chMeta) {
      const chLink = make("a", "Xem bài học →", "sim-chapter-link");
      chLink.href = routeForChapter(chMeta.id);
      right.append(chLink);
    }
    head.append(titleWrap, right);

    const grid = make("div", undefined, "simulation-list");
    grid.append(...items.map((entry, index) => {
      const link = make("a", undefined, "simulation-card");
      link.href = simulationRoute(entry.id);
      const meta = make("span", undefined, "figure-meta");
      const num = String(entry.order || (index + 1)).padStart(2, "0");
      meta.append(
        make("span", num + " · Sửa số trực tiếp", "figure-number"),
        make("span", "↗", "figure-arrow"));
      const text = make("span", undefined, "figure-text");
      text.append(make("strong", entry.title), make("span", entry.summary, "subtitle"));
      link.append(meta, text);
      return link;
    }));
    block.append(head, grid);
    return block;
  }));
}

function renderSimulationCatalog() {
  clearRun();
  lesson = null;
  simulation = null;
  markArea("simulation");
  setPresentation(false);
  byId("catalog").hidden = true;
  byId("lesson").hidden = true;
  byId("presentation").hidden = true;
  byId("simulation-detail").hidden = true;
  byId("vault").hidden = true;
  byId("simulation-catalog").hidden = false;
  byId("simulation-status").textContent = simulationError;
  byId("simulation-meta").textContent = simulations.length
    ? simulations.length + " mô phỏng tương tác · phủ đủ 6 chương · sửa số trực tiếp"
    : "";
  const filterWrap = byId("simulation-filters");
  if (filterWrap) {
    filterWrap.replaceChildren(...simChapterOptions.map(([key, label]) => {
      const btn = make("button", label, "vault-pill");
      btn.type = "button";
      btn.setAttribute("aria-pressed", String(simChapterFilter === key));
      btn.addEventListener("click", () => {
        simChapterFilter = key;
        renderSimulationCatalog();
      });
      return btn;
    }));
  }
  renderSimulationCards();
  byId("simulation-heading").focus();
}

function normalizeText(value) {
  return String(value || "")
    .toLowerCase()
    .replace(/đ/g, "d")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
}

function renderVaultFilters() {
  const chContainer = byId("vault-chapters");
  chContainer.replaceChildren(...vaultChapterOptions.map(([key, label]) => {
    const btn = make("button", label, "vault-pill");
    btn.type = "button";
    btn.setAttribute("aria-pressed", String(vaultState.chapter === key));
    btn.addEventListener("click", () => {
      vaultState.chapter = key;
      renderVaultFilters();
      renderVaultItems();
    });
    return btn;
  }));
  const kindContainer = byId("vault-kinds");
  kindContainer.replaceChildren(...Object.entries(vaultKindLabels).map(([key, label]) => {
    const btn = make("button", label, "vault-pill");
    btn.type = "button";
    btn.setAttribute("aria-pressed", String(vaultState.kind === key));
    btn.addEventListener("click", () => {
      vaultState.kind = key;
      renderVaultFilters();
      renderVaultItems();
    });
    return btn;
  }));
}

async function toggleVaultSource(button, drawer, ref, card) {
  const key = ref.file + "::" + ref.symbol;
  const isSameOpen = !drawer.hidden && drawer.dataset.activeKey === key;
  for (const peer of card.querySelectorAll(".vault-symbol-btn")) {
    peer.setAttribute("aria-expanded", "false");
  }
  if (isSameOpen) {
    drawer.hidden = true;
    drawer.dataset.activeKey = "";
    return;
  }
  button.setAttribute("aria-expanded", "true");
  drawer.hidden = false;
  drawer.dataset.activeKey = key;
  drawer.replaceChildren(make("p", "Đang tải mã nguồn " + ref.symbol + "…", "vault-drawer-meta"));
  try {
    let snippet = sourceCache.get(key);
    if (!snippet) {
      if (STATIC_MODE) {
        const allSources = await cachedStaticJson("./api/sources.json");
        snippet = allSources[key];
        if (!snippet) throw new Error("Không tìm thấy mã nguồn " + ref.symbol + ".");
      } else {
        const url = "/api/source?file=" + encodeURIComponent(ref.file) + "&symbol=" + encodeURIComponent(ref.symbol);
        snippet = await request(url);
      }
      sourceCache.set(key, snippet);
    }
    if (drawer.dataset.activeKey !== key) return;
    const head = make("div", undefined, "vault-drawer-head");
    const meta = make("span", snippet.file + " · dòng " + snippet.line + " · " + snippet.symbol, "vault-drawer-meta");
    const actions = make("div", undefined, "vault-drawer-actions");
    const gh = make("a", "GitHub ↗");
    gh.href = repository + snippet.file.split("/").map(encodeURIComponent).join("/") + "#L" + snippet.line;
    gh.target = "_blank";
    gh.rel = "noopener noreferrer";
    const closeBtn = make("button", "Đóng", "vault-drawer-close");
    closeBtn.type = "button";
    closeBtn.addEventListener("click", () => {
      drawer.hidden = true;
      drawer.dataset.activeKey = "";
      button.setAttribute("aria-expanded", "false");
    });
    actions.append(gh, closeBtn);
    head.append(meta, actions);
    const pre = make("pre");
    pre.tabIndex = 0;
    pre.append(make("code", snippet.code));
    drawer.replaceChildren(head, pre);
  } catch (error) {
    if (drawer.dataset.activeKey !== key) return;
    drawer.replaceChildren(make("p", error.message, "vault-drawer-meta error"));
  }
}

function renderVaultItems() {
  const grid = byId("vault-grid");
  const status = byId("vault-status");
  if (vaultError) {
    status.textContent = vaultError;
    grid.replaceChildren();
    return;
  }
  const needle = normalizeText(vaultState.query).trim();
  const filtered = vaultData.items.filter(item => {
    if (vaultState.chapter !== "all" && item.chapter !== vaultState.chapter) return false;
    if (vaultState.kind !== "all" && item.kind !== vaultState.kind) return false;
    if (!needle) return true;
    const haystack = normalizeText([
      item.title, item.summary, item.notes, item.complexity, item.chapter_label,
      ...(item.formulas || []), ...(item.tags || []),
      ...(item.symbols || []).map(s => s.symbol + " " + s.label + " " + s.file),
    ].join(" "));
    return needle.split(/\s+/).every(part => haystack.includes(part));
  });
  status.textContent = filtered.length === vaultData.items.length
    ? ""
    : "Đang hiển thị " + filtered.length + " / " + vaultData.items.length + " mục phù hợp.";
  if (!filtered.length) {
    const empty = make("p", "Không tìm thấy thuật toán hoặc công thức khớp bộ lọc hiện tại.", "vault-empty");
    grid.replaceChildren(empty);
    return;
  }
  grid.replaceChildren(...filtered.map(item => {
    const card = make("article", undefined, "vault-card");
    const top = make("div", undefined, "vault-card-top");
    top.append(
      make("span", item.chapter_label + " · " + (vaultKindLabels[item.kind] || item.kind), "figure-number"),
      make("span", item.complexity, "vault-complexity"));
    const title = make("h2", item.title, "vault-title");
    const summary = make("p", item.summary, "vault-summary");
    const formulaBox = make("div", undefined, "math-display vault-formulas");
    formulaBox.append(...(item.formulas || []).map(line => make("div", line, "math")));
    const note = make("p", item.notes, "vault-note");
    const drawer = make("div", undefined, "vault-code-drawer");
    drawer.hidden = true;
    const symbolsRow = make("div", undefined, "vault-symbols");
    for (const ref of item.symbols || []) {
      const btn = make("button", ref.label || ref.symbol, "vault-symbol-btn");
      btn.type = "button";
      btn.setAttribute("aria-expanded", "false");
      btn.title = "Xem mã nguồn " + ref.file + " · " + ref.symbol;
      btn.addEventListener("click", () => toggleVaultSource(btn, drawer, ref, card));
      symbolsRow.append(btn);
    }
    const actions = make("div", undefined, "vault-actions");
    if (item.lesson) {
      const link = make("a", "Mở bài học →", "vault-link");
      link.href = routeForLesson(item.lesson);
      actions.append(link);
    }
    if (item.simulation) {
      const simLink = make("a", "Mở mô phỏng ↗", "vault-link vault-link-sim");
      simLink.href = simulationRoute(item.simulation);
      actions.append(simLink);
    }
    card.append(top, title, summary, formulaBox, note, symbolsRow, drawer, actions);
    return card;
  }));
}

function renderVault(initialChapter) {
  clearRun();
  lesson = null;
  simulation = null;
  markArea("vault");
  setPresentation(false);
  byId("catalog").hidden = true;
  byId("lesson").hidden = true;
  byId("presentation").hidden = true;
  byId("simulation-catalog").hidden = true;
  byId("simulation-detail").hidden = true;
  byId("vault").hidden = false;
  if (initialChapter && vaultChapterOptions.some(([key]) => key === initialChapter)) {
    vaultState.chapter = initialChapter;
  }
  const counts = vaultData.counts;
  byId("vault-meta").textContent = counts
    ? counts.total + " mục · " + counts.algorithm + " thuật toán · " + counts.formula + " công thức · " + counts.theorem + " định lý"
    : "";
  byId("vault-search").value = vaultState.query;
  renderVaultFilters();
  renderVaultItems();
  byId("vault-heading").focus();
}

function sourceButton(label, sourceId) {
  const link = make("button", label, "source-jump");
  link.type = "button";
  link.addEventListener("click", () => {
    byId("source-selector").value = sourceId;
    showSource();
    if (simulation) {
      byId("simulation-source").open = true;
      byId("simulation-source-summary").focus();
    } else {
      showTab(tabs[2], true);
    }
  });
  return link;
}

// Chỉ dựng các thẻ do app định nghĩa, nội dung Markdown luôn là văn bản.
function appendInline(target, text) {
  const tokens = /\[([^\]]+)\]\(source:([\w-]+)\)|\*\*([^*]+)\*\*|`([^`]+)`|\$([^$]+)\$/g;
  let offset = 0;
  for (const match of text.matchAll(tokens)) {
    target.append(document.createTextNode(text.slice(offset, match.index)));
    const [token, label, sourceId, strong, code, formula] = match;
    if (sourceId && activeExercise().sources.some(source => source.id === sourceId)) {
      target.append(sourceButton(label, sourceId));
    } else if (strong) {
      target.append(make("strong", strong));
    } else if (code) {
      target.append(make("code", code));
    } else if (formula) {
      target.append(make("span", formula, "math"));
    } else {
      target.append(document.createTextNode(token));
    }
    offset = match.index + token.length;
  }
  target.append(document.createTextNode(text.slice(offset)));
  return target;
}

function renderMarkdown(target, text) {
  target.replaceChildren();
  for (const block of text.trim().split(/\r?\n\s*\r?\n/)) {
    const lines = block.split(/\r?\n/);
    while (lines.length && /^#{1,6}\s+/.test(lines[0])) {
      target.append(appendInline(make("h2"), lines.shift().replace(/^#{1,6}\s+/, "")));
    }
    if (!lines.length) continue;
    if (lines[0] === "$$" && lines.at(-1) === "$$") {
      const formula = make("div", undefined, "math-display");
      formula.append(...lines.slice(1, -1).map(row => make("div", row, "math")));
      target.append(formula);
    } else if (lines.every(line => /^[-*]\s+/.test(line))) {
      const list = make("ul");
      list.append(...lines.map(line => appendInline(make("li"), line.replace(/^[-*]\s+/, ""))));
      target.append(list);
    } else if (lines.every(line => /^\d+\.\s+/.test(line))) {
      const list = make("ol");
      list.append(...lines.map(line => appendInline(make("li"), line.replace(/^\d+\.\s+/, ""))));
      target.append(list);
    } else {
      target.append(appendInline(make("p"), lines.join(" ")));
    }
  }
}

function showTab(active, focus = false) {
  for (const tab of tabs) {
    const selected = tab === active;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    byId(tab.getAttribute("aria-controls")).hidden = !selected;
  }
  if (focus) active.focus();
}

function showSource() {
  const source = activeExercise()?.sources.find(item => item.id === byId("source-selector").value);
  if (!source) return;
  byId("source-path").textContent = source.file + " · dòng " + source.line + " · " + source.symbol;
  byId("source-code").textContent = source.code;
  byId("source-link").hidden = false;
  byId("source-link").href = repository + source.file.split("/").map(encodeURIComponent).join("/") + "#L" + source.line;
}

function renderSources(sources, selected) {
  byId("source-selector").replaceChildren(...sources.map(source => {
    const option = make("option", source.label);
    option.value = source.id;
    return option;
  }));
  if (selected) byId("source-selector").value = selected;
  showSource();
}

function renderInputs(fields) {
  byId("run-inputs").replaceChildren();
  byId("sample-inputs").replaceChildren();
  for (const field of fields) {
    if (field.type === "count-batch") {
      byId("run-inputs").append(renderBatchInput(field));
      continue;
    }
    const label = make("label");
    const caption = make("span", field.label);
    label.append(caption);
    const control = make(field.type === "select" ? "select" : "input");
    control.name = field.id;
    if (field.type === "select") {
      for (const entry of field.options) {
        const option = make("option", entry.label);
        option.value = entry.value;
        control.append(option);
      }
    } else {
      control.type = field.type === "log-range" ? "range" : "number";
      control.required = true;
      control.min = field.min;
      control.max = field.max;
      control.step = field.type === "number" ? "any" : "1";
    }
    control.value = field.default;
    if (field.type === "log-range") {
      const readout = make("span", "", "range-readout");
      readout.setAttribute("aria-hidden", "true");
      caption.append(readout);
      control.addEventListener("input", () => updateRange(control, readout));
      updateRange(control, readout);
    }
    label.append(control);
    byId("run-inputs").append(label);
    const group = make("div");
    const value = field.type === "select" ? control.selectedOptions[0].textContent
      : field.type === "log-range" ? powerLabel(field.default) : format(field.default);
    group.append(make("dt", field.label + " mẫu"), make("dd", value));
    byId("sample-inputs").append(group);
  }
  for (const id of ["sample-inputs", "run-inputs", "reset-inputs"]) byId(id).hidden = !fields.length;
}

function renderBatchInput(field) {
  const group = make("div", undefined, "batch-controls");
  const control = make("input");
  control.type = "hidden";
  control.name = field.id;
  control.value = field.default;
  control.dataset.max = field.max;
  const actions = [
    ["Sinh thêm mẫu", count => Math.min(field.max, count + field.batch)],
    ["Chạy đủ " + format(field.max), () => field.max],
  ];
  group.append(control);
  actions.forEach(([label, next], index) => {
    const button = make("button", label, index === 0 ? "button primary" : "button");
    button.type = "button";
    button.addEventListener("click", () => {
      control.value = next(Number(control.value));
      updateBatch(control);
      runExercise();
    });
    group.append(button);
  });
  return group;
}

function updateBatch(control) {
  const isFull = Number(control.value) >= Number(control.dataset.max);
  for (const button of control.parentElement.querySelectorAll("button")) button.disabled = isFull;
}

function powerLabel(exponent) {
  const raised = {"-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹"};
  return "10" + [...String(exponent)].map(digit => raised[digit]).join("");
}

function updateRange(control, readout) {
  const exponent = control.valueAsNumber;
  readout.textContent = powerLabel(exponent);
  control.setAttribute("aria-valuetext", "10 mũ " + exponent);
}

function clearRun() {
  stopSimAnimation();
  setStageState("idle");
  activeRun?.abort();
  activeRun = null;
  simVisualInputs = null;
  simVisualId = null;
  byId("run-results").replaceChildren();
  const simMetrics = byId("sim-metrics");
  if (simMetrics) {
    simMetrics.replaceChildren();
    simMetrics.hidden = true;
  }
  byId("run-status").textContent = "";
  byId("run-status").classList.remove("error", "pending-hint");
  byId("run").disabled = false;
  byId("run").hidden = Boolean(simulation);
}

function renderLesson(data, chapter) {
  lesson = data;
  markArea("library");
  byId("catalog").hidden = true;
  byId("lesson").hidden = false;
  byId("presentation").hidden = false;
  byId("back-link").href = routeForChapter(chapter.id);
  byId("lesson-title").textContent = data.title;
  byId("lesson-context").textContent = "Chương " + roman(chapter.number) + " · " + groups[data.kind];
  renderMarkdown(byId("problem-content"), data.problem);
  solutionLayout.append(resultPane);
  renderMarkdown(byId("solution-content"), data.solution);
  byId("run-heading").textContent = "Chạy thuật toán";
  byId("lesson").append(sourcePanel);
  sourcePanel.setAttribute("role", "tabpanel");
  sourcePanel.setAttribute("aria-labelledby", "source-tab");
  renderInputs(data.inputs);
  updateRunLabel();
  clearRun();
  renderSources(data.sources);
  showTab(tabs[0], true);
  renderChapters(chapter.id);
}

function renderSimulation(data) {
  simulation = data;
  markArea("simulation", true);
  renderSimulationSidebar(data.id);
  byId("simulation-catalog").hidden = true;
  byId("simulation-detail").hidden = false;
  byId("presentation").hidden = false;
  byId("simulation-context").textContent = "Chương " + roman(data.chapter) + " · Mô phỏng";
  byId("simulation-title").textContent = data.title;
  byId("simulation-question").textContent = data.question;
  byId("simulation-observation").textContent = data.observation;
  const related = byId("simulation-related");
  const relatedLesson = chapters.flatMap(chapter => chapter.lessons).find(item => item.id === data.related);
  related.hidden = !relatedLesson;
  if (relatedLesson) {
    related.href = routeForLesson(relatedLesson.id);
    related.textContent = "Bài liên quan · " + relatedLesson.title;
  }
  byId("simulation-workspace").append(resultPane);
  byId("run-heading").textContent = "Tham số điều khiển";
  const source = byId("simulation-source");
  source.open = false;
  source.append(sourcePanel);
  sourcePanel.removeAttribute("role");
  sourcePanel.removeAttribute("aria-labelledby");
  sourcePanel.hidden = false;
  renderSources(data.sources, data.source);
  const explanation = byId("simulation-explanation");
  explanation.hidden = !data.problem && !data.solution;
  explanation.open = false;
  renderMarkdown(byId("simulation-explanation-content"), [data.problem, data.solution].filter(Boolean).join("\n\n"));
  renderInputs(data.inputs);
  clearRun();
  byId("simulation-title").focus();
  runExercise({preserve: false, animate: false});
}

function format(value) {
  if (Array.isArray(value)) return "(" + value.map(format).join("; ") + ")";
  if (typeof value === "boolean") return value ? "Có" : "Không";
  if (typeof value !== "number") return String(value);
  if (value === 0) return "0";
  return (Math.abs(value) < 0.0001 ? scientific : number).format(value);
}

function renderTable(model) {
  const frame = make("div", undefined, "table-wrap");
  frame.tabIndex = 0;
  frame.setAttribute("role", "region");
  frame.setAttribute("aria-label", model.title);
  const table = make("table");
  const head = make("thead");
  const row = make("tr");
  for (const label of model.columns) {
    const cell = make("th", label);
    cell.scope = "col";
    row.append(cell);
  }
  head.append(row);
  const body = make("tbody");
  for (const columns of model.rows) {
    const row = make("tr");
    row.append(...columns.map(value => make("td", format(value))));
    body.append(row);
  }
  table.append(make("caption", model.title), head, body);
  frame.append(table);
  return frame;
}

function makePlot(viewBox, className, description) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", viewBox);
  svg.setAttribute("role", "img");
  svg.setAttribute("class", className);
  svg.setAttribute("aria-label", description);
  function mark(tag, attrs, label) {
    const shape = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) shape.setAttribute(key, value);
    if (label) shape.textContent = label;
    svg.append(shape);
  }
  return {svg, mark};
}

function geometryFrame(model) {
  const [bx, by] = model.boat;
  const [xmin, xmax, ymin, ymax] = model.bounds;
  const left = Math.min(xmin, bx);
  const right = Math.max(xmax, bx);
  const bottom = Math.min(ymin, by);
  const top = Math.max(ymax, by);
  const scale = Math.min(315 / (right - left), 190 / (top - bottom));
  const x = value => 220 + scale * (value - (left + right) / 2);
  const y = value => 145 - scale * (value - (bottom + top) / 2);
  const coordinates = (sx, sy) => [(sx - x(0)) / scale, (y(0) - sy) / scale];
  return {left, right, bottom, top, x, y, scale, coordinates};
}

function renderGeometry(model, frame = geometryFrame(model), interactive = false) {
  const description = "Thuyền ở " + format(model.boat) +
    (model.point ? ", điểm gần nhất " + format(model.point) : "");
  const {svg, mark} = makePlot("0 0 440 290", "geometry", description);
  const [bx, by] = model.boat;
  const [xmin, xmax, ymin, ymax] = model.bounds;
  const {left, right, bottom, top, x, y, scale} = frame;
  const step = Math.ceil(Math.max(right - left, top - bottom) / 8);
  for (let k = Math.ceil(left / step) * step; k <= right; k += step) {
    mark("line", {x1: x(k), x2: x(k), y1: 32, y2: 254, class: "plot-grid"});
    mark("text", {x: x(k), y: 271, "text-anchor": "middle"}, String(k));
  }
  for (let k = Math.ceil(bottom / step) * step; k <= top; k += step) {
    mark("line", {x1: 43, x2: 397, y1: y(k), y2: y(k), class: "plot-grid"});
    mark("text", {x: 30, y: y(k) + 4, "text-anchor": "middle"}, String(k));
  }
  mark("line", {x1: 43, x2: 397, y1: y(0), y2: y(0), class: "plot-axis"});
  mark("line", {x1: x(0), x2: x(0), y1: 32, y2: 254, class: "plot-axis"});
  mark("text", {x: 403, y: y(0) + 4}, "x₁");
  mark("text", {x: x(0), y: 23, "text-anchor": "middle"}, "x₂");
  mark("rect", {x: x(xmin), y: y(ymax), width: (xmax - xmin) * scale, height: (ymax - ymin) * scale, class: "plot-island"});
  mark("text", {x: x((xmin + xmax) / 2), y: y((ymin + ymax) / 2) + 4, "text-anchor": "middle"}, "Đảo");
  const [px, py] = model.point || [];
  if (model.point) mark("line", {x1: x(bx), y1: y(by), x2: x(px), y2: y(py), class: "plot-route"});
  mark("circle", {cx: x(bx), cy: y(by), r: 6, class: "plot-boat"});
  if (model.point) {
    mark("rect", {x: x(px) - 3, y: y(py) - 3, width: 6, height: 6, class: "plot-point"});
    mark("text", {x: x(px), y: y(py) + 18, "text-anchor": "middle", class: "plot-label"},
      bx === px && by === py ? "Trùng điểm đến" : "Điểm gần nhất");
  }
  mark("text", {x: x(bx), y: y(by) - 10, "text-anchor": "middle", class: "plot-label"}, "Thuyền");
  if (interactive) mark("circle", {cx: x(bx), cy: y(by), r: 15, class: "boat-handle"});
  return svg;
}

function showBoat(model) {
  const plot = byId("drag-plot");
  boatFrame = boatDrag?.frame || geometryFrame(model);
  plot.hidden = false;
  plot.replaceChildren(renderGeometry(model, boatFrame, true));
}

function showBoatPreview() {
  if (boatBounds) {
    const {x, y} = currentInputs();
    showBoat({boat: [x, y], bounds: boatBounds, point: null});
  }
}

function resetBoat() {
  clearTimeout(boatTimer);
  boatTimer = null;
  const plot = byId("drag-plot");
  if (boatDrag && plot.hasPointerCapture(boatDrag.id)) plot.releasePointerCapture(boatDrag.id);
  boatDrag = null;
  boatFrame = null;
  boatBounds = null;
  plot.hidden = true;
  plot.replaceChildren();
}

function dragCoordinates(event, frame, inverse) {
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(inverse);
  const sx = Math.max(47, Math.min(393, point.x));
  const sy = Math.max(36, Math.min(248, point.y));
  return frame.coordinates(sx, sy);
}

const dragPlot = byId("drag-plot");
dragPlot.addEventListener("pointerdown", event => {
  if (boatDrag || event.button !== 0 || !event.target.closest(".boat-handle")) return;
  const inverse = event.target.ownerSVGElement.getScreenCTM().inverse();
  const [cursorX, cursorY] = dragCoordinates(event, boatFrame, inverse);
  const {x, y} = currentInputs();
  boatDrag = {id: event.pointerId, frame: boatFrame, inverse, dx: x - cursorX, dy: y - cursorY};
  dragPlot.setPointerCapture(event.pointerId);
  event.preventDefault();
});

dragPlot.addEventListener("pointermove", event => {
  if (event.pointerId !== boatDrag?.id) return;
  const [x, y] = dragCoordinates(event, boatDrag.frame, boatDrag.inverse);
  const controls = byId("run-form").elements;
  const xField = controls.namedItem("x");
  const yField = controls.namedItem("y");
  const current = currentInputs();
  const bounded = (value, field) => Math.max(Number(field.min),
    Math.min(Number(field.max), Math.round(value * 10) / 10));
  const nextX = bounded(x + boatDrag.dx, xField);
  const nextY = bounded(y + boatDrag.dy, yField);
  if (current.x === nextX && current.y === nextY) return;
  xField.value = nextX;
  yField.value = nextY;
  stopSimAnimation();
  setStageState("idle");
  const live = solveBoatStatic(nextX, nextY, false);
  simVisualInputs = {x: nextX, y: nextY};
  simVisualId = simulation?.id || null;
  renderResult(live);
  byId("run-status").textContent = "Đang kéo thuyền trực tiếp…";
  byId("run-status").classList.remove("error", "pending-hint");
  if (!STATIC_MODE) {
    clearTimeout(boatTimer);
    boatTimer = setTimeout(() => runExercise({preserve: true, animate: false}), 120);
  }
});

function finishBoatDrag(event) {
  if (event.pointerId !== boatDrag?.id) return;
  boatDrag = null;
  if (STATIC_MODE) {
    const isSample = updateRunLabel();
    byId("run-status").textContent = isSample ? "Đã chạy trên dữ liệu mẫu." : "Đã chạy trên dữ liệu hiện tại.";
  } else if (boatTimer !== null) {
    runExercise({preserve: true, animate: false});
  }
}

dragPlot.addEventListener("pointerup", finishBoatDrag);
dragPlot.addEventListener("pointercancel", finishBoatDrag);
dragPlot.addEventListener("lostpointercapture", finishBoatDrag);

function renderDistribution(model) {
  const caption = make("figcaption", model.title);
  const legend = make("div", undefined, "chart-legend");
  legend.append(make("span", model.discrete ? "Tần suất mẫu" : "Mật độ mẫu", "chart-samples"),
    make("span", model.discrete ? "PMF lý thuyết" : "PDF lý thuyết", "chart-theory"));
  const figure = make("figure", undefined, "chart");
  const {svg, mark} = makePlot("0 0 420 165", "distribution",
    "Phân phối " + model.title + " của dữ liệu mẫu và lý thuyết");
  const left = 51;
  const right = 407;
  const top = 13;
  const bottom = 134;
  const min = model.bars[0][0];
  const max = model.bars.at(-1)[1];
  const peak = 1.08 * Math.max(...model.bars.map(bar => bar[2]), ...model.theory.map(point => point[1]));
  const x = value => left + (right - left) * (value - min) / (max - min);
  const y = value => bottom - (bottom - top) * value / peak;
  const axis = new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 2});
  for (let k = 0; k <= 4; k += 1) {
    const value = peak * k / 4;
    mark("line", {x1: left, x2: right, y1: y(value), y2: y(value), class: "plot-grid"});
    mark("text", {x: left - 6, y: y(value) + 4, "text-anchor": "end"}, axis.format(value));
  }
  const first = model.discrete ? Math.ceil(min) : min;
  const last = model.discrete ? Math.floor(max) : max;
  for (let k = 0; k <= 4; k += 1) {
    const position = first + (last - first) * k / 4;
    const value = model.discrete ? Math.round(position) : position;
    mark("text", {x: x(value), y: bottom + 17, "text-anchor": "middle"}, axis.format(value));
  }
  for (const [start, end, height] of model.bars) {
    mark("rect", {x: x(start), y: y(height), width: x(end) - x(start),
      height: bottom - y(height), class: "plot-samples"});
  }
  if (model.discrete) {
    for (const [value, probability] of model.theory) {
      mark("circle", {cx: x(value), cy: y(probability), r: 2.6, class: "plot-discrete"});
    }
  } else {
    const points = model.theory.map(([value, density]) => x(value) + "," + y(density));
    mark("polyline", {points: points.join(" "), class: "plot-theory"});
  }
  mark("line", {x1: left, x2: right, y1: bottom, y2: bottom, class: "plot-axis"});
  mark("line", {x1: left, x2: left, y1: top, y2: bottom, class: "plot-axis"});
  figure.append(caption, svg, legend);
  return figure;
}

function plotLegend(entries) {
  const legend = make("div", undefined, "chart-legend");
  legend.append(...entries.map(([label, style]) => make("span", label, style)));
  return legend;
}

function renderLogChart(model) {
  const {steps, series, selected} = model;
  const figure = make("figure", undefined, "chart lesson-chart");
  const {svg, mark} = makePlot("0 0 440 247", "study-plot",
    "Sai số tuyệt đối bằng float64 theo bước sai phân trên hai trục log.");
  const powers = steps.map(step => Math.log10(step));
  const values = series.flatMap(entry => entry.values);
  const logs = values.filter(value => value > 0).map(value => Math.log10(value));
  const low = Math.min(-1, Math.floor(Math.min(...logs)));
  const high = Math.max(low + 1, Math.ceil(Math.max(...logs)));
  const left = 52;
  const right = 419;
  const bottom = 197;
  const x = index => left + (powers[index] - powers[0]) / (powers.at(-1) - powers[0]) * (right - left);
  const y = log => bottom - (log - low) / (high - low) * 171;
  const tickSize = Math.ceil((high - low) / 5);
  for (let power = low; power <= high; power += tickSize) {
    mark("line", {x1: left, x2: right, y1: y(power), y2: y(power), class: "plot-grid"});
    mark("text", {x: left - 7, y: y(power) + 4, "text-anchor": "end"}, powerLabel(power));
  }
  powers.forEach((power, index) => {
    if (index % 3 === 0 || index === powers.length - 1) {
      mark("text", {x: x(index), y: 224, "text-anchor": "middle"}, powerLabel(Math.round(power)));
    }
  });
  mark("text", {x: left, y: 15}, "Sai số tuyệt đối");
  mark("text", {x: right, y: 242, "text-anchor": "end"}, "Bước δ");
  mark("line", {x1: left, x2: right, y1: bottom, y2: bottom, class: "plot-axis"});
  mark("line", {x1: left, x2: left, y1: 26, y2: bottom, class: "plot-axis"});
  mark("line", {x1: x(selected), x2: x(selected), y1: 26, y2: bottom + 12, class: "plot-selected"});
  if (values.includes(0)) {
    mark("text", {x: left - 7, y: bottom + 16, "text-anchor": "end"}, "0");
    mark("line", {x1: left, x2: right, y1: bottom + 12, y2: bottom + 12, class: "plot-grid"});
  }
  series.forEach((entry, seriesIndex) => {
    const style = seriesIndex === 0 ? "series-first" : "series-second";
    const path = entry.values.map((value, index) => value > 0
      ? (index === 0 || entry.values[index - 1] === 0 ? "M" : "L") + x(index) + "," + y(Math.log10(value))
      : "").join(" ");
    mark("path", {d: path, class: "plot-series " + style});
    entry.values.forEach((value, index) => {
      if (index !== selected && value > 0) return;
      const cx = x(index);
      const cy = value === 0 ? bottom + 12 : y(Math.log10(value));
      const marker = "plot-marker " + style;
      if (seriesIndex === 0) mark("circle", {cx, cy, r: 5, class: marker});
      else mark("rect", {x: cx - 4, y: cy - 4, width: 8, height: 8, class: marker});
    });
  });
  figure.append(make("figcaption", "Sai số đo được · thang log–log"), svg,
    plotLegend(series.map((entry, index) => [entry.label, index === 0 ? "legend-first" : "legend-second"])),
    make("p", "Nếu có sai số bằng 0, điểm nằm ở hàng 0 dưới trục log và đường bị ngắt tại đó.", "chart-note"));
  return figure;
}

function renderIntervalChart({rows, reference}) {
  const figure = make("figure", undefined, "chart lesson-chart");
  const title = rows.length + " khoảng Wald · lượt " + format(rows[0].trial) +
    "–" + format(rows.at(-1).trial);
  const height = 55 + 11 * rows.length;
  const {svg, mark} = makePlot("0 0 440 " + height, "study-plot",
    title + ". Đường dọc tại tỷ lệ thật p = " + format(reference) + ".");
  const left = 39;
  const right = 415;
  const bottom = height - 32;
  const x = value => left + (right - left) * value;
  mark("text", {x: x(reference), y: 14, "text-anchor": "middle"}, "p = " + format(reference));
  mark("text", {x: left - 7, y: 15, "text-anchor": "end"}, "Lượt");
  for (let tick = 0; tick <= 5; tick += 1) {
    const value = tick / 5;
    mark("line", {x1: x(value), x2: x(value), y1: 21, y2: bottom, class: "plot-grid"});
    mark("text", {x: x(value), y: bottom + 17, "text-anchor": "middle"}, format(value));
  }
  mark("line", {x1: x(reference), x2: x(reference), y1: 19, y2: bottom, class: "plot-reference"});
  rows.forEach((row, index) => {
    const cy = 27 + index * 11;
    const style = row.covers ? "interval-covered" : "interval-missed";
    mark("line", {x1: x(row.lower), x2: x(row.upper), y1: cy, y2: cy, class: "plot-interval " + style});
    for (const bound of [row.lower, row.upper]) {
      mark("circle", {cx: x(bound), cy, r: 2, class: "plot-endpoint " + style});
    }
    if (index === 0 || row.trial % 5 === 0) {
      mark("text", {x: left - 7, y: cy + 4, "text-anchor": "end"}, row.trial);
    }
  });
  mark("line", {x1: left, x2: right, y1: bottom, y2: bottom, class: "plot-axis"});
  figure.append(make("figcaption", title), svg, plotLegend([
    ["Chứa p", "legend-covered"], ["Bỏ sót p", "legend-missed"],
  ]), make("p", "Hình vẽ các lượt mới nhất. Đổi kiểu khoảng giữ cùng nhóm. Độ phủ tính trên tất cả các lượt đã sinh.", "chart-note"));
  const detail = make("details", undefined, "interval-details");
  detail.append(make("summary", "Xem số liệu các khoảng đang vẽ"), renderTable({
    title,
    columns: ["Lượt", "Số lần thành công", "Cận dưới", "Cận trên", "Chứa p"],
    rows: rows.map(row => [row.trial, row.successes, row.lower, row.upper, row.covers]),
  }));
  figure.append(detail);
  return figure;
}

function renderPlanePlot(model) {
  const figure = make("figure", undefined, "chart lesson-chart");
  const {svg, mark} = makePlot("0 0 460 320", "study-plot", model.title || "Đồ thị mặt phẳng 2D");
  const [xmin, xmax, ymin, ymax] = model.bounds;
  const left = 48;
  const right = 424;
  const top = 22;
  const bottom = 278;
  const scale = Math.min((right - left) / (xmax - xmin), (bottom - top) / (ymax - ymin));
  const cx = (left + right) / 2;
  const cy = (top + bottom) / 2;
  const x = v => cx + scale * (v - (xmin + xmax) / 2);
  const y = v => cy - scale * (v - (ymin + ymax) / 2);
  const axisFmt = new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 1});
  const span = Math.max(xmax - xmin, ymax - ymin);
  const rawStep = span / 6;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep || 1)));
  const norm = rawStep / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;

  for (let gx = Math.ceil(xmin / step) * step; gx <= xmax + 1e-9; gx += step) {
    const px = x(gx);
    if (px < left - 1 || px > right + 1) continue;
    mark("line", {x1: px, x2: px, y1: top, y2: bottom, class: "plot-grid"});
    mark("text", {x: px, y: bottom + 16, "text-anchor": "middle"}, axisFmt.format(Math.abs(gx) < 1e-9 ? 0 : gx));
  }
  for (let gy = Math.ceil(ymin / step) * step; gy <= ymax + 1e-9; gy += step) {
    const py = y(gy);
    if (py < top - 1 || py > bottom + 1) continue;
    mark("line", {x1: left, x2: right, y1: py, y2: py, class: "plot-grid"});
    mark("text", {x: left - 8, y: py + 4, "text-anchor": "end"}, axisFmt.format(Math.abs(gy) < 1e-9 ? 0 : gy));
  }
  if (xmin <= 0 && xmax >= 0) mark("line", {x1: x(0), x2: x(0), y1: top, y2: bottom, class: "plot-axis"});
  if (ymin <= 0 && ymax >= 0) mark("line", {x1: left, x2: right, y1: y(0), y2: y(0), class: "plot-axis"});
  mark("text", {x: right + 8, y: (ymin <= 0 && ymax >= 0 ? y(0) : bottom) + 4}, model.xLabel || "x₁");
  mark("text", {x: (xmin <= 0 && xmax >= 0 ? x(0) : left), y: top - 7, "text-anchor": "middle"}, model.yLabel || "x₂");

  const ptsAttr = pts => pts.map(([px, py]) => x(px).toFixed(1) + "," + y(py).toFixed(1)).join(" ");
  for (const ring of model.contours || []) {
    if (ring.length >= 2) mark("polyline", {points: ptsAttr(ring), class: "plane-contour"});
  }
  for (const shape of model.shapes || []) {
    if (shape.points.length >= 2) {
      mark(shape.closed ? "polygon" : "polyline", {
        points: ptsAttr(shape.points),
        class: "plane-shape shape-" + (shape.style || "fill"),
      });
    }
  }
  const legendEntries = [];
  for (const path of model.paths || []) {
    if (path.points.length >= 2) {
      mark("polyline", {points: ptsAttr(path.points), class: "plane-path style-" + (path.style || "first")});
      if (path.label) legendEntries.push([path.label, "legend-" + (path.style || "first")]);
    }
  }
  for (const vec of model.vectors || []) {
    const [x1, y1] = vec.from;
    const [x2, y2] = vec.to;
    mark("line", {x1: x(x1), y1: y(y1), x2: x(x2), y2: y(y2), class: "plane-vector style-" + (vec.style || "sage")});
    mark("circle", {cx: x(x2), cy: y(y2), r: 4, class: "plot-dot dot-" + (vec.style || "sage")});
    if (vec.label) {
      mark("text", {x: x(x2) + 7, y: y(y2) - 6, class: "plot-label"}, vec.label);
      legendEntries.push([vec.label, "legend-" + (vec.style || "sage")]);
    }
  }
  for (const pt of model.points || []) {
    mark("circle", {cx: x(pt.x), cy: y(pt.y), r: 4.5, class: "plot-dot dot-" + (pt.style || "sage")});
    if (pt.label) {
      mark("text", {x: x(pt.x), y: y(pt.y) - 9, "text-anchor": "middle", class: "plot-label"}, pt.label);
    }
  }

  figure.append(make("figcaption", model.title), svg);
  if (legendEntries.length) figure.append(plotLegend(legendEntries));
  if (model.note) figure.append(make("p", model.note, "chart-note"));
  return figure;
}

function renderCurvePlot(model) {
  const figure = make("figure", undefined, "chart lesson-chart");
  const {svg, mark} = makePlot("0 0 460 282", "study-plot", model.title || "Biểu đồ hàm số");
  const [xmin, xmax] = model.xRange;
  const [ymin, ymax] = model.yRange;
  const left = 54;
  const right = 432;
  const top = 36;
  const bottom = 234;
  const x = v => left + ((v - xmin) / (xmax - xmin || 1)) * (right - left);
  const y = v => bottom - ((v - ymin) / (ymax - ymin || 1)) * (bottom - top);
  const axisFmt = new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 2});

  for (let i = 0; i <= 4; i += 1) {
    const xv = xmin + ((xmax - xmin) * i) / 4;
    const yv = ymin + ((ymax - ymin) * i) / 4;
    mark("line", {x1: x(xv), x2: x(xv), y1: top, y2: bottom, class: "plot-grid"});
    mark("text", {x: x(xv), y: bottom + 17, "text-anchor": "middle"}, axisFmt.format(xv));
    mark("line", {x1: left, x2: right, y1: y(yv), y2: y(yv), class: "plot-grid"});
    mark("text", {x: left - 7, y: y(yv) + 4, "text-anchor": "end"}, axisFmt.format(yv));
  }
  mark("line", {x1: left, x2: right, y1: bottom, y2: bottom, class: "plot-axis"});
  mark("line", {x1: left, x2: left, y1: top, y2: bottom, class: "plot-axis"});
  if (ymin < 0 && ymax > 0) mark("line", {x1: left, x2: right, y1: y(0), y2: y(0), class: "plot-grid"});
  mark("text", {x: right, y: 268, "text-anchor": "end"}, model.xLabel || "x");
  mark("text", {x: left, y: 12}, model.yLabel || "y");

  const placedLabels = [];
  for (const vl of model.vlines || []) {
    if (vl.x < xmin || vl.x > xmax) continue;
    const cls = vl.style === "ref" ? "plot-reference" : vl.style === "first" ? "curve-vline-first" : "plot-selected";
    const vx = x(vl.x);
    mark("line", {x1: vx, x2: vx, y1: top, y2: bottom, class: cls});
    if (vl.label) {
      const lx = Math.max(left + 34, Math.min(right - 34, vx));
      const collides = placedLabels.some(prev => Math.abs(prev - lx) < 68);
      const ly = collides ? top - 16 : top - 5;
      placedLabels.push(lx);
      mark("text", {x: lx, y: ly, "text-anchor": "middle", class: "plot-label"}, vl.label);
    }
  }
  const legendEntries = [];
  for (const curve of model.curves || []) {
    const clipped = curve.points.filter(([px, py]) => Number.isFinite(py) && px >= xmin && px <= xmax && py >= ymin - (ymax - ymin) * 0.25 && py <= ymax + (ymax - ymin) * 0.25);
    if (clipped.length >= 2) {
      const d = clipped.map(([px, py], i) => (i === 0 ? "M" : "L") + x(px).toFixed(1) + "," + y(Math.max(ymin, Math.min(ymax, py))).toFixed(1)).join(" ");
      mark("path", {d, class: "plane-path style-" + (curve.style || "first")});
      if (curve.label) legendEntries.push([curve.label, "legend-" + (curve.style || "first")]);
    }
  }
  for (const pt of model.points || []) {
    if (pt.x < xmin || pt.x > xmax || pt.y < ymin || pt.y > ymax) continue;
    mark("circle", {cx: x(pt.x), cy: y(pt.y), r: 4.5, class: "plot-dot dot-" + (pt.style || "sage")});
    if (pt.label) {
      mark("text", {x: x(pt.x), y: y(pt.y) - 9, "text-anchor": "middle", class: "plot-label"}, pt.label);
    }
  }

  figure.append(make("figcaption", model.title), svg);
  if (legendEntries.length) figure.append(plotLegend(legendEntries));
  if (model.note) figure.append(make("p", model.note, "chart-note"));
  return figure;
}

function renderResult(data) {
  const result = byId("run-results");
  const simMetrics = byId("sim-metrics");
  const fragment = document.createDocumentFragment();

  if (data.metrics) {
    if (simulation && simMetrics) {
      const existing = simMetrics.querySelector(".result-metrics");
      const existingItems = existing ? [...existing.children] : [];
      const canPatch = existingItems.length === data.metrics.length &&
        existingItems.every((group, idx) => group.firstElementChild?.textContent === data.metrics[idx].label);
      if (canPatch) {
        data.metrics.forEach((item, idx) => {
          existingItems[idx].lastElementChild.textContent = format(item.value);
        });
      } else {
        const list = make("dl", undefined, "result-metrics");
        list.append(...data.metrics.map(item => {
          const group = make("div");
          group.append(make("dt", item.label), make("dd", format(item.value)));
          return group;
        }));
        simMetrics.replaceChildren(list);
      }
      simMetrics.hidden = false;
    } else {
      const list = make("dl", undefined, "result-metrics");
      list.append(...data.metrics.map(item => {
        const group = make("div");
        group.append(make("dt", item.label), make("dd", format(item.value)));
        return group;
      }));
      fragment.append(list);
    }
  } else if (simMetrics) {
    simMetrics.replaceChildren();
    simMetrics.hidden = true;
  }

  if (data.geometry && simulation?.interaction === "drag-boat") {
    boatBounds = data.geometry.bounds;
    showBoat(data.geometry);
  } else if (data.geometry) {
    fragment.append(renderGeometry(data.geometry));
  }
  if (data.planePlot) fragment.append(renderPlanePlot(data.planePlot));
  if (data.curvePlot) fragment.append(renderCurvePlot(data.curvePlot));
  if (data.logChart) fragment.append(renderLogChart(data.logChart));
  if (data.intervalChart) fragment.append(renderIntervalChart(data.intervalChart));
  if (data.tables?.length) {
    if (simulation && data.tables.length > 1) {
      const tgrid = make("div", undefined, "sim-tables-grid");
      tgrid.append(...data.tables.map(renderTable));
      fragment.append(tgrid);
    } else {
      for (const model of data.tables) fragment.append(renderTable(model));
    }
  }
  if (data.charts?.length) {
    const charts = make("div", undefined, "chart-list");
    charts.append(...data.charts.map(renderDistribution));
    fragment.append(charts);
  }
  result.replaceChildren(fragment);
}

function setPresentation(enabled) {
  document.body.classList.toggle("presenting", enabled);
  byId("presentation").setAttribute("aria-pressed", String(enabled));
  byId("presentation").textContent = enabled ? "Thoát trình chiếu" : "Trình chiếu";
}

async function navigate() {
  const version = ++routeVersion;
  const [type, chapterId, slug] = location.hash.slice(1).split("/");
  stopSimAnimation();
  resetBoat();
  if (type === "lesson") {
    const moved = simulations.find(item => item.aliases.includes(chapterId + "/" + slug));
    if (moved) {
      clearRun();
      location.replace(simulationRoute(moved.id));
      return;
    }
  }
  if (type === "vault") {
    renderVault(chapterId);
    return;
  }
  if (type === "simulation" || type === "simulations") {
    renderSimulationCatalog();
    if (type === "simulations" || !chapterId) return;
    try {
      const data = await request(simulationEndpoint(chapterId));
      if (version === routeVersion) renderSimulation(data);
    } catch (error) {
      if (version === routeVersion) byId("simulation-status").textContent = error.message;
    }
    return;
  }
  const chapter = chapters.find(item => item.id === chapterId) || chapters.find(item => item.number === 5) || chapters[0];
  renderCatalog(chapter);
  if (type !== "lesson" || !slug) {
    if (type === "chapter") byId("chapter-title").focus();
    return;
  }
  try {
    const data = await request(lessonEndpoint(chapterId + "/" + slug));
    if (version === routeVersion) renderLesson(data, chapter);
  } catch (error) {
    if (version === routeVersion) byId("chapter-summary").textContent = error.message;
  }
}

function currentInputs() {
  return Object.fromEntries(activeExercise().inputs.map(field => {
    const control = byId("run-form").elements.namedItem(field.id);
    if (field.type === "select") return [field.id, control.value];
    return [field.id, field.type === "count-batch" ? Number(control.value) : control.valueAsNumber];
  }));
}

function updateRunLabel() {
  const inputs = currentInputs();
  const isSample = activeExercise().inputs.every(field => inputs[field.id] === field.default);
  byId("run").textContent = isSample ? "Chạy dữ liệu mẫu" : "Chạy dữ liệu hiện tại";
  return isSample;
}

byId("run-form").addEventListener("input", () => {
  if (simulation) {
    runExercise();
  } else {
    clearRun();
    updateRunLabel();
  }
});
byId("reset-inputs").addEventListener("click", () => {
  for (const field of activeExercise().inputs) {
    const control = byId("run-form").elements.namedItem(field.id);
    control.value = field.default;
    if (field.type === "log-range") updateRange(control, control.parentElement.querySelector(".range-readout"));
    if (field.type === "count-batch") updateBatch(control);
  }
  if (simulation) {
    runExercise();
  } else {
    clearRun();
    updateRunLabel();
  }
});

function solveBoatStatic(x0, y0, compare) {
  const bounds = [0, 4, 0, 3];
  const G = [[1, 0], [0, 1], [-1, 0], [0, -1]];
  const h = [4, 3, 0, 0];
  const tol = 1e-6;
  const maxIter = 1000;

  // 1. Dykstra Projected GD (cùng thuật toán với mlmath.ch5.nearest_point_polytope)
  let dx = x0;
  let dy = y0;
  const inc = [[0, 0], [0, 0], [0, 0], [0, 0]];
  let dykIter = 0;
  let dykConv = false;
  for (let step = 0; step < maxIter; step += 1) {
    const px = dx;
    const py = dy;
    for (let i = 0; i < 4; i += 1) {
      const yx = dx + inc[i][0];
      const yy = dy + inc[i][1];
      const g0 = G[i][0];
      const g1 = G[i][1];
      const viol = g0 * yx + g1 * yy - h[i];
      let nx = yx;
      let ny = yy;
      if (viol > 0) {
        nx = yx - viol * g0;
        ny = yy - viol * g1;
      }
      inc[i][0] = yx - nx;
      inc[i][1] = yy - ny;
      dx = nx;
      dy = ny;
    }
    dykIter = step + 1;
    const maxViol = Math.max(dx - 4, dy - 3, -dx, -dy);
    if (maxViol <= tol && Math.hypot(dx - px, dy - py) <= tol) {
      dykConv = true;
      break;
    }
  }
  const dykDist = Math.hypot(dx - x0, dy - y0);
  const readings = {
    metrics: [
      {label: "Vị trí thuyền", value: [x0, y0]},
      {label: "Điểm gần nhất", value: [dx, dy]},
      {label: "Khoảng cách", value: dykDist},
    ],
    geometry: {boat: [x0, y0], bounds, point: [dx, dy]},
  };
  if (!compare) return readings;

  // 2. Frank–Wolfe trên hình chữ nhật [0, 4] × [0, 3]
  let fx = 0;
  let fy = 0;
  let fwIter = 0;
  let fwConv = false;
  for (let step = 0; step < maxIter; step += 1) {
    const gx = fx - x0;
    const gy = fy - y0;
    const sx = gx >= 0 ? 0 : 4;
    const sy = gy >= 0 ? 0 : 3;
    const vx = sx - fx;
    const vy = sy - fy;
    const gap = -(gx * vx + gy * vy);
    if (gap <= tol) {
      fwConv = true;
      break;
    }
    const denom = vx * vx + vy * vy;
    const gamma = denom > 1e-15 ? Math.max(0, Math.min(1, gap / denom)) : 0;
    fx += gamma * vx;
    fy += gamma * vy;
    fwIter = step + 1;
  }
  const fwDist = Math.hypot(fx - x0, fy - y0);

  // 3. Chiếu giải tích chính xác trên hộp [0, 4] × [0, 3] (đối chiếu QP)
  const cx = Math.max(0, Math.min(4, x0));
  const cy = Math.max(0, Math.min(3, y0));
  const cDist = Math.hypot(cx - x0, cy - y0);

  return {
    ...readings,
    tables: [{
      title: "So sánh các bộ giải",
      columns: ["Phương pháp", "Điểm gần nhất", "Khoảng cách", "Vòng lặp", "Trạng thái"],
      rows: [
        ["Chiếu Dykstra", [dx, dy], dykDist, dykIter, dykConv ? "Hội tụ" : "Đạt giới hạn vòng lặp"],
        ["Frank–Wolfe", [fx, fy], fwDist, fwIter, fwConv ? "Hội tụ" : "Đạt giới hạn vòng lặp"],
        ["QP giải tích (hộp)", [cx, cy], cDist, 1, "Hội tụ"],
      ],
    }],
  };
}

function lgammaJS(z) {
  const p = [
    676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgammaJS(1 - z);
  const zm = z - 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < p.length; i += 1) x += p[i] / (zm + i + 1);
  const t = zm + p.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm + 0.5) * Math.log(t) - t + Math.log(x);
}

function solveDistributionsStatic(size) {
  let seed = 42 >>> 0;
  const rand = () => {
    seed = (seed + 0x6D2B79F5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const binomial = new Int32Array(size);
  const poisson = new Int32Array(size);
  const normal = new Float64Array(size);
  const uniform = new Float64Array(size);
  const exponential = new Float64Array(size);
  const expNeg4 = Math.exp(-4.0);
  let spareNorm = null;

  for (let i = 0; i < size; i += 1) {
    let b = 0;
    for (let t = 0; t < 12; t += 1) if (rand() < 0.35) b += 1;
    binomial[i] = b;

    let L = 1.0;
    let k = 0;
    do {
      k += 1;
      L *= Math.max(rand(), 1e-16);
    } while (L > expNeg4);
    poisson[i] = k - 1;

    if (spareNorm !== null) {
      normal[i] = 1.0 + 1.5 * spareNorm;
      spareNorm = null;
    } else {
      const u1 = Math.max(rand(), 1e-16);
      const u2 = rand();
      const r = Math.sqrt(-2.0 * Math.log(u1));
      const th = 2.0 * Math.PI * u2;
      normal[i] = 1.0 + 1.5 * r * Math.cos(th);
      spareNorm = r * Math.sin(th);
    }

    uniform[i] = -1.0 + 4.0 * rand();
    exponential[i] = -Math.log(1.0 - Math.min(rand(), 1.0 - 1e-16)) / 1.5;
  }

  const stats = arr => {
    let sum = 0;
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < arr.length; i += 1) {
      const v = arr[i];
      sum += v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const mean = sum / arr.length;
    let ss = 0;
    for (let i = 0; i < arr.length; i += 1) {
      const d = arr[i] - mean;
      ss += d * d;
    }
    return {mean, var: ss / (arr.length - 1), min, max};
  };

  const binomPmf = k => Math.exp(
    lgammaJS(13) - lgammaJS(k + 1) - lgammaJS(13 - k) + k * Math.log(0.35) + (12 - k) * Math.log(0.65)
  );
  const poisPmf = k => Math.exp(k * Math.log(4.0) - 4.0 - lgammaJS(k + 1));
  const normPdf = x => {
    const z = (x - 1.0) / 1.5;
    return Math.exp(-0.5 * z * z) / (1.5 * Math.sqrt(2 * Math.PI));
  };
  const unifPdf = x => (x >= -1.0 && x <= 3.0 ? 0.25 : 0.0);
  const expPdf = x => (x >= 0.0 ? 1.5 * Math.exp(-1.5 * x) : 0.0);

  const makeChart = (label, arr, probFn, lo, hi, discrete) => {
    if (discrete) {
      const counts = new Float64Array(hi + 1);
      for (let i = 0; i < arr.length; i += 1) {
        if (arr[i] >= lo && arr[i] <= hi) counts[arr[i]] += 1;
      }
      const bars = [];
      const theory = [];
      for (let k = lo; k <= hi; k += 1) {
        bars.push([k - 0.34, k + 0.34, counts[k] / arr.length]);
        theory.push([k, probFn(k)]);
      }
      return {title: label, discrete: true, bars, theory};
    }
    const bins = 24;
    const width = (hi - lo) / bins;
    const counts = new Float64Array(bins);
    for (let i = 0; i < arr.length; i += 1) {
      const v = arr[i];
      if (v >= lo && v <= hi) {
        const idx = Math.min(bins - 1, Math.floor((v - lo) / width));
        counts[idx] += 1;
      }
    }
    const bars = [];
    for (let b = 0; b < bins; b += 1) {
      const s = lo + b * width;
      bars.push([s, s + width, counts[b] / (arr.length * width)]);
    }
    const theory = [];
    for (let i = 0; i <= 100; i += 1) {
      const x = lo + (hi - lo) * i / 100;
      theory.push([x, probFn(x)]);
    }
    return {title: label, discrete: false, bars, theory};
  };

  const sBin = stats(binomial);
  const sPoi = stats(poisson);
  const sNor = stats(normal);
  const sUni = stats(uniform);
  const sExp = stats(exponential);

  return {
    tables: [{
      title: "Thống kê từ lần sinh mẫu",
      columns: ["Phân phối", "Số mẫu", "Trung bình", "Phương sai"],
      rows: [
        ["Nhị thức", size, sBin.mean, sBin.var],
        ["Poisson", size, sPoi.mean, sPoi.var],
        ["Chuẩn", size, sNor.mean, sNor.var],
        ["Đều", size, sUni.mean, sUni.var],
        ["Mũ", size, sExp.mean, sExp.var],
      ],
    }],
    charts: [
      makeChart("Nhị thức", binomial, binomPmf, 0, 12, true),
      makeChart("Poisson", poisson, poisPmf, 0, Math.max(12, Math.round(sPoi.max)), true),
      makeChart("Chuẩn", normal, normPdf, Math.min(-4, sNor.min), Math.max(6, sNor.max), false),
      makeChart("Đều", uniform, unifPdf, -1, 3, false),
      makeChart("Mũ", exponential, expPdf, 0, Math.max(4, sExp.max), false),
    ],
  };
}

async function runExerciseStatic(exercise, inputs, isSample) {
  const runner = exercise.runner;
  if (window.StaticSolvers && window.StaticSolvers[runner]) {
    return {...window.StaticSolvers[runner](inputs), inputs};
  }
  if (runner === "boat_simulation") {
    return {...solveBoatStatic(inputs.x, inputs.y, false), inputs};
  }
  if (runner === "boat") {
    if (isSample) {
      return cachedStaticJson("./api/runs/lessons/ch5_optimization/04-boat.json");
    }
    return {...solveBoatStatic(inputs.x, inputs.y, true), inputs};
  }
  if (runner === "finite_difference_error") {
    const all = await cachedStaticJson("./api/runs/finite-difference.json");
    const hit = all[String(inputs.exponent)];
    if (!hit) throw new Error("Bước sai phân nằm ngoài phạm vi hỗ trợ.");
    return hit;
  }
  if (runner === "transport") {
    const all = await cachedStaticJson("./api/runs/transport.json");
    const hit = all[inputs.case];
    if (!hit) throw new Error("Trường hợp vận tải không hợp lệ.");
    return hit;
  }
  if (runner === "wald_coverage") {
    const raw = await cachedStaticJson("./api/runs/wald-coverage-data.json");
    const bounds = raw.bounds[inputs.alternative];
    if (!bounds) throw new Error("Kiểu khoảng Wald không hợp lệ.");
    const trials = inputs.trials;
    const p = raw.p;
    const slice = raw.successes.slice(0, trials);
    let hits = 0;
    for (let i = 0; i < slice.length; i += 1) {
      const [lo, hi] = bounds[slice[i]];
      if (lo <= p && p <= hi) hits += 1;
    }
    const tailCount = Math.min(25, slice.length);
    const startTrial = trials - tailCount + 1;
    const rows = [];
    for (let i = 0; i < tailCount; i += 1) {
      const count = slice[slice.length - tailCount + i];
      const [lower, upper] = bounds[count];
      rows.push({
        trial: startTrial + i,
        successes: count,
        lower,
        upper,
        covers: lower <= p && p <= upper,
      });
    }
    return {
      metrics: [
        {label: "Độ phủ thực nghiệm (%)", value: 100 * hits / trials},
        {label: "Số lượt phủ", value: hits},
        {label: "Tổng số lượt", value: trials},
        {label: "Mức danh nghĩa (%)", value: 100 * raw.confidence},
      ],
      intervalChart: {reference: p, rows},
      inputs,
    };
  }
  if (runner === "distributions") {
    if (inputs.size === 20000) {
      return cachedStaticJson("./api/runs/distributions-20000.json");
    }
    return {...solveDistributionsStatic(inputs.size), inputs};
  }
  const slug = exercise.id.split("/").map(encodeURIComponent).join("/");
  return cachedStaticJson("./api/runs/lessons/" + slug + ".json");
}

async function runExercise({preserve = Boolean(simulation), animate = Boolean(simulation)} = {}) {
  const exercise = activeExercise();
  if (!exercise) return;
  clearTimeout(boatTimer);
  boatTimer = null;

  const status = byId("run-status");
  if (!byId("run-form").checkValidity()) {
    activeRun?.abort();
    activeRun = null;
    stopSimAnimation();
    if (preserve && hasRenderedOutput()) {
      setStageState("pending");
      status.textContent = "Đang giữ đồ thị hiện tại — nhập số hợp lệ để cập nhật.";
      status.classList.remove("error");
      status.classList.add("pending-hint");
    } else {
      clearRun();
      status.textContent = "Nhập giá trị hợp lệ trong phạm vi cho phép.";
      status.classList.add("error");
      if (simulation?.interaction === "drag-boat") byId("drag-plot").replaceChildren();
    }
    return;
  }

  activeRun?.abort();
  activeRun = null;
  if (!preserve) clearRun();
  setStageState("idle");
  status.classList.remove("error", "pending-hint");

  const controller = new AbortController();
  activeRun = controller;
  const targetInputs = currentInputs();
  const isSample = updateRunLabel();
  const button = byId("run");
  if (!preserve) button.disabled = true;

  const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
  const continuousFields = (exercise.inputs || []).filter(field => field.type === "number");
  const canSyncSolve = Boolean(solveSync(exercise.runner, targetInputs));
  const shouldTween = Boolean(
    animate &&
    simulation &&
    !reduceMotion &&
    !boatDrag &&
    canSyncSolve &&
    simVisualId === simulation.id &&
    simVisualInputs &&
    continuousFields.some(field =>
      Number.isFinite(simVisualInputs[field.id]) &&
      Number.isFinite(targetInputs[field.id]) &&
      Math.abs(targetInputs[field.id] - simVisualInputs[field.id]) > 1e-12
    )
  );

  // Chạy nội suy mượt mà giữa trạng thái đang hiển thị và giá trị mới (không tắt/nháy hình)
  let tweenDone = Promise.resolve();
  if (shouldTween) {
    stopSimAnimation();
    const fromInputs = {...simVisualInputs};
    const duration = 220;
    const startTime = performance.now();
    tweenDone = new Promise(resolve => {
      const step = now => {
        if (activeRun !== controller) {
          resolve();
          return;
        }
        const progress = Math.min(1, (now - startTime) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        const frameInputs = {...targetInputs};
        for (const field of continuousFields) {
          const a = fromInputs[field.id];
          const b = targetInputs[field.id];
          if (Number.isFinite(a) && Number.isFinite(b)) {
            frameInputs[field.id] = a + (b - a) * eased;
          }
        }
        try {
          const frameResult = solveSync(exercise.runner, frameInputs);
          if (frameResult) {
            simVisualInputs = frameInputs;
            simVisualId = simulation.id;
            renderResult(frameResult);
          }
        } catch {
          // Bỏ qua khung trung gian nếu đi qua điểm đặc biệt; khung cuối sẽ cập nhật chính xác
        }
        if (progress < 1) {
          simAnimFrame = requestAnimationFrame(step);
        } else {
          simAnimFrame = null;
          resolve();
        }
      };
      simAnimFrame = requestAnimationFrame(step);
    });
  } else {
    stopSimAnimation();
    if (!preserve) {
      status.textContent = "Đang chạy thuật toán…";
    } else if (!STATIC_MODE) {
      updatingTimer = setTimeout(() => {
        if (activeRun === controller) {
          setStageState("updating");
          status.textContent = "Đang cập nhật thuật toán…";
        }
      }, 150);
    }
  }

  try {
    let result;
    if (STATIC_MODE) {
      if (shouldTween) {
        await tweenDone;
        result = solveSync(exercise.runner, targetInputs);
      } else {
        result = await runExerciseStatic(exercise, targetInputs, isSample);
      }
    } else {
      const path = (simulation ? simulationEndpoint(exercise.id) : lessonEndpoint(exercise.id)) + "/run";
      const options = {method: "POST", signal: controller.signal};
      if (!isSample) {
        options.headers = {"Content-Type": "application/json"};
        options.body = JSON.stringify(targetInputs);
      }
      const [serverResult] = await Promise.all([request(path, options), tweenDone]);
      result = serverResult;
    }
    if (activeRun === controller) {
      setStageState("idle");
      simVisualInputs = {...targetInputs};
      simVisualId = simulation?.id || null;
      renderResult(result);
      status.textContent = isSample ? "Đã chạy trên dữ liệu mẫu." : "Đã chạy trên dữ liệu hiện tại.";
      status.classList.remove("error", "pending-hint");
    }
  } catch (error) {
    if (activeRun === controller && error.name !== "AbortError") {
      setStageState("idle");
      status.textContent = error.message;
      status.classList.add("error");
      if (simulation) {
        button.textContent = "Thử lại";
        button.hidden = false;
      }
    }
  } finally {
    if (activeRun === controller) {
      activeRun = null;
      button.disabled = false;
    }
  }
}

byId("run-form").addEventListener("submit", event => {
  event.preventDefault();
  runExercise();
});

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => showTab(tab));
  tab.addEventListener("keydown", event => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    if (event.key === "Home" || event.key === "End") {
      showTab(event.key === "Home" ? tabs[0] : tabs.at(-1), true);
      return;
    }
    const step = event.key === "ArrowRight" ? 1 : -1;
    showTab(tabs[(index + step + tabs.length) % tabs.length], true);
  });
}
byId("see-solution").addEventListener("click", () => showTab(tabs[1], true));
byId("source-selector").addEventListener("change", showSource);
byId("presentation").addEventListener("click", () => setPresentation(!document.body.classList.contains("presenting")));
byId("vault-search").addEventListener("input", event => {
  vaultState.query = event.target.value;
  renderVaultItems();
});
window.addEventListener("hashchange", () => {
  if (!chapters.length) return;
  window.scrollTo({top: 0, behavior: "instant"});
  navigate();
});

const simulationRequest = request(STATIC_MODE ? "./api/simulations.json" : "/api/simulations").catch(error => {
  simulationError = error.message;
  return [];
});
const vaultRequest = request(STATIC_MODE ? "./api/vault.json" : "/api/vault").catch(error => {
  vaultError = error.message;
  return {counts: null, items: []};
});
Promise.all([request(STATIC_MODE ? "./api/catalog.json" : "/api/catalog"), simulationRequest, vaultRequest]).then(data => {
  [chapters, simulations, vaultData] = data;
  if (chapters.length) navigate();
}).catch(error => {
  byId("chapter-summary").textContent = error.message;
});