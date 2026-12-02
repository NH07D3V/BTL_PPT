"use strict";

const byId = id => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role="tab"]')];
const number = new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 5});
const scientific = new Intl.NumberFormat("vi-VN", {notation: "scientific", maximumFractionDigits: 2});
const groups = {lecture: "Đề mẫu bài giảng", self: "Bài tự đặt", experiment: "Thực nghiệm"};
const repository = "https://github.com/NH07D3V/BTL_PPT/blob/main/";
let chapters = [];
let lesson = null;
let routeVersion = 0;

function make(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

async function request(path, method = "GET") {
  const response = await fetch(path, {method});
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
  return "/api/lessons/" + id.split("/").map(encodeURIComponent).join("/");
}

function renderChapters(active) {
  byId("chapters").replaceChildren(...chapters.map(chapter => {
    const entry = make("li");
    const link = make("a");
    link.href = routeForChapter(chapter.id);
    if (chapter.id === active) link.setAttribute("aria-current", "page");
    link.append(make("span", chapter.number, "chapter-index"), document.createTextNode(chapter.title));
    entry.append(link);
    return entry;
  }));
}

function renderCatalog(chapter) {
  lesson = null;
  setPresentation(false);
  byId("catalog").hidden = false;
  byId("lesson").hidden = true;
  byId("presentation").hidden = true;
  byId("chapter-context").textContent = "Thư viện bài toán / Chương " + chapter.number;
  byId("chapter-title").textContent = chapter.title;
  byId("chapter-summary").textContent = chapter.summary;
  const list = byId("lesson-list");
  list.replaceChildren();
  for (const [kind, heading] of Object.entries(groups)) {
    const entries = chapter.lessons.filter(entry => entry.kind === kind);
    if (entries.length === 0) continue;
    const group = make("section", undefined, "group");
    const header = make("header", undefined, "group-head");
    header.append(make("h2", heading), make("span", entries.length + " bài", "group-count"));
    group.append(header);
    for (const entry of entries) {
      const link = make("a", undefined, "entry");
      link.href = routeForLesson(entry.id);
      link.append(make("strong", entry.title), make("small", entry.summary));
      group.append(link);
    }
    list.append(group);
  }
  if (!list.childElementCount) list.append(make("p", "Chương này chưa có bài."));
  renderChapters(chapter.id);
}

// Các tệp bài tập dùng đoạn văn, tiêu đề và danh sách Markdown.
// Tạo nút DOM bằng textContent để nội dung Markdown không trở thành HTML chạy được.
function renderMarkdown(target, text) {
  target.replaceChildren();
  for (const block of text.trim().split(/\r?\n\s*\r?\n/)) {
    const lines = block.split(/\r?\n/);
    while (lines.length && /^#{1,6}\s+/.test(lines[0])) {
      target.append(make("h2", lines.shift().replace(/^#{1,6}\s+/, "")));
    }
    if (!lines.length) continue;
    if (lines.every(line => /^[-*]\s+/.test(line))) {
      const list = make("ul");
      list.append(...lines.map(line => make("li", line.replace(/^[-*]\s+/, ""))));
      target.append(list);
    } else if (lines.every(line => /^\d+\.\s+/.test(line))) {
      const list = make("ol");
      list.append(...lines.map(line => make("li", line.replace(/^\d+\.\s+/, ""))));
      target.append(list);
    } else {
      target.append(make("p", lines.join(" ")));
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
  if (!lesson) return;
  const source = lesson.sources[Number(byId("source-selector").value)];
  if (!source) return;
  byId("source-path").textContent = source.file + " · dòng " + source.line + " · " + source.symbol;
  byId("source-code").textContent = source.code;
  byId("source-link").href = repository + source.file.split("/").map(encodeURIComponent).join("/");
}

function renderLesson(data, chapter) {
  lesson = data;
  byId("catalog").hidden = true;
  byId("lesson").hidden = false;
  byId("presentation").hidden = false;
  byId("back-link").href = routeForChapter(chapter.id);
  byId("lesson-title").textContent = data.title;
  byId("lesson-context").textContent = "Chương " + chapter.number + " / " + groups[data.kind];
  renderMarkdown(byId("problem-content"), data.problem);
  renderMarkdown(byId("solution-content"), data.solution);
  byId("run-results").replaceChildren();
  byId("run-status").textContent = "";
  byId("run-status").classList.remove("error");
  byId("run").disabled = false;
  byId("source-selector").replaceChildren(...data.sources.map((source, index) => {
    const option = make("option", source.label);
    option.value = index;
    return option;
  }));
  showSource();
  showTab(tabs[0], true);
  renderChapters(chapter.id);
}

function format(value) {
  if (Array.isArray(value)) return "(" + value.map(format).join("; ") + ")";
  if (typeof value === "boolean") return value ? "Có" : "Không";
  if (typeof value !== "number") return String(value);
  if (Math.abs(value) < 1e-12) return "0";
  return (Math.abs(value) < 0.0001 ? scientific : number).format(value);
}

function renderTable(model) {
  const frame = make("div", undefined, "table-wrap");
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

function renderGeometry(model) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 390 235");
  svg.setAttribute("role", "img");
  svg.setAttribute("class", "geometry");
  svg.setAttribute("aria-label", "Thuyền ở " + format(model.boat) + ", điểm gần nhất " + format(model.point));
  const [xmin, xmax, ymin, ymax] = model.bounds;
  const x = value => 53 + 32 * value;
  const y = value => 202 - 28 * value;
  function mark(tag, attrs, label) {
    const shape = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) shape.setAttribute(key, value);
    if (label) shape.textContent = label;
    svg.append(shape);
  }
  for (let k = 0; k <= 8; k += 1) mark("line", {x1: x(k), x2: x(k), y1: 27, y2: 202, stroke: "#d9e7f2"});
  for (let k = 0; k <= 6; k += 1) mark("line", {x1: 49, x2: 320, y1: y(k), y2: y(k), stroke: "#d9e7f2"});
  mark("line", {x1: 43, x2: 323, y1: y(0), y2: y(0), stroke: "#557086"});
  mark("line", {x1: x(0), x2: x(0), y1: 25, y2: 211, stroke: "#557086"});
  mark("rect", {x: x(xmin), y: y(ymax), width: x(xmax)-x(xmin), height: y(ymin)-y(ymax), fill: "#cceae6", stroke: "#067467"});
  mark("text", {x: 91, y: 166, fill: "#067467", "font-size": 14}, "Đảo");
  mark("text", {x: 326, y: y(0) + 4, fill: "#4d667e", "font-size": 13}, "x₁");
  mark("text", {x: x(0) - 15, y: 22, fill: "#4d667e", "font-size": 13}, "x₂");
  const [bx, by] = model.boat;
  const [px, py] = model.point;
  mark("line", {x1: x(bx), y1: y(by), x2: x(px), y2: y(py), stroke: "#b2582b", "stroke-width": 2, "stroke-dasharray": "5 4"});
  mark("circle", {cx: x(bx), cy: y(by), r: 6, fill: "#b2582b"});
  mark("rect", {x: x(px) - 4, y: y(py) - 4, width: 8, height: 8, fill: "#067467"});
  mark("text", {x: x(bx) + 9, y: y(by) - 7, fill: "#132c43", "font-size": 14}, "Thuyền " + format(model.boat));
  mark("text", {x: x(px) + 8, y: y(py) + 18, fill: "#132c43", "font-size": 14}, format(model.point));
  return svg;
}

function renderResult(data) {
  const result = byId("run-results");
  result.replaceChildren();
  if (data.metrics) {
    const list = make("dl", undefined, "result-metrics");
    list.append(...data.metrics.map(item => {
      const group = make("div");
      group.append(make("dt", item.label), make("dd", format(item.value)));
      return group;
    }));
    result.append(list);
  }
  if (data.geometry) result.append(renderGeometry(data.geometry));
  for (const model of data.tables || []) result.append(renderTable(model));
  if (data.figure) {
    const image = make("img", undefined, "result-image");
    image.src = data.figure.url;
    image.alt = data.figure.alt;
    result.append(image);
  }
}

function setPresentation(enabled) {
  document.body.classList.toggle("presenting", enabled);
  byId("presentation").setAttribute("aria-pressed", String(enabled));
  byId("presentation").textContent = enabled ? "Thoát trình chiếu" : "Trình chiếu";
}

async function navigate() {
  const version = ++routeVersion;
  const [type, chapterId, slug] = location.hash.slice(1).split("/");
  const chapter = chapters.find(item => item.id === chapterId) || chapters.find(item => item.number === 5) || chapters[0];
  renderCatalog(chapter);
  if (type !== "lesson" || !slug) return;
  try {
    const data = await request(lessonEndpoint(chapterId + "/" + slug));
    if (version === routeVersion) renderLesson(data, chapter);
  } catch (error) {
    if (version === routeVersion) byId("chapter-summary").textContent = error.message;
  }
}

byId("run").addEventListener("click", async () => {
  if (!lesson) return;
  const selection = lesson;
  const button = byId("run");
  const status = byId("run-status");
  button.disabled = true;
  status.classList.remove("error");
  status.textContent = "Đang chạy thuật toán…";
  try {
    const result = await request(lessonEndpoint(selection.id) + "/run", "POST");
    if (lesson === selection) {
      renderResult(result);
      status.textContent = "Đã chạy trên dữ liệu mẫu.";
    }
  } catch (error) {
    if (lesson === selection) {
      status.textContent = error.message;
      status.classList.add("error");
    }
  } finally {
    if (lesson === selection) button.disabled = false;
  }
});

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => showTab(tab));
  tab.addEventListener("keydown", event => {
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const step = event.key === "ArrowRight" ? 1 : -1;
    showTab(tabs[(index + step + tabs.length) % tabs.length], true);
  });
}
byId("see-solution").addEventListener("click", () => showTab(tabs[1], true));
byId("source-selector").addEventListener("change", showSource);
byId("presentation").addEventListener("click", () => setPresentation(!document.body.classList.contains("presenting")));
window.addEventListener("hashchange", () => { if (chapters.length) navigate(); });

request("/api/catalog").then(data => {
  chapters = data;
  if (chapters.length) navigate();
}).catch(error => {
  byId("chapter-summary").textContent = error.message;
});
