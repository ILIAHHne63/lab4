"""Render saved predictions next to a fixed reference in an offline HTML player."""

import json

from lab4_core.network.graph import INPUTS, PARAMETERS, Graph

SOURCE_LABELS = {
    "measurement": "Измерения",
    "simulation": "Численная симуляция",
    "analytic": "Аналитические данные",
    "synthetic": "Синтетические данные",
    "pilot": "Пилотная задача",
}


def _panel(graph, case):
    live = graph.live()
    matrices = []
    for live_only in (True, False):
        matrix, labels = graph.matrix(case["outputs"], live_only=live_only,
                                      parameter_names=case["parameter_names"])
        rows, columns = matrix.nonzero()
        matrices.append(dict(labels=labels, edges=list(zip(rows.tolist(), columns.tolist()))))
    return {
        "formulas": graph.formulas(case["outputs"], parameter_names=case["parameter_names"]),
        "used": [name for i, name in enumerate(INPUTS) if i in live],
        "matrices": matrices,
    }


def _task(case):
    name = case["name"]
    params = case["parameter_names"]
    return dict(name=name, title=case.get("title", name),
                source=SOURCE_LABELS.get(case.get("kind"), ""),
                description=case.get("description", ""), measured=case["inputs"],
                outputs=case["outputs"], parameters=params,
                intervention=[INPUTS[i] for i in case["zero_columns"]],
                masked=sorted(set(INPUTS) - set(case["inputs"])) + list(PARAMETERS[len(params):]),
                reference=_panel(case["reference"], case), runs={})


def _write_board(path, tasks, modes=(), interval_ms=2000):
    payload = json.dumps(dict(tasks=tasks, inputs=INPUTS, modes=modes, interval=interval_ms),
                         ensure_ascii=False).replace("<", r"\u003c")
    path.write_text(_PAGE.replace("__DATA__", payload), encoding="utf-8")
    return path


def write_reference_board(cases, path):
    """Write the task browser using only metadata and reference graphs."""
    return _write_board(path, [_task(case) for case in cases])


def write_slideshow(cases, directory, modes, interval_ms=2000):
    tasks = {case["name"]: _task(case) for case in cases}
    cases_by_name = {case["name"]: case for case in cases}
    for mode in modes:
        folder = directory / mode
        records = sorted((json.loads(path.read_text()) for path in (folder / "evolution").glob("step_*.json")),
                         key=lambda record: record["step"])
        report_path = folder / "predictions.json"
        reports = {item["case"]: item for item in json.loads(report_path.read_text())} if report_path.exists() else {}
        for record in records:
            for item in record["cases"]:
                task = tasks[item["case"]]
                case = cases_by_name[item["case"]]
                data = item["graph"]
                graph = Graph(tuple(map(tuple, data["nodes"])), tuple(data["roots"]))
                run = task["runs"].setdefault(mode, dict(frames=[], test_mse=reports.get(case["name"], {}).get("test_mse")))
                panel = _panel(graph, case)
                panel.update(step=record["step"], distance=item["structure_distance"],
                             metrics=item["metrics"], formulas=item["formulas"])
                run["frames"].append(panel)
    tasks = [task for task in tasks.values() if task["runs"]]
    if not tasks:
        raise ValueError("Нет снимков для слайд-шоу")
    return _write_board(directory / "dashboard.html", tasks, modes, interval_ms)


_PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Эволюция графа · ЛР4</title>
<style>
* {box-sizing:border-box}
body {margin:0; background:#f2f5fa; color:#152743; font:15px system-ui,sans-serif}
main {max-width:1280px; margin:auto; padding:18px}
h1 {font-size:22px; margin:0 0 14px}
h2 {font-size:17px; margin:0}
p {margin:8px 0; line-height:1.45}
.controls,.panel {background:white; border:1px solid #d6e0ec; border-radius:10px; padding:12px}
.controls {display:flex; flex-wrap:wrap; align-items:center; gap:9px; margin-bottom:12px}
button,select {font:inherit; color:inherit; padding:6px 10px; background:#f8fafd;
border:1px solid #afbed2; border-radius:6px}
button {cursor:pointer}
input[type=range] {min-width:80px; flex:1}
.panels {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px}
.reference-only .run-only {display:none}
.reference-only .panels {grid-template-columns:minmax(0,1fr)}
.reference-only #reference svg {max-width:950px}
select {max-width: min(100%, 560px)}
.diagram {overflow:auto; max-height:620px}
svg {display:block; width:100%; min-width:320px}
pre {white-space:pre-wrap; overflow-wrap:anywhere; padding:8px; background:#f5f8fc; font-size:12px}
small,.hint {color:#506482}
.missing {color:#a04328}
table {width:100%; border-collapse:collapse; font-size:13px; margin:0 0 12px; background:white}
td,th {padding:7px; border-bottom:1px solid #d6e0ec; text-align:left}
tr.selected {background:#e2eefb}
@media(max-width:670px) {main {padding:8px} .panel {padding:6px}}
</style>
</head>
<body><main>
<h1 id="heading">Эволюция графа</h1>
<div class="controls">
<label class="run-only">Режим <select id="mode"></select></label>
<label>Задача <select id="task"></select></label>
<label>Вид <select id="view">
<option value="all" selected>Смежность · все вершины</option>
<option value="matrix">Смежность · активные</option><option value="graph">Граф</option></select></label>
<button id="prev" class="run-only" aria-label="Предыдущий кадр">←</button>
<button id="play" class="run-only"></button>
<button id="next" class="run-only" aria-label="Следующий кадр">→</button>
<input id="frame" class="run-only" type="range" min="0" value="0" aria-label="Кадр">
<span id="counter" class="run-only"></span>
</div>
<p id="source" class="hint"></p>
<table class="run-only">
<thead><tr><th>Режим</th><th>Шаг</th><th>D</th><th>MSE (val)</th><th>Рёбра</th><th>KL</th><th>MSE (test)</th></tr></thead>
<tbody id="comparison"></tbody>
</table>
<div class="panels">
<section class="panel run-only">
<h2 id="step"></h2><p id="distance" class="hint"></p>
<div id="prediction" class="diagram"></div><pre id="predictionFormula"></pre>
<p id="used" class="hint"></p>
</section>
<section class="panel">
<h2>Эталон</h2><p class="hint">Фиксированный граф для выбранной задачи</p>
<div id="reference" class="diagram"></div><pre id="referenceFormula"></pre>
</section>
</div>
<p id="availability" class="hint"></p>
<p id="legend" class="hint"></p>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const {tasks, inputs, modes, interval} = JSON.parse(document.getElementById("data").textContent);
const el = id => document.getElementById(id);
const ns = "http://www.w3.org/2000/svg";
const SVG = (parent, tag, attributes = {}, label = "") => {
  const node = document.createElementNS(ns, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.textContent = label;
  parent.append(node);
  return node;
};
for (const [i, task] of tasks.entries()) el("task").add(new Option(task.title, i));
const referenceOnly = modes.length === 0;
if (referenceOnly) {
  document.querySelector("main").classList.add("reference-only");
  el("heading").textContent = "Эталонные графы коллекции";
  el("view").value = "graph";
}
const modeNames = {ce: "Только CE", hybrid: "CE + REINFORCE", rl: "Только REINFORCE"};
const selectedTask = () => tasks[Number(el("task").value)];
const selectedRun = () => selectedTask().runs[el("mode").value];
let frame = 0;
let timer = null;

function nodeColor(label, task) {
  if (task.outputs.includes(label)) return "#7c3db1";
  if (task.masked.includes(label)) return "#a04328";
  if (inputs.includes(label)) return "#155e9e";
  if (task.parameters.includes(label)) return "#805a12";
  return "#1f4e5b";
}

function matrix(svg, data, task) {
  const {labels, edges} = data;
  const cell = 20, margin = 94, size = cell * labels.length;
  svg.setAttribute("viewBox", `0 0 ${margin + size + 8} ${margin + size + 8}`);
  if (labels.length > 20) svg.style.minWidth = "680px";
  SVG(svg, "rect", {x:margin,y:margin,width:size,height:size,fill:"#f3f7fb"});
  for (const [i, label] of labels.entries()) {
    const p = margin + i * cell;
    const mid = p + cell / 2;
    const color = nodeColor(label, task);
    SVG(svg, "text", {x:margin-5,y:mid+4,"text-anchor":"end",fill:color,"font-size":12}, label);
    SVG(svg, "text", {x:mid+3,y:margin-5,transform:`rotate(-65 ${mid+3} ${margin-5})`,
      fill:color,"font-size":12}, label);
    SVG(svg, "path", {d:`M${p} ${margin}v${size} M${margin} ${p}h${size}`,stroke:"#dce5ef",fill:"none"});
  }
  for (const [i,j] of edges) {
    const square = SVG(svg, "rect", {x:margin+j*cell+1,y:margin+i*cell+1,
      width:cell-1,height:cell-1,fill:"#205f9b"});
    SVG(square, "title", {}, `${labels[j]} → ${labels[i]}`);
  }
  const border = margin + (labels.length - task.outputs.length) * cell;
  SVG(svg, "path", {d:`M${margin} ${border}h${size}`,stroke:"#7c3db1","stroke-width":2});
}

function dag(svg, data, task, marker) {
  const {labels, edges} = data;
  const levels = labels.map(() => 0);
  for (const [i,j] of edges) levels[i] = Math.max(levels[i], levels[j] + 1);
  const last = Math.max(...levels);
  const layers = Array.from({length:last + 1}, () => []);
  const points = [];
  labels.forEach((label, i) => layers[task.outputs.includes(label) ? last : levels[i]].push(i));
  const width = Math.max(380, 32 + layers.length * 105);
  const height = Math.max(160, 24 + 44 * Math.max(...layers.map(layer => layer.length)));
  if (width > 540) svg.style.minWidth = width + "px";
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  layers.forEach((layer, depth) => layer.forEach((id, row) => {
    points[id] = [60 + depth * (width - 120) / last, height / 2 + (row - (layer.length - 1) / 2) * 42];
  }));
  const defs = SVG(svg, "defs");
  const arrow = SVG(defs, "marker", {id:marker,markerWidth:8,markerHeight:8,refX:7,refY:4,orient:"auto"});
  SVG(arrow, "path", {d:"M0 0 L8 4 L0 8 Z",fill:"#637d9a"});
  for (const [i,j] of edges) {
    const [x,y] = points[j], [a,b] = points[i];
    const mid = (x + a) / 2;
    const edge = SVG(svg, "path", {d:`M${x+38} ${y} C${mid} ${y} ${mid} ${b} ${a-40} ${b}`,
      stroke:"#637d9a",fill:"none","marker-end":`url(#${marker})`});
    SVG(edge, "title", {}, `${labels[j]} → ${labels[i]}`);
  }
  labels.forEach((label, i) => {
    const [x,y] = points[i];
    const color = nodeColor(label, task);
    SVG(svg, "rect", {x:x-38,y:y-14,width:76,height:28,rx:6,fill:"#f5f8fc",stroke:color});
    SVG(svg, "text", {x,y:y+4,"text-anchor":"middle",fill:color,"font-size":12}, label);
  });
}

function draw(id, panel, task, view) {
  const holder = el(id);
  holder.replaceChildren();
  const svg = SVG(holder, "svg", {role:"img","aria-label":view === "graph" ? "Вычислительный граф" : "Матрица смежности"});
  if (view === "graph") dag(svg, panel.matrices[0], task, id + "Arrow");
  else matrix(svg, panel.matrices[view === "all" ? 1 : 0], task);
  el(id + "Formula").textContent = panel.formulas.join("\n");
}

const metric = value => value == null ? "—" : Number(value).toPrecision(4);
function drawComparison(task) {
  const body = el("comparison");
  body.replaceChildren();
  for (const mode of modes.filter(name => task.runs[name])) {
    const run = task.runs[mode], last = run.frames.at(-1), m = last.metrics;
    const row = body.insertRow();
    row.className = mode === el("mode").value ? "selected" : "";
    for (const value of [modeNames[mode], last.step, metric(last.distance), metric(m.mse),
                          m.edges ?? "—", metric(m.kl), metric(run.test_mse)])
      row.insertCell().textContent = value;
  }
}
function selectModes() {
  const picker = el("mode"), previous = picker.value;
  picker.replaceChildren();
  for (const mode of modes.filter(name => selectedTask().runs[name]))
    picker.add(new Option(modeNames[mode], mode));
  if (selectedTask().runs[previous]) picker.value = previous;
}
function render(refreshReference = false) {
  const task = selectedTask();
  const view = el("view").value;
  if (refreshReference) {
    el("source").textContent = [task.source, task.description].filter(Boolean).join(" · ");
    draw("reference", task.reference, task, view);
    el("availability").textContent = "Входы: " + task.measured.join(", ") +
      ". Параметры: " + (task.parameters.join(", ") || "нет") +
      ". Зануляемые столбцы: " + (task.intervention.join(", ") || "нет") + ".";
    el("legend").textContent = view === "graph" ? "Синий — вход, охра — параметр, фиолетовый — выход."
      : "Столбец — источник, строка — получатель. Коричневые подписи отмечают замаскированные входы и слоты. Фиолетовая линия отделяет выходы.";
  }
  if (referenceOnly) return;
  const frames = selectedRun().frames;
  const current = frames[frame];
  el("step").textContent = current.step === 0 ? "Прогноз до обучения · шаг 0" : "Прогноз · шаг " + current.step;
  const m = current.metrics;
  el("distance").textContent = "D " + metric(current.distance) +
    (m.valid ? " · J " + metric(m.J) + " · MSE (val) " + metric(m.mse) +
      " · рёбра " + m.edges + " · KL " + metric(m.kl) : " · " + (m.reason || "оценка недоступна"));
  el("frame").max = frames.length - 1;
  el("frame").value = frame;
  el("counter").textContent = (frame + 1) + " / " + frames.length;
  draw("prediction", current, task, view);
  if (refreshReference) drawComparison(task);
  el("used").textContent = "Входы в активном графе: " + (current.used.join(", ") || "нет") + ".";
}
function advance(delta) {
  const n = selectedRun().frames.length;
  frame = (frame + delta + n) % n;
  render();
}
function setPlayback(playing) {
  clearInterval(timer);
  timer = playing ? setInterval(() => advance(1), interval) : null;
  el("play").textContent = playing ? "Пауза" : "Воспроизвести";
}
el("play").onclick = () => setPlayback(timer === null);
el("prev").onclick = () => { setPlayback(false); advance(-1); };
el("next").onclick = () => { setPlayback(false); advance(1); };
el("frame").oninput = (event) => { setPlayback(false); frame = Number(event.target.value); render(); };
el("task").onchange = () => { frame = 0; selectModes(); render(true); };
el("mode").onchange = () => {
  frame = Math.min(frame, selectedRun().frames.length - 1);
  render(true);
};
el("view").onchange = () => render(true);
if (!referenceOnly) selectModes();
render(true);
if (!referenceOnly) setPlayback(true);
</script>
</body></html>
"""
