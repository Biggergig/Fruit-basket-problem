"""Write an interactive HTML visualization of what each algorithm picks for one test case.

Usage:
    python3 visualize_greedy.py "[[25, 15, 0], [20, 15, 0], ...]" NAME

The case is a list of NUM_BASKETS [A, B, C] baskets, in the same format that
fruit_basket_gen_tests.py prints. The HTML file is written to fruit_basket_cases/case_NAME.html.

In the page, choose an algorithm at the top (outlined green if its selection is valid, red if
not), then scrub the timeline to replay its picks. Click any basket to branch off
into manual mode from the current step, then click baskets to add or remove them.
"Back to timeline" returns to the step you branched from.
"""
import ast
import json
import os
import sys

from algorithms import ALGORITHMS, MAX_SELECTED
from fruit_basket_gen_tests import Baskets

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fruit_basket_cases")


DEFAULT_ALGORITHM = "greedy_normalized"


def build_data(b, name):
    algos = []
    for algo_name, algo in ALGORITHMS:
        order = []
        ok, reason = b.check(algo(b, order))
        algos.append({"name": algo_name, "order": order, "ok": ok, "reason": reason})
    names = [a["name"] for a in algos]
    return {"name": name, "baskets": b.baskets, "algos": algos,
            "default": names.index(DEFAULT_ALGORITHM) if DEFAULT_ALGORITHM in names else 0,
            "start": [(t + 1) // 2 for t in (b.total_a, b.total_b, b.total_c)],
            "totals": [b.total_a, b.total_b, b.total_c], "limit": MAX_SELECTED}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    baskets = [list(bk) for bk in ast.literal_eval(sys.argv[1])]
    name = sys.argv[2].removesuffix(".html")
    data = build_data(Baskets(baskets), name)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"case_{name}.html")
    with open(path, "w") as fh:
        fh.write(HTML.replace("__DATA__", json.dumps(data)))

    for a in data["algos"]:
        result = "valid" if a["ok"] else f"invalid ({a['reason']})"
        print(f"{a['name']} picked {len(a['order'])} baskets: {result}")
    print(f"Wrote {path}")


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Greedy basket picks</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10); --wash: rgba(11,11,11,0.05);
  --a: #2a78d6; --b: #eb6834; --c: #1baf7a;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --wash: rgba(255,255,255,0.06);
    --a: #3987e5; --b: #d95926; --c: #199e70;
  }
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
.header { display: flex; align-items: baseline; gap: 12px; }
.header button { margin-left: auto; }
body { margin: 0; }
.viz-root { background: var(--page); color: var(--ink); min-height: 100vh; padding: 20px 24px 40px;
  font: 13px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { font-size: 18px; margin: 0 0 4px; }
.sub { color: var(--ink2); margin-bottom: 16px; }
.num { font-variant-numeric: tabular-nums; }
.panel { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.row { display: grid; grid-template-columns: 1fr 360px; gap: 16px; margin-bottom: 16px; }
.panel h2 { font-size: 12px; font-weight: 600; color: var(--ink2); margin: 0 0 10px;
  text-transform: uppercase; letter-spacing: .04em; }

/* Controls + timeline */
.controls { display: flex; align-items: center; gap: 8px; margin-bottom: 10px; }
button, select { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--border);
  border-radius: 6px; padding: 5px 10px; cursor: pointer; }
button:hover:not(:disabled) { background: var(--wash); }
button:disabled, select:disabled, input:disabled { opacity: .4; cursor: default; }
.timeline { flex: 1; position: relative; padding-top: 14px; }
.timeline input { width: 100%; margin: 0; accent-color: var(--ink2); }
.limit-tick { position: absolute; top: 0; font-size: 10px; color: var(--muted); transform: translateX(-50%);
  white-space: nowrap; }
.limit-tick::after { content: ""; position: absolute; left: 50%; top: 13px; width: 1px; height: 18px;
  border-left: 1px dashed var(--muted); }
.step-label { min-width: 170px; text-align: right; }
.banner { display: flex; align-items: center; gap: 12px; padding: 8px 12px; margin-bottom: 16px;
  border: 1px dashed var(--ink2); border-radius: 8px; color: var(--ink2); }
.banner b { color: var(--ink); }
.banner button { margin-left: auto; }
.hint { color: var(--muted); margin-bottom: 16px; }
.algos { display: flex; gap: 8px; margin-bottom: 14px; }
.algo { border: 2px solid var(--status); font-weight: 500; }
.algo.ok { --status: #0ca30c; }
.algo.bad { --status: #d03b3b; }
.algo.active, .algo.active:hover:not(:disabled) { background: var(--status); color: #ffffff; }

/* Need bars */
.need { display: grid; grid-template-columns: 18px 1fr 110px; align-items: center; gap: 8px; margin: 6px 0; }
.need .track { height: 14px; background: var(--wash); border-radius: 4px; overflow: hidden; }
.need .fill { height: 100%; border-radius: 0 4px 4px 0; transition: width .35s ease; }
.need .val { text-align: right; color: var(--ink2); }

/* Basket grid */
.grid { display: grid; grid-template-columns: repeat(20, 1fr); gap: 6px; }
.card { position: relative; border: 1px solid var(--border); border-radius: 6px; padding: 4px 4px 3px;
  background: var(--surface); transition: background .3s, opacity .3s, box-shadow .3s; cursor: pointer; }
.card:hover { border-color: var(--ink2); }
.card .idx { font-size: 9px; color: var(--muted); display: flex; justify-content: space-between; }
.card .bars { display: flex; align-items: flex-end; gap: 2px; height: 34px; margin: 2px 0 3px; }
.card .bar { flex: 1; border-radius: 2px 2px 0 0; min-height: 1px; }
.card .value { height: 4px; background: var(--wash); border-radius: 2px; overflow: hidden; }
.card .value div { height: 100%; background: var(--ink2); transition: width .35s ease; }
.card.selected { background: var(--wash); }
.card.selected .bars { opacity: .45; }
.card.selected .pick { color: var(--ink); font-weight: 600; }
.card.mine .pick { text-decoration: underline; }
.card.next { box-shadow: 0 0 0 2px var(--ink); border-color: transparent; }
.card.just { animation: pulse .6s ease; }
@keyframes pulse { 0% { transform: scale(1.18); } 100% { transform: scale(1); } }
.legend { display: flex; gap: 14px; color: var(--ink2); margin-bottom: 10px; flex-wrap: wrap; }
.legend span { display: inline-flex; align-items: center; gap: 5px; }
.chip { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.chip.ring { background: none; box-shadow: 0 0 0 2px var(--ink); }
.chip.wash { background: var(--wash); border: 1px solid var(--border); }
.chip.line { width: 16px; height: 0; border-top: 2px solid var(--ink2); border-radius: 0; }
.chip.dash { width: 16px; height: 0; border-top: 2px dashed var(--ink2); border-radius: 0; }

/* Progress chart + log */
svg text { fill: var(--muted); font-size: 10px; }
.log-scroll { max-height: 236px; overflow-y: auto; }
.log table { width: 100%; border-collapse: collapse; }
.log th { text-align: left; color: var(--muted); font-weight: 500; position: sticky; top: 0; background: var(--surface); }
.log td, .log th { padding: 3px 6px; }
.log tr.cur td { background: var(--wash); font-weight: 600; }
.log tbody tr.jump { cursor: pointer; }
.detail { color: var(--ink2); min-height: 40px; }
.detail b { color: var(--ink); }
.tip { position: fixed; pointer-events: none; background: var(--surface); color: var(--ink);
  border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 12px;
  box-shadow: 0 4px 14px rgba(0,0,0,.15); display: none; z-index: 10; }
</style>
</head>
<body>
<div class="viz-root">
  <div class="header"><h1 id="title"></h1><button id="copy" title="Copy the case as a list of lists">Copy case</button></div>
  <div class="sub num" id="sub"></div>
  <div class="algos" id="algos"></div>

  <div class="controls">
    <button id="prev" title="Previous step (←)">◀</button>
    <button id="play" title="Play / pause (space)">Play</button>
    <button id="next" title="Next step (→)">▶</button>
    <select id="speed" title="Playback speed">
      <option value="900">Slow</option><option value="450" selected>Normal</option><option value="150">Fast</option>
    </select>
    <div class="timeline"><span class="limit-tick" id="limitTick">51</span><input type="range" id="slider" min="0" step="1"></div>
    <div class="step-label num" id="stepLabel"></div>
  </div>
  <div class="hint" id="hint">Click a basket to branch out manually from this step.</div>
  <div class="banner" id="banner" hidden>
    <span>Manual mode: branched from <b id="branchAlgo"></b> step <b id="branchStep"></b>. Click baskets to add or remove them.</span>
    <button id="back">Back to timeline</button>
  </div>

  <div class="row">
    <div class="panel">
      <h2>Baskets</h2>
      <div class="legend">
        <span><i class="chip" style="background:var(--a)"></i>A</span>
        <span><i class="chip" style="background:var(--b)"></i>B</span>
        <span><i class="chip" style="background:var(--c)"></i>C</span>
        <span><i class="chip wash"></i>selected (number = pick order, underlined = picked by you)</span>
        <span><i class="chip ring"></i>algorithm's next pick</span>
        <span>gray bar = algorithm's value now (scaled to the current max)</span>
      </div>
      <div class="grid" id="grid"></div>
    </div>
    <div class="panel">
      <h2>Need covered</h2>
      <div id="needs"></div>
      <h2 style="margin-top:16px" id="detailTitle">Next pick</h2>
      <div class="detail num" id="detail"></div>
    </div>
  </div>

  <div class="row">
    <div class="panel">
      <h2>Fraction of starting need covered, by baskets picked</h2>
      <div class="legend">
        <span><i class="chip" style="background:var(--a)"></i>A</span>
        <span><i class="chip" style="background:var(--b)"></i>B</span>
        <span><i class="chip" style="background:var(--c)"></i>C</span>
        <span><i class="chip line"></i><span id="algoLegend"></span></span>
        <span id="dashLegend" hidden><i class="chip dash"></i>your picks</span>
      </div>
      <svg id="chart" width="100%" height="240"></svg>
    </div>
    <div class="panel log">
      <h2>Pick log</h2>
      <div class="log-scroll"><table class="num"><thead><tr><th>#</th><th>basket</th><th>[A, B, C]</th><th>value</th><th>by</th></tr></thead>
      <tbody id="log"></tbody></table></div>
    </div>
  </div>
  <div class="tip num" id="tip"></div>
</div>

<script>
const D = __DATA__;
const N = D.baskets.length, F = ["A", "B", "C"], COL = ["var(--a)", "var(--b)", "var(--c)"];
const $ = id => document.getElementById(id);
const fruitMax = [0, 1, 2].map(k => Math.max(1, ...D.baskets.map(b => b[k])));

// Each algorithm's basket value given the remaining need, mirroring algorithms.py; each picks the
// highest value next, ties to the lower index. Values are exact integers; scale(need) is the display
// divisor. Normalized greedy divides each fruit by its starting need, so like algorithms.py it
// scales by the product of the starting needs (a need of 0 contributes 0; divisor 1).
const divisors = need => need.map(x => x || 1);
const weights = d => [d[1] * d[2], d[0] * d[2], d[0] * d[1]];
const product = d => d[0] * d[1] * d[2];
const START = divisors(D.start);
const capped = (b, need, w) => b.reduce((v, x, k) => v + Math.min(x, need[k]) * w[k], 0);
const VALUES = {
  gluttony: {value: b => b[0] + b[1] + b[2], scale: () => 1},
  greedy: {value: (b, need) => capped(b, need, [1, 1, 1]), scale: () => 1},
  greedy_normalized: {value: (b, need) => capped(b, need, weights(START)), scale: () => product(START)},
  // float, computed in the same order as algorithms._greedy_remaining: normalized amount times unfilled fraction
  greedy_remaining: {value: (b, need) => b.reduce((v, x, k) => v + (Math.min(x, need[k]) * need[k]) / (START[k] * START[k]), 0),
                     scale: () => 1},
};
let A, V, K, algoWalk;   // selected algorithm, its value rule, its pick count, and its replay
const valueInt = (b, need) => V.value(b, need);
const fmt = (v, need) => (Math.round(v / V.scale(need) * 1000) / 1000).toString();

// Replay a pick sequence: needs[j] = remaining need after j picks, vals[j] = value of pick j+1 when picked.
function walk(seq) {
  let need = D.start.slice();
  const needs = [need], vals = [];
  for (const i of seq) {
    vals.push(valueInt(D.baskets[i], need));
    need = need.map((n, k) => Math.max(0, n - D.baskets[i][k]));
    needs.push(need);
  }
  return {needs, vals};
}
const coveredOf = need => need.map((n, k) => D.start[k] ? 1 - n / D.start[k] : 1);

// State: timeline mode shows the algorithm's first t picks; manual mode shows the user's own sequence.
let mode = "timeline", t = 0, branchT = 0, manual = [], timer = null;
const seqNow = () => mode === "timeline" ? A.order.slice(0, t) : manual;

// Algorithm buttons: outline = whether its selection is valid; fill = the one shown.
$("algos").innerHTML = D.algos.map((a, i) => `<button class="algo ${a.ok ? "ok" : "bad"}" data-i="${i}"
  title="${a.name}: ${a.order.length} baskets, ${a.ok ? "valid" : "invalid (" + a.reason + ")"}">${a.ok ? "✓" : "✗"} ${a.name}</button>`).join("");
$("algos").addEventListener("click", e => { const btn = e.target.closest("button"); if (btn) setAlgo(+btn.dataset.i); });
function setAlgo(i) {
  stop();
  A = D.algos[i]; V = VALUES[A.name] || {value: () => 0, scale: () => 1};
  K = A.order.length; algoWalk = walk(A.order);
  mode = "timeline"; t = 0; manual = [];
  document.querySelectorAll(".algo").forEach((btn, j) => btn.classList.toggle("active", j === i));
  $("sub").textContent = `Totals A=${D.totals[0]} B=${D.totals[1]} C=${D.totals[2]} · starting need [${D.start.join(", ")}] · ` +
    `${A.name} picked ${K} baskets: ` + (A.ok ? "valid" : `invalid (${A.reason})`);
  $("algoLegend").textContent = A.name;
  $("slider").max = K;
  $("limitTick").style.left = `${100 * Math.min(D.limit, K) / Math.max(K, 1)}%`;
  $("limitTick").style.display = K > D.limit ? "" : "none";
  render();
}

document.title = D.name;
$("title").textContent = D.name;
const caseText = "[" + D.baskets.map(b => "[" + b.join(", ") + "]").join(", ") + "]";
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText(caseText); }
  catch {  // fallback when the clipboard API is unavailable
    const ta = document.createElement("textarea"); ta.value = caseText; document.body.appendChild(ta);
    ta.select(); document.execCommand("copy"); ta.remove();
  }
  $("copy").textContent = "Copied"; setTimeout(() => $("copy").textContent = "Copy case", 1200);
};

// Basket cards
const cards = D.baskets.map((b, i) => {
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = `<div class="idx"><span>${i}</span><span class="pick"></span></div>
    <div class="bars">${b.map((x, k) => `<div class="bar" style="background:${COL[k]};height:${100 * x / fruitMax[k]}%"></div>`).join("")}</div>
    <div class="value"><div></div></div>`;
  el.addEventListener("mousemove", e => showTip(e, i));
  el.addEventListener("mouseleave", () => $("tip").style.display = "none");
  el.addEventListener("click", () => toggle(i));
  $("grid").appendChild(el);
  return el;
});

function showTip(e, i) {
  const seq = seqNow(), pos = seq.indexOf(i), b = D.baskets[i], tip = $("tip");
  const need = walk(seq).needs[seq.length];
  tip.innerHTML = `<b>Basket ${i}</b><br>A ${b[0]} · B ${b[1]} · C ${b[2]}<br>` +
    (pos >= 0 ? `selected at pick ${pos + 1}` : `value now: ${fmt(valueInt(b, need), need)}`) +
    `<br><span style="color:var(--muted)">click to ${pos >= 0 && mode === "manual" ? "remove" : "add"}${mode === "timeline" ? " (starts manual mode)" : ""}</span>`;
  tip.style.display = "block";
  tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = (e.clientY + 14) + "px";
}

// Manual mode
function toggle(i) {
  if (mode === "timeline") {
    stop();
    mode = "manual"; branchT = t; manual = A.order.slice(0, t);
    if (manual.includes(i)) { render(); return; }   // clicking an already-picked basket just branches
  }
  const prevLen = manual.length, pos = manual.indexOf(i);
  if (pos >= 0) manual.splice(pos, 1); else manual.push(i);
  render(prevLen);
}
function backToTimeline() { mode = "timeline"; t = branchT; manual = []; render(); }

// Need bars
$("needs").innerHTML = F.map((f, k) => `<div class="need"><b>${f}</b><div class="track"><div class="fill" id="nf${k}" style="background:${COL[k]}"></div></div><span class="val" id="nv${k}"></span></div>`).join("");

// Progress chart
const svg = $("chart"), NS = "http://www.w3.org/2000/svg";
function el(tag, attrs) { const e = document.createElementNS(NS, tag); for (const a in attrs) e.setAttribute(a, attrs[a]); svg.appendChild(e); return e; }
function drawChart(seq, st) {
  svg.innerHTML = "";
  const xMax = Math.max(K, D.limit, seq.length) + 1;
  const Wd = svg.clientWidth, H = 240, L = 36, R = 12, T = 10, B = 24;
  const X = s => L + (Wd - L - R) * s / xMax, Y = v => T + (H - T - B) * (1 - v);
  [0, .25, .5, .75, 1].forEach(v => { el("line", {x1: L, x2: Wd - R, y1: Y(v), y2: Y(v), stroke: "var(--grid)"}); el("text", {x: L - 6, y: Y(v) + 3, "text-anchor": "end"}).textContent = v * 100 + "%"; });
  for (let s = 0; s <= xMax; s += 10) el("text", {x: X(s), y: H - 6, "text-anchor": "middle"}).textContent = s;
  el("line", {x1: X(D.limit), x2: X(D.limit), y1: T, y2: H - B, stroke: "var(--muted)", "stroke-dasharray": "4 3"});
  el("text", {x: X(D.limit) - 4, y: H - B - 6, "text-anchor": "end"}).textContent = D.limit + " baskets";
  const line = (needs, k, dashed) => el("polyline", {points: needs.map((n, s) => `${X(s)},${Y(coveredOf(n)[k])}`).join(" "),
    fill: "none", stroke: COL[k], "stroke-width": 2, "stroke-linejoin": "round",
    ...(dashed ? {"stroke-dasharray": "5 4"} : {opacity: mode === "manual" ? .35 : 1})});
  [0, 1, 2].forEach(k => line(algoWalk.needs, k, false));
  if (mode === "manual") [0, 1, 2].forEach(k => line(st.needs, k, true));
  el("line", {x1: X(seq.length), x2: X(seq.length), y1: T, y2: H - B, stroke: "var(--ink2)", "stroke-width": 1});
  const cov = coveredOf(st.needs[seq.length]);
  [0, 1, 2].forEach(k => el("circle", {cx: X(seq.length), cy: Y(cov[k]), r: 4, fill: COL[k], stroke: "var(--surface)", "stroke-width": 2}));
  if (mode === "timeline") {
    const hit = el("rect", {x: L, y: T, width: Wd - L - R, height: H - T - B, fill: "transparent", style: "cursor:pointer"});
    hit.addEventListener("click", e => { const r = svg.getBoundingClientRect(); go(Math.round((e.clientX - r.left - L) / (Wd - L - R) * xMax)); });
  }
}

// Render the current state. prevLen is the previous sequence length, used for the pick animation.
function render(prevLen = -1) {
  const seq = seqNow(), st = walk(seq), need = st.needs[seq.length], covered = need.every(n => n === 0);
  // Timeline: the run ends after the algorithm's own picks (gluttony always picks 51).
  // Manual: the run ends once every need is covered.
  const done = mode === "timeline" ? t >= K : covered;
  const pos = new Map(seq.map((i, j) => [i, j + 1]));
  const vals = D.baskets.map((b, i) => pos.has(i) ? 0 : valueInt(b, need));

  // The algorithm's next pick from this state: highest value, ties to the lower index.
  let next = -1;
  if (!done) vals.forEach((v, i) => { if (!pos.has(i) && (next < 0 || v > vals[next])) next = i; });
  if (mode === "timeline" && next !== (t < K ? A.order[t] : -1)) console.warn(`page argmax disagrees with ${A.name} at step`, t);
  const maxV = Math.max(1, ...vals);

  // In manual mode, a pick counts as the algorithm's while it still matches its order from the start.
  let agree = 0;
  while (agree < seq.length && agree < branchT && seq[agree] === A.order[agree]) agree++;
  const byAlgo = j => mode === "timeline" || j < agree;

  cards.forEach((c, i) => {
    const p = pos.get(i);
    c.classList.toggle("selected", !!p);
    c.classList.toggle("mine", !!p && !byAlgo(p - 1));
    c.classList.toggle("next", i === next);
    c.querySelector(".pick").textContent = p || "";
    c.querySelector(".value div").style.width = p ? "0%" : (100 * vals[i] / maxV) + "%";
    if (seq.length === prevLen + 1 && i === seq[seq.length - 1]) { c.classList.remove("just"); void c.offsetWidth; c.classList.add("just"); }
  });

  const cov = coveredOf(need);
  [0, 1, 2].forEach(k => {
    $("nf" + k).style.width = (100 * cov[k]) + "%";
    $("nv" + k).textContent = `${D.start[k] - need[k]} / ${D.start[k]}`;
  });

  const n = seq.length, over = n > D.limit;
  $("detailTitle").textContent = done ? "Result" : mode === "timeline" ? "Next pick" : `${A.name} would pick next`;
  if (!done) {
    const b = D.baskets[next], after = need.map((x, k) => Math.max(0, x - b[k]));
    $("detail").innerHTML = `Pick ${n + 1}: <b>basket ${next}</b> [${b.join(", ")}], value <b>${fmt(vals[next], need)}</b><br>` +
      `need [${need.join(", ")}] → [${after.join(", ")}]`;
  } else if (mode === "timeline") {
    $("detail").innerHTML = `${A.name} picked <b>${K}</b> baskets: <b>${A.ok ? "valid" : "invalid"}</b>` +
      (A.ok ? "" : ` (${A.reason})`);
  } else {
    $("detail").innerHTML = `All needs covered with <b>${n}</b> baskets: <b>${over ? "invalid" : "valid"}</b>` +
      (over ? ` (more than ${D.limit})` : "");
  }

  // Controls and mode UI
  const manualMode = mode === "manual";
  ["prev", "play", "next", "speed", "slider"].forEach(id => $(id).disabled = manualMode);
  $("banner").hidden = !manualMode; $("hint").hidden = manualMode; $("dashLegend").hidden = !manualMode;
  $("branchStep").textContent = branchT;
  $("branchAlgo").textContent = A.name;
  $("slider").value = manualMode ? branchT : t;
  $("stepLabel").textContent = (manualMode ? `${n} picked (manual)` : `${t} / ${K} picked`) + (over ? ` (over ${D.limit})` : "");

  // Pick log: the algorithm's full order in timeline mode, the current sequence in manual mode.
  const rows = manualMode ? seq : A.order, rw = manualMode ? st : algoWalk;
  $("log").innerHTML = rows.map((i, j) => `<tr class="${manualMode ? "" : "jump"}${!manualMode && j + 1 === t || manualMode && j + 1 === n ? " cur" : ""}" data-step="${j + 1}">` +
    `<td>${j + 1}</td><td>${i}</td><td>[${D.baskets[i].join(", ")}]</td><td>${fmt(rw.vals[j], rw.needs[j])}</td><td>${byAlgo(j) ? A.name : "you"}</td></tr>`).join("");
  const cur = document.querySelector("#log tr.cur");
  if (cur) cur.scrollIntoView({block: "nearest"});

  drawChart(seq, st);
}
$("log").addEventListener("click", e => { const r = e.target.closest("tr.jump"); if (r) go(+r.dataset.step); });

// Timeline playback
function go(s) { if (mode !== "timeline") return; const prev = t; t = Math.max(0, Math.min(K, s)); render(prev); }
function stop() { clearInterval(timer); timer = null; $("play").textContent = "Play"; }
function play() {
  if (t >= K) go(0);
  $("play").textContent = "Pause";
  timer = setInterval(() => { if (t >= K) stop(); else go(t + 1); }, +$("speed").value);
}

$("slider").addEventListener("input", e => { stop(); go(+e.target.value); });
$("prev").onclick = () => { stop(); go(t - 1); };
$("next").onclick = () => { stop(); go(t + 1); };
$("play").onclick = () => timer ? stop() : play();
$("speed").onchange = () => { if (timer) { stop(); play(); } };
$("back").onclick = backToTimeline;
document.addEventListener("keydown", e => {
  if (mode === "manual") { if (e.key === "Escape") backToTimeline(); return; }
  if (e.key === "ArrowRight") { stop(); go(t + 1); }
  else if (e.key === "ArrowLeft") { stop(); go(t - 1); }
  else if (e.key === " ") { e.preventDefault(); timer ? stop() : play(); }
});
addEventListener("resize", () => render());
setAlgo(D.default);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
