"""Build resnet_dashboard.html from runs/resnet-seq/stages.json (written after every stage).

Usage: uv run python make_resnet_dashboard.py [--run resnet-seq]
"""

from __future__ import annotations

import argparse
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

PAGE = """<!doctype html>
<meta name="claude:viewport-fit-sides" content="cover">
<title>ResNet-18 Block Replacement</title>
<style>
:root {
  --bg: #f7f6f2; --panel: #ffffff; --fg: #1e2320; --muted: #5f6a64; --rule: #dcdfd9;
  --accent: #2b6cb0; --teacher: #7a6a9a; --warn: #b5651d; --good: #2f7d4a;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #12160f; --panel: #1b211a; --fg: #e8ece4; --muted: #9aa69c; --rule: #2e3a2f;
    --accent: #6aa7e6; --teacher: #b7a8d8; --warn: #e89a55; --good: #6fc08a; color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #12160f; --panel: #1b211a; --fg: #e8ece4; --muted: #9aa69c; --rule: #2e3a2f;
  --accent: #6aa7e6; --teacher: #b7a8d8; --warn: #e89a55; --good: #6fc08a; color-scheme: dark;
}
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 15px/1.5 Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 20px 48px; }
main { max-width: 960px; margin: 0 auto; display: grid; gap: 18px; }
h1, h2 { font-family: "Space Grotesk", Inter, system-ui, sans-serif; margin: 0; text-wrap: balance; }
h1 { font-size: 1.7rem; } h2 { font-size: 1.05rem; }
.eyebrow { font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }
.muted { color: var(--muted); }
.panel { background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 16px; min-width: 0; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
.kpi .label { font-size: .72rem; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
.kpi .value { font-size: 1.25rem; font-weight: 600; font-variant-numeric: tabular-nums; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: .85rem; }
th, td { text-align: right; padding: 6px 8px; border-bottom: 1px solid var(--rule); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 500; font-size: .72rem; text-transform: uppercase; letter-spacing: .04em; }
td.num { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; font-variant-numeric: tabular-nums; }
svg { width: 100%; height: auto; display: block; }
.legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: .8rem; color: var(--muted); margin-top: 6px; }
.legend i { display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 6px; border-radius: 2px; }
ul.plain { margin: 0; padding-left: 18px; } ul.plain li { margin: 4px 0; }
</style>
<main>
  <header>
    <div class="eyebrow">ResNet-18 · sequential back-to-front · TSK residual branches</div>
    <h1>ResNet-18 Block Replacement</h1>
    <p class="muted" id="status"></p>
  </header>
  <section class="panel"><div class="kpis" id="kpis"></div></section>
  <section class="panel">
    <h2>Top-1 on the held-out half, after each stage</h2>
    <p class="muted" style="margin:4px 0 8px;font-size:.85rem">Blocks are replaced from the last (layer4.1) back to the first (layer1.0). Dashed line: teacher 100-class top-1.</p>
    <div id="chart"></div>
    <div class="legend"><span><i style="background:var(--teacher)"></i>teacher</span><span id="legend" style="display:contents"></span></div>
  </section>
  <section class="panel">
    <h2>Stages</h2>
    <div class="table-wrap" style="margin-top:8px"><table>
      <thead><tr><th>order</th><th>stage</th><th>fuzzy params</th><th>teacher branch params</th><th>held branch CKA</th><th>held branch rel. MSE</th><th>top-1</th><th>drop</th><th>agreement</th></tr></thead>
      <tbody id="rows"></tbody>
    </table></div>
  </section>
  <section class="panel">
    <h2>What is replaced and what is not</h2>
    <ul class="plain" style="margin-top:8px">
      <li><strong>Replaced:</strong> the residual branch of each of the eight BasicBlocks, as a TSK block over the 3×3 patch (dense consequents, K rules).</li>
      <li><strong>Kept:</strong> stem conv and batch norm (linear at inference), every block's shortcut, average pooling, and the restricted 100-class head. The ReLU and max-pool have no parameters.</li>
      <li><strong>Fitting:</strong> teacher activations only, no labels. The held-out half is from the same downloaded test split, so this is not a clean split. Results are one seed.</li>
    </ul>
  </section>
</main>
<script id="data" type="application/json">/*DATA*/null</script>
<script>
const D = JSON.parse(document.getElementById("data").textContent || "null");
const NS = "http://www.w3.org/2000/svg";
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (x, d = 3) => (x === null || x === undefined) ? "—" : Number(x).toFixed(d);
const el = (tag, attrs = {}, text) => { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; return n; };
function render(d) {
  const series = d.series || [];
  const T = d.teacher_top1;
  const n = d.n_blocks || 8;
  const colors = [css("--accent"), css("--warn")];
  const all = series.flatMap(s => s.stages);
  const last = all.length ? series.map(s => s.stages[s.stages.length - 1]).filter(Boolean) : [];
  document.getElementById("status").textContent = series.map(s => `${s.label}: ${s.stages.length} of ${n}`).join(" · ");
  const kpis = [["Teacher top-1", fmt(T, 4)]];
  for (const s of series) {
    const l = s.stages[s.stages.length - 1];
    kpis.push([s.label + " final top-1", l ? fmt(l.top1, 4) : "—"]);
  }
  document.getElementById("kpis").replaceChildren(...kpis.map(([l, v]) => { const div = document.createElement("div"); div.className = "kpi"; div.innerHTML = '<div class="label"></div><div class="value"></div>'; div.children[0].textContent = l; div.children[1].textContent = v; return div; }));
  const W = 620, H = 260, m = { l: 52, r: 16, t: 12, b: 28 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const ys = all.map(r => r.top1).concat([T]);
  let y0 = Math.max(0, Math.min(...ys) - 0.03), y1 = Math.max(...ys) + 0.02;
  const X = s => m.l + (s - 1) / (n - 1) * pw, Y = v => m.t + (1 - (v - y0) / (y1 - y0)) * ph;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "top-1 after each stage, by replacement order" });
  for (let i = 0; i <= 4; i++) { const v = y0 + (y1 - y0) * i / 4, yy = Y(v); svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: yy, y2: yy, stroke: css("--rule") })); svg.appendChild(el("text", { x: m.l - 6, y: yy + 4, "text-anchor": "end", fill: css("--muted"), "font-size": 11 }, v.toFixed(2))); }
  for (let s = 1; s <= n; s++) svg.appendChild(el("text", { x: X(s), y: H - 8, "text-anchor": "middle", fill: css("--muted"), "font-size": 11 }, s));
  svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: Y(T), y2: Y(T), stroke: css("--teacher"), "stroke-dasharray": "5 4", "stroke-width": 2 }));
  series.forEach((s, i) => {
    if (!s.stages.length) return;
    const c = colors[i % colors.length];
    svg.appendChild(el("polyline", { points: s.stages.map(r => `${X(r.stage)},${Y(r.top1)}`).join(" "), fill: "none", stroke: c, "stroke-width": 2.5, "stroke-linejoin": "round" }));
    for (const r of s.stages) svg.appendChild(el("circle", { cx: X(r.stage), cy: Y(r.top1), r: 4, fill: c }));
  });
  document.getElementById("chart").replaceChildren(svg);
  const leg = document.getElementById("legend");
  leg.replaceChildren(...series.map((s, i) => { const sp = document.createElement("span"); const ic = document.createElement("i"); ic.style.background = colors[i % colors.length]; sp.appendChild(ic); sp.appendChild(document.createTextNode(s.label)); return sp; }));
  const rows = [];
  for (const s of series) for (const r of s.stages) rows.push([s.label, r]);
  document.getElementById("rows").replaceChildren(...rows.map(([lab, r]) => {
    const tr = document.createElement("tr");
    const cells = [lab, `${r.stage}. ${r.name}`, r.params.toLocaleString(), r.teacher_branch_params.toLocaleString(), fmt(r.held_branch_cka, 4), fmt(r.held_branch_rel_mse, 4), fmt(r.top1, 4), fmt(r.drop_vs_teacher, 4), fmt(r.agreement_with_teacher, 4)];
    cells.forEach((c, i) => { const td = document.createElement("td"); td.textContent = c; if (i > 1) td.className = "num"; tr.appendChild(td); });
    return tr;
  }));
}
try { render(D || {}); } catch (e) { document.body.insertAdjacentHTML("afterbegin", "<p style='padding:16px;color:var(--warn)'>Could not render: " + String(e) + "</p>"); }
</script>
<script>
const D = JSON.parse(document.getElementById("data").textContent || "null");
const NS = "http://www.w3.org/2000/svg";
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (x, d = 3) => (x === null || x === undefined) ? "—" : Number(x).toFixed(d);
const el = (tag, attrs = {}, text) => { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; return n; };
function render(d) {
  const st = d.stages || [];
  const last = st[st.length - 1];
  const T = d.teacher_top1;
  document.getElementById("status").textContent = st.length ? `${st.length} of ${d.n_blocks} blocks replaced` : "no stages yet";
  const kpis = [
    ["Teacher top-1", fmt(T, 4)],
    ["Current top-1", last ? fmt(last.top1, 4) : "—"],
    ["Current drop", last ? fmt(last.drop_vs_teacher, 4) : "—"],
    ["Agreement", last ? fmt(last.agreement_with_teacher, 4) : "—"],
    ["Fuzzy params (so far)", st.length ? st.reduce((a, r) => a + r.params, 0).toLocaleString() : "—"],
  ];
  document.getElementById("kpis").replaceChildren(...kpis.map(([l, v]) => { const div = document.createElement("div"); div.className = "kpi"; div.innerHTML = '<div class="label"></div><div class="value"></div>'; div.children[0].textContent = l; div.children[1].textContent = v; return div; }));
  // chart: x = stage (1..n), y = top-1
  const W = 620, H = 240, m = { l: 52, r: 16, t: 12, b: 28 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const n = d.n_blocks || 8;
  const ys = st.map(r => r.top1).concat([T]);
  let y0 = Math.min(...ys) - 0.02, y1 = Math.max(...ys) + 0.01;
  const X = s => m.l + (s - 1) / (n - 1) * pw, Y = v => m.t + (1 - (v - y0) / (y1 - y0)) * ph;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "top-1 after each stage" });
  for (let i = 0; i <= 4; i++) { const v = y0 + (y1 - y0) * i / 4, yy = Y(v); svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: yy, y2: yy, stroke: css("--rule") })); svg.appendChild(el("text", { x: m.l - 6, y: yy + 4, "text-anchor": "end", fill: css("--muted"), "font-size": 11 }, v.toFixed(3))); }
  for (let s = 1; s <= n; s++) svg.appendChild(el("text", { x: X(s), y: H - 8, "text-anchor": "middle", fill: css("--muted"), "font-size": 11 }, s));
  svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: Y(T), y2: Y(T), stroke: css("--teacher"), "stroke-dasharray": "5 4", "stroke-width": 2 }));
  if (st.length) {
    svg.appendChild(el("polyline", { points: st.map(r => `${X(r.stage)},${Y(r.top1)}`).join(" "), fill: "none", stroke: css("--accent"), "stroke-width": 2.5, "stroke-linejoin": "round" }));
    for (const r of st) svg.appendChild(el("circle", { cx: X(r.stage), cy: Y(r.top1), r: 4, fill: css("--accent") }));
  }
  document.getElementById("chart").replaceChildren(svg);
  document.getElementById("rows").replaceChildren(...st.map(r => {
    const tr = document.createElement("tr");
    const cells = [`${r.stage}. ${r.name}`, r.block, r.params.toLocaleString(), r.teacher_branch_params.toLocaleString(), fmt(r.held_branch_cka, 4), fmt(r.held_branch_rel_mse, 4), fmt(r.top1, 4), fmt(r.drop_vs_teacher, 4), fmt(r.agreement_with_teacher, 4)];
    cells.forEach((c, i) => { const td = document.createElement("td"); td.textContent = c; if (i > 0) td.className = "num"; tr.appendChild(td); });
    return tr;
  }));
}
try { render(D || {}); } catch (e) { document.body.insertAdjacentHTML("afterbegin", "<p style='padding:16px;color:var(--warn)'>Could not render: " + String(e) + "</p>"); }
</script>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["resnet-seq", "resnet-seq-front"],
                    help="run directories under runs/; each becomes one series")
    args = ap.parse_args()
    series, teacher, n_blocks = [], None, 8
    for name in args.runs:
        d = HERE / "runs" / name
        if not (d / "stages.json").exists():
            continue
        s = json.loads((d / "stages.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        teacher = s["teacher_top1"]
        n_blocks = cfg.get("n_blocks", n_blocks)
        label = "back-to-front" if "front" not in name else "front-to-back"
        series.append(dict(label=label, run=name, stages=s["stages"]))
    data = dict(teacher_top1=teacher, n_blocks=n_blocks, series=series)
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out = HERE / "resnet_dashboard.html"
    out.write_text(PAGE.replace("/*DATA*/null", payload))
    print(f"wrote {out} series={[s['label'] + ':' + str(len(s['stages'])) for s in series]}")


if __name__ == "__main__":
    main()
