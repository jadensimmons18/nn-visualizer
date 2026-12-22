// Minimal SVG line chart with a crosshair + tooltip hover layer.

import { svg, el } from "./util.js";

const W = 560, H = 300, M = { l: 52, r: 16, t: 16, b: 40 };

export class LineChart {
  constructor(container, { title, yFormat = (v) => v.toFixed(2), yDomain = null, xLabel = "", yLabel = "" }) {
    this.opts = { yFormat, yDomain, xLabel, yLabel };
    this.root = el("figure", { class: "chart" }, el("figcaption", { class: "chart-title" }, title));
    this.svg = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": title });
    this.tip = el("div", { class: "chart-tip", hidden: true });
    const wrap = el("div", { class: "chart-wrap" }, this.svg, this.tip);
    this.root.append(wrap);
    container.append(this.root);
    this.series = [];
    this.xMax = 1;
    this.svg.addEventListener("mousemove", (e) => this.hover(e));
    this.svg.addEventListener("mouseleave", () => this.hover(null));
    this.draw();
  }

  set(series, xMax) {
    this.series = series;
    this.xMax = xMax || 1;
    this.draw();
  }

  scales() {
    let [y0, y1] = this.opts.yDomain || [Infinity, -Infinity];
    if (!this.opts.yDomain) {
      for (const s of this.series) for (const [, y] of s.points) { y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
      if (!Number.isFinite(y0)) { y0 = 0; y1 = 1; }
      y0 = Math.min(0, y0);
      y1 = niceCeil(y1 * 1.05);
    }
    const X = (x) => M.l + (x / this.xMax) * (W - M.l - M.r);
    const Y = (y) => H - M.b - ((y - y0) / (y1 - y0 || 1)) * (H - M.t - M.b);
    return { X, Y, y0, y1 };
  }

  draw() {
    const { X, Y, y0, y1 } = this.scales();
    const s = this.svg;
    s.innerHTML = "";
    const grid = svg("g", { class: "grid" });
    for (let k = 0; k <= 4; k++) {
      const v = y0 + ((y1 - y0) * k) / 4;
      const y = Y(v);
      grid.append(svg("line", { x1: M.l, x2: W - M.r, y1: y, y2: y }));
      const t = svg("text", { x: M.l - 8, y: y + 4, "text-anchor": "end", class: "tick" });
      t.textContent = this.opts.yFormat(v);
      grid.append(t);
    }
    for (let k = 0; k <= 4; k++) {
      const v = (this.xMax * k) / 4;
      const t = svg("text", { x: X(v), y: H - M.b + 18, "text-anchor": "middle", class: "tick" });
      t.textContent = Math.round(v).toLocaleString();
      grid.append(t);
    }
    const xl = svg("text", { x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle", class: "axis-label" });
    xl.textContent = this.opts.xLabel;
    grid.append(xl);
    grid.append(svg("line", { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b, class: "baseline" }));
    s.append(grid);

    for (const ser of this.series) {
      if (!ser.points.length) continue;
      const d = ser.points.map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join("");
      s.append(svg("path", { d, class: "line", stroke: ser.color }));
      const [lx, ly] = ser.points[ser.points.length - 1];
      s.append(svg("circle", { cx: X(lx), cy: Y(ly), r: 4, fill: ser.color, class: "end-dot" }));
    }
    this.cross = svg("g", { class: "cross", visibility: "hidden" });
    s.append(this.cross);
  }

  hover(e) {
    if (!e || !this.series.some((s) => s.points.length)) {
      this.tip.hidden = true;
      this.cross?.setAttribute("visibility", "hidden");
      return;
    }
    const r = this.svg.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const { X, Y } = this.scales();
    const xv = ((px - M.l) / (W - M.l - M.r)) * this.xMax;
    // snap to the nearest recorded x
    let best = null;
    for (const s of this.series) for (const [x] of s.points) if (best == null || Math.abs(x - xv) < Math.abs(best - xv)) best = x;
    if (best == null) return;
    const rows = [];
    this.cross.innerHTML = "";
    this.cross.append(svg("line", { x1: X(best), x2: X(best), y1: M.t, y2: H - M.b, class: "cross-line" }));
    for (const s of this.series) {
      const pt = s.points.find(([x]) => x === best);
      if (!pt) continue;
      this.cross.append(svg("circle", { cx: X(best), cy: Y(pt[1]), r: 5, fill: s.color, class: "cross-dot" }));
      rows.push({ s, y: pt[1] });
    }
    rows.sort((a, b) => b.y - a.y);
    this.cross.setAttribute("visibility", "visible");
    this.tip.hidden = false;
    this.tip.innerHTML = `<div class="tip-head">${Math.round(best).toLocaleString()} images</div>` +
      rows.map(({ s, y }) => `<div class="tip-row"><i style="background:${s.color}"></i><span>${s.label}</span><b>${this.opts.yFormat(y)}</b></div>`).join("");
    const left = (X(best) / W) * r.width;
    this.tip.style.left = `${Math.min(r.width - 190, left + 12)}px`;
    this.tip.style.top = `12px`;
  }
}

function niceCeil(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const n = v / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p;
}
