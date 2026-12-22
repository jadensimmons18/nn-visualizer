// SVG drawing of the small 49 → 6 → 10 network. Every connection is a real
// <path>, so we can colour, thicken and animate each one individually.

import { svg, ink, diverging, signColor, fmt, pct, maxAbs, sub } from "./util.js";
import { edgeValue } from "./steps.js";

const VW = 1000, VH = 560;
const CELL = 36, GX = 36, GY = 160;
const HX = 590, OX = 820, HR = 25, OR = 18;
const H_SP = 76, O_SP = 48, CY = 300;

export class MiniView {
  constructor(container, lesson) {
    this.lesson = lesson;
    this.container = container;
    container.classList.add("mini-stage");
    this.svg = svg("svg", { viewBox: `0 0 ${VW} ${VH}`, class: "net-svg", role: "img", "aria-label": "Small neural network diagram" });
    container.append(this.svg);
    container.append(legend());
    this.built = false;
  }

  hy(j) { return CY + (j - (this.nH - 1) / 2) * H_SP; }
  oy(k) { return CY + (k - 4.5) * O_SP; }
  ipos(i) { return [GX + (i % 7) * CELL + CELL / 2, GY + Math.floor(i / 7) * CELL + CELL / 2]; }

  build() {
    const [nI, nH, nO] = this.lesson.sizes;
    this.nH = nH;
    const s = this.svg;
    s.innerHTML = "";

    // column headings
    const head = (x, t, subt) => {
      const g = svg("g", { class: "col-head" });
      const a = svg("text", { x, y: 34, "text-anchor": "middle", class: "col-title" }); a.textContent = t;
      const b = svg("text", { x, y: 54, "text-anchor": "middle", class: "col-sub" }); b.textContent = subt;
      g.append(a, b);
      s.append(g);
    };
    head(GX + 3.5 * CELL, "Input", "7 × 7 = 49 pixels");
    head(HX, "Hidden layer", `${nH} neurons`);
    head(OX + 40, "Output", "10 digits");

    // edges
    this.gEdges = svg("g", { class: "edges" });
    s.append(this.gEdges);
    this.eIH = [];
    for (let j = 0; j < nH; j++) {
      this.eIH[j] = [];
      for (let i = 0; i < nI; i++) {
        const [x1, y1] = this.ipos(i);
        const p = svg("line", { x1, y1, x2: HX - HR + 2, y2: this.hy(j), class: "edge" });
        this.gEdges.append(p);
        this.eIH[j][i] = p;
      }
    }
    this.eHO = [];
    for (let k = 0; k < nO; k++) {
      this.eHO[k] = [];
      for (let j = 0; j < nH; j++) {
        const p = svg("line", { x1: HX + HR - 2, y1: this.hy(j), x2: OX - OR + 2, y2: this.oy(k), class: "edge" });
        this.gEdges.append(p);
        this.eHO[k][j] = p;
      }
    }

    // input pixels
    const gIn = svg("g", { class: "inputs" });
    s.append(gIn);
    gIn.append(svg("rect", { x: GX - 6, y: GY - 6, width: 7 * CELL + 12, height: 7 * CELL + 12, rx: 10, class: "grid-frame" }));
    this.inNodes = [];
    for (let i = 0; i < nI; i++) {
      const [x, y] = this.ipos(i);
      const r = svg("rect", { x: x - 15, y: y - 15, width: 30, height: 30, rx: 5, class: "pixel" });
      const t = svg("title");
      r.append(t);
      gIn.append(r);
      this.inNodes.push(r);
    }
    this.inCaption = svg("text", { x: GX + 3.5 * CELL, y: GY + 7 * CELL + 34, "text-anchor": "middle", class: "node-cap" });
    s.append(this.inCaption);

    // hidden neurons
    this.hNodes = [];
    for (let j = 0; j < nH; j++) {
      const g = svg("g", { class: "neuron hidden", transform: `translate(${HX},${this.hy(j)})`, tabindex: 0, role: "button" });
      const halo = svg("circle", { r: HR + 9, class: "halo" });
      const c = svg("circle", { r: HR, class: "body" });
      const v = svg("text", { y: 4, "text-anchor": "middle", class: "val" });
      const lbl = svg("text", { x: -HR - 8, y: -HR + 4, "text-anchor": "end", class: "nlabel" });
      lbl.textContent = `h${sub(j + 1)}`;
      const d = svg("text", { y: HR + 15, "text-anchor": "middle", class: "delta" });
      const t = svg("title");
      g.append(halo, c, v, lbl, d, t);
      g.addEventListener("click", () => this.lesson.setFollow({ layer: "h", index: j }));
      g.addEventListener("keydown", (e) => { if (e.key === "Enter") this.lesson.setFollow({ layer: "h", index: j }); });
      s.append(g);
      this.hNodes.push({ g, c, v, d, t });
    }

    // output neurons
    this.oNodes = [];
    for (let k = 0; k < nO; k++) {
      const g = svg("g", { class: "neuron output", transform: `translate(${OX},${this.oy(k)})`, tabindex: 0, role: "button" });
      const halo = svg("circle", { r: OR + 8, class: "halo" });
      const c = svg("circle", { r: OR, class: "body" });
      const digit = svg("text", { y: 5, "text-anchor": "middle", class: "digit" });
      digit.textContent = k;
      const track = svg("rect", { x: OR + 10, y: -6, width: 86, height: 12, rx: 3, class: "bar-track" });
      const ghost = svg("rect", { x: OR + 10, y: -6, width: 0, height: 12, rx: 3, class: "bar-ghost" });
      const bar = svg("rect", { x: OR + 10, y: -6, width: 0, height: 12, rx: 3, class: "bar" });
      const v = svg("text", { x: OR + 104, y: 4, class: "oval" });
      const t = svg("title");
      g.append(halo, track, ghost, bar, c, digit, v, t);
      g.addEventListener("click", () => this.lesson.setFollow({ layer: "o", index: k }));
      g.addEventListener("keydown", (e) => { if (e.key === "Enter") this.lesson.setFollow({ layer: "o", index: k }); });
      s.append(g);
      this.oNodes.push({ g, c, v, bar, ghost, digit, t });
    }
    this.built = true;
  }

  setModel(m) {
    this.m = m;
    if (!this.built) this.build();
    const { x } = m;
    this.inNodes.forEach((r, i) => {
      r.style.fill = ink(x[i]);
      r.firstChild.textContent = `x${sub(i + 1)} = ${fmt(x[i], 2)}`;
    });
    this.inCaption.textContent = `label y = ${m.y}`;
  }

  render(step) {
    const m = this.m;
    const { net, c, g, c2 } = m;
    const [nI, nH, nO] = net.sizes;
    const st = step.state;
    const E = step.edges;
    const follow = this.lesson.follow;
    const insp = this.lesson.inspected();

    // ---------------------------------------------------------- edges
    const activeIH = (j, i) => E && (E.set === "ih" || E.set === "both") && (E.to === "all" || E.to === j);
    const activeHO = (k, j) => E && (E.set === "ho" || E.set === "both") && (E.from != null ? E.from === j : E.to === "all" || E.to === k);

    let maxA = 1e-9;
    const valIH = [], valHO = [];
    for (let j = 0; j < nH; j++) {
      valIH[j] = [];
      for (let i = 0; i < nI; i++) {
        const v = activeIH(j, i) ? edgeValue(m, "ih", j, i, E.mode) : null;
        valIH[j][i] = v;
        if (v != null && Math.abs(v) > maxA) maxA = Math.abs(v);
      }
    }
    let maxB = 1e-9;
    for (let k = 0; k < nO; k++) {
      valHO[k] = [];
      for (let j = 0; j < nH; j++) {
        const v = activeHO(k, j) ? edgeValue(m, "ho", k, j, E.mode) : null;
        valHO[k][j] = v;
        if (v != null && Math.abs(v) > maxB) maxB = Math.abs(v);
      }
    }
    if (E && E.set === "both") { maxA = maxB = Math.max(maxA, maxB); }

    const wmaxA = maxAbs(net.W[0]) || 1, wmaxB = maxAbs(net.W[1]) || 1;
    const sel = this.lesson.selectedWeight;
    const style = (line, v, max, base, baseMax, dir, selected) => {
      if (v != null) {
        const a = Math.abs(v) / max;
        line.style.stroke = signColor(v);
        line.style.strokeOpacity = (0.12 + 0.88 * Math.pow(a, 0.8)).toFixed(3);
        line.style.strokeWidth = (0.6 + 3.6 * a).toFixed(2);
        line.classList.toggle("flow", a > 0.04 && dir === "fwd");
        line.classList.toggle("flow-back", a > 0.04 && dir === "bwd");
      } else {
        const a = Math.abs(base) / baseMax;
        line.style.stroke = signColor(base);
        line.style.strokeOpacity = E ? 0.035 : (0.06 + 0.3 * a).toFixed(3);
        line.style.strokeWidth = (0.5 + 1.2 * a).toFixed(2);
        line.classList.remove("flow", "flow-back");
      }
      line.classList.toggle("selected", !!selected);
    };
    for (let j = 0; j < nH; j++)
      for (let i = 0; i < nI; i++)
        style(this.eIH[j][i], valIH[j][i], maxA, net.W[0][j * nI + i], wmaxA, E?.dir, sel && sel.l === 0 && sel.j === j && sel.i === i);
    for (let k = 0; k < nO; k++)
      for (let j = 0; j < nH; j++)
        style(this.eHO[k][j], valHO[k][j], maxB, net.W[1][k * nH + j], wmaxB, E?.dir, sel && sel.l === 1 && sel.j === k && sel.i === j);

    // ---------------------------------------------------------- hidden nodes
    const aMax = net.act.name === "ReLU" ? Math.max(1, ...c.a1) : 1;
    for (let j = 0; j < nH; j++) {
      const n = this.hNodes[j];
      const shown = st.h[j];
      const partial = step.partial && step.partial.layer === "h" && step.partial.index === j;
      const val = st.res ? c2.a1[j] : c.a1[j];
      n.c.style.fill = shown ? diverging(val, aMax) : "var(--paper)";
      n.g.classList.toggle("pending", !shown && !partial);
      n.g.classList.toggle("focus", !!(step.focus && step.focus.layer === "h" && step.focus.index === j));
      n.g.classList.toggle("followed", !!(follow && follow.layer === "h" && follow.index === j));
      n.g.classList.toggle("inspected", !!(insp && insp.layer === "h" && insp.index === j));
      n.v.textContent = shown ? fmt(val, 2) : partial ? `z ${fmt(c.z1[j], 1)}` : "";
      n.v.classList.toggle("light", shown && Math.abs(val) / aMax > 0.55);
      n.d.textContent = st.dH[j] && !st.res ? `δ ${fmt(g.d1[j], 3)}` : "";
      n.d.style.fill = g.d1[j] < 0 ? "var(--pos)" : "var(--neg)";
      n.t.textContent = `h${j + 1}: z = ${fmt(c.z1[j])}, h = ${fmt(c.a1[j])}, bias = ${fmt(net.b[0][j])}. Click to follow.`;
    }

    // ---------------------------------------------------------- output nodes
    for (let k = 0; k < nO; k++) {
      const n = this.oNodes[k];
      const p = st.res ? c2.p[k] : c.p[k];
      n.g.classList.toggle("pending", !st.o[k]);
      n.g.classList.toggle("target", st.loss && k === m.y);
      n.g.classList.toggle("focus", !!(step.focus && step.focus.layer === "o" && step.focus.index === k));
      n.g.classList.toggle("followed", !!(follow && follow.layer === "o" && follow.index === k));
      n.g.classList.toggle("inspected", !!(insp && insp.layer === "o" && insp.index === k));
      n.c.style.fill = st.soft ? diverging(p, 1) : "var(--paper)";
      n.digit.classList.toggle("light", st.soft && p > 0.55);
      n.bar.setAttribute("width", st.soft ? (86 * p).toFixed(1) : 0);
      n.ghost.setAttribute("width", st.res ? (86 * c.p[k]).toFixed(1) : 0);
      let txt = "";
      if (st.dO && !st.upd) txt = `δ ${fmt(g.d2[k], 3)}`;
      else if (st.soft) txt = pct(p);
      else if (st.o[k]) txt = `u ${fmt(c.z2[k], 2)}`;
      n.v.textContent = txt;
      n.v.classList.toggle("is-delta", st.dO && !st.upd);
      n.t.textContent = `Digit ${k}: logit u = ${fmt(c.z2[k])}, p = ${pct(c.p[k])}. Click to follow.`;
    }
  }
}

export function legend() {
  const d = document.createElement("div");
  d.className = "legend";
  d.innerHTML = `
    <span><i class="sw pos"></i>positive / increase</span>
    <span><i class="sw neg"></i>negative / decrease</span>
    <span><i class="sw thick"></i>thicker = larger magnitude</span>
    <span class="hint">Click a neuron to follow it</span>`;
  return d;
}
