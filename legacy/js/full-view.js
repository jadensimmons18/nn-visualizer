// Canvas drawing of the full 784 → 16 → 10 network. 12,544 input wires are too
// many for SVG, so the static wiring is cached to an offscreen canvas and only
// the highlighted wires and travelling signal "pulses" are redrawn each frame.

import { divergingRGB, inkRGB, fmt, pct, maxAbs, drawHeatmap, sub, el } from "./util.js";
import { edgeValue } from "./steps.js";
import { legend } from "./mini-view.js";

const VW = 1000, VH = 600;
const PX = 9.4, GX = 30, GY = 168;
const HX = 610, OX = 830, HR = 12.5, OR = 17;
const H_SP = 33, O_SP = 50, CY = 316;
const POS = [196, 82, 46], NEG = [35, 112, 205];

export class FullView {
  constructor(container, lesson) {
    this.lesson = lesson;
    container.classList.add("full-stage");
    this.canvas = el("canvas", { class: "net-canvas", role: "img", "aria-label": "Full 784-input neural network diagram" });
    container.append(this.canvas);
    container.append(legend());
    this.mapsEl = el("div", { class: "weight-maps" });
    container.append(el("div", { class: "maps-wrap" },
      el("div", { class: "maps-head" },
        el("span", { class: "eyebrow" }, "What each hidden neuron looks for"),
        el("span", { class: "small muted" }, "Its 784 incoming weights, laid back out as a 28×28 image. Click one to follow it.")),
      this.mapsEl));
    this.base = document.createElement("canvas");
    this.hl = document.createElement("canvas");
    this.px = document.createElement("canvas");
    this.pulses = [];
    this.visible = false;
    this.hover = null;

    this.canvas.addEventListener("click", (e) => {
      const hit = this.hit(e);
      if (hit) lesson.setFollow(hit);
    });
    this.canvas.addEventListener("mousemove", (e) => {
      const hit = this.hit(e);
      this.canvas.style.cursor = hit ? "pointer" : "default";
      const key = hit ? hit.layer + hit.index : null;
      if (key !== this.hover) { this.hover = key; this.hoverHit = hit; }
    });
    this.canvas.addEventListener("mouseleave", () => { this.hover = null; this.hoverHit = null; });

    new ResizeObserver(() => this.resize()).observe(this.canvas);
  }

  hy(j) { return CY + (j - (this.nH - 1) / 2) * H_SP; }
  oy(k) { return CY + (k - 4.5) * O_SP; }
  ipos(i) { return [GX + (i % 28) * PX + PX / 2, GY + Math.floor(i / 28) * PX + PX / 2]; }

  resize() {
    const w = this.canvas.clientWidth;
    if (!w) return;
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.scale = (w / VW) * this.dpr;
    for (const c of [this.canvas, this.base, this.hl, this.px]) {
      c.width = Math.round(VW * this.scale);
      c.height = Math.round(VH * this.scale);
    }
    if (this.m) { this.drawBase(); if (this.step) this.drawHighlight(this.step); }
  }

  setVisible(v) {
    this.visible = v;
    if (v && !this.raf) this.loop();
  }

  hit(e) {
    const r = this.canvas.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * VW;
    const y = ((e.clientY - r.top) / r.height) * VH;
    for (let j = 0; j < this.nH; j++) if (Math.hypot(x - HX, y - this.hy(j)) < HR + 5) return { layer: "h", index: j };
    for (let k = 0; k < 10; k++) if (Math.hypot(x - OX, y - this.oy(k)) < OR + 5) return { layer: "o", index: k };
    return null;
  }

  setModel(m) {
    this.m = m;
    this.nH = m.net.sizes[1];
    if (!this.scale) this.resize();
    this.drawBase();
    this.renderMaps();
  }

  /** Static layer: faint wiring coloured by weight, plus the input pixels. */
  drawBase() {
    if (!this.scale || !this.m) return;
    const ctx = this.base.getContext("2d");
    const { net, x } = this.m;
    const [nI, nH, nO] = net.sizes;
    ctx.setTransform(this.scale, 0, 0, this.scale, 0, 0);
    ctx.clearRect(0, 0, VW, VH);
    ctx.lineWidth = 0.5;
    const wmax = maxAbs(net.W[0]) || 1;
    // batch by sign and opacity bucket for speed
    for (const sign of [1, -1]) {
      for (let bucket = 1; bucket <= 4; bucket++) {
        ctx.beginPath();
        for (let j = 0; j < nH; j++) {
          const hy = this.hy(j);
          for (let i = 0; i < nI; i++) {
            const w = net.W[0][j * nI + i];
            if (Math.sign(w) !== sign) continue;
            const b = Math.min(4, 1 + Math.floor((Math.abs(w) / wmax) * 4));
            if (b !== bucket) continue;
            const [px, py] = this.ipos(i);
            ctx.moveTo(px, py);
            ctx.lineTo(HX - HR, hy);
          }
        }
        const c = sign > 0 ? POS : NEG;
        ctx.strokeStyle = `rgba(${c[0]},${c[1]},${c[2]},${0.004 + bucket * 0.006})`;
        ctx.stroke();
      }
    }
    const w2max = maxAbs(net.W[1]) || 1;
    for (let k = 0; k < nO; k++) {
      for (let j = 0; j < nH; j++) {
        const w = net.W[1][k * nH + j];
        const a = Math.abs(w) / w2max;
        const c = w >= 0 ? POS : NEG;
        ctx.strokeStyle = `rgba(${c[0]},${c[1]},${c[2]},${0.05 + 0.2 * a})`;
        ctx.lineWidth = 0.5 + a;
        ctx.beginPath();
        ctx.moveTo(HX + HR, this.hy(j));
        ctx.lineTo(OX - OR, this.oy(k));
        ctx.stroke();
      }
    }
    // pixel grid, on its own layer so it stays crisp while the wiring dims
    const pctx = this.px.getContext("2d");
    pctx.setTransform(this.scale, 0, 0, this.scale, 0, 0);
    pctx.clearRect(0, 0, VW, VH);
    this.drawPixels(pctx, x, nI);
  }

  drawPixels(ctx, x, nI) {
    ctx.fillStyle = "#f3f1ea";
    roundRect(ctx, GX - 8, GY - 8, 28 * PX + 16, 28 * PX + 16, 10);
    ctx.fill();
    ctx.strokeStyle = "rgba(20,20,19,0.12)";
    ctx.lineWidth = 1;
    ctx.stroke();
    for (let i = 0; i < nI; i++) {
      const [r, g, b] = inkRGB(x[i]);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      const [px, py] = this.ipos(i);
      ctx.fillRect(px - PX / 2 + 0.5, py - PX / 2 + 0.5, PX - 1, PX - 1);
    }
  }

  /** Highlight layer for the current step: the active wires, plus pulse paths. */
  drawHighlight(step) {
    if (!this.scale) return;
    const ctx = this.hl.getContext("2d");
    ctx.setTransform(this.scale, 0, 0, this.scale, 0, 0);
    ctx.clearRect(0, 0, VW, VH);
    this.pulses = [];
    const E = step.edges;
    if (!E) return;
    const m = this.m;
    const [nI, nH, nO] = m.net.sizes;
    const list = [];
    if (E.set === "ih" || E.set === "both") {
      const js = E.to === "all" ? [...Array(nH).keys()] : [E.to];
      for (const j of js) for (let i = 0; i < nI; i++) {
        const v = edgeValue(m, "ih", j, i, E.mode);
        if (v !== 0) list.push({ v, a: this.ipos(i), b: [HX - HR, this.hy(j)] });
      }
    }
    if (E.set === "ho" || E.set === "both") {
      for (let k = 0; k < nO; k++) for (let j = 0; j < nH; j++) {
        const on = E.from != null ? E.from === j : E.to === "all" || E.to === k;
        if (!on) continue;
        list.push({ v: edgeValue(m, "ho", k, j, E.mode), a: [HX + HR, this.hy(j)], b: [OX - OR, this.oy(k)], ho: true });
      }
    }
    if (!list.length) return;
    // normalise each set separately so the 160 output wires are visible next to 12k input wires
    const maxIH = Math.max(1e-9, ...list.filter((e) => !e.ho).map((e) => Math.abs(e.v)));
    const maxHO = Math.max(1e-9, ...list.filter((e) => e.ho).map((e) => Math.abs(e.v)));
    list.sort((p, q) => Math.abs(p.v) - Math.abs(q.v));
    const cap = E.to === "all" && E.set !== "ho" ? 2500 : list.length;
    const shown = list.slice(-cap);
    for (const e of shown) {
      const a = Math.abs(e.v) / (e.ho ? maxHO : maxIH);
      if (a < 0.02) continue;
      const c = e.v >= 0 ? POS : NEG;
      ctx.strokeStyle = `rgba(${c[0]},${c[1]},${c[2]},${(0.08 + 0.8 * a * a).toFixed(3)})`;
      ctx.lineWidth = 0.4 + (e.ho ? 3.2 : 1.8) * a;
      ctx.beginPath();
      ctx.moveTo(e.a[0], e.a[1]);
      ctx.lineTo(e.b[0], e.b[1]);
      ctx.stroke();
    }
    // the strongest wires carry visible pulses
    const top = shown.slice(-70).filter((e) => Math.abs(e.v) / (e.ho ? maxHO : maxIH) > 0.08);
    this.pulses = top.map((e, n) => ({
      ...e, rel: Math.abs(e.v) / (e.ho ? maxHO : maxIH), off: (n * 0.137) % 1, dir: E.dir,
    }));
  }

  render(step) {
    this.step = step;
    this.drawHighlight(step);
    this.highlightMaps(step);
    if (!this.raf) this.loop();
  }

  loop() {
    this.raf = requestAnimationFrame((t) => {
      this.raf = null;
      this.frame(t);
      if (this.visible) this.loop();
    });
  }

  frame(t) {
    if (!this.scale || !this.m || !this.step) return;
    const ctx = this.canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    const E = this.step.edges;
    ctx.globalAlpha = E ? 0.45 : 1;
    ctx.drawImage(this.base, 0, 0);
    ctx.globalAlpha = 1;
    ctx.drawImage(this.hl, 0, 0);
    ctx.setTransform(this.scale, 0, 0, this.scale, 0, 0);

    // travelling pulses
    const speed = 0.00028;
    for (const p of this.pulses) {
      let f = (t * speed * (0.7 + p.rel * 0.6) + p.off) % 1;
      if (p.dir === "bwd") f = 1 - f;
      const x = p.a[0] + (p.b[0] - p.a[0]) * f;
      const y = p.a[1] + (p.b[1] - p.a[1]) * f;
      const c = p.v >= 0 ? POS : NEG;
      ctx.fillStyle = `rgba(${c[0]},${c[1]},${c[2]},${0.35 + 0.65 * p.rel})`;
      ctx.beginPath();
      ctx.arc(x, y, 1.2 + 2.2 * p.rel, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(this.px, 0, 0);
    ctx.setTransform(this.scale, 0, 0, this.scale, 0, 0);
    this.drawNodes(ctx, t);
  }

  drawNodes(ctx, t) {
    const step = this.step, st = step.state, m = this.m;
    const { net, c, g, c2 } = m;
    const [, nH, nO] = net.sizes;
    const follow = this.lesson.follow;
    const insp = this.lesson.inspected();
    const pulse = 0.5 + 0.5 * Math.sin(t / 380);

    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = "#141413";
    ctx.font = "500 19px Newsreader, Georgia, serif";
    ctx.fillText("Input", GX + 14 * PX, 34);
    ctx.fillText("Hidden layer", HX, 34);
    ctx.fillText("Output", OX + 44, 34);
    ctx.fillStyle = "#73726c";
    ctx.font = "12px Inter, system-ui, sans-serif";
    ctx.fillText("28 × 28 = 784 pixels", GX + 14 * PX, 54);
    ctx.fillText(`${nH} neurons`, HX, 54);
    ctx.fillText("10 digits", OX + 44, 54);
    ctx.fillText(`label y = ${m.y}`, GX + 14 * PX, GY + 28 * PX + 30);

    const aMax = net.act.name === "ReLU" ? Math.max(1, ...c.a1) : 1;
    for (let j = 0; j < nH; j++) {
      const y = this.hy(j);
      const shown = st.h[j];
      const partial = step.partial && step.partial.layer === "h" && step.partial.index === j;
      const isFocus = step.focus && step.focus.layer === "h" && step.focus.index === j;
      const isInsp = insp && insp.layer === "h" && insp.index === j;
      const isHover = this.hoverHit && this.hoverHit.layer === "h" && this.hoverHit.index === j;
      if (isFocus || isInsp) {
        ctx.fillStyle = `rgba(217,119,87,${0.12 + 0.18 * (isFocus ? pulse : 0.4)})`;
        ctx.beginPath(); ctx.arc(HX, y, HR + 7, 0, Math.PI * 2); ctx.fill();
      }
      const val = st.res ? c2.a1[j] : c.a1[j];
      const [r, gg, b] = shown ? divergingRGB(val, aMax) : [250, 249, 245];
      ctx.fillStyle = `rgb(${r},${gg},${b})`;
      ctx.beginPath(); ctx.arc(HX, y, HR, 0, Math.PI * 2); ctx.fill();
      ctx.lineWidth = follow && follow.layer === "h" && follow.index === j ? 2.4 : isHover ? 1.8 : 1;
      ctx.strokeStyle = follow && follow.layer === "h" && follow.index === j ? "#c6613f" : shown || partial ? "rgba(20,20,19,0.55)" : "rgba(20,20,19,0.25)";
      if (!shown && !partial) ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.textAlign = "right";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.fillStyle = "#73726c";
      ctx.fillText(`h${sub(j + 1)}`, HX - HR - 6, y + 4);
      ctx.textAlign = "left";
      if (shown || partial) {
        ctx.fillStyle = "#141413";
        ctx.fillText(partial && !shown ? `z ${fmt(c.z1[j], 2)}` : fmt(val, 2), HX + HR + 6, y + 4);
      }
      if (st.dH[j] && !st.res) {
        ctx.fillStyle = g.d1[j] < 0 ? "#c4522e" : "#2370cd";
        ctx.fillText(`δ ${fmt(g.d1[j], 3)}`, HX + HR + 50, y + 4);
      }
    }

    for (let k = 0; k < nO; k++) {
      const y = this.oy(k);
      const p = st.res ? c2.p[k] : c.p[k];
      const isFocus = step.focus && step.focus.layer === "o" && step.focus.index === k;
      const isInsp = insp && insp.layer === "o" && insp.index === k;
      const isHover = this.hoverHit && this.hoverHit.layer === "o" && this.hoverHit.index === k;
      if (isFocus || isInsp) {
        ctx.fillStyle = `rgba(217,119,87,${0.12 + 0.18 * (isFocus ? pulse : 0.4)})`;
        ctx.beginPath(); ctx.arc(OX, y, OR + 8, 0, Math.PI * 2); ctx.fill();
      }
      // bar
      const bx = OX + OR + 10, bw = 84;
      ctx.fillStyle = "rgba(20,20,19,0.06)";
      roundRect(ctx, bx, y - 6, bw, 12, 3); ctx.fill();
      if (st.res) { ctx.fillStyle = "rgba(20,20,19,0.18)"; roundRect(ctx, bx, y - 6, bw * c.p[k], 12, 3); ctx.fill(); }
      if (st.soft) { ctx.fillStyle = "#d97757"; roundRect(ctx, bx, y - 6, Math.max(0.01, bw * p), 12, 3); ctx.fill(); }
      const [r, gg, b] = st.soft ? divergingRGB(p, 1) : [250, 249, 245];
      ctx.fillStyle = `rgb(${r},${gg},${b})`;
      ctx.beginPath(); ctx.arc(OX, y, OR, 0, Math.PI * 2); ctx.fill();
      const isTarget = st.loss && k === m.y;
      ctx.lineWidth = follow && follow.layer === "o" && follow.index === k ? 2.4 : isTarget ? 2 : isHover ? 1.8 : 1;
      ctx.strokeStyle = (follow && follow.layer === "o" && follow.index === k) || isTarget ? "#c6613f" : st.o[k] ? "rgba(20,20,19,0.55)" : "rgba(20,20,19,0.25)";
      if (!st.o[k]) ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.textAlign = "center";
      ctx.font = "500 17px Newsreader, Georgia, serif";
      ctx.fillStyle = st.soft && p > 0.55 ? "#faf9f5" : "#141413";
      ctx.fillText(String(k), OX, y + 5.5);
      ctx.textAlign = "left";
      ctx.font = "11px 'JetBrains Mono', monospace";
      let txt = "";
      if (st.dO && !st.upd) { txt = `δ ${fmt(g.d2[k], 3)}`; ctx.fillStyle = g.d2[k] < 0 ? "#c4522e" : "#2370cd"; }
      else if (st.soft) { txt = pct(p); ctx.fillStyle = "#141413"; }
      else if (st.o[k]) { txt = `u ${fmt(c.z2[k], 2)}`; ctx.fillStyle = "#141413"; }
      ctx.fillText(txt, bx + bw + 8, y + 4);
      if (isTarget) { ctx.fillStyle = "#c6613f"; ctx.font = "600 10px Inter, sans-serif"; ctx.fillText("TARGET", OX - OR - 52, y + 4); }
    }
  }

  // ------------------------------------------------------------ weight maps
  renderMaps() {
    const { net } = this.m;
    const [nI, nH] = net.sizes;
    if (!this.mapCells || this.mapCells.length !== nH) {
      this.mapsEl.innerHTML = "";
      this.mapCells = [];
      for (let j = 0; j < nH; j++) {
        const cv = el("canvas", { width: 28, height: 28 });
        const act = el("span", { class: "map-act" });
        const b = el("button", {
          class: "map",
          title: `Follow hidden neuron h${j + 1}`,
          onclick: () => this.lesson.setFollow({ layer: "h", index: j }),
        }, cv, el("span", { class: "map-lbl" }, `h${sub(j + 1)}`), act);
        this.mapsEl.append(b);
        this.mapCells.push({ b, cv, act });
      }
    }
    const max = maxAbs(net.W[0]);
    for (let j = 0; j < nH; j++) {
      drawHeatmap(this.mapCells[j].cv, net.W[0].subarray(j * nI, (j + 1) * nI), 28, { mode: "diverging", max });
    }
  }

  highlightMaps(step) {
    if (!this.mapCells) return;
    const follow = this.lesson.follow;
    const { c } = this.m;
    this.mapCells.forEach((cell, j) => {
      cell.b.classList.toggle("on", !!(follow && follow.layer === "h" && follow.index === j));
      cell.b.classList.toggle("focus", !!(step.focus && step.focus.layer === "h" && step.focus.index === j));
      cell.act.textContent = step.state.h[j] ? fmt(c.a1[j], 2) : "";
    });
  }
}

function roundRect(ctx, x, y, w, h, r) {
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
