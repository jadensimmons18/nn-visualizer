// A "lesson": one network, one example, and a slow narrated walkthrough of a
// single training step. Owns the setup panel, the transport (play / step /
// speed / timeline), the narration and the neuron inspector. The drawing
// itself is delegated to a view (MiniView or FullView).

import { Network, INIT_SCHEMES, BIAS_SCHEMES, ACTIVATIONS, makeTrainer, evaluate, shuffled, mulberry32 } from "./nn.js";
import { buildModel, buildSteps, PHASES } from "./steps.js";
import { el, texify, tex, fmt, pct, drawHeatmap, maxAbs, sub } from "./util.js";

export const SPEEDS = [
  { label: "Very slow", ms: 9000 },
  { label: "Slow", ms: 6000 },
  { label: "Measured", ms: 3800 },
  { label: "Brisk", ms: 2000 },
];

const LEARNING_RATES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5];

let activeLesson = null;
const lessons = [];

export class Lesson {
  constructor(root, { kind, data, sizes, View, init, lr, detail, sampleIdx }) {
    this.root = root;
    this.kind = kind;
    this.data = data;
    this.sizes = sizes;
    this.init = { ...init };
    this.lr = lr;
    this.detail = detail;
    this.follow = null;
    this.sampleIdx = sampleIdx;
    this.index = 0;
    this.playing = false;
    this.speed = SPEEDS[1];
    this.elapsed = 0;
    this.selectedWeight = null;
    this.history = [];
    this.trainedEpochs = 0;
    this.rng = mulberry32(kind === "mini" ? 11 : 23);

    this.net = new Network(sizes, init.activation).initialize(this.init);
    this.buildDOM();
    this.view = new View(this.stageEl, this);
    this.rebuild(false);
    this.refreshAccuracy();

    lessons.push(this);
    new IntersectionObserver((entries) => {
      for (const e of entries) this.visibleRatio = e.intersectionRatio;
      const best = lessons.reduce((a, b) => ((b.visibleRatio || 0) > (a?.visibleRatio || 0) ? b : a), null);
      activeLesson = best && best.visibleRatio > 0.15 ? best : null;
      if (!this.visibleRatio && this.playing) this.pause();
      this.view.setVisible?.(this.visibleRatio > 0);
    }, { threshold: [0, 0.15, 0.3, 0.5, 0.7] }).observe(this.root);
  }

  // ----------------------------------------------------------------- data
  x() { return this.data.image(this.sampleIdx, this.kind); }
  y() { return this.data.labels[this.sampleIdx]; }

  rebuild(keepIndex = true) {
    this.model = buildModel(this.net, this.x(), this.y(), this.lr);
    this.steps = buildSteps(this.model, { follow: this.follow, detail: this.detail, kind: this.kind });
    if (!keepIndex) this.index = 0;
    this.index = Math.min(this.index, this.steps.length - 1);
    this.elapsed = 0;
    this.view.setModel(this.model);
    this.renderTimeline();
    this.show();
  }

  // ----------------------------------------------------------------- DOM
  buildDOM() {
    const r = this.root;
    r.classList.add("lesson");
    r.tabIndex = -1;

    // Setup panel ------------------------------------------------------
    this.setupEl = el("div", { class: "setup" });
    r.append(this.setupEl);
    this.buildSetup();

    // Stage + narration ------------------------------------------------
    const grid = el("div", { class: "lesson-grid" });
    this.stageEl = el("figure", { class: "stage" });
    this.narrEl = el("aside", { class: "narration" });
    grid.append(this.stageEl, this.narrEl);
    r.append(grid);

    this.phaseEl = el("div", { class: "phase-chip" });
    this.counterEl = el("div", { class: "step-counter" });
    this.titleEl = el("h3", { class: "step-title" });
    this.bodyEl = el("div", { class: "step-body" });
    this.inspEl = el("div", { class: "inspector" });
    this.narrEl.append(
      el("div", { class: "narr-head" }, this.phaseEl, this.counterEl),
      el("div", { class: "narr-scroll" }, this.titleEl, this.bodyEl),
      this.inspEl,
    );

    // Transport ----------------------------------------------------------
    const t = el("div", { class: "transport" });
    const btn = (label, title, fn, cls = "") =>
      el("button", { class: `tbtn ${cls}`, title, "aria-label": title, onclick: fn, html: label });
    this.playBtn = btn(ICONS.play, "Play (space)", () => this.toggle(), "primary");
    t.append(
      el("div", { class: "tbtns" },
        btn(ICONS.restart, "Back to the first step", () => this.goto(0)),
        btn(ICONS.prev, "Previous step (←)", () => this.prev()),
        this.playBtn,
        btn(ICONS.next, "Next step (→)", () => this.next()),
      ),
    );
    this.timelineEl = el("div", { class: "timeline", role: "list" });
    t.append(this.timelineEl);
    const speedSel = el("select", { class: "speed", "aria-label": "Playback speed" },
      SPEEDS.map((s, i) => el("option", { value: i, selected: s === this.speed }, s.label)));
    speedSel.onchange = () => { this.speed = SPEEDS[+speedSel.value]; };
    t.append(el("label", { class: "speed-wrap" }, el("span", {}, "Pace"), speedSel));
    r.append(t);
  }

  buildSetup() {
    const s = this.setupEl;
    s.innerHTML = "";

    // Example picker ---------------------------------------------------
    const thumbs = el("div", { class: "thumbs" });
    this.thumbsEl = thumbs;
    const pickBlock = el("div", { class: "setup-block" },
      el("h4", {}, "Example"),
      thumbs,
      el("button", { class: "link-btn", onclick: () => this.shuffleThumbs() }, "Show other digits ↻"),
    );
    this.thumbIdx = this.pickThumbs();
    this.renderThumbs();

    // Initialization ---------------------------------------------------
    const scheme = el("select", { "aria-label": "Weight initialization" },
      Object.entries(INIT_SCHEMES).map(([k, v]) => el("option", { value: k, selected: k === this.init.scheme }, v.label)));
    const paramWrap = el("div", { class: "param-row" });
    const formula = el("div", { class: "formula" });
    const note = el("p", { class: "note small" });
    const bias = el("select", { "aria-label": "Bias initialization" },
      Object.entries(BIAS_SCHEMES).map(([k, v]) => el("option", { value: k, selected: k === this.init.bias }, v.label)));
    const biasParamWrap = el("div", { class: "param-row" });
    const seed = el("input", { type: "number", value: this.init.seed, min: 0, max: 99999, "aria-label": "Random seed" });
    const dice = el("button", { class: "icon-btn", title: "New random seed", html: ICONS.dice });

    const renderParam = () => {
      const sc = INIT_SCHEMES[this.init.scheme];
      paramWrap.innerHTML = "";
      if (sc.param) paramWrap.append(slider(sc.param, this.init.param, (v) => { this.init.param = v; this.reinit(); }));
      formula.innerHTML = tex(sc.tex);
      note.textContent = sc.note;
      biasParamWrap.innerHTML = "";
      const bp = BIAS_SCHEMES[this.init.bias].param;
      if (bp) biasParamWrap.append(slider(bp, this.init.biasParam, (v) => { this.init.biasParam = v; this.reinit(); }));
    };
    scheme.onchange = () => {
      this.init.scheme = scheme.value;
      const p = INIT_SCHEMES[scheme.value].param;
      if (p) this.init.param = p.def;
      renderParam();
      this.reinit();
    };
    bias.onchange = () => {
      this.init.bias = bias.value;
      const p = BIAS_SCHEMES[bias.value].param;
      if (p) this.init.biasParam = p.def;
      renderParam();
      this.reinit();
    };
    seed.onchange = () => { this.init.seed = +seed.value || 0; this.reinit(); };
    dice.onclick = () => { seed.value = this.init.seed = Math.floor(Math.random() * 99999); this.reinit(); };
    renderParam();
    this.manualBadge = el("span", { class: "badge", hidden: true }, "edited by hand");

    const initBlock = el("div", { class: "setup-block init" },
      el("h4", {}, "Weight initialization ", this.manualBadge),
      el("div", { class: "field" }, el("label", {}, "Weights"), scheme),
      paramWrap, formula, note,
      el("div", { class: "field" }, el("label", {}, "Biases"), bias),
      biasParamWrap,
      el("div", { class: "field" }, el("label", {}, "Seed"), el("div", { class: "seed" }, seed, dice)),
    );

    // Network ----------------------------------------------------------
    const actSel = el("select", { "aria-label": "Activation" },
      Object.entries(ACTIVATIONS).map(([k, v]) => el("option", { value: k, selected: k === this.init.activation }, v.name)));
    actSel.onchange = () => { this.init.activation = actSel.value; this.reinit(); };
    const lrSel = el("select", { "aria-label": "Learning rate" },
      LEARNING_RATES.map((v) => el("option", { value: v, selected: v === this.lr }, String(v))));
    lrSel.onchange = () => { this.lr = +lrSel.value; this.rebuild(true); };
    const detSel = el("select", { "aria-label": "Hidden-layer detail" },
      el("option", { value: "neuron", selected: this.detail.hidden === "neuron" }, "Per neuron"),
      el("option", { value: "layer", selected: this.detail.hidden === "layer" }, "Whole layer"));
    detSel.onchange = () => { this.detail = { ...this.detail, hidden: detSel.value }; this.rebuild(false); };

    const netBlock = el("div", { class: "setup-block" },
      el("h4", {}, "Network"),
      el("div", { class: "field" }, el("label", {}, "Activation"), actSel),
      el("div", { class: "field" }, el("label", {}, "Learning rate η"), lrSel),
      el("div", { class: "field" }, el("label", {}, "Hidden layer"), detSel),
    );

    // Training ---------------------------------------------------------
    this.accEl = el("div", { class: "acc" });
    this.trainMsg = el("p", { class: "small muted train-msg" });
    const commit = el("button", { class: "btn", onclick: () => this.commitUpdate() }, "Apply this one update");
    const epoch = el("button", { class: "btn ghost", onclick: () => this.trainEpoch(epoch) }, `Train 1 epoch (${this.data.nTrain.toLocaleString()} images)`);
    const reset = el("button", { class: "link-btn", onclick: () => this.reinit() }, "Reset to initialization");
    const trainBlock = el("div", { class: "setup-block" },
      el("h4", {}, "Training"),
      this.accEl,
      el("div", { class: "btn-col" }, commit, epoch, reset),
      this.trainMsg,
    );

    s.append(pickBlock, initBlock, netBlock, trainBlock);
  }

  pickThumbs() {
    const { testStart, nTest } = this.data;
    const out = [];
    const seen = new Set();
    // one example of each digit, in order, so every class is one click away
    const order = shuffled(nTest, this.rng);
    for (let d = 0; d < 10; d++) {
      for (const o of order) {
        const idx = testStart + o;
        if (this.data.labels[idx] === d && !seen.has(idx)) { out.push(idx); seen.add(idx); break; }
      }
    }
    if (!out.includes(this.sampleIdx)) out[this.data.labels[this.sampleIdx]] = this.sampleIdx;
    return out;
  }

  shuffleThumbs() {
    this.thumbIdx = this.pickThumbs();
    this.renderThumbs();
  }

  renderThumbs() {
    this.thumbsEl.innerHTML = "";
    for (const idx of this.thumbIdx) {
      const c = el("canvas", { width: 28, height: 28 });
      drawHeatmap(c, this.data.image(idx, "full"), 28, { mode: "ink" });
      const b = el("button", {
        class: `thumb ${idx === this.sampleIdx ? "on" : ""}`,
        title: `A handwritten ${this.data.labels[idx]}`,
        "aria-label": `Use this handwritten ${this.data.labels[idx]}`,
        onclick: () => { this.sampleIdx = idx; this.renderThumbs(); this.pause(); this.rebuild(false); },
      }, c);
      this.thumbsEl.append(b);
    }
  }

  // ----------------------------------------------------------------- actions
  reinit() {
    this.net = new Network(this.sizes, this.init.activation).initialize(this.init);
    this.manualBadge.hidden = true;
    this.history = [];
    this.trainedEpochs = 0;
    this.trainMsg.textContent = "";
    this.pause();
    this.rebuild(false);
    this.refreshAccuracy();
  }

  markEdited() {
    this.manualBadge.hidden = false;
    this.rebuild(true);
  }

  commitUpdate() {
    this.net = this.model.after;
    this.trainMsg.textContent = `Applied. Loss on this image: ${fmt(this.model.loss)} → ${fmt(this.model.loss2)}.`;
    this.pause();
    this.rebuild(false);
    this.refreshAccuracy();
  }

  async trainEpoch(button) {
    if (this.training) return;
    this.training = true;
    this.pause();
    button.disabled = true;
    const { nTrain } = this.data;
    const X = this.kind === "mini" ? this.data.mini : this.data.full;
    const trainBatch = makeTrainer(this.net);
    const order = shuffled(nTrain, this.rng);
    const B = 10;
    let loss = 0;
    for (let s = 0; s < nTrain; s += B) {
      loss += trainBatch(X, this.data.labels, order, s, Math.min(B, nTrain - s), this.lr);
      if ((s / B) % 50 === 0) {
        button.textContent = `Training… ${Math.round((s / nTrain) * 100)}%`;
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    this.trainedEpochs++;
    button.textContent = `Train 1 epoch (${nTrain.toLocaleString()} images)`;
    button.disabled = false;
    this.training = false;
    this.trainMsg.textContent = `Epoch ${this.trainedEpochs} done. Mean training loss ${fmt(loss / nTrain)}.`;
    this.rebuild(false);
    this.refreshAccuracy();
  }

  refreshAccuracy() {
    const X = this.kind === "mini" ? this.data.mini : this.data.full;
    const { acc, loss } = evaluate(this.net, X, this.data.labels, this.data.testStart, this.data.n);
    this.history.push(acc);
    const last = this.history.length > 1 ? this.history[this.history.length - 2] : null;
    const delta = last != null ? acc - last : 0;
    this.accEl.innerHTML = `
      <div class="acc-num">${pct(acc)}</div>
      <div class="acc-lbl">accuracy on ${this.data.nTest.toLocaleString()} unseen test digits
        ${last != null && Math.abs(delta) > 0.0005 ? `<span class="${delta > 0 ? "up" : "down"}">${delta > 0 ? "▲" : "▼"} ${(Math.abs(delta) * 100).toFixed(1)} pts</span>` : ""}
      </div>
      <div class="acc-sub">test loss ${fmt(loss)} · chance is 10%</div>`;
  }

  setFollow(f) {
    const same = f && this.follow && f.layer === this.follow.layer && f.index === this.follow.index;
    this.follow = same ? null : f;
    this.selectedWeight = null;
    this.pause();
    // jump to where the followed neuron's story begins
    this.rebuild(false);
    if (this.follow) {
      const start = this.steps.findIndex((s) => s.focus && s.focus.layer === this.follow.layer && s.focus.index === this.follow.index);
      if (start > 0) this.goto(start);
    }
  }

  // ----------------------------------------------------------------- playback
  toggle() { this.playing ? this.pause() : this.play(); }

  play() {
    if (this.index >= this.steps.length - 1) { this.index = 0; this.elapsed = 0; this.show(); }
    this.playing = true;
    this.playBtn.innerHTML = ICONS.pause;
    this.playBtn.title = "Pause (space)";
    let last = performance.now();
    const tick = (now) => {
      if (!this.playing) return;
      this.elapsed += now - last;
      last = now;
      const dur = this.speed.ms * this.steps[this.index].weight;
      if (this.elapsed >= dur) {
        if (this.index >= this.steps.length - 1) { this.pause(); this.setProgress(1); return; }
        this.index++;
        this.elapsed = 0;
        this.show();
      }
      this.setProgress(Math.min(1, this.elapsed / dur));
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  pause() {
    this.playing = false;
    cancelAnimationFrame(this.raf);
    if (this.playBtn) { this.playBtn.innerHTML = ICONS.play; this.playBtn.title = "Play (space)"; }
  }

  next() { if (this.index < this.steps.length - 1) this.goto(this.index + 1); }
  prev() { if (this.index > 0) this.goto(this.index - 1); }
  goto(i) {
    this.index = Math.max(0, Math.min(this.steps.length - 1, i));
    this.elapsed = 0;
    this.show();
  }

  setProgress(f) {
    const seg = this.timelineEl.children[this.index];
    if (seg) seg.style.setProperty("--p", f);
  }

  renderTimeline() {
    this.timelineEl.innerHTML = "";
    let lastPhase = null;
    this.steps.forEach((s, i) => {
      const seg = el("button", {
        class: `seg ph-${s.phase} ${s.phase !== lastPhase ? "phase-start" : ""}`,
        title: `${i + 1}. ${s.label}`,
        "aria-label": `Step ${i + 1}: ${s.label}`,
        style: `flex-grow:${s.weight}`,
        onclick: () => this.goto(i),
      });
      lastPhase = s.phase;
      this.timelineEl.append(seg);
    });
  }

  // ----------------------------------------------------------------- render
  show() {
    const s = this.steps[this.index];
    [...this.timelineEl.children].forEach((seg, i) => {
      seg.classList.toggle("done", i < this.index);
      seg.classList.toggle("current", i === this.index);
      seg.style.setProperty("--p", i < this.index ? 1 : 0);
    });
    this.phaseEl.textContent = PHASES[s.phase].label;
    this.phaseEl.className = `phase-chip ph-${s.phase}`;
    this.counterEl.textContent = `Step ${this.index + 1} of ${this.steps.length}`;
    this.titleEl.innerHTML = texify(s.title);
    this.bodyEl.innerHTML = texify(s.html);
    for (const n of [this.titleEl, this.bodyEl]) {
      n.classList.remove("enter");
      void n.offsetWidth;
      n.classList.add("enter");
    }
    this.view.render(s);
    this.renderInspector();
  }

  /** The neuron the inspector shows: the followed one, else the step's focus. */
  inspected() {
    return this.follow || this.steps[this.index].focus;
  }

  renderInspector() {
    const f = this.inspected();
    const s = this.steps[this.index];
    const st = s.state;
    const box = this.inspEl;
    box.innerHTML = "";
    if (!f) {
      box.append(el("p", { class: "insp-empty" },
        "Click any hidden or output neuron in the figure to follow it. Its part of the story will play out in full detail, and you can edit its weights here."));
      return;
    }
    const { net, c, g } = this.model;
    const [nI, nH] = net.sizes;
    const following = this.follow && this.follow.layer === f.layer && this.follow.index === f.index;
    const isH = f.layer === "h";
    const j = f.index;
    const name = isH ? `Hidden neuron h${sub(j + 1)}` : `Output neuron ${j}`;

    const head = el("div", { class: "insp-head" },
      el("div", {}, el("div", { class: "eyebrow" }, following ? "Following" : "In focus"), el("div", { class: "insp-name" }, name)),
      el("button", { class: `btn small ${following ? "ghost" : ""}`, onclick: () => this.setFollow(f) }, following ? "Stop following" : "Follow this neuron"),
    );
    box.append(head);

    // live values, revealed only once the walkthrough has computed them
    const vals = el("div", { class: "insp-vals" });
    const v = (label, value, show) => vals.append(el("div", { class: "kv" }, el("span", { html: tex(label) }), el("b", {}, show ? fmt(value) : "·")));
    if (isH) {
      const partialZ = s.partial && s.partial.layer === "h" && s.partial.index === j;
      v("z", c.z1[j], st.h[j] || partialZ);
      v(`h = ${net.act.sym}(z)`, c.a1[j], st.h[j]);
      v("\\delta^h", g.d1[j], st.dH[j]);
      v("b", net.b[0][j], true);
    } else {
      v("u", c.z2[j], st.o[j]);
      v("p", c.p[j], st.soft);
      v("\\delta", g.d2[j], st.dO);
      v("c", net.b[1][j], true);
    }
    box.append(vals);

    // incoming weights -------------------------------------------------
    const l = isH ? 0 : 1;
    const fan = net.sizes[l];
    const W = net.W[l].subarray(j * fan, (j + 1) * fan);
    const editor = el("div", { class: "w-editor" });
    const renderEditor = () => {
      editor.innerHTML = "";
      const sw = this.selectedWeight;
      if (!sw || sw.l !== l || sw.j !== j) {
        editor.append(el("p", { class: "small muted" }, `Click a ${isH ? "cell" : "bar"} to edit that weight by hand.`));
      } else {
        const wname = isH ? `w_{${j + 1},${sw.i + 1}}` : `v_{${j},${sw.i + 1}}`;
        editor.append(weightSlider(tex(wname), net.w(l, j, sw.i), -3, 3, (val) => {
          net.setW(l, j, sw.i, val);
          this.markEdited();
        }));
      }
      editor.append(weightSlider(isH ? tex(`b_{${j + 1}}`) : tex(`c_{${j}}`), net.b[l][j], -4, 4, (val) => {
        net.b[l][j] = val;
        this.markEdited();
      }));
    };

    if (isH) {
      const side = Math.round(Math.sqrt(nI));
      const maps = el("div", { class: "maps" });
      const mk = (label, values, opts, clickable = false) => {
        const cv = el("canvas", { width: side, height: side, class: clickable ? "editable" : "" });
        drawHeatmap(cv, values, side, opts);
        if (clickable) {
          cv.onclick = (e) => {
            const rect = cv.getBoundingClientRect();
            const ci = Math.floor(((e.clientX - rect.left) / rect.width) * side);
            const ri = Math.floor(((e.clientY - rect.top) / rect.height) * side);
            this.selectedWeight = { l, j, i: ri * side + ci };
            renderEditor();
            this.view.render(this.steps[this.index]);
          };
        }
        maps.append(el("figure", {}, cv, el("figcaption", { html: label })));
      };
      mk(`weights ${tex("w")}`, W, { mode: "diverging" }, true);
      mk(`input ${tex("x")}`, c.x, { mode: "ink" });
      if (st.h[j] || (s.partial && s.partial.index === j && s.partial.layer === "h") || (s.edges && s.edges.mode === "product" && (s.edges.to === j || s.edges.to === "all"))) {
        const prod = new Float64Array(nI);
        for (let i = 0; i < nI; i++) prod[i] = W[i] * c.x[i];
        mk(`product ${tex("w\\,x")}`, prod, { mode: "diverging" });
      }
      if (st.dH[j] && (st.gH || s.edges?.mode === "grad" || this.steps.some((q, qi) => qi <= this.index && q.edges?.set === "ih" && q.edges?.mode === "grad" && q.edges?.to === j))) {
        mk(`update ${tex("-\\nabla w")}`, g.dW[0].subarray(j * nI, (j + 1) * nI).map((q) => -q), { mode: "diverging" });
      }
      box.append(maps);
      box.append(this.curve(j, s));
    } else {
      const bars = el("div", { class: "wbars" });
      const m = maxAbs(W) || 1;
      for (let i = 0; i < fan; i++) {
        const w = W[i];
        const sel = this.selectedWeight && this.selectedWeight.l === 1 && this.selectedWeight.j === j && this.selectedWeight.i === i;
        bars.append(el("button", {
          class: `wbar ${sel ? "sel" : ""}`,
          title: `v from h${i + 1} = ${fmt(w)}`,
          onclick: () => { this.selectedWeight = { l, j, i }; renderEditor(); this.renderInspector(); },
        },
          el("span", { class: "wbar-lbl" }, `h${sub(i + 1)}`),
          el("span", { class: "wbar-track" },
            el("span", { class: `wbar-fill ${w >= 0 ? "pos" : "neg"}`, style: `width:${(Math.abs(w) / m) * 50}%;${w >= 0 ? "left:50%" : `right:50%`}` })),
          el("span", { class: "wbar-val" }, fmt(w, 2)),
        ));
      }
      box.append(el("div", { class: "eyebrow" }, `Incoming weights ${"v"}`), bars);
    }
    renderEditor();
    box.append(editor);
  }

  /** Small plot of the activation function (or its slope) with the neuron's operating point. */
  curve(j, s) {
    const act = this.model.net.act;
    const { c } = this.model;
    const st = s.state;
    const deriv = s.showCurve === "deriv" || (st.dH[j] && !s.showCurve);
    const W = 220, Hh = 96, pad = 8;
    const zmin = -6, zmax = 6;
    const f = deriv ? act.df : act.f;
    const ymin = act.name === "Tanh" && !deriv ? -1 : 0;
    const ymax = deriv ? (act.name === "Sigmoid" ? 0.3 : 1.1) : act.name === "ReLU" ? 6 : 1;
    const X = (z) => pad + ((z - zmin) / (zmax - zmin)) * (W - 2 * pad);
    const Y = (v) => Hh - pad - ((v - ymin) / (ymax - ymin)) * (Hh - 2 * pad);
    let d = "";
    for (let k = 0; k <= 120; k++) {
      const z = zmin + (k / 120) * (zmax - zmin);
      d += `${k ? "L" : "M"}${X(z).toFixed(1)},${Y(Math.min(ymax, f(z))).toFixed(1)}`;
    }
    const show = st.h[j] || (s.partial && s.partial.layer === "h" && s.partial.index === j);
    const z = Math.max(zmin, Math.min(zmax, c.z1[j]));
    const pt = show
      ? `<line x1="${X(z)}" x2="${X(z)}" y1="${pad}" y2="${Hh - pad}" class="curve-guide"/>
         <circle cx="${X(z)}" cy="${Y(Math.min(ymax, f(z)))}" r="5" class="curve-pt"/>`
      : "";
    const wrap = el("div", { class: "curve" });
    wrap.innerHTML = `
      <div class="eyebrow">${deriv ? "Slope of the activation" : "Activation"} · ${act.name}</div>
      <svg viewBox="0 0 ${W} ${Hh}" width="100%" role="img" aria-label="${act.name} ${deriv ? "derivative" : "curve"}">
        <line x1="${pad}" x2="${W - pad}" y1="${Y(0)}" y2="${Y(0)}" class="curve-axis"/>
        <line x1="${X(0)}" x2="${X(0)}" y1="${pad}" y2="${Hh - pad}" class="curve-axis"/>
        <path d="${d}" class="curve-line"/>
        ${pt}
      </svg>
      <div class="curve-cap small muted">${show ? `z = ${fmt(c.z1[j])} → ${deriv ? "slope" : "h"} = ${fmt(f(c.z1[j]), 4)}` : "Not computed yet"}</div>`;
    return wrap;
  }
}

// ----------------------------------------------------------------- widgets

function slider(p, value, onChange) {
  const toPos = (v) => (p.log ? Math.log(v / p.min) / Math.log(p.max / p.min) : (v - p.min) / (p.max - p.min));
  const fromPos = (t) => (p.log ? p.min * Math.pow(p.max / p.min, t) : p.min + t * (p.max - p.min));
  const out = el("output", {}, fmtParam(value));
  const input = el("input", { type: "range", min: 0, max: 1000, value: Math.round(toPos(value) * 1000), "aria-label": p.name });
  let timer;
  input.oninput = () => {
    let v = fromPos(+input.value / 1000);
    v = p.log ? +v.toPrecision(2) : Math.round(v / p.step) * p.step;
    out.textContent = fmtParam(v);
    clearTimeout(timer);
    timer = setTimeout(() => onChange(v), 120);
  };
  return el("div", { class: "slider" }, el("span", { class: "slider-name" }, p.name), input, out);
}

function fmtParam(v) {
  return Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(0).replace("-", "−") : (+v.toPrecision(3)).toString().replace("-", "−");
}

function weightSlider(labelHtml, value, min, max, onChange) {
  const out = el("output", {}, fmt(value));
  const input = el("input", { type: "range", min, max, step: 0.01, value });
  let timer;
  input.oninput = () => {
    out.textContent = fmt(+input.value);
    clearTimeout(timer);
    timer = setTimeout(() => onChange(+input.value), 150);
  };
  return el("div", { class: "slider" }, el("span", { class: "slider-name", html: labelHtml }), input, out);
}

const ICONS = {
  play: `<svg viewBox="0 0 24 24" width="18" height="18"><path d="M7 4.5v15l12.5-7.5z" fill="currentColor"/></svg>`,
  pause: `<svg viewBox="0 0 24 24" width="18" height="18"><rect x="6" y="4.5" width="4" height="15" rx="1" fill="currentColor"/><rect x="14" y="4.5" width="4" height="15" rx="1" fill="currentColor"/></svg>`,
  next: `<svg viewBox="0 0 24 24" width="18" height="18"><path d="M6 5v14l9-7z" fill="currentColor"/><rect x="16" y="5" width="2.5" height="14" rx="1" fill="currentColor"/></svg>`,
  prev: `<svg viewBox="0 0 24 24" width="18" height="18"><path d="M18 5v14l-9-7z" fill="currentColor"/><rect x="5.5" y="5" width="2.5" height="14" rx="1" fill="currentColor"/></svg>`,
  restart: `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4v4.5h4.5"/></svg>`,
  dice: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="4" y="4" width="16" height="16" rx="3"/><circle cx="9" cy="9" r="1.2" fill="currentColor"/><circle cx="15" cy="15" r="1.2" fill="currentColor"/><circle cx="15" cy="9" r="1.2" fill="currentColor"/><circle cx="9" cy="15" r="1.2" fill="currentColor"/></svg>`,
};

// Keyboard: space / arrows drive whichever lesson is on screen.
document.addEventListener("keydown", (e) => {
  if (!activeLesson) return;
  const tag = (e.target.tagName || "").toLowerCase();
  if (["input", "select", "textarea", "button"].includes(tag) && e.key !== "ArrowLeft" && e.key !== "ArrowRight") {
    if (tag !== "button") return;
  }
  if (["input", "select", "textarea"].includes(tag)) return;
  if (e.key === " ") { e.preventDefault(); activeLesson.toggle(); }
  else if (e.key === "ArrowRight") { e.preventDefault(); activeLesson.pause(); activeLesson.next(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); activeLesson.pause(); activeLesson.prev(); }
});
