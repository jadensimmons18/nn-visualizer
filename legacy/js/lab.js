// The initialization lab: train the same network from several different
// starting points (same data, same order, same seed) and compare the curves.

import { Network, makeTrainer, evaluate, shuffled, mulberry32, ACTIVATIONS } from "./nn.js";
import { LineChart } from "./chart.js";
import { el, pct, fmt, tex } from "./util.js";

// Categorical slots in a fixed, validated order (see the dataviz palette notes).
const PRESETS = [
  { id: "xavier", label: "Xavier", color: "#257de0", cfg: { scheme: "xavier" }, on: true },
  { id: "he", label: "He", color: "#f47230", cfg: { scheme: "he" }, on: true },
  { id: "large", label: "Normal σ = 1", color: "#00b894", cfg: { scheme: "normal", param: 1 }, on: true },
  { id: "tiny", label: "Normal σ = 0.001", color: "#f2a600", cfg: { scheme: "normal", param: 0.001 }, on: true },
  { id: "zeros", label: "All zeros", color: "#ee7fac", cfg: { scheme: "zeros" }, on: true },
  { id: "custom", label: "Custom σ", color: "#008a17", cfg: { scheme: "normal", param: 3 }, on: false },
];

export class Lab {
  constructor(root, data) {
    this.root = root;
    this.data = data;
    this.kind = "full";
    this.activation = "relu";
    this.lr = 0.1;
    this.epochs = 2;
    this.customSigma = 3;
    this.running = false;
    this.build();
  }

  build() {
    const r = this.root;
    r.classList.add("lab");

    const seg = (name, options, value, onChange) => {
      const wrap = el("div", { class: "segmented", role: "radiogroup", "aria-label": name });
      for (const [v, label] of options) {
        const b = el("button", { role: "radio", "aria-checked": v === value, class: v === value ? "on" : "" }, label);
        b.onclick = () => {
          [...wrap.children].forEach((c) => { c.classList.remove("on"); c.setAttribute("aria-checked", "false"); });
          b.classList.add("on"); b.setAttribute("aria-checked", "true");
          onChange(v);
        };
        wrap.append(b);
      }
      return wrap;
    };

    const controls = el("div", { class: "lab-controls" },
      el("div", { class: "field" }, el("label", {}, "Network"),
        seg("Network", [["mini", "Small · 49→6→10"], ["full", "Full · 784→16→10"]], this.kind, (v) => (this.kind = v))),
      el("div", { class: "field" }, el("label", {}, "Activation"),
        seg("Activation", Object.entries(ACTIVATIONS).map(([k, a]) => [k, a.name]), this.activation, (v) => (this.activation = v))),
      el("div", { class: "field" }, el("label", {}, "Learning rate ", el("span", { class: "nocase" }, "η")),
        seg("Learning rate", [[0.01, "0.01"], [0.1, "0.1"], [0.5, "0.5"]], this.lr, (v) => (this.lr = v))),
      el("div", { class: "field" }, el("label", {}, "Epochs"),
        seg("Epochs", [[1, "1"], [2, "2"], [4, "4"]], this.epochs, (v) => (this.epochs = v))),
    );

    // preset toggles double as the legend
    this.presetEls = PRESETS.map((p) => {
      const cb = el("input", { type: "checkbox", checked: p.on });
      cb.onchange = () => { p.on = cb.checked; };
      const label = el("label", { class: "preset" }, cb, el("i", { class: "sw", style: `background:${p.color}` }), el("span", { class: "preset-name" }, p.label));
      if (p.id === "custom") {
        const out = el("output", {}, String(this.customSigma));
        const range = el("input", { type: "range", min: -3, max: 1, step: 0.05, value: Math.log10(this.customSigma), "aria-label": "Custom sigma" });
        range.oninput = () => {
          this.customSigma = +Math.pow(10, +range.value).toPrecision(2);
          out.textContent = String(this.customSigma);
          label.querySelector(".preset-name").textContent = `Normal σ = ${this.customSigma}`;
        };
        label.querySelector(".preset-name").textContent = `Normal σ = ${this.customSigma}`;
        label.append(el("span", { class: "preset-slider" }, range));
      }
      return label;
    });
    const legend = el("div", { class: "presets", role: "group", "aria-label": "Initializations to compare (legend)" }, this.presetEls);

    this.runBtn = el("button", { class: "btn", onclick: () => this.run() }, "Run the comparison");
    this.status = el("span", { class: "small muted lab-status" }, "All runs share the same data, order and random seed. Only the starting weights differ.");

    const charts = el("div", { class: "lab-charts" });
    this.accChart = new LineChart(charts, {
      title: "Accuracy on unseen test digits",
      yFormat: (v) => `${Math.round(v * 100)}%`,
      yDomain: [0, 1],
      xLabel: "training images seen",
    });
    this.lossChart = new LineChart(charts, {
      title: "Training loss (running average)",
      yFormat: (v) => v.toFixed(2),
      xLabel: "training images seen",
    });

    this.table = el("div", { class: "lab-table" });
    r.append(controls, el("div", { class: "lab-legend-row" }, legend, el("div", { class: "lab-run" }, this.runBtn, this.status)), charts, this.table);
  }

  async run() {
    if (this.running) return;
    this.running = true;
    this.runBtn.disabled = true;
    const active = PRESETS.filter((p) => p.on);
    if (!active.length) { this.status.textContent = "Pick at least one initialization."; this.running = false; this.runBtn.disabled = false; return; }
    const sizes = this.kind === "mini" ? [49, 6, 10] : [784, 16, 10];
    const X = this.kind === "mini" ? this.data.mini : this.data.full;
    const Y = this.data.labels;
    const { nTrain, testStart, n } = this.data;
    const total = nTrain * this.epochs;
    const B = 10, evalEvery = 500;
    const series = active.map((p) => ({ ...p, acc: [], loss: [], label: p.id === "custom" ? `Normal σ = ${this.customSigma}` : p.label }));
    const results = [];

    for (const [si, s] of series.entries()) {
      const cfg = { param: 0.5, bias: "zeros", biasParam: 0, seed: 7, activation: this.activation, ...s.cfg };
      if (s.id === "custom") cfg.param = this.customSigma;
      const net = new Network(sizes, this.activation).initialize(cfg);
      const initStats = probe(net, X, testStart, 200);
      const train = makeTrainer(net);
      const rng = mulberry32(99);
      const e0 = evaluate(net, X, Y, testStart, n);
      s.acc.push([0, e0.acc]);
      let seen = 0, runLoss = null, sinceEval = 0;
      for (let ep = 0; ep < this.epochs; ep++) {
        const order = shuffled(nTrain, rng);
        for (let b = 0; b < nTrain; b += B) {
          const cnt = Math.min(B, nTrain - b);
          const l = train(X, Y, order, b, cnt, this.lr) / cnt;
          runLoss = runLoss == null ? l : 0.97 * runLoss + 0.03 * (Number.isFinite(l) ? l : 10);
          seen += cnt; sinceEval += cnt;
          if (sinceEval >= evalEvery || seen === total) {
            sinceEval = 0;
            const e = evaluate(net, X, Y, testStart, n);
            s.acc.push([seen, e.acc]);
            s.loss.push([seen, Math.min(runLoss, 5)]);
            this.accChart.set(series.map((q) => ({ label: q.label, color: q.color, points: q.acc })), total);
            this.lossChart.set(series.map((q) => ({ label: q.label, color: q.color, points: q.loss })), total);
            this.status.textContent = `Training ${s.label} (${si + 1} of ${series.length}) · ${Math.round((seen / total) * 100)}%`;
            await new Promise((res) => setTimeout(res, 0));
          }
        }
      }
      const final = evaluate(net, X, Y, testStart, n);
      results.push({ s, final, init: initStats, end: probe(net, X, testStart, 200) });
      this.renderTable(results);
    }
    this.status.textContent = "Done. Hover over the charts to compare runs at any point.";
    this.running = false;
    this.runBtn.disabled = false;
  }

  renderTable(results) {
    const rows = results.map(({ s, final, init, end }) => `
      <tr>
        <td><i class="sw" style="background:${s.color}"></i>${s.label}</td>
        <td class="num">${pct(final.acc)}</td>
        <td class="num">${fmt(final.loss)}</td>
        <td>${diagnose(this.activation, init, end, final)}</td>
      </tr>`).join("");
    this.table.innerHTML = `
      <table class="results">
        <thead><tr><th>Initialization</th><th class="num">Test accuracy</th><th class="num">Test loss</th><th>What happened</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }
}

/** Look inside the hidden layer: symmetry, saturation and dead units. */
function probe(net, X, start, count) {
  const [nI, nH] = net.sizes;
  let sat = 0, tot = 0, maxZ = 0;
  const alive = new Uint8Array(nH);
  for (let s = start; s < start + count; s++) {
    const c = net.forward(X.subarray(s * nI, (s + 1) * nI));
    for (let j = 0; j < nH; j++) {
      if (Math.abs(c.z1[j]) > 4) sat++;
      maxZ = Math.max(maxZ, Math.abs(c.z1[j]));
      if (c.a1[j] > 0) alive[j] = 1;
      tot++;
    }
  }
  // identical hidden neurons? compare each row of W0 to the first
  let maxDiff = 0;
  const W = net.W[0];
  for (let j = 1; j < nH; j++)
    for (let i = 0; i < nI; i++) maxDiff = Math.max(maxDiff, Math.abs(W[j * nI + i] - W[i]));
  return { saturated: sat / tot, dead: nH - alive.reduce((a, b) => a + b, 0), symmetric: maxDiff < 1e-9, nH, maxZ };
}

function diagnose(activation, init, end, final) {
  if (end.symmetric) return `Every hidden neuron is still identical, so the ${end.nH} neurons act as one. Symmetry was never broken.`;
  if (activation === "relu" && end.dead > end.nH / 3) return `${end.dead} of ${end.nH} hidden ReLU neurons are dead (output 0 for every test image).`;
  if (activation !== "relu" && init.saturated > 0.3) return `${Math.round(init.saturated * 100)}% of hidden activations started saturated, so gradients were tiny at first.`;
  if (activation === "relu" && init.maxZ > 10) return `Weights started large, so hidden outputs reached ${Math.round(init.maxZ)} instead of a few units. The logits were huge, the softmax was confidently wrong, and the oversized first updates knocked training off course${end.dead ? ` (${end.dead} of ${end.nH} neurons ended dead)` : ""}.`;
  if (final.acc < 0.2) return "Barely better than guessing. The signal never got going.";
  if (init.maxZ < 0.05) return `Weights started so small that every hidden neuron gave nearly the same output (largest |z| was ${init.maxZ.toExponential(1)}). Learning stalled until the tiny differences grew.`;
  if (final.acc > 0.85) return "Healthy: signals and gradients were well scaled from the start.";
  return "Learned, though more slowly than the best runs.";
}
