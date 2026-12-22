// Core neural-network math: a two-layer perceptron (input → hidden → softmax output)
// written out explicitly so every intermediate value can be shown on screen.

// ---------------------------------------------------------------- random numbers
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rng) {
  let u = 0;
  while (u === 0) u = rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---------------------------------------------------------------- activations
const sig = (z) => 1 / (1 + Math.exp(-z));

export const ACTIVATIONS = {
  sigmoid: {
    name: "Sigmoid",
    f: sig,
    df: (z) => { const s = sig(z); return s * (1 - s); },
    tex: "\\sigma(z) = \\dfrac{1}{1+e^{-z}}",
    dtex: "\\sigma'(z) = \\sigma(z)\\,(1-\\sigma(z))",
    sym: "\\sigma",
    range: [0, 1],
  },
  tanh: {
    name: "Tanh",
    f: Math.tanh,
    df: (z) => { const t = Math.tanh(z); return 1 - t * t; },
    tex: "\\tanh(z)",
    dtex: "\\tanh'(z) = 1-\\tanh^2(z)",
    sym: "\\tanh",
    range: [-1, 1],
  },
  relu: {
    name: "ReLU",
    f: (z) => (z > 0 ? z : 0),
    df: (z) => (z > 0 ? 1 : 0),
    tex: "\\mathrm{ReLU}(z) = \\max(0, z)",
    dtex: "\\mathrm{ReLU}'(z) = [z>0]",
    sym: "\\mathrm{ReLU}",
    range: [0, null],
  },
};

// ---------------------------------------------------------------- initialization
export const INIT_SCHEMES = {
  xavier: {
    label: "Xavier / Glorot",
    param: null,
    tex: "w \\sim \\mathcal{N}\\!\\left(0,\\ \\tfrac{2}{n_\\text{in}+n_\\text{out}}\\right)",
    note: "Keeps the variance of signals roughly constant from layer to layer. A sensible default for sigmoid and tanh.",
  },
  he: {
    label: "He / Kaiming",
    param: null,
    tex: "w \\sim \\mathcal{N}\\!\\left(0,\\ \\tfrac{2}{n_\\text{in}}\\right)",
    note: "Twice Xavier's variance, to make up for ReLU zeroing half its inputs. The usual choice for ReLU.",
  },
  normal: {
    label: "Normal (σ)",
    param: { name: "σ", min: 0.001, max: 3, step: 0.001, def: 0.5, log: true },
    tex: "w \\sim \\mathcal{N}(0,\\ \\sigma^2)",
    note: "Gaussian noise with a fixed spread. Too small and signals fade; too large and activations blow up (ReLU) or saturate (sigmoid, tanh).",
  },
  uniform: {
    label: "Uniform (±a)",
    param: { name: "a", min: 0.001, max: 3, step: 0.001, def: 0.5, log: true },
    tex: "w \\sim \\mathcal{U}(-a,\\ a)",
    note: "Every value in [−a, a] is equally likely. Behaves much like a normal with σ ≈ a/√3.",
  },
  constant: {
    label: "Constant (c)",
    param: { name: "c", min: -1, max: 1, step: 0.01, def: 0.1, log: false },
    tex: "w = c",
    note: "Every weight starts identical. Each hidden neuron then computes the same thing and gets the same gradient, so they can never tell themselves apart (the symmetry problem).",
  },
  zeros: {
    label: "All zeros",
    param: null,
    tex: "w = 0",
    note: "The extreme case of symmetry. Hidden neurons all output the same value and their errors are exactly zero, so the first layer never learns.",
  },
};

export const BIAS_SCHEMES = {
  zeros: { label: "Zeros", param: null },
  constant: { label: "Constant", param: { name: "b", min: -3, max: 3, step: 0.05, def: 0.5 } },
  normal: { label: "Normal (σ)", param: { name: "σ", min: 0.01, max: 2, step: 0.01, def: 0.5 } },
};

export const DEFAULT_INIT = {
  scheme: "he",
  param: 0.5,
  bias: "zeros",
  biasParam: 0.5,
  seed: 42,
  activation: "relu",
};

// ---------------------------------------------------------------- the network
export class Network {
  /** @param {number[]} sizes [nIn, nHidden, nOut] */
  constructor(sizes, activation = "relu") {
    this.sizes = sizes.slice();
    this.activation = activation;
    const [nI, nH, nO] = sizes;
    this.W = [new Float64Array(nH * nI), new Float64Array(nO * nH)];
    this.b = [new Float64Array(nH), new Float64Array(nO)];
  }

  get act() { return ACTIVATIONS[this.activation]; }

  /** Weight from neuron i (previous layer) into neuron j of weight layer l (0: input→hidden, 1: hidden→output). */
  w(l, j, i) { return this.W[l][j * this.sizes[l] + i]; }
  setW(l, j, i, v) { this.W[l][j * this.sizes[l] + i] = v; }

  clone() {
    const n = new Network(this.sizes, this.activation);
    n.W = this.W.map((a) => a.slice());
    n.b = this.b.map((a) => a.slice());
    return n;
  }

  initialize(cfg) {
    const rng = mulberry32(cfg.seed >>> 0);
    this.activation = cfg.activation;
    for (let l = 0; l < 2; l++) {
      const fanIn = this.sizes[l], fanOut = this.sizes[l + 1];
      const W = this.W[l];
      for (let k = 0; k < W.length; k++) {
        let v = 0;
        switch (cfg.scheme) {
          case "xavier": v = gaussian(rng) * Math.sqrt(2 / (fanIn + fanOut)); break;
          case "he": v = gaussian(rng) * Math.sqrt(2 / fanIn); break;
          case "normal": v = gaussian(rng) * cfg.param; break;
          case "uniform": v = (rng() * 2 - 1) * cfg.param; break;
          case "constant": v = cfg.param; break;
          case "zeros": v = 0; break;
        }
        W[k] = v;
      }
      const b = this.b[l];
      for (let k = 0; k < b.length; k++) {
        b[k] = cfg.bias === "constant" ? cfg.biasParam
          : cfg.bias === "normal" ? gaussian(rng) * cfg.biasParam : 0;
      }
    }
    return this;
  }

  /** Full forward pass, keeping every intermediate quantity. */
  forward(x) {
    const [nI, nH, nO] = this.sizes;
    const act = this.act;
    const W0 = this.W[0], W1 = this.W[1], b0 = this.b[0], b1 = this.b[1];
    const s1 = new Float64Array(nH), z1 = new Float64Array(nH), a1 = new Float64Array(nH);
    for (let j = 0; j < nH; j++) {
      let s = 0;
      const off = j * nI;
      for (let i = 0; i < nI; i++) s += W0[off + i] * x[i];
      s1[j] = s;
      z1[j] = s + b0[j];
      a1[j] = act.f(z1[j]);
    }
    const s2 = new Float64Array(nO), z2 = new Float64Array(nO), p = new Float64Array(nO);
    let max = -Infinity;
    for (let k = 0; k < nO; k++) {
      let s = 0;
      const off = k * nH;
      for (let j = 0; j < nH; j++) s += W1[off + j] * a1[j];
      s2[k] = s;
      z2[k] = s + b1[k];
      if (z2[k] > max) max = z2[k];
    }
    let sum = 0;
    const e = new Float64Array(nO);
    for (let k = 0; k < nO; k++) { e[k] = Math.exp(z2[k] - max); sum += e[k]; }
    for (let k = 0; k < nO; k++) p[k] = e[k] / sum;
    return { x, s1, z1, a1, s2, z2, e, esum: sum, emax: max, p };
  }

  loss(c, y) { return -Math.log(Math.max(c.p[y], 1e-15)); }

  /** Backpropagation for a single example, returning every intermediate gradient. */
  backward(c, y) {
    const [nI, nH, nO] = this.sizes;
    const act = this.act;
    const W1 = this.W[1];
    const d2 = new Float64Array(nO);
    for (let k = 0; k < nO; k++) d2[k] = c.p[k] - (k === y ? 1 : 0);
    const dW1 = new Float64Array(nO * nH);
    for (let k = 0; k < nO; k++) for (let j = 0; j < nH; j++) dW1[k * nH + j] = d2[k] * c.a1[j];
    const back = new Float64Array(nH), dact = new Float64Array(nH), d1 = new Float64Array(nH);
    for (let j = 0; j < nH; j++) {
      let s = 0;
      for (let k = 0; k < nO; k++) s += W1[k * nH + j] * d2[k];
      back[j] = s;
      dact[j] = act.df(c.z1[j]);
      d1[j] = s * dact[j];
    }
    const dW0 = new Float64Array(nH * nI);
    for (let j = 0; j < nH; j++) for (let i = 0; i < nI; i++) dW0[j * nI + i] = d1[j] * c.x[i];
    return { d2, back, dact, d1, dW: [dW0, dW1], db: [d1, d2] };
  }

  applyGradients(g, lr) {
    for (let l = 0; l < 2; l++) {
      const W = this.W[l], dW = g.dW[l], b = this.b[l], db = g.db[l];
      for (let k = 0; k < W.length; k++) W[k] -= lr * dW[k];
      for (let k = 0; k < b.length; k++) b[k] -= lr * db[k];
    }
  }

  predict(x) {
    const c = this.forward(x);
    let best = 0;
    for (let k = 1; k < c.p.length; k++) if (c.p[k] > c.p[best]) best = k;
    return best;
  }
}

// ---------------------------------------------------------------- fast trainer
/**
 * Mini-batch SGD with preallocated buffers. Trains `count` examples starting at
 * position `start` of `order` (an index permutation) and returns the summed loss.
 */
export function makeTrainer(net) {
  const [nI, nH, nO] = net.sizes;
  const z1 = new Float64Array(nH), a1 = new Float64Array(nH), d1 = new Float64Array(nH);
  const z2 = new Float64Array(nO), p = new Float64Array(nO), d2 = new Float64Array(nO);
  const gW0 = new Float64Array(nH * nI), gW1 = new Float64Array(nO * nH);
  const gb0 = new Float64Array(nH), gb1 = new Float64Array(nO);

  return function trainBatch(X, Y, order, start, count, lr) {
    const act = net.act;
    const W0 = net.W[0], W1 = net.W[1], b0 = net.b[0], b1 = net.b[1];
    gW0.fill(0); gW1.fill(0); gb0.fill(0); gb1.fill(0);
    let lossSum = 0;
    for (let n = 0; n < count; n++) {
      const idx = order[start + n];
      const xo = idx * nI;
      const y = Y[idx];
      for (let j = 0; j < nH; j++) {
        let s = b0[j];
        const off = j * nI;
        for (let i = 0; i < nI; i++) s += W0[off + i] * X[xo + i];
        z1[j] = s;
        a1[j] = act.f(s);
      }
      let max = -Infinity;
      for (let k = 0; k < nO; k++) {
        let s = b1[k];
        const off = k * nH;
        for (let j = 0; j < nH; j++) s += W1[off + j] * a1[j];
        z2[k] = s;
        if (s > max) max = s;
      }
      let sum = 0;
      for (let k = 0; k < nO; k++) { p[k] = Math.exp(z2[k] - max); sum += p[k]; }
      for (let k = 0; k < nO; k++) p[k] /= sum;
      lossSum += -Math.log(Math.max(p[y], 1e-15));
      for (let k = 0; k < nO; k++) {
        d2[k] = p[k] - (k === y ? 1 : 0);
        gb1[k] += d2[k];
        const off = k * nH;
        for (let j = 0; j < nH; j++) gW1[off + j] += d2[k] * a1[j];
      }
      for (let j = 0; j < nH; j++) {
        let s = 0;
        for (let k = 0; k < nO; k++) s += W1[k * nH + j] * d2[k];
        d1[j] = s * act.df(z1[j]);
        gb0[j] += d1[j];
        if (d1[j] !== 0) {
          const off = j * nI;
          for (let i = 0; i < nI; i++) gW0[off + i] += d1[j] * X[xo + i];
        }
      }
    }
    const s = lr / count;
    for (let k = 0; k < W0.length; k++) W0[k] -= s * gW0[k];
    for (let k = 0; k < W1.length; k++) W1[k] -= s * gW1[k];
    for (let k = 0; k < b0.length; k++) b0[k] -= s * gb0[k];
    for (let k = 0; k < b1.length; k++) b1[k] -= s * gb1[k];
    return lossSum;
  };
}

export function evaluate(net, X, Y, from, to) {
  const nI = net.sizes[0];
  let correct = 0, loss = 0;
  for (let n = from; n < to; n++) {
    const x = X.subarray(n * nI, (n + 1) * nI);
    const c = net.forward(x);
    let best = 0;
    for (let k = 1; k < 10; k++) if (c.p[k] > c.p[best]) best = k;
    if (best === Y[n]) correct++;
    loss += -Math.log(Math.max(c.p[Y[n]], 1e-15));
  }
  const n = to - from;
  return { acc: correct / n, loss: loss / n };
}

export function shuffled(n, rng) {
  const a = new Uint32Array(n);
  for (let i = 0; i < n; i++) a[i] = i;
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = a[i]; a[i] = a[j]; a[j] = t;
  }
  return a;
}
