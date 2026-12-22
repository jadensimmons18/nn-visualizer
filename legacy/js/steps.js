// Turns one training example into a narrated sequence of steps: the forward
// pass, the loss, backpropagation and the weight update. Both visualizations
// (small and full network) play the same script; only the drawing differs.

import { fmt, tn, tp, pct } from "./util.js";

/** Compute everything one SGD step involves, before and after the update. */
export function buildModel(net, x, y, lr) {
  const c = net.forward(x);
  const g = net.backward(c, y);
  const after = net.clone();
  after.applyGradients(g, lr);
  const c2 = after.forward(x);
  return { net, x, y, lr, c, g, after, c2, loss: net.loss(c, y), loss2: after.loss(c2, y) };
}

/** Value carried by an edge under a display mode. set: "ih" (input→hidden) or "ho" (hidden→output). */
export function edgeValue(m, set, to, from, mode) {
  const { net, c, g, lr } = m;
  if (set === "ih") {
    const k = to * net.sizes[0] + from;
    switch (mode) {
      case "weight": return net.W[0][k];
      case "product": return net.W[0][k] * c.x[from];
      case "grad": return -g.dW[0][k];
      case "delta": return -lr * g.dW[0][k];
    }
  } else {
    const k = to * net.sizes[1] + from;
    switch (mode) {
      case "weight": return net.W[1][k];
      case "product": return net.W[1][k] * c.a1[from];
      case "grad": return -g.dW[1][k];
      case "blame": return net.W[1][k] * g.d2[to];
      case "delta": return -lr * g.dW[1][k];
    }
  }
  return 0;
}

export const PHASES = {
  input: { label: "Input" },
  forward: { label: "Forward pass" },
  loss: { label: "Loss" },
  backward: { label: "Backpropagation" },
  update: { label: "Update" },
};

const H = (j) => `h_{${j + 1}}`;

/**
 * @param m     model from buildModel
 * @param opts  { follow: {layer:"h"|"o", index}|null, detail: {hidden:"neuron"|"layer", output:"neuron"|"layer"}, kind:"mini"|"full" }
 */
export function buildSteps(m, opts) {
  const { net, c, g, y, lr, after, c2 } = m;
  const [nI, nH, nO] = net.sizes;
  const act = net.act;
  const follow = opts.follow;
  const kind = opts.kind;
  const steps = [];

  const st = {
    h: new Uint8Array(nH), // hidden activations revealed
    o: new Uint8Array(nO), // logits revealed
    soft: false, loss: false,
    dO: false, gO: false,
    dH: new Uint8Array(nH),
    gH: false, upd: false, res: false,
  };
  const snap = () => ({ ...st, h: st.h.slice(), o: st.o.slice(), dH: st.dH.slice() });
  const push = (s) => steps.push({ weight: 1, focus: null, edges: null, partial: null, ...s, state: snap() });
  const isF = (layer, idx) => follow && follow.layer === layer && follow.index === idx;
  const fTag = (n, total) => `<span class="follow-tag">Following · ${n}/${total}</span>`;

  // ------------------------------------------------------------- input
  const zeros = Array.from(c.x).filter((v) => v === 0).length;
  push({
    phase: "input",
    label: "Input image",
    title: `The input: a handwritten ${y}`,
    weight: 1.3,
    html: kind === "mini"
      ? `<p>The original 28×28 image is averaged down to a 7×7 grid, so the network sees just <b>49 numbers</b>. Each pixel becomes one input neuron $x_i$, with 0 for blank paper and 1 for the darkest ink.</p>
         <p>The correct answer, the <em>label</em>, is $y = ${y}$. The network doesn't know it yet. It only finds out when we score its guess.</p>`
      : `<p>Each of the 28×28 = <b>784 pixels</b> becomes one input neuron $x_1, \\dots, x_{784}$, scaled to lie between 0 (blank) and 1 (full ink). ${zeros} of them are exactly zero: background that carries no signal.</p>
         <p>The label is $y = ${y}$. Every hidden neuron will look at all 784 pixels at once.</p>`,
  });

  // ------------------------------------------------------------- hidden layer
  const hiddenNeuron = (j) => {
    const terms = [];
    for (let i = 0; i < nI; i++) terms.push({ i, w: net.w(0, j, i), x: c.x[i], p: net.w(0, j, i) * c.x[i] });
    const nonzero = terms.filter((t) => t.x !== 0).length;
    const top = terms.slice().sort((a, b) => Math.abs(b.p) - Math.abs(a.p)).slice(0, 4);
    const ws = terms.map((t) => t.w);
    const wmin = Math.min(...ws), wmax = Math.max(...ws);
    const b = net.b[0][j];
    const sumEq = `$$\\begin{aligned} z_{${j + 1}} &= \\sum_{i=1}^{${nI}} w_{${j + 1},i}\\,x_i + b_{${j + 1}} \\\\ &= ${tn(c.s1[j])} + ${tp(b)} = ${tn(c.z1[j])} \\end{aligned}$$`;
    const actEq = `$$${H(j)} = ${act.sym}(z_{${j + 1}}) = ${act.sym}(${tn(c.z1[j])}) = ${tn(c.a1[j])}$$`;
    const focus = { layer: "h", index: j };

    if (isF("h", j)) {
      push({
        phase: "forward", label: `h${j + 1}: inputs`, focus, weight: 1.2,
        edges: { set: "ih", to: j, mode: "weight", dir: "fwd" },
        title: `Neuron $${H(j)}$ listens to every input`,
        html: `${fTag(1, 4)}<p>$${H(j)}$ has one wire, with its own weight, from each of the ${nI} inputs. On screen, colour shows each weight's sign (<span class="pos">clay = positive</span>, <span class="neg">blue = negative</span>) and thickness shows its size.</p>
               <p>This neuron's weights run from ${fmt(wmin)} to ${fmt(wmax)}. Together they act as a <em>template</em>: positive weights mark where it wants ink, negative weights where it wants blank paper.</p>`,
      });
      push({
        phase: "forward", label: `h${j + 1}: multiply`, focus, weight: 1.3,
        edges: { set: "ih", to: j, mode: "product", dir: "fwd" },
        title: `Multiply each input by its weight`,
        html: `${fTag(2, 4)}<p>Each wire carries $w_{${j + 1},i}\\,x_i$. Only ${nonzero} of the ${nI} inputs are non-zero; a blank pixel contributes nothing, however large its weight.</p>
               <table class="terms"><thead><tr><th>input</th><th>$x_i$</th><th>$w_{${j + 1},i}$</th><th>product</th></tr></thead><tbody>
               ${top.map((t) => `<tr><td>$x_{${t.i + 1}}$</td><td>${fmt(t.x)}</td><td>${fmt(t.w)}</td><td class="${t.p >= 0 ? "pos" : "neg"}">${fmt(t.p)}</td></tr>`).join("")}
               </tbody></table><p class="muted small">The four largest contributions.</p>`,
      });
      push({
        phase: "forward", label: `h${j + 1}: sum`, focus, weight: 1.2,
        edges: { set: "ih", to: j, mode: "product", dir: "fwd" },
        partial: { layer: "h", index: j, show: "z" },
        title: `Add it all up, plus the bias`,
        html: `${fTag(3, 4)}<p>The neuron adds up all ${nI} products, then adds its <em>bias</em> $b_{${j + 1}}$, a number that shifts how easily it fires.</p>${sumEq}
               <p>This is $z_{${j + 1}}$, the <em>pre-activation</em>. It can be any real number.</p>`,
      });
      st.h[j] = 1;
      push({
        phase: "forward", label: `h${j + 1}: activate`, focus, weight: 1.3,
        title: `Apply the activation`,
        showCurve: true,
        html: `${fTag(4, 4)}<p>Finally the neuron applies its activation, $${act.tex}$. This non-linearity is what lets stacked layers represent more than one straight-line rule.</p>${actEq}
               ${saturationNote(act, c.z1[j])}`,
      });
    } else {
      st.h[j] = 1;
      push({
        phase: "forward", label: `h${j + 1}`, focus, weight: 1,
        edges: { set: "ih", to: j, mode: "product", dir: "fwd" },
        title: `Hidden neuron $${H(j)}$ fires`,
        html: `<p>$${H(j)}$ weighs all ${nI} inputs, adds its bias, then applies the ${act.name.toLowerCase()}.</p>${sumEq}${actEq}`,
      });
    }
  };

  if (opts.detail.hidden === "neuron") {
    for (let j = 0; j < nH; j++) hiddenNeuron(j);
  } else {
    if (follow && follow.layer === "h") hiddenNeuron(follow.index);
    for (let j = 0; j < nH; j++) st.h[j] = 1;
    const vals = Array.from(c.a1);
    const mostActive = vals.indexOf(Math.max(...vals));
    push({
      phase: "forward", label: "Hidden layer", weight: 1.4,
      edges: { set: "ih", to: "all", mode: "product", dir: "fwd" },
      title: follow?.layer === "h" ? `The other ${nH - 1} hidden neurons do the same, in parallel` : `All ${nH} hidden neurons fire at once`,
      html: `<p>Every hidden neuron $j = 1,\\dots,${nH}$ runs the same recipe with its own ${nI} weights and its own bias:</p>
             $$h_j = ${act.sym}\\Big(\\sum_{i=1}^{${nI}} w_{j,i}\\,x_i + b_j\\Big)$$
             <p>In matrix form that's a single product, $\\mathbf h = ${act.sym}(W\\mathbf x + \\mathbf b)$, with ${(nI * nH).toLocaleString()} weights in $W$. The strongest response here comes from $${H(mostActive)} = ${tn(c.a1[mostActive])}$.</p>`,
    });
  }

  // ------------------------------------------------------------- output layer
  const outputNeuron = (k) => {
    const terms = [];
    for (let j = 0; j < nH; j++) terms.push({ j, v: net.w(1, k, j), h: c.a1[j], p: net.w(1, k, j) * c.a1[j] });
    const cb = net.b[1][k];
    const tt = terms.map((t) => `${tp(t.v, 2)}\\cdot${tp(t.h, 2)}`);
    const expanded = nH <= 6
      ? `${tt.slice(0, 2).join(" + ")} \\\\ &\\quad + ${tt.slice(2, 4).join(" + ")} \\\\ &\\quad + ${tt.slice(4).join(" + ")} \\\\ &\\quad + ${tp(cb, 2)}`
      : `\\sum_{j=1}^{${nH}} v_{${k},j}\\,h_j + c_{${k}}`;
    const eq = `$$\\begin{aligned} u_{${k}} &= ${expanded} \\\\ &= ${tn(c.z2[k])} \\end{aligned}$$`;
    const focus = { layer: "o", index: k };
    if (isF("o", k)) {
      const rows = terms.slice().sort((a, b) => Math.abs(b.p) - Math.abs(a.p)).slice(0, 6);
      push({
        phase: "forward", label: `o${k}: inputs`, focus, weight: 1.2,
        edges: { set: "ho", to: k, mode: "weight", dir: "fwd" },
        title: `Output neuron ${k} listens to the hidden layer`,
        html: `${fTag(1, 3)}<p>Output neuron ${k} is the network's vote for "this is a ${k}". Its inputs are the ${nH} hidden activations, each on a wire with weight $v_{${k},j}$.</p>
               <p>It doesn't see pixels at all, only how strongly each hidden feature responded.</p>`,
      });
      push({
        phase: "forward", label: `o${k}: multiply`, focus, weight: 1.2,
        edges: { set: "ho", to: k, mode: "product", dir: "fwd" },
        title: `Weigh each hidden feature`,
        html: `${fTag(2, 3)}<table class="terms"><thead><tr><th>from</th><th>$h_j$</th><th>$v_{${k},j}$</th><th>product</th></tr></thead><tbody>
               ${rows.map((t) => `<tr><td>$${H(t.j)}$</td><td>${fmt(t.h)}</td><td>${fmt(t.v)}</td><td class="${t.p >= 0 ? "pos" : "neg"}">${fmt(t.p)}</td></tr>`).join("")}
               </tbody></table>${nH > 6 ? `<p class="muted small">The six largest of ${nH} terms.</p>` : ""}`,
      });
      st.o[k] = 1;
      push({
        phase: "forward", label: `o${k}: sum`, focus, weight: 1.2,
        edges: { set: "ho", to: k, mode: "product", dir: "fwd" },
        title: `Sum to a logit`,
        html: `${fTag(3, 3)}${eq}<p>This raw score $u_{${k}}$ is called a <em>logit</em>. There's no activation here; the output layer turns logits into probabilities all at once with the softmax.</p>`,
      });
    } else {
      st.o[k] = 1;
      push({
        phase: "forward", label: `o${k}`, focus,
        edges: { set: "ho", to: k, mode: "product", dir: "fwd" },
        title: `Output neuron ${k} scores the digit "${k}"`,
        html: `<p>A weighted sum of the ${nH} hidden activations plus a bias $c_{${k}}$:</p>${eq}`,
      });
    }
  };

  if (opts.detail.output === "neuron") {
    for (let k = 0; k < nO; k++) outputNeuron(k);
  } else {
    if (follow && follow.layer === "o") outputNeuron(follow.index);
    for (let k = 0; k < nO; k++) st.o[k] = 1;
    push({
      phase: "forward", label: "Output logits", weight: 1.2,
      edges: { set: "ho", to: "all", mode: "product", dir: "fwd" },
      title: `Ten output neurons compute their logits`,
      html: `<p>Each output neuron $k$ sums the hidden activations with its own weights: $u_k = \\sum_j v_{k,j}\\,h_j + c_k$. The largest logit is $u_{${argmax(c.z2)}} = ${tn(c.z2[argmax(c.z2)])}$.</p>`,
    });
  }

  // ------------------------------------------------------------- softmax + loss
  const pred = argmax(c.p);
  st.soft = true;
  push({
    phase: "forward", label: "Softmax", weight: 1.3,
    title: `Softmax turns logits into probabilities`,
    html: `<p>Exponentiate every logit (making it positive), then divide by the total so they sum to 1:</p>
           $$p_k = \\frac{e^{u_k}}{\\sum_{m=0}^{9} e^{u_m}}$$
           <p>The network's best guess is <b>${pred}</b> with $p_{${pred}} = ${tn(c.p[pred])}$. The true digit ${y} gets $p_{${y}} = ${tn(c.p[y])}$.
           ${pred === y ? "Right answer, but backprop will still push the probability closer to 1." : "Wrong answer, so there's plenty for backprop to correct."}</p>`,
  });

  st.loss = true;
  push({
    phase: "loss", label: "Loss", weight: 1.4, focus: { layer: "o", index: y },
    title: `Score the guess: cross-entropy loss`,
    html: `<p>The loss only looks at the probability given to the correct digit:</p>
           $$L = -\\ln p_{y} = -\\ln(${tn(c.p[y])}) = ${tn(m.loss)}$$
           <p>A perfect, confident answer ($p_y = 1$) costs 0. A uniform guess costs $\\ln 10 \\approx 2.303$. The rest of training is about making this number smaller, and to do that we need to know how <em>every</em> weight affects it.</p>`,
  });

  // ------------------------------------------------------------- backprop: output
  st.dO = true;
  push({
    phase: "backward", label: "Output errors", weight: 1.4,
    title: `Backprop begins: the error at each output`,
    html: `<p>For softmax combined with cross-entropy, the derivative of the loss with respect to each logit is remarkably simple:</p>
           $$\\delta_k = \\frac{\\partial L}{\\partial u_k} = p_k - [k = y]$$
           <p>For the true digit, $\\delta_{${y}} = ${tn(c.p[y])} - 1 = ${tn(g.d2[y])}$: negative, meaning <em>raise this logit</em>. Every other digit has $\\delta_k = p_k > 0$: <em>lower it</em>, in proportion to how much it was wrongly believed.</p>`,
  });

  if (follow && follow.layer === "o") {
    const k = follow.index;
    const focus = { layer: "o", index: k };
    push({
      phase: "backward", label: `o${k}: error`, focus, weight: 1.2,
      title: `Output ${k}'s share of the blame`,
      html: `${fTag(1, 2)}$$\\delta_{${k}} = p_{${k}} - [${k} = ${y}] = ${tn(c.p[k])} - ${k === y ? 1 : 0} = ${tn(g.d2[k])}$$
             <p>${k === y ? "This is the correct digit, so its error is negative: the network should have been more confident here." : `Digit ${k} is wrong, so any probability it received counts as error. The more it was believed, the bigger the correction.`}</p>`,
    });
    const rows = [];
    for (let j = 0; j < nH; j++) rows.push({ j, h: c.a1[j], gr: g.dW[1][k * nH + j] });
    rows.sort((a, b) => Math.abs(b.gr) - Math.abs(a.gr));
    push({
      phase: "backward", label: `o${k}: gradients`, focus, weight: 1.3,
      edges: { set: "ho", to: k, mode: "grad", dir: "bwd" },
      title: `Gradients for output ${k}'s weights`,
      html: `${fTag(2, 2)}<p>By the chain rule, each incoming weight's gradient is the neuron's error times the activation on that wire:</p>
             $$\\frac{\\partial L}{\\partial v_{${k},j}} = \\delta_{${k}}\\, h_j, \\qquad \\frac{\\partial L}{\\partial c_{${k}}} = \\delta_{${k}} = ${tn(g.d2[k])}$$
             <table class="terms"><thead><tr><th>wire</th><th>$h_j$</th><th>gradient</th></tr></thead><tbody>
             ${rows.slice(0, 6).map((r) => `<tr><td>$${H(r.j)}\\to${k}$</td><td>${fmt(r.h)}</td><td class="${r.gr <= 0 ? "pos" : "neg"}">${fmt(r.gr, 4)}</td></tr>`).join("")}
             </tbody></table><p class="muted small">Wires from strongly active hidden neurons get the largest share. On screen, colour shows the direction each weight will move.</p>`,
    });
  }

  st.gO = true;
  push({
    phase: "backward", label: "Output gradients", weight: 1.3,
    edges: { set: "ho", to: "all", mode: "grad", dir: "bwd" },
    title: `Gradients for all ${nH * nO} hidden→output weights`,
    html: `<p>Every weight into the output layer gets the same rule, error times input:</p>
           $$\\frac{\\partial L}{\\partial v_{k,j}} = \\delta_k\\, h_j$$
           <p>The wires now show the direction each weight will move (<span class="pos">clay: up</span>, <span class="neg">blue: down</span>). Wires into digit ${y} brighten (strengthen) and wires into the wrongly believed digits dim.</p>`,
  });

  // ------------------------------------------------------------- backprop: hidden
  const hiddenDelta = (j) => {
    const focus = { layer: "h", index: j };
    const terms = [];
    for (let k = 0; k < nO; k++) terms.push({ k, v: net.w(1, k, j), d: g.d2[k], p: net.w(1, k, j) * g.d2[k] });
    const top = terms.slice().sort((a, b) => Math.abs(b.p) - Math.abs(a.p)).slice(0, 4);
    const eq = `$$\\begin{aligned} \\delta^{h}_{${j + 1}} &= ${act.sym}'(z_{${j + 1}}) \\sum_{k=0}^{9} v_{k,${j + 1}}\\,\\delta_k \\\\ &= ${tp(g.dact[j])} \\times ${tp(g.back[j], 4)} = ${tn(g.d1[j], 4)} \\end{aligned}$$`;
    if (isF("h", j)) {
      push({
        phase: "backward", label: `h${j + 1}: collect`, focus, weight: 1.4,
        edges: { set: "ho", from: j, mode: "blame", dir: "bwd" },
        title: `Errors flow backwards into $${H(j)}$`,
        html: `${fTag(1, 3)}<p>$${H(j)}$ influenced all ten outputs, so it collects error from all ten, each sent back along the same wire, scaled by that wire's weight:</p>
               $$\\sum_{k} v_{k,${j + 1}}\\,\\delta_k = ${tn(g.back[j], 4)}$$
               <table class="terms"><thead><tr><th>from</th><th>$v_{k,${j + 1}}$</th><th>$\\delta_k$</th><th>blame</th></tr></thead><tbody>
               ${top.map((t) => `<tr><td>output ${t.k}</td><td>${fmt(t.v)}</td><td>${fmt(t.d)}</td><td class="${t.p >= 0 ? "pos" : "neg"}">${fmt(t.p, 4)}</td></tr>`).join("")}
               </tbody></table>`,
      });
      st.dH[j] = 1;
      push({
        phase: "backward", label: `h${j + 1}: slope`, focus, weight: 1.4,
        showCurve: "deriv",
        title: `Scale by the activation's slope`,
        html: `${fTag(2, 3)}<p>The chain rule passes through the activation, so the collected blame is multiplied by its local slope at $z_{${j + 1}} = ${tn(c.z1[j])}$:</p>${eq}
               ${slopeNote(act, c.z1[j], g.dact[j])}`,
      });
      const nz = Array.from(c.x).filter((v) => v !== 0).length;
      push({
        phase: "backward", label: `h${j + 1}: gradients`, focus, weight: 1.4,
        edges: { set: "ih", to: j, mode: "grad", dir: "bwd" },
        title: `Gradients for $${H(j)}$'s ${nI} input weights`,
        html: `${fTag(3, 3)}$$\\frac{\\partial L}{\\partial w_{${j + 1},i}} = \\delta^{h}_{${j + 1}}\\, x_i, \\qquad \\frac{\\partial L}{\\partial b_{${j + 1}}} = \\delta^{h}_{${j + 1}} = ${tn(g.d1[j], 4)}$$
               <p>The gradient is simply a scaled copy of the input image: only the ${nz} non-blank pixels receive any update. In weight space this neuron is being nudged ${g.d1[j] < 0 ? "<em>towards</em> this digit's shape" : "<em>away from</em> this digit's shape"}.</p>`,
      });
    } else {
      st.dH[j] = 1;
      push({
        phase: "backward", label: `δh${j + 1}`, focus, weight: 1,
        edges: { set: "ho", from: j, mode: "blame", dir: "bwd" },
        title: `Blame reaches hidden neuron $${H(j)}$`,
        html: `<p>It gathers the output errors along its outgoing wires, then scales the total by the slope of its activation:</p>${eq}`,
      });
    }
  };

  if (opts.detail.hidden === "neuron") {
    for (let j = 0; j < nH; j++) hiddenDelta(j);
  } else {
    if (follow && follow.layer === "h") hiddenDelta(follow.index);
    for (let j = 0; j < nH; j++) st.dH[j] = 1;
    push({
      phase: "backward", label: "Hidden errors", weight: 1.4,
      edges: { set: "ho", to: "all", mode: "blame", dir: "bwd" },
      title: follow?.layer === "h" ? `The other hidden neurons receive their blame` : `Errors flow back into all ${nH} hidden neurons`,
      html: `<p>Every hidden neuron gathers error from the outputs and scales it by its activation's slope:</p>
             $$\\boldsymbol\\delta^{h} = ${act.sym}'(\\mathbf z) \\odot \\left(V^{\\top} \\boldsymbol\\delta\\right)$$
             <p>This is the heart of backpropagation: one backward matrix product hands error to a whole layer, reusing work instead of recomputing it for every weight.</p>`,
    });
  }

  st.gH = true;
  push({
    phase: "backward", label: "Input gradients", weight: 1.4,
    edges: { set: "ih", to: "all", mode: "grad", dir: "bwd" },
    title: `Gradients for all ${(nI * nH).toLocaleString()} input→hidden weights`,
    html: `<p>Same rule as before, the neuron's error times the signal on the wire:</p>
           $$\\frac{\\partial L}{\\partial w_{j,i}} = \\delta^{h}_j\\, x_i$$
           <p>We now know which direction to move every single parameter, all ${(nI * nH + nH + nH * nO + nO).toLocaleString()} of them, from one backward sweep.</p>`,
  });

  // ------------------------------------------------------------- update
  if (follow) {
    const l = follow.layer === "h" ? 0 : 1;
    const idx = follow.index;
    const fan = net.sizes[l];
    const rows = [];
    for (let i = 0; i < fan; i++) {
      const k = idx * fan + i;
      rows.push({ i, before: net.W[l][k], after: after.W[l][k] });
    }
    rows.sort((a, b) => Math.abs(b.after - b.before) - Math.abs(a.after - a.before));
    const name = l === 0 ? `$${H(idx)}$` : `output ${idx}`;
    const wname = (i) => (l === 0 ? `w_{${idx + 1},${i + 1}}` : `v_{${idx},${i + 1}}`);
    push({
      phase: "update", label: "Update (followed)", focus: follow, weight: 1.3,
      edges: { set: l === 0 ? "ih" : "ho", to: idx, mode: "delta", dir: "fwd" },
      title: `${name.charAt(0).toUpperCase() + name.slice(1)} updates its weights`,
      html: `<p>Each weight steps against its gradient, scaled by the learning rate $\\eta = ${lr}$:</p>
             <table class="terms"><thead><tr><th>parameter</th><th>before</th><th>after</th><th>change</th></tr></thead><tbody>
             ${rows.slice(0, 3).map((r) => `<tr><td>$${wname(r.i)}$</td><td>${fmt(r.before, 4)}</td><td>${fmt(r.after, 4)}</td><td class="${r.after >= r.before ? "pos" : "neg"}">${fmt(r.after - r.before, 4)}</td></tr>`).join("")}
             <tr><td>bias</td><td>${fmt(net.b[l][idx], 4)}</td><td>${fmt(after.b[l][idx], 4)}</td><td class="${after.b[l][idx] >= net.b[l][idx] ? "pos" : "neg"}">${fmt(after.b[l][idx] - net.b[l][idx], 4)}</td></tr>
             </tbody></table>`,
    });
  }

  st.upd = true;
  push({
    phase: "update", label: "Gradient step", weight: 1.4,
    edges: { set: "both", to: "all", mode: "delta", dir: "fwd" },
    title: `Take one small step downhill`,
    html: `<p>Gradient descent moves every parameter a little against its gradient:</p>
           $$\\theta \\leftarrow \\theta - \\eta\\,\\frac{\\partial L}{\\partial \\theta}, \\qquad \\eta = ${lr}$$
           <p>The learning rate $\\eta$ sets the step size. Too small and learning crawls; too large and the step overshoots the valley.</p>`,
  });

  st.res = true;
  const better = m.loss2 < m.loss;
  push({
    phase: "update", label: "Result", weight: 1.6,
    focus: { layer: "o", index: y },
    title: better ? `Run it again: the loss went down` : `Run it again: the loss did not improve`,
    html: `<p>Same image, updated weights. The forward pass now gives:</p>
           <table class="terms"><thead><tr><th></th><th>before</th><th>after</th></tr></thead><tbody>
           <tr><td>$p_{${y}}$ (correct digit)</td><td>${pct(c.p[y])}</td><td>${pct(c2.p[y])}</td></tr>
           <tr><td>loss $L$</td><td>${fmt(m.loss)}</td><td>${fmt(m.loss2)}</td></tr>
           <tr><td>prediction</td><td>${pred}</td><td>${argmax(c2.p)}</td></tr>
           </tbody></table>
           <p>${better ? "One example, one small nudge. Real training repeats this tens of thousands of times over different digits, and the nudges add up to a network that reads handwriting." : "With this learning rate or initialization the step didn't help. Try a smaller $\\eta$, or look at whether the hidden neurons are saturated or identical."}</p>`,
  });

  return steps;
}

function argmax(a) {
  let b = 0;
  for (let k = 1; k < a.length; k++) if (a[k] > a[b]) b = k;
  return b;
}

function saturationNote(act, z) {
  if (act.name === "ReLU") {
    return z <= 0
      ? `<p class="note">Its pre-activation is negative, so ReLU outputs exactly 0: this neuron is <em>silent</em> for this image and will pass back no gradient.</p>`
      : `<p class="note">Positive input, so ReLU passes it straight through.</p>`;
  }
  if (Math.abs(z) > 4) {
    return `<p class="note">$|z| > 4$: the neuron is <em>saturated</em>, pinned near the flat end of its curve. That will matter during backprop.</p>`;
  }
  return "";
}

function slopeNote(act, z, d) {
  if (act.name === "ReLU") {
    return d === 0
      ? `<p class="note">ReLU's slope is 0 for negative $z$, so this neuron receives <em>no</em> gradient from this example. If that happens for every image it is a "dead" neuron.</p>`
      : `<p class="note">ReLU's slope is exactly 1 here, so blame passes through undiminished.</p>`;
  }
  if (d < 0.02) {
    return `<p class="note">The slope is only ${fmt(d, 4)}: the neuron is saturated, so the error almost vanishes. This is the <em>vanishing gradient</em> problem, and large initial weights make it common.</p>`;
  }
  return `<p class="note">${act.name === "Sigmoid" ? "The sigmoid's slope never exceeds 0.25, so each layer shrinks the signal at least fourfold." : "Tanh's slope peaks at 1 when z = 0."}</p>`;
}
