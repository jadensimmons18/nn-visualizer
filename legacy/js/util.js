// Small shared helpers: number formatting, math typesetting and colour scales.

/** Human-readable number with a true minus sign. */
export function fmt(v, d = 3) {
  if (!Number.isFinite(v)) return "—";
  let s = Math.abs(v) < 0.5 * 10 ** -d ? (0).toFixed(d) : v.toFixed(d);
  return s.replace("-", "−");
}

/** Number for use inside TeX. */
export function tn(v, d = 3) {
  if (!Number.isFinite(v)) return "\\text{—}";
  return Math.abs(v) < 0.5 * 10 ** -d ? (0).toFixed(d) : v.toFixed(d);
}

/** Number for use as a factor inside TeX: negatives get parentheses. */
export function tp(v, d = 3) {
  const s = tn(v, d);
  return s.startsWith("-") ? `(${s})` : s;
}

export function pct(v, d = 1) {
  return `${(v * 100).toFixed(d)}%`;
}

/** Render $…$ (inline) and $$…$$ (display) math in an HTML string with KaTeX. */
export function texify(html) {
  const k = window.katex;
  const render = (src, display) =>
    k ? k.renderToString(src, { throwOnError: false, displayMode: display, strict: false })
      : `<code>${src}</code>`;
  return html
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, s) => render(s, true))
    .replace(/\$([^$]+?)\$/g, (_, s) => render(s, false));
}

export function tex(src, display = false) {
  return texify(display ? `$$${src}$$` : `$${src}$`);
}

// ---------------------------------------------------------------- colour

export const COLORS = {
  ink: "#141413",
  paper: "#faf9f5",
  neutral: "#e9e6dd",
  pos: [196, 82, 46],   // warm pole (clay)
  neg: [35, 112, 205],  // cool pole (blue)
  mid: [236, 234, 226], // neutral grey midpoint
};

function lerp(a, b, t) { return a + (b - a) * t; }

/** Diverging colour for v in [−max, max]: blue ← neutral → clay. Returns [r,g,b]. */
export function divergingRGB(v, max) {
  const t = max > 0 ? Math.max(-1, Math.min(1, v / max)) : 0;
  const pole = t >= 0 ? COLORS.pos : COLORS.neg;
  const a = Math.pow(Math.abs(t), 0.75);
  return [
    Math.round(lerp(COLORS.mid[0], pole[0], a)),
    Math.round(lerp(COLORS.mid[1], pole[1], a)),
    Math.round(lerp(COLORS.mid[2], pole[2], a)),
  ];
}

export function diverging(v, max) {
  const [r, g, b] = divergingRGB(v, max);
  return `rgb(${r},${g},${b})`;
}

/** Signed colour (pole only), with alpha from magnitude. */
export function signColor(v, alpha = 1) {
  const c = v >= 0 ? COLORS.pos : COLORS.neg;
  return `rgba(${c[0]},${c[1]},${c[2]},${alpha})`;
}

/** Greyscale ink for a pixel intensity in [0, 1] (0 = paper, 1 = ink). */
export function inkRGB(v) {
  const t = Math.max(0, Math.min(1, v));
  return [
    Math.round(lerp(244, 26, t)),
    Math.round(lerp(242, 25, t)),
    Math.round(lerp(236, 22, t)),
  ];
}
export function ink(v) {
  const [r, g, b] = inkRGB(v);
  return `rgb(${r},${g},${b})`;
}

export function maxAbs(arr) {
  let m = 0;
  for (let k = 0; k < arr.length; k++) { const a = Math.abs(arr[k]); if (a > m) m = a; }
  return m;
}

/** Draw a square grid heatmap (e.g. 28×28 weights) into a canvas. */
export function drawHeatmap(canvas, values, side, { mode = "diverging", max = null } = {}) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(side, side);
  const m = max ?? maxAbs(values);
  for (let k = 0; k < side * side; k++) {
    const rgb = mode === "ink" ? inkRGB(values[k]) : divergingRGB(values[k], m || 1);
    img.data[k * 4] = rgb[0];
    img.data[k * 4 + 1] = rgb[1];
    img.data[k * 4 + 2] = rgb[2];
    img.data[k * 4 + 3] = 255;
  }
  if (canvas.width !== side) { canvas.width = side; canvas.height = side; }
  ctx.putImageData(img, 0, 0);
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

export const SVGNS = "http://www.w3.org/2000/svg";
export function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) node.setAttribute(k, v);
  return node;
}

export const sub = (n) => String(n).split("").map((d) => "₀₁₂₃₄₅₆₇₈₉"[+d] ?? d).join("");
