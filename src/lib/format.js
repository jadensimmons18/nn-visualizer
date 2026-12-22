// Number formatting, colour scales and canvas heatmaps shared by every component.

/** Human-readable number with a true minus sign. */
export function fmt(v, d = 3) {
  if (!Number.isFinite(v)) return "—";
  const s = Math.abs(v) < 0.5 * 10 ** -d ? (0).toFixed(d) : v.toFixed(d);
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

/** Subscript digits: 12 → ₁₂ */
export const sub = (n) => String(n).split("").map((d) => "₀₁₂₃₄₅₆₇₈₉"[+d] ?? d).join("");

// ---------------------------------------------------------------- colour

export const COLORS = {
  ink: "#141413",
  paper: "#faf9f5",
  pos: [196, 82, 46], // warm pole (clay)
  neg: [35, 112, 205], // cool pole (blue)
  mid: [236, 234, 226], // neutral grey midpoint
};

const lerp = (a, b, t) => a + (b - a) * t;

/** Diverging colour for v in [−max, max]: blue ← neutral → clay. Returns [r,g,b]. */
export function divergingRGB(v, max) {
  const t = max > 0 ? Math.max(-1, Math.min(1, v / max)) : 0;
  const pole = t >= 0 ? COLORS.pos : COLORS.neg;
  const a = Math.pow(Math.abs(t), 0.75);
  return [0, 1, 2].map((i) => Math.round(lerp(COLORS.mid[i], pole[i], a)));
}

export function diverging(v, max) {
  const [r, g, b] = divergingRGB(v, max);
  return `rgb(${r},${g},${b})`;
}

/** Signed colour (pole only), with optional alpha. */
export function signColor(v, alpha = 1) {
  const c = v >= 0 ? COLORS.pos : COLORS.neg;
  return `rgba(${c[0]},${c[1]},${c[2]},${alpha})`;
}

/** Greyscale ink for a pixel intensity in [0, 1] (0 = paper, 1 = ink). */
export function inkRGB(v) {
  const t = Math.max(0, Math.min(1, v));
  return [Math.round(lerp(244, 26, t)), Math.round(lerp(242, 25, t)), Math.round(lerp(236, 22, t))];
}

export function ink(v) {
  const [r, g, b] = inkRGB(v);
  return `rgb(${r},${g},${b})`;
}

export function maxAbs(arr) {
  let m = 0;
  for (let k = 0; k < arr.length; k++) {
    const a = Math.abs(arr[k]);
    if (a > m) m = a;
  }
  return m;
}

/** Draw a square grid heatmap (e.g. 28×28 weights) into a canvas. */
export function drawHeatmap(canvas, values, side, { mode = "diverging", max = null } = {}) {
  if (canvas.width !== side) { canvas.width = side; canvas.height = side; }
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
  ctx.putImageData(img, 0, 0);
}
