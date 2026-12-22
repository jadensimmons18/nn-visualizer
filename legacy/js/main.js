import { loadMNIST } from "./data.js";
import { DEFAULT_INIT } from "./nn.js";
import { Lesson } from "./walkthrough.js";
import { MiniView } from "./mini-view.js";
import { FullView } from "./full-view.js";
import { Lab } from "./lab.js";
import { drawHeatmap, el, tex } from "./util.js";

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// ------------------------------------------------------------------ smooth scrolling
function setupScrolling() {
  let lenis = null;
  if (window.Lenis && !reduceMotion) {
    // lerp 0.3 = light smoothing, just a touch softer than native scrolling (Lenis default is 0.1)
    lenis = new window.Lenis({ lerp: 0.2, smoothWheel: true });
    const raf = (t) => { lenis.raf(t); requestAnimationFrame(raf); };
    requestAnimationFrame(raf);
  } else {
    document.documentElement.style.scrollBehavior = "smooth";
  }
  document.querySelectorAll('a[href^="#"]').forEach((a) => {
    a.addEventListener("click", (e) => {
      const id = a.getAttribute("href");
      const target = id === "#top" ? document.body : document.querySelector(id);
      if (!target) return;
      e.preventDefault();
      if (lenis) lenis.scrollTo(target, { offset: -64, duration: 0.7, easing: (t) => 1 - Math.pow(1 - t, 3) });
      else target.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" });
      history.replaceState(null, "", id);
    });
  });

  // reading progress + active nav link
  const bar = document.querySelector(".progress span");
  const links = [...document.querySelectorAll(".nav nav a")];
  const sections = links.map((l) => document.querySelector(l.getAttribute("href")));
  const nav = document.querySelector(".nav");
  const onScroll = () => {
    const h = document.documentElement;
    const f = h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight);
    bar.style.transform = `scaleX(${f})`;
    nav.classList.toggle("scrolled", h.scrollTop > 24);
    let cur = -1;
    sections.forEach((s, i) => { if (s && s.getBoundingClientRect().top < window.innerHeight * 0.4) cur = i; });
    links.forEach((l, i) => l.classList.toggle("on", i === cur));
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

function setupReveal() {
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
  }, { rootMargin: "0px 0px -8% 0px", threshold: 0.05 });
  document.querySelectorAll(".reveal").forEach((n) => io.observe(n));
}

function renderEquations() {
  document.querySelectorAll("[data-tex]").forEach((n) => { n.innerHTML = tex(n.dataset.tex, true); });
}

// ------------------------------------------------------------------ hero mosaic
function drawMosaic(data) {
  const cv = document.getElementById("mosaic");
  const cols = 10, rows = 6, cell = 28, gap = 6;
  cv.width = cols * (cell + gap) - gap;
  cv.height = rows * (cell + gap) - gap;
  const ctx = cv.getContext("2d");
  const tmp = document.createElement("canvas");
  for (let n = 0; n < cols * rows; n++) {
    const idx = data.testStart + n * 7;
    drawHeatmap(tmp, data.image(idx, "full"), 28, { mode: "ink" });
    const x = (n % cols) * (cell + gap), y = Math.floor(n / cols) * (cell + gap);
    ctx.drawImage(tmp, x, y);
    // a few digits picked out in clay, like annotations in a margin
    if (n % 13 === 4) {
      ctx.globalCompositeOperation = "multiply";
      ctx.fillStyle = "rgba(217,119,87,0.55)";
      ctx.fillRect(x, y, cell, cell);
      ctx.globalCompositeOperation = "source-over";
    }
  }
  cv.classList.add("ready");
}

// ------------------------------------------------------------------ figure 1
function setupDataFigure(data) {
  const big = document.getElementById("big-digit");
  const strip = document.getElementById("strip");
  const pooled = document.getElementById("pooled");
  const readout = document.getElementById("pixel-readout");
  const thumbs = document.getElementById("data-thumbs");
  let cur = data.testStart;

  const show = (idx) => {
    cur = idx;
    const img = data.image(idx, "full");
    drawHeatmap(big, img, 28, { mode: "ink" });
    const sctx = strip.getContext("2d");
    const id = sctx.createImageData(784, 1);
    for (let i = 0; i < 784; i++) {
      const v = Math.round(244 - img[i] * 218);
      id.data.set([v, v - 1, v - 6, 255], i * 4);
    }
    sctx.putImageData(id, 0, 0);
    drawHeatmap(pooled, data.image(idx, "mini"), 7, { mode: "ink" });
    [...thumbs.children].forEach((b) => b.classList.toggle("on", +b.dataset.idx === idx));
  };

  for (let d = 0; d < 10; d++) {
    for (let s = data.testStart + 40; s < data.n; s++) {
      if (data.labels[s] !== d) continue;
      const c = el("canvas", { width: 28, height: 28 });
      drawHeatmap(c, data.image(s, "full"), 28, { mode: "ink" });
      thumbs.append(el("button", { class: "thumb", "data-idx": s, "aria-label": `Show a handwritten ${d}`, onclick: () => show(s) }, c));
      break;
    }
  }

  big.addEventListener("mousemove", (e) => {
    const r = big.getBoundingClientRect();
    const c = Math.floor(((e.clientX - r.left) / r.width) * 28);
    const rr = Math.floor(((e.clientY - r.top) / r.height) * 28);
    if (c < 0 || c > 27 || rr < 0 || rr > 27) return;
    const i = rr * 28 + c;
    readout.textContent = `row ${rr + 1}, col ${c + 1} → x${i + 1} = ${data.image(cur, "full")[i].toFixed(2)}`;
  });
  big.addEventListener("mouseleave", () => (readout.textContent = "hover a pixel"));
  show(+thumbs.children[3].dataset.idx);
}

// ------------------------------------------------------------------ boot
function firstOf(data, digit, skip = 0) {
  for (let s = data.testStart + skip; s < data.n; s++) if (data.labels[s] === digit) return s;
  return data.testStart;
}

async function main() {
  setupScrolling();
  setupReveal();
  renderEquations();
  const loading = document.getElementById("loading");
  let data;
  try {
    data = await loadMNIST();
  } catch (err) {
    loading.innerHTML = `Couldn't load the MNIST sample (${err.message}). Serve this folder over HTTP, e.g. <code>python3 -m http.server</code>, rather than opening the file directly.`;
    loading.classList.add("error");
    return;
  }
  loading.remove();
  drawMosaic(data);
  setupDataFigure(data);

  new Lesson(document.getElementById("mini-lesson"), {
    kind: "mini",
    data,
    sizes: [49, 6, 10],
    View: MiniView,
    init: { ...DEFAULT_INIT },
    lr: 0.2,
    detail: { hidden: "neuron", output: "neuron" },
    sampleIdx: firstOf(data, 3),
  });

  new Lesson(document.getElementById("full-lesson"), {
    kind: "full",
    data,
    sizes: [784, 16, 10],
    View: FullView,
    init: { ...DEFAULT_INIT, seed: 7 },
    lr: 0.1,
    detail: { hidden: "layer", output: "layer" },
    sampleIdx: firstOf(data, 7),
  });

  new Lab(document.getElementById("lab-root"), data);
}

// KaTeX and Lenis load as deferred classic scripts, which run before modules.
main();
