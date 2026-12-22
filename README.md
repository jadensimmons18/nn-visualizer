# Backprop, Slowly

An interactive essay that slows a neural network down until you can watch every
multiplication, error signal and weight update, on real MNIST digits. Built with
React and Vite; the network itself is plain JavaScript with no ML library.

- **A small network** (49 → 6 → 10): MNIST's 28×28 images are shrunk to 7×7 so that every
  wire can be drawn in SVG and followed one neuron at a time.
- **Follow a neuron**: click any hidden or output neuron to expand its part of the
  walkthrough into detailed sub-steps; edit its weights and bias in the inspector.
- **Initialization controls**: He (default), Xavier, Normal σ, Uniform ±a, Constant, Zeros;
  bias init; seed; activation (ReLU by default, or sigmoid / tanh); learning rate.
- **Initialization lab**: trains the same network from several starting points and
  compares test accuracy and loss curves, with a diagnosis of what went wrong.

## Requirements

- **Node.js 20 or 22 (LTS)**, which includes `npm`. Check with `node -v`.
  On Linux the easiest route is [nvm](https://github.com/nvm-sh/nvm) (`nvm install --lts`);
  the `nodejs` package in older distro repositories can be too old for Vite.

## Run

```bash
npm install      # once: installs React, Vite, KaTeX and Lenis into node_modules/
npm run dev      # dev server with hot reload at http://localhost:5173
```

```bash
npm run build    # production build into dist/
npm run preview  # serve the built site locally
```

`dist/` is a static site that any static host can serve.

## Data

`public/data/mnist-subset.bin` holds 5,000 training and 1,000 test images sampled from MNIST.
Regenerate it (needs numpy and scikit-learn) with:

```bash
python3 scripts/prepare_mnist.py 5000 1000
```

## Layout

| Path | Role |
|---|---|
| `src/lib/nn.js` | Network math: forward, backward, initializers, fast mini-batch trainer |
| `src/lib/steps.js` | Turns one example into the narrated step-by-step script |
| `src/lib/data.js`, `format.js`, `tex.js` | Data loading, number/colour helpers, KaTeX |
| `src/App.jsx` | The essay: sections and figures |
| `src/components/lesson/` | Walkthrough: setup panel, playback, narration, inspector |
| `src/components/views/` | `MiniView`: the SVG drawing of the network |
| `src/components/lab/` | Initialization lab and line charts |
| `src/styles.css` | All styling |
| `legacy/` | The previous no-build version, kept for reference (safe to delete) |
