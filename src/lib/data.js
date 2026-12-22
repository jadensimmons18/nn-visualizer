// Loads the compact MNIST subset written by scripts/prepare_mnist.py.

// Files in public/ are served from the site root (respecting Vite's base path).
const DEFAULT_URL = `${import.meta.env?.BASE_URL ?? "/"}data/mnist-subset.bin`;

export async function loadMNIST(url = DEFAULT_URL) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
  const buf = await res.arrayBuffer();
  const header = new Uint32Array(buf, 0, 4);
  const [nTrain, nTest, rows, cols] = header;
  const n = nTrain + nTest;
  const dim = rows * cols;
  const raw = new Uint8Array(buf, 16, n * dim);
  const labels = new Uint8Array(buf, 16 + n * dim, n);

  // Full 784-dimensional inputs scaled to [0, 1].
  const full = new Float32Array(n * dim);
  for (let k = 0; k < full.length; k++) full[k] = raw[k] / 255;

  // 7×7 = 49-dimensional inputs: average-pool 4×4 blocks, then rescale so the
  // brightest block is 1 (keeps the small picture high-contrast).
  const mini = new Float32Array(n * 49);
  for (let s = 0; s < n; s++) {
    let max = 0;
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 7; c++) {
        let sum = 0;
        for (let dr = 0; dr < 4; dr++)
          for (let dc = 0; dc < 4; dc++)
            sum += full[s * dim + (r * 4 + dr) * 28 + (c * 4 + dc)];
        const v = sum / 16;
        mini[s * 49 + r * 7 + c] = v;
        if (v > max) max = v;
      }
    }
    if (max > 0) for (let k = 0; k < 49; k++) mini[s * 49 + k] /= max;
  }

  return {
    nTrain, nTest, n, labels, mini,
    // test examples live at indices [nTrain, n)
    testStart: nTrain,
    /** The 7×7 = 49 inputs for one image. */
    image(idx) {
      return mini.subarray(idx * 49, (idx + 1) * 49);
    },
  };
}
