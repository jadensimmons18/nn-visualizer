"""Build a compact MNIST subset for the browser.

Reads MNIST from the local scikit-learn OpenML cache (or downloads it once)
and writes public/data/mnist-subset.bin:

  header: 4 x uint32 little-endian  [n_train, n_test, rows, cols]
  images: (n_train + n_test) * 784 uint8 pixels (0-255)
  labels: (n_train + n_test) uint8
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml

N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
N_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

mnist = fetch_openml("mnist_784", as_frame=False)
X = mnist.data.astype(np.uint8)
y = mnist.target.astype(np.uint8)

rng = np.random.default_rng(7)
train_idx = rng.choice(60000, N_TRAIN, replace=False)
test_idx = 60000 + rng.choice(10000, N_TEST, replace=False)
idx = np.concatenate([train_idx, test_idx])

out = Path(__file__).resolve().parent.parent / "public" / "data" / "mnist-subset.bin"
with open(out, "wb") as f:
    f.write(np.array([N_TRAIN, N_TEST, 28, 28], dtype="<u4").tobytes())
    f.write(X[idx].tobytes())
    f.write(y[idx].tobytes())
print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
