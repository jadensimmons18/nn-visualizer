import { useEffect, useMemo, useRef, useState } from "react";
import { HeatmapCanvas } from "./HeatmapCanvas.jsx";
import { Reveal } from "./Reveal.jsx";

const SIDE = 7;

/** The 49 inputs of one image as a single row, read left to right. */
function Strip({ image }) {
  const ref = useRef(null);
  useEffect(() => {
    const ctx = ref.current.getContext("2d");
    const id = ctx.createImageData(image.length, 1);
    for (let i = 0; i < image.length; i++) {
      const v = Math.round(244 - image[i] * 218);
      id.data.set([v, v - 1, v - 6, 255], i * 4);
    }
    ctx.putImageData(id, 0, 0);
  }, [image]);
  return <canvas ref={ref} id="strip" width={image.length} height={1} aria-label="The same image unrolled into 49 numbers" />;
}

function DataFigure({ data }) {
  // one example of each digit
  const choices = useMemo(() => {
    const out = [];
    for (let d = 0; d < 10; d++) {
      for (let s = data.testStart + 40; s < data.n; s++) {
        if (data.labels[s] === d) { out.push(s); break; }
      }
    }
    return out;
  }, [data]);
  const [idx, setIdx] = useState(choices[3]);
  const [readout, setReadout] = useState("hover a pixel");
  const image = useMemo(() => data.image(idx), [data, idx]);
  const thumbImages = useMemo(() => choices.map((s) => data.image(s)), [data, choices]);

  const onMove = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const c = Math.floor(((e.clientX - r.left) / r.width) * SIDE);
    const row = Math.floor(((e.clientY - r.top) / r.height) * SIDE);
    if (c < 0 || c >= SIDE || row < 0 || row >= SIDE) return;
    const i = row * SIDE + c;
    setReadout(`row ${row + 1}, col ${c + 1} → x${i + 1} = ${image[i].toFixed(2)}`);
  };

  return (
    <Reveal as="figure" className="figure wide" id="fig-data">
      <div className="data-fig">
        <div className="data-panel">
          <HeatmapCanvas
            id="big-digit"
            values={image}
            side={SIDE}
            mode="ink"
            aria-label="Selected digit, 7 by 7 pixels"
            onMouseMove={onMove}
            onMouseLeave={() => setReadout("hover a pixel")}
          />
          <p className="panel-cap">
            7 × 7 pixels <span className="mono muted">{readout}</span>
          </p>
        </div>
        <div className="data-arrow" aria-hidden="true">→</div>
        <div className="data-panel grow">
          <Strip image={image} />
          <p className="panel-cap">
            …unrolled into one vector of 49 inputs: <span className="mono">x₁, x₂, …, x₄₉</span>
          </p>
        </div>
      </div>
      <div className="thumbs data-thumbs">
        {choices.map((s, n) => (
          <button key={s} className={`thumb ${s === idx ? "on" : ""}`} aria-label={`Show a handwritten ${data.labels[s]}`} onClick={() => setIdx(s)}>
            <HeatmapCanvas values={thumbImages[n]} side={SIDE} mode="ink" />
          </button>
        ))}
      </div>
      <figcaption>
        <b>Figure 1.</b> Choose a digit. Each image here has already been shrunk from 28×28 to 7×7. The strip is the
        same image read row by row: look for the stroke as bursts of ink every 7 pixels.
      </figcaption>
    </Reveal>
  );
}

export function DataSection({ data }) {
  return (
    <section className="chapter" id="data">
      <Reveal className="prose">
        <p className="chapter-num">I.</p>
        <h2>The data: seventy thousand handwritten digits</h2>
        <p>
          <span className="dropcap">M</span>NIST is the fruit fly of machine learning. Assembled in the 1990s from
          forms filled out by American high-school students and Census Bureau employees, it holds 70,000 images of the
          digits 0 to 9. It is small enough to train on in seconds, yet varied enough that a hand-written rule like "a
          1 is a vertical line" fails at once.
        </p>
        <p>
          The real MNIST images are <b>28×28 pixels</b>, 784 numbers each. That is too many to draw every connection,
          so this essay uses a <b>shrunk-down version</b> of the dataset: each image is averaged down to <b>7×7</b>, 49
          numbers, and rescaled so its darkest block is full ink. The digits get blurrier, but they keep enough of their
          shape for a small network to tell them apart, and every wire stays visible.
        </p>
        <p>
          To a neural network an image is not a picture at all. It is a list of numbers, one per pixel, ranging from 0
          (blank paper) to 1 (full ink). Unroll the 7 rows end to end and you get a single vector of{" "}
          <b>49 numbers</b>. That vector is all the network ever sees.
        </p>
      </Reveal>
      {data && <DataFigure data={data} />}
    </section>
  );
}
