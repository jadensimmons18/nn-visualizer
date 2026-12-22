// The initialization lab: train the same network from several different
// starting points (same data, same order, same seed) and compare the curves.

import { useRef, useState } from "react";
import { Network, makeTrainer, evaluate, shuffled, mulberry32, ACTIVATIONS } from "../../lib/nn.js";
import { pct, fmt } from "../../lib/format.js";
import { LineChart } from "./LineChart.jsx";

// Categorical slots in a fixed, validated order (see the dataviz palette notes).
const PRESETS = [
  { id: "xavier", label: "Xavier", color: "#257de0", cfg: { scheme: "xavier" }, on: true },
  { id: "he", label: "He", color: "#f47230", cfg: { scheme: "he" }, on: true },
  { id: "large", label: "Normal σ = 1", color: "#00b894", cfg: { scheme: "normal", param: 1 }, on: true },
  { id: "tiny", label: "Normal σ = 0.001", color: "#f2a600", cfg: { scheme: "normal", param: 0.001 }, on: true },
  { id: "zeros", label: "All zeros", color: "#ee7fac", cfg: { scheme: "zeros" }, on: true },
  { id: "custom", label: "Custom σ", color: "#008a17", cfg: { scheme: "normal", param: 3 }, on: false },
];

const SIZES = [49, 6, 10];
const BATCH = 10, EVAL_EVERY = 500;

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
  for (let j = 1; j < nH; j++) for (let i = 0; i < nI; i++) maxDiff = Math.max(maxDiff, Math.abs(W[j * nI + i] - W[i]));
  return { saturated: sat / tot, dead: nH - alive.reduce((a, b) => a + b, 0), symmetric: maxDiff < 1e-9, nH, maxZ };
}

/** Plain-language verdict for one run; `best` is the top test accuracy among the runs. */
function diagnose(activation, init, end, final, best) {
  if (end.symmetric) return `Every hidden neuron is still identical, so the ${end.nH} neurons act as one. Symmetry was never broken.`;
  if (activation === "relu" && end.dead > end.nH / 3) return `${end.dead} of ${end.nH} hidden ReLU neurons are dead (output 0 for every test image).`;
  if (activation !== "relu" && init.saturated > 0.3) return `${Math.round(init.saturated * 100)}% of hidden activations started saturated, so gradients were tiny at first.`;
  if (activation === "relu" && init.maxZ > 5) return `Weights started large, so hidden outputs reached ${Math.round(init.maxZ)} where a well-scaled start stays near 1. The logits were huge, the softmax was confidently wrong, and the oversized first updates knocked training off course${end.dead ? ` (${end.dead} of ${end.nH} neurons ended dead)` : ""}.`;
  if (final.acc < 0.2) return "Barely better than guessing. The signal never got going.";
  if (init.maxZ < 0.05) return `Weights started so small that every hidden neuron gave nearly the same output (largest |z| was ${init.maxZ.toExponential(1)}). Learning stalled until the tiny differences grew.`;
  if (final.acc >= best - 0.03) return "Healthy: signals and gradients were well scaled from the start.";
  return "Learned, though more slowly than the best runs.";
}

function Segmented({ name, options, value, onChange }) {
  return (
    <div className="segmented" role="radiogroup" aria-label={name}>
      {options.map(([v, label]) => (
        <button key={String(v)} role="radio" aria-checked={v === value} className={v === value ? "on" : ""} onClick={() => onChange(v)}>
          {label}
        </button>
      ))}
    </div>
  );
}

export function Lab({ data }) {
  const [activation, setActivation] = useState("relu");
  const [lr, setLr] = useState(0.1);
  const [epochs, setEpochs] = useState(2);
  const [enabled, setEnabled] = useState(() => Object.fromEntries(PRESETS.map((p) => [p.id, p.on])));
  const [customSigma, setCustomSigma] = useState(3);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("All runs share the same data, order and random seed. Only the starting weights differ.");
  const [chart, setChart] = useState({ series: [], total: 1 });
  const [results, setResults] = useState([]);
  const runningRef = useRef(false);

  const best = Math.max(0, ...results.map((r) => r.final.acc));
  const labelOf = (p) => (p.id === "custom" ? `Normal σ = ${customSigma}` : p.label);

  const run = async () => {
    if (runningRef.current) return;
    const active = PRESETS.filter((p) => enabled[p.id]);
    if (!active.length) {
      setStatus("Pick at least one initialization.");
      return;
    }
    runningRef.current = true;
    setRunning(true);
    setResults([]);
    // freeze the settings for this run
    const sigma = customSigma;
    const X = data.mini;
    const Y = data.labels;
    const { nTrain, testStart, n } = data;
    const total = nTrain * epochs;
    const series = active.map((p) => ({ id: p.id, color: p.color, cfg: p.cfg, label: labelOf(p), acc: [], loss: [] }));
    const done = [];
    const publish = () =>
      setChart({
        total,
        acc: series.map((q) => ({ label: q.label, color: q.color, points: q.acc.slice() })),
        loss: series.map((q) => ({ label: q.label, color: q.color, points: q.loss.slice() })),
      });

    for (const [si, s] of series.entries()) {
      const cfg = { param: 0.5, bias: "zeros", biasParam: 0, seed: 7, activation, ...s.cfg };
      if (s.id === "custom") cfg.param = sigma;
      const net = new Network(SIZES, activation).initialize(cfg);
      const initStats = probe(net, X, testStart, 200);
      const train = makeTrainer(net);
      const rng = mulberry32(99);
      s.acc.push([0, evaluate(net, X, Y, testStart, n).acc]);
      let seen = 0, runLoss = null, sinceEval = 0;
      for (let ep = 0; ep < epochs; ep++) {
        const order = shuffled(nTrain, rng);
        for (let b = 0; b < nTrain; b += BATCH) {
          const cnt = Math.min(BATCH, nTrain - b);
          const l = train(X, Y, order, b, cnt, lr) / cnt;
          runLoss = runLoss == null ? l : 0.97 * runLoss + 0.03 * (Number.isFinite(l) ? l : 10);
          seen += cnt;
          sinceEval += cnt;
          if (sinceEval >= EVAL_EVERY || seen === total) {
            sinceEval = 0;
            s.acc.push([seen, evaluate(net, X, Y, testStart, n).acc]);
            s.loss.push([seen, Math.min(runLoss, 5)]);
            publish();
            setStatus(`Training ${s.label} (${si + 1} of ${series.length}) · ${Math.round((seen / total) * 100)}%`);
            await new Promise((res) => setTimeout(res, 0));
          }
        }
      }
      const final = evaluate(net, X, Y, testStart, n);
      done.push({ id: s.id, label: s.label, color: s.color, final, activation, initStats, endStats: probe(net, X, testStart, 200) });
      setResults(done.slice());
    }
    setStatus("Done. Hover over the charts to compare runs at any point.");
    runningRef.current = false;
    setRunning(false);
  };

  return (
    <div className="lab">
      <div className="lab-controls">
        <div className="field">
          <label>Activation</label>
          <Segmented name="Activation" options={Object.entries(ACTIVATIONS).map(([k, a]) => [k, a.name])} value={activation} onChange={setActivation} />
        </div>
        <div className="field">
          <label>
            Learning rate <span className="nocase">η</span>
          </label>
          <Segmented name="Learning rate" options={[[0.01, "0.01"], [0.1, "0.1"], [0.5, "0.5"]]} value={lr} onChange={setLr} />
        </div>
        <div className="field">
          <label>Epochs</label>
          <Segmented name="Epochs" options={[[1, "1"], [2, "2"], [4, "4"]]} value={epochs} onChange={setEpochs} />
        </div>
      </div>

      <div className="lab-legend-row">
        {/* preset toggles double as the legend */}
        <div className="presets" role="group" aria-label="Initializations to compare (legend)">
          {PRESETS.map((p) => (
            <label className="preset" key={p.id}>
              <input type="checkbox" checked={enabled[p.id]} onChange={(e) => setEnabled({ ...enabled, [p.id]: e.target.checked })} />
              <i className="sw" style={{ background: p.color }} />
              <span className="preset-name">{labelOf(p)}</span>
              {p.id === "custom" && (
                <span className="preset-slider">
                  <input
                    type="range"
                    min={-3}
                    max={1}
                    step={0.05}
                    value={Math.log10(customSigma)}
                    aria-label="Custom sigma"
                    onChange={(e) => setCustomSigma(+Math.pow(10, +e.target.value).toPrecision(2))}
                  />
                </span>
              )}
            </label>
          ))}
        </div>
        <div className="lab-run">
          <button className="btn" onClick={run} disabled={running}>Run the comparison</button>
          <span className="small muted lab-status">{status}</span>
        </div>
      </div>

      <div className="lab-charts">
        <LineChart
          title="Accuracy on unseen test digits"
          series={chart.acc || []}
          xMax={chart.total}
          yFormat={(v) => `${Math.round(v * 100)}%`}
          yDomain={[0, 1]}
          xLabel="training images seen"
        />
        <LineChart
          title="Training loss (running average)"
          series={chart.loss || []}
          xMax={chart.total}
          yFormat={(v) => v.toFixed(2)}
          xLabel="training images seen"
        />
      </div>

      <div className="lab-table">
        {results.length > 0 && (
          <table className="results">
            <thead>
              <tr>
                <th>Initialization</th>
                <th className="num">Test accuracy</th>
                <th className="num">Test loss</th>
                <th>What happened</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r) => (
                <tr key={r.id}>
                  <td>
                    <i className="sw" style={{ background: r.color }} />
                    {r.label}
                  </td>
                  <td className="num">{pct(r.final.acc)}</td>
                  <td className="num">{fmt(r.final.loss)}</td>
                  <td>{diagnose(r.activation, r.initStats, r.endStats, r.final, best)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
