import { useEffect, useRef, useState } from "react";
import { fmt } from "../../lib/format.js";

/** Calls `fn` once the value has stopped changing for `ms` (so dragging doesn't re-initialise every frame). */
function useDebounced(fn, ms) {
  const timer = useRef(0);
  const latest = useRef(fn);
  latest.current = fn;
  useEffect(() => () => clearTimeout(timer.current), []);
  return (v) => {
    clearTimeout(timer.current);
    timer.current = setTimeout(() => latest.current(v), ms);
  };
}

export function fmtParam(v) {
  return Math.abs(v) < 0.01 && v !== 0
    ? v.toExponential(0).replace("-", "−")
    : (+v.toPrecision(3)).toString().replace("-", "−");
}

/** Slider for an initialization parameter (σ, a, c, b), optionally on a log scale. */
export function ParamSlider({ p, value, onCommit }) {
  const toPos = (v) => (p.log ? Math.log(v / p.min) / Math.log(p.max / p.min) : (v - p.min) / (p.max - p.min));
  const fromPos = (t) => (p.log ? p.min * Math.pow(p.max / p.min, t) : p.min + t * (p.max - p.min));
  const [local, setLocal] = useState(value);
  useEffect(() => setLocal(value), [value]);
  const commit = useDebounced(onCommit, 120);

  return (
    <div className="slider">
      <span className="slider-name">{p.name}</span>
      <input
        type="range"
        min={0}
        max={1000}
        value={Math.round(toPos(local) * 1000)}
        aria-label={p.name}
        onChange={(e) => {
          let v = fromPos(+e.target.value / 1000);
          v = p.log ? +v.toPrecision(2) : Math.round(v / p.step) * p.step;
          setLocal(v);
          commit(v);
        }}
      />
      <output>{fmtParam(local)}</output>
    </div>
  );
}

/** Slider for editing one weight or bias by hand. */
export function WeightSlider({ label, value, min, max, onCommit }) {
  const [local, setLocal] = useState(value);
  useEffect(() => setLocal(value), [value]);
  const commit = useDebounced(onCommit, 150);
  return (
    <div className="slider">
      <span className="slider-name">{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={0.01}
        value={local}
        onChange={(e) => {
          setLocal(+e.target.value);
          commit(+e.target.value);
        }}
      />
      <output>{fmt(local)}</output>
    </div>
  );
}
