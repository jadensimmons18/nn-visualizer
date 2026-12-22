import { useMemo } from "react";
import { fmt, maxAbs, sub } from "../../lib/format.js";
import { tex } from "../../lib/tex.js";
import { HeatmapCanvas } from "../HeatmapCanvas.jsx";
import { Tex } from "../Tex.jsx";
import { WeightSlider } from "./Sliders.jsx";

/** Small plot of the activation function (or its slope) with the neuron's operating point. */
function ActivationCurve({ model, step, j }) {
  const act = model.net.act;
  const { c } = model;
  const st = step.state;
  const deriv = step.showCurve === "deriv" || (!!st.dH[j] && !step.showCurve);
  const W = 220, H = 96, pad = 8;
  const zmin = -6, zmax = 6;
  const f = deriv ? act.df : act.f;
  const ymin = act.name === "Tanh" && !deriv ? -1 : 0;
  const ymax = deriv ? (act.name === "Sigmoid" ? 0.3 : 1.1) : act.name === "ReLU" ? 6 : 1;
  const X = (z) => pad + ((z - zmin) / (zmax - zmin)) * (W - 2 * pad);
  const Y = (v) => H - pad - ((v - ymin) / (ymax - ymin)) * (H - 2 * pad);
  let d = "";
  for (let k = 0; k <= 120; k++) {
    const z = zmin + (k / 120) * (zmax - zmin);
    d += `${k ? "L" : "M"}${X(z).toFixed(1)},${Y(Math.min(ymax, f(z))).toFixed(1)}`;
  }
  const show = !!(st.h[j] || (step.partial && step.partial.layer === "h" && step.partial.index === j));
  const z = Math.max(zmin, Math.min(zmax, c.z1[j]));
  return (
    <div className="curve">
      <div className="eyebrow">{deriv ? "Slope of the activation" : "Activation"} · {act.name}</div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`${act.name} ${deriv ? "derivative" : "curve"}`}>
        <line x1={pad} x2={W - pad} y1={Y(0)} y2={Y(0)} className="curve-axis" />
        <line x1={X(0)} x2={X(0)} y1={pad} y2={H - pad} className="curve-axis" />
        <path d={d} className="curve-line" />
        {show && (
          <>
            <line x1={X(z)} x2={X(z)} y1={pad} y2={H - pad} className="curve-guide" />
            <circle cx={X(z)} cy={Y(Math.min(ymax, f(z)))} r="5" className="curve-pt" />
          </>
        )}
      </svg>
      <div className="curve-cap small muted">
        {show ? `z = ${fmt(c.z1[j])} → ${deriv ? "slope" : "h"} = ${fmt(f(c.z1[j]), 4)}` : "Not computed yet"}
      </div>
    </div>
  );
}

function Value({ label, value, show }) {
  return (
    <div className="kv">
      <Tex math={label} />
      <b>{show ? fmt(value) : "·"}</b>
    </div>
  );
}

function MapFig({ label, children }) {
  return (
    <figure>
      {children}
      <figcaption dangerouslySetInnerHTML={{ __html: label }} />
    </figure>
  );
}

function HiddenMaps({ model, step, steps, index, j, W, onSelect }) {
  const { net, c, g } = model;
  const nI = net.sizes[0];
  const side = Math.round(Math.sqrt(nI));
  const st = step.state;
  const partialHere = step.partial && step.partial.layer === "h" && step.partial.index === j;
  const showProduct = !!(st.h[j] || partialHere || (step.edges && step.edges.mode === "product" && (step.edges.to === j || step.edges.to === "all")));
  const showGrad =
    !!st.dH[j] &&
    (st.gH ||
      step.edges?.mode === "grad" ||
      steps.some((q, qi) => qi <= index && q.edges?.set === "ih" && q.edges?.mode === "grad" && q.edges?.to === j));

  const product = useMemo(() => {
    const p = new Float64Array(nI);
    for (let i = 0; i < nI; i++) p[i] = W[i] * c.x[i];
    return p;
  }, [W, c, nI]);
  const update = useMemo(() => g.dW[0].subarray(j * nI, (j + 1) * nI).map((q) => -q), [g, j, nI]);

  const onWeightClick = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ci = Math.floor(((e.clientX - rect.left) / rect.width) * side);
    const ri = Math.floor(((e.clientY - rect.top) / rect.height) * side);
    onSelect({ l: 0, j, i: ri * side + ci });
  };

  return (
    <div className="maps">
      <MapFig label={`weights ${tex("w")}`}>
        <HeatmapCanvas values={W} side={side} className="editable" onClick={onWeightClick} />
      </MapFig>
      <MapFig label={`input ${tex("x")}`}>
        <HeatmapCanvas values={c.x} side={side} mode="ink" />
      </MapFig>
      {showProduct && (
        <MapFig label={`product ${tex("w\\,x")}`}>
          <HeatmapCanvas values={product} side={side} />
        </MapFig>
      )}
      {showGrad && (
        <MapFig label={`update ${tex("-\\nabla w")}`}>
          <HeatmapCanvas values={update} side={side} />
        </MapFig>
      )}
    </div>
  );
}

function OutputBars({ W, j, selectedWeight, onSelect }) {
  const m = maxAbs(W) || 1;
  return (
    <>
      <div className="eyebrow">Incoming weights v</div>
      <div className="wbars">
        {Array.from(W, (w, i) => {
          const sel = selectedWeight && selectedWeight.l === 1 && selectedWeight.j === j && selectedWeight.i === i;
          const fill = { width: `${(Math.abs(w) / m) * 50}%`, ...(w >= 0 ? { left: "50%" } : { right: "50%" }) };
          return (
            <button key={i} className={`wbar ${sel ? "sel" : ""}`} title={`v from h${i + 1} = ${fmt(w)}`} onClick={() => onSelect({ l: 1, j, i })}>
              <span className="wbar-lbl">h{sub(i + 1)}</span>
              <span className="wbar-track">
                <span className={`wbar-fill ${w >= 0 ? "pos" : "neg"}`} style={fill} />
              </span>
              <span className="wbar-val">{fmt(w, 2)}</span>
            </button>
          );
        })}
      </div>
    </>
  );
}

/**
 * Details for the followed neuron (or the step's focus): its live values,
 * its incoming weights as a heatmap or bar list, and sliders to edit them.
 */
export function Inspector({ model, step, steps, index, target, follow, selectedWeight, onSelectWeight, onFollow, onEditWeight, onEditBias }) {
  if (!target) {
    return (
      <div className="inspector">
        <p className="insp-empty">
          Click any hidden or output neuron in the figure to follow it. Its part of the story will play out in full
          detail, and you can edit its weights here.
        </p>
      </div>
    );
  }

  const { net, c, g } = model;
  const st = step.state;
  const following = follow && follow.layer === target.layer && follow.index === target.index;
  const isH = target.layer === "h";
  const j = target.index;
  const l = isH ? 0 : 1;
  const fan = net.sizes[l];
  const W = net.W[l].subarray(j * fan, (j + 1) * fan);
  const sw = selectedWeight && selectedWeight.l === l && selectedWeight.j === j ? selectedWeight : null;

  return (
    <div className="inspector">
      <div className="insp-head">
        <div>
          <div className="eyebrow">{following ? "Following" : "In focus"}</div>
          <div className="insp-name">{isH ? `Hidden neuron h${sub(j + 1)}` : `Output neuron ${j}`}</div>
        </div>
        <button className={`btn small ${following ? "ghost" : ""}`} onClick={() => onFollow(target)}>
          {following ? "Stop following" : "Follow this neuron"}
        </button>
      </div>

      <div className="insp-vals">
        {isH ? (
          <>
            <Value label="z" value={c.z1[j]} show={st.h[j] || (step.partial && step.partial.layer === "h" && step.partial.index === j)} />
            <Value label={`h = ${net.act.sym}(z)`} value={c.a1[j]} show={st.h[j]} />
            <Value label="\delta^h" value={g.d1[j]} show={st.dH[j]} />
            <Value label="b" value={net.b[0][j]} show />
          </>
        ) : (
          <>
            <Value label="u" value={c.z2[j]} show={st.o[j]} />
            <Value label="p" value={c.p[j]} show={st.soft} />
            <Value label="\delta" value={g.d2[j]} show={st.dO} />
            <Value label="c" value={net.b[1][j]} show />
          </>
        )}
      </div>

      {isH ? (
        <>
          <HiddenMaps model={model} step={step} steps={steps} index={index} j={j} W={W} onSelect={onSelectWeight} />
          <ActivationCurve model={model} step={step} j={j} />
        </>
      ) : (
        <OutputBars W={W} j={j} selectedWeight={selectedWeight} onSelect={onSelectWeight} />
      )}

      <div className="w-editor">
        {sw ? (
          <WeightSlider
            key={`w${l}-${j}-${sw.i}`}
            label={<Tex math={isH ? `w_{${j + 1},${sw.i + 1}}` : `v_{${j},${sw.i + 1}}`} />}
            value={net.w(l, j, sw.i)}
            min={-3}
            max={3}
            onCommit={(v) => onEditWeight(l, j, sw.i, v)}
          />
        ) : (
          <p className="small muted">Click a {isH ? "cell" : "bar"} to edit that weight by hand.</p>
        )}
        <WeightSlider
          key={`b${l}-${j}`}
          label={<Tex math={isH ? `b_{${j + 1}}` : `c_{${j}}`} />}
          value={net.b[l][j]}
          min={-4}
          max={4}
          onCommit={(v) => onEditBias(l, j, v)}
        />
      </div>
    </div>
  );
}
