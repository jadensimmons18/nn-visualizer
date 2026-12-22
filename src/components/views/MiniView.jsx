// SVG drawing of the small 49 → 6 → 10 network. Every connection is a real
// <line>, so each one can be coloured, thickened and animated individually.

import { ink, diverging, signColor, fmt, pct, maxAbs, sub } from "../../lib/format.js";
import { edgeValue } from "../../lib/steps.js";
import { Legend } from "./Legend.jsx";

const VW = 1000, VH = 560;
const CELL = 36, GX = 36, GY = 160;
const HX = 590, OX = 820, HR = 25, OR = 18;
const H_SP = 76, O_SP = 48, CY = 300;

const ipos = (i) => [GX + (i % 7) * CELL + CELL / 2, GY + Math.floor(i / 7) * CELL + CELL / 2];
const oy = (k) => CY + (k - 4.5) * O_SP;
const is = (n, layer, index) => !!(n && n.layer === layer && n.index === index);
const cls = (...parts) => parts.filter(Boolean).join(" ");

function edgeStyle(v, max, base, baseMax, anyActive, dir) {
  if (v != null) {
    const a = Math.abs(v) / max;
    return {
      style: { stroke: signColor(v), strokeOpacity: (0.12 + 0.88 * Math.pow(a, 0.8)).toFixed(3), strokeWidth: (0.6 + 3.6 * a).toFixed(2) },
      flow: a > 0.04 ? (dir === "bwd" ? "flow-back" : dir === "fwd" ? "flow" : "") : "",
    };
  }
  const a = Math.abs(base) / baseMax;
  return {
    style: { stroke: signColor(base), strokeOpacity: anyActive ? 0.035 : (0.06 + 0.3 * a).toFixed(3), strokeWidth: (0.5 + 1.2 * a).toFixed(2) },
    flow: "",
  };
}

function ColumnHead({ x, title, subtitle }) {
  return (
    <g className="col-head">
      <text x={x} y={34} textAnchor="middle" className="col-title">{title}</text>
      <text x={x} y={54} textAnchor="middle" className="col-sub">{subtitle}</text>
    </g>
  );
}

export function MiniView({ model: m, step, follow, inspected, selectedWeight: sel, onFollow }) {
  const { net, c, g, c2, x } = m;
  const [nI, nH, nO] = net.sizes;
  const st = step.state;
  const E = step.edges;
  const hy = (j) => CY + (j - (nH - 1) / 2) * H_SP;

  // ------------------------------------------------------------ edge values for this step
  const activeIH = (j) => E && (E.set === "ih" || E.set === "both") && (E.to === "all" || E.to === j);
  const activeHO = (k, j) => E && (E.set === "ho" || E.set === "both") && (E.from != null ? E.from === j : E.to === "all" || E.to === k);
  let maxA = 1e-9, maxB = 1e-9;
  const valIH = [], valHO = [];
  for (let j = 0; j < nH; j++) {
    valIH[j] = [];
    for (let i = 0; i < nI; i++) {
      const v = activeIH(j) ? edgeValue(m, "ih", j, i, E.mode) : null;
      valIH[j][i] = v;
      if (v != null) maxA = Math.max(maxA, Math.abs(v));
    }
  }
  for (let k = 0; k < nO; k++) {
    valHO[k] = [];
    for (let j = 0; j < nH; j++) {
      const v = activeHO(k, j) ? edgeValue(m, "ho", k, j, E.mode) : null;
      valHO[k][j] = v;
      if (v != null) maxB = Math.max(maxB, Math.abs(v));
    }
  }
  if (E && E.set === "both") maxA = maxB = Math.max(maxA, maxB);
  const wmaxA = maxAbs(net.W[0]) || 1, wmaxB = maxAbs(net.W[1]) || 1;

  const edges = [];
  for (let j = 0; j < nH; j++) {
    for (let i = 0; i < nI; i++) {
      const [x1, y1] = ipos(i);
      const { style, flow } = edgeStyle(valIH[j][i], maxA, net.W[0][j * nI + i], wmaxA, !!E, E?.dir);
      const selected = sel && sel.l === 0 && sel.j === j && sel.i === i;
      edges.push(<line key={`a${j}-${i}`} x1={x1} y1={y1} x2={HX - HR + 2} y2={hy(j)} className={cls("edge", flow, selected && "selected")} style={style} />);
    }
  }
  for (let k = 0; k < nO; k++) {
    for (let j = 0; j < nH; j++) {
      const { style, flow } = edgeStyle(valHO[k][j], maxB, net.W[1][k * nH + j], wmaxB, !!E, E?.dir);
      const selected = sel && sel.l === 1 && sel.j === k && sel.i === j;
      edges.push(<line key={`b${k}-${j}`} x1={HX + HR - 2} y1={hy(j)} x2={OX - OR + 2} y2={oy(k)} className={cls("edge", flow, selected && "selected")} style={style} />);
    }
  }

  const keyFollow = (f) => (e) => { if (e.key === "Enter") onFollow(f); };
  const aMax = net.act.name === "ReLU" ? Math.max(1, ...c.a1) : 1;

  return (
    <>
      <svg viewBox={`0 0 ${VW} ${VH}`} className="net-svg" role="img" aria-label="Small neural network diagram">
        <ColumnHead x={GX + 3.5 * CELL} title="Input" subtitle="7 × 7 = 49 pixels" />
        <ColumnHead x={HX} title="Hidden layer" subtitle={`${nH} neurons`} />
        <ColumnHead x={OX + 40} title="Output" subtitle="10 digits" />

        <g className="edges">{edges}</g>

        <g className="inputs">
          <rect x={GX - 6} y={GY - 6} width={7 * CELL + 12} height={7 * CELL + 12} rx={10} className="grid-frame" />
          {Array.from({ length: nI }, (_, i) => {
            const [px, py] = ipos(i);
            return (
              <rect key={i} x={px - 15} y={py - 15} width={30} height={30} rx={5} className="pixel" style={{ fill: ink(x[i]) }}>
                <title>{`x${sub(i + 1)} = ${fmt(x[i], 2)}`}</title>
              </rect>
            );
          })}
        </g>
        <text x={GX + 3.5 * CELL} y={GY + 7 * CELL + 34} textAnchor="middle" className="node-cap">{`label y = ${m.y}`}</text>

        {Array.from({ length: nH }, (_, j) => {
          const shown = st.h[j];
          const partial = is(step.partial, "h", j);
          const val = st.res ? c2.a1[j] : c.a1[j];
          const f = { layer: "h", index: j };
          return (
            <g
              key={`h${j}`}
              className={cls("neuron hidden", !shown && !partial && "pending", is(step.focus, "h", j) && "focus", is(follow, "h", j) && "followed", is(inspected, "h", j) && "inspected")}
              transform={`translate(${HX},${hy(j)})`}
              tabIndex={0}
              role="button"
              onClick={() => onFollow(f)}
              onKeyDown={keyFollow(f)}
            >
              <circle r={HR + 9} className="halo" />
              <circle r={HR} className="body" style={{ fill: shown ? diverging(val, aMax) : "var(--paper)" }} />
              <text y={4} textAnchor="middle" className={cls("val", shown && Math.abs(val) / aMax > 0.55 && "light")}>
                {shown ? fmt(val, 2) : partial ? `z ${fmt(c.z1[j], 1)}` : ""}
              </text>
              <text x={-HR - 8} y={-HR + 4} textAnchor="end" className="nlabel">{`h${sub(j + 1)}`}</text>
              <text y={HR + 15} textAnchor="middle" className="delta" style={{ fill: g.d1[j] < 0 ? "var(--pos)" : "var(--neg)" }}>
                {st.dH[j] && !st.res ? `δ ${fmt(g.d1[j], 3)}` : ""}
              </text>
              <title>{`h${j + 1}: z = ${fmt(c.z1[j])}, h = ${fmt(c.a1[j])}, bias = ${fmt(net.b[0][j])}. Click to follow.`}</title>
            </g>
          );
        })}

        {Array.from({ length: nO }, (_, k) => {
          const p = st.res ? c2.p[k] : c.p[k];
          const f = { layer: "o", index: k };
          const showDelta = st.dO && !st.upd;
          const label = showDelta ? `δ ${fmt(g.d2[k], 3)}` : st.soft ? pct(p) : st.o[k] ? `u ${fmt(c.z2[k], 2)}` : "";
          return (
            <g
              key={`o${k}`}
              className={cls("neuron output", !st.o[k] && "pending", st.loss && k === m.y && "target", is(step.focus, "o", k) && "focus", is(follow, "o", k) && "followed", is(inspected, "o", k) && "inspected")}
              transform={`translate(${OX},${oy(k)})`}
              tabIndex={0}
              role="button"
              onClick={() => onFollow(f)}
              onKeyDown={keyFollow(f)}
            >
              <circle r={OR + 8} className="halo" />
              <rect x={OR + 10} y={-6} width={86} height={12} rx={3} className="bar-track" />
              <rect x={OR + 10} y={-6} width={st.res ? (86 * c.p[k]).toFixed(1) : 0} height={12} rx={3} className="bar-ghost" />
              <rect x={OR + 10} y={-6} width={st.soft ? (86 * p).toFixed(1) : 0} height={12} rx={3} className="bar" />
              <circle r={OR} className="body" style={{ fill: st.soft ? diverging(p, 1) : "var(--paper)" }} />
              <text y={5} textAnchor="middle" className={cls("digit", st.soft && p > 0.55 && "light")}>{k}</text>
              <text x={OR + 104} y={4} className={cls("oval", showDelta && "is-delta")}>{label}</text>
              <title>{`Digit ${k}: logit u = ${fmt(c.z2[k])}, p = ${pct(c.p[k])}. Click to follow.`}</title>
            </g>
          );
        })}
      </svg>
      <Legend />
    </>
  );
}
