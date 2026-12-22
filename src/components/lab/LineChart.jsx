// Minimal SVG line chart with a crosshair + tooltip hover layer.

import { useRef, useState } from "react";

const W = 560, H = 300, M = { l: 52, r: 16, t: 16, b: 40 };

function niceCeil(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const n = v / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p;
}

/** series: [{ label, color, points: [[x, y], …] }] */
export function LineChart({ title, series, xMax = 1, yFormat = (v) => v.toFixed(2), yDomain = null, xLabel = "" }) {
  const svgRef = useRef(null);
  const [hoverX, setHoverX] = useState(null);

  let [y0, y1] = yDomain || [Infinity, -Infinity];
  if (!yDomain) {
    for (const s of series) for (const [, y] of s.points) { y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    if (!Number.isFinite(y0)) { y0 = 0; y1 = 1; }
    y0 = Math.min(0, y0);
    y1 = niceCeil(y1 * 1.05);
  }
  const X = (x) => M.l + (x / xMax) * (W - M.l - M.r);
  const Y = (y) => H - M.b - ((y - y0) / (y1 - y0 || 1)) * (H - M.t - M.b);

  const onMove = (e) => {
    if (!series.some((s) => s.points.length)) return;
    const r = svgRef.current.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const xv = ((px - M.l) / (W - M.l - M.r)) * xMax;
    // snap to the nearest recorded x
    let best = null;
    for (const s of series) for (const [x] of s.points) if (best == null || Math.abs(x - xv) < Math.abs(best - xv)) best = x;
    setHoverX(best);
  };

  const rows = [];
  if (hoverX != null) {
    for (const s of series) {
      const pt = s.points.find(([x]) => x === hoverX);
      if (pt) rows.push({ s, y: pt[1] });
    }
    rows.sort((a, b) => b.y - a.y);
  }
  const width = svgRef.current?.getBoundingClientRect().width ?? W;
  const tipLeft = hoverX != null ? Math.min(width - 190, (X(hoverX) / W) * width + 12) : 0;

  return (
    <figure className="chart">
      <figcaption className="chart-title">{title}</figcaption>
      <div className="chart-wrap">
        <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="chart-svg" role="img" aria-label={title} onMouseMove={onMove} onMouseLeave={() => setHoverX(null)}>
          <g className="grid">
            {[0, 1, 2, 3, 4].map((k) => {
              const v = y0 + ((y1 - y0) * k) / 4;
              return (
                <g key={`y${k}`}>
                  <line x1={M.l} x2={W - M.r} y1={Y(v)} y2={Y(v)} />
                  <text x={M.l - 8} y={Y(v) + 4} textAnchor="end" className="tick">{yFormat(v)}</text>
                </g>
              );
            })}
            {[0, 1, 2, 3, 4].map((k) => {
              const v = (xMax * k) / 4;
              return (
                <text key={`x${k}`} x={X(v)} y={H - M.b + 18} textAnchor="middle" className="tick">
                  {Math.round(v).toLocaleString()}
                </text>
              );
            })}
            <text x={(M.l + W - M.r) / 2} y={H - 4} textAnchor="middle" className="axis-label">{xLabel}</text>
            <line x1={M.l} x2={W - M.r} y1={H - M.b} y2={H - M.b} className="baseline" />
          </g>

          {series.map((s) => {
            if (!s.points.length) return null;
            const d = s.points.map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join("");
            const [lx, ly] = s.points[s.points.length - 1];
            return (
              <g key={s.label}>
                <path d={d} className="line" stroke={s.color} />
                <circle cx={X(lx)} cy={Y(ly)} r={4} fill={s.color} className="end-dot" />
              </g>
            );
          })}

          {hoverX != null && (
            <g className="cross">
              <line x1={X(hoverX)} x2={X(hoverX)} y1={M.t} y2={H - M.b} className="cross-line" />
              {rows.map(({ s, y }) => (
                <circle key={s.label} cx={X(hoverX)} cy={Y(y)} r={5} fill={s.color} className="cross-dot" />
              ))}
            </g>
          )}
        </svg>
        {hoverX != null && (
          <div className="chart-tip" style={{ left: `${tipLeft}px`, top: "12px" }}>
            <div className="tip-head">{Math.round(hoverX).toLocaleString()} images</div>
            {rows.map(({ s, y }) => (
              <div className="tip-row" key={s.label}>
                <i style={{ background: s.color }} />
                <span>{s.label}</span>
                <b>{yFormat(y)}</b>
              </div>
            ))}
          </div>
        )}
      </div>
    </figure>
  );
}
