import { useEffect, useRef } from "react";
import { drawHeatmap } from "../lib/format.js";

/** A square heatmap (pixels, weights, gradients) drawn into a tiny canvas and scaled up by CSS. */
export function HeatmapCanvas({ values, side, mode = "diverging", max = null, className, onClick, ...rest }) {
  const ref = useRef(null);
  useEffect(() => {
    if (ref.current && values) drawHeatmap(ref.current, values, side, { mode, max });
  }, [values, side, mode, max]);
  return <canvas ref={ref} width={side} height={side} className={className} onClick={onClick} {...rest} />;
}
