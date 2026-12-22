import { forwardRef } from "react";
import { PlayIcon, PauseIcon, NextIcon, PrevIcon, RestartIcon } from "./icons.jsx";

export const SPEEDS = [
  { label: "Very slow", ms: 9000 },
  { label: "Slow", ms: 6000 },
  { label: "Measured", ms: 3800 },
  { label: "Brisk", ms: 2000 },
];

/**
 * Play / step buttons, the phase-coloured timeline and the pace picker.
 * The current segment's fill (--p) is animated directly by the playback loop
 * through `timelineRef`, so React leaves that one property alone.
 */
export const Transport = forwardRef(function Transport(
  { steps, index, playing, speed, onToggle, onPrev, onNext, onGoto, onSpeed },
  timelineRef,
) {
  let lastPhase = null;
  return (
    <div className="transport">
      <div className="tbtns">
        <button className="tbtn" title="Back to the first step" aria-label="Back to the first step" onClick={() => onGoto(0)}>
          <RestartIcon />
        </button>
        <button className="tbtn" title="Previous step (←)" aria-label="Previous step (←)" onClick={onPrev}>
          <PrevIcon />
        </button>
        <button
          className="tbtn primary"
          title={playing ? "Pause (space)" : "Play (space)"}
          aria-label={playing ? "Pause (space)" : "Play (space)"}
          onClick={onToggle}
        >
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
        <button className="tbtn" title="Next step (→)" aria-label="Next step (→)" onClick={onNext}>
          <NextIcon />
        </button>
      </div>
      <div className="timeline" role="list" ref={timelineRef}>
        {steps.map((s, i) => {
          const start = s.phase !== lastPhase;
          lastPhase = s.phase;
          const state = i < index ? "done" : i === index ? "current" : "";
          const style = { flexGrow: s.weight };
          if (i !== index) style["--p"] = i < index ? 1 : 0;
          return (
            <button
              key={i}
              className={`seg ph-${s.phase} ${start ? "phase-start" : ""} ${state}`}
              title={`${i + 1}. ${s.label}`}
              aria-label={`Step ${i + 1}: ${s.label}`}
              style={style}
              onClick={() => onGoto(i)}
            />
          );
        })}
      </div>
      <label className="speed-wrap">
        <span>Pace</span>
        <select className="speed" aria-label="Playback speed" value={speed} onChange={(e) => onSpeed(+e.target.value)}>
          {SPEEDS.map((s, i) => (
            <option key={s.label} value={i}>{s.label}</option>
          ))}
        </select>
      </label>
    </div>
  );
});
