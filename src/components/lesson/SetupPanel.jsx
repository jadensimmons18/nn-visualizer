import { useMemo } from "react";
import { INIT_SCHEMES, BIAS_SCHEMES, ACTIVATIONS } from "../../lib/nn.js";
import { pct, fmt } from "../../lib/format.js";
import { HeatmapCanvas } from "../HeatmapCanvas.jsx";
import { Tex } from "../Tex.jsx";
import { ParamSlider } from "./Sliders.jsx";
import { DiceIcon } from "./icons.jsx";

export const LEARNING_RATES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5];

function ExamplePicker({ data, thumbs, sampleIdx, onPick, onShuffle }) {
  const images = useMemo(() => thumbs.map((idx) => data.image(idx)), [data, thumbs]);
  return (
    <div className="setup-block">
      <h4>Example</h4>
      <div className="thumbs">
        {thumbs.map((idx, n) => (
          <button
            key={idx}
            className={`thumb ${idx === sampleIdx ? "on" : ""}`}
            title={`A handwritten ${data.labels[idx]}`}
            aria-label={`Use this handwritten ${data.labels[idx]}`}
            onClick={() => onPick(idx)}
          >
            <HeatmapCanvas values={images[n]} side={7} mode="ink" />
          </button>
        ))}
      </div>
      <button className="link-btn" onClick={onShuffle}>Show other digits ↻</button>
    </div>
  );
}

function InitBlock({ init, edited, onChange }) {
  const scheme = INIT_SCHEMES[init.scheme];
  const biasParam = BIAS_SCHEMES[init.bias].param;
  return (
    <div className="setup-block init">
      <h4>
        Weight initialization {edited && <span className="badge">edited by hand</span>}
      </h4>
      <div className="field">
        <label>Weights</label>
        <select
          aria-label="Weight initialization"
          value={init.scheme}
          onChange={(e) => {
            const p = INIT_SCHEMES[e.target.value].param;
            onChange({ ...init, scheme: e.target.value, ...(p ? { param: p.def } : {}) });
          }}
        >
          {Object.entries(INIT_SCHEMES).map(([k, v]) => (
            <option key={k} value={k}>{v.label}</option>
          ))}
        </select>
      </div>
      <div className="param-row">
        {scheme.param && (
          <ParamSlider key={init.scheme} p={scheme.param} value={init.param} onCommit={(v) => onChange({ ...init, param: v })} />
        )}
      </div>
      <Tex as="div" className="formula" math={scheme.tex} />
      <p className="note small">{scheme.note}</p>
      <div className="field">
        <label>Biases</label>
        <select
          aria-label="Bias initialization"
          value={init.bias}
          onChange={(e) => {
            const p = BIAS_SCHEMES[e.target.value].param;
            onChange({ ...init, bias: e.target.value, ...(p ? { biasParam: p.def } : {}) });
          }}
        >
          {Object.entries(BIAS_SCHEMES).map(([k, v]) => (
            <option key={k} value={k}>{v.label}</option>
          ))}
        </select>
      </div>
      <div className="param-row">
        {biasParam && (
          <ParamSlider key={init.bias} p={biasParam} value={init.biasParam} onCommit={(v) => onChange({ ...init, biasParam: v })} />
        )}
      </div>
      <div className="field">
        <label>Seed</label>
        <div className="seed">
          <input
            type="number"
            min={0}
            max={99999}
            aria-label="Random seed"
            value={init.seed}
            onChange={(e) => onChange({ ...init, seed: +e.target.value || 0 })}
          />
          <button
            className="icon-btn"
            title="New random seed"
            aria-label="New random seed"
            onClick={() => onChange({ ...init, seed: Math.floor(Math.random() * 99999) })}
          >
            <DiceIcon />
          </button>
        </div>
      </div>
    </div>
  );
}

function NetworkBlock({ activation, lr, detail, onActivation, onLr, onDetail }) {
  return (
    <div className="setup-block">
      <h4>Network</h4>
      <div className="field">
        <label>Activation</label>
        <select aria-label="Activation" value={activation} onChange={(e) => onActivation(e.target.value)}>
          {Object.entries(ACTIVATIONS).map(([k, v]) => (
            <option key={k} value={k}>{v.name}</option>
          ))}
        </select>
      </div>
      <div className="field">
        <label>Learning rate η</label>
        <select aria-label="Learning rate" value={lr} onChange={(e) => onLr(+e.target.value)}>
          {LEARNING_RATES.map((v) => (
            <option key={v} value={v}>{String(v)}</option>
          ))}
        </select>
      </div>
      <div className="field">
        <label>Hidden layer</label>
        <select aria-label="Hidden-layer detail" value={detail.hidden} onChange={(e) => onDetail({ ...detail, hidden: e.target.value })}>
          <option value="neuron">Per neuron</option>
          <option value="layer">Whole layer</option>
        </select>
      </div>
    </div>
  );
}

function TrainingBlock({ nTest, nTrain, accuracy, trainMsg, training, onCommit, onEpoch, onReset }) {
  return (
    <div className="setup-block">
      <h4>Training</h4>
      <div className="acc">
        {accuracy && (
          <>
            <div className="acc-num">{pct(accuracy.acc)}</div>
            <div className="acc-lbl">
              accuracy on {nTest.toLocaleString()} unseen test digits{" "}
              {accuracy.delta != null && Math.abs(accuracy.delta) > 0.0005 && (
                <span className={accuracy.delta > 0 ? "up" : "down"}>
                  {accuracy.delta > 0 ? "▲" : "▼"} {(Math.abs(accuracy.delta) * 100).toFixed(1)} pts
                </span>
              )}
            </div>
            <div className="acc-sub">test loss {fmt(accuracy.loss)} · chance is 10%</div>
          </>
        )}
      </div>
      <div className="btn-col">
        <button className="btn" onClick={onCommit} disabled={!!training}>Apply this one update</button>
        <button className="btn ghost" onClick={onEpoch} disabled={!!training}>
          {training || `Train 1 epoch (${nTrain.toLocaleString()} images)`}
        </button>
        <button className="link-btn" onClick={onReset} disabled={!!training}>Reset to initialization</button>
      </div>
      <p className="small muted train-msg">{trainMsg}</p>
    </div>
  );
}

export function SetupPanel(props) {
  const { data, thumbs, sampleIdx, onPick, onShuffle, init, edited, onInit, lr, detail, onLr, onDetail } = props;
  return (
    <div className="setup">
      <ExamplePicker data={data} thumbs={thumbs} sampleIdx={sampleIdx} onPick={onPick} onShuffle={onShuffle} />
      <InitBlock init={init} edited={edited} onChange={onInit} />
      <NetworkBlock
        activation={init.activation}
        lr={lr}
        detail={detail}
        onActivation={(a) => onInit({ ...init, activation: a })}
        onLr={onLr}
        onDetail={onDetail}
      />
      <TrainingBlock
        nTest={data.nTest}
        nTrain={data.nTrain}
        accuracy={props.accuracy}
        trainMsg={props.trainMsg}
        training={props.training}
        onCommit={props.onCommit}
        onEpoch={props.onEpoch}
        onReset={props.onReset}
      />
    </div>
  );
}
