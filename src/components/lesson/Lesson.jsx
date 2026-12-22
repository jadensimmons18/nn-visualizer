// A "lesson": one network, one example, and a slow narrated walkthrough of a
// single training step. Owns the network and playback state; MiniView draws it.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Network, makeTrainer, evaluate, shuffled, mulberry32 } from "../../lib/nn.js";
import { buildModel, buildSteps, PHASES } from "../../lib/steps.js";
import { fmt } from "../../lib/format.js";
import { TexHtml } from "../Tex.jsx";
import { SetupPanel } from "./SetupPanel.jsx";
import { Transport, SPEEDS } from "./Transport.jsx";
import { Inspector } from "./Inspector.jsx";
import { registerLesson } from "./keyboard.js";
import { MiniView } from "../views/MiniView.jsx";

const sameNeuron = (a, b) => !!(a && b && a.layer === b.layer && a.index === b.index);

/** One example of each digit from the test set, in order, so every class is one click away. */
function pickThumbs(data, rng, sampleIdx) {
  const { testStart, nTest, labels } = data;
  const out = [];
  const order = shuffled(nTest, rng);
  for (let d = 0; d < 10; d++) {
    for (const o of order) {
      if (labels[testStart + o] === d) { out.push(testStart + o); break; }
    }
  }
  if (!out.includes(sampleIdx)) out[labels[sampleIdx]] = sampleIdx;
  return out;
}

export function Lesson({ data, sizes, init: initialInit, lr: initialLr, detail: initialDetail, sampleIdx: initialSample }) {
  // ------------------------------------------------------------ network state
  const rng = useRef(null);
  if (!rng.current) rng.current = mulberry32(11);
  const netRef = useRef(null);
  if (!netRef.current) netRef.current = new Network(sizes, initialInit.activation).initialize(initialInit);
  // The network is mutated in place (training, hand edits); bumping `version` tells React it changed.
  const [version, setVersion] = useState(0);
  const touch = () => setVersion((v) => v + 1);

  const [init, setInit] = useState(initialInit);
  const [lr, setLr] = useState(initialLr);
  const [detail, setDetail] = useState(initialDetail);
  const [sampleIdx, setSampleIdx] = useState(initialSample);
  const [thumbs, setThumbs] = useState(() => pickThumbs(data, rng.current, initialSample));
  const [edited, setEdited] = useState(false);
  const [follow, setFollow] = useState(null);
  const [selectedWeight, setSelectedWeight] = useState(null);

  // ------------------------------------------------------------ training state
  const [accuracy, setAccuracy] = useState(null);
  const [trainMsg, setTrainMsg] = useState("");
  const [training, setTraining] = useState(null);
  const lastAcc = useRef(null);
  const epochs = useRef(0);

  const refreshAccuracy = useCallback(
    (reset = false) => {
      const { acc, loss } = evaluate(netRef.current, data.mini, data.labels, data.testStart, data.n);
      const prev = reset ? null : lastAcc.current;
      lastAcc.current = acc;
      setAccuracy({ acc, loss, delta: prev == null ? null : acc - prev });
    },
    [data],
  );
  useEffect(() => refreshAccuracy(true), [refreshAccuracy]);

  // ------------------------------------------------------------ the script
  const model = useMemo(
    () => buildModel(netRef.current, data.image(sampleIdx), data.labels[sampleIdx], lr),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [version, sampleIdx, lr, data],
  );
  const steps = useMemo(() => buildSteps(model, { follow, detail }), [model, follow, detail]);

  // ------------------------------------------------------------ playback
  const [rawIndex, setIndex] = useState(0);
  const index = Math.min(rawIndex, steps.length - 1);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const indexRef = useRef(index);
  indexRef.current = index;
  const elapsed = useRef(0);
  const timelineRef = useRef(null);

  const setProgress = (f) => {
    const seg = timelineRef.current?.children[indexRef.current];
    if (seg) seg.style.setProperty("--p", f);
  };

  const goto = useCallback(
    (i) => {
      elapsed.current = 0;
      setIndex(Math.max(0, Math.min(steps.length - 1, i)));
    },
    [steps.length],
  );
  const pause = () => setPlaying(false);
  const play = () => {
    if (index >= steps.length - 1) goto(0);
    setPlaying(true);
  };
  const toggle = () => (playing ? pause() : play());
  const next = () => index < steps.length - 1 && goto(index + 1);
  const prev = () => index > 0 && goto(index - 1);

  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    let raf = requestAnimationFrame(function tick(now) {
      elapsed.current += now - last;
      last = now;
      const i = indexRef.current;
      const dur = SPEEDS[speed].ms * steps[i].weight;
      if (elapsed.current >= dur) {
        if (i >= steps.length - 1) {
          setProgress(1);
          setPlaying(false);
          return;
        }
        elapsed.current = 0;
        indexRef.current = i + 1;
        setIndex(i + 1);
      }
      setProgress(Math.min(1, elapsed.current / dur));
      raf = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, steps]);

  /** Start over at step 1 (after the network or example changes). */
  const restart = () => {
    setPlaying(false);
    goto(0);
  };

  // ------------------------------------------------------------ actions
  const reinit = (nextInit = init) => {
    netRef.current = new Network(sizes, nextInit.activation).initialize(nextInit);
    epochs.current = 0;
    setInit(nextInit);
    setEdited(false);
    setTrainMsg("");
    touch();
    restart();
    refreshAccuracy(true);
  };

  const commitUpdate = () => {
    netRef.current = model.after;
    setTrainMsg(`Applied. Loss on this image: ${fmt(model.loss)} → ${fmt(model.loss2)}.`);
    touch();
    restart();
    refreshAccuracy();
  };

  const trainEpoch = async () => {
    if (training) return;
    setPlaying(false);
    const { nTrain } = data;
    const X = data.mini;
    const net = netRef.current;
    const trainBatch = makeTrainer(net);
    const order = shuffled(nTrain, rng.current);
    const B = 10;
    let loss = 0;
    setTraining("Training… 0%");
    for (let s = 0; s < nTrain; s += B) {
      loss += trainBatch(X, data.labels, order, s, Math.min(B, nTrain - s), lr);
      if ((s / B) % 50 === 0) {
        setTraining(`Training… ${Math.round((s / nTrain) * 100)}%`);
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    epochs.current++;
    setTraining(null);
    setTrainMsg(`Epoch ${epochs.current} done. Mean training loss ${fmt(loss / nTrain)}.`);
    touch();
    restart();
    refreshAccuracy();
  };

  const toggleFollow = (f) => {
    const nextFollow = sameNeuron(f, follow) ? null : f;
    setFollow(nextFollow);
    setSelectedWeight(null);
    setPlaying(false);
    // jump to where the followed neuron's story begins
    let start = 0;
    if (nextFollow) {
      const s = buildSteps(model, { follow: nextFollow, detail });
      start = Math.max(0, s.findIndex((q) => sameNeuron(q.focus, nextFollow)));
    }
    goto(start);
  };

  const editWeight = (l, j, i, v) => {
    netRef.current.setW(l, j, i, v);
    setEdited(true);
    touch();
  };
  const editBias = (l, j, v) => {
    netRef.current.b[l][j] = v;
    setEdited(true);
    touch();
  };

  // ------------------------------------------------------------ visibility + keyboard
  const rootRef = useRef(null);
  const api = useRef(null);
  api.current = { toggle, next, prev, pause };
  useEffect(() => {
    const entry = { ratio: 0, api };
    const unregister = registerLesson(entry);
    const io = new IntersectionObserver(
      ([e]) => {
        entry.ratio = e.intersectionRatio;
        if (!e.intersectionRatio) setPlaying(false);
      },
      { threshold: [0, 0.15, 0.3, 0.5, 0.7] },
    );
    io.observe(rootRef.current);
    return () => {
      io.disconnect();
      unregister();
    };
  }, []);

  // ------------------------------------------------------------ render
  const step = steps[index];
  const inspected = follow || step.focus || null;

  return (
    <div className="lesson" ref={rootRef} tabIndex={-1}>
      <SetupPanel
        data={data}
        thumbs={thumbs}
        sampleIdx={sampleIdx}
        onPick={(idx) => {
          setSampleIdx(idx);
          restart();
        }}
        onShuffle={() => setThumbs(pickThumbs(data, rng.current, sampleIdx))}
        init={init}
        edited={edited}
        onInit={reinit}
        lr={lr}
        onLr={setLr}
        detail={detail}
        onDetail={(d) => {
          setDetail(d);
          restart();
        }}
        accuracy={accuracy}
        trainMsg={trainMsg}
        training={training}
        onCommit={commitUpdate}
        onEpoch={trainEpoch}
        onReset={() => reinit()}
      />

      <div className="lesson-grid">
        <figure className="stage mini-stage">
          <MiniView
            model={model}
            step={step}
            follow={follow}
            inspected={inspected}
            selectedWeight={selectedWeight}
            onFollow={toggleFollow}
          />
        </figure>
        <aside className="narration">
          <div className="narr-head">
            <div className={`phase-chip ph-${step.phase}`}>{PHASES[step.phase].label}</div>
            <div className="step-counter">
              Step {index + 1} of {steps.length}
            </div>
          </div>
          {/* keyed on the step so the fade-in replays each time it changes */}
          <div className="narr-scroll" key={`${index}:${steps.length}:${version}`}>
            <TexHtml as="h3" className="step-title enter" html={step.title} />
            <TexHtml className="step-body enter" html={step.html} />
          </div>
          <Inspector
            model={model}
            step={step}
            steps={steps}
            index={index}
            target={inspected}
            follow={follow}
            selectedWeight={selectedWeight}
            onSelectWeight={setSelectedWeight}
            onFollow={toggleFollow}
            onEditWeight={editWeight}
            onEditBias={editBias}
          />
        </aside>
      </div>

      <Transport
        ref={timelineRef}
        steps={steps}
        index={index}
        playing={playing}
        speed={speed}
        onToggle={toggle}
        onPrev={prev}
        onNext={next}
        onGoto={goto}
        onSpeed={setSpeed}
      />
    </div>
  );
}
