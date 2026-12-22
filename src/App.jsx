import { useEffect, useMemo, useState } from "react";
import { loadMNIST } from "./lib/data.js";
import { DEFAULT_INIT } from "./lib/nn.js";
import { useSmoothScroll } from "./hooks/useSmoothScroll.js";
import { Nav } from "./components/Nav.jsx";
import { DataSection } from "./components/DataSection.jsx";
import { Anatomy } from "./components/Anatomy.jsx";
import { Reveal } from "./components/Reveal.jsx";
import { Lesson } from "./components/lesson/Lesson.jsx";
import { Lab } from "./components/lab/Lab.jsx";

function firstOf(data, digit) {
  for (let s = data.testStart; s < data.n; s++) if (data.labels[s] === digit) return s;
  return data.testStart;
}

export function App() {
  useSmoothScroll();
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    loadMNIST().then(setData, (err) => setError(err.message));
  }, []);

  const miniCfg = useMemo(
    () => data && {
      sizes: [49, 6, 10],
      init: { ...DEFAULT_INIT },
      lr: 0.2,
      detail: { hidden: "neuron", output: "neuron" },
      sampleIdx: firstOf(data, 3),
    },
    [data],
  );
  return (
    <>
      <Nav />
      <main id="top">
        {!data && (
          <div className={`loading ${error ? "error" : ""}`}>
            {error ? (
              <>Couldn't load the MNIST sample ({error}). Check that public/data/mnist-subset.bin exists.</>
            ) : (
              <>
                <span className="spinner" aria-hidden="true" /> Loading 6,000 MNIST digits…
              </>
            )}
          </div>
        )}

        <DataSection data={data} />
        <Anatomy />

        <section className="chapter" id="small">
          <Reveal className="prose">
            <p className="chapter-num">III.</p>
            <h2>A network you can hold in your head</h2>
            <p>
              The network is deliberately small: 49 inputs (the 7×7 image), <b>6 hidden neurons</b> and 10 outputs,
              364 parameters in all. Few enough that every connection is drawn, and you can watch each neuron take its
              turn.
            </p>
            <p className="instructions">
              <b>How to use it.</b> Press <kbd>play</kbd> (or <kbd>space</kbd>) and the walkthrough moves through one
              complete training step, pausing several seconds on each step. Use <kbd>←</kbd> <kbd>→</kbd> to step by
              hand, or click the timeline. <b>Click any neuron to follow it.</b> Its part of the story expands into a
              detailed, multi-step account, and the inspector lets you edit its weights directly.
            </p>
          </Reveal>
          <Reveal className="figure full-bleed">{data && <Lesson data={data} {...miniCfg} />}</Reveal>
          <Reveal as="p" className="fig-note">
            <b>Figure 2.</b> One step of stochastic gradient descent on the network. Try setting the weights to{" "}
            <em>All zeros</em> and watch the six hidden neurons compute identical values and receive no error at all.
          </Reveal>
        </section>

        <section className="chapter" id="lab">
          <Reveal className="prose">
            <p className="chapter-num">IV.</p>
            <h2>The initialization lab</h2>
            <p>
              Before a network has seen a single example its weights must be set to <em>something</em>, and that choice
              matters far more than it seems to. Three things can go wrong:
            </p>
            <ul className="fancy">
              <li>
                <b>Symmetry.</b> If every weight starts equal, every hidden neuron computes the same value and receives
                the same gradient. They stay twins forever, and a layer of six neurons behaves like one.
              </li>
              <li>
                <b>Vanishing signals.</b> If weights are tiny, activations hover near their resting value and gradients
                shrink as they travel backwards. Learning stalls before it starts.
              </li>
              <li>
                <b>Exploding or dead units.</b> If weights are large, pre-activations are huge. ReLU outputs blow up and
                the first updates overshoot, which can push neurons permanently negative so they go <em>dead</em> and
                never learn again. (Sigmoid and tanh neurons instead pin to their flat extremes, where the gradient
                vanishes.)
              </li>
            </ul>
            <p>
              Schemes like <em>Xavier</em> and <em>He</em> pick the spread of the random weights from the number of
              inputs each neuron has, so signals keep a sensible size as they pass through. Run the comparison to see
              each failure play out, and the fixes work.
            </p>
          </Reveal>
          <Reveal className="figure wide">{data && <Lab data={data} />}</Reveal>
        </section>

        <section className="chapter notes" id="notes">
          <Reveal className="prose">
            <h2>Notes &amp; further reading</h2>
            <ol className="refs">
              <li>Rumelhart, D. E., Hinton, G. E. &amp; Williams, R. J. (1986). <em>Learning representations by back-propagating errors.</em> Nature 323, 533–536.</li>
              <li>LeCun, Y., Bottou, L., Bengio, Y. &amp; Haffner, P. (1998). <em>Gradient-based learning applied to document recognition.</em> Proceedings of the IEEE 86(11).</li>
              <li>Glorot, X. &amp; Bengio, Y. (2010). <em>Understanding the difficulty of training deep feedforward neural networks.</em> AISTATS.</li>
              <li>He, K., Zhang, X., Ren, S. &amp; Sun, J. (2015). <em>Delving deep into rectifiers.</em> ICCV.</li>
              <li>Nielsen, M. (2015). <em>Neural Networks and Deep Learning.</em> Determination Press.</li>
            </ol>
            <p className="small muted">
              Everything on this page runs in your browser, built with React and plain JavaScript, with no
              machine-learning library. The data is a fixed sample of 5,000 training and 1,000 test images from MNIST.
              The original images are 28×28; the network sees each one averaged to 7×7 and rescaled so its darkest
              block is 1.
            </p>
          </Reveal>
        </section>
      </main>

      <footer className="footer">
        <span>
          Backprop, <em>Slowly</em>
        </span>
        <a href="#top">Back to top ↑</a>
      </footer>
    </>
  );
}
