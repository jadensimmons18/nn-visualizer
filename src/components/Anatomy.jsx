import { Reveal } from "./Reveal.jsx";
import { Tex } from "./Tex.jsx";

const CARDS = [
  {
    num: "1 · Forward",
    title: "Each neuron weighs its evidence",
    text: "A hidden neuron multiplies each input by a weight, adds them up with a bias, and passes the total through a ReLU, which keeps positive values and turns negative ones into zero.",
    tex: String.raw`\begin{gathered} z_j = \sum_i w_{j,i}\, x_i + b_j \\[4pt] h_j = \operatorname{ReLU}(z_j) = \max(0,\, z_j) \end{gathered}`,
  },
  {
    num: "2 · Guess",
    title: "Logits become probabilities",
    text: (
      <>
        Each output neuron sums the hidden activations into a score, or <em>logit</em>. The softmax turns all ten
        scores into probabilities that add up to one.
      </>
    ),
    tex: String.raw`\begin{gathered} u_k = \sum_j v_{k,j}\, h_j + c_k \\[4pt] p_k = \frac{e^{u_k}}{\sum_m e^{u_m}} \end{gathered}`,
  },
  {
    num: "3 · Score",
    title: "The loss measures surprise",
    text: "Cross-entropy only cares how much probability went to the right answer. Confidently wrong guesses are punished hardest.",
    tex: String.raw`L = -\ln p_y`,
  },
  {
    num: "4 · Blame",
    title: "Errors flow backwards",
    text: "The chain rule hands each neuron its share of the blame, layer by layer, from the output back towards the input.",
    tex: String.raw`\begin{gathered} \delta_k = p_k - [k{=}y] \\[4pt] \delta^h_j = [z_j > 0]\sum_k v_{k,j}\,\delta_k \end{gathered}`,
  },
  {
    num: "5 · Learn",
    title: "Every weight steps downhill",
    text: "A weight's gradient is its neuron's error times the signal on its wire. Then each weight takes a small step against that gradient.",
    tex: String.raw`\begin{gathered} \frac{\partial L}{\partial w_{j,i}} = \delta^h_j\, x_i \\[4pt] w \leftarrow w - \eta\,\frac{\partial L}{\partial w} \end{gathered}`,
  },
];

export function Anatomy() {
  return (
    <section className="chapter" id="anatomy">
      <Reveal className="prose">
        <p className="chapter-num">II.</p>
        <h2>The anatomy of a guess, and of a correction</h2>
        <p>
          The network in this essay has a three-layer shape. Inputs feed a <em>hidden layer</em> of neurons,
          and those feed ten <em>output</em> neurons, one per digit. Every arrow carries a <em>weight</em>, and every
          neuron has a <em>bias</em>. These numbers are the network's entire knowledge, and learning means nothing more
          than adjusting them.
        </p>
      </Reveal>
      <Reveal className="anatomy">
        {CARDS.map((c) => (
          <article className="card" key={c.num}>
            <p className="card-num">{c.num}</p>
            <h3>{c.title}</h3>
            <p>{c.text}</p>
            <Tex as="div" className="eq" math={c.tex} display />
          </article>
        ))}
      </Reveal>
    </section>
  );
}
