export function Legend() {
  return (
    <div className="legend">
      <span><i className="sw pos" />positive / increase</span>
      <span><i className="sw neg" />negative / decrease</span>
      <span><i className="sw thick" />thicker = larger magnitude</span>
      <span className="hint">Click a neuron to follow it</span>
    </div>
  );
}
