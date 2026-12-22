// KaTeX helpers. Narration is generated as HTML strings with $…$ (inline) and
// $$…$$ (display) math; texify() turns those into typeset HTML.

import katex from "katex";

const cache = new Map();

function render(src, display) {
  const key = (display ? "D" : "I") + src;
  let out = cache.get(key);
  if (out == null) {
    out = katex.renderToString(src, { throwOnError: false, displayMode: display, strict: false });
    if (cache.size > 4000) cache.clear();
    cache.set(key, out);
  }
  return out;
}

export function texify(html) {
  return html
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, s) => render(s, true))
    .replace(/\$([^$]+?)\$/g, (_, s) => render(s, false));
}

export function tex(src, display = false) {
  return render(src, display);
}
