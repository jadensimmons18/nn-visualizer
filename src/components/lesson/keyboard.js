// Space and the arrow keys drive whichever lesson is most visible on screen.
// Each mounted lesson registers a small controller; an IntersectionObserver
// in the lesson keeps its `ratio` (how much of it is on screen) up to date.

const lessons = new Set();
let installed = false;

function active() {
  let best = null;
  for (const l of lessons) if (!best || l.ratio > best.ratio) best = l;
  return best && best.ratio > 0.15 ? best : null;
}

function onKey(e) {
  const lesson = active();
  if (!lesson) return;
  const tag = (e.target.tagName || "").toLowerCase();
  if (["input", "select", "textarea"].includes(tag)) return;
  const api = lesson.api.current;
  if (e.key === " ") {
    e.preventDefault();
    api.toggle();
  } else if (e.key === "ArrowRight") {
    e.preventDefault();
    api.pause();
    api.next();
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    api.pause();
    api.prev();
  }
}

/** @param entry {{ ratio: number, api: { current: { toggle, next, prev, pause } } }} */
export function registerLesson(entry) {
  lessons.add(entry);
  if (!installed) {
    document.addEventListener("keydown", onKey);
    installed = true;
  }
  return () => lessons.delete(entry);
}
