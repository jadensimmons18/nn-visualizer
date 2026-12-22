import { useEffect, useRef, useState } from "react";

const LINKS = [
  ["#data", "The data"],
  ["#anatomy", "Anatomy"],
  ["#small", "The network"],
  ["#lab", "Initialization lab"],
];

export function Logo({ size = 22 }) {
  return (
    <svg viewBox="0 0 32 32" width={size} height={size} aria-hidden="true">
      <circle cx="16" cy="16" r="13" fill="#d97757" />
      <circle cx="16" cy="16" r="5" fill="#faf9f5" />
    </svg>
  );
}

/** Top bar: brand, section links (the current one highlighted) and a reading-progress line. */
export function Nav() {
  const barRef = useRef(null);
  const [scrolled, setScrolled] = useState(false);
  const [current, setCurrent] = useState(-1);

  useEffect(() => {
    const onScroll = () => {
      const h = document.documentElement;
      const f = h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight);
      if (barRef.current) barRef.current.style.transform = `scaleX(${f})`;
      setScrolled(h.scrollTop > 24);
      let cur = -1;
      LINKS.forEach(([id], i) => {
        const s = document.querySelector(id);
        if (s && s.getBoundingClientRect().top < window.innerHeight * 0.4) cur = i;
      });
      setCurrent(cur);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <>
      <div className="progress" aria-hidden="true">
        <span ref={barRef} />
      </div>
      <header className={`nav ${scrolled ? "scrolled" : ""}`}>
        <a className="brand" href="#top" aria-label="Backprop, Slowly: back to top">
          <Logo />
          <span>
            Backprop, <em>Slowly</em>
          </span>
        </a>
        <nav aria-label="Sections">
          {LINKS.map(([href, label], i) => (
            <a key={href} href={href} className={i === current ? "on" : undefined}>
              {label}
            </a>
          ))}
        </nav>
      </header>
    </>
  );
}
