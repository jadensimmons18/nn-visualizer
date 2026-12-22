import { useEffect } from "react";
import Lenis from "lenis";
import "lenis/dist/lenis.css";

const NAV_OFFSET = -64;

/**
 * Light smooth scrolling (Lenis) plus smooth in-page anchor links.
 * lerp 0.2 is only a touch softer than native scrolling (Lenis' default is 0.1).
 */
export function useSmoothScroll() {
  useEffect(() => {
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let lenis = null;
    let raf = 0;
    if (!reduceMotion) {
      lenis = new Lenis({ lerp: 0.2, smoothWheel: true });
      const loop = (t) => {
        lenis.raf(t);
        raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);
    }

    // Event delegation: works for every in-page link, including ones rendered later.
    const onClick = (e) => {
      const a = e.target.closest?.('a[href^="#"]');
      if (!a) return;
      const id = a.getAttribute("href");
      const target = id === "#top" ? document.body : document.querySelector(id);
      if (!target) return;
      e.preventDefault();
      if (lenis) lenis.scrollTo(target, { offset: NAV_OFFSET, duration: 0.7, easing: (t) => 1 - Math.pow(1 - t, 3) });
      else target.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" });
      history.replaceState(null, "", id);
    };
    document.addEventListener("click", onClick);

    return () => {
      document.removeEventListener("click", onClick);
      cancelAnimationFrame(raf);
      lenis?.destroy();
    };
  }, []);
}
