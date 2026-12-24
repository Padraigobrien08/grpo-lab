"use client";

import { useEffect, useRef, useState } from "react";

/**
 * A display formula that scrolls sideways when it is wider than its box. Only then does it join
 * the tab order, so keyboard users can scroll it without tabbing through every formula. The HTML
 * arrives already rendered, which keeps KaTeX itself out of this component's bundle.
 */
export function MathBlock({ html, className }: { html: string; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [scrolls, setScrolls] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setScrolls(el.scrollWidth > el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return (
    <div
      ref={ref}
      className={className}
      {...(scrolls && { tabIndex: 0, role: "group", "aria-label": "Formula, scrolls sideways" })}
      // KaTeX escapes the TeX it renders, and trust is off (see lib/math.ts)
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
