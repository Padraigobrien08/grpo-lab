"use client";

import { useState } from "react";

/** Out of 100 groups of eight, how many are unanimous if every question had the same pass rate. */
export function WastedGroups() {
  const [rate, setRate] = useState(6);
  const p = rate / 100;
  const wasted = Math.round(100 * (p ** 8 + (1 - p) ** 8));
  return (
    <div className="font-sans text-sm text-(--ink-2)">
      <label htmlFor="rate" className="block text-base text-(--ink)">
        If every answer has a <strong className="font-mono font-medium">{rate}%</strong> chance of
        being right
      </label>
      <input
        id="rate"
        type="range"
        min={1}
        max={99}
        value={rate}
        onChange={(e) => setRate(Number(e.target.value))}
        className="mt-3 h-8 w-full accent-(--accent)"
      />
      <div aria-hidden className="mt-3 grid grid-cols-[repeat(20,minmax(0,1fr))] gap-1">
        {Array.from({ length: 100 }, (_, i) => (
          <span
            key={i}
            className="aspect-square"
            style={{ background: i < wasted ? "var(--broke)" : "var(--wrong)" }}
          />
        ))}
      </div>
      <p aria-live="polite" className="mt-3 text-base">
        <strong className="font-mono font-medium text-(--broke-ink)">{wasted}</strong> of 100 groups
        are all right or all wrong.
      </p>
    </div>
  );
}
