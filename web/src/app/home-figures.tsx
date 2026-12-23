/** The front page's figures: plain SVG and HTML rendered at build time, no client JavaScript. */

import Link from "next/link";

import { cellPath, GRID_COLS, OUTCOMES } from "@/lib/outcomes";

type Shown = { seed: number; kept: number; fixed: number; broke: number; wrong: number };

export function ProblemGrid({ seed, total, ...n }: Shown & { total: number }) {
  const rows = Math.ceil(total / GRID_COLS);
  const groups = OUTCOMES.map((o) => ({ ...o, n: n[o.key] }));
  const cells = (from: number, count: number) =>
    cellPath(Array.from({ length: count }, (_, i) => from + i), rows);
  const start = (g: number) => groups.slice(0, g).reduce((sum, { n }) => sum + n, 0);

  return (
    <figure className="max-w-xl lg:max-w-none">
      <svg
        viewBox={`0 0 ${GRID_COLS * 10} ${rows * 10}`}
        role="img"
        aria-label={`${total} test problems: ${groups.map((g) => `${g.n} ${g.label}`).join(", ")}`}
        className="block h-auto w-full"
      >
        {groups.map((g, i) => (
          <path key={g.label} d={cells(start(i), g.n)} style={{ fill: g.fill }} />
        ))}
      </svg>
      <ul className="mt-4 grid grid-cols-2 gap-x-3 gap-y-4 font-sans text-sm leading-snug text-(--ink-2) sm:grid-cols-4">
        {groups.map((g) => (
          <li key={g.label}>
            <span className="flex items-center gap-2 font-mono text-2xl" style={{ color: g.ink }}>
              <span aria-hidden className="size-3" style={{ background: g.fill }} />
              {g.n}
            </span>
            {g.label}
          </li>
        ))}
      </ul>
      <figcaption className="mt-4 max-w-[70ch] text-base text-(--ink-2)">
        Each square is one of the {total.toLocaleString("en-GB")} GSM8K test problems, answered
        greedily by the base model and by the run with the middle score (seed {seed}).{" "}
        <Link href="/problems">Open any problem</Link>
      </figcaption>
    </figure>
  );
}

export function PassAtK({
  rows,
  seeds,
}: {
  rows: { k: number; base: number; trained: number }[];
  seeds: number;
}) {
  return (
    <BeforeAfter
      title="Problems solved within k sampled tries"
      rows={rows.map((r) => ({ ...r, label: r.k === 1 ? "1 try" : `${r.k} tries` }))}
      seeds={seeds}
    />
  );
}

/** One row per label: a dot for the base model, a dot for GRPO, and the gain in points. */
export function BeforeAfter({
  title,
  rows,
  seeds,
  cols: widths = "grid-cols-[4rem_minmax(0,1fr)_3.5rem]",
}: {
  title: string;
  rows: { label: string; base: number; trained: number }[];
  seeds: number;
  cols?: string;
}) {
  const cols = `grid ${widths} items-center gap-3`;
  const dot = "absolute top-1/2 size-3.5 -translate-1/2 rounded-full";
  return (
    <figure>
      <figcaption className="mb-3 flex flex-wrap gap-x-6 gap-y-1">
        <span className="w-full">{title}</span>
        <span className="flex items-center gap-2">
          <span aria-hidden className="size-3 rounded-full bg-(--kept)" /> Base
        </span>
        <span className="flex items-center gap-2">
          <span aria-hidden className="size-3 rounded-full bg-(--accent)" /> GRPO, mean of {seeds}{" "}
          seeds
        </span>
      </figcaption>
      <ul>
        {rows.map(({ label, base, trained }) => (
          <li key={label} className={`${cols} h-12 border-t border-(--rule)`}>
            <span>{label}</span>
            <span className="relative h-full">
              <span className="sr-only">
                {(100 * base).toFixed(1)}% to {(100 * trained).toFixed(1)}%, a gain of
              </span>
              <span
                aria-hidden
                className="absolute top-1/2 h-1 -translate-y-1/2 bg-(--accent) opacity-35"
                style={{ left: `${100 * base}%`, width: `${100 * (trained - base)}%` }}
              />
              <span aria-hidden className={`${dot} bg-(--kept)`} style={{ left: `${100 * base}%` }} />
              <span
                aria-hidden
                className={`${dot} bg-(--accent)`}
                style={{ left: `${100 * trained}%` }}
              />
            </span>
            <span className="text-right font-mono text-(--accent)">
              +{(100 * (trained - base)).toFixed(1)}
            </span>
          </li>
        ))}
      </ul>
      <div aria-hidden className={`${cols} border-t border-(--rule) pt-2`}>
        <span />
        <span className="flex justify-between">
          <span>0%</span>
          <span>100%</span>
        </span>
        <span className="text-right">points</span>
      </div>
    </figure>
  );
}

const ENTROPY_MAX = 0.35;

export function EntropyChart({
  curves,
  steps,
}: {
  curves: { grpo: number[]; drgrpo: number[]; dapo_lite: number[] };
  steps: number;
}) {
  const series = [
    { name: "Dr. GRPO", ys: curves.drgrpo, stroke: "var(--ink-2)", ink: "var(--ink-2)", dash: "6 4" },
    { name: "GRPO", ys: curves.grpo, stroke: "var(--ink)", ink: "var(--ink)" },
    { name: "DAPO-lite", ys: curves.dapo_lite, stroke: "var(--broke)", ink: "var(--broke-ink)" },
  ];
  const top = (v: number) => 100 * (1 - v / ENTROPY_MAX);
  // Each value averages a bin of steps, so it is drawn at the middle of its bin.
  const path = (ys: number[]) =>
    ys
      .map((y, i) => `${i ? "L" : "M"}${((100 * (i + 0.5)) / ys.length).toFixed(2)} ${top(y).toFixed(2)}`)
      .join("");
  const summary = series
    .map((s) => `${s.name} from ${s.ys[0].toFixed(2)} to ${s.ys.at(-1)!.toFixed(2)}`)
    .join(", ");

  return (
    <figure>
      <figcaption className="mb-4">Policy entropy (nats) during training, mean of 3 seeds</figcaption>
      {/* The SVG stretches to fit; labels are HTML so their size holds on a phone. */}
      <div role="img" aria-label={summary} className="relative mr-20 ml-8 h-64">
        {[0, 0.1, 0.2, 0.3].map((v) => (
          <div
            key={v}
            className="absolute inset-x-0 border-t border-(--rule)"
            style={{ top: `${top(v)}%` }}
          >
            <span className="absolute -left-8 -translate-y-1/2">{v}</span>
          </div>
        ))}
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          className="absolute inset-0 size-full overflow-visible"
        >
          {series.map((s) => (
            <path
              key={s.name}
              d={path(s.ys)}
              fill="none"
              style={{ stroke: s.stroke }}
              strokeWidth={2.5}
              strokeDasharray={s.dash}
              vectorEffect="non-scaling-stroke"
            />
          ))}
        </svg>
        {series.map((s) => (
          <span
            key={s.name}
            className="absolute left-full -translate-y-1/2 pl-2 whitespace-nowrap"
            style={{ top: `${top(s.ys.at(-1)!)}%`, color: s.ink }}
          >
            {s.name}
          </span>
        ))}
      </div>
      <div aria-hidden className="mt-2 mr-20 ml-8 flex justify-between">
        <span>step 1</span>
        <span>{steps}</span>
      </div>
    </figure>
  );
}
