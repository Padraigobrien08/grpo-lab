"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";

import { ErrorBlock, LoadingBlock } from "@/components/states";
import { useJson } from "@/lib/api";
import { cellAt, cellPath, GRID_COLS, outcome, OUTCOMES } from "@/lib/outcomes";
import { cn } from "@/lib/utils";

/** Written by scripts/site_results.py. `answers` and `correct` have one entry per run, in order. */
type ProblemData = {
  runs: string[]; // "base", then "<recipe>-<seed>"
  problems: { q: string; gold: string; answers: (string | null)[]; correct: string }[];
};

const RECIPES = [
  { key: "grpo", name: "GRPO" },
  { key: "drgrpo", name: "Dr. GRPO" },
  { key: "dapo_lite", name: "DAPO-lite" },
];
const SEEDS = ["0", "1", "2"];
const DEFAULT_RUN = "grpo-2"; // the run on the front page
const ALL_FIXED = /^01+$/;
const ALL_BROKEN = /^10+$/;

const button =
  "min-h-10 rounded-md border border-(--rule) px-3 font-medium text-(--ink) hover:border-(--ink)";

export function ProblemMap() {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const data = useJson<ProblemData>("/problems.json");

  if (data.state === "error") return <ErrorBlock error={data.error} />;
  if (data.state !== "ready") return <div className="mt-8"><LoadingBlock rows={8} /></div>;
  const { runs, problems } = data.data;

  const requestedRun = params.get("run");
  const run = requestedRun && runs.indexOf(requestedRun) > 0 ? requestedRun : DEFAULT_RUN;
  const [recipe, seed] = run.split("-");
  const runIdx = runs.indexOf(run);
  const inTestOrder = params.get("order") === "test";

  const requested = params.get("problem");
  const valid = (i: number) => Number.isInteger(i) && i >= 0 && i < problems.length;
  // Without a problem in the URL, open one that every trained run fixed.
  const selected =
    requested !== null && valid(Number(requested))
      ? Number(requested)
      : Math.max(0, problems.findIndex((p) => ALL_FIXED.test(p.correct)));

  const set = (next: Record<string, string | null>) => {
    const q = new URLSearchParams(params.toString());
    for (const [k, v] of Object.entries(next)) {
      if (v === null) q.delete(k);
      else q.set(k, v);
    }
    router.replace(`${pathname}?${q.toString()}`, { scroll: false });
  };
  const select = (i: number) => set({ problem: String(i) });

  const outcomes = problems.map((p) => outcome(p.correct[0] === "1", p.correct[runIdx] === "1"));
  const byOutcome = OUTCOMES.map((o) => ({
    ...o,
    problems: outcomes.flatMap((k, i) => (k === o.key ? [i] : [])),
  }));
  // order[position on the grid] = problem, and its inverse.
  const order = inTestOrder ? problems.map((_, i) => i) : byOutcome.flatMap((o) => o.problems);
  const position = new Array<number>(order.length);
  order.forEach((problem, pos) => (position[problem] = pos));

  const rows = Math.ceil(problems.length / GRID_COLS);
  const ring = cellAt(position[selected], rows);
  const current = problems[selected];
  const state = OUTCOMES.find((o) => o.key === outcomes[selected])!;

  const pick = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const col = Math.floor(((e.clientX - box.left) / box.width) * GRID_COLS);
    const row = Math.floor(((e.clientY - box.top) / box.height) * rows);
    const problem = order[col * rows + row];
    if (problem !== undefined) select(problem);
  };
  const step = (e: React.KeyboardEvent) => {
    const at = position[selected];
    const to = {
      ArrowUp: at - 1,
      ArrowDown: at + 1,
      ArrowLeft: at - rows,
      ArrowRight: at + rows,
      Home: 0,
      End: order.length - 1,
    }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    const problem = order[to];
    if (problem !== undefined) select(problem);
  };
  /** The next problem after the selected one that passes, wrapping round. */
  const next = (test: (i: number) => boolean) => () => {
    for (let k = 1; k <= problems.length; k++) {
      const i = (selected + k) % problems.length;
      if (test(i)) return select(i);
    }
  };
  const count = (re: RegExp) => problems.filter((p) => re.test(p.correct)).length;

  return (
    <div className="mt-7 grid gap-x-14 gap-y-10 lg:grid-cols-2">
      <section aria-label="Map" className="min-w-0 font-sans text-sm text-(--ink-2)">
        <div className="flex flex-wrap gap-x-4 gap-y-3">
          <Choice
            label="Recipe"
            value={recipe}
            options={RECIPES.map((r) => [r.key, r.name])}
            onChange={(v) => set({ run: `${v}-${seed}` })}
          />
          <Choice
            label="Seed"
            value={seed}
            options={SEEDS.map((s) => [s, s])}
            onChange={(v) => set({ run: `${recipe}-${v}` })}
          />
          <Choice
            label="Order"
            value={inTestOrder ? "test" : "outcome"}
            options={[
              ["outcome", "Outcome"],
              ["test", "Test set"],
            ]}
            onChange={(v) => set({ order: v === "test" ? v : null })}
          />
        </div>
        {/* A slider to assistive tech: one value out of many, moved with the arrow keys. Its number
            is the place on the grid, which moves in step with the keys; the text names the problem. */}
        <svg
          viewBox={`0 0 ${GRID_COLS * 10} ${rows * 10}`}
          role="slider"
          tabIndex={0}
          aria-label="Selected problem"
          aria-valuemin={1}
          aria-valuemax={problems.length}
          aria-valuenow={position[selected] + 1}
          aria-valuetext={`Problem ${selected}, ${state.label}`}
          onClick={pick}
          onKeyDown={step}
          className="mt-5 block h-auto w-full cursor-pointer overflow-visible"
        >
          <rect width={GRID_COLS * 10} height={rows * 10} fill="transparent" />
          {byOutcome.map((o) => (
            <path
              key={o.key}
              d={cellPath(o.problems.map((i) => position[i]), rows)}
              style={{ fill: o.fill }}
            />
          ))}
          <rect
            x={ring.x - 1}
            y={ring.y - 1}
            width={12}
            height={12}
            fill="none"
            strokeWidth={2.5}
            style={{ stroke: "var(--ink)" }}
          />
        </svg>
        <ul className="mt-4 grid grid-cols-2 gap-x-3 gap-y-3 leading-snug sm:grid-cols-4">
          {byOutcome.map((o) => (
            <li key={o.key}>
              <span className="flex items-center gap-2 font-mono text-2xl" style={{ color: o.ink }}>
                <span aria-hidden className="size-3" style={{ background: o.fill }} />
                {o.problems.length}
              </span>
              {o.label}
            </li>
          ))}
        </ul>
      </section>

      <section aria-label="Selected problem" className="min-w-0">
        <div className="flex flex-wrap gap-2 font-sans text-sm">
          <button type="button" className={button} onClick={next((i) => outcomes[i] === "fixed")}>
            Next fixed
          </button>
          <button type="button" className={button} onClick={next((i) => outcomes[i] === "broke")}>
            Next broken
          </button>
          <button
            type="button"
            className={button}
            onClick={next((i) => ALL_FIXED.test(problems[i].correct))}
          >
            Fixed by all nine ({count(ALL_FIXED)})
          </button>
          <button
            type="button"
            className={button}
            onClick={next((i) => ALL_BROKEN.test(problems[i].correct))}
          >
            Broken by all nine ({count(ALL_BROKEN)})
          </button>
        </div>

        <div aria-live="polite">
          <p className="mt-6 flex flex-wrap items-center gap-x-3 font-sans text-sm text-(--ink-2)">
            <span className="font-mono">test-{selected}</span>
            <span className="flex items-center gap-2 font-medium" style={{ color: state.ink }}>
              <span aria-hidden className="size-3" style={{ background: state.fill }} />
              {state.label}
            </span>
          </p>
          <p className="mt-2 text-xl leading-normal">{current.q}</p>
          <p className="mt-3 text-lg text-(--ink-2)">
            Correct answer{" "}
            <strong className="font-mono font-medium text-(--ink)">{current.gold}</strong>
          </p>
        </div>

        <table className="mt-6 w-full table-fixed border-separate border-spacing-x-1 border-spacing-y-1.5 font-sans text-sm sm:border-spacing-x-2">
          <caption className="sr-only">Each model&rsquo;s final answer to this problem</caption>
          <thead className="text-(--ink-2)">
            <tr>
              <th scope="col" className="w-24 text-left font-normal">
                Answers
              </th>
              {SEEDS.map((s) => (
                <th key={s} scope="col" className="text-left font-normal">
                  Seed {s}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {RECIPES.map((r) => (
              <tr key={r.key}>
                <th scope="row" className="text-left font-normal text-(--ink-2)">
                  {r.name}
                </th>
                {SEEDS.map((s) => {
                  const k = runs.indexOf(`${r.key}-${s}`);
                  return (
                    <AnswerCell
                      key={s}
                      answer={current.answers[k]}
                      correct={current.correct[k] === "1"}
                      current={k === runIdx}
                    />
                  );
                })}
              </tr>
            ))}
            <tr>
              <th scope="row" className="text-left font-normal text-(--ink-2)">
                Base model
              </th>
              <AnswerCell answer={current.answers[0]} correct={current.correct[0] === "1"} />
            </tr>
          </tbody>
        </table>
        <p className="mt-3 font-sans text-sm text-(--ink-2)">
          Filled answers are correct. The outlined one is the run on the map. &ldquo;None&rdquo;
          means no single boxed number, which scores as wrong.
        </p>
      </section>
    </div>
  );
}

function AnswerCell({
  answer,
  correct,
  current = false,
}: {
  answer: string | null;
  correct: boolean;
  current?: boolean;
}) {
  return (
    <td
      className={cn(
        "rounded-sm px-2.5 py-2 font-mono wrap-anywhere",
        correct ? "bg-(--accent) text-(--paper)" : "bg-(--code-bg) text-(--broke-ink)",
        current && "outline-2 outline-offset-1 outline-(--ink)",
      )}
    >
      {answer ?? "None"}
      <span className="sr-only">{correct ? ", correct" : ", wrong"}</span>
    </td>
  );
}

function Choice({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: [value: string, name: string][];
  onChange: (value: string) => void;
}) {
  return (
    <fieldset>
      <legend className="mb-1">{label}</legend>
      <div className="flex rounded-md border border-(--ink)">
        {options.map(([v, name]) => (
          <label
            key={v}
            className="flex min-h-10 cursor-pointer items-center px-2.5 font-medium text-(--ink) first:rounded-l-[5px] last:rounded-r-[5px] has-checked:bg-(--ink) has-checked:text-(--paper) has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-(--accent)"
          >
            <input
              type="radio"
              name={label}
              value={v}
              checked={v === value}
              onChange={() => onChange(v)}
              className="sr-only"
            />
            {name}
          </label>
        ))}
      </div>
    </fieldset>
  );
}
