"use client";

import Link from "next/link";
import { useState } from "react";

import groups from "@/content/groups.json";
import { cn } from "@/lib/utils";

/** What the grader saw. The rewards are the training run's: 1 for right, 0.1 for using the box. */
type Mark = "right" | "wrong" | "unboxed";
const MARKS: Record<Mark, { label: string; reward: number; next: Mark }> = {
  right: { label: "Right", reward: 1.1, next: "wrong" },
  wrong: { label: "Wrong", reward: 0.1, next: "unboxed" },
  unboxed: { label: "No box", reward: 0, next: "right" }, // no box, so it can't be marked right
};

const KINDS = [
  { key: "one_right", label: "One right" },
  { key: "half_right", label: "Half right" },
  { key: "one_wrong", label: "One wrong" },
  { key: "format_only", label: "All wrong, one unboxed" },
  { key: "all_wrong", label: "All wrong" },
] as const;
type Kind = (typeof KINDS)[number]["key"];

const marksOf = (kind: Kind): Mark[] => {
  const { correct, boxed } = groups.examples[kind];
  return correct.map((c, i) => (c ? "right" : boxed[i] ? "wrong" : "unboxed"));
};

/** group_advantages() in trainer/src/grpo_lab/algo/advantages.py, for one group. */
function advantages(rewards: number[], scale: "std" | "none"): number[] {
  if (rewards.every((r) => r === rewards[0])) return rewards.map(() => 0); // not 1e-17
  const mean = rewards.reduce((a, r) => a + r, 0) / rewards.length;
  const std = Math.sqrt(rewards.reduce((a, r) => a + (r - mean) ** 2, 0) / (rewards.length - 1));
  return rewards.map((r) => (r - mean) / (scale === "std" ? std + 1e-4 : 1));
}

// The nudge makes +0.875 and -0.875 round alike despite floating point.
const signed = (a: number) =>
  a === 0 ? "0" : `${a > 0 ? "+" : "−"}${(Math.abs(a) + 1e-9).toFixed(2)}`;

const HALF = 112; // px above and below the zero line
const UNIT = 36; // px per 1.0 of advantage; the largest possible in a group of 8 is 2.47

export function GroupSim() {
  const [kind, setKind] = useState<Kind>("one_right");
  const [marks, setMarks] = useState<Mark[]>(() => marksOf("one_right"));
  const [scale, setScale] = useState<"std" | "none">("std");

  const example = groups.examples[kind];
  const logged = marksOf(kind);
  const adv = advantages(marks.map((m) => MARKS[m].reward), scale);
  const edited = marks.some((m, i) => m !== logged[i]);
  const load = (k: Kind) => {
    setKind(k);
    setMarks(marksOf(k));
  };
  const flip = (i: number) =>
    setMarks((prev) => prev.map((m, j) => (j === i ? MARKS[m].next : m)));

  const summary = (Object.keys(MARKS) as Mark[])
    .filter((m) => marks.includes(m))
    .map((m) => ({ mark: m, n: marks.filter((x) => x === m).length, a: adv[marks.indexOf(m)] }));

  return (
    <div className="mt-7">
      <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-4 font-sans text-sm">
        <fieldset>
          <legend className="mb-1 text-(--ink-2)">Real groups from training</legend>
          <div className="flex flex-wrap gap-2">
            {KINDS.map((k) => (
              <button
                key={k.key}
                type="button"
                aria-pressed={k.key === kind}
                onClick={() => load(k.key)}
                className="min-h-10 rounded-md border border-(--rule) px-3 font-medium text-(--ink) hover:border-(--ink) aria-pressed:border-(--ink) aria-pressed:bg-(--ink) aria-pressed:text-(--paper)"
              >
                {k.label}
              </button>
            ))}
          </div>
        </fieldset>
        <fieldset>
          <legend className="mb-1 text-(--ink-2)">Recipe</legend>
          <div className="flex w-fit rounded-md border border-(--ink)">
            {(
              [
                ["std", "GRPO"],
                ["none", "Dr. GRPO"],
              ] as const
            ).map(([v, name]) => (
              <button
                key={v}
                type="button"
                aria-pressed={v === scale}
                onClick={() => setScale(v)}
                className="min-h-10 px-3 font-medium text-(--ink) first:rounded-l-[5px] last:rounded-r-[5px] aria-pressed:bg-(--ink) aria-pressed:text-(--paper)"
              >
                {name}
              </button>
            ))}
          </div>
        </fieldset>
      </div>

      <div className="mt-7 grid gap-x-14 gap-y-8 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <div>
          <p className="text-xl leading-normal">{example.q}</p>
          <p className="mt-3 text-lg text-(--ink-2)">
            Correct answer{" "}
            <strong className="font-mono font-medium text-(--ink)">{example.gold}</strong>
          </p>
          <div aria-live="polite" className="mt-5 border-t border-(--rule) pt-4">
            <p className="text-lg leading-normal">{verdict(marks, adv, scale)}</p>
            <ul className="mt-3 font-sans text-sm text-(--ink-2)">
              {summary.map((s) => (
                <li key={s.mark}>
                  {s.n} {MARKS[s.mark].label.toLowerCase()}, reward {MARKS[s.mark].reward}:{" "}
                  <span className={cn("font-mono", ink(s.a))}>{signed(s.a)}</span>
                  {s.n > 1 && s.a !== 0 && " each"}
                </li>
              ))}
            </ul>
          </div>
        </div>

        <div className="min-w-0 font-sans text-sm">
          <p className="text-(--ink-2)">How hard each answer is pushed (its advantage)</p>
          <ol className="mt-3 grid grid-cols-4 gap-x-2 gap-y-6 sm:grid-cols-8">
            {marks.map((m, i) => {
              const h = Math.abs(adv[i]) * UNIT;
              const up = adv[i] > 0;
              return (
                <li key={i} className="flex min-w-0 flex-col">
                  <div className="relative" style={{ height: 2 * HALF }}>
                    <div className="absolute inset-x-[-0.25rem] border-t border-(--ink)" style={{ top: HALF }} />
                    <div
                      aria-hidden
                      className={cn(
                        "absolute inset-x-[12%] transition-[height,top] duration-200 motion-reduce:transition-none",
                        up ? "bg-(--accent)" : "bg-(--broke)",
                      )}
                      style={{ height: h, top: up ? HALF - h : HALF }}
                    />
                    <span
                      className={cn("absolute inset-x-0 text-center font-mono", ink(adv[i]))}
                      style={adv[i] < 0 ? { top: HALF + h + 2 } : { bottom: HALF + h + 2 }}
                    >
                      {signed(adv[i])}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => flip(i)}
                    aria-label={`Answer ${i + 1}: ${MARKS[m].label}. Change to ${MARKS[MARKS[m].next].label}.`}
                    className={cn(
                      "min-h-11 rounded-md border font-medium",
                      m === "right" && "border-(--accent) bg-(--accent) text-(--paper)",
                      m === "wrong" && "border-(--broke-ink) text-(--broke-ink)",
                      m === "unboxed" && "border-dashed border-(--ink-2) text-(--ink-2)",
                    )}
                  >
                    {MARKS[m].label}
                  </button>
                  {/* The model's own answer, until its mark is changed and it no longer applies. */}
                  <span className="mt-1 text-center font-mono wrap-anywhere text-(--ink-2)">
                    {m === logged[i] ? (example.answers[i] ?? "None") : "–"}
                  </span>
                </li>
              );
            })}
          </ol>
          <p className="mt-4 text-(--ink-2)">
            Select an answer to change its mark.{" "}
            {edited ? (
              <button
                type="button"
                onClick={() => load(kind)}
                className="font-medium text-(--accent) underline underline-offset-4"
              >
                Reset to the real group
              </button>
            ) : (
              <>
                These eight answers are from step {example.step} of a GRPO run.{" "}
                <Link
                  href={`/rollouts?id=${example.run_id}&step=${example.step}&prompt=${example.prompt_id}`}
                >
                  Read them in full
                </Link>
              </>
            )}
          </p>
        </div>
      </div>
    </div>
  );
}

const ink = (a: number) =>
  a > 0 ? "text-(--accent)" : a < 0 ? "text-(--broke-ink)" : "text-(--ink-2)";

function verdict(marks: Mark[], adv: number[], scale: "std" | "none"): string {
  if (adv.every((a) => a === 0)) {
    return "All eight scored the same, so none is better than the rest. Nothing is pushed, and this group is wasted.";
  }
  if (!marks.includes("right")) {
    return scale === "std"
      ? "None of these is right, but the wrong answers with a box still get pushed up. GRPO divides by the group’s spread, so a 0.1 difference in reward pushes as hard as a whole mark."
      : "None of these is right. The box is worth only 0.1, and Dr. GRPO doesn’t divide by the spread, so the push stays tiny.";
  }
  return scale === "std"
    ? "Better than the group’s average goes up, worse goes down. GRPO divides by the group’s spread, so an answer that stands alone gets the hardest push."
    : "Better than the group’s average goes up, worse goes down. Dr. GRPO doesn’t divide by the spread, so an answer that stands alone gets a smaller push than in GRPO.";
}
