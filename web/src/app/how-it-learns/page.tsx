import type { Metadata } from "next";

import groups from "@/content/groups.json";
import { serif } from "@/lib/fonts";

import { GroupSim } from "./group-sim";
import { WastedGroups } from "./wasted-groups";

export const metadata: Metadata = {
  title: "How it learns · grpo-lab",
  description: "How GRPO turns eight answers to one question into a push up or down for each.",
};

const pct = (x: number) => `${Math.round(100 * x)}%`;
const count = (n: number) => n.toLocaleString("en-GB");

export default function HowItLearnsPage() {
  const { logged, wasted, right_rate: rate, by_right: byRight } = groups;
  const allWrong = byRight[0];
  const boxOnly = allWrong.groups - allWrong.wasted; // rewards differ, but no answer is right
  const unanimous = (allWrong.groups + byRight[byRight.length - 1].groups) / logged;
  const ifEqual = rate ** 8 + (1 - rate) ** 8;
  return (
    <div className={`journal home ${serif.variable} flex-1`}>
      <main className="mx-auto w-full max-w-6xl px-4 pt-8 pb-20 2xl:max-w-[88rem]">
        <h1 className="text-3xl leading-tight font-medium tracking-[-0.015em] text-balance sm:text-4xl">
          The model learns only when its own answers differ
        </h1>
        <p className="mt-3 max-w-[75ch] text-lg leading-normal text-(--ink-2)">
          GRPO asks the model the same question eight times, scores each answer, and compares them
          with each other. A right answer scores 1, and putting the answer in a box adds 0.1.
        </p>
        <GroupSim />

        <section className="mt-16 grid gap-x-16 gap-y-8 border-t border-(--ink) pt-7 md:mt-20 lg:grid-cols-2">
          <div>
            <h2 className="text-3xl leading-tight font-medium tracking-tight text-balance">
              {pct(wasted / logged)} of real groups taught it nothing
            </h2>
            <p className="mt-4 max-w-[62ch] text-lg leading-normal text-(--ink-2)">
              Most of the waste is questions the model already gets right every time. All-wrong
              groups are less wasted than they look: in {boxOnly} of {allWrong.groups}, some answers
              had a box and some didn&rsquo;t. That mostly teaches it to finish. In{" "}
              {groups.all_wrong_cut_off} of those {boxOnly}, every answer without a box had been cut
              off at the 512-token limit.
            </p>
          </div>
          <RightCounts rows={byRight} logged={logged} />
        </section>

        <section className="mt-16 grid gap-x-16 gap-y-8 border-t border-(--ink) pt-7 md:mt-20 lg:grid-cols-2">
          <div>
            <h2 className="text-3xl leading-tight font-medium tracking-tight text-balance">
              With the wrong prompt, most groups would have had no right answer
            </h2>
            <p className="mt-4 max-w-[62ch] text-lg leading-normal text-(--ink-2)">
              With GSM8K&rsquo;s own answer format, about 6% of the base model&rsquo;s sampled
              answers were right. At that rate about six groups in ten are all wrong, with no right
              answer to push towards. Switching to the boxed format Qwen expects fixed it before I
              rented a GPU.
            </p>
            <p className="mt-4 max-w-[62ch] text-lg leading-normal text-(--ink-2)">
              This sum treats every question as equally hard, so it is a low estimate. In training{" "}
              {pct(rate)} of answers were right, which should make {pct(ifEqual)} of groups all right or
              all wrong. The real figure was {pct(unanimous)}, because some questions are easy every
              time and some are hard every time.
            </p>
          </div>
          <WastedGroups />
        </section>
      </main>
    </div>
  );
}

/** Logged groups by how many of their eight answers were right, wasted ones picked out. */
function RightCounts({
  rows,
  logged,
}: {
  rows: { groups: number; wasted: number }[];
  logged: number;
}) {
  const max = Math.max(...rows.map((r) => r.groups));
  return (
    <figure className="font-sans text-sm text-(--ink-2)">
      <figcaption>
        {count(logged)} logged groups, by how many of the eight answers were right
        <span className="mt-1 flex flex-wrap gap-x-6 gap-y-1">
          <span className="flex items-center gap-2">
            <span aria-hidden className="size-3 bg-(--kept)" /> Rewards differ
          </span>
          <span className="flex items-center gap-2">
            <span aria-hidden className="size-3 bg-(--broke)" /> Wasted, all the same
          </span>
        </span>
      </figcaption>
      <ol className="mt-4 grid grid-cols-9 gap-1 sm:gap-2">
        {rows.map((r, k) => (
          <li key={k} className="text-center">
            <span className="sr-only">
              {k} right: {r.groups} groups, {r.wasted} wasted
            </span>
            <span aria-hidden className="flex h-56 flex-col justify-end">
              <span className="font-mono">{r.groups}</span>
              <span
                className="bg-(--kept)"
                style={{ height: `${(85 * (r.groups - r.wasted)) / max}%` }}
              />
              <span className="bg-(--broke)" style={{ height: `${(85 * r.wasted) / max}%` }} />
            </span>
            <span aria-hidden className="block border-t border-(--ink) pt-1 font-mono">
              {k}
            </span>
          </li>
        ))}
      </ol>
      <p aria-hidden className="mt-1 text-center">
        Right answers out of eight
      </p>
    </figure>
  );
}
