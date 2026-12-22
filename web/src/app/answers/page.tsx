import type { Metadata } from "next";
import Link from "next/link";
import { Suspense, type ReactNode } from "react";

import { CompletionText } from "@/components/completion-text";
import answers from "@/content/answers.json";
import results from "@/content/results.json";
import { serif } from "@/lib/fonts";
import { cn } from "@/lib/utils";

import { BeforeAfter } from "../home-figures";
import { ExampleTabs } from "./example-tabs";

export const metadata: Metadata = {
  title: "Answers · grpo-lab",
  description: "The same maths problems answered before and after GRPO, in full.",
};

type Example = (typeof answers.examples)[number];
type Answer = Example["base"];

const pct = (x: number) => `${Math.round(100 * x)}%`;
const rates = answers.solve_rates;

/** What to notice in each example, by test index. Which passage to mark is in site_results.py. */
const NOTES: Record<number, { label: string; title: string; why: (e: Example) => ReactNode }> = {
  1305: {
    label: "Fixed the arithmetic",
    title: "One long sum became two short ones",
    why: (e) => (
      <>
        The base model set the problem up correctly, then slipped doing two subtractions at once.
        After training it writes them as separate steps. It could already get this right in{" "}
        {e.base.solved} of {answers.samples} tries; now it does in {e.trained.solved}.
      </>
    ),
  },
  72: {
    label: "Fixed the format",
    title: "The maths was already right",
    why: () => (
      <>
        The base model lost the mark for not putting its answer in a box, which is where the grader
        looks. Only about {Math.round(answers.format_fixes)} of the {Math.round(results.mean_fixed)}{" "}
        fixes per seed are this kind, so format explains little of the gain.
      </>
    ),
  },
  943: {
    label: "Broke a lucky answer",
    title: "It read “sells them for 40” as $40 each",
    why: () => (
      <>
        All nine trained runs get this one wrong. But the base model also failed it in all{" "}
        {answers.samples} sampled tries, so its one right answer here looks like luck, not a skill
        that training removed.
      </>
    ),
  },
  522: {
    label: "Maybe got worse",
    title: "Same method, wrong sum",
    why: (e) => (
      <>
        The working matches the base model&rsquo;s until the final addition. Its sampled score fell
        too, from {e.base.solved} to {e.trained.solved} right out of {answers.samples}, the joint
        biggest drop among the {results.shown.broke} problems this run broke. Even so, the worst of{" "}
        {results.shown.broke} could fall that far by chance.
      </>
    ),
  },
  159: {
    label: "Never learned it",
    title: "Both add the tadpoles that hid",
    why: () => (
      <>
        The last two tadpoles go out of sight, so they should be subtracted. GRPO can only
        reinforce a right answer once it samples one. On {answers.never_solved} of the{" "}
        {results.num_problems.toLocaleString("en-GB")} test problems, neither model found one in{" "}
        {answers.samples} tries.
      </>
    ),
  },
};

// /answers?example=<test index>, optional.
export default function AnswersPage() {
  const examples = answers.examples.map((e) => ({
    id: String(e.problem),
    label: NOTES[e.problem].label,
    panel: <ExamplePanel key={e.problem} example={e} />,
  }));
  return (
    <div className={`journal home ${serif.variable} flex-1`}>
      <main className="mx-auto w-full max-w-6xl px-4 pt-8 pb-20 2xl:max-w-[88rem]">
        <h1 className="text-3xl leading-tight font-medium tracking-[-0.015em] text-balance sm:text-4xl">
          Same question, before and after training
        </h1>
        <p className="mt-3 max-w-[75ch] text-lg leading-normal text-(--ink-2)">
          Five problems I picked to show different things that happened, good and bad. The answers
          are complete and unedited, from the base model and from GRPO seed {answers.seed}. The
          passage that decided each one is highlighted.
        </p>
        {/* The fallback is what the static HTML contains: the first example, readable without JS. */}
        <Suspense fallback={examples[0].panel}>
          <ExampleTabs examples={examples} />
        </Suspense>

        <section className="mt-16 grid gap-x-16 gap-y-8 border-t border-(--ink) pt-7 md:mt-20 lg:grid-cols-2">
          <div>
            <h2 className="text-3xl leading-tight font-medium tracking-tight text-balance">
              Most broken problems were bad luck, not lost skill
            </h2>
            <p className="mt-4 max-w-[62ch] text-lg leading-normal text-(--ink-2)">
              &ldquo;Broken&rdquo; means the base model&rsquo;s single greedy answer was right and
              the trained model&rsquo;s was wrong. Sample {answers.samples} answers to those same
              problems and the trained model is right more often: {pct(rates.broke.trained)} of the
              time, up from {pct(rates.broke.base)}. The rate fell on only about{" "}
              {Math.round(rates.broke.fell)} of the {Math.round(results.mean_broke)} per seed.
            </p>
            <p className="mt-4 max-w-[62ch] text-lg leading-normal text-(--ink-2)">
              These problems were chosen because the base model got them right once and the trained
              model didn&rsquo;t, which should make training look worse here. It improved anyway.
            </p>
            <p className="mt-4 text-lg">
              <Link href="/problems">See all {results.num_problems.toLocaleString("en-GB")} problems</Link>
            </p>
          </div>
          <div className="font-sans text-sm text-(--ink-2)">
            <BeforeAfter
              title={`Share of ${answers.samples} sampled answers that are right, by how the greedy answer moved`}
              seeds={results.gain.n}
              cols="grid-cols-[6.5rem_minmax(0,1fr)_3.5rem]"
              rows={[
                { label: "Right both times", ...rates.kept },
                { label: "Fixed", ...rates.fixed },
                { label: "Broken", ...rates.broke },
                { label: "Still wrong", ...rates.wrong },
              ]}
            />
          </div>
        </section>
      </main>
    </div>
  );
}

function ExamplePanel({ example }: { example: Example }) {
  const { title, why } = NOTES[example.problem];
  return (
    <article className="mt-7">
      <div className="grid gap-x-14 gap-y-5 lg:grid-cols-2">
        <div>
          <p className="text-xl leading-normal">{example.q}</p>
          <p className="mt-3 text-lg text-(--ink-2)">
            Correct answer{" "}
            <strong className="font-mono font-medium text-(--ink)">{example.gold}</strong>
          </p>
        </div>
        <div>
          <h2 className="text-2xl leading-tight font-medium tracking-tight">{title}</h2>
          <p className="mt-2 text-lg leading-normal text-(--ink-2)">{why(example)}</p>
          <p className="mt-2 text-lg">
            <Link href={`/problems?problem=${example.problem}`}>What the other runs answered</Link>
          </p>
        </div>
      </div>
      <div className="mt-7 grid gap-x-14 gap-y-10 lg:grid-cols-2">
        <AnswerColumn name="Base model" answer={example.base} />
        <AnswerColumn name="After GRPO" answer={example.trained} />
      </div>
    </article>
  );
}

function AnswerColumn({ name, answer }: { name: string; answer: Answer }) {
  return (
    <section className="min-w-0 border-t border-(--ink) pt-3">
      <div className="flex flex-wrap items-baseline gap-x-4 font-sans text-sm text-(--ink-2)">
        <h3 className="text-base font-semibold text-(--ink)">{name}</h3>
        <span
          className={cn("font-medium", answer.correct ? "text-(--accent)" : "text-(--broke-ink)")}
        >
          {answer.correct ? "Marked right" : "Marked wrong"}
        </span>
        <span className="ml-auto">
          Right in <strong className="font-mono font-medium text-(--ink)">{answer.solved}</strong> of{" "}
          {answers.samples} sampled tries
        </span>
      </div>
      <div className="mt-4 text-[1.0625rem] leading-relaxed wrap-anywhere whitespace-pre-wrap">
        <CompletionText
          text={answer.text}
          mark={answer.mark}
          markClass={
            answer.correct
              ? "bg-[color-mix(in_oklab,var(--accent)_24%,transparent)]"
              : "bg-[color-mix(in_oklab,var(--broke)_30%,transparent)]"
          }
        />
      </div>
    </section>
  );
}
