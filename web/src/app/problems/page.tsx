import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";

import { LoadingBlock } from "@/components/states";
import { serif } from "@/lib/fonts";

import { ProblemMap } from "./problem-map";

export const metadata: Metadata = {
  title: "Problems · grpo-lab",
  description: "Every GSM8K test problem: what training fixed, what it broke, and each run's answer.",
};

// /problems?run=<recipe>-<seed>&problem=<test index>&order=test, all optional.
export default function ProblemsPage() {
  return (
    <div className={`journal home ${serif.variable} flex-1`}>
      <main className="mx-auto w-full max-w-6xl px-4 pt-8 pb-20 2xl:max-w-[88rem]">
        <h1 className="text-3xl leading-tight font-medium tracking-[-0.015em] text-balance sm:text-4xl">
          Every run fixes some problems and breaks others
        </h1>
        <p className="mt-3 max-w-[75ch] text-lg leading-normal text-(--ink-2)">
          All 1,319 GSM8K test problems, the base model against one trained run. Select a square to
          read the problem and see what all ten models answered, or{" "}
          <Link href="/answers">read five answers in full</Link>.
        </p>
        <Suspense fallback={<div className="mt-8"><LoadingBlock rows={8} /></div>}>
          <ProblemMap />
        </Suspense>
      </main>
    </div>
  );
}
