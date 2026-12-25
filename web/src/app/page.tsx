import Link from "next/link";

import results from "@/content/results.json";
import { serif } from "@/lib/fonts";
import { REPO_URL } from "@/lib/site";
import { EntropyChart, PassAtK, ProblemGrid } from "./home-figures";

const pct = (v: number) => `${(100 * v).toFixed(1)}%`;
const pts = (v: number) => (100 * v).toFixed(1);

function Finding({
  title,
  children,
  figure,
}: {
  title: string;
  children: React.ReactNode;
  figure: React.ReactNode;
}) {
  return (
    <section className="mt-16 grid gap-x-16 gap-y-8 border-t border-(--ink) pt-7 md:mt-20 md:grid-cols-[2fr_3fr]">
      <div>
        <h2 className="text-3xl leading-tight font-medium tracking-tight text-balance">{title}</h2>
        <div className="mt-4 text-lg leading-normal text-(--ink-2)">{children}</div>
      </div>
      <div className="min-w-0 font-sans text-sm text-(--ink-2)">{figure}</div>
    </section>
  );
}

export default function Home() {
  const { gain, dead_groups: dead } = results;
  return (
    <div className={`journal home ${serif.variable} flex-1`}>
      <main className="mx-auto w-full max-w-6xl 2xl:max-w-[88rem] px-4 pt-10 pb-20 lg:pt-12">
        {/* Side by side from lg, so the result and its evidence share the first screen. */}
        <div className="grid gap-x-16 gap-y-10 lg:grid-cols-2">
          <div>
            <h1 className="text-4xl leading-[1.08] font-medium tracking-[-0.02em] text-balance sm:text-5xl lg:text-[2.75rem] 2xl:text-6xl">
              Training fixed {Math.round(results.mean_fixed)} maths problems and broke{" "}
              {Math.round(results.mean_broke)}, a net gain of {Math.round(100 * gain.mean)} points
            </h1>
            <p className="mt-6 max-w-[62ch] text-lg leading-normal text-(--ink-2) 2xl:text-xl">
              What does GRPO, the reinforcement learning method from DeepSeekMath, change in a small
              language model? This project implements it from scratch in PyTorch and trains
              Qwen2.5-0.5B on GSM8K. Accuracy went from {pct(results.base)} to{" "}
              {pct(results.trained)} on average over {gain.n} seeds (95% CI on the gain:{" "}
              {pts(gain.low)} to {pts(gain.high)} points).
            </p>
            <p className="mt-4 max-w-[62ch] text-base text-(--ink-2)">
              A project by Padraig O&rsquo;Brien, built with Claude Code, which co-wrote the code
              and this site.
            </p>
            <p className="mt-6 flex flex-wrap gap-x-8 gap-y-2 text-lg 2xl:text-xl">
              <Link href="/runs">Open the runs</Link>
              <Link href="/journal">Read how it went</Link>
              <a href={REPO_URL}>Code on GitHub</a>
            </p>
          </div>
          <ProblemGrid {...results.shown} total={results.num_problems} />
        </div>

        <Finding
          title="It mostly learned to pick answers it could already find"
          figure={<PassAtK rows={results.pass_at_k} seeds={gain.n} />}
        >
          <p>
            Sample one answer and the gain is {pts(passGain(1))} points. Sample sixteen and it is{" "}
            {pts(passGain(16))}, because the base model already finds a right answer somewhere in
            sixteen tries on {pct(results.pass_at_k.find((r) => r.k === 16)!.base)} of problems.
          </p>
          <p className="mt-4">
            <Link href="/answers">Read answers from before and after</Link>
          </p>
        </Finding>

        <Finding
          title="Two newer recipes scored the same and behaved differently"
          figure={<EntropyChart curves={results.entropy} steps={results.steps} />}
        >
          <p>
            Dr. GRPO and DAPO-lite both land within seed noise of the original. But DAPO-lite halves
            the policy&rsquo;s entropy, and by the end all eight samples agree in{" "}
            {Math.round(100 * dead.dapo_lite)}% of its groups, against{" "}
            {Math.round(100 * dead.grpo)}% for GRPO. Those groups teach it nothing: GRPO learns only
            from differences within a group.
          </p>
          <p className="mt-4">
            <Link href="/how-it-learns">See how a group teaches it</Link>
          </p>
          <p className="mt-2">
            <Link href="/compare">Compare the training curves</Link>
          </p>
        </Finding>

        <section className="mt-16 border-t border-(--ink) pt-7 md:mt-20">
          <h2 className="text-3xl leading-tight font-medium tracking-tight">Reasons to doubt it</h2>
          <dl className="mt-6 grid gap-x-12 gap-y-7 text-lg leading-normal md:grid-cols-3">
            <div>
              <dt className="font-semibold">Did it just learn to box its answers?</dt>
              <dd className="mt-1 text-(--ink-2)">
                Mostly no. Accept the last number written, boxed or not, and the gain is still{" "}
                {pts(results.lenient_gain)} points.
              </dd>
            </div>
            <div>
              <dt className="font-semibold">Is the implementation right?</dt>
              <dd className="mt-1 text-(--ink-2)">
                Given the same answers, it makes the same updates as TRL&rsquo;s trainer. A full run
                with TRL scored 52.3%, inside the range we set beforehand but below all three of our
                seeds.
              </dd>
            </div>
            <div>
              <dt className="font-semibold">Are three seeds enough?</dt>
              <dd className="mt-1 text-(--ink-2)">
                To show GRPO beats the base model, yes. To separate the three recipes from each
                other, no.
              </dd>
            </div>
          </dl>
        </section>
      </main>
    </div>
  );
}

function passGain(k: number): number {
  const row = results.pass_at_k.find((r) => r.k === k)!;
  return row.trained - row.base;
}
