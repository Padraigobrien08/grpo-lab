/**
 * "What we did": the project's lab notebook, rendered at /journal, newest first.
 *
 * To add an entry, append to JOURNAL (oldest first here, so the file reads as a history).
 * House style, after nanogpt-pob.dev: the title states the finding, not the task; every figure
 * is measured (say where it came from in the body); the caveat says what went wrong or what the
 * number does not show. Keep paragraphs short. Inline `code` in backticks is rendered as code.
 */

export type JournalEntry = {
  id: string;
  date: string; // ISO date the work landed
  milestone: string; // e.g. "M3 · Evaluation"
  status?: "in-progress";
  title: string;
  body: string[];
  figures?: { value: string; label: string }[];
  caveat?: string;
  links?: { label: string; href: string }[];
};

const PR = (n: number) => ({
  label: `PR #${n}`,
  href: `https://github.com/Padraigobrien08/grpo-lab/pull/${n}`,
});

/** The strip under the page title: the project's current state in a few measured facts. */
export const STATUS = [
  "100 tests green",
  "Qwen2.5-0.5B on GSM8K",
  "+6.0 pts greedy over base",
  "M7, three seeds each: $8.82 of GPU",
];

export const JOURNAL: JournalEntry[] = [
  {
    id: "scaffold",
    date: "2026-11-22",
    milestone: "M0–M1 · Algorithm core",
    title: "A GRPO loop small enough to check by hand",
    body: [
      "We wrote the parts this project exists to show from scratch: group sampling, group-relative advantages, the clipped policy loss with its aggregation rules for GRPO, Dr. GRPO and DAPO, and the k3 KL estimator against a frozen reference. Transformers supplies the model and nothing else.",
      "The tests pin down what's easy to get subtly wrong: on-policy, the loss gradient equals the negative advantage exactly; summed micro-batch losses equal the full-batch loss; and the log-probs the loss scores come from the distribution `generate()` actually sampled, temperature included. On a toy task, a tiny random model goes from chance to emitting the target token almost every time.",
    ],
    figures: [
      { value: "0.06 → 0.8+", label: "toy-task reward, chance to learned, in 30 steps" },
    ],
    caveat:
      "Without LR warmup, Adam's first full-size step collapsed Qwen onto the format reward in one update, so the smoke config got warmup before anything real ran.",
  },
  {
    id: "prompt-starved",
    date: "2026-11-22",
    milestone: "M2 · Before the first GPU",
    title: "The prompt format was starving the gradient",
    body: [
      "Probing the base model before renting a GPU paid for itself. With GSM8K's own `#### <n>` answer format, Qwen2.5-0.5B-Instruct scored about 2% greedy. With Qwen's `\\boxed{}` math prompt it scored about 44%. GRPO learns only from groups whose samples disagree: at 6% sample accuracy, roughly 60% of groups of eight would be all-wrong, with zero advantage and no gradient.",
      "The same probe turned up a second silent failure: at a learning rate of 1e-6, AdamW updates to bf16 weights round to zero, so the model would have trained for hours without moving. Weights now stay fp32 with compute under bf16 autocast, and the config refuses bf16 weights outright.",
    ],
    figures: [
      { value: "~2% → ~44%", label: "base greedy accuracy, `####` prompt vs `\\boxed{}`" },
      { value: "~60%", label: "of groups that would carry no signal at 6% accuracy" },
    ],
    links: [PR(1)],
  },
  {
    id: "first-run",
    date: "2026-11-24",
    milestone: "M2 · First real run",
    title: "First GSM8K run on a rented GPU: 49.6% to 54.4%",
    body: [
      "300 steps on one A40 in about two hours: 16 prompts a step, eight samples each, KL to the reference at β = 0.04. Greedy accuracy on a fixed 500-problem test slice, scored every 25 steps, rose from 49.6% to 54.4%.",
      "Most of the work was the box, not the model. RunPod hosts with drivers older than CUDA 13 can't run the locked torch build, so setup now fails fast. Piped into `tee`, Python block-buffers stdout, and the log sat frozen for minutes at a time. The pod's own ID lives in a file that non-interactive shells skip, which meant the self-stop at the end ran with an empty ID until we sourced it explicitly.",
    ],
    figures: [{ value: "+4.8 pts", label: "one seed, 500-problem slice, step 0 to 300" }],
    caveat:
      "One seed on a 500-problem slice carries a standard error of about 2.2 points: a sign of life, and M3's job was to turn it into a result.",
    links: [PR(1), { label: "The run", href: "/run?id=gsm8k-grpo-20261124-122830-3d7458" }],
  },
  {
    id: "three-seeds",
    date: "2026-11-24",
    milestone: "M3 · Evaluation",
    title: "+6.0 points, and the gain shrinks as you sample more",
    body: [
      "Three seeds, each scored on all 1,319 GSM8K test problems at its final checkpoint, against the base model on the same problems. Greedy accuracy went from 47.6% to 53.6%. The base and trained intervals don't overlap, and each seed beats base on its own (paired McNemar p ≤ 1.1e-05).",
      "pass@k tells the more interesting story. The gain peaks at pass@1 (+15.3 points) and falls to +6.3 by pass@16, so most of what GRPO does here is make the model reliably produce answers it could already sample; it rarely teaches it to solve a problem it never could.",
    ],
    figures: [
      { value: "47.6% → 53.6%", label: "greedy, full test set, mean of 3 seeds" },
      { value: "+6.0", label: "points, 95% CI [+4.7, +7.3] across seeds" },
      { value: "+15.3 → +6.3", label: "gain at pass@1 vs pass@16" },
    ],
    caveat:
      "The in-training eval curve runs on test problems, and picking its best-looking step would inflate the result. So the headline always scores the final checkpoint.",
    links: [PR(2), { label: "Compare", href: "/compare" }],
  },
  {
    id: "dashboard",
    date: "2026-11-25",
    milestone: "M4 · Dashboard",
    title: "The run store is the only contract, so the dashboard needs no GPU",
    body: [
      "Trainer and dashboard never talk. The trainer writes SQLite metrics and Parquet rollouts, a read-only API serves them, and `export-static` snapshots every response to JSON for a static site that can read either source. That separation is why we could build and host the dashboard with the GPU switched off.",
      "Three views: Runs (final metrics and the config keys that differ), Run detail (curves, click through to the samples behind them) and the Rollout inspector (all eight samples of a prompt with their rewards and advantages, math rendered).",
    ],
    caveat:
      "GSM8K writes prices as `$3`, so a lone `$` can't mean math; the inspector renders `\\(…\\)`, `\\[…\\]` and `$$…$$` and leaves single dollars alone.",
    links: [PR(4), PR(5)],
  },
  {
    id: "mvp",
    date: "2026-11-26",
    milestone: "MVP · Close-out",
    title: "The dashboard went live, and one merge would have swapped it for its own API",
    body: [
      "Closing the MVP meant a clean-clone reproduction (locked install, tests, the toy run and a GSM8K smoke run, each recording its commit), the result figure, and deploying the dashboard: a prebuilt upload to Vercel, because the snapshot comes from a local run store that isn't in git.",
      "Linking the Vercel project quietly connected it to the GitHub repo, and its git build auto-detected the FastAPI app and deployed that, with no data, as the close-out PR's preview. Merging would have done the same to production. A root `vercel.json` now turns git deploys off.",
    ],
    caveat:
      "Checking that protected preview with `vercel curl` silently added a deployment-protection bypass secret to the project; we revoked it the same evening.",
    links: [PR(6), { label: "Live dashboard", href: "https://grpo-lab-seven.vercel.app" }],
  },
  {
    id: "token-traces",
    date: "2026-11-26",
    milestone: "Token traces",
    title: "Per-token traces without a single extra forward pass",
    body: [
      "Whenever it logs rollouts, the trainer now also keeps per-token log-prob, entropy, KL and ratio for the first two groups, copied from tensors the update already computes. In the inspector you can colour each completion by any of them, on one scale per group, and compare the eight siblings token by token.",
      "The check that matters: on the toy task, traced entropy and KL averaged over every token equal the step's logged metrics, which rules out an off-by-one or a bad truncation. On a real GSM8K run, joining the per-token strings back up reproduced every traced completion exactly.",
    ],
    figures: [
      { value: "0", label: "extra forward passes" },
      { value: "5–9 MB", label: "of trace JSON per 300-step run, measured on the four M7 runs" },
    ],
    caveat:
      "With one optimisation pass per batch the ratio is exactly 1, true of every run so far, so that view stays disabled until a run uses μ > 1. And the deployed runs predate traces entirely, so they have no heatmap.",
    links: [PR(7)],
  },
  {
    id: "compare-ux",
    date: "2026-11-26",
    milestone: "Dashboard · Compare and usability",
    title: "Seeds pooled, and each config named by what it changes",
    body: [
      "The Compare page groups runs by training config, pools their seeds into a mean line with a 95% t-band, and labels every group by its difference from the baseline, so an ablation reads as `algo.loss_aggregation=constant` rather than a run name.",
      "A usability pass followed. On a phone the rollout-step ticks were 12 px wide and 10 px apart, so they became a step picker; the step slider announced its index (“15”) instead of “Step 150 of 300”; and a bad link left you on a bare 404 with no way back.",
    ],
    caveat:
      "Grouping ignores logging settings. The new runs record `log.trace_groups`, which the M3 runs predate, and without that rule a logging flag would have shown up as an ablation.",
    links: [{ label: "Compare", href: "/compare" }],
  },
  {
    id: "m7",
    date: "2026-11-27",
    milestone: "M7 · RQ1 ablations",
    title: "Neither recipe moves accuracy at 0.5B, but DAPO-lite halves the entropy getting there",
    body: [
      "Which GRPO design choices matter at this scale? Dr. GRPO drops the per-group std scaling and uses a constant loss normaliser, while DAPO-lite switches to a token-level mean, clip-higher at 0.28 and no KL. We ran seeds 0 and 1 of each on four pods at once and scored every final checkpoint on all 1,319 test problems, against M3's three vanilla seeds as the baseline.",
      "Accuracy barely moved. Dr. GRPO scored 53.0% and 52.5% (+5.1 points over base), DAPO-lite 55.3% and 54.4% (+7.2), vanilla 53.6% (+6.0). Against vanilla, Dr. GRPO comes out −0.9 points (Welch 95% CI [−2.6, +0.9]) and DAPO-lite +1.2 ([−5.8, +8.2]); with two seeds each, neither gap is distinguishable from zero.",
      "The policies, though, ended up in different places. Over the last 20 training steps DAPO-lite's entropy averaged 0.100 against vanilla's 0.203, its answers ran 249 tokens instead of 291, and in 46% of its groups all eight samples agreed (31% for vanilla), so nearly half its batches taught it nothing. Dr. GRPO matched vanilla on all three and drifted half as far from the reference model (KL 0.006 against 0.012).",
    ],
    figures: [
      { value: "−0.9 / +1.2", label: "points vs vanilla, Dr. GRPO / DAPO-lite; both CIs cross zero" },
      { value: "0.100 vs 0.203", label: "policy entropy, DAPO-lite vs vanilla, last 20 steps" },
      { value: "$5.87", label: "of GPU for all four runs, read off the RunPod balance" },
    ],
    caveat:
      "Two seeds per variant is thin, and the Welch intervals round their degrees of freedom down, so they err wide. DAPO-lite collapsing its entropy without losing accuracy held for 300 steps; it may not hold for longer runs, and with 46% of groups carrying no signal, DAPO's dynamic sampling (which drops those groups and resamples) is exactly the piece this run left out. A third seed of each, and that sampler, come next.",
    links: [
      { label: "Compare", href: "/compare" },
      { label: "PR #8", href: "https://github.com/Padraigobrien08/grpo-lab/pull/8" },
    ],
  },
  {
    id: "m7-seed-2",
    date: "2026-12-11",
    milestone: "M7 · RQ1 ablations",
    title: "A third seed narrowed the intervals and still separated nothing",
    body: [
      "We trained seed 2 of Dr. GRPO and DAPO-lite with the same configs, so every recipe now has three seeds. Dr. GRPO averages 52.8% (+5.2 points over base) and DAPO-lite 54.4% (+6.7), against vanilla's 53.6% (+6.0).",
      "Against vanilla, DAPO-lite's Welch 95% interval shrank from [−5.8, +8.2] to [−1.2, +2.7], and Dr. GRPO's from [−2.6, +0.9] to [−1.9, +0.3]. Both still include zero. The difference in behaviour held: DAPO-lite's entropy over the last 20 steps is 0.096 against 0.203, and all eight samples agree in 46% of its groups against 31%.",
    ],
    figures: [
      { value: "−0.8 / +0.8", label: "points vs vanilla, Dr. GRPO / DAPO-lite; both CIs include zero" },
      { value: "46% vs 31%", label: "groups with no signal, DAPO-lite vs vanilla, last 20 steps" },
      { value: "$8.82", label: "of GPU for all six M7 runs" },
    ],
    caveat:
      "The seed-2 pods stopped themselves with their results on pod volumes, and when their hosts' GPUs were rented out we couldn't reach the results for hours. Runs now write to a network volume that any pod in the data center can mount.",
    links: [{ label: "Compare", href: "/compare" }, PR(9)],
  },
  {
    id: "problem-map",
    date: "2026-12-22",
    milestone: "Dashboard",
    title: "Six points is what's left after 177 problems fixed and 98 broken",
    body: [
      "The headline gain is a net figure. Averaged over the three vanilla seeds, GRPO gets 177 test problems right that the base model got wrong, and loses 98 that it had right. The site now opens on that split, and the problem map shows all 1,319 with every run's answer.",
      "All nine trained runs, across the three recipes, fix the same 25 problems. The base model had already solved each of those at least once in 16 samples, which fits what pass@k showed: training mostly makes answers it could already find more likely.",
      "We also checked whether the gain is only better formatting. Accepting the last number written, boxed or not, still leaves +5.2 points of the 6.0.",
    ],
    figures: [
      { value: "177 / 98", label: "problems fixed / broken per vanilla seed, mean of three" },
      { value: "25 / 7", label: "problems fixed / broken by all nine trained runs" },
      { value: "+5.2 pts", label: "gain when an unboxed final number also counts" },
    ],
    caveat:
      "Each square is one greedy answer, so some flips are luck. The base model got three of the seven problems that every run broke in none of its 16 samples, so its greedy success there says little about what it could do.",
    links: [{ label: "Problem map", href: "/problems" }],
  },
  {
    id: "before-and-after",
    date: "2026-12-22",
    milestone: "Dashboard",
    title: "Most of the problems GRPO broke were bad luck",
    body: [
      "A problem counts as broken when the base model's one greedy answer was right and the trained model's was wrong. We went back to the 16 sampled answers for those same problems. After training they were better, not worse: 40% right, up from 26%.",
      "Choosing problems this way favours the base model, because each one is a case where it succeeded and the trained model failed. The trained model still came out ahead. The sampled score fell on only about 13 of the 98 broken problems per seed.",
      "The new answers page shows five problems in full, before and after, including one training may have made worse and one neither model ever solved.",
    ],
    figures: [
      { value: "26% → 40%", label: "sampled answers right on the broken problems, mean of three seeds" },
      { value: "13 of 98", label: "broken problems whose sampled score fell" },
      { value: "9 of 177", label: "fixes that only corrected the format" },
    ],
    caveat:
      "Sixteen samples is a rough estimate for any one problem, so only the averages carry weight. The five examples were picked by hand.",
    links: [{ label: "Before and after", href: "/answers" }],
  },
  {
    id: "format-only-groups",
    date: "2026-12-22",
    milestone: "Dashboard",
    title: "In half the all-wrong groups, GRPO could only learn to finish its answer",
    body: [
      "The reward is 1 for a right answer plus 0.1 for boxing it. Across 1,488 logged groups from the three vanilla seeds, 215 had no right answer. In 116 of those, some samples had a box and some didn't, so the box was the only thing separating them. In 99 of the 116, every sample without a box had been cut off at the 512-token limit, so the lesson was mostly to finish in time.",
      "Vanilla GRPO divides by the group's spread, which cancels the size of the reward. One unboxed answer among seven wrong ones is pushed down by 2.47, as hard as one wrong answer among seven right ones, and the seven wrong answers go up. Dr. GRPO skips the division, so the same group moves by less than 0.1.",
      "The logs also correct our estimate of wasted groups. If every question were equally hard, 56% right would make 1% of groups all right or all wrong. The real figure was 35%.",
    ],
    figures: [
      { value: "116 of 215", label: "all-wrong groups where only the box differed" },
      { value: "27%", label: "logged groups with eight identical rewards" },
      { value: "1% → 35%", label: "all-right or all-wrong groups, equal-difficulty estimate vs logged" },
    ],
    caveat:
      "Rollouts are logged every ten steps, so this is a sample of training. We haven't tested whether these pushes change accuracy; that would need a run with the format reward off.",
    links: [{ label: "How it learns", href: "/how-it-learns" }],
  },
  {
    id: "no-format-seed-0",
    date: "2026-12-24",
    milestone: "M7 · RQ1 ablations",
    title: "Dropping the format reward made no visible difference",
    body: [
      "Half the all-wrong groups could only teach the model to finish its answer, because the 0.1 for boxing was all that separated the samples. So we ran vanilla GRPO again, seed 0, with that reward off. It scored 53.7% greedy on all 1,319 test problems, against 53.1%, 54.1% and 53.6% for the vanilla seeds, and 46.6% at pass@1 against 46.9%, 47.5% and 46.8%.",
      "The model learned to box anyway: 97.0% of its greedy answers have a valid box, up from 94.1% for the base model. The verifier only counts a boxed answer as correct, so boxing still pays whenever the maths is right. What this run took away is the reward for boxing a wrong answer.",
      "It did cost signal early on. All eight rewards matched in 32% of groups over the pilot's 20 steps, against 13% for the same steps of vanilla seed 0. By the last 20 steps of the full run the gap was small: 37%, against 27% to 35% for the vanilla seeds.",
    ],
    figures: [
      { value: "+0.6 pts", label: "greedy vs vanilla seed 0, paired; 95% CI −1.6 to +2.9" },
      { value: "46.6%", label: "pass@1, against a vanilla mean of 47.1%" },
      { value: "$2.64", label: "of GPU for the pilot and the run, read off the RunPod balance" },
    ],
    caveat:
      "One seed. pass@1 came in just below all three vanilla seeds, so a small cost isn't ruled out. The run also finished while the laptop meant to collect it was asleep with its lid shut; the results waited on the network volume, and we restarted the pod the next morning to fetch them.",
    links: [{ label: "The run", href: "/run?id=m7-no-format-s0-20261223-224720-ba9da1" }],
  },
];
