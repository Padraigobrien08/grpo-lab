import { REPO_URL, SITE_URL } from "@/lib/site";

/**
 * The project's lab notebook, rendered at /journal, newest first.
 *
 * To add an entry, append to JOURNAL (oldest first here, so the file reads as a history).
 * The title says what was found. Say where each number came from. Use `figures` only when the
 * entry reports a result a reader would look up, and never to repeat the paragraph below them. Use
 * `caveat` only for a limit on the result; things that went wrong are part of the story, so they go
 * in the body. Inline `code` in backticks is rendered as code.
 */

export type JournalEntry = {
  id: string;
  date: string; // ISO date the work landed
  topic: string; // in plain words, e.g. "Evaluation"
  status?: "in-progress";
  title: string;
  body: string[];
  figures?: { value: string; label: string }[];
  caveat?: string;
  links?: { label: string; href: string }[];
};

const PR = (n: number) => ({ label: `PR #${n}`, href: `${REPO_URL}/pull/${n}` });

export const JOURNAL: JournalEntry[] = [
  {
    id: "scaffold",
    date: "2026-11-22",
    topic: "Algorithm",
    title: "A GRPO loop small enough to check by hand",
    body: [
      "We wrote the training algorithm from scratch: sampling groups of answers, scoring each against its group, the clipped policy loss with the averaging rules used by GRPO, Dr. GRPO and DAPO, and the k3 estimate of KL divergence from a frozen copy of the starting model. The model and tokenizer come from the Transformers library.",
      "The tests check the parts that are easy to get wrong without noticing. When the policy hasn't moved yet, the gradient of the loss equals the negative advantage. Losses from micro-batches add up to the full-batch loss. The log-probs in the loss come from the distribution `generate()` sampled from, temperature included.",
      "On a toy task, a tiny random model goes from a reward of 0.06, which is chance, to above 0.8 in 30 steps. Qwen was less forgiving: without learning-rate warmup, Adam's first full-size step collapsed it onto the format reward in one update, so we added warmup before any real run.",
    ],
  },
  {
    id: "prompt-starved",
    date: "2026-11-22",
    topic: "Before the first GPU run",
    title: "With the wrong prompt, most groups would have taught the model nothing",
    body: [
      "Before renting a GPU we tested the base model on its own. With GSM8K's `#### <n>` answer format, Qwen2.5-0.5B-Instruct got about 2% right with greedy decoding. With Qwen's `\\boxed{}` maths prompt it got about 44%.",
      "That matters because GRPO learns only from groups whose answers differ in reward. With the first prompt about 6% of sampled answers were right, so roughly 60% of groups of eight would have been all wrong, with zero advantage and no gradient. We switched to `\\boxed{}`.",
      "The same test found a numerical problem. At a learning rate of 1e-6, AdamW's updates to bf16 weights round to zero, so the model would have trained for hours without changing. The weights now stay in fp32, with bf16 used only for compute, and the config rejects bf16 weights.",
    ],
    links: [PR(1)],
  },
  {
    id: "first-run",
    date: "2026-11-24",
    topic: "First GPU run",
    title: "First GSM8K run on a rented GPU: 49.6% to 54.4%",
    body: [
      "300 steps took about two hours on one A40, with 16 prompts a step, eight samples each, and a KL penalty of β = 0.04. We scored greedy accuracy every 25 steps on a fixed 500-problem slice of the test set, and it rose from 49.6% to 54.4%.",
      "Most of the time went on the rented machine. RunPod hosts with drivers older than CUDA 13 can't run the locked torch build, so setup now checks and stops early. Python buffers its output when piped into `tee`, so the log looked frozen for minutes at a time. And the pod's own ID is in a file that non-interactive shells skip, so the command meant to stop the pod ran with an empty ID until we loaded that file first.",
    ],
    caveat:
      "This is one seed on 500 problems, with a standard error of about 2.2 points. It wasn't enough to claim an improvement.",
    links: [PR(1), { label: "The run", href: "/run?id=gsm8k-grpo-20261124-122830-3d7458" }],
  },
  {
    id: "three-seeds",
    date: "2026-11-24",
    topic: "Evaluation",
    title: "+6.0 points over three seeds, and less when you sample more answers",
    body: [
      "We trained three seeds and scored each one's final checkpoint on all 1,319 GSM8K test problems, against the base model on the same problems. The base and trained confidence intervals don't overlap, and each seed beats the base model on its own (paired McNemar p ≤ 1.1e-05).",
      "The gain depends on how many answers you sample. With one it is 15.3 points. With sixteen, counting a problem as solved if any answer is right, it is 6.3. So most of what GRPO does here is make the model more likely to give answers it could already produce.",
      "The accuracy curve logged during training uses test problems, so picking its best step would inflate the result. We always score the final checkpoint.",
    ],
    figures: [
      { value: "47.6% → 53.6%", label: "greedy accuracy, full test set, mean of 3 seeds" },
      { value: "+6.0", label: "points, 95% CI [+4.7, +7.3] across seeds" },
      { value: "+15.3 → +6.3", label: "gain with 1 sampled answer and with 16" },
    ],
    links: [PR(2), { label: "Compare", href: "/compare" }],
  },
  {
    id: "dashboard",
    date: "2026-11-25",
    topic: "Dashboard",
    title: "A dashboard that works with the GPU switched off",
    body: [
      "The trainer and the dashboard never talk to each other. The trainer writes metrics to SQLite and sampled answers to Parquet, and a read-only API serves them. `export-static` saves every API response as JSON, so the site can run from the live API or from those files.",
      "There are three views: a table of runs, a page of training curves for each run, and a rollout inspector that shows all eight answers to a question with their rewards and advantages.",
      "GSM8K writes prices as `$3`, so a single `$` can't mark the start of a formula. The inspector renders `\\(…\\)`, `\\[…\\]` and `$$…$$` and leaves single dollar signs alone.",
    ],
    links: [PR(4), PR(5)],
  },
  {
    id: "mvp",
    date: "2026-11-26",
    topic: "Dashboard",
    title: "The dashboard went live, and one merge would have replaced it with an empty API",
    body: [
      "We reproduced the project from a clean clone: locked install, tests, the toy run and a short GSM8K run. Then we made the result figure and deployed the dashboard. The deployment is a prebuilt upload to Vercel, because the data comes from a local run store that isn't in git.",
      "Linking the Vercel project also connected it to the GitHub repo, which we hadn't expected. Its git build detected the FastAPI app and deployed that, with no data, as the pull request's preview. Merging would have done the same to the live site. A `vercel.json` in the repo root now turns git deploys off.",
      "Checking that protected preview with `vercel curl` also added a secret to the project that bypasses deployment protection. We revoked it the same evening.",
    ],
    links: [PR(6), { label: "Live site", href: SITE_URL }],
  },
  {
    id: "token-traces",
    date: "2026-11-26",
    topic: "Dashboard",
    title: "Per-token traces with no extra forward passes",
    body: [
      "When the trainer logs answers, it now also keeps the log-prob, entropy, KL and probability ratio of every token in the first two groups. It copies them from tensors the update already computes. In the inspector you can colour an answer by any of them and compare the eight answers token by token.",
      "To check for off-by-one errors, we averaged the traced entropy and KL over every token on the toy task, and they equal the metrics logged for that step. On a real GSM8K run, joining the tokens back together reproduced every traced answer.",
      "Across the six Dr. GRPO and DAPO-lite runs, the traces add 4–7 MB of JSON per 300-step run.",
    ],
    caveat:
      "Every run so far makes one optimisation pass per batch, so the ratio is always 1 and that view stays disabled. The first three GRPO seeds were trained before traces existed, so they have none.",
    links: [PR(7)],
  },
  {
    id: "compare-ux",
    date: "2026-11-26",
    topic: "Dashboard",
    title: "Runs grouped by what their config changes",
    body: [
      "The Compare page groups runs by training config, averages their seeds into one line with a 95% band, and labels each group by how it differs from the baseline, for example `algo.loss_aggregation=constant`. Logging settings are ignored: the new runs record `log.trace_groups` and the first three seeds don't, which would otherwise have looked like a different experiment.",
      "We also fixed some usability problems. On a phone the step markers were 12 px wide and 10 px apart, so they became a step picker. The step slider announced its index (“15”) instead of “Step 150 of 300”. A bad link led to a bare 404 page with no way back.",
    ],
    links: [{ label: "Compare", href: "/compare" }],
  },
  {
    id: "m7",
    date: "2026-11-27",
    topic: "Comparing recipes",
    title: "Neither newer recipe changes accuracy, but DAPO-lite halves the entropy",
    body: [
      "Which of GRPO's design choices matter for a model this small? Dr. GRPO stops dividing by the group's standard deviation and by answer length. DAPO-lite averages the loss over tokens, raises the upper clipping limit to 0.28 and drops the KL penalty. We ran seeds 0 and 1 of each on four pods at once, for $5.87 of GPU, and scored them on all 1,319 test problems.",
      "Dr. GRPO scored 53.0% and 52.5%, and DAPO-lite 55.3% and 54.4%, against a mean of 53.6% for the original recipe, which we call vanilla. Compared with vanilla, Dr. GRPO is 0.9 points lower (Welch 95% CI [−2.6, +0.9]) and DAPO-lite 1.2 higher ([−5.8, +8.2]). Two seeds each can't tell either gap from zero.",
      "The training behaviour did differ. Over the last 20 steps DAPO-lite's entropy averaged 0.100 against 0.203 for vanilla, and its answers averaged 249 tokens against 291. In 46% of its groups all eight answers got the same reward, against 31% for vanilla, and those groups teach it nothing. Dr. GRPO was close to vanilla on all three, and moved half as far from the starting model (KL 0.006 against 0.012).",
    ],
    caveat:
      "Two seeds per recipe is few. DAPO-lite kept its accuracy while its entropy fell for 300 steps, and may not in a longer run. It also leaves out DAPO's dynamic sampling, which replaces groups that carry no signal.",
    links: [{ label: "Compare", href: "/compare" }, PR(8)],
  },
  {
    id: "m7-seed-2",
    date: "2026-12-11",
    topic: "Comparing recipes",
    title: "A third seed narrowed the intervals and still separated nothing",
    body: [
      "We trained seed 2 of Dr. GRPO and DAPO-lite with the same configs, so every recipe now has three. Dr. GRPO averages 52.8% (+5.2 points over the base model) and DAPO-lite 54.4% (+6.7), against 53.6% (+6.0) for vanilla.",
      "DAPO-lite's interval against vanilla shrank from [−5.8, +8.2] to [−1.2, +2.7], and Dr. GRPO's from [−2.6, +0.9] to [−1.9, +0.3]. Both still include zero. The difference in behaviour held: DAPO-lite's entropy over the last 20 steps is 0.096 against 0.203.",
      "The seed 2 pods stopped themselves with their results on disks tied to one machine. When other customers rented those machines' GPUs, we couldn't reach the results for hours. Runs now write to a network volume that any pod in the data center can mount.",
    ],
    figures: [
      { value: "−0.8 / +0.8", label: "points vs vanilla, Dr. GRPO / DAPO-lite; both CIs include zero" },
      { value: "46% vs 31%", label: "groups with no signal, DAPO-lite vs vanilla, last 20 steps" },
      { value: "$8.82", label: "of GPU for all six runs" },
    ],
    links: [{ label: "Compare", href: "/compare" }, PR(9)],
  },
  {
    id: "problem-map",
    date: "2026-12-22",
    topic: "Results",
    title: "The six-point gain is 177 problems fixed and 98 broken",
    body: [
      "Averaged over the three vanilla seeds, GRPO gets 177 test problems right that the base model got wrong, and gets 98 wrong that the base model had right. The site now opens on that split, and the problem map shows all 1,319 with every run's answer.",
      "All nine trained runs, across the three recipes, fix the same 25 problems and break the same 7. The base model had already solved each of the 25 at least once in 16 samples, which fits the earlier result that training mostly makes reachable answers more likely.",
      "We also checked whether the gain is only better formatting. If the last number written counts, boxed or not, 5.2 of the 6.0 points remain.",
    ],
    caveat:
      "Each square is one greedy answer, so some of the changes are luck. For three of the seven problems every run broke, none of the base model's 16 samples was right, so its one correct greedy answer says little.",
    links: [{ label: "Problem map", href: "/problems" }],
  },
  {
    id: "before-and-after",
    date: "2026-12-22",
    topic: "Results",
    title: "Most of the problems GRPO broke were bad luck",
    body: [
      "A problem counts as broken when the base model's one greedy answer was right and the trained model's was wrong. We went back to the 16 sampled answers for those same problems, and the trained model does better on them: 40% right, up from 26%.",
      "Choosing problems this way favours the base model, because each one is a case where it succeeded and the trained model failed. The sampled score fell on only about 13 of the 98 broken problems per seed. Of the 177 fixed problems, about 9 were only a formatting correction.",
      "The new answers page shows five problems in full, before and after, including one that training may have made worse and one neither model ever solved.",
    ],
    caveat:
      "Sixteen samples is a rough estimate for any one problem, so only the averages carry weight. The five examples were picked by hand.",
    links: [{ label: "Before and after", href: "/answers" }],
  },
  {
    id: "format-only-groups",
    date: "2026-12-22",
    topic: "Results",
    title: "In half the all-wrong groups, GRPO could only learn to finish its answer",
    body: [
      "The reward is 1 for a right answer plus 0.1 for boxing it. Across 1,488 logged groups from the three vanilla seeds, 215 had no right answer. In 116 of those, some answers had a box and some didn't, so the box was the only thing separating them. In 99 of the 116, every answer without a box had been cut off at the 512-token limit, so the lesson was mostly to finish in time.",
      "Vanilla GRPO divides by the group's standard deviation, which cancels the size of the reward. One unboxed answer among seven wrong ones is pushed down by 2.47, as hard as one wrong answer among seven right ones, and the seven wrong answers go up. Dr. GRPO skips the division, so the same group moves by less than 0.1.",
      "The logs also correct our estimate of wasted groups. If every question were equally hard, 56% right would make 1% of groups all right or all wrong. The real figure was 35%. In 27% of groups all eight rewards were identical.",
    ],
    caveat:
      "Answers are logged every ten steps, so this is a sample of training. It doesn't show whether these pushes change accuracy.",
    links: [{ label: "How it learns", href: "/how-it-learns" }],
  },
  {
    id: "no-format-seed-0",
    date: "2026-12-24",
    topic: "Comparing recipes",
    title: "Dropping the format reward made no visible difference",
    body: [
      "The reward gives an answer 0.1 for being in a box, even when it is wrong. To see whether that matters, we ran vanilla GRPO again, seed 0, without it. It scored 53.7% on all 1,319 test problems, against 53.1%, 54.1% and 53.6% for the vanilla seeds.",
      "The model learned to box anyway: 97.0% of its greedy answers have a valid box, up from 94.1% for the base model. Only a boxed answer can count as correct, so boxing still pays whenever the maths is right. This run only took away the reward for boxing a wrong answer.",
      "It did lose signal early on. All eight rewards matched in 32% of groups over a 20-step pilot, against 13% for the same steps of vanilla seed 0. By the last 20 steps of the full run the gap was small: 37%, against 27% to 35% for the vanilla seeds.",
      "The run finished while the laptop meant to collect it was asleep with its lid shut. The results were safe on the network volume, and we restarted the pod the next morning to fetch them.",
    ],
    figures: [
      { value: "+0.6 pts", label: "greedy vs vanilla seed 0, paired; 95% CI −1.6 to +2.9" },
      { value: "46.6%", label: "right with one sampled answer; vanilla seeds 46.9%, 47.5%, 46.8%" },
      { value: "$2.64", label: "of GPU for the pilot and the run" },
    ],
    caveat:
      "This is one seed. With one sampled answer it came in just below all three vanilla seeds, so a small cost isn't ruled out.",
    links: [{ label: "The run", href: "/run?id=m7-no-format-s0-20261223-224720-ba9da1" }, PR(11)],
  },
  {
    id: "trl-parity",
    date: "2026-12-25",
    topic: "Checking the trainer",
    title: "Our trainer makes the same updates as TRL's, and a full TRL run passed",
    body: [
      "We wrote the training loop ourselves, so a mistake in it could have shaped every result here. To check, we compared it with `GRPOTrainer` from TRL, Hugging Face's reinforcement learning library.",
      "First we gave both trainers the same tiny model and the same answers. Their gradients and final weights agree to about 1 part in 100,000 or better, for all three recipes. We then set eight TRL options wrong, one at a time, and the test noticed every one.",
      "That test leaves out real sampling and the maths problems, so we also trained Qwen with TRL for 300 steps, on the same questions in the same order as our seed 0. Before starting, we worked out where a fourth seed of ours should land 95% of the time: 51.0% to 56.2% with greedy decoding, and 45.3% to 48.8% with one sampled answer. TRL scored 52.3% and 46.2%.",
      "The first training batch had the same rewards and the same average length in both runs, so both trainers almost certainly sampled the same answers. By the second step they had drifted apart.",
    ],
    figures: [
      { value: "52.3%", label: "greedy accuracy with TRL; our seeds 53.1%, 54.1%, 53.6%" },
      { value: "46.2%", label: "right with one sampled answer; our seeds 46.9%, 47.5%, 46.8%" },
      { value: "$1.95", label: "of GPU for the pilot and the run" },
    ],
    caveat:
      "TRL passed but came in below all three of our seeds on both scores, and one run can't say whether that gap is real. The greedy range is wide enough that every Dr. GRPO and DAPO-lite run falls inside it too, so the first test is the stronger evidence.",
    links: [{ label: "The run", href: "/run?id=m5-trl-s0-20261224-152424-caa9af" }, PR(13), PR(14)],
  },
];
