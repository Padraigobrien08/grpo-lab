# What does GRPO change in a small language model?

GRPO is the reinforcement learning method behind DeepSeekMath. This project implements it from scratch
in PyTorch, trains Qwen2.5-0.5B-Instruct with it on grade-school maths problems (GSM8K), and looks at
which problems the model gains, which it loses, and what happens during training.

**[See the results](https://grpo-lab-seven.vercel.app)**: every test problem, every run's answers and
the training curves.

A project by Padraig O'Brien, built with [Claude Code](https://claude.com/claude-code), which co-wrote
the code, the site and these docs.

## Result

![Two charts. Greedy accuracy on GSM8K: base model 47.6%, GRPO 53.6% averaged over three seeds. The gain from training is largest with one sampled answer and shrinks as more are sampled.](report/gsm8k-3seed.png)

GRPO on Qwen2.5-0.5B-Instruct (300 steps, G=8, β=0.04, one A40, ~2 h per seed) raises greedy accuracy on
all 1319 GSM8K test problems from **47.6% to 53.6%**: **+6.0 pts, 95% CI [+4.7, +7.3]** across 3
seeds. The base and trained CIs don't overlap, and each seed beats base on its own (paired McNemar
p ≤ 1.1e-05).

- The gain is largest at pass@1 (+15.3 pts) and shrinks as k grows (+6.3 at pass@16). Most of what
  GRPO does here is make the model more likely to give answers it could already produce.
- Six points is a net figure: averaged over seeds, training fixed 177 problems and broke 98. The
  [problem map](https://grpo-lab-seven.vercel.app/problems) shows every one.
- Rebuild the figure from the committed comparison:
  `uv run --group report python scripts/report_figures.py`.

### Do newer recipes do better?

Dr. GRPO and DAPO are published changes to GRPO. DAPO-lite takes three
of DAPO's changes and leaves out its dynamic sampling and its penalty for overlong answers.
Each was trained for 300 steps with the config of the "vanilla" GRPO runs above, apart from the
overrides shown (`scripts/m7_run.sh`), and scored the same way: the final
checkpoint, greedy, on all 1319 test problems.

| Variant | Overrides | Seeds (greedy %) | Mean | vs base | vs vanilla, Welch 95% CI | Entropy | Length |
|---|---|---|---|---|---|---|---|
| Vanilla GRPO | none | 53.1, 54.1, 53.6 | 53.6 | +6.0 | (baseline) | 0.203 | 291 |
| Dr. GRPO | `advantage_scale=none`, `loss_aggregation=constant` | 53.0, 52.5, 52.9 | 52.8 | +5.2 | −0.8 [−1.9, +0.3] | 0.231 | 295 |
| DAPO-lite | `loss_aggregation=token_mean`, `clip_eps_high=0.28`, `beta=0` | 55.3, 54.4, 53.4 | 54.4 | +6.7 | +0.8 [−1.2, +2.7] | 0.096 | 256 |

Entropy and length are means over each run's last 20 training steps. With three seeds per variant
neither accuracy gap can be told from zero. Training behaviour does differ. DAPO-lite halves
the policy's entropy and writes answers about 12% shorter, and 46% of its groups end with all eight
samples agreeing (31% for vanilla), so close to half its batches carry no learning signal. That
is the problem DAPO's dynamic sampling is meant to fix. Comparisons are
in `report/m7-drgrpo.json` and `report/m7-dapo-lite.json` (`evaluate compare --json`). The six
runs cost $8.82 of GPU.

**Does the format reward matter?** In 116 of the 215 logged vanilla groups with no right answer, the
0.1 reward for boxing an answer was the only thing separating the samples. The `no-format` variant
(`task.params.format_weight=0.0`) drops it. One seed so far, all 1319 test problems:

| | Base | Vanilla GRPO (3 seeds) | `no-format` (seed 0) |
|---|---|---|---|
| pass@1 | 31.7 | 46.9, 47.5, 46.8 | 46.6 |
| Greedy | 47.6 | 53.1, 54.1, 53.6 | 53.7 |
| Greedy answers with a valid box | 94.1 | 97.7, 97.9, 97.0 | 97.0 |

Dropping it made no visible difference. Against vanilla seed 0, paired by problem, greedy changes by
+0.6 points (95% CI [−1.6, +2.9]) and pass@1 by −0.3 ([−1.1, +0.4]). The model learns to box anyway,
because an unboxed answer never counts as correct, so what this removes is the reward for boxing a
wrong one. pass@1 is just below all three vanilla seeds, so a small cost isn't ruled out; that needs
seeds 1 and 2. The comparison with base is in `report/m7-no-format.json`. Pilot and run cost $2.64 of
GPU. `PILOT=1 bash scripts/m7_run.sh no-format 1` is a 20-step check without scoring.

### Does it match an existing implementation?

We checked this trainer against `GRPOTrainer` from TRL, Hugging Face's reinforcement learning library
(version 1.20.0), in two ways.

**Same inputs, same updates.** `trainer/tests/test_trl_parity.py` runs both training loops on a tiny
model with the same completions. Gradients and final weights agree to about 1 part in 100,000 or
better, for GRPO, Dr. GRPO, DAPO-lite and GRPO with two passes per batch. It also sets eight TRL
options wrong, one at a time, and the test notices each one. It runs in CI.

**A full run.** `scripts/m5_run.sh` trains the vanilla config with TRL, on the same prompts in the
same order as our seed 0. Before the run we fixed the range where a fourth seed of ours should land
95% of the time, and counted a score inside it as a pass:

| | Base | Our 3 seeds | Pass range | TRL (seed 0) |
|---|---|---|---|---|
| Greedy | 47.6 | 53.1, 54.1, 53.6 | 51.0–56.2 | 52.3 |
| pass@1 | 31.7 | 46.9, 47.5, 46.8 | 45.3–48.8 | 46.2 |

Both scores pass, and both are below all three of our seeds. Paired by problem, the greedy gap is
within noise against each seed. On pass@1 TRL is behind by 0.7, 1.3 and 0.6 points, and the first
two 95% CIs exclude zero ([−1.4, −0.0] and [−2.0, −0.5]). Those CIs leave out the luck of the
training seed, so one run can't say whether the gap is real. The greedy range is also wide: every
Dr. GRPO, DAPO-lite and `no-format` run falls inside it. So the full run would only catch a large
difference, and the exact test is the stronger evidence. The comparison with base is in
`report/m5-trl.json`. The pod cost $1.95.

## What went wrong

Algorithm and training:
- **GSM8K's `#### <n>` answer format left most groups with no signal.** Probing the base model before
  renting a GPU, it scored ~2% greedy (6% at T=1) with that prompt, against ~44% with Qwen's own
  `\boxed{}` math prompt. At 6%, about 60% of G=8 groups would get all-zero reward, which means
  zero advantage and no gradient. The fix was to switch the prompt and verifier to `\boxed{}`, with
  credit only when the box holds exactly one number. `adv/zero_group_frac` is logged every step
  for this reason.
- **bf16 weights silently froze training.** At lr=1e-6, AdamW updates to bf16 weights round to
  zero. The fix keeps fp32 master weights with bf16 autocast; the config now rejects bf16
  weights.
- **No warmup collapsed the model in one step.** On the smoke config, Adam's first full-size step
  pushed Qwen2.5-0.5B onto the format reward in one update. The fix was LR warmup (10 steps in the
  GSM8K config).

GPU runs on RunPod:
- **No CUDA on some hosts.** The locked torch build needs CUDA ≥ 13 (driver ≥ 580). On older
  hosts `torch.cuda.is_available()` is False, so `gpu_setup.sh` now fails fast.
- **Frozen-looking logs.** Piped into `tee`, Python block-buffers stdout, so the tmux log sat
  still for minutes. The fix is `PYTHONUNBUFFERED=1`.
- **The pod didn't stop itself.** `RUNPOD_POD_ID` is only exported in `/etc/rp_environment`,
  which non-interactive shells skip, so `runpodctl stop pod $RUNPOD_POD_ID` ran with an empty id.
  The fix sources that file first, and it's now verified to stop the pod after a run.
- **Runs need provenance.** A file copy onto the pod has no git history, so a run couldn't record
  its commit. The pod now clones the repo, and every run records `git_sha`. Also, the `ssh.runpod.io` proxy can't rsync, so use the
  pod's exposed TCP port.
- **Results stuck on a busy host.** The seed 2 pods for Dr. GRPO and DAPO-lite wrote to pod volumes and stopped
  themselves after training. A pod volume lives on one physical host, and when its GPUs were all
  rented out, the pods couldn't restart, not even without a GPU, so the results were out of reach
  for hours. The runbook now keeps everything on a network volume that any pod in the data
  center can mount.

Known limitations:
- The in-training `eval/accuracy` curve uses a 500-problem slice of the **test** set. It's a
  progress signal only. The headline numbers score the final checkpoint on the full test set,
  never a step picked from that curve.
- The full run against TRL is one seed. It could miss a difference of a point or two.

## Quickstart

```bash
uv sync --all-packages
uv run pytest                                              # 100 tests incl. 3 end-to-end learning runs
uv run train --config trainer/configs/toy.yaml             # tiny random model learns a target token (CPU, seconds)
uv run train --config trainer/configs/smoke_gsm8k.yaml     # Qwen2.5-0.5B on GSM8K, 3 steps (MPS/CUDA, ~1 GB download)
GRPO_STORE=runs uv run uvicorn grpo_api.main:app --reload  # API on :8000
uv run export-static && cd web && pnpm dev                 # site on :3000
```

Override any config value from the CLI, e.g. for ablations:

```bash
uv run train --config trainer/configs/toy.yaml --override algo.beta=0.0 --override algo.loss_aggregation=token_mean
```

## Layout

| Path | What |
|---|---|
| `runstore/` | On-disk run store (SQLite + Parquet): the only contract between trainer and API |
| `trainer/` | `grpo_lab`: rollouts, rewards, advantages, loss, training loop (PyTorch) |
| `api/` | Read-only FastAPI over the run store (no torch dependency) |
| `web/` | Next.js + shadcn/ui site: results pages, runs, metric curves, rollout inspector (static) |

## Docs

- [Running on a GPU with RunPod](docs/running-on-a-gpu.md): setup, costs and the commands for a full run
- [Evaluation](docs/evaluation.md): scoring a model and comparing runs
- [The site and dashboard](docs/dashboard.md): what each page shows, how to run it and how to deploy it
- [SPEC.md](SPEC.md): research questions, design and milestones

## What the tests check

- **Loss:** on-policy gradient = −advantage; all four clipping cases; DAPO clip-higher;
  masked tokens are ignored; per-token weights for each aggregation (GRPO / DAPO / Dr. GRPO);
  micro-batch losses sum exactly to the full-batch loss.
- **Log-probs:** match a manual log-softmax; unaffected by left padding; **equal to the distribution
  `generate()` actually sampled from** (temperature included).
- **KL:** k1/k3 estimators match the exact KL in expectation; k3 has lower variance.
- **Against TRL:** the same gradients, learning rates and final weights as `GRPOTrainer`, given the
  same completions. This one needs `uv run --group parity pytest trainer/tests/test_trl_parity.py`.
- **End-to-end:** the full loop raises reward from chance (~0.06) to >0.8 on the toy task, for
  vanilla GRPO and a Dr. GRPO/DAPO-style variant with μ=2.

## What's next

DAPO's dynamic sampling, which replaces the groups that carry no signal. The full plan is in [SPEC.md](SPEC.md).
