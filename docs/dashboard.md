# The site and dashboard

**Results pages.** These explain the result, from JSON committed to the repo:

| Page | What it shows |
|---|---|
| `/` | The headline result, and the problems training fixed and broke |
| `/problems` | All 1,319 test problems, with every run's answer |
| `/answers` | Five hand-picked problems, with full answers before and after training |
| `/how-it-learns` | Real training groups of eight: how rewards become advantages under GRPO and Dr. GRPO |
| `/journal` | What was tried and found, in date order |

`uv run --all-packages python scripts/site_results.py` rebuilds the JSON for the first four from
`evals/` and `runs/`. Both are gitignored, so the output is committed and the site builds from a
clean checkout. Rerun it when the eval results change. The journal is written by hand in
`web/src/content/journal.ts`.

**Run views.** Four views over the run store: **Runs** (`/runs`: final metrics and the config keys
that differ between runs), **Run detail** (metric curves with EMA smoothing; click a chart to open the rollouts logged
nearest that step), the **Rollout inspector** (pick a logged step and a prompt to see all G
samples with their rewards, advantages, lengths and boxed answers) and **Compare** (runs grouped
by training config, seeds pooled: a mean curve with a 95% t-band per group, labelled by what each
group changes relative to the baseline, the group with the most runs).

**Token heatmap.** On every rollout-logging step the trainer also records per-token traces for
the first `log.trace_groups` groups (default 2; `0` turns it off). For those groups, marked
"tokens" in the inspector's prompt list, the completions can be coloured by **surprisal**
(−log p under the sampling policy), **entropy**, **KL** to the reference, or the **ratio**
π/π_old. One scale is shared across the group so siblings compare token by token; hover a token
for all its values. The values are copied from tensors the update already computes, so tracing
adds no forward passes. On GSM8K it adds 4–7 MB of snapshot JSON per 300-step run (measured on
the six Dr. GRPO and DAPO-lite runs; shorter answers make smaller traces).
Ratio is exactly 1 when `algo.num_iterations` is 1, and KL is absent when `algo.beta` is 0, so
the inspector disables those views.

It's a static Next.js site (`output: "export"`). The run views fetch JSON in the browser, from one of
two sources behind the same paths:

```bash
# A snapshot: every API response written to web/public/data/<path>.json (gitignored).
uv run export-static                  # reads runs/ (or $GRPO_STORE)
cd web && pnpm dev                    # http://localhost:3000
# Or the live API, e.g. while a run is training:
uv run uvicorn grpo_api.main:app --port 8000
cd web && NEXT_PUBLIC_API_URL=http://localhost:8000 pnpm dev
```

`pnpm build` writes the deployable site to `web/out/`, including the snapshot; it needs no server
and no GPU. Re-run `export-static` before building to include new runs.

**Deploying:** the Vercel project is still called `grpo-lab`, so the address is
[grpo-lab-seven.vercel.app](https://grpo-lab-seven.vercel.app). `bash scripts/deploy_dashboard.sh` snapshots, builds and uploads `web/out/` to Vercel
(`--preview` for a preview URL). It deploys the prebuilt directory, not from git, because the
snapshot comes from your local `runs/`, which isn't committed. Run `npx vercel@65.14.0 login` once
first. The root `vercel.json` turns off git-triggered deploys: the Vercel project is connected to
this repo, and a git build would auto-detect the FastAPI app and replace the dashboard with an
API that has no runs.

- Pages take the run as a query param (`/run?id=…`, `/rollouts?id=…&step=…&prompt=…&tokens=…`), not a
  `[id]` route: a static export needs every dynamic route known at build time, which would tie
  the pages to one snapshot.
- Runs trained on different machines end up in different stores. Fold one into another with
  `uv run runstore merge <src> <dst>` (it refuses run-id clashes and writes nothing if it does).
- Not yet: following one prompt across steps (training prompts don't repeat between logged
  steps). Runs trained before token traces existed (the first three GRPO seeds) have no heatmap.
