#!/usr/bin/env bash
# The M5 (parity) run on a GPU box: train vanilla GRPO with TRL's GRPOTrainer, then score its final
# checkpoint like the vanilla M3 runs. Run from the repo root after scripts/gpu_setup.sh:
#
#   PILOT=1 bash scripts/m5_run.sh 0   # seed; 20 steps, no scoring: check it runs
#   bash scripts/m5_run.sh 0
#
# Compare it with our run of the same seed, which trained on the same prompts in the same order.
#
# Pass, fixed before the run: both test scores fall where a fourth seed of ours would, 95% of the
# time, given seeds 0-2 (mean +- t * sd * sqrt(1 + 1/3)): greedy accuracy 51.0-56.2%, pass@1
# 45.3-48.8%. The base model scores 47.6% and 31.7%.
#
# Writes runs/ (metrics), checkpoints/<run_id>/ and evals/<name>/, then touches DONE.
set -euo pipefail

SEED=${1:?seed}
NAME="m5-trl-s$SEED"
ARGS=()
if [[ -n "${PILOT:-}" ]]; then
  NAME="$NAME-pilot"
  ARGS=(--override train.steps=20 --override eval.every=20 --override log.save_final=false)
fi
ARGS+=(--config trainer/configs/gsm8k_grpo.yaml --override "seed=$SEED" --override "name=$NAME")

export PYTHONUNBUFFERED=1
rm -f DONE
uv run --locked --group parity python scripts/trl_run.py "${ARGS[@]}" 2>&1 | tee train.log
if [[ -n "${PILOT:-}" ]]; then exit 0; fi
CKPT=$(ls -td "checkpoints/$NAME"-* | head -1)
uv run evaluate run --model "$CKPT" --label "$NAME" --samples 16 2>&1 | tee eval.log
touch DONE
