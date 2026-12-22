#!/usr/bin/env bash
# One M7 (RQ1) ablation run on a GPU box: train a GRPO variant, then score its final checkpoint
# on the full GSM8K test set. Run from the repo root after scripts/gpu_setup.sh:
#
#   bash scripts/m7_run.sh drgrpo 0       # variant, seed
#   PILOT=1 bash scripts/m7_run.sh no-format 0   # 20 steps, no scoring: check it runs
#
# The baseline (vanilla GRPO) is the M3 runs: gsm8k_grpo.yaml unchanged, seeds 0-2. Each variant
# here is that config plus the overrides below, so the Runs table's config diff shows exactly
# what changed. Writes runs/ (metrics, rollouts, token traces), checkpoints/<run_id>/ and
# evals/<name>/, then touches DONE.
set -euo pipefail

VARIANT=${1:?variant: drgrpo | dapo-lite | no-format}
SEED=${2:?seed}
SAMPLES=0  # sampled answers per problem when scoring; 0 = greedy only
case "$VARIANT" in
  # Dr. GRPO (Liu et al. 2025): no per-group std scaling, constant loss normaliser.
  drgrpo) OVERRIDES=(algo.advantage_scale=none algo.loss_aggregation=constant) ;;
  # DAPO's loss-side changes: token-level mean, clip-higher, no KL. Dynamic sampling and the
  # overlong penalty aren't implemented, hence "lite".
  dapo-lite) OVERRIDES=(algo.loss_aggregation=token_mean algo.clip_eps_high=0.28 algo.beta=0.0) ;;
  # Reward right answers only, without the 0.1 for a \boxed{} answer. Its main measure is pass@1,
  # so it is scored like the vanilla runs, with 16 samples (~30 min more on an A40).
  no-format) OVERRIDES=(task.params.format_weight=0.0); SAMPLES=16 ;;
  *) echo "unknown variant: $VARIANT" >&2; exit 2 ;;
esac

NAME="m7-$VARIANT-s$SEED"
if [[ -n "${PILOT:-}" ]]; then
  NAME="$NAME-pilot"
  OVERRIDES+=(train.steps=20 eval.every=20 log.save_final=false)
fi
ARGS=(--config trainer/configs/gsm8k_grpo.yaml --override "seed=$SEED" --override "name=$NAME")
for o in "${OVERRIDES[@]}"; do ARGS+=(--override "$o"); done

export PYTHONUNBUFFERED=1
rm -f DONE
uv run train "${ARGS[@]}" 2>&1 | tee train.log
if [[ -n "${PILOT:-}" ]]; then exit 0; fi
CKPT=$(ls -td "checkpoints/$NAME"-* | head -1)
uv run evaluate run --model "$CKPT" --label "$NAME" --samples "$SAMPLES" 2>&1 | tee eval.log
touch DONE
