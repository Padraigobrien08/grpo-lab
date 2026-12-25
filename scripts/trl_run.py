"""Train with TRL's GRPOTrainer instead of ours, from the same config (M5).

    uv run --group parity python scripts/trl_run.py --config trainer/configs/gsm8k_grpo.yaml

TRL does the sampling, advantages, loss and optimizer steps. The rest is shared with our trainer
so that only the trainer differs: the model, the prompts (the same ones in the same order as our
run with this seed), the reward functions, the held-out eval, the run store and the checkpoint
format. The sampled completions differ, because the two trainers use random numbers differently.

trainer/tests/test_trl_parity.py builds its TRL trainer with the functions here.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch
import trl
from datasets import Dataset
from transformers import PrinterCallback, TrainerCallback

from grpo_lab.config import Config, load_config
from grpo_lab.eval import greedy_eval
from grpo_lab.models import load_policy, resolve_device
from grpo_lab.tasks import Prompt, Task, build_task
from grpo_lab.train import git_sha, seed_everything
from runstore import RunStore

LOSS_TYPES = {"sequence_mean": "grpo", "token_mean": "dapo", "constant": "dr_grpo"}
ADVANTAGE_SCALES = {"std": "group", "none": "none"}
# TRL's metric name -> ours. TRL averages kl, entropy and clip fractions over micro-batches where
# we average over tokens, so those differ slightly even for identical training.
METRICS = {
    "loss": "loss",
    "grad_norm": "grad_norm",
    "learning_rate": "lr",
    "reward": "reward/mean",
    "reward_std": "reward/std",
    "frac_reward_zero_std": "adv/zero_group_frac",
    "completions/mean_length": "completion/len_mean",
    "completions/max_length": "completion/len_max",
    "completions/clipped_ratio": "completion/truncated_frac",
    "entropy": "entropy",
    "kl": "kl",
    "clip_ratio/low_mean": "clip_frac/low",
    "clip_ratio/high_mean": "clip_frac/high",
    "step_time": "time/step_s",
}


def trl_options(cfg: Config) -> dict:
    """The GRPOConfig options that mean the same as ``cfg``."""
    algo, tc = cfg.algo, cfg.train
    sequences = tc.prompts_per_step * algo.group_size
    if sequences % tc.micro_batch_size:
        raise ValueError(f"micro_batch_size must divide {sequences} sequences per step")
    return dict(
        seed=cfg.seed,
        max_steps=tc.steps * algo.num_iterations,  # TRL counts optimizer steps
        num_generations=algo.group_size,
        num_iterations=algo.num_iterations,
        max_completion_length=algo.max_new_tokens,
        temperature=algo.temperature,
        per_device_train_batch_size=tc.micro_batch_size,
        gradient_accumulation_steps=sequences // tc.micro_batch_size,
        beta=algo.beta,
        epsilon=algo.clip_eps_low,
        epsilon_high=algo.clip_eps_high,
        loss_type=LOSS_TYPES[algo.loss_aggregation],
        scale_rewards=ADVANTAGE_SCALES[algo.advantage_scale],
        # TRL default: True, which multiplies the KL term by the ratio. That changes the KL
        # gradient even when the ratio is 1. We use the KL term from the original GRPO paper.
        use_bias_correction_kl=False,
        learning_rate=tc.lr,  # the schedule is set in make_trainer
        weight_decay=tc.weight_decay,
        adam_beta1=tc.adam_betas[0],
        adam_beta2=tc.adam_betas[1],  # TRL default: 0.999
        max_grad_norm=tc.max_grad_norm,
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        bf16=cfg.model.amp_dtype == "bfloat16",  # TRL default: True
        shuffle_dataset=False,  # the prompts are already in our order
    )


def reward_function(task: Task, name: str, prompts: dict[str, Prompt]):
    """One component of the task's reward, in the form TRL calls."""

    def reward(completion_ids, prompt_id, **_):
        return task.score([prompts[i] for i in prompt_id], completion_ids)[name]

    reward.__name__ = name  # TRL logs it as rewards/<name>/mean
    return reward


def make_trainer(cfg: Config, model, tokenizer, task: Task, output_dir: Path, **options):
    """A GRPOTrainer equivalent to ``grpo_lab.train.train(cfg)``; ``options`` override TRL's."""
    rng = random.Random(cfg.seed)  # drawn from exactly as our loop does
    steps = [task.sample_prompts(cfg.train.prompts_per_step, rng) for _ in range(cfg.train.steps)]
    prompts = [p for step in steps for p in step]
    # TRL tokenizes the prompts itself, so check that it will get the ids we train on.
    texts = [tokenizer.decode(p.input_ids) for p in prompts]
    if tokenizer(texts)["input_ids"] != [p.input_ids for p in prompts]:
        raise ValueError("prompts don't survive decoding and re-tokenizing")
    by_id = {p.id: p for p in prompts}

    # TRL stops at every id listed here. Qwen's list also has <|endoftext|>, where ours goes on.
    model.generation_config.eos_token_id = task.eos_ids
    components = list(task.reward_weights)
    settings = dict(
        output_dir=str(output_dir),
        use_cpu=next(model.parameters()).device.type == "cpu",
        reward_weights=[task.reward_weights[c] for c in components],
        logging_steps=1,
        logging_nan_inf_filter=False,  # TRL default: True, which hides a non-finite loss
        report_to="none",
        save_strategy="no",
        disable_tqdm=True,
    )
    trainer = trl.GRPOTrainer(
        model=model,
        reward_funcs=[reward_function(task, c, by_id) for c in components],
        args=trl.GRPOConfig(**{**settings, **trl_options(cfg), **options}),
        train_dataset=Dataset.from_dict({"prompt": texts, "prompt_id": [p.id for p in prompts]}),
        processing_class=tokenizer,
    )
    # Our warmup reaches lr/warmup_steps on the first step. Hugging Face's starts at 0, one step
    # behind. Our schedule also moves once per batch, not once per pass over it.
    warmup, passes = cfg.train.warmup_steps, cfg.algo.num_iterations
    trainer.create_optimizer()
    trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lambda s: min(1.0, (s // passes + 1) / warmup) if warmup else 1.0
    )
    return trainer


class StoreCallback(TrainerCallback):
    """Logs metrics to our run store, and runs our held-out eval on our schedule."""

    def __init__(self, cfg: Config, task: Task, store: RunStore, run_id: str) -> None:
        self.cfg, self.task, self.store, self.run_id = cfg, task, store, run_id
        self.eval_prompts = task.eval_prompts(cfg.eval.num_examples) if cfg.eval.every else []

    def evaluate(self, model, step: int) -> None:
        t0 = time.perf_counter()
        metrics = greedy_eval(
            model,
            self.task,
            self.eval_prompts,
            batch_size=self.cfg.eval.batch_size,
            max_new_tokens=self.cfg.eval.max_new_tokens or self.cfg.algo.max_new_tokens,
            amp_dtype=self.cfg.model.amp_dtype,
        )
        metrics["time/eval_s"] = time.perf_counter() - t0
        self.store.log_metrics(self.run_id, step, metrics)
        print(
            f"eval @ step {step:4d} | accuracy {metrics['eval/accuracy']:.3f} "
            f"| len {metrics['eval/len_mean']:.1f} | {metrics['time/eval_s']:.0f}s"
        )

    def on_train_begin(self, args, state, control, model=None, **_):
        if self.eval_prompts:
            self.evaluate(model, 0)

    def on_step_end(self, args, state, control, model=None, **_):
        step, every = state.global_step, self.cfg.eval.every
        if self.eval_prompts and (step % every == 0 or step == state.max_steps):
            self.evaluate(model, step)

    def on_log(self, args, state, control, logs=None, **_):
        if "grad_norm" not in logs:  # the summary at the end of training
            return
        if not torch.isfinite(torch.tensor([logs["loss"], logs["grad_norm"]])).all():
            raise FloatingPointError(f"non-finite loss or gradient at step {state.global_step}")
        metrics = {ours: logs[theirs] for theirs, ours in METRICS.items() if theirs in logs}
        for name in self.task.reward_weights:
            metrics[f"reward/{name}"] = logs[f"rewards/{name}/mean"]
        metrics["gold/accuracy"] = metrics[f"reward/{self.task.gold_component}"]
        if torch.cuda.is_available():
            metrics["memory/peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
        self.store.log_metrics(self.run_id, state.global_step, metrics)
        print(
            f"step {state.global_step:4d} | reward {metrics['reward/mean']:.3f} "
            f"| len {metrics['completion/len_mean']:.1f} | ent {metrics['entropy']:.3f} "
            f"| kl {metrics.get('kl', 0.0):.4f} | zero-adv {metrics['adv/zero_group_frac']:.2f} "
            f"| {metrics['time/step_s']:.1f}s"
        )


def run(cfg: Config) -> str:
    if cfg.algo.num_iterations != 1:
        raise ValueError("logging assumes one optimizer step per batch (algo.num_iterations=1)")
    seed_everything(cfg.seed)
    model, tokenizer = load_policy(cfg.model, resolve_device(cfg.device))
    task = build_task(cfg, tokenizer)
    store = RunStore(cfg.log.store_dir)
    config = {**cfg.model_dump(), "trainer": f"trl {trl.__version__}"}
    run_id = store.create_run(cfg.name, config, seed=cfg.seed, git_sha=git_sha())
    out = Path(cfg.log.checkpoint_dir) / run_id
    print(f"run {run_id} with trl {trl.__version__} | store: {store.root}")
    try:
        trainer = make_trainer(cfg, model, tokenizer, task, out)
        trainer.remove_callback(PrinterCallback)  # StoreCallback prints a shorter line
        trainer.add_callback(StoreCallback(cfg, task, store, run_id))
        trainer.train()
        if cfg.log.save_final:
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
            print(f"saved final policy to {out}")
    except BaseException:
        store.finish_run(run_id, status="failed")
        raise
    store.finish_run(run_id)
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO training with TRL")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--override", action="append", default=[], help="dotted.key=value, repeatable"
    )
    args = parser.parse_args()
    run(load_config(args.config, args.override))


if __name__ == "__main__":
    main()
