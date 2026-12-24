"""Parity with TRL's GRPOTrainer: same model, prompts and completions in, same updates out.

Both real training loops run end to end on a tiny Qwen2. Only ``generate`` is replaced, by a
script that returns the same completions to both, so everything else is each trainer's own code:
padding, stop-token masking, advantages, log-probs, loss, micro-batching, clipping and AdamW.
We then compare the gradients and learning rate at every optimizer step, and the final weights.

Not covered: real sampling, bf16 autocast, the GSM8K prompts and rewards, LR warmup.

Needs the optional ``parity`` group, otherwise it is skipped::

    uv run --group parity pytest trainer/tests/test_trl_parity.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.optim.optimizer import register_optimizer_step_pre_hook
from transformers import (
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    set_seed,
)

import grpo_lab.train as ours
from grpo_lab.config import Config
from grpo_lab.tasks import Prompt, Task

trl = pytest.importorskip("trl")

PAD, EOS, UNK, VOCAB = 0, 1, 2, 64
GROUP, PROMPTS_PER_STEP, MICRO, MAX_NEW = 4, 4, 8, 12
BATCHES = 4  # the policy equals the reference on the first, so its KL gradient is zero there
# LR is large so that four batches move the policy enough for KL and clipping to matter.
LR, BETAS, MAX_GRAD_NORM = 1e-2, (0.9, 0.99), 1.0
FORMAT_WEIGHT = 0.1
# Relative error allowed. Matching settings gave under 5e-5 (fp32 rounding), and the subtlest
# wrong setting below (Adam's beta2) gave 2e-3 in the gradients.
TOLERANCE = 5e-4

# name -> (our algo settings, the TRL options that should mean the same thing)
VARIANTS = {
    "grpo": (
        dict(beta=0.04, advantage_scale="std", loss_aggregation="sequence_mean"),
        dict(beta=0.04, scale_rewards="group", loss_type="grpo"),
    ),
    "dr-grpo": (
        dict(beta=0.04, advantage_scale="none", loss_aggregation="constant"),
        dict(beta=0.04, scale_rewards="none", loss_type="dr_grpo"),
    ),
    "dapo-lite": (
        dict(beta=0.0, clip_eps_high=0.28, loss_aggregation="token_mean"),
        dict(beta=0.0, epsilon_high=0.28, loss_type="dapo"),
    ),
    # A second pass over each batch moves the ratio away from 1, so clipping takes effect.
    "grpo-two-passes": (
        dict(beta=0.04, clip_eps_high=0.28, num_iterations=2),
        dict(beta=0.04, epsilon_high=0.28, num_iterations=2, loss_type="grpo"),
    ),
}

# One TRL option set wrong at a time. The comparison must notice each one.
WRONG_OPTIONS = [
    ("grpo", dict(use_bias_correction_kl=True)),
    ("grpo", dict(beta=0.05)),
    ("grpo", dict(scale_rewards="none")),
    ("grpo", dict(loss_type="dapo")),
    ("grpo", dict(adam_beta2=0.999)),
    ("dr-grpo", dict(loss_type="grpo")),
    ("grpo-two-passes", dict(epsilon=0.25)),
    ("grpo-two-passes", dict(epsilon_high=0.3)),
]


@dataclass
class Trace:
    """What one trainer did."""

    grads: list[dict[str, torch.Tensor]] = field(default_factory=list)  # per step, after clipping
    lrs: list[float] = field(default_factory=list)
    sampling: list[dict] = field(default_factory=list)  # settings passed to each generate call
    metrics: dict[str, float] = field(default_factory=dict)
    update: dict[str, torch.Tensor] = field(default_factory=dict)  # final minus initial weights


def correct(ids: list[int]) -> float:
    return float(sum(ids) % 2)


def formatted(ids: list[int]) -> float:
    return float(ids[-1] == EOS)


class ScriptedTask(Task):
    """Serves the prompts in order and rewards completions by arithmetic on their token ids."""

    reward_weights = {"correct": 1.0, "format": FORMAT_WEIGHT}
    gold_component = "correct"
    eos_ids = [EOS]
    pad_id = PAD

    def __init__(self, prompts: list[str], tokenizer) -> None:
        self.tokenizer = tokenizer
        self.queue = [Prompt(id=p, input_ids=tokenizer(p)["input_ids"], text=p) for p in prompts]

    def sample_prompts(self, n, rng):
        taken, self.queue = self.queue[:n], self.queue[n:]
        return taken

    def score(self, prompts, completions):
        return {
            "correct": [correct(c) for c in completions],
            "format": [formatted(c) for c in completions],
        }

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids)


def scripted_generate(trace: Trace):
    """A stand-in for ``model.generate`` that depends only on the prompt, sample and call number."""

    def generate(self, input_ids, attention_mask, generation_config=None, **kwargs):
        setting = kwargs.get if generation_config is None else vars(generation_config).get
        names = ("do_sample", "temperature", "top_k", "top_p", "min_p", "repetition_penalty")
        trace.sampling.append(
            {
                **{k: setting(k) for k in names},
                "max_new_tokens": setting("max_new_tokens"),
                "eos": sorted(setting("eos_token_id")),
            }
        )
        call = len(trace.sampling)
        rows = []
        for i, (ids, mask) in enumerate(zip(input_ids, attention_mask, strict=True)):
            rng = random.Random(f"{ids[mask.bool()].tolist()}/{i % GROUP}/{call}")
            # Up to MAX_NEW + 4, so some completions are cut off before their stop token.
            row = [rng.randrange(3, VOCAB) for _ in range(rng.randint(2, MAX_NEW + 4))] + [EOS]
            row = row[:MAX_NEW]
            rows.append(row + [PAD] * (MAX_NEW - len(row)))
        return torch.cat([input_ids, torch.tensor(rows, device=input_ids.device)], dim=1)

    return generate


def recorded(trace: Trace, model, run) -> None:
    """Call ``run``, recording every optimizer step taken on ``model``."""
    start = {n: p.detach().clone() for n, p in model.named_parameters()}

    def before_step(optimizer, args, kwargs):
        trace.grads.append({n: p.grad.detach().clone() for n, p in model.named_parameters()})
        trace.lrs.append(optimizer.param_groups[0]["lr"])

    hook = register_optimizer_step_pre_hook(before_step)
    try:
        run()
    finally:
        hook.remove()
    trace.update = {n: p.detach() - start[n] for n, p in model.named_parameters()}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-qwen2")
    vocab = {"<pad>": PAD, "<eos>": EOS, "<unk>": UNK, **{f"t{i}": i for i in range(3, VOCAB)}}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(path)
    set_seed(0)
    Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=VOCAB,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=128,
            tie_word_embeddings=True,
            bos_token_id=None,
            eos_token_id=EOS,
            pad_token_id=PAD,
        )
    ).save_pretrained(path)
    return str(path)


def load_tokenizer(checkpoint: str) -> PreTrainedTokenizerFast:
    # Not AutoTokenizer: it sees a Qwen2 model and rebuilds this vocabulary as Qwen's BPE.
    return PreTrainedTokenizerFast.from_pretrained(checkpoint, padding_side="left")


@pytest.fixture(scope="module")
def prompts() -> list[str]:
    rng = random.Random(0)  # different lengths, so left padding matters
    return [
        " ".join(f"t{rng.randrange(3, VOCAB)}" for _ in range(rng.randint(3, 9)))
        for _ in range(BATCHES * PROMPTS_PER_STEP)
    ]


def run_ours(monkeypatch, tmp_path, checkpoint, prompts, algo: dict) -> Trace:
    trace = Trace()
    cfg = Config.model_validate(
        dict(
            name="parity",
            device="cpu",
            model=dict(name_or_path=checkpoint, gradient_checkpointing=True),
            task=dict(name="gsm8k"),  # replaced below
            algo=dict(group_size=GROUP, max_new_tokens=MAX_NEW, **algo),
            train=dict(
                steps=BATCHES,
                prompts_per_step=PROMPTS_PER_STEP,
                micro_batch_size=MICRO,
                lr=LR,
                adam_betas=BETAS,
                max_grad_norm=MAX_GRAD_NORM,
            ),
            log=dict(store_dir=str(tmp_path / "ours")),
        )
    )
    model, _ = ours.load_policy(cfg.model, torch.device("cpu"))
    tokenizer = load_tokenizer(checkpoint)
    monkeypatch.setattr(ours, "load_policy", lambda *_: (model, tokenizer))
    monkeypatch.setattr(ours, "build_task", lambda *_: ScriptedTask(prompts, tokenizer))
    monkeypatch.setattr(Qwen2ForCausalLM, "generate", scripted_generate(trace))

    def run():
        history = ours.train(cfg).history
        for key in ("clip_frac/low", "clip_frac/high", "kl"):
            trace.metrics[key] = max(h.get(key, 0.0) for h in history)

    recorded(trace, model, run)
    return trace


def run_trl(monkeypatch, tmp_path, checkpoint, prompts, options: dict) -> Trace:
    trace = Trace()
    settings = dict(
        max_steps=BATCHES * options.get("num_iterations", 1),  # TRL counts optimizer steps
        num_generations=GROUP,
        max_completion_length=MAX_NEW,
        per_device_train_batch_size=MICRO,
        gradient_accumulation_steps=PROMPTS_PER_STEP * GROUP // MICRO,
        reward_weights=[1.0, FORMAT_WEIGHT],
        learning_rate=LR,
        lr_scheduler_type="constant",  # TRL default: linear decay
        adam_beta1=BETAS[0],
        adam_beta2=BETAS[1],  # TRL default: 0.999
        max_grad_norm=MAX_GRAD_NORM,
        # TRL default: True, which multiplies the KL term by the ratio. That changes the KL
        # gradient even when the ratio is 1. We use the KL term from the original GRPO paper.
        use_bias_correction_kl=False,
    )
    args = trl.GRPOConfig(
        output_dir=str(tmp_path / "trl"),
        use_cpu=True,
        bf16=False,
        report_to="none",
        save_strategy="no",
        disable_tqdm=True,
        shuffle_dataset=False,
        **{**settings, **options},
    )
    trainer = trl.GRPOTrainer(
        model=AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32),
        reward_funcs=[
            lambda completion_ids, **_: [correct(c) for c in completion_ids],
            lambda completion_ids, **_: [formatted(c) for c in completion_ids],
        ],
        args=args,
        train_dataset=Dataset.from_dict({"prompt": prompts}),
        processing_class=load_tokenizer(checkpoint),
    )
    monkeypatch.setattr(Qwen2ForCausalLM, "generate", scripted_generate(trace))
    recorded(trace, trainer.model, trainer.train)
    return trace


def relative_error(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    """||a - b|| / ||b|| over all parameters together."""
    assert a.keys() == b.keys()
    diff = sum((a[n].double() - b[n].double()).square().sum() for n in b)
    return (diff / sum(b[n].double().square().sum() for n in b)).sqrt().item()


def errors(a: Trace, b: Trace) -> tuple[float, float]:
    """Worst per-step gradient error, and the error in the total weight update."""
    assert len(a.grads) == len(b.grads)
    grad = max(relative_error(x, y) for x, y in zip(a.grads, b.grads, strict=True))
    return grad, relative_error(a.update, b.update)


@pytest.mark.parametrize("variant", VARIANTS)
def test_same_updates_as_trl(monkeypatch, tmp_path, checkpoint, prompts, variant):
    algo, options = VARIANTS[variant]
    mine = run_ours(monkeypatch, tmp_path, checkpoint, prompts, algo)
    theirs = run_trl(monkeypatch, tmp_path, checkpoint, prompts, options)

    assert mine.sampling == theirs.sampling
    assert mine.lrs == theirs.lrs
    assert len(mine.grads) == BATCHES * algo.get("num_iterations", 1)
    grad_error, update_error = errors(mine, theirs)
    assert grad_error < TOLERANCE
    assert update_error < TOLERANCE

    # The run must have exercised the terms it claims to compare.
    if algo["beta"] > 0:
        assert mine.metrics["kl"] > 0.01
    if algo.get("num_iterations", 1) > 1:
        assert mine.metrics["clip_frac/low"] > 0.01
        assert mine.metrics["clip_frac/high"] > 0.01


@pytest.mark.parametrize(
    ("variant", "wrong"), WRONG_OPTIONS, ids=[f"{v}-{next(iter(w))}" for v, w in WRONG_OPTIONS]
)
def test_a_wrong_setting_is_noticed(monkeypatch, tmp_path, checkpoint, prompts, variant, wrong):
    algo, options = VARIANTS[variant]
    mine = run_ours(monkeypatch, tmp_path, checkpoint, prompts, algo)
    theirs = run_trl(monkeypatch, tmp_path, checkpoint, prompts, {**options, **wrong})
    assert errors(mine, theirs)[0] > 2 * TOLERANCE
