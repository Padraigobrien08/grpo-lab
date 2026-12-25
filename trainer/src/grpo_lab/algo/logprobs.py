"""Per-token log-probs of completion tokens under a causal LM."""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel

# Completion positions scored at a time. Smaller saves memory and makes more, smaller GPU calls.
POSITIONS_PER_CHUNK = 64


def position_ids_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Positions that skip left padding.

    Without these, a left-padded row is scored at the wrong positions, and its log-probs
    disagree with what ``generate`` sampled. The importance ratio is then wrong from step one.
    """
    return (attention_mask.long().cumsum(-1) - 1).clamp(min=0)


def _score(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    lm_head: torch.nn.Module,
    temperature: float,
    return_entropy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Log-prob (and optionally entropy) of ``targets``, from the hidden states before them."""
    logits = lm_head(hidden).float() / temperature
    log_z = torch.logsumexp(logits, dim=-1)
    logp = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - log_z
    entropy = None
    if return_entropy:
        with torch.no_grad():
            probs = torch.softmax(logits, dim=-1)
            entropy = log_z - (probs * logits).sum(-1)
    return logp, entropy


def completion_logprobs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    temperature: float = 1.0,
    return_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Log-prob (and optionally entropy) of each completion token, shape ``(B, T - prompt_len)``.

    Logits are divided by the sampling temperature, so the log-probs are those of the
    distribution the tokens were actually sampled from.

    The logits for a whole micro-batch, ``(B, T - prompt_len, V)``, would be the largest tensor in
    training: 2.5 GB for 8 x 512 tokens of Qwen, several times over with what backward needs. So
    they are computed a few positions at a time, and recomputed in backward instead of being kept.

    Assumes logits are ``lm_head(hidden)`` with nothing after it, as in Qwen2. Models that scale or
    cap their logits (e.g. Gemma) would need that step added to ``_score``.
    """
    targets = input_ids[:, prompt_len:]
    hidden = (
        model.get_decoder()(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids_from_mask(attention_mask),
            use_cache=False,
        ).last_hidden_state[:, prompt_len - 1 : -1]  # position t predicts token t+1
    )
    lm_head = model.get_output_embeddings()
    logps, entropies = [], []
    for start in range(0, targets.shape[1], POSITIONS_PER_CHUNK):
        chunk = slice(start, start + POSITIONS_PER_CHUNK)
        args = (hidden[:, chunk], targets[:, chunk], lm_head, temperature, return_entropy)
        if torch.is_grad_enabled():
            logp, entropy = checkpoint(_score, *args, use_reentrant=False)
        else:
            logp, entropy = _score(*args)
        logps.append(logp)
        entropies.append(entropy)
    return torch.cat(logps, dim=1), torch.cat(entropies, dim=1) if return_entropy else None
