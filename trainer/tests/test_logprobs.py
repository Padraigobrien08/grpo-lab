import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from grpo_lab.algo import logprobs
from grpo_lab.algo.logprobs import completion_logprobs, position_ids_from_mask
from grpo_lab.config import ModelConfig, ToyModelConfig
from grpo_lab.models import load_policy
from grpo_lab.rollout import left_pad


def test_matches_manual_log_softmax(tiny_model):
    ids = torch.tensor([[5, 6, 7, 8, 9, 10]])
    mask = torch.ones_like(ids)
    lp, ent = completion_logprobs(tiny_model, ids, mask, prompt_len=3, return_entropy=True)
    with torch.no_grad():
        logits = tiny_model(input_ids=ids).logits[0]
    expected = torch.log_softmax(logits, -1)[2:5].gather(-1, ids[0, 3:].unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(lp[0], expected, atol=1e-5, rtol=0)
    probs = torch.softmax(logits[2:5], -1)
    torch.testing.assert_close(ent[0], -(probs * probs.log()).sum(-1), atol=1e-5, rtol=0)


def test_left_padding_does_not_change_logprobs(tiny_model):
    short, long = [5, 6], [7, 8, 9, 10, 11]
    completion = [12, 13, 14]
    ids, mask = left_pad([short, long], pad_id=0, device=torch.device("cpu"))
    batch_ids = torch.cat([ids, torch.tensor([completion, completion])], dim=1)
    batch_mask = torch.cat([mask, torch.ones(2, 3, dtype=torch.long)], dim=1)
    lp_batch, _ = completion_logprobs(tiny_model, batch_ids, batch_mask, prompt_len=ids.shape[1])

    alone = torch.tensor([short + completion])
    lp_alone, _ = completion_logprobs(tiny_model, alone, torch.ones_like(alone), prompt_len=2)
    torch.testing.assert_close(lp_batch[0], lp_alone[0], atol=1e-5, rtol=0)


def test_scored_distribution_matches_sampling_distribution(tiny_model):
    """The log-probs we train on must be those of the distribution generate() sampled from."""
    torch.manual_seed(0)
    temperature = 0.7
    ids, mask = left_pad([[5, 6], [7, 8, 9, 10]], pad_id=0, device=torch.device("cpu"))
    out = tiny_model.generate(
        input_ids=ids,
        attention_mask=mask,
        do_sample=True,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
        max_new_tokens=6,
        pad_token_id=0,
        eos_token_id=None,
        output_logits=True,
        return_dict_in_generate=True,
    )
    raw = torch.stack(out.logits, dim=1).float() / temperature  # (B, C, V)
    sampled = out.sequences[:, ids.shape[1] :]
    expected = torch.log_softmax(raw, -1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

    full_mask = torch.cat([mask, torch.ones_like(sampled)], dim=1)
    lp, _ = completion_logprobs(
        tiny_model, out.sequences, full_mask, prompt_len=ids.shape[1], temperature=temperature
    )
    torch.testing.assert_close(lp, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("positions", [1, 3, 4, 100])  # 7 completion tokens: uneven, and one chunk
def test_chunking_does_not_change_values_or_gradients(tiny_model, monkeypatch, positions):
    monkeypatch.setattr(logprobs, "POSITIONS_PER_CHUNK", positions)
    prompt_len, temperature = 4, 0.7
    ids = torch.randint(1, tiny_model.config.vocab_size, (3, prompt_len + 7))
    mask = torch.ones_like(ids)
    mask[0, :2] = 0  # left padding
    weights = torch.randn(3, 7)

    def gradients(logp: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.autograd.grad((logp * weights).sum(), list(tiny_model.parameters())))

    logits = tiny_model(
        input_ids=ids, attention_mask=mask, position_ids=position_ids_from_mask(mask)
    ).logits[:, prompt_len - 1 : -1]
    full = torch.log_softmax(logits / temperature, -1)
    expected = full.gather(-1, ids[:, prompt_len:].unsqueeze(-1)).squeeze(-1)

    logp, entropy = completion_logprobs(
        tiny_model, ids, mask, prompt_len, temperature, return_entropy=True
    )
    torch.testing.assert_close(logp, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(entropy, -(full.exp() * full).sum(-1), atol=1e-5, rtol=0)
    for got, want in zip(gradients(logp), gradients(expected), strict=True):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def test_logits_are_never_built_for_every_position(monkeypatch):
    """On a real vocabulary that tensor takes gigabytes, in forward and again in backward."""
    monkeypatch.setattr(logprobs, "POSITIONS_PER_CHUNK", 2)
    vocab, most = 48, 0  # unlike the hidden size, so only logits end in this dimension
    model, _ = load_policy(
        ModelConfig(toy=ToyModelConfig(vocab_size=vocab, hidden_size=32)), torch.device("cpu")
    )

    class LargestVocabTensor(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal most
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dim() == 3 and out.shape[-1] == vocab:
                most = max(most, out.shape[1])
            return out

    ids = torch.randint(1, vocab, (2, 3 + 8))
    with LargestVocabTensor():
        logp, _ = completion_logprobs(
            model, ids, torch.ones_like(ids), prompt_len=3, return_entropy=True
        )
        logp.sum().backward()
    assert most == 2
