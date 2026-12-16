"""Next-token statistics at fixed byte boundaries, with no answer keys."""

from collections.abc import Iterator
from typing import Any

import torch
from tokenizers import Tokenizer  # type: ignore[import-untyped]
from torch import Tensor

WIDTH = 4096


def vocabulary(tok: Tokenizer) -> dict[str, int]:
    """Decode after the boundary to preserve SentencePiece leading spaces."""
    prefix = tok.encode("Answer:", add_special_tokens=False).ids
    base = tok.decode(prefix)
    vocab: dict[str, int] = {}
    for i in range(tok.get_vocab_size(with_added_tokens=False)):
        raw = tok.id_to_token(i)
        if raw is None or raw.startswith("<0x"):
            continue
        decoded = tok.decode([*prefix, i])
        word = decoded[len(base) :]
        if (
            decoded.startswith(base)
            and word
            and word.isprintable()
            and "\ufffd" not in word
        ):
            vocab.setdefault(word, i)
    return vocab


def shared_words(vocabs: dict[str, dict[str, int]]) -> list[str]:
    """Favor low worst-case token IDs, breaking ties by UTF-8 text."""
    common = set.intersection(*(set(v) for v in vocabs.values()))
    if len(common) < WIDTH:
        raise ValueError(f"Only {len(common)} exact shared tokens")
    return sorted(common, key=lambda w: (max(v[w] for v in vocabs.values()), w))[:WIDTH]


def measures(
    logits: Tensor, letters: list[int], lexicon: list[int]
) -> dict[str, Tensor]:
    """One byte per letter. Only entropy conditions on the four choices."""
    logits = logits.float()
    choices = logits[:, letters]
    logp = choices - logits.logsumexp(dim=1, keepdim=True)
    conditional = choices.log_softmax(dim=1)
    dense = logits[:, lexicon]
    return dict(
        choice_log_probs=logp,
        byte_nll=-logp,
        prediction=choices.argmax(1),
        choice_entropy=-(conditional.exp() * conditional).sum(1),
        clr=dense - dense.mean(dim=1, keepdim=True),
    )


def batches(seqs: list[list[int]], limit: int) -> Iterator[list[int]]:
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end + 1 - start) * len(seqs[order[end]]) <= limit:
            end += 1
        yield order[start:end]
        start = end


def forward(
    model: Any, seqs: list[list[int]], indices: list[int], prose: bool
) -> Tensor:
    # All backbones are causal. Right padding follows every position we gather.
    rows = [seqs[i] for i in indices]
    width = max(map(len, rows))
    device = model.lm_head.weight.device
    tokens = torch.tensor(
        [row + [0] * (width - len(row)) for row in rows], device=device
    )
    h = model.base_model(input_ids=tokens, use_cache=False).last_hidden_state
    pos = [
        j * width + p
        for j, row in enumerate(rows)
        for p in (range(len(row) - 1) if prose else [len(row) - 1])
    ]
    selected = h.flatten(0, 1).index_select(0, torch.tensor(pos, device=device))
    result: Tensor = model.lm_head(selected).float()
    return result


@torch.inference_mode()
def collect(
    model: Any,
    tok: Tokenizer,
    vocab: dict[str, int],
    words: list[str],
    prompts: list[str],
    passages: list[str],
) -> dict[str, Tensor]:
    letters = [vocab[x] for x in "ABCD"]
    lexicon = [vocab[x] for x in words]
    seqs = [tok.encode(p, add_special_tokens=False).ids for p in prompts]
    for ids in seqs:
        base = tok.decode(ids)
        if not base.endswith("Answer:") or any(
            tok.decode([*ids, i]) != base + x
            for i, x in zip(letters, "ABCD", strict=True)
        ):
            raise ValueError("Answer changes prompt bytes")
    out: dict[str, Tensor] = {}
    done = 0
    for batch in batches(seqs, 4096 if model.config.model_type != "mamba" else 2048):
        logits = forward(model, seqs, batch, False)
        for name, t in measures(logits, letters, lexicon).items():
            if name not in out:
                out[name] = torch.empty((len(seqs), *t.shape[1:]), dtype=t.dtype)
            out[name][batch] = t.cpu()
        done += len(batch)
        if done // 100 != (done - len(batch)) // 100 or done == len(seqs):
            print("prompts", done, "of", len(seqs), flush=True)
    prose = [tok.encode(p, add_special_tokens=False).ids for p in passages]
    losses = [torch.empty(0) for _ in prose]
    for batch in batches(prose, 512):
        logits = forward(model, prose, batch, True)
        targets = torch.tensor(
            [i for j in batch for i in prose[j][1:]], device=logits.device
        )
        nll = torch.nn.functional.cross_entropy(logits, targets, reduction="none").cpu()
        for j, loss in zip(
            batch, torch.split(nll, [len(prose[j]) - 1 for j in batch]), strict=True
        ):
            losses[j] = loss
    out["anchor_token_nll"] = torch.cat(losses)
    out["anchor_offsets"] = torch.tensor([0, *map(len, losses)]).cumsum(0)
    out["anchor_mean_nll"] = torch.stack([t.mean() for t in losses])
    out["lexicon_ids"] = torch.tensor(lexicon)
    out["choice_ids"] = torch.tensor(letters)
    if not all(torch.isfinite(t).all() for t in out.values()):
        raise ValueError("Non-finite capture")
    return out


def validate(data: dict[str, Tensor], n: int, lengths: list[int]) -> None:
    """Check the layout and internal consistency before aggregating any scores."""
    shapes = {
        "byte_nll": (n, 4),
        "choice_log_probs": (n, 4),
        "prediction": (n,),
        "choice_entropy": (n,),
        "clr": (n, WIDTH),
        "lexicon_ids": (WIDTH,),
        "choice_ids": (4,),
        "anchor_mean_nll": (len(lengths),),
        "anchor_offsets": (len(lengths) + 1,),
        "anchor_token_nll": (sum(lengths),),
    }
    if {k: tuple(t.shape) for k, t in data.items()} != shapes or not all(
        torch.isfinite(t).all() for t in data.values()
    ):
        raise ValueError("Malformed or non-finite capture")
    if (
        not torch.equal(data["anchor_offsets"].diff(), torch.tensor(lengths))
        or data["anchor_offsets"][0] != 0
    ):
        raise ValueError("Wrong anchor offsets")
    token_losses = torch.split(data["anchor_token_nll"], lengths)
    torch.testing.assert_close(
        data["anchor_mean_nll"], torch.stack([x.mean() for x in token_losses])
    )
    logp = data["choice_log_probs"]
    torch.testing.assert_close(data["byte_nll"], -logp)
    conditional = logp.log_softmax(dim=1)
    torch.testing.assert_close(
        data["choice_entropy"], -(conditional.exp() * conditional).sum(1)
    )
    if (
        not torch.equal(data["prediction"], logp.argmax(1))
        or logp.logsumexp(1).max() > 1e-5
        or data["clr"].mean(1).abs().max() > 1e-4
    ):
        raise ValueError("Inconsistent decision observables")
