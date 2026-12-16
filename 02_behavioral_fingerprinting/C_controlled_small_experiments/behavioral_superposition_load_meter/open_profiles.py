"""Exploratory development profiles on pinned open weights and synthetic prompts."""

import re
from typing import Any

import torch
from torch import Tensor

from meters import D, queries, slack, white


def load(repo: str, sha: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("only immutable checkpoint revisions")
    tokenizer_factory: Any = AutoTokenizer
    tok = tokenizer_factory.from_pretrained(repo, revision=sha, trust_remote_code=False)
    model: Any = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=sha,
        trust_remote_code=False,
        use_safetensors=True,
        weights_only=True,
        dtype=torch.float32,
    )
    return tok, model.eval().cuda()


def profile(repo: str, step: str, sha: str) -> dict[str, Any]:
    tok, model = load(repo, sha)
    head = model.get_output_embeddings().weight.detach()

    def token(word: str) -> int:
        ids = tok.encode(" " + word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(word)
        return int(ids[0])

    candidates = [
        token(w)
        for w in ["red", "blue", "green", "black", "white", "gold", "one", "two"]
    ]

    @torch.no_grad()
    def states(prompts: list[str]) -> Tensor:
        chunks = []
        for start in range(0, len(prompts), 64):
            rows = [
                tok.encode(s, add_special_tokens=False)
                for s in prompts[start : start + 64]
            ]
            # Right padding follows the gathered causal position.
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(r) for r in rows], batch_first=True
            ).cuda()
            hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state
            chunks.append(
                hidden[torch.arange(len(rows)), [len(r) - 1 for r in rows]].float()
            )
        return torch.cat(chunks)

    def prompt(bits: list[float]) -> str:
        return (
            "Code:" + "".join(" A" if b > 0 else " B" for b in bits) + ". The color is"
        )

    x = queries()
    pool = x[:128]
    flips = pool[:, None, :] * (1 - 2 * torch.eye(D))
    prompts = [prompt(v) for v in x[:1024].tolist()]
    h = states(prompts)
    readout = head[candidates].float().T
    y = (h @ readout).cpu().double()
    pert = (
        (states([prompt(v) for v in flips.flatten(0, 1).tolist()]) @ readout)
        .cpu()
        .double()
    )
    # Separate synthetic facts and background completions for the edit assay.
    names = ["Ada", "Ben", "Cal", "Dan", "Eve", "Fay", "Gus", "Hal"]
    facts = [
        f"Entry {i} for {names[i % 8]} in the north district has badge color"
        for i in range(128)
    ]
    facts[64:64] = [
        f"Entry {i} for {names[i % 8]} in the south district has badge color"
        for i in range(64)
    ]
    texts = [
        ("the sky is", "blue"),
        ("the grass is", "green"),
        ("the snow is", "white"),
        ("the night is", "black"),
    ]
    prompts = [f"Note {i} from {names[i % 8]}: " + texts[i % 4][0] for i in range(128)]
    labels = torch.tensor([token(texts[i % 4][1]) for i in range(128)], device="cuda")
    z = states(facts + prompts)
    edit = slack(z, z @ head.float().T, labels, candidates[0])
    info = white(h)
    return {
        "repo": repo,
        "step": step,
        "revision": sha,
        "white": info,
        "slack": edit,
        "y": y.tolist(),
        "pert": pert.reshape(128, D, -1).tolist(),
    }
