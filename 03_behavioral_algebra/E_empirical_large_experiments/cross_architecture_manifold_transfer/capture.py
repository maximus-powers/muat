"""Native causal likelihoods of complete content strings. Right padding is causal."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.nn import functional as F

from panel import SEEDS, Item, development
from revisions import NAMES, TYPES
from sources import STATE

STEPS = (4, 12, 20)
BANK = STATE / "open"


@dataclass(frozen=True)
class Span:
    ids: list[int]
    start: int
    length: int


def span(tok: Any, prefix: str, s: str) -> Span:
    before = tok.encode(prefix, add_special_tokens=False)
    both = tok.encode(prefix + s, add_special_tokens=False)
    if (
        not before
        or both[: len(before)] != before
        or tok.decode(both[len(before) :], clean_up_tokenization_spaces=False).encode()
        != s.encode()
        or tok.decode(before, clean_up_tokenization_spaces=False) != prefix
    ):
        raise ValueError("nonexact UTF-8 boundary")
    return Span(both, len(before), len(s.encode()))


def encode(tok: Any, rows: list[Item], orbit: bool = False) -> list[Span]:
    return [span(tok, item.prefix(orbit), s) for item in rows for s in item.choices]


def scores(model: Any, batch: list[Span]) -> Tensor:
    width = max(len(s.ids) for s in batch)
    ids = torch.tensor(
        [s.ids + [0] * (width - len(s.ids)) for s in batch], device="cuda"
    )
    positions = [
        (i, j) for i, s in enumerate(batch) for j in range(s.start, len(s.ids))
    ]
    i, j = torch.tensor(positions, device="cuda").T
    hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state
    logits = model.get_output_embeddings()(hidden[i, j - 1]).float()
    nll = F.cross_entropy(logits, ids[i, j], reduction="none")
    sums = torch.zeros(len(batch), device="cuda", dtype=torch.double).index_add(
        0, i, -nll.double()
    )
    return sums / torch.tensor([s.length for s in batch], device="cuda")


@torch.no_grad()
def measure(model: Any, spans: list[Span]) -> Tensor:
    model.eval()
    pieces = [scores(model, spans[i : i + 64]).cpu() for i in range(0, len(spans), 64)]
    values = torch.cat(pieces).reshape(-1, 4)
    if not values.isfinite().all():
        raise ValueError("nonfinite scores")
    return values


def native(index: int) -> tuple[Any, Any, Any]:
    if index not in range(3):
        from gate import require_claim

        require_claim()
    import transformers

    AutoTokenizer: Any = transformers.AutoTokenizer
    AutoModelForCausalLM: Any = transformers.AutoModelForCausalLM

    name = NAMES[index]
    spec = json.loads(Path("models.json").read_text())[name]
    sha = spec["revision"]
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError("unpinned model")
    tok = AutoTokenizer.from_pretrained(name, revision=sha, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        revision=sha,
        trust_remote_code=False,
        use_safetensors=True,
        weights_only=True,
        dtype=torch.float32,
    ).cuda()
    if (
        model.config.model_type != TYPES[index]
        or model.__class__.__name__ != spec["architecture"]
    ):
        raise ValueError("unexpected architecture")
    model.requires_grad_(False)
    block = model.base_model.layers[-1]
    block.requires_grad_(True)
    return tok, model, block


def adapt(
    index: int, domain: int, parts: dict[str, list[Item]], folder: Path
) -> dict[str, Any]:
    tok, model, block = native(index)
    initial = {k: v.detach().clone() for k, v in block.state_dict().items()}
    rows = [i for i in parts["train"] if i.domain == domain]
    training = [span(tok, i.prefix(), i.choices[i.gold]) for i in rows]
    queries = {k: encode(tok, v) for k, v in parts.items() if k != "train"}
    target = "validation" if index < 3 else "heldout"
    orbit = encode(tok, parts[target], True)
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = Random(seed)
        block.load_state_dict(initial)
        opt = torch.optim.AdamW(block.parameters(), lr=0.0001)
        captures: dict[str, Tensor] = {}
        for update in range(1, STEPS[-1] + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = -scores(model, rng.sample(training, 12)).mean()
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(
                block.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if update in STEPS:
                prefix = str(STEPS.index(update))
                for key, batch in queries.items():
                    captures[key + prefix] = measure(model, batch)
        captures["orbit"] = measure(model, orbit)
        for name, data in (("capture", captures), ("block", block.state_dict())):
            file = folder / f"{seed}-{name}.safetensors"
            save_file(data, str(file))
            hashes[file.name] = sha256(file.read_bytes()).hexdigest()
    return {
        "model": NAMES[index],
        "domain": domain,
        "seeds": list(SEEDS),
        "updates": list(STEPS),
        "sha256": hashes,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "tokenizer": sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
    }


def open_job(index: int, domain: int) -> dict[str, Any]:
    if index not in range(3) or domain not in range(6):
        raise ValueError("open transformers only")
    return adapt(index, domain, development(), BANK / f"{index}-{domain}")


def late_open(index: int, items: list[Item]) -> tuple[Tensor, Tensor]:
    tok, model, block = native(index)
    a, b = encode(tok, items), encode(tok, items, True)
    raw, orbit = [], []
    for domain in range(6):
        for seed in SEEDS:
            block.load_state_dict(
                load_file(str(BANK / f"{index}-{domain}" / f"{seed}-block.safetensors"))
            )
            raw.append(measure(model, a))
            orbit.append(measure(model, b))
    return torch.stack(raw, 1), torch.stack(orbit, 1)
