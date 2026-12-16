"""Teacher-forced byte scores on an immutable development panel."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NamedTuple

import torch
from safetensors.torch import save_file
from torch import Tensor, nn

from panel import Query, development, digest

ROOT = Path(__file__).resolve().parent
STATE = Path("/vol/refinement_state") / ROOT.name
HUB = Path("/vol/hf_cache/hub")
CLAIM = STATE.parent / "unseal_claims" / (ROOT.name + ".lock")
PINS: dict[str, str] = json.loads((ROOT / "revisions.json").read_text())
OPEN = (
    "coder",
    "math",
    "instruct",
    "tiny",
    "small",
    "middle",
    "large",
    "low",
    "medium",
    "high",
)
SPECIALISTS = OPEN[:4]
NAMES = dict(zip((*OPEN, "observed_7b"), PINS, strict=True))


def sealed() -> None:
    if (
        any(CLAIM.parent.glob(ROOT.name + "*"))
        or (HUB / "models--Qwen--Qwen2.5-7B").exists()
    ):
        raise PermissionError("Development requires an intact seal")
    if NAMES["observed_7b"] != "Qwen/Qwen2.5-7B" or not all(
        re.fullmatch("[0-9a-f]{40}", v) for v in PINS.values()
    ):
        raise ValueError("Invalid model revisions")


def measure(name: str, queries: list[Query], *, authorized: bool = False) -> Tensor:

    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = NAMES[name]
    endpoint = repo == "Qwen/Qwen2.5-7B"
    if endpoint and not (authorized and CLAIM.is_file()):
        raise PermissionError("Sealed checkpoint")

    tok = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        repo,
        revision=PINS[repo],
        trust_remote_code=False,
        cache_dir=str(HUB),
        local_files_only=not endpoint,
    )
    panel = batches(tok, queries)
    net = (
        AutoModelForCausalLM.from_pretrained(  # type: ignore[call-arg]
            repo,
            revision=PINS[repo],
            trust_remote_code=False,
            cache_dir=str(HUB),
            local_files_only=not endpoint,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
        )
        .eval()
        .cuda()
    )
    with torch.inference_mode():
        return emit(net, panel)[1].softmax(-1)


class Batch(NamedTuple):
    ids: Tensor
    row: Tensor
    pos: Tensor
    labels: Tensor
    lengths: Tensor
    order: Tensor


def batches(tok: Any, queries: list[Query], size: int = 24) -> list[Batch]:
    pairs = [(q.prompt, c) for q in queries for c in q.choices]
    data = []
    for idx, (p, c) in enumerate(pairs):
        prefix = tok.encode(p, add_special_tokens=False)
        suffix = tok.encode(c, add_special_tokens=False)
        if tok.__class__.__name__.startswith("Llama"):
            # SentencePiece adds a space at the start of an independent sequence.
            suffix = tok.encode("X" + c, add_special_tokens=False)[
                len(tok.encode("X", add_special_tokens=False)) :
            ]
        if tok.decode(prefix + suffix, clean_up_tokenization_spaces=False) != p + c:
            raise ValueError(("token boundary", p, c, tok.decode(prefix + suffix)))
        data.append((prefix + suffix, len(prefix), len(c.encode()), idx))
    data.sort(key=lambda x: len(x[0]))
    result = []

    def tensor(xs: list[int]) -> Tensor:
        return torch.tensor(xs, device="cuda")

    for start in range(0, len(data), size):
        group = data[start : start + size]
        width = max(len(x[0]) for x in group) - 1
        ids = torch.tensor(
            [x[:-1] + [0] * (width - len(x) + 1) for x, _, _, _ in group], device="cuda"
        )
        rows = [i for i, (x, k, _, _) in enumerate(group) for _ in x[k:]]
        result.append(
            Batch(
                ids,
                tensor(rows),
                tensor([j - 1 for x, k, _, _ in group for j in range(k, len(x))]),
                tensor([v for x, k, _, _ in group for v in x[k:]]),
                tensor([l for _, _, l, _ in group]),
                tensor([i for _, _, _, i in group]),
            )
        )
    return result


def totals(net: Any, h: Tensor, b: Batch) -> Tensor:
    logits = net.get_output_embeddings()(h[b.row, b.pos])
    values = -nn.functional.cross_entropy(logits.float(), b.labels, reduction="none")
    if torch.is_inference_mode_enabled():
        # Each token occupies a distinct position. Reduce rows in fixed order
        # during single-use scoring, avoiding concurrent additions to one cell.
        matrix = values.new_zeros(b.ids.shape)
        matrix[b.row, b.pos] = values
        return matrix.sum(1)
    return values.new_zeros(len(b.ids)).scatter_add_(0, b.row, values)


def hidden(net: Any, b: Batch) -> Tensor:
    return net.base_model(b.ids, use_cache=False).last_hidden_state  # type: ignore[no-any-return]


@torch.no_grad()
def emit(net: Any, panel: list[Batch]) -> Tensor:
    scores = [totals(net, hidden(net, b), b) for b in panel]
    order = torch.cat([b.order for b in panel]).argsort()
    total = torch.cat(scores)[order].double()
    lengths = torch.cat([b.lengths for b in panel])[order]
    return torch.stack([total, total / lengths]).reshape(2, -1, 4).cpu()


def main() -> None:
    sealed()
    STATE.mkdir(exist_ok=True, parents=True)
    panel = development()
    queries = [x.query for items in panel.values() for x in items]
    if len({q.prompt for q in queries}) != 750:
        raise ValueError("Duplicate development prompt")
    for name in OPEN:
        sealed()
        path = STATE / (name + ".safetensors")
        if path.exists():
            raise FileExistsError(path)
        q = measure(name, queries)
        save_file(
            {"q": q},
            str(path),
            metadata={"queries": digest(repr(queries)), "revision": PINS[NAMES[name]]},
        )
        print(name, len(q), flush=True)
    sealed()


if __name__ == "__main__":
    main()
