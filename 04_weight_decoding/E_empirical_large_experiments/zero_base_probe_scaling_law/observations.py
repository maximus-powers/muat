"""Probe selection and export. Only returned coordinates cross the teacher boundary."""

from typing import NamedTuple

import torch
from torch import Tensor

from corpus import OPTIONS, Batch, V, sha
from network import Transformer


class Bank(NamedTuple):
    x: Tensor
    ids: Tensor
    values: Tensor

    def digest(self) -> str:
        return sha(
            "".join(sha(t.contiguous().numpy().tobytes()) for t in self).encode()
        )


def choices(probe: Batch) -> Tensor:
    ids = torch.tensor([list(s) for s in OPTIONS] + [list(b" eta")])[probe.kind]
    alphabet = torch.tensor(list(b" etaoinshrdlucmfwypvbgkqjxz.,()_"))
    pick = (
        torch.rand(
            (len(ids), len(alphabet)), generator=torch.Generator().manual_seed(313)
        )
        .topk(4)
        .indices
    )
    ids[probe.kind == 4] = alphabet[pick[probe.kind == 4]]
    return ids


@torch.no_grad()
def branches(
    x: Tensor, kind: Tensor, anchor: Transformer, blocked: set[bytes]
) -> Tensor:
    """Select siblings by disagreement of the anchor readout Jacobian with the trunk."""
    rng = torch.Generator().manual_seed(1907)
    result = []
    pool = [(kind == k).nonzero().flatten() for k in range(5)]
    donors = torch.empty((len(x) // 2, 8), dtype=torch.long)
    for k, choices in enumerate(pool):
        mask = kind[::2] == k
        donors[mask] = choices[
            torch.randint(len(choices), (int(mask.sum()), 8), generator=rng)
        ]
    for j in range(0, len(x), 128):
        pair = x[j : j + 128]
        trunk = pair[::2]
        candidates = trunk[:, None].repeat(1, 8, 1)
        candidates[:, :, 16:] = x[donors[j // 2 : j // 2 + len(trunk)], 16:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = (
                anchor.features(candidates.flatten(0, 1).cuda())
                .float()[:, -1]
                .view(len(trunk), 8, -1)
            )
            base = anchor.features(trunk.cuda()).float()[:, 15]
            score = (h - base[:, None]).square().sum(-1)
        order = score.argsort(1, descending=True).cpu()
        for options, idx in zip(candidates, order, strict=True):
            count = 0
            for row in options[idx]:
                key = bytes(row.tolist())
                if key in blocked:
                    continue
                blocked.add(key)
                result.append(row)
                count += 1
                if count == 2:
                    break
            if count != 2:
                raise ValueError("insufficient distinct branches")
    return torch.stack(result)


@torch.no_grad()
def observe(m: Transformer, x: Tensor, options: Tensor | None = None) -> Bank:
    values = []
    ids = []
    for start in range(0, len(x), 256):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = m(x[start : start + 256].cuda()).float()
        if options is None:
            y, index = z.topk(64)
        else:
            index = options[start : start + 256, None].cuda()
            y = z[:, -1:].gather(-1, index)
        ids.append(index.short().cpu())
        values.append((y - y.mean(-1, keepdim=True)).half().cpu())
    return Bank(x, torch.cat(ids), torch.cat(values))


def target(ids: Tensor, v: Tensor) -> Tensor:
    sparse = ids.size(-1) == 4
    v = v.float()
    fill = v.new_zeros((*v.shape[:-1], 1)) if sparse else v.amin(-1, keepdim=True) - 2
    z = fill.expand(*v.shape[:-1], V).clone().scatter_(-1, ids.long(), v.float())
    return z - z.mean(-1, keepdim=True)
