"""Matched output-head fitting with a shared frozen backbone and anchor gate."""

import json
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.nn import functional as F

from methods import clamp, guarded, local_tokens, perplexity, purify
from problems import rows
from resources import CLAIM, STATE, digest, write

FIT = slice(192, 448)
RANK = 16
LIMIT_SECONDS = 10
COMBINED = "orbit_and_verifier_clamped_compile"
UNFILTERED = "unfiltered_self_distillation"
RFT = "matched_lora_rft"


def accepted_pairs() -> Tensor:
    mask = load_file(STATE / "branches.safetensors")["accepted"]
    if (
        mask.shape != (256, 4)
        or mask.dtype != torch.bool
        or not torch.all(mask.sum(1) == 1)
    ):
        raise ValueError("Invalid branch mask")
    pairs = [
        [p.orbit, p.form, p.prompt, p.choices[k]]
        for p, k in zip(
            rows("fit_unlabeled"), mask.long().argmax(1).tolist(), strict=True
        )
    ]
    if pairs != json.loads((STATE / "pairs.json").read_text()):
        raise ValueError("Verified training pairs differ")
    return mask


def fit_tokens(s: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    lengths = s["lengths"]
    branch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    idx = torch.where((branch >= 4 * FIT.start) & (branch < 4 * FIT.stop))[0]
    return idx, branch[idx] - 4 * FIT.start


def ridge(s: dict[str, Tensor], residual: Tensor) -> Tensor:
    """Fit dense prefix changes and sparse targets on all four candidate paths."""
    idx, branch = fit_tokens(s)
    h = s["hidden"][idx].float()
    root = s["hidden"][s["starts"][FIT]].float()
    dense = F.pad(residual[:, 4:], (0, len(s["ids"]) - 4096))
    # Each path shares its desired log-ratio change over its native tokens.
    values = residual[:, :4].flatten()[branch] / s["lengths"][branch + 4 * FIT.start]
    rhs = dense.T @ root
    rhs.index_add_(0, local_tokens(s)[idx], h * values[:, None])
    gram = h.T @ h + root.T @ root
    gram.diagonal().add_(0.01 * gram.diagonal().mean())
    delta: Tensor = torch.linalg.solve(gram, rhs.T).T
    _, vectors = torch.linalg.eigh(delta.T @ delta)
    basis = vectors[:, -RANK:]
    update: Tensor = (delta @ basis) @ basis.T
    return update


def lora(s: dict[str, Tensor], mask: Tensor) -> Tensor:
    """One full-batch AdamW step on all and only the accepted continuation tokens."""
    idx, branch = fit_tokens(s)
    idx = idx[mask.flatten()[branch]]
    h = s["hidden"][idx].float()
    y = local_tokens(s)[idx]
    head = s["head"].float()
    a = torch.nn.Parameter(torch.empty(RANK, head.shape[1]))
    torch.nn.init.kaiming_uniform_(
        a, a=5**0.5, generator=torch.Generator().manual_seed(322)
    )
    b = torch.nn.Parameter(torch.zeros(len(head), RANK))
    optimizer = torch.optim.AdamW([a, b], lr=0.001, weight_decay=0.0)
    # The frozen complement is one exact log-partition bucket for this CE.
    z = h @ head.T + (h @ a.T) @ b.T
    loss = F.cross_entropy(torch.cat([z, s["tail"][idx, None]], 1), y)
    torch.autograd.backward(loss)
    optimizer.step()
    return b.detach() @ a.detach()


def fit_native(
    s: dict[str, Tensor], own: Tensor, targets: dict[str, Tensor]
) -> dict[str, dict[str, float]]:
    if CLAIM.exists():
        raise PermissionError("Development only")
    mask = accepted_pairs()
    targets[UNFILTERED] = purify(own)
    targets["self_verifier"] = clamp(own, mask)
    targets[COMBINED] = purify(clamp(own, mask))
    ids = s["ids"]
    base = perplexity(s, ids, torch.zeros_like(s["head"]))
    details = {"small": {"ppl": base, "ppl_ratio": 1.0}}
    elapsed = {}
    for name in [*targets, RFT]:
        start = perf_counter()
        delta = lora(s, mask) if name == RFT else ridge(s, targets[name] - own)
        elapsed[name] = perf_counter() - start
        if elapsed[name] > LIMIT_SECONDS:
            raise TimeoutError(name)
        update, ppl, scale = guarded(s, ids, delta, base)
        patch = (s["head"].float() + update).to(s["head"].dtype)
        if torch.equal(patch, s["head"]):
            raise ValueError("Empty patch")
        save_file({"rows": patch, "ids": ids}, STATE / f"{name}.safetensors")
        details[name] = {"ppl": ppl, "ppl_ratio": ppl / base, "scale": scale}
    write(
        STATE / "budget.json",
        {
            "rank": RANK,
            "steps": 1,
            "seconds_cap": LIMIT_SECONDS,
            "elapsed_seconds": elapsed,
            "pairs_sha256": digest(STATE / "pairs.json"),
            "pairs": 256,
            "anchor_passages": 64,
            "verified_methods": [COMBINED, RFT, "self_verifier"],
        },
    )
    return details


def compile_all() -> None:
    from analysis_run import DONORS, coordinates, shuffled, targets
    from resources import PINS, disk

    torch.set_num_threads(4)
    if CLAIM.exists():
        raise PermissionError("Development only")
    disk(155 * 1024**2)
    s = load_file(STATE / "small.safetensors")
    raw = {k: coordinates(load_file(STATE / f"{k}.safetensors"))[FIT] for k in PINS}
    changes = targets(raw, shuffled([256]))
    train = {
        k.replace("target_", "merged_"): v
        for k, v in changes.items()
        if k.startswith("target_small_")
    }
    for donor in DONORS:
        train[f"purified_{donor}"] = purify(
            changes[f"target_small_{donor}_compact_anchor_transport"]
        )
    write(STATE / "native.json", fit_native(s, raw["small"], train))


if __name__ == "__main__":
    compile_all()
