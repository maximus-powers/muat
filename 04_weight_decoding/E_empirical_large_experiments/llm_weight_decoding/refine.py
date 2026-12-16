"""Behavioral refinement of the closed-form decoder.

Only the coefficients of the `M` strongest atoms per tensor stay trainable;
the contribution of every other atom is frozen into a base delta at the
closed-form solution. The live weights are materialised with the same rule as
the export:

    W_g = (W0_g.float() + delta_g).to(bfloat16),
    delta_g = base_g + sum_m alpha_{g,m}(b) * E_{g,m}

Loss on `D_fit` only: domain-routed best-teacher KL plus anchor-retention KL,
both on response tokens from top-k teacher caches. Each batch is processed in
microbatches with exact token-weighted gradient accumulation and activation
checkpointing, so peak memory stays far below the A100-80GB limit.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn

from .decoder import FeatureScale
from .probes import IGNORE, slice_teacher, sparse_topk_kl


class AtomMaterializer(nn.Module):
    """Holds frozen anchor, base and atoms as buffers; trains `A_top`.

    `dtype` is the storage and output dtype (BF16 for the experiment; tests
    use FP64 to check exact gradient identities).
    """

    def __init__(
        self,
        names: Sequence[str],
        anchor: Callable[[str], torch.Tensor],
        atoms: Callable[[str], torch.Tensor],
        A_full: torch.Tensor,
        scale: FeatureScale,
        b_target: torch.Tensor,
        *,
        top_m: int = 8,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.names = list(names)
        self.out_dtype = dtype
        self.scale = scale
        self.register_buffer("b_target", b_target.to(torch.float64))
        z = scale(b_target.unsqueeze(0))[0]
        alpha = torch.einsum("gkp,p->gk", A_full.to(torch.float64), z)
        tops, a_top = [], []
        for g, name in enumerate(self.names):
            atom = atoms(name)  # [K, ...], streamed one tensor at a time
            norms = atom.reshape(atom.shape[0], -1).float().norm(dim=1).cpu()
            energy = alpha[g].abs() * norms
            top = torch.topk(energy, min(top_m, atom.shape[0])).indices.sort().values
            rest = [k for k in range(atom.shape[0]) if k not in set(top.tolist())]
            base = torch.zeros(atom.shape[1:], dtype=torch.float32, device=atom.device)
            for k in rest:
                base += float(alpha[g, k]) * atom[k].float()
            key = self._key(g)
            self.register_buffer(
                f"w0_{key}", anchor(name).to(device=atom.device, dtype=dtype)
            )
            self.register_buffer(f"base_{key}", base)
            self.register_buffer(f"atoms_{key}", atom[top].to(dtype))
            tops.append(top)
            a_top.append(A_full[g][top])
            del atom
        self.top_index = [t.tolist() for t in tops]
        self.A_top = nn.Parameter(torch.stack(a_top).to(torch.float32))

    @staticmethod
    def _key(g: int) -> str:
        return f"t{g}"

    def alphas(self) -> torch.Tensor:
        z = self.scale(self.b_target.unsqueeze(0))[0].to(self.A_top.dtype)
        return torch.einsum("gmp,p->gm", self.A_top, z.to(self.A_top.device))

    def delta(self, g: int, alpha_g: torch.Tensor | None = None) -> torch.Tensor:
        key = self._key(g)
        atoms = getattr(self, f"atoms_{key}")
        a = self.alphas()[g] if alpha_g is None else alpha_g
        # The einsum runs on the BF16 atom buffer so autograd keeps a reference
        # to it rather than an FP32 copy; the sum is then added in FP32.
        a = a.to(device=atoms.device, dtype=atoms.dtype)
        mix = torch.einsum("m,m...->...", a, atoms).float()
        return getattr(self, f"base_{key}") + mix

    def forward(self) -> dict[str, torch.Tensor]:
        alpha = self.alphas()
        out = {}
        for g, name in enumerate(self.names):
            w0 = getattr(self, f"w0_{self._key(g)}")
            out[name] = (w0.float() + self.delta(g, alpha[g])).to(self.out_dtype)
        return out

    @torch.no_grad()
    def final_deltas(self) -> dict[str, torch.Tensor]:
        alpha = self.alphas()
        return {n: self.delta(g, alpha[g]).cpu() for g, n in enumerate(self.names)}


def batch_gradient(
    materializer: AtomMaterializer,
    model: nn.Module,
    batch: dict[str, object],
    *,
    weight: float = 1.0,
    microbatch_size: int = 2,
) -> tuple[float, int]:
    """Accumulate the exact full-batch gradient of `weight * KL` into `A_top`.

    The batch KL is a mean over its response tokens, so each microbatch adds
    `KL_mb * n_mb / n_batch`; the sum of microbatch gradients equals the
    full-batch gradient. The edited weights are built once and swapped into
    the model for the whole step, so activation checkpointing recomputes with
    the edited weights, not the anchor's. Returns the batch loss and the
    number of supervised tokens.
    """
    from torch.nn.utils.stateless import _reparametrize_module

    device = next(model.parameters()).device
    labels = batch["labels"].to(device)
    n_total = int(batch["teacher"]["n_tokens"])
    if n_total <= 0:
        raise ValueError("batch has no supervised response tokens")
    rows = labels.shape[0]
    starts = list(range(0, rows, max(1, microbatch_size)))
    weights = materializer()
    total = 0.0
    seen = 0
    with _reparametrize_module(model, weights, strict=False):
        for k, r0 in enumerate(starts):
            r1 = min(rows, r0 + microbatch_size)
            mb_labels = labels[r0:r1]
            if int((mb_labels[:, 1:] != IGNORE).sum()) == 0:
                continue
            logits = model(
                input_ids=batch["input_ids"][r0:r1].to(device),
                attention_mask=batch["attention_mask"][r0:r1].to(device),
                use_cache=False,
            ).logits
            cache = slice_teacher(batch["teacher"], labels, r0, r1)
            kl, n_tok = sparse_topk_kl(logits, mb_labels, cache)
            loss = kl * (weight * n_tok / n_total)
            del logits
            loss.backward(retain_graph=k < len(starts) - 1)
            total += float(loss)
            seen += n_tok
    del weights
    if seen != n_total:
        raise RuntimeError(f"microbatches saw {seen} of {n_total} tokens")
    return total, n_total


def refine(
    materializer: AtomMaterializer,
    model: nn.Module,
    batches: Sequence[dict[str, object]],
    *,
    steps: int = 400,
    lr: float = 1e-3,
    retention_weight: float = 0.5,
    microbatch_size: int = 2,
) -> dict[str, object]:
    """Adam on `A_top`. Each batch carries `kind` in {routed, retention}.

    Gradients are accumulated over microbatches (exact full-batch update)
    with activation checkpointing on; the model's checkpointing and
    train/eval state are restored afterwards. Returns the loss trace and the
    supervised response-token counts.
    """
    if steps < 400:
        raise ValueError("refinement uses at least 400 steps")
    if not batches:
        raise ValueError("no fit batches")
    for p in model.parameters():
        p.requires_grad_(False)
    was_training = model.training
    ckpt_on = getattr(model, "is_gradient_checkpointing", False)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.train()  # checkpointing is only active in train mode; no dropout
    opt = torch.optim.Adam([materializer.A_top], lr=lr)
    trace: list[float] = []
    tokens = {"routed": 0, "retention": 0}
    try:
        for step in range(steps):
            batch = batches[step % len(batches)]
            kind = str(batch["kind"])
            opt.zero_grad(set_to_none=True)
            loss, n_tok = batch_gradient(
                materializer, model, batch,
                weight=1.0 if kind == "routed" else retention_weight,
                microbatch_size=microbatch_size,
            )
            opt.step()
            trace.append(loss)
            tokens[kind] += n_tok
    finally:
        if hasattr(model, "gradient_checkpointing_disable") and not ckpt_on:
            model.gradient_checkpointing_disable()
        model.train(was_training)
    if min(tokens.values()) == 0:
        raise RuntimeError(f"a loss term never saw response tokens: {tokens}")
    return {"loss_trace": trace, "supervised_tokens": tokens, "steps": steps,
            "microbatch_size": microbatch_size}
