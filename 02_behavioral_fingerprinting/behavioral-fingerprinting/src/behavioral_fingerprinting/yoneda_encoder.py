"""Shared permutation-equivariant set encoder and training-fold objectives."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .rosetta_probes import BANK_VERSION, SEED

if TYPE_CHECKING:
    from torch import Tensor

try:
    import torch
    from torch import nn
except ModuleNotFoundError:
    nn = None  # type: ignore[assignment]

MODES = ("dual", "relational_only", "absolute_only")


if TYPE_CHECKING:
    ModuleBase = nn.Module
else:
    ModuleBase = nn.Module if nn else object


class YonedaEncoder(ModuleBase):
    def __init__(self, mode: str = "dual"):
        super().__init__()
        if nn is None:
            raise ImportError("Install torch to run YonedaEncoder")
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.projection = nn.Linear(64, 128)
        self.identity = nn.Embedding(256, 128)
        layer = nn.TransformerEncoderLayer(
            128, 4, 256, dropout=0, activation="gelu", norm_first=True, batch_first=True
        )
        self.trunk = nn.TransformerEncoder(
            layer, 2, norm=nn.LayerNorm(128), enable_nested_tensor=False
        )

    def forward(
        self, tokens: Tensor, anchor_ids: Tensor, mode: str | None = None
    ) -> tuple[Tensor, Tensor]:
        mode = self.mode if mode is None else mode
        if mode not in MODES or tokens.shape != (*anchor_ids.shape, 64):
            raise ValueError("Expected mode and aligned [batch, anchors, 64] tokens")
        if mode != "dual":
            tokens = tokens.clone()
            channels = slice(48, None) if mode == "relational_only" else slice(48)
            tokens[..., channels] = 0
        x = self.projection(tokens) + self.identity(anchor_ids)
        z = self.trunk(x)
        pooled = nn.functional.normalize(z.mean(1), dim=-1) * 128**0.5
        return pooled, z

    encode = forward


def fit_yoneda_trunk_train_only(
    tokens: Tensor,
    anchor_ids: Tensor,
    train_families: Sequence[str],
    held_out_families: Sequence[str],
    capabilities: Tensor | None = None,
    *,
    steps: int = 24,
    seed: int = SEED,
    mode: str = "dual",
    capability_mask: Tensor | None = None,
) -> YonedaEncoder:
    """Supply training rows only. Mask non-generative rows for the outcome loss."""
    if set(train_families).intersection(held_out_families):
        raise AssertionError("Held-out family in training data")
    if len(tokens) != len(train_families) or not torch.isfinite(tokens).all():
        raise ValueError("Expected finite training rows matching families")
    if tokens.size(1) < 4 or not len(tokens) or steps < 1:
        raise ValueError("Insufficient training data")
    if capabilities is not None and not torch.isfinite(capabilities).all():
        raise ValueError("Nonfinite training targets")
    labels = sorted(set(train_families))
    y = anchor_ids.new_tensor([labels.index(name) for name in train_families])
    device = tokens.device
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = YonedaEncoder(mode).to(device)
        predict = nn.Linear(128, 64).to(device)
        lineage = nn.Linear(128, len(labels)).to(device)
        capability = nn.Linear(128, 1).to(device)
        modules = nn.ModuleList([model, predict, lineage, capability])
        optimizer = torch.optim.AdamW(modules.parameters(), lr=0.001)
        for _ in range(steps):
            batch = torch.randperm(len(tokens))[:16].to(device)
            width = min(64, tokens.size(1) // 2)
            order = torch.randperm(tokens.size(1)).to(device)
            a, b = order[:width], order[-width:]
            view = tokens[batch][:, a].clone()
            masked = max(1, width // 4)
            target = view[:, :masked].clone()
            view[:, :masked] = 0
            ids = anchor_ids[batch]
            global_a, states = model(view, ids[:, a])
            global_b, _ = model(tokens[batch][:, b], ids[:, b])
            loss = (global_a - global_b).square().mean()
            recon = predict(states[:, :masked])
            cols = {
                "dual": slice(None),
                "relational_only": slice(48),
                "absolute_only": slice(48, None),
            }[mode]
            loss += nn.functional.smooth_l1_loss(recon[..., cols], target[..., cols])
            loss += nn.functional.cross_entropy(lineage(global_b), y[batch])
            if capabilities is not None:
                error = capability(global_b).flatten() - capabilities[batch]
                if capability_mask is not None:
                    error = error * capability_mask[batch]
                loss += error.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def save_yoneda_trunk(model: YonedaEncoder, path: str | Path) -> None:
    from safetensors.torch import save_file

    meta = {"mode": model.mode, "bank": BANK_VERSION}
    save_file(model.state_dict(), str(path), metadata=meta)


def load_yoneda_trunk(path: str | Path) -> YonedaEncoder:
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as handle:
        meta = handle.metadata()
    if not meta or meta.get("bank") != BANK_VERSION:
        raise ValueError("Incompatible Yoneda checkpoint")
    model = YonedaEncoder(meta["mode"])
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval()
