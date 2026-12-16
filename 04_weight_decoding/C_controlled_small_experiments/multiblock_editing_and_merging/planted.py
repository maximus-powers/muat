"""Six causal attention and MLP blocks with planted disjoint key capacity."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from weight_editing.loeo_attribution import attribute
from weight_editing.multiblock_allocator import calibrate, sequential


class Planted(nn.Module):
    """Read a source token into a blank query, then add only to the logit stream."""

    def __init__(self) -> None:
        super().__init__()
        self.down = nn.ModuleList(
            nn.Linear(12, 24, bias=False, dtype=torch.double) for _ in range(6)
        )
        for layer in self.down:
            nn.init.zeros_(layer.weight)

    def forward(self, source: Tensor) -> tuple[Tensor, list[Tensor]]:
        tokens = torch.stack([source, torch.zeros_like(source)], dim=1)
        logits = source.new_zeros(len(tokens), 2, 24)
        keys = []
        for i, layer in enumerate(self.down):
            # Uniform causal attention. Route eight shared and four private inputs.
            state = torch.cat((tokens, logits), dim=-1)
            q = torch.zeros_like(state[..., :1])
            routed = F.scaled_dot_product_attention(q, q, 2 * state, is_causal=True)
            start = 8 + 4 * i
            key = torch.cat(
                (routed[..., :8], routed[..., start : start + 4]), -1
            ).relu()
            keys.append(key[:, -1].T)
            logits = logits + layer(key)
        return logits[:, -1], keys


@torch.no_grad()
def benchmark() -> list[dict]:
    torch.manual_seed(119)
    model = Planted()
    eye = torch.eye(32, dtype=torch.double)
    anchors = eye[:8]
    subjects = eye[8:] + 0.125 * anchors.sum(0)
    _, protected = model(anchors)
    _, dev = model(torch.rand(12, 32, dtype=torch.double))
    blocks = [calibrate(a, k, 0) for a, k in zip(protected, dev, strict=True)]
    assert all(block.slack == 4 for block in blocks)
    _, keys = model(subjects)
    result = []
    for size in (4, 8, 16, 24):
        for count, method in ((1, "SingleBlock"), (6, "SequentialResidual-MultiBlock")):

            def evaluate(
                indices: tuple[int, ...], count: int = count, size: int = size
            ) -> tuple[list[bool], list[float]]:
                ids = list(indices)
                target = torch.eye(24, dtype=torch.double)[:, ids]
                updates = sequential(
                    blocks[:count], [key[:, ids] for key in keys[:count]], target, 1e-6
                )
                for layer in model.down:
                    layer.weight.zero_()
                for layer, update in zip(model.down, updates):
                    layer.weight.copy_(update)
                logits, _ = model(subjects[:size])
                # Class 24 is the incumbent, with constant score 0.5.
                scores = torch.cat((logits, logits.new_full((size, 1), 0.5)), dim=1)
                flips = scores.argmax(1) == torch.arange(size)
                return flips.tolist(), logits.diagonal().tolist()

            stats = attribute(size, evaluate)
            evaluate(tuple(range(size)))
            drift = model(anchors)[0].abs().max().item()
            result.append(
                {
                    "size": size,
                    "method": method,
                    "anchor_drift": drift,
                    "batch_flip_rate": stats.batch_flip_rate,
                    "loeo_causal_flip_rate": stats.loeo_causal_flip_rate,
                    "cross_edit_interference": stats.cross_edit_interference,
                }
            )
    return result
