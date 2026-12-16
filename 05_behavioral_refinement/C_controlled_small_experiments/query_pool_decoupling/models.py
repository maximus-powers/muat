"""Fixed-width set conditioning for the package's single-fingerprint API."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from behavioral_refinement import (
    AnytimeResidualStream,
    DualStateWeightRefiner,
    OneShotParallelStreamDecoder,
    RefinementBlock,
    RefinerConfig,
    active_parameter_count,
    allocated_parameter_count,
    match_parameter_count,
    rematerialized_refiner_anytime_loss,
    rollout_refiner_blocks,
)
from torch import Tensor, nn

from .data import SEED


class ProbeSetProjector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(266, 256)
        self.output = nn.Linear(256, 256)
        self.requires_grad_(False)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        values: Tensor = self.output(F.silu(self.input(torch.cat((x, y), -1))))
        return values.mean(-2, keepdim=True)


class PanelStream(AnytimeResidualStream):
    """Represent a panel by one observation, retaining all rows for recurrent reads.

    The package checks a common target width on probe and fit paths. Only
    the first ten fit columns carry logits. The singleton batch axis on fit
    state keeps it distinguishable even when row counts coincide.
    """

    def __init__(
        self,
        receiver: AnytimeResidualStream,
        projector: ProbeSetProjector,
        panel: Tensor,
    ) -> None:
        nn.Module.__init__(self)
        self.receiver = receiver
        self.projector = projector
        self.encoder = receiver.encoder
        self.head = projector.output
        self.panel = panel
        self.observation = panel.mean(0, keepdim=True)

    def initial_state(self, x: Tensor) -> Tensor:
        if x is self.observation:
            return self.receiver.initial_state(self.panel)
        return self.receiver.initial_state(x).unsqueeze(0)

    def predict(self, h: Tensor) -> Tensor:
        logits = self.receiver.predict(h)
        if h.ndim == 2:
            return self.projector.forward(self.panel, logits)
        return logits.squeeze(0)


def forward_kl_loss(prediction: Tensor, teacher: Tensor) -> Tensor:
    return F.kl_div(
        prediction.log_softmax(-1), teacher[:, :10].softmax(-1), reduction="batchmean"
    )


class Pair(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(SEED["decoder"])
        self.projector = ProbeSetProjector()
        self.dual = DualStateWeightRefiner(
            RefinerConfig(256, 32, 4, depth=8, use_anchor_context=True)
        )
        self.parallel: OneShotParallelStreamDecoder = match_parameter_count(self.dual)
        self.receiver = AnytimeResidualStream(256, 32, 10)
        self.control = deepcopy(self.receiver)

    def capacity(self) -> dict[str, int]:
        counts = {
            name: allocated_parameter_count(module)
            for name, module in (("dual", self.dual), ("parallel", self.parallel))
        }
        counts.update(
            {
                "dual_active": active_parameter_count(self.dual),
                "parallel_active": active_parameter_count(self.parallel),
            }
        )
        if len(set(counts.values())) != 1:
            raise ValueError("Unmatched decoders")
        return {
            **counts,
            "receiver_each": allocated_parameter_count(self.receiver),
            "shared_frozen": allocated_parameter_count(self.projector),
        }

    def blocks(self, x: Tensor, y: Tensor) -> tuple[RefinementBlock, ...]:
        view = PanelStream(self.receiver, self.projector, x)
        return rollout_refiner_blocks(
            view, self.dual, view.observation, self.projector.forward(x, y)
        )

    def losses(
        self,
        p: Tensor,
        y: Tensor,
        x: Tensor,
        t: Tensor,
        *,
        reuse: bool = False,
        checkpointed: bool = True,
    ) -> tuple[Tensor, Tensor]:
        target = self.projector.forward(p, y)
        if reuse:
            dual = prefix_loss(self.receiver, x, t, self.blocks(p, y))
        else:
            # The hash registry verifies the complete raw panel. Check the
            # actual stem rows too, before packaging a pooled observation.
            _, indices = torch.unique(torch.cat((p, x)), dim=0, return_inverse=True)
            if torch.isin(indices[: len(p)], indices[len(p) :]).any():
                raise ValueError("Probe and fit features overlap")
            view = PanelStream(self.receiver, self.projector, p)
            dual = rematerialized_refiner_anytime_loss(
                view,
                self.dual,
                view.observation,
                target,
                x,
                F.pad(t, (0, 246)),
                loss_fn=forward_kl_loss,
                checkpointed=checkpointed,
            )
        return dual, prefix_loss(self.control, x, t, self.parallel.forward(target))


def prefix_loss(
    stream: AnytimeResidualStream,
    x: Tensor,
    t: Tensor,
    blocks: tuple[RefinementBlock, ...],
) -> Tensor:
    return torch.stack(
        [
            forward_kl_loss(pred, t)
            for pred in stream.forward_prefixes(x, blocks).values()
        ]
    ).mean()
