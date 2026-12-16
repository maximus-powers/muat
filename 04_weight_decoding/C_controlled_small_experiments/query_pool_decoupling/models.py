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

from .data import CFG, SEED


class CrossCovarianceProjector(nn.Module):
    """Pair standardized feature coordinates with centered class probabilities."""

    out_features = 640

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        centered_probs = y.softmax(dim=-1) - 0.1
        cov = (x.transpose(-2, -1) @ centered_probs) / len(x)
        return cov.reshape(1, self.out_features)


class PanelStream(AnytimeResidualStream):
    """Represent a panel by one observation, retaining all rows for recurrent reads.

    The package checks a common target width on probe and fit paths. Only
    the first ten fit columns carry logits. The singleton batch axis on fit
    state keeps it distinguishable even when row counts coincide.
    """

    def __init__(
        self,
        receiver: AnytimeResidualStream,
        projector: CrossCovarianceProjector,
        panel: Tensor,
    ) -> None:
        nn.Module.__init__(self)
        self.receiver = receiver
        self.projector = projector
        self.encoder = receiver.encoder
        self.head = projector  # type: ignore[assignment]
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
        self.projector = CrossCovarianceProjector()
        self.dual = DualStateWeightRefiner(RefinerConfig(**CFG["decoder"]))
        self.parallel: OneShotParallelStreamDecoder = match_parameter_count(self.dual)
        self.receiver = AnytimeResidualStream(
            input_dim=64, stream_dim=64, output_dim=10
        )
        self.initialize_slots()
        self.control = deepcopy(self.receiver)

    @torch.no_grad()
    def initialize_slots(self) -> None:
        """Give both decoders the same trainable covariance classifier at step zero.

        The 128 hidden units can relay twelve complete ten-slot PCA rows.
        Start the block reads there and accumulate each slot in its own stream
        channel. Large target gain keeps the additive depth code small relative
        to the signal. All weights remain trainable, including the other rows.
        """
        self.receiver.encoder.weight.copy_(torch.eye(64))
        self.receiver.encoder.weight[-10:].zero_()
        self.receiver.encoder.bias.zero_()
        self.receiver.head.weight.zero_()
        self.receiver.head.weight[:, -10:].copy_(torch.eye(10))
        self.receiver.head.bias.zero_()
        index = torch.arange(120)
        slot = torch.arange(10)
        for decoder in (self.dual, self.parallel):
            for layer in (decoder.target, decoder.combine, decoder.output):
                layer.weight.zero_()
                layer.bias.zero_()
            decoder.target.weight[index, index] = 1000
            decoder.combine.weight[:, :128].copy_(0.01 * torch.eye(128))
            decoder.output.weight[640 + (index % 10) * 64 + index // 10, index] = 0.5
            decoder.output.bias[(54 + slot) * 10 + slot] = 0.6
            decoder.output.bias[-1] = 0.55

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

    def rollout_losses(
        self, p: Tensor, y: Tensor, x: Tensor, t: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Equivalent explicit rollout after checking the entire fit pool once."""
        target = self.projector.forward(p, y)
        return (
            prefix_loss(self.receiver, x, t, self.blocks(p, y)),
            prefix_loss(self.control, x, t, self.parallel.forward(target)),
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
        if reuse:
            return self.rollout_losses(p, y, x, t)
        target = self.projector.forward(p, y)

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
            F.pad(t, (0, 630)),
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
