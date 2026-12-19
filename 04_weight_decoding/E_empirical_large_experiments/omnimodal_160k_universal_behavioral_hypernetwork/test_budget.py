"""Smoke check of batched parity and gradient activity on synthetic CUDA inputs."""

from __future__ import annotations


def main() -> None:
    import torch
    from learn import batch
    from metrics import MODES
    from weight_decoding.omnimodal_hypernetwork import (
        OmniModalUniversalHypernetwork,
        count_gradient_active_parameters,
    )
    from torch.utils.flop_counter import FlopCounterMode

    torch.manual_seed(49)
    net = OmniModalUniversalHypernetwork(16, 8, 2).cuda()
    for mode in MODES[3:6]:
        net.zero_grad(set_to_none=True)
        x = torch.randn(384, 128, device="cuda")
        tag = torch.arange(384, device="cuda") % 6
        perm = torch.arange(7, device="cuda")
        inputs = (
            x,
            tag,
            tag,
            tag % 4,
            torch.randn(6, 128, device="cuda"),
            torch.randn(6, 4, 4, device="cuda"),
            mode,
            perm,
        )
        batch(net, *inputs, check=True)
        with FlopCounterMode(display=False) as counter:
            batch(net, *inputs).square().mean().backward()
        print(mode, count_gradient_active_parameters(net), counter.get_total_flops())


if __name__ == "__main__":
    main()
