"""Position-zero conditional prefix control with validation checkpoint selection."""

from statistics import mean

import torch
from safetensors.torch import load, save
from weight_decoding.lora_synthesis import PREFIX, Synthesizer

from design import DESIGN, STATE, sha
from hardware import guard
from probes_410m import grouped

PATH = STATE / "wave5b_prefix.safetensors"


def signature(probe, observation):
    return (observation[:, :32] - probe.base[:, :32]).flatten().float()


def network(signals, width):
    torch.random.default_generator.manual_seed(DESIGN["seed"])
    return Synthesizer(PREFIX, torch.stack(signals[:16]), 16, width)


def recover(signals, width, record):
    if sha(PATH) != record["sha256"]:
        raise ValueError("Changed prefix checkpoint")
    net = network(signals, width)
    net.load_state_dict(load(PATH.read_bytes()))
    return net.eval().requires_grad_(False)


def fit_prefix(probe, signals, batches):
    model = probe.model
    net = network(signals, model.width).to(model.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, foreach=False)
    history = []
    for i in range(96):
        guard(32.5)
        opt.zero_grad(set_to_none=True)
        z = signals[i % 16]
        target = probe.base[:, :32] + z.double().reshape(64, 32)
        residual = (1 - target.exp().sum(1, keepdim=True)).clamp_min(1e-15).log()
        target = torch.cat((target, residual), 1)
        prefix = net(z.to(model.device))
        logits = model.logits(probe.batch, prefix=prefix)
        pred = grouped(logits.log_softmax(1), probe.ids)
        (target.exp() * (target - pred)).sum(1).mean().backward()
        opt.step()
        if (i + 1) % 32 == 0:
            with torch.no_grad():
                losses = [
                    model.evaluate(b, {"prefix": net(s.to(model.device))})["byte_nll"]
                    for s, b in zip(signals[16:], batches, strict=True)
                ]
                row = {"step": i + 1, "by_pair": losses, "byte_nll": mean(losses)}
                history.append(row)
                if min(history, key=lambda r: r["byte_nll"]) is row:
                    best = {
                        k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                    }
                    selected = i + 1
                print("Prefix", row, flush=True)
    with PATH.open("xb") as stream:
        stream.write(save(best))
    record = {"history": history, "selected_step": selected, "sha256": sha(PATH)}
    return recover(signals, model.width, record), record
