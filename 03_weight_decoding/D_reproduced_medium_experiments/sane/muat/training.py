"""Direct single-device SANE training and full-sequence encoding."""

from dataclasses import dataclass
from functools import partial

import torch
from SANE.datasets.dataset_auxiliaries import tokenize_checkpoint
from SANE.models.def_AE_module import AEModule
from SANE.sampling.sample_models import sample_models
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from weight_decoding import conditioned_sample_models

from experiments.sane.muat_dropin import (
    canonicalize,
    condition,
    project,
    reconstruction,
    sense,
    window_loss,
)

from .evaluation import panel
from .functional import Observations, calibrate, functional_penalty
from .zoo import permuted


def configuration(resnet, device):
    return {
        "seed": 32,
        "device": device,
        "training::precision": "amp",
        "trainset::batchsize": 32,
        "ae:transformer_type": "gpt2",
        "ae:i_dim": 288 if resnet else 289,
        "ae:lat_dim": 128,
        "ae:max_positions": [55000, 100, 550] if resnet else [100, 10, 40],
        "training::windowsize": 256 if resnet else 64,
        "ae:d_model": 2048 if resnet else 1024,
        "ae:nhead": 16 if resnet else 8,
        "ae:num_layers": 8,
        "optim::optimizer": "adamw",
        "optim::lr": 1e-4,
        "optim::wd": 3e-9,
        "optim::scheduler": "OneCycleLR",
        "training::temperature": 0.1,
        "training::gamma": 0.05,
        "training::contrast": "simclr",
        "training::epochs_train": 50,
    }


@dataclass
class Tokens:
    x: torch.Tensor
    mask: torch.Tensor
    pos: torch.Tensor
    code: torch.Tensor | None
    factors: list
    stats: tuple
    augmented: torch.Tensor | None = None
    observations: Observations | None = None


def normalize(x, mask, pos, stats=None):
    """Fit layer statistics on training subjects only, including biases."""
    layers = pos[:, 1]
    if stats is None:
        means, scales = [], []
        for layer in layers.unique():
            rows = layers == layer
            values = x[:, rows][:, mask[rows]]
            means.append(values.mean())
            scales.append(values.std(dim=1).square().mean().sqrt().clamp_min(1e-8))
        stats = torch.stack(means), torch.stack(scales)
    mu, sigma = stats
    return ((x - mu[layers, None]) / sigma[layers, None]) * mask, stats


def encode_subjects(subjects, arm, config, train=None, probes=None):
    width = config["ae:i_dim"]
    rng = torch.Generator().manual_seed(32)
    functional = "functional" in config
    pooled = []
    capture = (
        functional
        and train is None
        and arm not in ("SANE", "MUAT-RealProbes")
        and "fc.weight" in subjects[0].state
    )
    if not functional:
        images = panel(count=16).to(config["device"])
    elif arm != "SANE":
        images = (
            probes.to(config["device"]) if train is None else train.observations.images
        )
    tokens, alternate, outputs, factors = [], [], [], []
    for item in subjects:
        model = item.network()
        if arm == "M2":
            canonicalize(model)
        if arm != "SANE":
            logits, inputs = sense(
                model.to(images.device),
                images,
                capture or (arm == "Pullback" and train is None),
                penultimate=pooled if capture else None,
            )
            outputs.append(logits)
            factors.append(inputs)
        state = model.cpu().state_dict()
        x, mask, pos = tokenize_checkpoint(state, width)
        tokens.append(x)
        if train is None:
            alternate.append(tokenize_checkpoint(permuted(state, rng), width)[0])
    pos = pos.long()
    x, stats = normalize(
        torch.stack(tokens), mask, pos, None if train is None else train.stats
    )
    augmented = None
    if alternate:
        augmented, _ = normalize(torch.stack(alternate), mask, pos, stats)
    code = None
    observations = None
    if outputs and functional:
        observations, code = calibrate(
            subjects, arm, config, train, images, outputs, pooled
        )
    elif outputs:
        code = project(torch.stack(outputs), config["ae:lat_dim"])
        if arm == "Constant-Code":
            code = torch.ones_like(code)
        elif arm == "Task-Shuffled":
            trajectory = len({s.epoch for s in subjects})
            code = code.roll(trajectory, 0)
        elif arm == "Train-Fold Mean":
            mean = code.mean(0) if train is None else train.code.mean(0)
            code = mean.expand_as(code)
        elif arm == "Hyperparameter Metadata":
            metadata = torch.tensor([s.metadata() for s in subjects]).float()
            code = project(metadata, config["ae:lat_dim"])
    return Tokens(x, mask, pos, code, factors, stats, augmented, observations)


def pretrain(data, config, arm):
    batch = config["trainset::batchsize"]
    window = config["training::windowsize"]
    steps = (len(data.x) + batch - 1) // batch
    module = AEModule({**config, "training::steps_per_epoch": steps})
    if module.device.type == "cuda":
        model = module.model
        for stack in (model.transformer_encoder, model.transformer_decoder):
            for i, block in enumerate(stack.transformer):
                stack.transformer[i] = checkpoint_wrapper(block)
    module.train()
    rng = torch.Generator().manual_seed(config["seed"])
    for _ in range(config["training::epochs_train"]):
        order = torch.randperm(len(data.x), generator=rng)
        repeats = (steps * batch + len(order) - 1) // len(order)
        padded = order.repeat(repeats)[: steps * batch]
        for indices in padded.split(batch):
            starts = torch.randint(
                data.x.size(1) - window + 1, (len(indices),), generator=rng
            )
            rows = starts[:, None] + torch.arange(window)
            mask = data.mask[rows].to(module.device)
            pos = data.pos[rows].to(module.device)

            def view(x):
                w = x[indices[:, None], rows].to(module.device)
                return w * (1 + 0.1 * torch.randn_like(w))

            code = None if data.code is None else data.code[indices]
            penalty = None
            clean_target = None
            if data.observations is not None and arm != "MUAT-RealProbes":
                penalty = partial(functional_penalty, module, data, indices, starts)
                if data.observations.penultimate is not None:
                    clean_target = data.x[indices[:, None], rows].to(module.device)
            elif arm == "Pullback":
                penalty = partial(
                    window_loss,
                    positions=data.pos,
                    factors=[data.factors[i] for i in indices],
                    scales=data.stats[1],
                    starts=starts.tolist(),
                )
            with condition(module, code), reconstruction(
                module, penalty, clean_target=clean_target
            ):
                perf = module.train_step(
                    view(data.augmented), mask, pos, view(data.x), mask, pos
                )
            if not torch.isfinite(perf["loss/loss"]):
                raise ValueError("Nonfinite SANE loss")
    module.optimizer.zero_grad(set_to_none=True)
    module.optimizer.state.clear()
    return module.eval()


@torch.no_grad()
def embedding(module, data, index, *, raw=False):
    """Encode every weight, including the final partial window."""
    window = module.config["training::windowsize"]
    code = None if raw or data.code is None else data.code[index : index + 1]
    result = []
    with condition(module, code):
        for x, pos in zip(
            data.x[index].split(8 * window), data.pos.split(8 * window), strict=True
        ):
            full = len(x) // window * window
            with torch.autocast("cuda", enabled=module.device.type == "cuda"):
                if full:
                    z = module.forward_encoder(
                        x[:full].reshape(-1, window, x.size(1)).to(module.device),
                        pos[:full].reshape(-1, window, 3).to(module.device),
                    )
                    result.append(z.flatten(0, 1).float().cpu())
                if full < len(x):
                    z = module.forward_encoder(
                        x[None, full:].to(module.device),
                        pos[None, full:].to(module.device),
                    )
                    result.append(z[0].float().cpu())
    return torch.cat(result)


def summarize(module, data, anchors=0):
    summaries, samples = [], []
    for i in range(len(data.x)):
        raw = i < anchors and data.code is not None and data.observations is not None
        z = embedding(module, data, i, raw=raw)
        if i < anchors:
            samples.append(z)
        if raw:
            z = z + data.code[i]
        summaries.append(z.mean(0))
    return torch.stack(summaries), samples


def generate(module, data, anchors, reference):
    """Use upstream joint KDE and halo decoding, then invert normalization."""
    window = module.config["training::windowsize"]
    stride = window // 2
    remainder = len(data.pos) % stride
    halo = min(window // 4, remainder or stride)
    gen_code = None
    if data.observations is not None and data.code is not None:
        gen_code = data.code[: len(anchors)]
    states = conditioned_sample_models(
        module,
        gen_code,
        sampler=sample_models,
        checkpoint_ref=reference,
        repetitions=2,
        anchor_z=torch.stack(anchors),
        anchor_pos=data.pos,
        anchor_w_shape=data.x.shape,
        mode="joint",
        batch_size=4,
        return_new_anchor=False,
        halo=True,
        halo_wse=stride,
        halo_hs=halo,
    )
    means, scales = data.stats
    for state in states:
        layer = -1
        for key, tensor in state.items():
            if key.endswith("num_batches_tracked"):
                tensor.zero_()
                continue
            if not key.endswith(".bias"):
                layer += 1
            tensor.mul_(scales[layer]).add_(means[layer])
            if key.endswith("running_var"):
                tensor.clamp_min_(1e-5)
    return states
