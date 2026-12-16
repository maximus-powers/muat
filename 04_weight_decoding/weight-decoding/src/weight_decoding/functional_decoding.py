"""Real-image conditioning and differentiable full-weight reconstruction."""

import hashlib
import random
from collections.abc import Callable, Mapping
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .conditioning import condition


class TrainingImages(Protocol):
    train: bool

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> tuple[Tensor, int]: ...


def build_stratified_cifar_probe_bank(
    dataset: TrainingImages, per_class: int, num_classes: int, seed: int = 32
) -> tuple[Tensor, Tensor, str]:
    """Sample without replacement, then read deterministic transforms in index order."""
    if getattr(dataset, "train", None) is not True:
        raise ValueError("Expected a CIFAR training split")
    if min(per_class, num_classes) < 1:
        raise ValueError("Expected positive class and sample counts")
    groups = [[] for _ in range(num_classes)]
    targets = getattr(dataset, "targets", None)
    for i in range(len(dataset)):
        label = int(targets[i] if targets is not None else dataset[i][1])
        if not 0 <= label < num_classes:
            raise ValueError("Unexpected CIFAR label")
        groups[label].append(i)
    rng = random.Random(seed)
    indices = sorted(i for group in groups for i in rng.sample(group, per_class))
    images, labels = zip(*(dataset[i] for i in indices), strict=True)
    x = torch.stack(images).detach().cpu().float().contiguous()
    y = torch.tensor(labels, dtype=torch.long)
    checksum = hashlib.sha256()
    for value in (torch.tensor(indices), y, x):
        checksum.update(str(tuple(value.shape)).encode())
        checksum.update(bytes(value.view(torch.uint8).flatten().tolist()))
    return x, y, checksum.hexdigest()


class TrainOnlyBehavioralCodeProjector:
    """Standardize on training subjects and retain only observed SVD directions."""

    def __init__(self, out_dim: int = 128, code_scale: float = 0.25):
        if out_dim < 1 or code_scale <= 0:
            raise ValueError("Expected a positive width and scale")
        self.out_dim = out_dim
        self.code_scale = code_scale
        self.basis: Tensor | None = None

    @staticmethod
    def features(logits: Tensor) -> Tensor:
        if logits.ndim != 3 or logits.size(-1) < 2 or not logits.isfinite().all():
            raise ValueError("Expected finite subject × probe × class logits")
        values = logits.detach().double()
        centered = values - values.mean((1, 2), keepdim=True)
        rms = centered.square().mean((1, 2), keepdim=True).sqrt()
        standardized = centered / rms.clamp_min(1e-12)
        log_probs = values.log_softmax(-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(-1)
        first, second = probs.topk(2, dim=-1).values.unbind(-1)
        selected = F.one_hot(probs.argmax(-1), num_classes=probs.size(-1))
        confidence = (probs * selected).sum(1) / selected.sum(1).clamp_min(1)
        return torch.cat(
            [standardized.flatten(1), entropy, first - second, confidence], dim=1
        )

    def fit(self, train_logits: Tensor) -> "TrainOnlyBehavioralCodeProjector":
        if self.basis is not None:
            raise RuntimeError("Projector is already frozen")
        x = self.features(train_logits)
        if not len(x):
            raise ValueError("Empty training fold")
        self.mean = x[0] + (x - x[0]).mean(0)
        self.std = x.std(0, unbiased=False).clamp_min(1e-10)
        x = (x - self.mean) / self.std
        _, singular, vh = torch.linalg.svd(x, full_matrices=False)
        tol = max(x.shape) * torch.finfo(x.dtype).eps * singular[0]
        rank = min(self.out_dim, len(x) - 1, int((singular > tol).sum()))
        if rank == 0:
            self.basis = x.new_empty((x.size(1), 0))
            return self
        axes = vh[:rank]
        # Fix each arbitrary SVD sign using the largest loading.
        signs = axes.gather(1, axes.abs().argmax(1, keepdim=True)).sign()
        self.basis = (axes * signs).T.contiguous()
        return self

    def transform(self, logits: Tensor) -> Tensor:
        if self.basis is None:
            raise RuntimeError("Fit on training subjects first")
        x = (self.features(logits) - self.mean) / self.std
        if not self.basis.size(1):
            return x.new_zeros((len(x), self.out_dim), dtype=torch.float32)
        scores = x @ self.basis
        padded = F.pad(scores, (0, self.out_dim - scores.size(1)))
        rms = padded.square().mean(1, keepdim=True).sqrt()
        return (padded * (self.code_scale / rms.clamp_min(1e-10))).float()

    def fit_transform(self, train_logits: Tensor) -> Tensor:
        return self.fit(train_logits).transform(train_logits)


def differentiable_tokens_to_params(
    norm_tokens: Tensor,
    reference_state: Mapping[str, Tensor],
    pos: Tensor,
    means: Tensor,
    scales: Tensor,
    width: int,
) -> dict[str, Tensor]:
    """Invert SANE's per-output chunking, appended bias and right padding."""
    if norm_tokens.shape != (len(pos), width):
        raise ValueError("Expected a complete token sequence")
    means, scales = means.to(norm_tokens), scales.to(norm_tokens)
    params = {}
    offset = layer = 0
    for name, reference in reference_state.items():
        if name.endswith("num_batches_tracked"):
            params[name] = torch.zeros_like(reference, device=norm_tokens.device)
            continue
        if not name.endswith(("weight", "running_mean", "running_var")):
            continue
        outputs = reference.size(0)
        inputs = reference.numel() // outputs
        bias = name.removesuffix("weight") + "bias"
        has_bias = name.endswith("weight") and bias in reference_state
        chunks = (inputs + int(has_bias) + width - 1) // width
        end = offset + outputs * chunks
        positions = pos[offset:end]
        channels = torch.arange(outputs, device=pos.device).repeat_interleave(chunks)
        if not (positions[:, 1] == layer).all() or not torch.equal(
            positions[:, 2], channels
        ):
            raise ValueError(f"Incomplete or out-of-order tokens for {name}")
        rows = norm_tokens[offset:end].reshape(outputs, -1)
        rows = rows * scales[layer] + means[layer]
        params[name] = rows[:, :inputs].reshape(reference.shape)
        if has_bias:
            params[bias] = rows[:, inputs]
        offset = end
        layer += 1
    if offset != len(pos) or params.keys() != reference_state.keys():
        raise ValueError("Token and reference layouts differ")
    return params


def _distill(predicted: Tensor, teacher: Tensor, temperature: float) -> Tensor:
    if temperature <= 0 or predicted.shape != teacher.shape:
        raise ValueError("Expected matching logits and positive temperature")
    return temperature**2 * F.kl_div(
        F.log_softmax(predicted.flatten(0, 1) / temperature, dim=-1),
        F.softmax(teacher.detach().to(predicted).flatten(0, 1) / temperature, dim=-1),
        reduction="batchmean",
    )


def functional_kl_distillation_loss(
    norm_tokens: Tensor,
    template: nn.Module,
    probe_images: Tensor,
    teacher_logits: Tensor,
    pos: Tensor,
    means: Tensor,
    scales: Tensor,
    temperature: float = 2.0,
) -> Tensor:
    """Distill a batch of complete classifiers with dropout disabled."""
    template.eval()
    reference = template.state_dict()
    predictions = []
    images = probe_images.to(norm_tokens)
    means, scales = means.to(norm_tokens), scales.to(norm_tokens)
    for tokens in norm_tokens:
        params = differentiable_tokens_to_params(
            tokens, reference, pos, means, scales, tokens.size(-1)
        )
        predictions.append(
            torch.func.functional_call(template, params, (images,), strict=True)
        )
    return _distill(torch.stack(predictions), teacher_logits, temperature)


def classifier_head_functional_kl_loss(
    norm_tokens: Tensor,
    penultimate: Tensor,
    teacher_logits: Tensor,
    mean: Tensor,
    scale: Tensor,
    temperature: float = 2.0,
) -> Tensor:
    """Join the chunks for each classifier row, including its final bias."""
    batch, _, classes = teacher_logits.shape
    inputs = penultimate.size(-1)
    width = norm_tokens.size(-1)
    chunks = (inputs + width) // width
    rows = norm_tokens.reshape(batch, classes, chunks * width)[..., : inputs + 1]
    rows = rows * scale + mean
    logits = penultimate.to(rows) @ rows[..., :-1].transpose(1, 2)
    return _distill(logits + rows[..., -1].unsqueeze(1), teacher_logits, temperature)


@torch.no_grad()
def conditioned_sample_models(
    module: nn.Module,
    gen_code: Tensor | None,
    *,
    anchor_z: Tensor,
    sampler: Callable,
    **kwargs,
):
    """Shift raw anchors once before joint KDE selects and perturbs whole networks.

    The upstream sampler calls only forward_decoder. Each draw inherits the
    selected anchor's offset before the sampler splits it into halo batches.
    """
    with condition(module, gen_code):
        if gen_code is not None:
            if gen_code.size(0) not in (1, len(anchor_z)):
                raise ValueError("Expected one code or one per training anchor")
            anchor_z = anchor_z + gen_code[:, None, :].to(anchor_z)
        return sampler(ae_model=module, anchor_z=anchor_z, **kwargs)


@torch.no_grad()
def reconstruct_subject_weights(
    module: nn.Module, data, index: int, reference: Mapping[str, Tensor]
) -> dict[str, Tensor]:
    """Decode one entire network, retaining only the center of overlapping windows."""
    module.eval()
    length = len(data.pos)
    window = module.config["training::windowsize"]
    if length <= module.config["ae:max_positions"][0] and "fc.weight" not in reference:
        window = length
    window = min(length, window)
    stride = window if window == length else max(1, window // 2)
    context = (window - stride) // 2
    code = None if data.code is None else data.code[index : index + 1]
    output = []
    with condition(module, code):
        for start in range(0, length, stride * 4):
            centers = torch.arange(start, min(length, start + stride * 4), stride)
            left = (centers - context).clamp(0, length - window)
            rows = left[:, None] + torch.arange(window)
            x = data.x[index, rows].to(module.device)
            pos = data.pos[rows].to(module.device)
            with torch.autocast("cuda", enabled=module.device.type == "cuda"):
                z = module.forward_encoder(x, pos)
                decoded = module.forward_decoder(z, pos).float().cpu()
            for row, offset in zip(decoded, (centers - left).tolist(), strict=True):
                output.append(row[offset : offset + stride])
    tokens = torch.cat(output)[:length]
    params = differentiable_tokens_to_params(
        tokens, reference, data.pos, *data.stats, tokens.size(1)
    )
    for key in params:
        if key.endswith("running_var"):
            params[key] = params[key].clamp_min(1e-5)
    return params
