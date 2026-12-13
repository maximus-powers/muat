"""CIFAR backbones, full-network training and hidden-coordinate gauges."""

import copy

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import resnet18


class CIFARViT(nn.Module):
    def __init__(self, classes: int = 80):
        super().__init__()
        self.patch = nn.Conv2d(3, 256, 4, stride=4)
        self.position = nn.Parameter(torch.randn(1, 64, 256) * 0.02)
        self.blocks = nn.Sequential(*(
            nn.TransformerEncoderLayer(
                256, 8, 512, dropout=0, activation="gelu",
                batch_first=True, norm_first=True,
            )
            for _ in range(6)
        ))
        self.norm = nn.LayerNorm(256)
        self.fc = nn.Linear(256, classes)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.patch(x).flatten(2).transpose(1, 2) + self.position
        return self.fc(self.norm(self.blocks(tokens)).mean(1))


def CIFARResNet18(classes: int = 80) -> nn.Module:
    model = resnet18(num_classes=classes)
    model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def specialist(base: nn.Module, *, blank: bool = False) -> nn.Module:
    model = copy.deepcopy(base)
    model.fc = nn.Linear(base.fc.in_features, 10, device=base.fc.weight.device)
    if blank:
        nn.init.zeros_(model.fc.weight)
        nn.init.zeros_(model.fc.bias)
    return model.eval()


def augment(x: Tensor) -> Tensor:
    n = len(x)
    offset = torch.randint(9, (2, n, 1, 1), device=x.device)
    axis = torch.arange(32, device=x.device)
    rows = axis[:, None] + offset[0]
    flip = torch.rand(n, 1, 1, device=x.device) < 0.5
    cols = torch.where(flip, 31 - axis, axis) + offset[1]
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    batch = torch.arange(n, device=x.device)[:, None, None]
    return padded[batch, rows, cols].permute(0, 3, 1, 2)


def train_all(
    model: nn.Module, x: Tensor, y: Tensor, epochs: int, *, pretrain: bool
) -> float:
    model.train().requires_grad_(True)
    vit = isinstance(model, CIFARViT)
    if vit:
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0006 if pretrain else 0.00015, fused=True
        )
    else:
        opt = torch.optim.SGD(
            model.parameters(), lr=0.1 if pretrain else 0.02,
            momentum=0.9, weight_decay=5e-4,
        )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        losses = []
        for ix in torch.randperm(len(x), device=x.device).split(256):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(augment(x[ix]))
                loss = F.cross_entropy(logits, y[ix], label_smoothing=0.05)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        average = torch.stack(losses).mean()
        if not average.isfinite():
            raise ArithmeticError("Nonfinite specialist loss")
    model.eval()
    return average.item()


@torch.no_grad()
def permute_hidden(model: nn.Module) -> None:
    """Reverse internal MLP units and attention heads, or residual mid-channels."""
    if isinstance(model, CIFARViT):
        for block in model.blocks:
            first, second = block.linear1, block.linear2
            first.weight.copy_(first.weight.flip(0))
            first.bias.copy_(first.bias.flip(0))
            second.weight.copy_(second.weight.flip(1))
            attn = block.self_attn
            for tensor in (attn.in_proj_weight, attn.in_proj_bias):
                view = tensor.view(3, 8, 32, -1)
                view.copy_(view.flip(1))
            out = attn.out_proj.weight.view(256, 8, 32)
            out.copy_(out.flip(1))
    else:
        for block in model.modules():
            if hasattr(block, "conv2") and hasattr(block, "bn1"):
                block.conv1.weight.copy_(block.conv1.weight.flip(0))
                bn = block.bn1
                for v in (bn.weight, bn.bias, bn.running_mean, bn.running_var):
                    v.copy_(v.flip(0))
                block.conv2.weight.copy_(block.conv2.weight.flip(1))
