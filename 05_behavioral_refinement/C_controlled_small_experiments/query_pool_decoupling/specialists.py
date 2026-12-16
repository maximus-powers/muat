"""Shared image encoder and independent ten-way MLPs."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import CFG, SEED, Record, development_ids


def stage(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(b),
        nn.GELU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.GELU(),
    )


class Stem(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([stage(3, 64), stage(64, 128), stage(128, 256)])
        self.head = nn.Linear(256, 60)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.head(x.mean((2, 3)))  # type: ignore[no-any-return]

    def multiscale(self, x: Tensor) -> Tensor:
        parts = []
        for layer in self.layers:
            x = layer(x)
            parts.append(F.avg_pool2d(x, x.size(-1) // 2).flatten(1))
        return torch.cat([x.mean((2, 3)), *parts], dim=1)


def images(x: Tensor) -> Tensor:
    return ((x.cuda().float() - 120) / 65).contiguous(memory_format=torch.channels_last)


def train_stem(x: Tensor, y: Tensor) -> Stem:
    if int(y.max()) >= 60:
        raise ValueError("Only meta-train classes may fit the stem")
    torch.manual_seed(SEED["stem"])
    net = Stem().cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), fused=True)
    batch = 256
    epochs = CFG["stem_epochs"]
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.004, epochs * (len(x) // batch), pct_start=0.1
    )
    pixels = F.pad(images(x), (4,) * 4, mode="reflect")
    labels = y.cuda()
    positions = torch.arange(32, device="cuda")
    for _ in range(epochs):
        order = torch.randperm(len(x), device="cuda")
        for ids in torch.split(order[: len(x) // batch * batch], batch):
            offsets = torch.randint(9, (2, batch, 1, 1), device="cuda")
            rows = offsets[0] + positions[:, None]
            cols = offsets[1] + torch.where(
                torch.rand(batch, 1, 1, device="cuda") < 0.5, positions, 31 - positions
            )
            inputs = pixels.permute(0, 2, 3, 1)[ids[:, None, None], rows, cols].permute(
                0, 3, 1, 2
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(inputs), labels[ids], label_smoothing=0.15)
            torch.autograd.backward(loss)
            optimizer.step()
            schedule.step()
    return net.eval().requires_grad_(False)


@torch.no_grad()
def encode(net: Stem, x: Tensor) -> Tensor:
    result = []
    for chunk in torch.split(x, 512):
        a = images(chunk)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result.append(
                (net.multiscale(a).float() + net.multiscale(a.flip(3)).float()) * 0.5
            )
    return torch.cat(result)


def slots(classes: list[int], labels: Tensor) -> Tensor:
    lookup = torch.full((100,), -1, dtype=torch.long, device=labels.device)
    lookup[classes] = torch.arange(10, device=labels.device)
    return lookup[labels]


def teachers(
    features: Tensor,
    y: Tensor,
    screen: Tensor,
    sy: Tensor,
    maps: list[list[int]],
    seed: int,
) -> tuple[list[nn.Sequential], list[float]]:
    torch.manual_seed(seed)
    heads = []
    accuracy = []
    for classes in maps:
        targets = slots(classes, y)
        keep = targets >= 0
        x = features[keep]
        t = targets[keep]
        model = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(x.size(1), 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 10),
        ).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, fused=True)
        for _ in range(CFG["teacher_steps"]):
            loss = F.cross_entropy(model(x), t, label_smoothing=0.1)
            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            optimizer.step()
        heads.append(model.eval().requires_grad_(False))
        truth = slots(classes, sy)
        valid = truth >= 0
        correct = int((model(screen[valid]).argmax(1) == truth[valid]).sum())
        accuracy.append(correct / int(valid.sum()))
    return heads, accuracy


def develop(plan: Record, raw: Tensor, labels: Tensor) -> Record:
    train = development_ids(plan, labels, "teacher_fit")
    ids = train[labels[train] < 60]
    net = train_stem(raw[ids], labels[ids])
    print("stem trained", flush=True)
    all_ids = {role: development_ids(plan, labels, role) for role in plan["train_ids"]}
    x = {role: encode(net, raw[index]) for role, index in all_ids.items()}
    reference = x["teacher_fit"][labels[train].cuda() < 60]
    mean = reference.mean(0)
    scale = reference.std(0).clamp_min(0.01)
    for role, value in x.items():
        x[role] = (value - mean) / scale
    maps = plan["slot_to_class"]
    heads, accuracy = teachers(
        x["teacher_fit"],
        labels[train].cuda(),
        x["screen"],
        labels[all_ids["screen"]].cuda(),
        maps["train"] + maps["validation"],
        SEED["teacher"],
    )
    print("competence", accuracy, flush=True)
    if min(accuracy) < CFG["competence_floor"]:
        raise ValueError("Teacher failed the independent screen")
    return {
        "stem": net.state_dict(),
        "mean": mean,
        "scale": scale,
        "accuracy": accuracy,
        "features": {key: x[key] for key in ("candidate", "fit", "validation")},
        "responses": {
            key: torch.stack(
                [h(x[key]) for h in (heads[:24] if key == "fit" else heads)]
            )
            for key in ("candidate", "fit", "validation")
        },
        "labels": labels[all_ids["validation"]],
    }
