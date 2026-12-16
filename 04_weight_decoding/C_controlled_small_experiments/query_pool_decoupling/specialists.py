"""Shared image encoder and independent ten-way MLPs."""

import time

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
    stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
    accuracy = []
    for classes in maps:
        targets = slots(classes, y)
        keep = targets >= 0
        x = features[keep].bfloat16()
        t = targets[keep]
        model = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(x.size(1), 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 10),
        ).cuda()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.003, fused=True, capturable=True
        )
        # Capture only the repeated full-batch update. Each MLP has its own
        # training rows, dropout masks, batch statistics and optimizer state.
        graph = torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for step in range(CFG["teacher_steps"]):
                if step == 2:
                    graph.capture_begin()
                if step <= 2:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = F.cross_entropy(model(x), t, label_smoothing=0.1)
                    optimizer.zero_grad(set_to_none=True)
                    torch.autograd.backward(loss)
                    optimizer.step()
                if step == 2:
                    graph.capture_end()
                if step >= 2:
                    graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        if (
            int(optimizer.state[next(model.parameters())]["step"])
            != CFG["teacher_steps"]
        ):
            raise ValueError("Incorrect specialist update count")
        heads.append(model.eval().requires_grad_(False))
        truth = slots(classes, sy)
        valid = truth >= 0
        correct = int((model(screen[valid]).argmax(1) == truth[valid]).sum())
        accuracy.append(correct / int(valid.sum()))
    return heads, accuracy


def fit_pca(features: Tensor, labels: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Whiten the leading 64 principal axes of the training specialists' fit rows."""
    reference = features[labels < 60].cpu().double()
    mean = reference.mean(0)
    centered = reference - mean
    values, vectors = torch.linalg.eigh(centered.T @ centered / (len(reference) - 1))
    axes = vectors[:, -64:].flip(1)
    # Resolve the arbitrary eigenvector sign by its largest loading.
    axes *= axes.gather(0, axes.abs().argmax(0, keepdim=True)).sign()
    scale = values[-64:].flip(0).sqrt()
    if not (scale > 0).all():
        raise ValueError("Insufficient rank for whitening")
    return axes.to(features), mean.to(features), scale.to(features)


def project(features: Tensor, state: Record) -> Tensor:
    result: Tensor = ((features - state["mean"]) @ state["W_pca"]) / state["scale"]
    return result


def develop(plan: Record, raw: Tensor, labels: Tensor) -> Record:
    train = development_ids(plan, labels, "teacher_fit")
    ids = train[labels[train] < 60]
    net = train_stem(raw[ids], labels[ids])
    print("stem trained", flush=True)
    all_ids = {role: development_ids(plan, labels, role) for role in plan["train_ids"]}
    x = {role: encode(net, raw[index]) for role, index in all_ids.items()}
    y = labels[train].cuda()
    axes, mean, scale = fit_pca(x["teacher_fit"], y)
    state: Record = {
        "stem": net.state_dict(),
        "W_pca": axes,
        "mean": mean,
        "scale": scale,
        "teacher_scale": x["teacher_fit"][y < 60].std(0).clamp_min(0.01),
    }
    roles = ("candidate", "fit", "validation")
    state["features"] = {role: project(x[role], state) for role in roles}
    # Specialists keep the full standardized multiscale representation.
    for role, value in x.items():
        x[role] = (value - mean) / state["teacher_scale"]
    maps = plan["slot_to_class"]
    panels = maps["train"] + maps["validation"]
    if any(max(row) >= 80 for row in panels) or any(
        max(row) >= 60 for row in maps["train"]
    ):
        raise ValueError("Invalid development classes")
    start = time.monotonic()
    heads, accuracy = teachers(
        x["teacher_fit"],
        y,
        x["screen"],
        labels[all_ids["screen"]].cuda(),
        panels,
        SEED["teacher"],
    )
    count = len(maps["train"])
    print(
        "specialist seconds",
        time.monotonic() - start,
        "train minimum",
        min(accuracy[:count]),
        "validation",
        accuracy[count:],
        flush=True,
    )
    if min(accuracy) < CFG["competence_floor"]:
        raise ValueError("Teacher failed the independent screen")
    state["accuracy"] = accuracy
    state["teacher_panel"] = x["candidate"]
    state["labels"] = labels[all_ids["validation"]]
    state["responses"] = {
        "candidate": torch.stack([head(x["candidate"]) for head in heads]),
        "fit": torch.stack([head(x["fit"]) for head in heads[:count]]),
        "validation": torch.stack([head(x["validation"]) for head in heads[count:]]),
    }
    return state
