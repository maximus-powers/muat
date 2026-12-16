"""Equal storage growth from a common two-layer receiver."""

from copy import deepcopy
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from weight_decoding import classifier_head_functional_kl_loss  # type: ignore[import-untyped]
from tasks import VOCAB, Panel

D = 18
ARMS = ("fixed", "repacked", "widening", "deepening", "cosine", "contrastive")


def norm(x: Tensor) -> Tensor:
    return F.layer_norm(x, (D,))


class SwiGLU(nn.Module):
    def __init__(self, width: int, zero: bool = False):
        super().__init__()
        self.read = nn.Linear(D, 2 * width, bias=False)
        self.write = nn.Linear(width, D, bias=False)
        if zero:
            nn.init.zeros_(self.write.weight)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.read(x).chunk(2, -1)
        return self.write(F.silu(gate) * value)  # type: ignore[no-any-return]


class Layer(nn.Module):
    def __init__(self, zero: bool = False):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        if zero:
            nn.init.zeros_(self.out.weight)
        self.ff = SwiGLU(36, zero)
        self.extra: SwiGLU | None = None

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.qkv(norm(x)).chunk(3, -1)
        x = x + self.out(((q @ k.mT) / D**0.5).softmax(-1) @ v)
        z = norm(x)
        x = x + self.ff(z)
        return x if self.extra is None else x + self.extra(z)


class Router(nn.Module):
    threshold: Tensor

    def __init__(self, features: Tensor, probes: Panel, contrastive: bool):
        super().__init__()
        z = F.normalize(features, dim=-1).mean(1)
        bg = z[[g.startswith("background") for g in probes.groups]]
        keys = []
        cuts = []
        for i in range(8):
            pos = z[[g == f"primitive/{i}" for g in probes.groups]]
            center = F.normalize(pos.mean(0), dim=0)
            hard = bg[(bg @ center).topk(64).indices].mean(0)
            key = F.normalize(pos.mean(0) - float(contrastive) * hard, dim=0)
            keys.append(key)
            cuts.append(torch.quantile(pos @ key, 0.05))
        self.keys = nn.Parameter(torch.stack(keys))
        self.register_buffer("threshold", torch.stack(cuts))
        self.slope = nn.Parameter(torch.full((8,), 10.0))
        self.bias = nn.Parameter(torch.zeros(56))
        self.experts = SwiGLU(56, True)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        scores = (F.normalize(x, dim=-1) @ F.normalize(self.keys, dim=-1).T).mean(1)
        margin = scores - self.threshold
        best, index = scores.max(1)
        active = best >= self.threshold[index]
        keep = F.one_hot(index, 8) * active[:, None]
        weights = keep * torch.sigmoid(margin * self.slope)
        gate, value = self.experts.read(norm(x)).chunk(2, -1)
        hidden = F.silu(gate + self.bias) * value
        masked = hidden * weights.repeat_interleave(7, dim=1)[:, None, :]
        return x + self.experts.write(masked), active


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), D)
        self.pos = nn.Parameter(torch.randn(8, D) * 0.3)
        self.layers = nn.ModuleList([Layer(), Layer()])
        self.router: Router | None = None
        self.head = nn.Linear(D, 32)

    def encode(self, x: Tensor) -> Tensor:
        h: Tensor = self.embed(x) + self.pos
        for layer in self.layers:
            h = layer(h)
        return h

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = self.encode(x)
        active = torch.zeros(len(x), dtype=torch.bool)
        if self.router is not None:
            h, active = self.router(h)
        return self.head(norm(h[:, -1])), active


@torch.no_grad()
def grow(base: Model, arm: str, probes: Panel) -> Model:
    model = deepcopy(base)
    if arm == "widening":
        for layer in model.layers:
            layer.extra = SwiGLU(30, True)
    elif arm == "deepening":
        model.layers.append(Layer(True))
    elif arm in ("cosine", "contrastive"):
        model.router = Router(base.encode(probes.x), probes, arm == "contrastive")
    elif arm not in ("fixed", "repacked"):
        raise ValueError(arm)
    return model


def count(model: Model) -> int:
    state = model.state_dict()
    assert all(t.dtype == torch.float32 for t in state.values())
    return sum(t.numel() for t in state.values())


def cost(arm: str) -> int:
    # 2 FLOPs per multiply-add, three passes through each matrix.
    per_layer = 8 * (4 * D + 3 * 36 + 2 * 8)
    extra = {
        "fixed": 0,
        "repacked": 0,
        "widening": 8 * 3 * 60,
        "deepening": per_layer,
        "cosine": 8 * (3 * 56 + 8),
        "contrastive": 8 * (3 * 56 + 8),
    }
    return 6 * D * (2 * per_layer + 32 + extra[arm])


def objective(model: Model, x: Tensor, y: Tensor) -> Tensor:
    # The same smoothed algorithmic teacher for every arm.
    logits, _ = model(x)
    return F.cross_entropy(logits, y, label_smoothing=0.03125)


def verify_head(model: Model, probes: Panel) -> None:
    """Cross-check the deployed head against the package weight decoder."""
    x, y = probes.x, probes.y
    h = model.encode(x)
    if model.router is not None:
        h, _ = model.router(h)
    assert model.head.bias is not None
    tokens = torch.cat((model.head.weight, model.head.bias[:, None]), 1)[None]
    target = F.one_hot(y, 32).float() * (1 - 1 / 32) + 1 / 1024
    actual = classifier_head_functional_kl_loss(
        tokens,
        norm(h[:, -1])[None],
        target.log()[None],
        torch.tensor(0.0),
        torch.tensor(1.0),
        temperature=1.0,
    )
    expected = objective(model, x, y) + (target * target.log()).sum(1).mean()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
