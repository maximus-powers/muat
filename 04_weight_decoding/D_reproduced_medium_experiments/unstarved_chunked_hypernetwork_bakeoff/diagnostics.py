"""Local log-odds Jacobian of a generated development receiver."""

import math

import torch
from torch import Tensor

from bridge import PerceiverChunkedHypernet, development
from common import RESULTS, STATE, save


def jacobian(w: dict[str, Tensor], x: Tensor) -> Tensor:
    a, b, u, _ = (t[0].double() for t in w.values())
    h = x @ a.T + b
    cdf = 0.5 * (1 + torch.erf(h / math.sqrt(2)))
    slope = cdf + h * torch.exp(-h.square() / 2) / math.sqrt(2 * math.pi)
    contrast = torch.eye(10, device=x.device, dtype=x.dtype)
    contrast = contrast[:-1] - contrast[-1]
    j = (contrast @ u)[None] * slope[:, None]
    output = contrast[None, :, :, None] * (h * cdf)[:, None, None]
    return torch.cat(
        [
            (j[:, :, :, None] * x[:, None, None]).flatten(2),
            j,
            output.flatten(2),
            contrast.expand(len(x), -1, -1),
        ],
        -1,
    ).flatten(0, 1)


def main() -> None:
    from recurrent_parameter_generation import teachers

    data = development()
    bank, _ = teachers.train(data, data["train"], 312)
    p = data["candidate"]
    y = teachers.logits(bank, p)[:1]
    result = {}
    for arm in ("probe", "fresh"):
        net = PerceiverChunkedHypernet().cuda()
        net.load_state_dict(torch.load(STATE / f"{arm}.pt", weights_only=True))
        with torch.no_grad():
            w = net.decode(p, y)
        for label, x in (("repeated", p.repeat(3, 1)), ("distinct", data["fit"][:768])):
            j = jacobian(w, x.double())
            eig = torch.linalg.eigvalsh(j.T @ j).clamp_min(0)
            values = {
                str(t): int((eig > eig.max() * t * t).sum())
                for t in (0.00001, 0.0001, 0.001)
            }
            print(arm, label, values, flush=True)
            result[arm + "_" + label] = values
    save(RESULTS / "rank.json", result)


if __name__ == "__main__":
    main()
