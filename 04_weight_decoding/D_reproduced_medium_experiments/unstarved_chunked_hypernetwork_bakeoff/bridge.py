"""Replay the adapted RPG validation protocol using development-only artifacts."""

import json
import sys
import time
from typing import Any

import torch
from torch import Tensor, nn

from common import RESULTS, ROOT, STATE, assignment, kl, save, sha, shuffle

sys.path.extend(
    [str(ROOT.parent), str(ROOT.parents[1] / "C_controlled_small_experiments")]
)
from query_pool_decoupling import data as prior
from query_pool_decoupling import specialists
from recurrent_parameter_generation import data as source
from recurrent_parameter_generation import rpg_arms as rpg
from recurrent_parameter_generation import teachers


def development() -> dict[str, Any]:
    path = prior.STATE / "development.pt"
    if (
        sha(path) != source.CFG["features"]
        or sha(prior.RESERVATION) != source.CFG["partition"]
    ):
        raise ValueError("Changed inputs")
    plan, raw, labels = prior.development_reservation()
    cache = torch.load(path, map_location="cpu", weights_only=True)
    stem = specialists.Stem()
    stem.load_state_dict(cache["stem"])
    stem.cuda().eval().to(memory_format=torch.channels_last)
    data: dict[str, Any] = {}
    for role, n in (
        ("teacher_fit", None),
        ("screen", None),
        ("candidate", 256),
        ("fit", 4096),
        ("validation", 2000),
    ):
        idx = prior.development_ids(plan, labels, role)[:n]
        data[role + "_labels"] = labels[idx].cuda()
        if role in cache["features"]:
            data[role] = cache["features"][role][:n].cuda()
        else:
            data[role] = specialists.project(
                specialists.encode(stem, raw[idx]),
                {k: cache[k].cuda() for k in ("mean", "scale", "W_pca")},
            )
    for k, name, n in (("train", "train", 128), ("val", "validation", 8)):
        data[k] = torch.tensor(plan["slot_to_class"][name][:n])
    return data


class PerceiverChunkedHypernet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(74, 256), nn.GELU(), nn.Linear(256, 128))
        self.query = nn.Parameter(torch.randn(76, 128) * 0.1)
        self.attend = nn.MultiheadAttention(128, 4, batch_first=True)
        self.emit = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 1024),
            nn.GELU(),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.Linear(1024, 64),
        )
        self.prior = nn.Parameter(torch.randn(4810) * 0.07)

    def decode(self, p: Tensor, y: Tensor) -> dict[str, Tensor]:
        z = self.encoder(torch.cat([p.expand(len(y), -1, -1), y], -1))
        q = self.query.expand(len(y), -1, -1)
        a, _ = self.attend(q, z, z, need_weights=False)
        flat = self.prior + 0.15 * self.emit(q + a).flatten(1)[:, :4810]
        bank = {
            k: v.view(len(y), *w.shape)
            for (k, w), v in zip(LAYOUT.items(), flat.split(SIZES, -1), strict=True)
        }
        return bank

    def forward(self, p: Tensor, y: Tensor, x: Tensor) -> Tensor:
        return teachers.logits(self.decode(p, y), x)  # type: ignore[no-any-return]


LAYOUT = teachers.receiver().state_dict()
SIZES = [w.numel() for w in LAYOUT.values()]


def main() -> None:
    torch.set_num_threads(1)
    data = development()
    bank, _ = teachers.train(data, data["train"], 312)
    val, _ = teachers.train(data, data["val"], 312)
    p, x, v = data["candidate"], data["fit"], data["validation"]
    probe, fit = teachers.logits(bank, p), teachers.logits(bank, x)
    y, t = teachers.logits(val, p), teachers.logits(val, v)
    match = data["validation_labels"][None, :, None] == data["val"].cuda()[:, None, :]
    report: dict[str, Any] = {}

    def grade(key: str, s: Tensor) -> None:
        cost = kl(t[:, None], s[None]).mean(-1)
        acc = ((s.argmax(-1) == match.long().argmax(-1)) & match.any(-1)).sum(
            -1
        ) / match.any(-1).sum(-1)
        report[key] = {
            "kl": float(cost.diag().mean()),
            "accuracy": float(acc.mean()),
            "paired": cost.diag().tolist(),
            "assignment": assignment(cost),
        }
        print(key, report[key]["kl"], report[key]["accuracy"], flush=True)

    receipt = json.loads((source.ROOT / "results/dev_freeze_manifest.json").read_text())
    for arm, expected in ((rpg.NOISE, 1.015413), (rpg.BEHAVIOR, 1.458488)):
        path = source.STATE / f"canonical_aligned_{arm}.pt"
        assert sha(path) == receipt["training"]["canonical_aligned"][arm]["sha256"]
        saved = torch.load(path, weights_only=True, map_location="cuda")
        net = rpg.create(p.device)
        net.load_state_dict(saved["weights"])
        net.eval().requires_grad_(False)
        codec = rpg.Codec(bank)
        codec.stats = saved["stats"]
        z = source.moment(p, y)
        for seed in source.CFG["draws"]:
            grade(
                f"{arm}_{seed}",
                teachers.logits(codec.decode(rpg.sample(net, z, seed)), v),
            )
        rows = [report[f"{arm}_{seed}"] for seed in source.CFG["draws"]]
        report[arm] = {key: sum(r[key] for r in rows) / 2 for key in ("kl", "accuracy")}
        report[arm].update(historical=expected, drift=report[arm]["kl"] - expected)
        if abs(report[arm]["drift"]) > 0.005:
            raise ValueError("Investigate teacher replay drift")
    torch.manual_seed(507)
    schedule = torch.cat([torch.randperm(128) for _ in range(32)]).view(-1, 8).cuda()
    ids = torch.randint(4096, (512, 128)).cuda()
    for arm, inputs, targets in (("probe", p, probe), ("fresh", x, fit)):
        torch.manual_seed(11)
        net2 = PerceiverChunkedHypernet().cuda()
        opt = torch.optim.AdamW(net2.parameters(), lr=0.001, fused=True)
        start = time.monotonic()
        trace = []
        for step, (tasks, i) in enumerate(
            zip(schedule, ids % len(inputs), strict=True)
        ):
            pred = net2(p, probe[tasks], inputs[i])
            target = targets[tasks[:, None], i]
            positive = kl(target, pred).mean(-1)
            loss = (
                positive
                + 0.25 * (0.03 + positive - kl(target, pred.roll(1, 0)).mean(-1)).relu()
            ).mean()
            opt.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(
                net2.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step in (7, 127, 255, 511):
                trace.append([step + 1, float(loss.detach()), time.monotonic() - start])
                print(arm, trace[-1], flush=True)
        torch.save(net2.state_dict(), STATE / f"{arm}.pt")
        with torch.no_grad():
            pred = net2(p, y, v)
            grade(arm, pred)
            grade(arm + "_mean", net2(p, probe.mean(0, keepdim=True).expand_as(y), v))
            grade(arm + "_shuffle", pred[shuffle(8)])
            report[arm].update(
                trace=trace,
                parameters=sum(w.numel() for w in net2.parameters()),
                probe_kl=float(kl(y, net2(p, y, p)).mean()),
            )
    save(RESULTS / "bridge.json", report)


if __name__ == "__main__":
    main()
