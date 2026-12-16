"""Shared development and confirmation evaluation. Only the caller selects subjects."""

import torch
from torch import Tensor

from audit import Record, gauge_audit, kl, language, rollout, task_metrics
from canonicalize import Shape, Weights, distance, initialize
from corpus import OPEN, SCARCE, Subject, development, panel, response, vocab
from decoder import edit, fingerprint, polish
from fitting import decoder, load
from transfer import learned


def resize(w: Weights, src: Shape, dst: Shape) -> Weights:
    result = initialize(dst, 0, str(w["head"].device))
    src_ids = {b: i for i, b in enumerate(vocab(src.vocab))}
    index = [(i, src_ids[b]) for i, b in enumerate(vocab(dst.vocab)) if b in src_ids]
    rows, cols = zip(*index, strict=True)
    for k, v in result.items():
        if v.ndim == 2:
            v.zero_()
        if k in ("embed", "head"):
            d = min(src.d, dst.d)
            v[list(rows), :d] = w[k][list(cols), :d]
        elif k in w:
            sel = tuple(
                slice(0, min(m, n)) for m, n in zip(v.shape, w[k].shape, strict=True)
            )
            v[sel] = w[k][sel]
    return result


def neighbors(dst: Shape, x: Tensor) -> list[tuple[Tensor, Weights]]:
    pop = development()
    fit = pop["pool"] + pop["native"]
    shape = min(
        (s.a for s in fit),
        key=lambda a: sum(((u - v) / v) ** 2 for u, v in zip(a, dst, strict=True)),
    )
    bank = []
    for s in fit:
        if s.a == shape:
            w = load(s, "cuda")
            bank.append((fingerprint(response(w, s.a, x)), resize(w, s.a, dst)))
    return bank


@torch.no_grad()
def evaluate(
    users: list[Subject],
    donors: list[Subject],
    unseen: Shape,
    role: int,
    models: dict[int, Weights],
) -> Record:
    nets = {
        "pooled": learned("cross"),
        "raw": learned("unmatched"),
        "native": learned("scarce"),
        "weights": decoder("weights"),
        "same_shape": decoder("pooled"),
    }
    pooled = nets["pooled"]
    reads = panel(4, 128, "cuda")[0]
    ridge = panel(8, 128, "cuda")[0]
    test = panel(role, 192, "cuda")[0]
    bank = neighbors(unseen, reads)
    mean = pooled.generate(None, unseen)
    ys = [fingerprint(response(models[s.seed], s.a, reads)) for s in users]
    goals = torch.stack([response(models[s.seed], s.a, test) for s in donors])
    donor_y = [fingerprint(response(models[s.seed], s.a, reads)) for s in donors]
    records = []
    pairs = []
    previous: dict[int, tuple[Weights, Weights]] = {}
    for i, (s, b) in enumerate(zip(users, donors, strict=True)):
        assert s.a == SCARCE and s.a != b.a and s.domain != b.domain
        w, d = models[s.seed], models[b.seed]
        c, audit = gauge_audit(w, s.a, test[:16])
        _, foreign_audit = gauge_audit(d, b.a, test[:16])
        if s.domain in previous:
            raw, section = previous.pop(s.domain)
            pairs.append(
                {
                    "domain": s.domain,
                    "canonical": distance(section, c),
                    "raw": distance(raw, w),
                }
            )
        else:
            previous[s.domain] = (w, c)
        y = ys[i]
        z = fingerprint(response(d, b.a, reads))
        user_target = response(w, s.a, test)
        p = response(w, s.a, ridge)
        q = response(d, b.a, ridge)
        compiled = {name: net.generate(y, s.a) for name, net in nets.items()}
        compiled.update(
            prior=pooled.generate(None, s.a),
            shuffled=pooled.generate(ys[(i + 1) % len(ys)], s.a),
        )
        scarce = {
            name: float(kl(user_target, response(polish(v, s.a, ridge, p), s.a, test)))
            for name, v in compiled.items()
        }
        nearest = min(bank, key=lambda pair: float((pair[0] - z).norm()))[1]
        transfer: Record = {}
        intervention: Record = {}
        for label, shape, correct, wrong, truth_p, polish_p in (
            ("scarce", s.a, compiled["pooled"], compiled["shuffled"], user_target, p),
            (
                "unseen",
                unseen,
                pooled.generate(z, unseen),
                pooled.generate(donor_y[(i + 1) % len(donors)], unseen),
                goals[i],
                q,
            ),
        ):
            for method, weights in (("correct", correct), ("shuffled", wrong)):
                intervention[label + "_" + method] = [
                    float(kl(truth_p, response(student, shape, test)))
                    for student in (weights, polish(weights, shape, ridge, polish_p))
                ]
        for name, v in {
            "pooled": pooled.generate(z, unseen),
            "random": initialize(unseen, 909 + i, "cuda"),
            "nearest": nearest,
            "mean": mean,
            **{arm: nets[arm].generate(z, unseen) for arm in ("weights", "same_shape")},
        }.items():
            student = polish(v, unseen, ridge, q)
            costs = kl(goals, response(student, unseen, test))
            transfer[name] = {
                "cost": costs.tolist(),
                "prose": language(student, unseen, role + 1),
                "rollout": rollout(student, unseen),
            }
        base = compiled["pooled"]
        desired = pooled.generate(z, s.a)
        donor_x, truth = panel(role, 96, "cuda", b.domain)
        goal = response(d, b.a, donor_x)
        edited = {
            "user": w,
            "aligned": edit(w, s.a, base, desired, ridge, q),
            "raw": edit(w, s.a, base, desired, ridge, q, False),
            "replacement": polish(desired, s.a, ridge, q),
            **{
                arm: edit(w, s.a, compiled[arm], nets[arm].generate(z, s.a), ridge, q)
                for arm in ("weights", "same_shape")
            },
        }
        metrics = {
            name: task_metrics(v, s, role, b, goal) for name, v in edited.items()
        }
        records.append(
            {
                "user": s.seed,
                "intervention": intervention,
                "donor": b.seed,
                "audit": audit,
                "foreign_audit": foreign_audit,
                "scarce": scarce,
                "transfer": transfer,
                "editing": metrics,
                "donor_prose": language(d, b.a, role + 1),
                "donor_accuracy": float((goal.argmax(1) == truth).float().mean()),
            }
        )
        print("scored", s.seed, b.seed, flush=True)
    if previous:
        raise ValueError("Incomplete domain pairs")
    return {"subjects": records, "pairs": pairs, "shape": list(unseen), "role": role}


def validate() -> Record:
    pop = development()
    return evaluate(
        pop["users"],
        pop["foreign"],
        OPEN,
        10,
        {s.seed: load(s, "cuda") for s in pop["users"] + pop["foreign"]},
    )
