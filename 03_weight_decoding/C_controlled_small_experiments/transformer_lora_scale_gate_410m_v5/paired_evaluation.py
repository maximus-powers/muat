"""Post-approval emission and paired scoring. Only score requests test answers."""

from statistics import mean

import skills
import torch
from bridge import digest, hashes
from observations import MULTI, POS
from transformer import operators

from audit import audit_arm
from design import DESIGN, LINEAR, REF, SIGNALS, TOP, VAL
from prefix_control import recover, signature
from probes_410m import Bank, grid, mixture
from teachers import restore, train


def panel():
    subjects = skills.roster()[20:]
    expected = [((i, i + 4), seed) for i in range(4) for seed in range(2)]
    if [(s.atoms, s.seed) for s in subjects] != expected or any(
        s.group != "test" for s in subjects
    ):
        raise ValueError("Expected four opposite pairs with two replicates each")
    return subjects


def operator(model, key, record):
    update = operators(restore(key, record))
    if hashes(update) != record["operator_sha256"]:
        raise ValueError("Changed direct operator")
    return {k: t.to(model.device) for k, t in update.items()}


def training(model, frozen):
    return [operator(model, k, frozen["development"][k]) for k in frozen["order"][:16]]


def build(model, frozen):
    train_ops = training(model, frozen)
    single, multi, payload = grid(model, skills.probes(), train_ops)
    if {k: digest(v) for k, v in payload.items()} != frozen["support_sha256"]:
        raise ValueError("Changed continuation grid or supports")
    signatures, signals = [], []
    for key, update in zip(frozen["order"][:16], train_ops, strict=True):
        x = single.observe(delta=update)
        z = multi.observe(delta=update)
        if hashes({MULTI: z, POS: x}) != frozen["development"][key]["grouped_sha256"]:
            raise ValueError("Changed training observation")
        signatures.append(signature(single, x))
        signals.append(z)
    net = recover(signatures, model.width, frozen["prefix"])
    return Bank(multi, train_ops, signals), single, net


def emit(model, frozen):
    bank, single, net = build(model, frozen)
    subjects = panel()
    signals, rows = [], {}
    for i, s in enumerate(subjects, 20):
        _, record = train(model, s.key, skills.examples(s, "fit"), i)
        update = operator(model, s.key, record)
        z = bank.probe.observe(delta=update)
        signals.append(z)
        prefix = net(signature(single, single.observe(delta=update)))
        rows[s.key] = {
            "direct": record,
            "signal_sha256": digest(z.tolist()),
            "prefix": prefix.tolist(),
            "prefix_sha256": hashes({"prefix": prefix}),
        }
    for i, s in enumerate(subjects):
        j = (i + 2) % 8
        arms = bank.arms(signals[i], signals[j], frozen["choices"])
        arms["Base"] = {"weights": [0.0] * 16, "abstained": True}
        for item in arms.values():
            item["operator_sha256"] = hashes(bank.mix(item["weights"]))
        rows[s.key].update(arms=arms, donor=subjects[j].key)
    return rows


def materialize(model, frozen, rows):
    """Validate the complete panel and all operator bytes before answer access."""
    subjects = panel()
    if set(rows) != {s.key for s in subjects}:
        raise ValueError("Incomplete emission")
    train_ops = training(model, frozen)
    stacked = {k: torch.stack([d[k] for d in train_ops]) for k in train_ops[0]}
    expected = {
        signal + "/" + name for signal in SIGNALS for name in frozen["choices"]
    } | {"Base"}
    restored = {}
    for i, s in enumerate(subjects):
        row = rows[s.key]
        donor = subjects[(i + 2) % 8].key
        if (
            row["donor"] != donor
            or set(row["arms"]) != expected
            or row["direct"]["init_seed"] != DESIGN["seed"] + 20 + i
        ):
            raise ValueError("Invalid roster or arm set")
        prefix = torch.tensor(row["prefix"], dtype=torch.float32)
        if (
            tuple(prefix.shape) != (4, model.width)
            or hashes({"prefix": prefix}) != row["prefix_sha256"]
        ):
            raise ValueError("Changed prefix")
        args = {
            "Oracle": {"delta": operator(model, s.key, row["direct"])},
            "ConditionalPrefix": {"prefix": prefix.to(model.device)},
        }
        for name, r in row["arms"].items():
            w = r["weights"]
            if r["abstained"] != (sum(w) == 0) or (
                name == "Base" and not r["abstained"]
            ):
                raise ValueError("Invalid abstention")
            if name != "Base":
                signal, arm = name.split("/")
                audit_arm(r, frozen["choices"][arm])
                expected_signal = (
                    frozen["mean_signal_sha256"]
                    if signal == "MeanProbe"
                    else rows[s.key if signal == "OwnProbe" else donor]["signal_sha256"]
                )
                if r["signal_sha256"] != expected_signal:
                    raise ValueError("Changed probe assignment")
            delta = mixture(stacked, w)
            if hashes(delta) != r["operator_sha256"]:
                raise ValueError("Changed operator")
            args[name] = {} if r["abstained"] else {"delta": delta}
        restored[s.key] = args
    return restored


def average(tables):
    return {
        arm: {
            k: mean(t[arm][k] for t in tables)
            for k in ("byte_nll", "token_accuracy", "exact_accuracy")
        }
        for arm in tables[0]
    }


def contrasts(table):
    gains = {}
    for family in (REF, VAL):
        primary = "OwnProbe/" + family + TOP
        comparators = [
            "Base",
            "OwnProbe/" + family + LINEAR,
            "MeanProbe/" + family + TOP,
            "ShuffledProbe/" + family + TOP,
            "ConditionalPrefix",
            "Oracle",
        ]
        gains[primary] = {
            k: table[k]["byte_nll"] - table[primary]["byte_nll"] for k in comparators
        }
    return gains


def aggregate(subjects, rows):
    units = {}
    for s in subjects[::2]:
        tables = [rows[u.key]["scores"] for u in subjects if u.domain == s.domain]
        if len(tables) != 2:
            raise ValueError("Missing replicate")
        table = average(tables)
        counts = {
            a: {k: sum(t[a][k] for t in tables) for k in ("exact_count", "examples")}
            for a in table
        }
        units[s.domain] = {
            "scores": table,
            "counts": counts,
            "byte_nll_gain": contrasts(table),
        }
    summary = average([u["scores"] for u in units.values()])
    return {
        "rows": rows,
        "units": units,
        "summary": summary,
        "byte_nll_gain": contrasts(summary),
        "scope": DESIGN["scope"],
    }


def score(model, restored):
    subjects = panel()
    rows = {}
    for s in subjects:
        examples = skills.examples(s, "test")
        batches = model.batches(examples)
        table = {
            name: model.evaluate(batches, args)
            for name, args in restored[s.key].items()
        }
        rows[s.key] = {"answer_sha256": digest(examples), "scores": table}
    return aggregate(subjects, rows)
