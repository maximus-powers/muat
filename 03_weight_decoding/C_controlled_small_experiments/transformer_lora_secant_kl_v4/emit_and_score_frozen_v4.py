"""Two separate post-approval invocations with a Git commitment between them."""

import argparse
import subprocess
from statistics import mean

from freeze import CHECKS, FREEZE, verify
from protocol import (
    CAPS,
    KINDS,
    OUT,
    PENALTY,
    PRIMARY,
    ROOT,
    SIGNALS,
    read,
    relative,
    sha,
    write,
)
from runtime import load_model, session

START = OUT / "unseal_3bv4_emit_start.json"
RECEIPT = OUT / "emissions_v4_manifest.json"


def committed(path):
    """Resolve one immutable tree and compare its blob with the local bytes."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    blob = subprocess.check_output(
        ["git", "show", f"{commit}:{relative(path)}"], cwd=ROOT
    )
    if blob != path.read_bytes():
        raise RuntimeError(f"Uncommitted input {path.name}")
    return commit


def arm_names():
    return {
        f"{signal}/{kind}/{cap}/{method}"
        for signal in SIGNALS
        for kind in KINDS
        for cap in CAPS
        for method in ("Linear", "Top4Refined")
    }


def evaluation_data(name):
    from study import experiment

    return experiment(name)


def held(data):
    subjects = data.roster()[20:]
    if (
        len(subjects) != 8
        or len({s.key for s in subjects}) != 8
        or any(s.group != "test" for s in subjects)
    ):
        raise ValueError("Expected eight distinct evaluation variants")
    units = {s.domain for s in subjects}
    if len(units) != 4 or any(
        {s.seed for s in subjects if s.domain == u} != {0, 1} for u in units
    ):
        raise ValueError("Expected four paired units")
    return subjects


def rebuild_bank(name, model, files):
    from development import prepare

    bank, _, _, checks = prepare(name, model, files, validation=False)
    if checks != read(CHECKS)["panels"][name]:
        raise ValueError("Changed training directions")
    return bank


def rebuild_ops(name, model):
    from development import fit, training_ops

    data = evaluation_data(name)
    panel = read(OUT / f"{name}_v4_val_manifest.json")
    train = data.roster()[:16]
    assert [s.key for s in train] == panel["order"][:16]
    return training_ops(fit(model, data, train, panel), panel)


def emit_panel(name, model, files, choice):
    from bridge import digest, hashes
    from secants import mix
    from study import PLAN
    from transformer import operators

    data = evaluation_data(name)
    subjects = held(data)
    bank = rebuild_bank(name, model, files)
    signals, rows = [], {}
    for i, s in enumerate(subjects, 20):
        examples = data.examples(s, "fit")
        seed = PLAN["seed"] + i
        z = bank.probe.observe(operators(model.fit(examples, seed)))
        signals.append(z)
        rows[s.key] = {
            "fit_sha256": digest(examples),
            "init_seed": seed,
            "grouped_sha256": hashes({"z": z}),
        }
    for i, s in enumerate(subjects):
        j = (i + 2) % 8
        donor = subjects[j]
        if donor.seed != s.seed or donor.domain == s.domain:
            raise ValueError("Shuffled probe pairing mismatch")
        arms = {}
        for signal, target in zip(
            SIGNALS, (signals[i], bank.mean, signals[j]), strict=True
        ):
            arms.update(bank.predict(target, signal, choice))
        if set(arms) != arm_names():
            raise ValueError("Incomplete emission")
        arms["Base"] = {"weights": [0.0] * 16, "abstained": True}
        for item in arms.values():
            item["operator_sha256"] = hashes(mix(bank.ops, item["weights"]))
        rows[s.key].update(donor=donor.key, arms=arms)
    return rows


def restore(name, model, rows):
    """Verify every operator before generating any evaluation prompts."""
    from bridge import hashes
    from secants import mix

    ops = rebuild_ops(name, model)
    subjects = held(evaluation_data(name))
    if {s.key for s in subjects} != set(rows):
        raise ValueError("Incomplete panel")
    for s in subjects:
        arms = rows[s.key]["arms"]
        if set(arms) != arm_names() | {"Base"}:
            raise ValueError("Incomplete arm set")
        for arm, item in arms.items():
            w = item["weights"]
            cap = 0.0 if arm == "Base" else float(arm.split("/")[2])
            if (
                len(w) != 16
                or min(w) < 0
                or not sum(w) <= cap + 1e-12
                or item["abstained"] != (sum(w) == 0)
                or hashes(mix(ops, w)) != item["operator_sha256"]
            ):
                raise ValueError("Invalid operator commitment")
    return ops


def average(tables):
    return {
        arm: {
            m: mean(t[arm][m] for t in tables)
            for m in ("byte_nll", "token_accuracy", "exact_accuracy")
        }
        for arm in tables[0]
    }


def score_panel(name, model, rows, ops):
    from bridge import digest
    from secants import mix

    data = evaluation_data(name)
    subjects = held(data)
    scores = {}
    for s in subjects:
        answers = data.examples(s, "test")
        batches = model.batches(answers)
        table = {}
        for arm, item in rows[s.key]["arms"].items():
            args = {} if item["abstained"] else {"delta": mix(ops, item["weights"])}
            table[arm] = model.evaluate(batches, args)
        scores[s.key] = {"answer_sha256": digest(answers), "scores": table}
    units = {
        u: average([scores[s.key]["scores"] for s in subjects if s.domain == u])
        for u in sorted({s.domain for s in subjects})
    }
    summary = average(list(units.values()))
    return {
        "rows": scores,
        "units": units,
        "summary": summary,
        "primary_byte_nll": summary[PRIMARY[0]]["byte_nll"]
        - summary[PRIMARY[1]]["byte_nll"],
    }


def execute(mode, model, files):
    frozen = verify()
    commit = committed(FREEZE)
    seal = sha(FREEZE)
    if mode == "emit":
        if RECEIPT.exists():
            raise FileExistsError(RECEIPT)
        start = write(START, {"freeze_sha256": seal, "freeze_commit": commit})
        panels = {
            name: emit_panel(name, model, files, frozen["choices"][name])
            for name in PENALTY
        }
        if frozen != verify() or sha(FREEZE) != seal or sha(START) != start:
            raise ValueError("Changed inputs during emission")
        write(RECEIPT, {"freeze_sha256": seal, "start_sha256": start, "panels": panels})
        return
    if mode != "score":
        raise ValueError("Unknown stage")
    emission_commit = committed(RECEIPT)
    committed(START)
    receipt = read(RECEIPT)
    panels = receipt["panels"]
    if (
        receipt["freeze_sha256"] != seal
        or read(START)["freeze_sha256"] != seal
        or receipt["start_sha256"] != sha(START)
        or set(panels) != set(PENALTY)
    ):
        raise ValueError("Broken emission chain")
    ops = {name: restore(name, model, panels[name]) for name in PENALTY}
    if frozen != verify() or read(RECEIPT) != receipt:
        raise ValueError("Inputs changed before scoring")
    for name in PENALTY:
        result = score_panel(name, model, panels[name], ops[name])
        write(
            OUT / f"{name}_v4_results.json",
            {
                **result,
                "emission_commit": emission_commit,
                "emissions_sha256": sha(RECEIPT),
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--emit-only", action="store_true")
    modes.add_argument("--score-committed-emissions", action="store_true")
    args = parser.parse_args()
    with session():
        verify()
        execute("emit" if args.emit_only else "score", *load_model())


if __name__ == "__main__":
    main()
