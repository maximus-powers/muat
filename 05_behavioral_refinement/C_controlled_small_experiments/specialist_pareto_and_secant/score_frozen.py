"""Single-use evaluation after an explicit, externally pinned authorization."""

import argparse
import json
from datetime import UTC, datetime
from typing import Any

from .artifacts import (
    DIGEST,
    MANIFEST,
    START,
    STATE,
    SUMMARY,
    digest,
    environment,
    load,
    sources,
    write_json,
)
from .experiments import cohort, evaluate_cohort
from .metrics import fidelity
from .models import Teacher, train
from .receivers import Generators, Student
from .secants import compile_rows, endpoint, validation_triple
from .tasks import CFG, Data, labels, prompts, split_instances, with_hint
from .transfer import D, analogy, report, subtraction


def verify(pin: str, data: Data) -> dict[str, Any]:
    if (
        START.exists()
        or SUMMARY.exists()
        or digest(MANIFEST) != pin
        or DIGEST.read_text().split()[0] != pin
    ):
        raise ValueError("Invalid or consumed freeze")
    manifest: dict[str, Any] = json.loads(MANIFEST.read_text())
    if (
        manifest["config"] != CFG
        or manifest["sources"] != sources()
        or manifest["split_hashes"] != data.hashes
        or manifest["environment"] != environment()
    ):
        raise ValueError("Frozen inputs changed")
    for name, expected in manifest["checkpoints"].items():
        if digest(STATE / (name + ".pt")) != expected:
            raise ValueError("Changed checkpoint")
    return manifest


def main(pin: str) -> None:
    data = Data()
    frozen = verify(pin, data)
    write_json(START, {"freeze_sha256": pin, "utc": datetime.now(UTC).isoformat()})
    rows = split_instances()[0]["X_test"]
    x, y = prompts(rows, data.device), labels(rows, data.device)
    states = frozen["checkpoints"]
    gen = Generators()
    load("generators", {"generators": gen}, states)
    result: dict[str, Any] = {"freeze_sha256": pin, "A": {}, "B": {}, "C": frozen["C"]}
    for seed in CFG["A"]["S_test"]:
        result["A"][str(seed)] = evaluate_cohort(data, cohort(data, seed), gen, x, y)
    for seed in CFG["B"]["seeds"]:
        choice = frozen["B"][str(seed)]
        models = [Teacher(depth, seed) for depth in CFG["B"]["endpoint_depths"]]
        load(f"endpoints_{seed}", {str(i): m for i, m in enumerate(models)}, states)
        vals = validation_triple(models, data)
        outputs, metadata = compile_rows(
            endpoint(models[1], x), endpoint(models[2], x), vals, choice
        )
        if metadata != choice["secants"]:
            raise ValueError("Secant ceiling changed")
        students = {key: Student(gen) for key in outputs}
        load(f"students_{seed}", students, states)
        target = train(
            Teacher(CFG["B"]["target_depth"], seed), data.train, data.answers, seed
        )
        reference = endpoint(target, x)
        result["B"][str(seed)] = {
            "secants": metadata,
            "compiled": {k: fidelity(p, reference, y) for k, p in outputs.items()},
            "students": {
                k: fidelity(s.predict(gen, x).double(), reference, y)
                for k, s in students.items()
            },
        }
    donors = {
        key: Teacher(4, D["seed"], conv=key.startswith("donor"))
        for key in ("target_base", "donor_base", "donor_spec", "full", "spurious")
    }
    load("transfer", donors, states)
    student = Student(gen)
    load("subtraction", {"student": student}, states)
    alpha, beta = str(frozen["D"]["alpha"]), str(frozen["D"]["beta"])
    analog = analogy(donors, x.chunk(4)[1])
    truth = y.chunk(4)[2]
    ood = with_hint(
        x.chunk(4)[2], D["seed"] + 5, truth=truth, fraction=D["shortcut_test_fraction"]
    )
    subtract = subtraction(donors, ood)
    result["D"] = {
        "analogy": report(
            {k: analog[k] for k in ("target_base", "donor_spec", alpha)}, y.chunk(4)[1]
        ),
        "subtraction": report(
            {
                "full": subtract["full"],
                "spurious": subtract["spurious"],
                beta: subtract[beta],
                "student": student.predict(gen, ood),
            },
            truth,
        ),
    }
    write_json(SUMMARY, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unseal-sha256", required=True)
    main(parser.parse_args().unseal_sha256)
