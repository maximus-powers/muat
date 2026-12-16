"""Run development only, with no test framing, test labels or target teachers."""

from typing import Any

from .artifacts import (
    DIGEST,
    MANIFEST,
    START,
    SUMMARY,
    digest,
    environment,
    save,
    sources,
    write_json,
)
from .experiments import cohort, evaluate_cohort, readings
from .models import CONSTRUCTED, Teacher, train
from .orbits import denoise
from .receivers import Generators
from .secants import develop
from .tasks import CFG, Data
from .transfer import develop_transfer, families


def main() -> None:
    if any(p.exists() for p in (MANIFEST, DIGEST, START, SUMMARY)):
        raise FileExistsError("Preserve the existing study")
    if CFG["B"]["endpoint_depths"] != [1, 2, 4] or set(CFG["A"]["S_val"]) & set(
        CFG["A"]["S_test"]
    ):
        raise ValueError("Invalid development plan")
    runtime = environment()
    code = sources()
    data = Data()
    states: dict[str, str] = {}
    result: dict[str, Any] = {
        "config": CFG,
        "environment": runtime,
        "sources": code,
        "split_hashes": data.hashes,
        "checkpoints": states,
        "stage": "development",
        "probe_forward_calls": sum(map(len, data.probes)),
        "A": {},
        "B": {},
        "C": {},
    }
    bank = []
    specialists = {}
    for seed in CFG["A"]["S_val"]:
        print("Specialists", seed, flush=True)
        group = cohort(data, seed)
        specialists[seed] = group
        states[f"cohort_{seed}"] = save(
            f"cohort_{seed}", {str(i): m for i, m in enumerate(group)}
        )
        bank.append((readings(group, data.probes[0]), readings(group, data.fit)))
    gen = Generators().cuda()
    result["training"] = gen.meta_train(data, bank)
    states["generators"] = save("generators", {"generators": gen})
    for seed, group in specialists.items():
        scores = evaluate_cohort(data, group, gen, data.val, data.truth)
        result["A"][str(seed)] = scores
        print(seed, scores["gates"], scores["winner_map"], flush=True)
    for seed in CFG["B"]["seeds"]:
        print("Ladder", seed, flush=True)
        models = [
            train(Teacher(depth, seed), data.train, data.answers, seed)
            for depth in CFG["B"]["endpoint_depths"]
        ]
        result["C"][str(seed)] = denoise(data, models[-1], seed)
        table, students = develop(data, models, gen)
        result["B"][str(seed)] = table
        states[f"endpoints_{seed}"] = save(
            f"endpoints_{seed}", {str(i): m for i, m in enumerate(models)}
        )
        states[f"students_{seed}"] = save(f"students_{seed}", students)
        print(seed, table["curvature_budget"], table["tau"], flush=True)
    print("Transfer", flush=True)
    donors = families(data)
    result["D"], student = develop_transfer(data, donors, gen)
    states["transfer"] = save("transfer", donors)
    states["subtraction"] = save("subtraction", {"student": student})
    if (
        sources() != code
        or START.exists()
        or SUMMARY.exists()
        or "X_test" in data.accessed
    ):
        raise RuntimeError("Invalid freeze boundary")
    result["audit"] = {
        "constructed_depth_seed": CONSTRUCTED,
        "framed": data.accessed,
        "labeled": ["train", "X_val"],
        "scored": ["X_val"],
        "heldout_sealed": True,
    }
    write_json(MANIFEST, result)
    DIGEST.write_text(f"{digest(MANIFEST)}  results/{MANIFEST.name}\n")
    print(DIGEST.read_text())


if __name__ == "__main__":
    main()
