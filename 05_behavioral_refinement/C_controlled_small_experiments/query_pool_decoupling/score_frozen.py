"""Single-use scoring entry point for an independently approved freeze."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import torch

from .data import CFG, SEED, STATE, Record, digest, read_pixels, reserve, save
from .dev_freeze import MANIFEST, RECEIPT, SUMMARY, check_budget, code_hashes
from .experiments import Evaluation, evaluate
from .specialists import Stem, encode, project, teachers
from .training import name


def verify(approved: str) -> Record:
    if RECEIPT.exists() or SUMMARY.exists():
        raise RuntimeError("Scoring already started")
    if (
        approved != digest(MANIFEST)
        or approved != MANIFEST.with_suffix(".sha256").read_text().split()[0]
    ):
        raise ValueError("Approval digest mismatch")
    manifest: Record = json.loads(MANIFEST.read_text())
    if manifest["code"] != code_hashes() or manifest["protocol"] != CFG:
        raise ValueError("Source or protocol changed")
    check_budget(manifest["cells"])
    for filename, expected in manifest["external"].items():
        if digest(STATE / filename) != expected:
            raise ValueError(f"Changed artifact {filename}")
    return manifest


def begin(path: Path, approved: str) -> None:
    with path.open("x") as receipt:
        json.dump(
            {"approved_sha256": approved, "started": datetime.now(UTC).isoformat()},
            receipt,
        )


def score(approved: str) -> None:
    frozen = verify(approved)
    begin(RECEIPT, approved)
    plan, raw, labels = reserve()
    if plan != json.loads((STATE / "partition.json").read_text()):
        raise ValueError("Changed raw images or split")
    dev = torch.load(STATE / "development.pt", weights_only=True)
    net = Stem().cuda()
    net.load_state_dict(dev["stem"])
    net.eval().requires_grad_(False)

    def features(x: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor = (encode(net, x) - dev["mean"]) / dev["teacher_scale"]
        return result

    def split(role: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.tensor(plan["train_ids"][role])
        ids = ids[labels[ids] >= 80]
        return features(raw[ids]), labels[ids].cuda()

    maps = plan["slot_to_class"]["heldout"]
    heads, accuracy = teachers(
        *split("teacher_fit"), *split("screen"), maps, SEED["teacher"] + 1
    )
    if min(accuracy) < CFG["competence_floor"]:
        raise RuntimeError(f"Held-out competence gate failed {accuracy}")
    official, metadata = read_pixels("test")
    truth = torch.tensor(metadata["fine_labels"], device="cuda")
    if int((truth >= 80).sum()) != 2000 or not (torch.bincount(truth) == 100).all():
        raise ValueError("Unexpected official class sizes")
    multiscale = encode(net, official)
    inputs = (multiscale - dev["mean"]) / dev["teacher_scale"]
    panel = dev["teacher_panel"]
    data = Evaluation(
        dev["features"]["candidate"],
        dev["responses"]["candidate"][:24],
        torch.stack([h(panel) for h in heads]),
        project(multiscale, dev),
        torch.stack([h(inputs) for h in heads]),
        truth,
        maps,
    )
    report = evaluate(data)
    if report["in_task_counts"] != [1000] * 8:
        raise ValueError("Invalid official estimand")
    choice = frozen["selection"]
    selected = report["part_a"][name(choice["probes"], choice["fit"], False)][
        "dual_" + str(choice["depth"])
    ]
    save(
        SUMMARY,
        {
            "freeze": approved,
            "competence": accuracy,
            "report": report,
            "validation_selected": selected,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--approved-sha256", required=True)
    score(parser.parse_args().approved_sha256)
