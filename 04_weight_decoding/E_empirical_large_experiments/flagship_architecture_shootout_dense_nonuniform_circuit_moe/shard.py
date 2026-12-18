"""Consume one signed dispatch on a read-only worker mount."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import banks
import weights
from offline_assets import stage
from score_frozen import (
    FROZEN_PATH,
    GROUPS,
    SCOPE,
    SPOOL,
    canonical,
    inspect,
    plan,
    require,
    sha,
    verified,
)
from upstream import environment


def view(cache: Path, target: Path, key: str, identity: str) -> dict[str, list[int]]:
    require(re.fullmatch("[a-f0-9]{64}", identity) is not None, "Invalid claim name")
    study = cache / FROZEN_PATH
    manifest, binding = inspect(study)
    names = plan(manifest["arms"])
    require(key in names, "Unknown shard")
    proof = {
        "status": "independent-pass",
        "scope": SCOPE,
        "synthetic": False,
        "binding": binding,
    }
    expected = sha(canonical({**proof, "audit_sha256": sha(canonical(proof))}))
    require(identity == expected, "Wrong audit identity")
    prefix = f"{SPOOL}/claims/{identity}/"
    # The locked ledger records the CPU coordinator policy. The frozen
    # registration in confirmation.py separately sets the GPU worker policy.
    record = json.loads(verified(cache, prefix + "plan.json"))
    require(
        record["claim"] == identity
        and record["execution"] == identity
        and record["approval"]["scope"] == SCOPE
        and record["approval"]["binding"] == {"claim_key": SCOPE, **binding}
        and record["workers"] == list(names)
        and record["options"] == {"retries": 0, "nonpreemptible": True},
        "Changed dispatch",
    )
    require(
        json.loads(verified(cache, prefix + str(names.index(key)) + ".intent")) == key,
        "No dispatch intent",
    )
    arm, group = key.split("/")
    target.mkdir()
    mapping = {t: v["heldout"] for t, v in manifest["panels"].items()}
    # Reuse the exact open-panel adapters in a private directory containing
    # only this claim's selected IDs. Frozen files stay on a read-only mount.
    (target / "split.json").write_bytes(
        canonical(
            {
                "panels": {k: {"open": v} for k, v in mapping.items()},
                "audit": banks.read("split.json")["audit"],
            }
        )
    )
    (target / "texts.json").symlink_to(cache / "stage1" / "texts.json")
    for directory in ("weights", "compiled"):
        (target / directory).symlink_to(
            cache / "stage1" / directory, target_is_directory=True
        )
    for name in ("light_filter.py", "sources.json", "screen.json"):
        shutil.copyfile(study / name, target / name)
    inventory = banks.read(f"results/{arm}.json")["checkpoint"]
    label = "weights" if arm in ("3B", "7B") else "inventory"
    (target / f"{label}-{arm}.json").write_bytes(canonical(inventory))
    prefix = f"{SPOOL}/prepared/{identity}/"
    index = json.loads(verified(cache, prefix + "index.json"))
    require(index == banks.read("confirmation_inputs.json"), "Input index drift")
    for name in ["row_map.json", "open_ids.json", "code_ids.json"] + [
        t + "-open.jsonl"
        for t in GROUPS[group]
        if t in ("livecodebench", "humaneval", "mbpp", "bigcodebench")
    ]:
        data = verified(cache, prefix + name)
        require(sha(data) == index[name], "Unbound data")
        (target / name).write_bytes(data)
    if group in ("math", "generation", "likelihood"):
        from native_data import offline

        data = verified(cache, prefix + "language.zip")
        require(sha(data) == index["language.zip"], "Dataset cache drift")
        offline(data, target)
    return mapping


def score(key: str, identity: str) -> dict[str, Any]:
    stage(Path.cwd())
    os.environ.update(environment())
    target = Path.cwd() / "subset"
    mapping = view(Path("/cache"), target, key, identity)
    banks.HERE = target
    weights.ROOT = target
    arm, group = key.split("/")
    from language import checkpoint, execute

    if group == "retention":
        from retention import measurements

        rows = json.loads(verified(Path("/cache"), "stage1/G_heldout.json"))
        require(
            len(rows) == 64
            and banks.sha(json.dumps(rows))
            == banks.read("screen.json")["bank_sha256"]["G_heldout"],
            "Bank changed",
        )
        return {"G_heldout": measurements(str(checkpoint(arm)), rows)}
    if group in ("math", "generation", "likelihood"):
        from pairing import pair

        task_group = "generate" if group == "generation" else group
        execute(arm, task_group)
        (receipt,) = (target / "open" / arm / task_group).glob("*/receipt.json")
        values = pair(receipt, json.loads(receipt.read_bytes()))
    else:
        if group == "live":
            import code_tasks

            code_tasks.run("livecodebench", arm)
            records = {"livecodebench": json.loads(Path("receipt.json").read_bytes())}
        else:
            import batch_code

            batch_code.run(arm, GROUPS[group])
            records = json.loads(Path("receipt.json").read_bytes())["code"]
        values = {
            t: [
                r["scores"][i] if group == "live" else r["statuses"][i]
                for i in banks.read("code_ids.json")[t]["ids"]
            ]
            for t, r in records.items()
        }
    return {
        t: {str(i): v for i, v in zip(mapping[t], row, strict=True)}
        for t, row in values.items()
    }


if __name__ == "__main__":
    _, shard_key, claim = sys.argv
    Path("worker.json").write_bytes(
        canonical(
            {"worker": shard_key, "claim": claim, "scores": score(shard_key, claim)}
        )
    )
