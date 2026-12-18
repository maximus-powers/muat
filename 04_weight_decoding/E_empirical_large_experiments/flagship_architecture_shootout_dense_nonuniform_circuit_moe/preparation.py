"""Read-only input and checkpoint checks shared by preflight and confirmation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from banks import read
from code_inputs import extract
from config_check import verify_config
from native_data import build
from score_frozen import ARMS, canonical, file_sha, require, sha, verified
from upstream_ids import generate

CODE = ("livecodebench", "mbpp", "humaneval", "bigcodebench")


def materialize(root: Path, panels: dict[str, Any]) -> dict[str, str]:
    generate(root, part="heldout")
    build(root / "language.zip")
    records = {}
    for task in CODE:
        indices = panels[task]["heldout"]
        selected = extract(task, selection=indices)
        ids = [r.get("task_id", r.get("question_id")) for r in selected]
        require(len(set(ids)) == len(indices) and all(ids), "Invalid native IDs")
        data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in selected).encode()
        (root / f"{task}-open.jsonl").write_bytes(data)
        records[task] = {"ids": ids, "sha256": sha(data)}
    (root / "code_ids.json").write_bytes(canonical(records))
    return {p.name: file_sha(root, p.name) for p in root.iterdir()}


def inventory(cache: Path, study: Path, manifest: dict[str, Any]) -> None:
    for name, expected in manifest["packages"].items():
        require(
            file_sha(cache, "lib/" + name.split("/src/")[1]) == expected,
            "Package drift",
        )
    screen = json.loads(verified(study, "screen.json"))
    questions = json.loads(verified(cache, "stage1/texts.json"))["benchmark"]
    require(
        sha(json.dumps(questions).encode()) == screen["corpus_sha256"], "Question drift"
    )
    for bank, expected in screen["bank_sha256"].items():
        rows = json.loads(verified(cache, f"stage1/{bank}.json"))
        require(sha(json.dumps(rows).encode()) == expected, "Bank drift")
    for arm in ARMS:
        stock = arm in ("3B", "7B")
        label = "weights" if stock else "inventory"
        known = json.loads(verified(study, f"results/{arm}.json"))["checkpoint"]
        require(
            json.loads(verified(cache, f"stage1/{label}-{arm}.json")) == known,
            "Inventory drift",
        )
        folder = cache / "stage1" / ("weights" if stock else "compiled") / arm
        require(
            not folder.parent.is_symlink() and not folder.is_symlink(),
            "Linked checkpoint",
        )
        require(
            {p.name for p in folder.iterdir() if p.is_file()} == set(known),
            "Missing checkpoint files",
        )
        for name in known:
            path = folder / name
            require(
                not path.is_symlink() and path.stat().st_size > 0,
                "Invalid checkpoint file",
            )
        for name in ("config.json", "generation_config.json"):
            require(file_sha(folder, name) == known[name], "Configuration drift")
        verify_config(cache / "stage1" / "weights" / arm[:2], folder)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        index = materialize(Path(directory), read("split.json")["panels"])
        Path("confirmation_inputs.json").write_bytes(canonical(index))
