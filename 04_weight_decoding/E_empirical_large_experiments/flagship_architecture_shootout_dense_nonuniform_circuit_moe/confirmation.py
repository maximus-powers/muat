"""Register the audited coordinator and workers without starting a claim."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from weight_decoding import resilient_stage2_custody as ledger

from custody import authorize, commit, coordinate, from_id
from score_frozen import canonical, inspect, sha

CACHE = Path("/cache")
FROZEN = CACHE / "stage1" / "frozen"
AUDIT = Path("/referee")
IMAGES = {
    "math": "light",
    "likelihood": "lm",
    "generation": "lm",
    "live": "live",
    "plus": "fast",
    "hard": "fast",
    "retention": "fast",
}


def worker_images() -> dict[str, str]:
    return {
        **IMAGES,
        **{"large_" + g: "large_" + v for g, v in IMAGES.items() if g != "likelihood"},
    }


def prepared_inputs(identity: str, volume: ledger.Volume) -> None:
    """The coordinator calls this only from an authorized, committed dispatch intent."""
    from code_inputs import extract
    from upstream_ids import generate

    manifest, _ = inspect(FROZEN)
    plan = CACHE / "claims" / identity
    if not (plan / "plan.json").is_file() or not (plan / "0.intent").is_file():
        raise PermissionError("No committed dispatch")
    base = f"claims/{identity}/inputs/"
    with TemporaryDirectory() as directory:
        root = Path(directory)
        generate(root, part="heldout")
        records = {}
        for task in ("livecodebench", "mbpp", "humaneval", "bigcodebench"):
            selected = extract(task, selection=manifest["panels"][task]["heldout"])
            data = "".join(
                json.dumps(r, sort_keys=True) + "\n" for r in selected
            ).encode()
            (root / f"{task}-open.jsonl").write_bytes(data)
            records[task] = {
                "ids": [r.get("task_id", r.get("question_id")) for r in selected],
                "sha256": sha(data),
            }
        (root / "code_ids.json").write_bytes(canonical(records))
        files = {p.name: sha(p.read_bytes()) for p in root.iterdir()}
        for name in sorted(files):
            commit(volume, CACHE, base + name, (root / name).read_bytes())
        commit(volume, CACHE, base + "index.json", canonical(files))


def guarded_run(token: str, volume: ledger.Volume, functions: dict[str, Any]) -> str:
    permission, body = authorize(FROZEN, token, AUDIT, synthetic=False)
    if (
        set(functions) != set(worker_images())
        or permission.binding.claim_key != json.loads(body)["scope"]
    ):
        raise ValueError("Worker set or delegation changed")
    identity = sha(body)

    def spawn(key: str) -> Any:
        if not (CACHE / "claims" / identity / "inputs" / "index.json").is_file():
            prepared_inputs(identity, volume)
        arm, group = key.split("/")
        name = (
            "large_" + group
            if arm.endswith("-C1024x256") and group != "likelihood"
            else group
        )
        return functions[name].spawn(key, identity)

    return coordinate(FROZEN, CACHE, volume, token, AUDIT, spawn, from_id)


def setup(app: Any, cache: Any, referee: Any, images: dict[str, Any]) -> Any:
    """Bind read-only inputs and separate point-in-time code execution containers."""

    def worker(key: str, identity: str) -> dict[str, Any]:
        import json
        import os
        import subprocess
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as work:
            env = {
                **os.environ,
                "PYTHONPATH": "/cache/lib:/opt/lcb",
                "MPLBACKEND": "Agg",
                "OPENBLAS_NUM_THREADS": "1",
            }
            subprocess.run(
                [
                    "/opt/upstream/bin/python",
                    "/cache/stage1/frozen/shard.py",
                    key,
                    identity,
                ],
                cwd=work,
                env=env,
                check=True,
            )
            result = Path(work) / "worker.json"
            if result.is_symlink() or result.stat().st_size > 32768:
                raise ValueError("Invalid worker output")
            record: dict[str, Any] = json.loads(result.read_bytes())
            return record

    functions = {}
    for group, name in worker_images().items():
        offline = group.removeprefix("large_") in ("live", "plus", "hard", "retention")
        functions[group] = app.function(
            name="score_" + group,
            image=images[name],
            gpu="L40S",
            volumes={"/cache": cache.read_only()},
            block_network=offline,
            restrict_modal_access=offline,
            single_use_containers=True,
            serialized=True,
            include_source=False,
            timeout=7200,
            cpu=6,
            memory=49152,
            **ledger.worker_options(),
        )(worker)

    decorate = app.function(
        name="coordinator",
        image=images["image"].uv_pip_install("pyarrow"),
        volumes={"/cache": cache, "/referee": referee.read_only()},
        serialized=True,
        include_source=False,
        max_containers=1,
        timeout=7200,
        **ledger.worker_options(),
    )

    def run(token: str) -> str:
        import sys

        sys.path[:0] = ["/cache/lib", "/cache/stage1/frozen"]
        from confirmation import guarded_run

        return guarded_run(token, cache, functions)

    return decorate(run)
