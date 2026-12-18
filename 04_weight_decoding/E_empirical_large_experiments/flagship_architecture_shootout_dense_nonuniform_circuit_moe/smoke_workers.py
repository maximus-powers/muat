"""Exercise every disconnected evaluator with an unrelated model and disposable data."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

from score_frozen import canonical, require


def evaluate(label: str) -> None:
    import banks
    import weights
    from offline_assets import OFFLINE, stage
    from smoke_data import MODEL_SHA
    from upstream import environment

    require(
        all(os.getenv(k) == v for k, v in OFFLINE.items()), "Missing offline policy"
    )
    stage(Path.cwd())
    os.environ.update(environment())
    data = Path("/cache")
    root = Path.cwd() / "subset"
    root.mkdir()
    banks.HERE = weights.ROOT = root
    for path in data.iterdir():
        if path.is_file():
            shutil.copyfile(path, root / path.name)
    shutil.copyfile(data / "scripts/light_filter.py", root / "light_filter.py")
    # Select both launch configurations with the same small, unrelated checkpoint.
    large = label.startswith("large_")
    arm = "3B-C1024x256" if large else "3B"
    for folder, name in (("weights", "3B"), ("compiled", "3B-C1024x256")):
        path = root / folder / name
        path.parent.mkdir()
        path.symlink_to(data / "model", target_is_directory=True)
    known = {
        p.name: weights.digest(p) for p in (data / "model").iterdir() if p.is_file()
    }
    require(known["model.safetensors"] == MODEL_SHA, "Smoke model drift")
    prefix = "inventory-" if large else "weights-"
    (root / f"{prefix}{arm}.json").write_bytes(canonical(known))
    group = label.removeprefix("large_")
    if group in ("math", "likelihood", "generation"):
        from native_data import offline

        offline((data / "language.zip").read_bytes(), root)
        import language
        from pairing import pair

        task = {
            "math": "aime24",
            "generation": "ifeval",
            "likelihood": "leaderboard_bbh",
        }[group]
        group = "generate" if group == "generation" else group
        language.GROUPS[group] = (task,)
        language.execute(arm, group)
        (receipt,) = (root / "open" / arm / group).glob("*/receipt.json")
        values = pair(receipt, json.loads(receipt.read_bytes()))
        require(
            set(values) == {task} and len(values[task]) == 1, "Missing native grade"
        )
    elif group == "retention":
        from language import checkpoint
        from retention import measurements

        result = measurements(
            str(checkpoint(arm)), [[0, 0, "Name a tree.", "A maple is a tree."]]
        )
        require(
            len(result["eos"]) == len(result["repetition"]) == 1
            and result["nll_count"] > 0
            and math.isfinite(result["perplexity"]),
            "Missing retention metrics",
        )
    elif group in ("code", "live"):
        import code_tasks

        code_tasks.run("humaneval" if group == "code" else "livecodebench", arm)
        require(
            len(json.loads(Path("receipt.json").read_bytes())["scores"]) == 1,
            "Missing code grade",
        )
    else:
        import batch_code

        task = {"plus": "humaneval", "hard": "bigcodebench", "mbpp": "mbpp"}[group]
        batch_code.run(arm, (task,))
        scores = json.loads(Path("receipt.json").read_bytes())["code"][task]["statuses"]
        require(len(scores) == 1, "Missing code status")


def probe(label: str) -> str:
    import os
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(
            ["/opt/upstream/bin/python", "/cache/scripts/smoke_workers.py", label],
            cwd=work,
            env={
                **os.environ,
                "PATH": "/opt/upstream/bin:" + os.environ["PATH"],
                "PYTHONPATH": "/cache/lib:/opt/lcb",
                "MPLBACKEND": "Agg",
                "OPENBLAS_NUM_THREADS": "1",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=False,
        )
        if result.returncode or "Graded " + label not in result.stdout.splitlines():
            raise RuntimeError(label + ": " + result.stdout[-3500:])
        return "exit 0, one item graded"


def run() -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from tempfile import TemporaryDirectory

    import modal

    from confirmation import worker_images
    from modal_runs import images
    from smoke_data import prepare

    app = modal.App("muat-study45-disconnected-smoke")
    routes = {
        **worker_images(),
        "code": "code",
        "mbpp": "fast",
        "large_mbpp": "large_fast",
    }
    pool = images()
    require(set(routes.values()) == pool.keys() - {"image", "merge"}, "Untested image")
    with TemporaryDirectory() as tmp, modal.Volume.ephemeral() as cache:
        root = Path(tmp)
        prepare(root)
        with cache.batch_upload() as batch:
            batch.put_directory(root, "/")
        functions = {
            group: app.function(
                name="smoke_" + group,
                image=pool[name],
                gpu="L4",
                volumes={"/cache": cache.read_only()},
                block_network=True,
                restrict_modal_access=True,
                single_use_containers=True,
                serialized=True,
                include_source=False,
                timeout=1800,
                cpu=6,
                memory=49152,
                retries=0,
                nonpreemptible=False,
            )(probe)
            for group, name in routes.items()
        }
        with app.run(), ThreadPoolExecutor(max_workers=6) as executor:
            print(app.app_id, flush=True)
            calls = {
                executor.submit(f.remote, group): group
                for group, f in functions.items()
            }
            failures = []
            for call in as_completed(calls):
                group = calls[call]
                error = call.exception()
                if error is None:
                    print(group, routes[group], call.result(), flush=True)
                else:
                    print(group, error, flush=True)
                    failures.append(group)
            require(not failures, f"Disconnected smoke failed for {failures}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        label = sys.argv[1]
        evaluate(label)
        print("Graded", label)
