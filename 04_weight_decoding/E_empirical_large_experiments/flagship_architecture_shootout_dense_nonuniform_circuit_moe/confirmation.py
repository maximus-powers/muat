"""Check inputs, run the synthetic exercise, confirm with an audit, or export."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from weight_decoding import resilient_stage2_custody as ledger

from custody import authorize, check_custody, commit, coordinate, copy_export, from_id
from score_frozen import (
    FROZEN_PATH,
    SPOOL,
    canonical,
    file_sha,
    inspect,
    require,
    sha,
    verified,
)

CACHE = Path("/cache")
FROZEN = CACHE / FROZEN_PATH
AUDIT = Path("/referee")
DATA_DEPS = ["datasets==4.8.5", "xxhash==3.5.0", "pyarrow==26.0.1", "pandas==3.1.2"]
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


def preflight(identity: str | None = None, volume: ledger.Volume | None = None) -> str:
    """Stage an immutable input set before the ledger consumes any authorization."""
    from preparation import inventory, materialize

    status = check_custody(CACHE, sealed=identity is None)
    manifest, _ = inspect(FROZEN)
    inventory(CACHE, FROZEN, manifest)
    expected = verified(FROZEN, "confirmation_inputs.json")
    index = json.loads(expected)
    base = f"{SPOOL}/prepared/{identity}/"

    def check() -> None:
        require(verified(CACHE, base + "index.json") == expected, "Input index drift")
        for name, digest in index.items():
            require(file_sha(CACHE, base + name) == digest, "Corrupt input " + name)

    if identity is not None and (CACHE / base / "index.json").exists():
        check()
    else:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            require(
                canonical(materialize(root, manifest["panels"])) == expected,
                "Input drift",
            )
            if identity is not None:
                if volume is None:
                    raise ValueError("Missing staging volume")
                for name in sorted(index):
                    commit(volume, CACHE, base + name, verified(root, name))
                commit(volume, CACHE, base + "index.json", expected)
                volume.reload()
                check()
    return status + " Checkpoint inventories and confirmation inputs verified."


def guarded_run(token: str, volume: ledger.Volume, functions: dict[str, Any]) -> str:
    check_custody(CACHE, sealed=False)
    permission, body = authorize(FROZEN, token, AUDIT, synthetic=False)
    if (
        set(functions) != set(worker_images())
        or any(not callable(getattr(f, "spawn", None)) for f in functions.values())
        or permission.binding.claim_key != json.loads(body)["scope"]
    ):
        raise ValueError("Worker set or delegation changed")
    identity = sha(body)

    def prepare() -> None:
        preflight(identity, volume)

    def spawn(key: str) -> Any:
        arm, group = key.split("/")
        name = (
            "large_" + group
            if arm.endswith("-C1024x256") and group != "likelihood"
            else group
        )
        return functions[name].spawn(key, identity)

    return coordinate(
        FROZEN, CACHE / SPOOL, volume, token, AUDIT, spawn, from_id, prepare=prepare
    )


def register_functions(
    app: Any, cache: Any, referee: Any, images: dict[str, Any]
) -> dict[str, Any]:
    """Bind read-only inputs and separate point-in-time code execution containers."""

    directory = str(FROZEN)

    def worker(key: str, identity: str) -> dict[str, Any]:
        import json
        import os
        import subprocess
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as work:
            env = {
                **os.environ,
                "PATH": "/opt/upstream/bin:" + os.environ.get("PATH", ""),
                "PYTHONPATH": "/cache/lib:/opt/lcb",
                "MPLBACKEND": "Agg",
                "OPENBLAS_NUM_THREADS": "1",
            }
            subprocess.run(
                [
                    "/opt/upstream/bin/python",
                    directory + "/shard.py",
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
        functions[group] = app.function(
            name="score_" + group,
            image=images[name],
            gpu="L40S",
            volumes={"/cache": cache.read_only()},
            block_network=True,
            restrict_modal_access=True,
            single_use_containers=True,
            serialized=True,
            include_source=False,
            timeout=7200,
            cpu=6,
            memory=49152,
            retries=0,
            nonpreemptible=False,
        )(worker)

    decorate = app.function(
        name="coordinator",
        gpu=None,
        image=images["image"].uv_pip_install(DATA_DEPS),
        volumes={"/cache": cache, "/referee": referee.read_only()},
        serialized=True,
        include_source=False,
        max_containers=1,
        timeout=14400,
        **ledger.worker_options(),
    )

    def run(token: str, expected: dict[str, str]) -> str:
        import sys

        sys.path[:0] = ["/cache/lib", directory]
        from confirmation import FROZEN, guarded_run
        from score_frozen import inspect, require

        cache.reload()
        require(inspect(FROZEN)[1] == expected, "Mounted freeze differs from CLI")
        return guarded_run(token, cache, functions)

    return {
        "coordinator": decorate(run),
        **{"score_" + group: f for group, f in functions.items()},
    }


def setup(app: Any, cache: Any, referee: Any, images: dict[str, Any]) -> Any:
    return register_functions(app, cache, referee, images)["coordinator"]


def check_registration() -> None:
    """Ask Modal to create every function without submitting any inputs."""
    import modal

    from modal_runs import images

    app = modal.App("muat-architecture-registration")
    expected = {"coordinator", *("score_" + group for group in worker_images())}
    with modal.Volume.ephemeral() as cache, modal.Volume.ephemeral() as referee:
        functions = register_functions(app, cache, referee, images())
        with app.run():
            require(set(functions) == expected, "Incomplete registration")
            ids = {f.object_id for f in functions.values()}
            require(len(ids) == len(expected) and all(ids), "Missing function ID")
            print(
                app.app_id,
                f"Registered {len(ids) - 1} L40S functions and one CPU coordinator. No calls submitted.",
            )


def main(argv: list[str] | None = None) -> None:
    import argparse

    import modal

    from modal_runs import VOLUME, images, smoke

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--check-registration", action="store_true")
    mode.add_argument("--register-and-confirm", action="store_true")
    mode.add_argument("--export", type=Path)
    mode.add_argument("--smoke-ephemeral", action="store_true")
    parser.add_argument("--token")
    parser.add_argument("--referee-volume")
    args = parser.parse_args(argv)
    if args.register_and_confirm:
        if not args.token or not args.referee_volume or args.referee_volume == VOLUME:
            parser.error(
                "Confirmation requires --token and a separate --referee-volume"
            )
    elif args.token is not None or args.referee_volume is not None:
        parser.error("Only confirmation accepts authorization arguments")
    if args.check_registration:
        check_registration()
        return
    if args.smoke_ephemeral:
        smoke()
        return
    root = Path(__file__).resolve().parent
    _, binding = inspect(root)
    cache = modal.Volume.from_name(VOLUME)
    if args.export:

        def fetch(name: str) -> bytes:
            return b"".join(cache.read_file(FROZEN_PATH + "/heldout/" + name))

        print(copy_export(root, args.export, fetch))
        return
    if args.preflight:
        app = modal.App("muat-architecture-preflight")
        directory = str(FROZEN)

        @app.function(
            image=images()["image"].uv_pip_install(DATA_DEPS),
            volumes={"/cache": cache.read_only()},
            serialized=True,
            include_source=False,
            retries=0,
            nonpreemptible=True,
            timeout=14400,
        )
        def check(expected: dict[str, str]) -> str:
            import sys

            sys.path[:0] = ["/cache/lib", directory]
            from confirmation import FROZEN, preflight
            from score_frozen import inspect, require

            require(inspect(FROZEN)[1] == expected, "Mounted freeze differs from CLI")
            return preflight()

        with app.run():
            print(check.remote(binding))
        return

    app = modal.App("muat-architecture-confirmation")
    referee = modal.Volume.from_name(str(args.referee_volume))
    coordinator = setup(app, cache, referee, images())
    with app.run(detach=True):
        call = coordinator.spawn(args.token, binding)
        print(app.app_id, call.object_id, flush=True)
        print(call.get())


if __name__ == "__main__":
    main()
