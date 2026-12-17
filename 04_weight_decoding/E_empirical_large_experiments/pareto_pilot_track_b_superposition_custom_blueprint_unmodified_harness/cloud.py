"""Run development only, on L4 workers with separate read-only evaluation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

from runtime import runtime


def image() -> modal.Image:
    here = Path(__file__).resolve().parent
    # A serialized function can import cloud again inside the mounted image.
    if here.name == "study" and (here.parent / "config.json").is_file():
        return runtime()
    repo = here.parents[2]
    src = repo / "04_weight_decoding/weight-decoding/src"
    im = runtime()
    for name, path in {
        "weight_decoding": src / "weight_decoding",
        "weight_editing": src / "weight_editing",
        "behavioral_fingerprinting": repo
        / "02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting",
        "behavioral_algebra": repo
        / "03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra",
    }.items():
        im = im.add_local_dir(path, "/opt/packages/" + name, ignore=["__pycache__"])
    return im.add_local_dir(
        here, "/opt/study", ignore=["__pycache__", "results"]
    ).add_local_file(
        src.parent / "configs/superposition_custom_blueprint_compiler.json",
        "/opt/config.json",
    )


app = modal.App("blueprint-development")
vol = modal.Volume.from_name("muat-blueprint-development")
im = image()


@app.function(
    image=im,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=1800,
    volumes={"/cache": vol.read_only()},
    block_network=True,
    restrict_modal_access=True,
    serialized=True,
    include_source=False,
    max_containers=4,
    scaledown_window=2,
)
def score(arm: str, panel: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    try:
        from harness import PROSE, evaluate

        cfg = json.loads(Path("/opt/config.json").read_text())
        folder = (
            Path("/cache") / ("sources" if arm in cfg["models"] else "candidates") / arm
        )
        data = evaluate(folder, cfg, panel, PROSE)
    except (RuntimeError, ValueError, OSError, ImportError, KeyError, ArithmeticError):
        import traceback

        data = {"error": traceback.format_exc()[-4500:]}
    return dict(arm=arm, seconds=time.monotonic() - started, **data)


@app.function(
    image=im,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=1800,
    volumes={"/cache": vol},
    serialized=True,
    include_source=False,
    max_containers=3,
    scaledown_window=2,
)
def build(arm: str, banks: dict[str, list[str]]) -> dict[str, Any]:
    started = time.monotonic()
    try:
        from develop import compile_arm

        vol.reload()
        print("Compiling", arm, flush=True)
        data = compile_arm(arm, json.loads(Path("/opt/config.json").read_text()), banks)
        vol.commit()
    except (RuntimeError, ValueError, OSError, ImportError, KeyError, ArithmeticError):
        import traceback

        data = {"error": traceback.format_exc()[-4500:]}
    return dict(arm=arm, seconds=time.monotonic() - started, build=True, **data)


if __name__ == "__main__":
    from panel import check, probes, rows

    cfg = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "weight-decoding/configs/superposition_custom_blueprint_compiler.json"
        ).read_text()
    )
    panel = rows(cfg)
    banks = probes(panel)
    check(banks, panel)
    with modal.enable_output(), app.run():
        fn, inputs, arms = (
            (build, banks, sys.argv[2:])
            if sys.argv[1] == "build"
            else (score, panel, sys.argv[1:])
        )
        for result in fn.map(arms, [inputs] * len(arms), order_outputs=False):
            with open("/tmp/attempts.jsonl", "a") as f:
                print(json.dumps(result), file=f)
            print(result, flush=True)
