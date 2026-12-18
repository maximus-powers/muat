from pathlib import Path
from typing import Any

import modal


def isolated(
    source: str, suite: str, rows: list[dict[str, Any]], batch: dict[str, Any]
) -> dict[str, Any]:
    import sys

    Path("/tmp/code_scores.py").write_text(source)
    sys.path.insert(0, "/tmp")
    from code_scores import score

    return score(suite, rows, batch)


def measure_arm(name: str, vol: Any) -> tuple[str, float, str]:
    import subprocess
    import time

    vol.reload()
    start = time.monotonic()
    script = 'set -e; exec 2>&1; cd /cache/stage1; if ! test -d /tmp/p; then cp -r packages /tmp/p; uv pip install --system --no-deps --quiet /tmp/p/02*/beh* /tmp/p/03*/beh* -e /tmp/p/04*/weight-*; fi; python -u harness.py "$1"'
    result = subprocess.run(
        ["bash", "-lc", script, "run", name], stdout=subprocess.PIPE, text=True
    )
    vol.commit()
    return (
        name,
        round(time.monotonic() - start, 2),
        result.stdout[-1200:] if result.returncode else "",
    )


def open_queue(image: Any, vol: Any, names: list[str]) -> None:
    app = modal.App("study43-open")
    run = app.function(
        image=image,
        gpu=["L40S", "L4"],
        volumes={"/cache": vol},
        cpu=5,
        memory=40960,
        max_containers=6,
        serialized=True,
        retries=0,
        timeout=1800,
    )(measure_arm)
    with modal.enable_output(), app.run(detach=True):
        handles = [run.spawn(n, vol) for n in names]
        print([h.object_id for h in handles], flush=True)
        for call in handles:
            try:
                print(call.get(), flush=True)
            except Exception as exc:
                print(call.object_id, type(exc).__name__, str(exc)[:300], flush=True)


def select_family(family: str, vol: Any) -> str:
    import subprocess

    vol.reload()
    line = "set -e; exec 2>&1; cd /cache/stage1; if ! test -d /tmp/p; then cp -r packages /tmp/p; uv pip install --system --no-deps --quiet /tmp/p/02*/beh* /tmp/p/03*/beh* -e /tmp/p/04*/weight-*; fi; python -c 'from weight_decoding.circuit_of_experts import _save_receiver_settings'; python adaptive.py \"$@\""
    result = subprocess.run(
        ["bash", "-lc", line, "run", *family.split("_")],
        stdout=subprocess.PIPE,
        text=True,
    )
    if result.returncode:
        raise ValueError(result.stdout[-1000:])
    vol.commit()
    return result.stdout[-220:]


def collect_open(
    initial: list[str], volume: Any, judge: Any, follow: Any, measure: Any, large: Any
) -> dict[str, int]:
    import json
    import time

    root = Path("/cache/stage1")
    known = set(initial)
    running: dict[tuple[str, str], Any] = {}
    previous = None

    def read(path: Path) -> Any:
        return json.loads(path.read_bytes())

    def ready(name: str, suite: str) -> bool:
        base = root / ("v2/open" if suite == "gsm8k" else "open")
        return (base / name / (suite + ".json")).exists()

    source = (root / "code_scores.py").read_text()
    data = {s: read(root / "data" / (s + ".json")) for s in ("humaneval", "mbpp")}
    while True:
        modified = False
        for key, call in list(running.items()):
            name, op = key
            try:
                out = call.get(timeout=0)
            except TimeoutError:
                continue
            del running[key]
            if op == "select":
                print("Updated", name, out, flush=True)
            elif op == "measure":
                if out[2]:
                    raise ValueError(out)
                print("Measured", out, flush=True)
            else:
                dest = root / "open" / name / (op + "_outcomes.json")
                dest.write_text(json.dumps(out))
                modified = True
        if modified:
            volume.commit()
        volume.reload()
        tracks = {p.stem: read(p) for p in (root / "adaptive").glob("*.json")}
        arms = {
            p.name.removesuffix(".fit.json")
            for p in (root / "inventory").glob("*.fit.json")
        }
        for family, state in tracks.items():
            pending = state.get("pending")
            if (
                pending
                and ready(pending, "guard")
                and (family, "select") not in running
            ):
                running[(family, "select")] = follow.spawn(family, volume)
        for name in sorted(arms - known):
            known.add(name)
            dispatch = large if "_1024_" in name else measure
            running[(name, "measure")] = dispatch.spawn(name, volume)
        completed = 0
        for name in sorted(arms):
            for suite in data:
                if (
                    ready(name, suite)
                    and not ready(name, suite + "_outcomes")
                    and (name, suite) not in running
                ):
                    batch = read(root / "open" / name / (suite + ".json"))
                    rows = [data[suite][i] for i in batch["indices"]]
                    running[(name, suite)] = judge.spawn(source, suite, rows, batch)
            completed += int(
                all(
                    ready(name, k)
                    for k in (
                        "math",
                        "gsm8k",
                        "arc",
                        "ifeval",
                        "guard",
                        "humaneval_outcomes",
                        "mbpp_outcomes",
                    )
                )
            )
        done = sum("selected" in s for s in tracks.values())
        counts = dict(
            checkpoints=len(arms),
            fully_scored=completed,
            trajectories=done,
            jobs=len(running),
        )
        if previous != counts:
            print(counts, flush=True)
            previous = counts
        if done == 36 and completed == len(arms) and not running:
            return counts
        time.sleep(30)


def finish_open(image: Any, vol: Any, initial: list[str]) -> None:
    app = modal.App("study43-reduce-open")
    opts = dict(image=image, serialized=True, retries=0)
    calc = app.function(
        **opts,
        block_network=True,
        single_use_containers=True,
        max_containers=10,
        cpu=4,
        memory=8192,
        timeout=1200,
    )(isolated)
    more = app.function(
        **opts,
        volumes={"/cache": vol},
        cpu=8,
        memory=45056,
        max_containers=6,
        timeout=2400,
    )(select_family)
    gpu = app.function(
        **opts,
        volumes={"/cache": vol},
        gpu=["L40S", "L4"],
        cpu=5,
        memory=40960,
        max_containers=6,
        timeout=1800,
    )(measure_arm)
    large = app.function(
        image=image_spec(wide=True),
        serialized=True,
        retries=0,
        volumes={"/cache": vol},
        gpu=["L40S", "L4"],
        cpu=5,
        memory=40960,
        max_containers=6,
        timeout=1800,
        name="large_dictionary",
    )(measure_arm)
    driver = app.function(
        **opts,
        volumes={"/cache": vol},
        cpu=1,
        memory=4096,
        timeout=21600,
        max_containers=1,
    )(collect_open)
    with modal.enable_output(), app.run(detach=True):
        handle = driver.spawn(initial, vol, calc, more, gpu, large)
        print(handle.object_id, flush=True)
        print(handle.get(), flush=True)


def image_spec(*, wide: bool = False) -> Any:
    image = (
        modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "libgomp1", "curl")
        .uv_pip_install(
            "torch==2.9.0",
            "transformers==4.57.6",
            "accelerate==1.12.0",
            "scipy==1.16.3",
            "safetensors==0.7.0",
            "huggingface_hub==0.36.0",
            "numpy==2.2.6",
            "uv",
        )
        .env(
            {
                "OMP_NUM_THREADS": "4",
                "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            }
        )
    )
    result = (
        image.uv_pip_install(
            "vllm==0.21.0" if wide else "vllm==0.11.2",
            "transformers==4.57.6",
            "lm_eval[ifeval]==0.4.9.2",
            "lighteval==0.13.0",
            "typer==0.21.0",
            "datasets==4.4.2",
            "numpy==2.2.6",
            "huggingface_hub==0.36.0",
            "tempdir",
            "appdirs",
            "wget",
            "fire",
            "tree-sitter==0.23.2",
            "tree-sitter-python",
            "psutil",
        )
        .run_commands(
            "uv pip install --system --no-deps evalplus==0.3.1",
            'python -c \'import nltk; nltk.download("punkt_tab"); nltk.download("punkt")\'',
        )
        .run_commands(
            "uv pip install --system --no-deps tree-sitter==0.25.2",
            "python -c 'from evalplus.sanitize import sanitize; print(sanitize(\"x = 1\"))'",
        )
    )
    return result.env({"VLLM_USE_FLASHINFER_SAMPLER": "0"}) if wide else result
