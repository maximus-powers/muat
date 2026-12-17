"""Open-only dispatch. Require verified stock before every edited evaluation."""

from __future__ import annotations

from pathlib import Path

import modal

from .custody import RESOURCES, VERSION
from .harness import LCB_COMMIT, PINS, SHOTS, TASKS
from .policy import SIZES, matrix
from .replay import read, screen_complete


def package(task: str) -> str:
    if task not in TASKS:
        raise ValueError(task)
    if task in SHOTS:
        return "lm_eval"
    if task in ("humaneval", "mbpp"):
        return "evalplus"
    if task in ("bigcodebench", "livecodebench"):
        return task
    return "lighteval"


def runtime(study: Path, task: str) -> modal.Image:
    name = package(task)
    requirements = {
        "lm_eval": [
            "lm-eval[hf,ifeval,math]==" + PINS["lm_eval"],
            "transformers==4.57.3",
            "datasets==4.8.5" if task == "ifeval" else "datasets==3.6.0",
        ],
        "lighteval": [
            "lighteval==" + PINS["lighteval"],
            "transformers==4.57.3",
            "datasets==4.4.1",
            "xxhash==3.5.0",
            "torch==2.8.0",
        ],
        "evalplus": [
            "evalplus==" + PINS["evalplus"],
            "transformers==4.57.3",
            "accelerate==1.12.0",
            "torch==2.8.0",
        ],
        "bigcodebench": ["bigcodebench==" + PINS["bigcodebench"]],
        "livecodebench": [
            "git+https://github.com/LiveCodeBench/LiveCodeBench.git@" + LCB_COMMIT,
            "datasets==4.8.5" if task == "ifeval" else "datasets==3.6.0",
        ],
    }[name]
    im = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "build-essential")
        .pip_install(*requirements, "scipy")
        .env(
            {
                "PYTHONPATH": "/opt/packages",
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "HF_HOME": "/cache/" + VERSION + "/offline/" + name,
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
    )
    repo = study.parents[2]
    for section, dist in [
        ("02_behavioral_fingerprinting", "behavioral-fingerprinting"),
        ("03_behavioral_algebra", "behavioral-algebra"),
        ("04_weight_decoding", "weight-decoding"),
    ]:
        for src in (repo / section / dist / "src").iterdir():
            if (src / "__init__.py").is_file():
                im = im.add_local_dir(
                    src, "/opt/packages/" + src.name, ignore=["**/__pycache__/**"]
                )
    return im.add_local_dir(
        Path(__file__).parent, "/opt/packages/pilot", ignore=["**/__pycache__/**"]
    )


def launch_score(study: Path, arm: str, task: str) -> None:
    launch_panel(study, [arm], [task], 1)


def launch_panel(
    study: Path, arms: list[str], tasks: list[str], limit: int = 1
) -> None:
    import evalplus_open
    import live_open

    from .batch import lm_group
    from .batch import runtime as grouped
    from .batch_light import light_group
    from .custody import A
    from .freeze import model_record, snapshot, stock_panel
    from .observations import verify_runs
    from .schedule import dispatch

    screen_complete(read(study / "results/prompt_screen.json"))
    if (
        study.name != A
        or not 1 <= limit <= 8
        or len(set(arms)) != len(arms)
        or not arms
        or not tasks
        or len(tasks) != len(set(tasks))
    ):
        raise ValueError("Invalid panel")
    runners = {package(task) for task in tasks}
    if runners <= {"evalplus", "bigcodebench"}:
        runner = "code"
    else:
        (runner,) = runners
    cache = snapshot(study)
    history = verify_runs(study)
    eligible = matrix()
    if any(arm not in SIZES for arm in arms):
        stock_panel(study, cache)
    jobs = {}
    files = {}
    for arm in arms:
        if arm not in SIZES and arm not in eligible:
            raise ValueError("Unknown arm")
        pending = []
        for task in tasks:
            if arm in eligible and eligible[arm][task] != "eligible":
                if len(arms) == len(tasks) == 1:
                    raise PermissionError("Quarantined cell")
                continue
            old = history.get(arm + "-ifeval", {}).get("call_id")
            if any(
                p.parent.name != old
                for p in (cache / "open" / arm / task).glob("*/receipt.json")
            ):
                continue
            pending.append(task)
        if not pending:
            continue
        files[arm] = model_record(study, cache, arm, history)["files"]
        jobs[arm.replace("/", "-") + "-" + "-".join(sorted(pending))] = (
            A,
            arm,
            pending,
            files[arm],
        )
    if not jobs:
        return
    active = list(files)
    if runner == "livecodebench":
        live_open.launch(study, active, files, limit)
        return
    if runner == "code":
        evalplus_open.launch(study, active, tasks, files, limit)
        return
    app = modal.App("track-a-" + runner)
    volume = modal.Volume.from_name(RESOURCES[A][0])
    fn = app.function(
        image=grouped(study, runner),
        cpu=4,
        memory=49152,
        gpu="L40S",
        volumes={"/cache": volume},
        single_use_containers=True,
        max_containers=limit,
        retries=0,
        timeout=10800,
        serialized=True,
        include_source=False,
    )(lm_group if runner == "lm_eval" else light_group)
    dispatch(study, app, fn, jobs)
