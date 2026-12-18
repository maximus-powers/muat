"""CPU-only checks of frozen entry points and canonical code references."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from upstream import environment, evaluator


def verify(label: str) -> None:
    os.environ.update(environment())

    def check(command: list[str]) -> None:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        print(*command, "exit 0")

    if label.endswith(("lm", "light")):
        name, expected = (
            ("lm_eval", "0.4.13") if label.endswith("lm") else ("lighteval", "0.13.0")
        )
        if version(name) != expected:
            raise ValueError(name)
        check([evaluator(name), "--help"])
        verify_cache(name)
    elif label.endswith("live"):
        Path("lcb_runner").symlink_to("/opt/lcb/lcb_runner", target_is_directory=True)
        check([sys.executable, "-m", "lcb_runner.runner.main", "--help"])
        print("LiveCodeBench", Path("/opt/revision").read_text().strip())
    else:
        for name, expected in (("bigcodebench", "0.2.5"), ("evalplus", "0.3.1")):
            if version(name) != expected or version("Faker") != "37.4.0":
                raise ValueError(name)
            check([evaluator(name + ".evaluate"), "--", "--help"])
        if Path("references.jsonl").exists():
            references()
    if label != "code":
        check([sys.executable, "-c", "import vllm"])
        print("vLLM", version("vllm"))


def verify_cache(name: str) -> None:
    from banks import read
    from native_data import offline

    offline(Path("language.zip").read_bytes(), Path.cwd())
    import nltk
    from datasets import load_dataset

    for resource in ("punkt", "punkt_tab"):
        nltk.data.find("tokenizers/" + resource)
    audit = read("split.json")["audit"]
    spec = read("sources.json")
    tasks = (
        ("math_500", "aime24", "aime25")
        if name == "lighteval"
        else (
            "ifeval",
            "mmlu_pro",
            "leaderboard_bbh",
            "leaderboard_musr",
            "minerva_math",
        )
    )
    for task in tasks:
        configs: list[str | None] = ["default"] if name == "lighteval" else [None]
        if task in ("minerva_math", "leaderboard_bbh"):
            configs = sorted(audit[task]["survivors"])
        for config in configs:
            rows = load_dataset(
                spec[task]["dataset"],
                config,
                revision=spec[task]["revision"] if name == "lighteval" else None,
            )
            if not rows:
                raise ValueError(task)
    print("Offline datasets and Punkt verified", *tasks)


def references() -> None:
    path = Path("references.jsonl").resolve()
    os.environ["BIGCODEBENCH_OVERRIDE_PATH"] = str(path)
    from bigcodebench.data import get_bigcodebench, get_bigcodebench_hash
    from bigcodebench.evaluate import get_groundtruth

    rows = get_bigcodebench(subset="hard")
    ids = [json.loads(line)["task_id"] for line in path.read_bytes().splitlines()]
    if not ids or list(rows) != ids:
        raise ValueError("Reference identity drift")
    times = get_groundtruth(
        2, rows, get_bigcodebench_hash(subset="hard"), True, 30720, 30720, 10, 1
    )
    if times.keys() != rows.keys() or any(v is None for v in times.values()):
        raise ValueError([k for k in rows if times.get(k) is None])
    print(
        f"BigCodeBench 0.2.5, Faker 37.4.0: {len(times)}/{len(rows)} canonical references passed"
    )


def probe(label: str, scripts: dict[str, bytes], samples: bytes) -> str:
    import os
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as work:
        for name, data in scripts.items():
            Path(work, name).write_bytes(data)
        if samples:
            Path(work, "references.jsonl").write_bytes(samples)
        result = subprocess.run(
            ["/opt/upstream/bin/python", "worker_checks.py", label],
            check=False,
            cwd=work,
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "PATH": "/opt/upstream/bin:" + os.environ["PATH"],
                "PYTHONPATH": "/opt/lcb",
                "MPLBACKEND": "Agg",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )
        if result.returncode:
            raise RuntimeError(label + result.stderr[-1600:])
        return result.stdout


def run() -> None:
    import modal

    from banks import read
    from code_inputs import extract
    from modal_runs import images
    from score_frozen import sha

    scripts = {
        name: Path(__file__).with_name(name).read_bytes()
        for name in ("upstream.py", "worker_checks.py")
    }
    selected = extract(
        "bigcodebench",
        selection=read("split.json")["panels"]["bigcodebench"]["heldout"],
    )
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in selected).encode()
    if sha(data) != read("confirmation_inputs.json")["bigcodebench-open.jsonl"]:
        raise ValueError("Unexpected reference subset")
    import tempfile

    from native_data import build

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "language.zip"
        build(archive)
        cache = archive.read_bytes()
    if sha(cache) != read("confirmation_inputs.json")["language.zip"]:
        raise ValueError("Unexpected language data")
    language = {
        name: Path(__file__).with_name(name).read_bytes()
        for name in (
            "native_data.py",
            "banks.py",
            "score_frozen.py",
            "split.json",
            "sources.json",
        )
    }
    language["language.zip"] = cache
    app = modal.App("muat-architecture-cpu-checks")
    checks: dict[str, Any] = {
        name: app.function(
            name="probe_" + name,
            image=image,
            serialized=True,
            include_source=False,
            timeout=3600,
            retries=0,
            nonpreemptible=True,
            block_network=True,
            restrict_modal_access=True,
            single_use_containers=True,
            cpu=4,
            memory=16384,
        )(probe)
        for name, image in images().items()
        if name not in ("image", "merge")
    }
    with app.run():
        calls = {
            name: f.spawn(
                name,
                {**scripts, **language} if name.endswith(("light", "lm")) else scripts,
                data if name.endswith("fast") else b"",
            )
            for name, f in checks.items()
        }
        for name, call in calls.items():
            print(name, call.get(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        verify(sys.argv[1])
